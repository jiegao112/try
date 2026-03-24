"""
股票预测训练入口（可直接点击运行）

设计目标：
1) 不需要命令行输入参数，直接运行本文件即可；
2) 关键超参数都在本文件内，并配有中文注释；
3) 训练过程显示进度条，并且每一步都更新损失值；
4) 每个 epoch 输出 train/val/test loss，并保存为 CSV。
"""

import os
import time
import random
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from exp.exp_main import Exp_Main
from utils.metrics import metric
from utils.tools import EarlyStopping, adjust_learning_rate

MODEL_SIZE_PRESETS = {
    'tiny': {'d_model': 64, 'e_layers': 2, 'n_heads': 8, 'd_ff': 128},
    'base': {'d_model': 128, 'e_layers': 3, 'n_heads': 16, 'd_ff': 256},
    'large': {'d_model': 256, 'e_layers': 4, 'n_heads': 16, 'd_ff': 512},
}


def apply_model_size_preset(args):
    size = str(getattr(args, 'model_size', 'base')).lower()
    if size not in MODEL_SIZE_PRESETS:
        raise ValueError(f'不支持的 model_size: {size}，可选: tiny/base/large')
    preset = MODEL_SIZE_PRESETS[size]
    args.d_model = preset['d_model']
    args.e_layers = preset['e_layers']
    args.n_heads = preset['n_heads']
    args.d_ff = preset['d_ff']


class SimpleProgressBar:
    """纯 Python 进度条，不依赖额外库（Windows 也可直接用）。"""

    def __init__(self, total, desc=''):
        self.total = max(int(total), 1)
        self.desc = desc
        self.current = 0
        self.bar_len = 30
        self.start_time = time.time()
        self.last_postfix = ''

    def update(self, postfix=''):
        self.current += 1
        self.last_postfix = postfix
        ratio = min(self.current / self.total, 1.0)
        done = int(self.bar_len * ratio)
        bar = '#' * done + '-' * (self.bar_len - done)
        elapsed = time.time() - self.start_time
        msg = (
            f'\r{self.desc} [{bar}] {self.current}/{self.total} '
            f'{ratio * 100:6.2f}% | {self.last_postfix} | {elapsed:6.1f}s'
        )
        print(msg, end='', flush=True)

    def close(self):
        print('')


class Exp_Stock(Exp_Main):
    """
    在原 Exp_Main 的基础上做增强：
    1) 支持可配置损失函数（mse/mae/huber）；
    2) 训练和验证过程加入实时进度条与实时损失显示；
    3) 支持多目标 MS 任务（如最后 3 个目标列）；
    4) 支持“每 N 代评估一次”和“每 N 代保存一次 pth”。
    """

    def _select_criterion(self):
        loss_name = str(self.args.loss).lower()
        if loss_name == 'mse':
            return nn.MSELoss()
        if loss_name == 'mae':
            return nn.L1Loss()
        if loss_name in ('huber', 'smoothl1'):
            return nn.SmoothL1Loss()
        raise ValueError(f'不支持的损失函数: {self.args.loss}，可选: mse/mae/huber')

    def _forward_model(self, batch_x, batch_y, batch_x_mark, batch_y_mark):
        # Decoder 输入（仅在 Autoformer/Informer/Transformer 分支使用）
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

        # 统一前向逻辑
        if 'Linear' in self.args.model or 'TST' in self.args.model:
            outputs = self.model(batch_x)
        else:
            if self.args.output_attention:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        # 对齐监督目标：MS 任务取最后 target_dim 个通道；M/S 则按原逻辑
        if self.args.features == 'MS':
            target_dim = int(getattr(self.args, 'target_dim', 1))
            outputs = outputs[:, -self.args.pred_len:, -target_dim:]
            target = batch_y[:, -self.args.pred_len:, -target_dim:]
        else:
            outputs = outputs[:, -self.args.pred_len:, :]
            target = batch_y[:, -self.args.pred_len:, :]
        return outputs, target

    def _compute_total_loss(self, outputs, target, reg_criterion):
        """
        多任务损失：
        1) prob 目标：BCEWithLogits（概率语义更严格）；
        2) 其余目标：回归损失（mse/mae/huber）。
        """
        if not getattr(self.args, 'use_bce_for_prob', False):
            reg_loss = reg_criterion(outputs, target)
            log_dict = {
                'total': float(reg_loss.detach().item()),
                'bce': np.nan,
                'reg': float(reg_loss.detach().item()),
            }
            return reg_loss, log_dict

        prob_idx = int(self.args.prob_target_index)
        if getattr(self, 'prob_criterion', None) is None:
            self.prob_criterion = nn.BCEWithLogitsLoss()
        prob_logits = outputs[..., prob_idx]
        prob_target = target[..., prob_idx].clamp(0.0, 1.0)
        bce_loss = self.prob_criterion(prob_logits, prob_target)

        reg_indices = [i for i in range(outputs.shape[-1]) if i != prob_idx]
        if len(reg_indices) > 0:
            reg_pred = outputs[..., reg_indices]
            reg_true = target[..., reg_indices]
            reg_loss = reg_criterion(reg_pred, reg_true)
        else:
            reg_loss = outputs.new_tensor(0.0)

        total_loss = self.args.prob_loss_weight * bce_loss + self.args.reg_loss_weight * reg_loss
        log_dict = {
            'total': float(total_loss.detach().item()),
            'bce': float(bce_loss.detach().item()),
            'reg': float(reg_loss.detach().item()),
        }
        return total_loss, log_dict

    def _post_process_preds(self, outputs_np):
        """
        推理后处理：
        使用 BCEWithLogits 时，把 prob 通道从 logit 映射为 [0,1] 概率。
        """
        if not getattr(self.args, 'use_bce_for_prob', False):
            return outputs_np
        prob_idx = int(self.args.prob_target_index)
        outputs_np = outputs_np.copy()
        logits = np.clip(outputs_np[..., prob_idx], -60.0, 60.0)
        outputs_np[..., prob_idx] = 1.0 / (1.0 + np.exp(-logits))
        return outputs_np

    @staticmethod
    def _safe_mape(y_true, y_pred, eps=1e-8):
        denom = np.maximum(np.abs(y_true), eps)
        return float(np.mean(np.abs((y_pred - y_true) / denom)))

    @staticmethod
    def _safe_smape(y_true, y_pred, eps=1e-8):
        denom = np.maximum((np.abs(y_true) + np.abs(y_pred)) / 2.0, eps)
        return float(np.mean(np.abs(y_pred - y_true) / denom))

    def _compute_eval_metrics(self, preds, trues):
        """
        输出更贴近业务的多任务指标：
        1) prob：logloss、brier、AUC、PR-AUC、F1、Acc；
        2) amplitude / volume_7d_avg：MAE、RMSE、R2、MAPE、sMAPE；
        3) amplitude 额外输出方向准确率（涨跌方向）。
        """
        metrics_dict = {}

        # 全局回归指标（与原实现保持兼容）
        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        metrics_dict['overall'] = {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'mspe': float(mspe),
            'rse': float(rse),
            'corr': float(corr),
        }

        target_cols = list(self.args.target_cols)
        y_true = trues.reshape(-1, trues.shape[-1])
        y_pred = preds.reshape(-1, preds.shape[-1])
        threshold = float(getattr(self.args, 'prob_eval_threshold', 0.5))

        # 1) 概率任务指标
        if self.args.prob_col in target_cols:
            prob_idx = target_cols.index(self.args.prob_col)
            true_prob = np.clip(y_true[:, prob_idx], 0.0, 1.0)
            pred_prob = np.clip(y_pred[:, prob_idx], 1e-7, 1.0 - 1e-7)

            # Soft label logloss（支持 0~1 连续标签）
            logloss = -np.mean(
                true_prob * np.log(pred_prob) + (1.0 - true_prob) * np.log(1.0 - pred_prob)
            )
            brier = np.mean((pred_prob - true_prob) ** 2)

            true_bin = (true_prob >= threshold).astype(np.int64)
            pred_bin = (pred_prob >= threshold).astype(np.int64)

            prob_metrics = {
                'threshold': threshold,
                'logloss': float(logloss),
                'brier': float(brier),
                'accuracy': float(accuracy_score(true_bin, pred_bin)),
                'precision': float(precision_score(true_bin, pred_bin, zero_division=0)),
                'recall': float(recall_score(true_bin, pred_bin, zero_division=0)),
                'f1': float(f1_score(true_bin, pred_bin, zero_division=0)),
            }

            # AUC/PR-AUC 需要至少两类样本
            if np.unique(true_bin).shape[0] >= 2:
                prob_metrics['roc_auc'] = float(roc_auc_score(true_bin, pred_prob))
                prob_metrics['pr_auc'] = float(average_precision_score(true_bin, pred_prob))
            else:
                prob_metrics['roc_auc'] = float('nan')
                prob_metrics['pr_auc'] = float('nan')

            metrics_dict[self.args.prob_col] = prob_metrics

        # 2) 回归任务指标
        for col in target_cols:
            if col == self.args.prob_col:
                continue
            idx = target_cols.index(col)
            yt = y_true[:, idx]
            yp = y_pred[:, idx]

            rmse_col = float(np.sqrt(np.mean((yp - yt) ** 2)))
            mae_col = float(np.mean(np.abs(yp - yt)))
            metrics_col = {
                'mae': mae_col,
                'rmse': rmse_col,
                'r2': float(r2_score(yt, yp)),
                'mape': self._safe_mape(yt, yp),
                'smape': self._safe_smape(yt, yp),
            }

            if col == 'amplitude':
                dir_true = (yt > 0).astype(np.int64)
                dir_pred = (yp > 0).astype(np.int64)
                metrics_col['direction_acc'] = float(accuracy_score(dir_true, dir_pred))
                metrics_col['direction_f1'] = float(f1_score(dir_true, dir_pred, zero_division=0))

            metrics_dict[col] = metrics_col

        return metrics_dict

    @staticmethod
    def _parse_epoch_from_path(path):
        if not path:
            return 0
        match = re.search(r'epoch_(\d+)', os.path.basename(path))
        if match:
            return int(match.group(1))
        return 0

    def _resolve_resume_path(self, experiment_path):
        resume_path = str(getattr(self.args, 'resume_path', '')).strip()
        resume_epoch = int(getattr(self.args, 'resume_epoch', 0))
        if resume_path == '':
            if resume_epoch > 0:
                state_candidate = os.path.join(experiment_path, f'train_state_epoch_{resume_epoch}.pth')
                if os.path.exists(state_candidate):
                    return state_candidate
                model_candidate = os.path.join(experiment_path, f'checkpoint_epoch_{resume_epoch}.pth')
                return model_candidate
            return ''
        if os.path.isabs(resume_path):
            return resume_path
        # 先尝试相对 train_stock.py，再尝试相对当前实验目录
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate1 = os.path.join(script_dir, resume_path)
        if os.path.exists(candidate1):
            return candidate1
        return os.path.join(experiment_path, resume_path)

    def _try_resume_training(self, experiment_path, model_optim, scheduler, early_stopping):
        if not bool(getattr(self.args, 'resume_training', False)):
            return 0, []

        resume_path = self._resolve_resume_path(experiment_path)
        if resume_path == '' or not os.path.exists(resume_path):
            raise FileNotFoundError(f'未找到 resume_path: {resume_path}')

        ckpt = torch.load(resume_path, map_location=self.device)
        history = []
        start_epoch = 0

        # 完整训练状态
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            self.model.load_state_dict(ckpt['model_state_dict'])
            if 'optimizer_state_dict' in ckpt:
                try:
                    model_optim.load_state_dict(ckpt['optimizer_state_dict'])
                except Exception as e:
                    print(f'优化器状态恢复失败，将使用新优化器继续：{e}')
            if 'scheduler_state_dict' in ckpt:
                try:
                    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                except Exception as e:
                    print(f'学习率调度器状态恢复失败，将使用新调度器继续：{e}')
            start_epoch = int(ckpt.get('epoch', 0))
            history = list(ckpt.get('history', []))

            es_state = ckpt.get('early_stopping', None)
            if isinstance(es_state, dict):
                early_stopping.best_score = es_state.get('best_score', early_stopping.best_score)
                early_stopping.counter = int(es_state.get('counter', early_stopping.counter))
                early_stopping.val_loss_min = float(es_state.get('val_loss_min', early_stopping.val_loss_min))

            print(f'已从训练状态恢复: {resume_path}，将从第 {start_epoch + 1} 轮继续训练。')
            return start_epoch, history

        # 兼容“仅模型参数”检查点
        self.model.load_state_dict(ckpt)
        start_epoch = self._parse_epoch_from_path(resume_path)
        print(f'已从模型权重恢复: {resume_path}，优化器将重新初始化，从第 {start_epoch + 1} 轮继续训练。')
        return start_epoch, history

    def _save_train_state(self, save_path, epoch_id, model_optim, scheduler, history, early_stopping):
        ckpt = {
            'epoch': int(epoch_id),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': model_optim.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'history': history,
            'early_stopping': {
                'best_score': early_stopping.best_score,
                'counter': early_stopping.counter,
                'val_loss_min': float(early_stopping.val_loss_min),
            },
            'args_snapshot': vars(self.args),
        }
        torch.save(ckpt, save_path)

    def vali(self, vali_data, vali_loader, criterion, stage_name='Val'):
        if len(vali_loader) == 0:
            raise ValueError(f'{stage_name}数据为空，请减小 batch_size 或调整数据切分。')
        self.model.eval()
        total_loss = 0.0
        total_bce = 0.0
        total_reg = 0.0
        step_count = 0
        bar = SimpleProgressBar(len(vali_loader), desc=f'{stage_name}中')

        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, target = self._forward_model(batch_x, batch_y, batch_x_mark, batch_y_mark)
                        loss, log_dict = self._compute_total_loss(outputs, target, criterion)
                else:
                    outputs, target = self._forward_model(batch_x, batch_y, batch_x_mark, batch_y_mark)
                    loss, log_dict = self._compute_total_loss(outputs, target, criterion)

                step_count += 1
                total_loss += loss.item()
                if not np.isnan(log_dict['bce']):
                    total_bce += log_dict['bce']
                total_reg += log_dict['reg']
                avg_loss = total_loss / step_count
                if getattr(self.args, 'use_bce_for_prob', False):
                    avg_bce = total_bce / step_count
                    avg_reg = total_reg / step_count
                    bar.update(
                        postfix=(
                            f'total={loss.item():.6f}, bce={log_dict["bce"]:.6f}, reg={log_dict["reg"]:.6f}, '
                            f'avg_total={avg_loss:.6f}, avg_bce={avg_bce:.6f}, avg_reg={avg_reg:.6f}'
                        )
                    )
                else:
                    bar.update(postfix=f'loss={loss.item():.6f}, avg={avg_loss:.6f}')

        bar.close()
        self.model.train()
        return total_loss / max(step_count, 1)

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        train_steps = len(train_loader)
        if train_steps == 0:
            raise ValueError('训练数据为空，请减小 batch_size 或调整数据切分。')
        if len(vali_loader) == 0:
            raise ValueError('验证数据为空，请减小 batch_size 或调整数据切分。')
        if len(test_loader) == 0:
            raise ValueError('测试数据为空，请减小 batch_size 或调整数据切分。')

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        self.prob_criterion = nn.BCEWithLogitsLoss() if getattr(self.args, 'use_bce_for_prob', False) else None

        # 使用 AMP 仅在 GPU 上开启
        use_amp = bool(self.args.use_amp and self.args.use_gpu)
        scaler = torch.cuda.amp.GradScaler() if use_amp else None

        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim,
            steps_per_epoch=max(train_steps, 1),
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate
        )

        eval_every = max(int(getattr(self.args, 'eval_every_n_epochs', 1)), 1)
        save_every = max(int(getattr(self.args, 'save_every_n_epochs', 1)), 1)
        start_epoch, history = self._try_resume_training(path, model_optim, scheduler, early_stopping)
        if start_epoch >= self.args.train_epochs:
            print(f'恢复点已达到 train_epochs={self.args.train_epochs}，无需继续训练。')
            return self.model

        for epoch in range(start_epoch, self.args.train_epochs):
            self.model.train()
            epoch_time = time.time()
            running_loss = 0.0
            running_bce = 0.0
            running_reg = 0.0

            bar = SimpleProgressBar(train_steps, desc=f'训练 Epoch {epoch + 1}/{self.args.train_epochs}')
            for step, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader, start=1):
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if use_amp:
                    with torch.cuda.amp.autocast():
                        outputs, target = self._forward_model(batch_x, batch_y, batch_x_mark, batch_y_mark)
                        loss, log_dict = self._compute_total_loss(outputs, target, criterion)
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    outputs, target = self._forward_model(batch_x, batch_y, batch_x_mark, batch_y_mark)
                    loss, log_dict = self._compute_total_loss(outputs, target, criterion)
                    loss.backward()
                    model_optim.step()

                # TST 策略在每个 batch 更新学习率
                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

                running_loss += loss.item()
                if not np.isnan(log_dict['bce']):
                    running_bce += log_dict['bce']
                running_reg += log_dict['reg']
                avg_loss = running_loss / step
                current_lr = model_optim.param_groups[0]['lr']
                if getattr(self.args, 'use_bce_for_prob', False):
                    avg_bce = running_bce / step
                    avg_reg = running_reg / step
                    bar.update(
                        postfix=(
                            f'total={loss.item():.6f}, bce={log_dict["bce"]:.6f}, reg={log_dict["reg"]:.6f}, '
                            f'avg_total={avg_loss:.6f}, avg_bce={avg_bce:.6f}, avg_reg={avg_reg:.6f}, lr={current_lr:.2e}'
                        )
                    )
                else:
                    bar.update(postfix=f'loss={loss.item():.6f}, avg={avg_loss:.6f}, lr={current_lr:.2e}')

            bar.close()

            train_loss = running_loss / max(train_steps, 1)
            epoch_id = epoch + 1
            do_eval = (epoch_id % eval_every == 0) or (epoch_id == 1) or (epoch_id == self.args.train_epochs)
            if do_eval:
                vali_loss = self.vali(vali_data, vali_loader, criterion, stage_name='验证')
                test_loss = self.vali(test_data, test_loader, criterion, stage_name='测试')
                early_stopping(vali_loss, self.model, path)
            else:
                vali_loss = np.nan
                test_loss = np.nan

            epoch_cost = time.time() - epoch_time
            val_text = f'{vali_loss:.6f}' if do_eval else 'skip'
            test_text = f'{test_loss:.6f}' if do_eval else 'skip'
            print(
                f'Epoch {epoch_id}/{self.args.train_epochs} | '
                f'train_loss={train_loss:.6f}, val_loss={val_text}, test_loss={test_text} | '
                f'time={epoch_cost:.1f}s'
            )
            if not do_eval:
                print(f'本轮跳过评估（每 {eval_every} 轮评估一次）。')

            history.append({
                'epoch': epoch_id,
                'train_loss': train_loss,
                'val_loss': vali_loss,
                'test_loss': test_loss,
                'lr': model_optim.param_groups[0]['lr'],
                'did_eval': int(do_eval),
            })
            pd.DataFrame(history).to_csv(
                os.path.join(path, 'loss_history.csv'),
                index=False,
                float_format='%.6f'
            )

            if do_eval and early_stopping.early_stop:
                print('触发 EarlyStopping，提前结束训练。')
                break

            if epoch_id % save_every == 0:
                # 模型权重（推理用）
                model_ckpt_path = os.path.join(path, f'checkpoint_epoch_{epoch_id}.pth')
                torch.save(self.model.state_dict(), model_ckpt_path)
                # 完整训练状态（断点续训用）
                train_state_path = os.path.join(path, f'train_state_epoch_{epoch_id}.pth')
                self._save_train_state(
                    save_path=train_state_path,
                    epoch_id=epoch_id,
                    model_optim=model_optim,
                    scheduler=scheduler,
                    history=history,
                    early_stopping=early_stopping,
                )
                print(f'已按周期保存模型: {model_ckpt_path}')
                print(f'已按周期保存训练状态: {train_state_path}')

            # 非 TST 策略按 epoch 更新学习率
            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print(f'当前学习率: {scheduler.get_last_lr()[0]:.8f}')

        # 训练结束额外保存一份最新训练状态，便于随时续训
        last_train_state = os.path.join(path, 'train_state_last.pth')
        self._save_train_state(
            save_path=last_train_state,
            epoch_id=len(history),
            model_optim=model_optim,
            scheduler=scheduler,
            history=history,
            early_stopping=early_stopping,
        )

        best_model_path = os.path.join(path, 'checkpoint.pth')
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        else:
            # 极端情况下（例如所有评估都被跳过）兜底保存当前权重
            torch.save(self.model.state_dict(), best_model_path)
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if len(test_loader) == 0:
            raise ValueError('测试数据为空，请减小 batch_size 或调整数据切分。')

        if test:
            print('loading model')
            ckpt_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))

        preds = []
        trues = []

        self.model.eval()
        bar = SimpleProgressBar(len(test_loader), desc='测试评估中')
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                outputs, target = self._forward_model(batch_x, batch_y, batch_x_mark, batch_y_mark)
                pred_np = outputs.detach().cpu().numpy()
                pred_np = self._post_process_preds(pred_np)
                preds.append(pred_np)
                trues.append(target.detach().cpu().numpy())
                bar.update()
        bar.close()

        if len(preds) == 0 or len(trues) == 0:
            raise ValueError('测试阶段没有收集到任何预测结果，请检查测试集和 DataLoader 配置。')
        # test_loader 的最后一个 batch 可能小于其余 batch，不能用 np.array 直接堆叠
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        if hasattr(test_data, 'inverse_transform_targets'):
            preds = test_data.inverse_transform_targets(preds)
            trues = test_data.inverse_transform_targets(trues)

        result_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', setting)
        os.makedirs(result_path, exist_ok=True)
        np.save(os.path.join(result_path, 'pred.npy'), preds)
        np.save(os.path.join(result_path, 'true.npy'), trues)

        metrics_dict = self._compute_eval_metrics(preds, trues)
        overall = metrics_dict.get('overall', {})
        print(
            f'测试集总体 | mse={overall.get("mse", np.nan):.6f}, '
            f'mae={overall.get("mae", np.nan):.6f}, rmse={overall.get("rmse", np.nan):.6f}'
        )
        if self.args.prob_col in metrics_dict:
            p = metrics_dict[self.args.prob_col]
            print(
                f'概率任务({self.args.prob_col}) | '
                f'logloss={p.get("logloss", np.nan):.6f}, brier={p.get("brier", np.nan):.6f}, '
                f'auc={p.get("roc_auc", np.nan):.6f}, f1={p.get("f1", np.nan):.6f}, acc={p.get("accuracy", np.nan):.6f}'
            )
        for col in self.args.target_cols:
            if col == self.args.prob_col or col not in metrics_dict:
                continue
            m = metrics_dict[col]
            msg = f'{col} | mae={m.get("mae", np.nan):.6f}, rmse={m.get("rmse", np.nan):.6f}, r2={m.get("r2", np.nan):.6f}'
            if 'direction_acc' in m:
                msg += f', dir_acc={m.get("direction_acc", np.nan):.6f}, dir_f1={m.get("direction_f1", np.nan):.6f}'
            print(msg)

        with open(os.path.join(result_path, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(metrics_dict, f, ensure_ascii=False, indent=2)
        with open(os.path.join(result_path, 'metrics.txt'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(metrics_dict, ensure_ascii=False, indent=2))
        return


def build_default_args():
    """
    这里是“直接运行”模式下的所有配置。
    你只需要改这个函数里的参数，不需要命令行输入。
    """

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    args = SimpleNamespace()

    # ========================= 1) 数据配置（先改这里） =========================
    args.root_path = project_root                          # 数据所在目录（默认项目根目录）
    args.data_path = 'history_k_data_day_50_ok.csv'       # 你的股票数据文件名
    args.time_col = 'date'                                 # 时间列列名
    args.group_col = 'code'                                # 分组列（每只股票独立建样本，防止跨股票串联）
    args.target_cols = ['prob', 'amplitude', 'volume_7d_avg']  # 三个预测目标
    args.target = args.target_cols[-1]                     # 兼容原框架，实际以 target_cols 为准
    args.features = 'MS'                                   # 多变量输入，多目标输出（取最后 target_cols 个通道）
    args.filter_invalid_prob = True                        # 自动过滤 prob=-1 的无效标签行
    args.prob_col = 'prob'                                 # 概率目标列名
    args.use_bce_for_prob = True                           # prob 用 BCEWithLogitsLoss（更符合概率语义）
    args.prob_loss_weight = 1.0                            # prob 子损失权重
    args.reg_loss_weight = 1.0                             # 其余回归子损失权重
    args.keep_prob_unscaled = True                         # prob 列不做标准化（BCE 目标必须在 [0,1]）
    args.prob_eval_threshold = 0.5                         # 概率任务评估阈值（用于 F1/Acc）
    args.freq = 'b'                                        # b=交易日, d=日, h=小时, t=分钟
    args.train_ratio = 0.7                                 # 训练集比例
    args.test_ratio = 0.2                                  # 测试集比例（验证集自动=1-训练-测试）
    args.num_workers = 0                                   # Windows 推荐 0，避免多进程加载问题

    # ========================= 2) 任务配置 =========================
    args.seq_len = 64                                      # 输入窗口长度（回看 64 个交易日）
    args.label_len = 32                                    # decoder 起始 token 长度
    args.pred_len = 7                                      # 预测步数（1=预测下一步的三个目标）
    #这个就是horizon，也就是预测未来多少天的
    # ========================= 3) 训练配置（你关心的迭代和损失都在这里） =========================
    args.train_epochs = 100                                 # 训练轮数（大数据建议更长）
    args.batch_size = 512                                   # 8G 显存建议起步 64（若仍很富余可继续增大）
    args.learning_rate = 8e-5                              # large 模型建议略降学习率
    args.loss = 'mse'                                      # 损失函数：mse / mae / huber
    args.itr = 1                                           # 完整实验重复次数（1=只跑一次）
    args.patience = 10                                     # 早停轮数（验证集长期不提升时停止）
    args.eval_every_n_epochs = 1                           # 你可自定义：每多少代做一次验证/测试
    args.save_every_n_epochs = 5                           # 你可自定义：每多少代额外保存一次 pth
    args.resume_training = False                           # True=从断点继续训练
    args.resume_epoch = 0                                  # >0 时自动尝试加载第 N 代断点
    args.resume_path = ''                                  # 断点文件路径（可填 checkpoint_epoch_20.pth 或 train_state_epoch_20.pth）
    args.lradj = 'TST'                                     # 学习率策略：推荐 TST
    args.pct_start = 0.2                                   # OneCycleLR 升温阶段比例
    args.use_amp = False                                   # 混合精度（GPU 显存紧张可开 True）

    # ========================= 4) PatchTST 模型超参数 =========================
    args.model = 'PatchTST'
    args.model_size = 'large'                              # tiny / base / large，一键切换模型规模
    args.model_id = 'stock_patchtst'
    args.des = 'stock'
    args.checkpoints = os.path.join(script_dir, 'checkpoints')
    args.data = 'custom'
    args.is_training = 1                                   # 1=训练+测试，0=仅测试
    args.random_seed = 2021

    # 自动推断通道数：这里先设 None，代码会根据 CSV 自动计算
    args.enc_in = None
    args.dec_in = None
    args.c_out = None

    args.d_model = 128
    args.n_heads = 16
    args.e_layers = 3
    args.d_layers = 1
    args.d_ff = 256
    args.factor = 1
    args.moving_avg = 25
    args.dropout = 0.2
    args.fc_dropout = 0.2
    args.head_dropout = 0.0
    args.patch_len = 16
    args.stride = 8
    args.padding_patch = 'end'
    args.revin = 1
    args.affine = 0
    args.subtract_last = 0
    args.decomposition = 0
    args.kernel_size = 25
    args.individual = 0

    # 其他兼容参数
    args.embed_type = 0
    args.embed = 'timeF'
    args.activation = 'gelu'
    args.output_attention = False
    args.distil = True
    args.do_predict = False
    args.test_flop = False

    # 设备
    args.use_gpu = True
    args.gpu = 0
    args.use_multi_gpu = False
    args.devices = '0,1,2,3'

    # 根据 model_size 覆盖 d_model/e_layers/n_heads/d_ff
    apply_model_size_preset(args)

    return args


def validate_and_infer_args(args):
    """检查数据并自动推断 enc_in/dec_in/c_out。"""
    csv_path = os.path.join(args.root_path, args.data_path)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'未找到数据文件: {csv_path}')

    df = pd.read_csv(csv_path)
    df.columns = [str(c).replace('\ufeff', '').strip() for c in df.columns]
    if args.time_col not in df.columns:
        raise ValueError(f'时间列 `{args.time_col}` 不存在，当前列: {list(df.columns)}')
    if getattr(args, 'group_col', None) is not None and args.group_col not in df.columns:
        raise ValueError(f'分组列 `{args.group_col}` 不存在，当前列: {list(df.columns)}')

    raw_target_cols = getattr(args, 'target_cols', None)
    if raw_target_cols is None:
        target_cols = [args.target]
    elif isinstance(raw_target_cols, str):
        target_cols = [raw_target_cols]
    else:
        target_cols = list(raw_target_cols)
    # 去重并保持顺序
    seen = set()
    target_cols = [c for c in target_cols if not (c in seen or seen.add(c))]
    if len(target_cols) == 0:
        raise ValueError('target_cols 不能为空')
    missing_targets = [c for c in target_cols if c not in df.columns]
    if missing_targets:
        raise ValueError(f'目标列不存在: {missing_targets}，当前列: {list(df.columns)}')
    args.target_cols = target_cols
    args.target_dim = len(target_cols)
    args.target = target_cols[-1]
    args.use_bce_for_prob = bool(getattr(args, 'use_bce_for_prob', False))
    args.prob_col = str(getattr(args, 'prob_col', 'prob'))
    args.keep_prob_unscaled = bool(getattr(args, 'keep_prob_unscaled', False))
    args.prob_eval_threshold = float(getattr(args, 'prob_eval_threshold', 0.5))
    args.prob_loss_weight = float(getattr(args, 'prob_loss_weight', 1.0))
    args.reg_loss_weight = float(getattr(args, 'reg_loss_weight', 1.0))
    args.resume_training = bool(getattr(args, 'resume_training', False))
    args.resume_epoch = int(getattr(args, 'resume_epoch', 0))
    args.resume_path = str(getattr(args, 'resume_path', ''))
    if args.resume_epoch < 0:
        raise ValueError('resume_epoch 不能小于 0')
    if not (0.0 < args.prob_eval_threshold < 1.0):
        raise ValueError('prob_eval_threshold 必须在 (0,1) 之间')
    if args.prob_loss_weight < 0 or args.reg_loss_weight < 0:
        raise ValueError('损失权重必须非负')
    if args.prob_loss_weight + args.reg_loss_weight <= 0:
        raise ValueError('损失权重不能同时为 0')
    if args.use_bce_for_prob:
        if args.prob_col not in args.target_cols:
            raise ValueError(f'开启 BCE 时，prob_col=`{args.prob_col}` 必须包含在 target_cols 中')
        args.prob_target_index = args.target_cols.index(args.prob_col)
        if not args.keep_prob_unscaled:
            raise ValueError('开启 BCE 时，请设置 keep_prob_unscaled=True，保证 prob 标签在 [0,1]')
    else:
        args.prob_target_index = -1

    min_need = args.seq_len + args.pred_len + 32
    if len(df) < min_need:
        raise ValueError(f'数据行数不足: {len(df)}，至少需要: {min_need}')

    if args.label_len > args.seq_len:
        raise ValueError('label_len 不能大于 seq_len')

    if not (0 < args.train_ratio < 1 and 0 < args.test_ratio < 1 and args.train_ratio + args.test_ratio < 1):
        raise ValueError('train_ratio 和 test_ratio 必须在 (0,1)，且 train_ratio + test_ratio < 1')

    if args.features == 'S' and args.target_dim != 1:
        raise ValueError('features=S 只支持单目标，请改为 features=MS')

    exclude_cols = {args.time_col}
    if getattr(args, 'group_col', None) is not None:
        exclude_cols.add(args.group_col)
    candidate_cols = [c for c in df.columns if c not in exclude_cols]
    numeric_df = df[candidate_cols].apply(pd.to_numeric, errors='coerce')
    numeric_cols = [c for c in candidate_cols if numeric_df[c].notna().sum() > 0]
    non_numeric_targets = [c for c in args.target_cols if c not in numeric_cols]
    if non_numeric_targets:
        raise ValueError(f'目标列不是数值列: {non_numeric_targets}')

    feature_cols = [c for c in numeric_cols if c not in args.target_cols]
    if args.features == 'S':
        channel_count = 1
    elif args.features in ('M', 'MS'):
        channel_count = len(feature_cols) + args.target_dim
    else:
        raise ValueError(f'不支持的 features: {args.features}')
    if channel_count <= 0:
        raise ValueError('可用特征数为 0，请检查数据列和 target_cols 配置')

    args.feature_cols = feature_cols

    if args.enc_in is None:
        args.enc_in = channel_count
    if args.dec_in is None:
        args.dec_in = channel_count
    if args.c_out is None:
        args.c_out = channel_count


def print_core_config(args):
    """把关键参数打印清楚，便于你确认。"""
    print('\n================ 股票训练配置 ================')
    print(f'数据文件: {os.path.join(args.root_path, args.data_path)}')
    print(f'时间列: {args.time_col} | 分组列: {getattr(args, "group_col", None)} | 任务类型: {args.features}')
    print(f'目标列: {args.target_cols}')
    print(f'模型规模: {args.model_size} | BCE(prob): {args.use_bce_for_prob} | prob_col: {args.prob_col}')
    print(f'概率评估阈值: {args.prob_eval_threshold}')
    print(f'数据切分: train={args.train_ratio}, val={1 - args.train_ratio - args.test_ratio:.2f}, test={args.test_ratio}')
    print(f'窗口参数: seq_len={args.seq_len}, label_len={args.label_len}, pred_len={args.pred_len}')
    print(f'训练参数: epochs={args.train_epochs}, batch_size={args.batch_size}, lr={args.learning_rate}, itr={args.itr}')
    print(f'评估/保存: eval_every={args.eval_every_n_epochs}, save_every={args.save_every_n_epochs}')
    print(f'断点续训: enabled={args.resume_training}, resume_epoch={args.resume_epoch}, resume_path={args.resume_path}')
    print(f'损失权重: prob={args.prob_loss_weight}, reg={args.reg_loss_weight}')
    print(f'损失函数: {args.loss} | 早停 patience: {args.patience} | lr策略: {args.lradj}')
    print(f'模型参数: d_model={args.d_model}, n_heads={args.n_heads}, e_layers={args.e_layers}, d_ff={args.d_ff}')
    print(f'Patch参数: patch_len={args.patch_len}, stride={args.stride}')
    print(f'通道数: enc_in={args.enc_in}, dec_in={args.dec_in}, c_out={args.c_out}')
    print('==============================================\n')


def build_setting(args, ii):
    return (
        f'{args.model_id}_{args.model}_{args.data}_ft{args.features}'
        f'_ms{args.model_size}'
        f'_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}'
        f'_dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}'
        f'_dl{args.d_layers}_df{args.d_ff}_fc{args.factor}_eb{args.embed}'
        f'_dt{args.distil}_{args.des}_{ii}'
    )


def main():
    args = build_default_args()

    # 固定随机种子，保证结果可复现
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    # 自动识别 GPU，可用则用，不可用自动回退 CPU
    args.use_gpu = bool(args.use_gpu and torch.cuda.is_available())
    args.use_amp = bool(args.use_amp and args.use_gpu)

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        args.device_ids = [int(x) for x in args.devices.split(',')]
        args.gpu = args.device_ids[0]

    validate_and_infer_args(args)
    print_core_config(args)

    Exp = Exp_Stock

    if args.is_training:
        for ii in range(args.itr):
            setting = build_setting(args, ii)
            exp = Exp(args)

            print(f'>>>>>>> 开始训练: {setting} >>>>>>>')
            exp.train(setting)

            print(f'>>>>>>> 开始测试: {setting} <<<<<<<')
            exp.test(setting)

            if args.do_predict:
                print(f'>>>>>>> 开始预测: {setting} <<<<<<<')
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = build_setting(args, ii)
        exp = Exp(args)
        print(f'>>>>>>> 仅测试: {setting} <<<<<<<')
        exp.test(setting, test=1)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
