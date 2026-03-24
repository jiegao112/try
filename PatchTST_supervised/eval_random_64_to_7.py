"""
随机抽取“连续64天 -> 未来7天”评估脚本（可直接点击运行）

你会得到两类结果：
1) 逐条明细（每个样本、每个未来天、每个目标的真值/预测值/准确度）
2) 汇总指标（每个目标平均准确度 + 总准确度）

说明：
- 本脚本要求加载的权重与 `pred_len=7` 配置匹配。
- 如果你当前权重是 `pred_len=1` 训练出来的，会报结构不匹配，请先训练 7 天预测模型。
"""

import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from train_stock import Exp_Stock, build_default_args, build_setting, validate_and_infer_args


def build_eval_args():
    """
    直接运行配置（无需命令行）。
    """
    args = build_default_args()

    # ============ 固定任务：64 -> 7 ============
    args.seq_len = 64
    args.pred_len = 7
    args.label_len = min(args.label_len, args.seq_len // 2)

    # ============ 抽样评估配置 ============
    args.eval_setting_itr = 0                # 对应 build_setting(args, ii) 的 ii
    args.random_groups = 16                  # 随机抽多少组窗口（每组=连续64天输入）
    args.eval_batch_size = 8                 # 评估 batch
    args.eval_seed = 20260213                # 抽样随机种子
    args.save_subdir = 'random_64_to_7_eval' # 结果保存子目录

    # ============ 权重路径 ============
    # 留空自动寻找：
    # /PatchTST_supervised/checkpoints/<setting>/checkpoint.pth
    # 也可填绝对路径，或相对本脚本目录路径
    args.eval_ckpt_path = r'C:\\Users\\30236\Desktop\\比赛\\zmr\\PatchTST_supervised\\checkpoints\\stock_patchtst_PatchTST_custom_ftMS_mslarge_sl64_ll32_pl7_dm256_nh16_el4_dl1_df512_fc1_ebtimeF_dtTrue_stock_0\\checkpoint_epoch_35.pth'

    # ============ 单条准确度定义参数 ============
    # prob: accuracy = 1 - abs(pred - true)
    # amplitude/volume: accuracy = 1 - abs_err / max(abs(true), eps)
    args.acc_eps = 1e-6
    args.acc_hit_threshold = 0.8

    return args


def resolve_checkpoint_path(args, setting):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_in = str(getattr(args, 'eval_ckpt_path', '')).strip()
    if ckpt_in:
        if os.path.isabs(ckpt_in):
            return ckpt_in
        candidate = os.path.join(script_dir, ckpt_in)
        if os.path.exists(candidate):
            return candidate
        return os.path.join(args.checkpoints, setting, ckpt_in)
    return os.path.join(args.checkpoints, setting, 'checkpoint.pth')


def load_model_weight(exp, ckpt_path):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'未找到权重文件: {ckpt_path}')

    ckpt = torch.load(ckpt_path, map_location=exp.device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    try:
        exp.model.load_state_dict(state_dict)
    except RuntimeError as e:
        raise RuntimeError(
            '权重与当前模型结构不匹配。你现在是 pred_len=7 配置，请使用 7 天预测模型权重。'
        ) from e
    print(f'已加载权重: {ckpt_path}')


def create_random_subset_loader(test_data, num_groups, batch_size, num_workers, seed):
    total = len(test_data)
    if total <= 0:
        raise ValueError('测试集为空，无法抽样评估。')

    k = min(int(num_groups), total)
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(total, size=k, replace=False).tolist()

    subset = Subset(test_data, chosen_indices)
    loader = DataLoader(
        subset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return loader, chosen_indices


def clip01(x):
    return max(0.0, min(1.0, x))


def calc_point_accuracy(target_name, true_val, pred_val, prob_col, eps):
    """
    单条准确度定义：
    - prob: 1 - |pred-true|，天然在 [0,1]（再做截断）
    - amplitude/volume: 1 - |pred-true| / max(|true|, eps)，并截断到 [0,1]
    """
    abs_err = abs(pred_val - true_val)
    if target_name == prob_col:
        return clip01(1.0 - abs_err)
    denom = max(abs(true_val), eps)
    return clip01(1.0 - abs_err / denom)


def build_result_tables(preds, trues, test_indices, args):
    """
    生成两张表：
    1) wide 表：每行是一个 (样本, horizon)，包含三个目标的 true/pred/acc
    2) long 表：每行是一个 (样本, horizon, target)，便于后处理
    """
    n, pred_len, target_dim = preds.shape
    assert target_dim == len(args.target_cols)
    if n != len(test_indices):
        raise ValueError('预测条数与抽样窗口数不一致，请检查评估流程。')

    wide_rows = []
    long_rows = []
    prob_idx = args.target_cols.index(args.prob_col) if args.prob_col in args.target_cols else -1

    for i in range(n):
        for h in range(pred_len):
            row = {
                'test_window_index': int(test_indices[i]),
                'horizon': int(h + 1),  # 未来第几天（1~7）
            }
            for t_idx, t_name in enumerate(args.target_cols):
                true_val = float(trues[i, h, t_idx])
                pred_val = float(preds[i, h, t_idx])
                abs_err = abs(pred_val - true_val)
                acc = calc_point_accuracy(
                    target_name=t_name,
                    true_val=true_val,
                    pred_val=pred_val,
                    prob_col=args.prob_col,
                    eps=float(args.acc_eps),
                )
                row[f'{t_name}_true'] = true_val
                row[f'{t_name}_pred'] = pred_val
                row[f'{t_name}_abs_err'] = abs_err
                row[f'{t_name}_acc'] = acc

                long_rows.append({
                    'test_window_index': int(test_indices[i]),
                    'horizon': int(h + 1),
                    'target': t_name,
                    'true': true_val,
                    'pred': pred_val,
                    'abs_err': abs_err,
                    'acc': acc,
                })

            if prob_idx >= 0:
                true_bin = 1 if trues[i, h, prob_idx] >= args.prob_eval_threshold else 0
                pred_bin = 1 if preds[i, h, prob_idx] >= args.prob_eval_threshold else 0
                row['prob_true_bin'] = true_bin
                row['prob_pred_bin'] = pred_bin
                row['prob_bin_hit'] = 1 if true_bin == pred_bin else 0

            if 'amplitude' in args.target_cols:
                a_idx = args.target_cols.index('amplitude')
                true_dir = 1 if trues[i, h, a_idx] > 0 else 0
                pred_dir = 1 if preds[i, h, a_idx] > 0 else 0
                row['amplitude_true_dir'] = true_dir
                row['amplitude_pred_dir'] = pred_dir
                row['amplitude_dir_hit'] = 1 if true_dir == pred_dir else 0

            wide_rows.append(row)

    wide_df = pd.DataFrame(wide_rows)
    long_df = pd.DataFrame(long_rows)
    return wide_df, long_df


def summarize_accuracy(wide_df, args):
    """
    输出每个目标平均准确度 + 总准确度。
    """
    summary = {
        'config': {
            'seq_len': int(args.seq_len),
            'pred_len': int(args.pred_len),
            'groups': int(args.random_groups),
            'acc_definition': {
                'prob': '1 - abs(pred-true)',
                'others': '1 - abs_err / max(abs(true), eps)',
                'eps': float(args.acc_eps),
            },
        },
        'targets': {},
        'overall': {},
    }

    all_acc_values = []
    hit_thr = float(args.acc_hit_threshold)

    for t_name in args.target_cols:
        acc_col = f'{t_name}_acc'
        err_col = f'{t_name}_abs_err'
        acc_vals = wide_df[acc_col].astype(float).values
        err_vals = wide_df[err_col].astype(float).values
        all_acc_values.append(acc_vals)

        t_sum = {
            'mean_acc': float(np.mean(acc_vals)),
            'median_acc': float(np.median(acc_vals)),
            'hit_rate_acc_ge_threshold': float(np.mean(acc_vals >= hit_thr)),
            'mean_abs_err': float(np.mean(err_vals)),
            'rmse': float(np.sqrt(np.mean(np.square(err_vals)))),
        }

        if t_name == args.prob_col and 'prob_bin_hit' in wide_df.columns:
            t_sum['bin_acc'] = float(np.mean(wide_df['prob_bin_hit'].values))
        if t_name == 'amplitude' and 'amplitude_dir_hit' in wide_df.columns:
            t_sum['dir_acc'] = float(np.mean(wide_df['amplitude_dir_hit'].values))

        summary['targets'][t_name] = t_sum

    all_acc = np.concatenate(all_acc_values, axis=0) if all_acc_values else np.array([], dtype=np.float32)
    summary['overall'] = {
        'total_mean_acc': float(np.mean(all_acc)) if all_acc.size > 0 else float('nan'),
        'total_median_acc': float(np.median(all_acc)) if all_acc.size > 0 else float('nan'),
        'total_hit_rate_acc_ge_threshold': float(np.mean(all_acc >= hit_thr)) if all_acc.size > 0 else float('nan'),
        'acc_threshold': hit_thr,
        'rows': int(len(wide_df)),
    }
    return summary


def print_summary(summary):
    print('\n===== 随机64->7评估汇总 =====')
    print(f"总准确度(mean): {summary['overall']['total_mean_acc']:.6f}")
    print(f"总准确度(median): {summary['overall']['total_median_acc']:.6f}")
    print(
        f"总命中率(acc>=阈值): {summary['overall']['total_hit_rate_acc_ge_threshold']:.6f} "
        f"(阈值={summary['overall']['acc_threshold']})"
    )
    for t_name, t_sum in summary['targets'].items():
        msg = (
            f"[{t_name}] mean_acc={t_sum['mean_acc']:.6f}, "
            f"median_acc={t_sum['median_acc']:.6f}, "
            f"hit_rate={t_sum['hit_rate_acc_ge_threshold']:.6f}, "
            f"mean_abs_err={t_sum['mean_abs_err']:.6f}"
        )
        if 'bin_acc' in t_sum:
            msg += f", bin_acc={t_sum['bin_acc']:.6f}"
        if 'dir_acc' in t_sum:
            msg += f", dir_acc={t_sum['dir_acc']:.6f}"
        print(msg)
    print('=============================\n')


def main():
    args = build_eval_args()

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    args.use_gpu = bool(args.use_gpu and torch.cuda.is_available())
    args.use_amp = False
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        args.device_ids = [int(x) for x in args.devices.split(',')]
        args.gpu = args.device_ids[0]

    validate_and_infer_args(args)
    setting = build_setting(args, args.eval_setting_itr)

    exp = Exp_Stock(args)
    ckpt_path = resolve_checkpoint_path(args, setting)
    load_model_weight(exp, ckpt_path)

    test_data, _ = exp._get_data(flag='test')
    sample_loader, chosen_indices = create_random_subset_loader(
        test_data=test_data,
        num_groups=args.random_groups,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        seed=args.eval_seed,
    )

    preds = []
    trues = []
    exp.model.eval()
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in sample_loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)

            outputs, target = exp._forward_model(batch_x, batch_y, batch_x_mark, batch_y_mark)
            pred_np = outputs.detach().cpu().numpy()
            pred_np = exp._post_process_preds(pred_np)
            true_np = target.detach().cpu().numpy()

            preds.append(pred_np)
            trues.append(true_np)

    if len(preds) == 0:
        raise ValueError('没有抽到可评估样本，请检查数据和参数。')

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    # 恢复目标原始量纲，便于业务解释
    if hasattr(test_data, 'inverse_transform_targets'):
        preds = test_data.inverse_transform_targets(preds)
        trues = test_data.inverse_transform_targets(trues)

    wide_df, long_df = build_result_tables(
        preds=preds,
        trues=trues,
        test_indices=chosen_indices,
        args=args,
    )
    summary = summarize_accuracy(wide_df, args)
    print_summary(summary)

    save_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results',
        setting,
        args.save_subdir,
    )
    os.makedirs(save_dir, exist_ok=True)

    wide_csv = os.path.join(save_dir, 'sample_compare_wide.csv')
    long_csv = os.path.join(save_dir, 'sample_compare_long.csv')
    summary_json = os.path.join(save_dir, 'summary_accuracy.json')

    wide_df.to_csv(wide_csv, index=False, encoding='utf-8-sig')
    long_df.to_csv(long_csv, index=False, encoding='utf-8-sig')
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f'抽样组数: {len(chosen_indices)}')
    print(f'宽表明细: {wide_csv}')
    print(f'长表明细: {long_csv}')
    print(f'准确度汇总: {summary_json}')


if __name__ == '__main__':
    main()

