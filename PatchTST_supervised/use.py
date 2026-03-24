"""
使用训练好的 64 -> 7 模型
输入某股票最后 64 天数据
预测：
1) 第7天上涨概率
2) 第7天涨跌幅
3) 未来7天平均成交量
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from train_stock import Exp_Stock, build_default_args, validate_and_infer_args


# ================== 参数 ==================
model_path = r"C:\\Users\\30236\\Desktop\\比赛\\zmr\\PatchTST_supervised\\checkpoints\\stock_patchtst_PatchTST_custom_ftMS_mslarge_sl64_ll32_pl7_dm256_nh16_el4_dl1_df512_fc1_ebtimeF_dtTrue_stock_0\\checkpoint_epoch_35.pth"
csv_path = r"C:\\Users\\30236\\Desktop\\比赛\\zmr\\history_k_data_day_50_ok.csv"
test_code = "sh.601328"
# ==========================================


def build_args():
    args = build_default_args()
    args.seq_len = 64
    args.pred_len = 7
    args.use_amp = False
    args.use_gpu = torch.cuda.is_available()
    args.is_training = 0

    validate_and_infer_args(args)
    return args


def load_model(args):
    exp = Exp_Stock(args)

    ckpt = torch.load(model_path, map_location=exp.device)
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    exp.model.load_state_dict(state_dict)
    exp.model.eval()

    print("模型加载成功")
    return exp


def build_single_sample_loader(exp):
    """
    关键修正：
    不再手动构造输入
    而是使用 exp._get_data() 得到 dataset
    然后只取最后一个窗口
    """

    test_data, _ = exp._get_data(flag='test')

    # 找到指定股票对应的索引
    # 假设 dataset 内部保留了原始 df
    df = pd.read_csv(csv_path)
    df = df[df["code"] == test_code].sort_values("date")

    if len(df) < 64:
        raise ValueError("该股票数据不足64天")

    # dataset 是滑动窗口
    # 最后一个窗口就是最后64天
    last_index = len(test_data) - 1

    subset = Subset(test_data, [last_index])
    loader = DataLoader(subset, batch_size=1, shuffle=False)

    return loader, test_data


def predict(exp, loader, dataset):
    preds = []

    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)

            outputs, _ = exp._forward_model(
                batch_x, batch_y, batch_x_mark, batch_y_mark
            )

            pred_np = outputs.detach().cpu().numpy()

            # ⭐ 使用原评估代码里的后处理
            pred_np = exp._post_process_preds(pred_np)

            preds.append(pred_np)

    preds = np.concatenate(preds, axis=0)

    # ⭐ 关键：用 dataset 反归一化
    if hasattr(dataset, "inverse_transform_targets"):
        preds = dataset.inverse_transform_targets(preds)

    return preds[0]  # (7, target_dim)


def main():
    args = build_args()
    exp = load_model(args)

    loader, dataset = build_single_sample_loader(exp)
    preds = predict(exp, loader, dataset)

    target_cols = exp.args.target_cols
    prob_idx = target_cols.index("prob")
    amp_idx = target_cols.index("amplitude")
    vol_idx = target_cols.index("volume_7d_avg")

    # 第7天预测
    prob = float(preds[6, prob_idx])
    amp = float(preds[6, amp_idx])
    vol = float(preds[6, vol_idx])

    print(f"股票代码: {test_code}")
    print(f"未来7天上涨概率: {prob:.4f}")
    print(f"预测涨跌幅: {amp:.4%}")
    print(f"预测未来7天平均成交量: {vol:.2f}")


if __name__ == "__main__":
    main()