import os
import numpy as np
import pandas as pd
import os
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings

warnings.filterwarnings('ignore')


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h'):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t'):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 time_col='date', train_ratio=0.7, test_ratio=0.2,
                 group_col=None, target_cols=None, filter_invalid_prob=False,
                 prob_col='prob', keep_prob_unscaled=False):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.time_col = time_col
        self.train_ratio = train_ratio
        self.test_ratio = test_ratio
        self.group_col = group_col
        self.target_cols = target_cols
        self.filter_invalid_prob = filter_invalid_prob
        self.prob_col = prob_col
        self.keep_prob_unscaled = keep_prob_unscaled

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        csv_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(csv_path)
        df_raw.columns = [str(col).replace('\ufeff', '').strip() for col in df_raw.columns]

        if self.time_col not in df_raw.columns:
            raise ValueError(f'time column `{self.time_col}` is not in {self.data_path}')
        if self.group_col is not None and self.group_col not in df_raw.columns:
            raise ValueError(f'group column `{self.group_col}` is not in {self.data_path}')

        if self.target_cols is None:
            target_cols = [self.target]
        elif isinstance(self.target_cols, str):
            target_cols = [self.target_cols]
        else:
            target_cols = list(self.target_cols)
        # 保持顺序去重
        seen = set()
        target_cols = [c for c in target_cols if not (c in seen or seen.add(c))]
        if len(target_cols) == 0:
            raise ValueError('target_cols is empty')
        missing_targets = [c for c in target_cols if c not in df_raw.columns]
        if missing_targets:
            raise ValueError(f'target columns {missing_targets} are not in {self.data_path}')
        if self.features == 'S' and len(target_cols) != 1:
            raise ValueError('features=S only supports one target column')
        self.target_cols = target_cols

        if not (0 < self.train_ratio < 1 and 0 < self.test_ratio < 1 and self.train_ratio + self.test_ratio < 1):
            raise ValueError('train_ratio and test_ratio must be in (0,1), and train_ratio + test_ratio < 1')

        df_raw[self.time_col] = pd.to_datetime(df_raw[self.time_col], errors='coerce')
        df_raw = df_raw.dropna(subset=[self.time_col]).copy()

        exclude_cols = {self.time_col}
        if self.group_col is not None:
            exclude_cols.add(self.group_col)
        numeric_cols = [c for c in df_raw.columns if c not in exclude_cols]
        for col in numeric_cols:
            df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')

        # 多目标任务：把目标列放在最后，便于 features='MS' 时统一切片
        if self.features == 'M' or self.features == 'MS':
            feature_cols = [c for c in numeric_cols if c not in self.target_cols]
            model_cols = feature_cols + self.target_cols
        elif self.features == 'S':
            feature_cols = []
            model_cols = [self.target_cols[0]]
        else:
            raise ValueError(f'unsupported features mode: {self.features}')

        if len(model_cols) == 0:
            raise ValueError('no usable numeric columns after preprocessing')
        self.model_cols = list(model_cols)

        # 特征列可填充，目标列必须是真实监督值（空值会被删除）
        if len(feature_cols) > 0:
            if self.group_col is not None:
                df_raw[feature_cols] = (
                    df_raw.groupby(self.group_col, sort=False)[feature_cols]
                    .transform(lambda x: x.ffill().bfill())
                )
            else:
                df_raw[feature_cols] = df_raw[feature_cols].ffill().bfill()
            df_raw[feature_cols] = df_raw[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        df_raw[self.target_cols] = df_raw[self.target_cols].replace([np.inf, -np.inf], np.nan)
        if self.filter_invalid_prob and 'prob' in self.target_cols:
            df_raw = df_raw[df_raw['prob'] >= 0].copy()
        df_raw = df_raw.dropna(subset=self.target_cols).copy()

        sort_cols = [self.time_col] if self.group_col is None else [self.group_col, self.time_col]
        df_raw = df_raw.sort_values(sort_cols, kind='mergesort').reset_index(drop=True)

        if self.group_col is None:
            grouped = [('__all__', df_raw)]
        else:
            grouped = list(df_raw.groupby(self.group_col, sort=False))

        group_infos = []
        for _, df_group in grouped:
            df_group = df_group.reset_index(drop=True)
            n = len(df_group)
            num_train = int(n * self.train_ratio)
            num_test = int(n * self.test_ratio)
            num_vali = n - num_train - num_test

            # 保证每个分片都至少能产生一个样本窗口
            if num_train < self.seq_len + self.pred_len:
                continue
            if num_vali < self.pred_len or num_test < self.pred_len:
                continue

            group_infos.append({
                'values': df_group[model_cols].values.astype(np.float32),
                'dates': df_group[self.time_col].values,
                'num_train': num_train,
                'num_test': num_test,
                'num_vali': num_vali,
                'n': n,
            })

        if len(group_infos) == 0:
            raise ValueError(
                'no valid groups after split; reduce seq_len/pred_len or adjust train_ratio/test_ratio'
            )

        if self.scale:
            self.scale_indices = np.arange(len(model_cols), dtype=int)
            if self.keep_prob_unscaled and self.prob_col in model_cols:
                prob_idx = model_cols.index(self.prob_col)
                self.scale_indices = np.array([i for i in self.scale_indices if i != prob_idx], dtype=int)
            self.scaled_cols = [model_cols[i] for i in self.scale_indices]

            train_values = [g['values'][:g['num_train']] for g in group_infos]
            train_values = np.concatenate(train_values, axis=0)
            if len(self.scale_indices) > 0:
                self.scaler.fit(train_values[:, self.scale_indices])
                for g in group_infos:
                    scaled_values = g['values'].copy()
                    scaled_values[:, self.scale_indices] = self.scaler.transform(g['values'][:, self.scale_indices])
                    g['scaled_values'] = scaled_values
            else:
                for g in group_infos:
                    g['scaled_values'] = g['values']
        else:
            self.scale_indices = np.arange(len(model_cols), dtype=int)
            self.scaled_cols = []
            for g in group_infos:
                g['scaled_values'] = g['values']

        self.data_x_segments = []
        self.data_y_segments = []
        self.data_stamp_segments = []
        self.index_map = []

        for g in group_infos:
            if self.set_type == 0:
                border1, border2 = 0, g['num_train']
            elif self.set_type == 1:
                border1 = max(0, g['num_train'] - self.seq_len)
                border2 = g['num_train'] + g['num_vali']
            else:
                border1 = max(0, g['n'] - g['num_test'] - self.seq_len)
                border2 = g['n']

            data_slice = g['scaled_values'][border1:border2]
            date_slice = g['dates'][border1:border2]

            sample_count = len(data_slice) - self.seq_len - self.pred_len + 1
            if sample_count <= 0:
                continue

            data_stamp = self._build_time_stamp(date_slice)
            seg_idx = len(self.data_x_segments)
            self.data_x_segments.append(data_slice.astype(np.float32))
            self.data_y_segments.append(data_slice.astype(np.float32))
            self.data_stamp_segments.append(data_stamp.astype(np.float32))

            for s_begin in range(sample_count):
                self.index_map.append((seg_idx, s_begin))

        if len(self.index_map) == 0:
            raise ValueError('no samples generated; please check seq_len/pred_len and dataset size')

    def _build_time_stamp(self, date_slice):
        df_stamp = pd.DataFrame({self.time_col: pd.to_datetime(date_slice)})
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp[self.time_col].apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp[self.time_col].apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp[self.time_col].apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp[self.time_col].apply(lambda row: row.hour, 1)
            return df_stamp.drop([self.time_col], axis=1).values
        data_stamp = time_features(pd.to_datetime(df_stamp[self.time_col].values), freq=self.freq)
        return data_stamp.transpose(1, 0)

    def __getitem__(self, index):
        seg_idx, s_begin = self.index_map[index]
        data_x = self.data_x_segments[seg_idx]
        data_y = self.data_y_segments[seg_idx]
        data_stamp = self.data_stamp_segments[seg_idx]

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = data_x[s_begin:s_end]
        seq_y = data_y[r_begin:r_end]
        seq_x_mark = data_stamp[s_begin:s_end]
        seq_y_mark = data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.index_map)

    def inverse_transform(self, data):
        if not self.scale:
            return data

        data_arr = np.array(data, copy=True)
        if not hasattr(self, 'scale_indices') or len(self.scale_indices) == 0:
            return data_arr

        original_shape = data_arr.shape
        data_2d = data_arr.reshape(-1, original_shape[-1])

        # 情况1：输入与被缩放列一一对应（例如只传入被缩放子集）
        if data_2d.shape[1] == len(self.scale_indices):
            data_2d = self.scaler.inverse_transform(data_2d)
            return data_2d.reshape(original_shape)

        # 情况2：输入是完整列，按索引逆变换被缩放部分
        if np.max(self.scale_indices) < data_2d.shape[1]:
            data_2d[:, self.scale_indices] = self.scaler.inverse_transform(data_2d[:, self.scale_indices])
            return data_2d.reshape(original_shape)

        # 维度不匹配时直接返回，避免误逆变换
        return data_arr

    def inverse_transform_targets(self, data):
        """
        只对目标列做逆标准化（用于评估输出恢复到原始量纲）。
        """
        data_arr = np.array(data, copy=True)
        if not self.scale or not hasattr(self, 'scaler'):
            return data_arr
        if not hasattr(self, 'scaled_cols') or len(self.scaled_cols) == 0:
            return data_arr

        col_to_stat = {}
        for i, col in enumerate(self.scaled_cols):
            col_to_stat[col] = (float(self.scaler.mean_[i]), float(self.scaler.scale_[i]))

        for t_idx, col in enumerate(self.target_cols):
            if col in col_to_stat:
                mean, std = col_to_stat[col]
                data_arr[..., t_idx] = data_arr[..., t_idx] * std + mean
        return data_arr
    

class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['pred']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
