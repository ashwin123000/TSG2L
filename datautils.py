import os
from pathlib import Path
import numpy as np
import pandas as pd
import math
import random
from datetime import datetime
import pickle
from utils import pkl_load, pad_nan_to_target
from scipy.io.arff import loadarff
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def load_UCR(dataset):
    # train_file = os.path.join('datasets/check', dataset, dataset + "_TRAIN.arff")
    # test_file = os.path.join('datasets/check', dataset, dataset + "_TEST.arff")
    train_file = os.path.join('datasets/UCR', dataset, dataset + "_TRAIN.arff")
    test_file = os.path.join('datasets/UCR', dataset, dataset + "_TEST.arff")
    # train_file = os.path.join('datasets/UCR', dataset, dataset + "_TRAIN.txt")
    # test_file = os.path.join('datasets/UCR', dataset, dataset + "_TEST.txt")
    train_df = pd.read_csv(train_file, sep=',', header=None)
    test_df = pd.read_csv(test_file, sep=',', header=None)
    train_array = np.array(train_df)
    test_array = np.array(test_df)

    # Move the labels to {0, ..., L-1}
    labels = np.unique(train_array[:, -1])
    transform = {}
    for i, l in enumerate(labels):
        transform[l] = i

    train = train_array[:, :-1].astype(np.float64)
    train_labels = np.vectorize(transform.get)(train_array[:, -1])
    test = test_array[:, :-1].astype(np.float64)
    test_labels = np.vectorize(transform.get)(test_array[:, -1])

    # Normalization for non-normalized datasets
    # To keep the amplitude information, we do not normalize values over
    # individual time series, but on the whole dataset
    if dataset not in [
        'AllGestureWiimoteX',
        'AllGestureWiimoteY',
        'AllGestureWiimoteZ',
        'BME',
        'Chinatown',
        'Crop',
        'EOGHorizontalSignal',
        'EOGVerticalSignal',
        'Fungi',
        'GestureMidAirD1',
        'GestureMidAirD2',
        'GestureMidAirD3',
        'GesturePebbleZ1',
        'GesturePebbleZ2',
        'GunPointAgeSpan',
        'GunPointMaleVersusFemale',
        'GunPointOldVersusYoung',
        'HouseTwenty',
        'InsectEPGRegularTrain',
        'InsectEPGSmallTrain',
        'MelbournePedestrian',
        'PickupGestureWiimoteZ',
        'PigAirwayPressure',
        'PigArtPressure',
        'PigCVP',
        'PLAID',
        'PowerCons',
        'Rock',
        'SemgHandGenderCh2',
        'SemgHandMovementCh2',
        'SemgHandSubjectCh2',
        'ShakeGestureWiimoteZ',
        'SmoothSubspace',
        'UMD'
    ]:
        return train[..., np.newaxis], train_labels, test[..., np.newaxis], test_labels

    mean = np.nanmean(train)
    std = np.nanstd(train)
    train = (train - mean) / std
    test = (test - mean) / std
    return train[..., np.newaxis], train_labels, test[..., np.newaxis], test_labels


def load_UEA(dataset):
    train_data = loadarff(f'datasets/UEA/{dataset}/{dataset}_TRAIN.arff')[0]
    test_data = loadarff(f'datasets/UEA/{dataset}/{dataset}_TEST.arff')[0]

    def extract_data(data):
        res_data = []
        res_labels = []
        for t_data, t_label in data:
            t_data = np.array([d.tolist() for d in t_data])
            t_label = t_label.decode("utf-8")
            res_data.append(t_data)
            res_labels.append(t_label)
        return np.array(res_data).swapaxes(1, 2), np.array(res_labels)

    train_X, train_y = extract_data(train_data)
    test_X, test_y = extract_data(test_data)

    scaler = StandardScaler()
    scaler.fit(train_X.reshape(-1, train_X.shape[-1]))
    train_X = scaler.transform(train_X.reshape(-1, train_X.shape[-1])).reshape(train_X.shape)
    test_X = scaler.transform(test_X.reshape(-1, test_X.shape[-1])).reshape(test_X.shape)

    labels = np.unique(train_y)
    transform = {k: i for i, k in enumerate(labels)}
    train_y = np.vectorize(transform.get)(train_y)
    test_y = np.vectorize(transform.get)(test_y)
    return train_X, train_y, test_X, test_y


def load_forecast_npy(name, univar=False):
    data = np.load(f'datasets/{name}.npy')
    if univar:
        data = data[: -1:]

    train_slice = slice(None, int(0.6 * len(data)))
    valid_slice = slice(int(0.6 * len(data)), int(0.8 * len(data)))
    test_slice = slice(int(0.8 * len(data)), None)

    scaler = StandardScaler().fit(data[train_slice])
    data = scaler.transform(data)
    data = np.expand_dims(data, 0)

    pred_lens = [24, 48, 96, 288, 672]
    return data, train_slice, valid_slice, test_slice, scaler, pred_lens, 0


def _get_time_features(dt):
    return np.stack([
        dt.minute.to_numpy(),
        dt.hour.to_numpy(),
        dt.dayofweek.to_numpy(),
        dt.day.to_numpy(),
        dt.dayofyear.to_numpy(),
        dt.month.to_numpy(),
        dt.weekofyear.to_numpy(),
    ], axis=1).astype(np.float32)


def load_forecast_csv(name, univar=False):
    if(name=='exchange_rate'or name=='nasdaq100_padding'):
        data = pd.read_csv(f'datasets/forecast/{name}.csv',sep=',',  parse_dates=True)
    elif(name=='NEW-DATA-1.T15'):
        data = pd.read_csv(f'datasets/forecast/{name}.csv', sep=' ', index_col='date', parse_dates=True)
    else :
        data = pd.read_csv(f'datasets/forecast/{name}.csv', index_col='date', parse_dates=True)
    data.dropna(axis=0, how='any')
    if (name == 'exchange_rate'or name=='nasdaq100_padding'):
        # s=data.index
        # dt_embed = _get_time_features(data.index)
        n_covariate_cols =0
    else:
        temp=data.index
        dt_embed = _get_time_features(data.index)
        n_covariate_cols = dt_embed.shape[-1]

    if univar:
        if name in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'):
            data = data[['OT']]
        elif name == 'electricity':
            data = data[['MT_001']]
        else:
            data = data.iloc[:, -1:]

    data = data.to_numpy()
    if name == 'ETTh1' or name == 'ETTh2':
        train_slice = slice(None, 12 * 30 * 24)
        valid_slice = slice(12 * 30 * 24, 16 * 30 * 24)
        test_slice = slice(16 * 30 * 24, 20 * 30 * 24)
    elif name == 'ETTm1' or name == 'ETTm2':
        train_slice = slice(None, 12 * 30 * 24 * 4)
        valid_slice = slice(12 * 30 * 24 * 4, 16 * 30 * 24 * 4)
        test_slice = slice(16 * 30 * 24 * 4, 20 * 30 * 24 * 4)
    else:
        train_slice = slice(None, int(0.6 * len(data)))
        valid_slice = slice(int(0.6 * len(data)), int(0.8 * len(data)))
        test_slice = slice(int(0.8 * len(data)), None)

    scaler = StandardScaler().fit(data[train_slice])
    data = scaler.transform(data)
    # if name in ('electricity'):
    #     data = np.expand_dims(data.T, -1)  # Each variable is an instance rather than a feature
    # else:
    #     data = np.expand_dims(data, 0)
    #
    data = np.expand_dims(data, 0)
    if n_covariate_cols > 0:
        dt_scaler = StandardScaler().fit(dt_embed[train_slice])
        dt_embed = np.expand_dims(dt_scaler.transform(dt_embed), 0)
        data = np.concatenate([np.repeat(dt_embed, data.shape[0], axis=0), data], axis=-1)

    if name in ('ETTh1', 'ETTh2'):
        pred_lens = [24, 48, 168, 336, 720]
    # elif name in ('electricity'):
    #     pred_lens = [24, 48, 96, 288]
    else:
        pred_lens = [24, 48, 96, 288, 672]

    return data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols


def load_anomaly(name):
    res = pkl_load(f'datasets/{name}.pkl')
    return res['all_train_data'], res['all_train_labels'], res['all_train_timestamps'], \
        res['all_test_data'], res['all_test_labels'], res['all_test_timestamps'], \
        res['delay']


def load_swat(data_root='datasets/anomaly/swat'):
    """
    Load the preprocessed SWaT anomaly split expected by train_anom.py / run_anom.py.

    The preprocessing step writes plain numeric CSV files:
    - train.csv: normal-only training rows
    - test.csv: combined normal + attack rows
    - labels.csv: binary test labels (0 = normal, 1 = attack)
    """
    root = Path(data_root)
    train_path = root / 'train.csv'
    test_path = root / 'test.csv'
    labels_path = root / 'labels.csv'

    if not train_path.exists():
        raise FileNotFoundError(f'Missing SWaT training file: {train_path}')
    if not test_path.exists():
        raise FileNotFoundError(f'Missing SWaT test file: {test_path}')
    if not labels_path.exists():
        raise FileNotFoundError(f'Missing SWaT labels file: {labels_path}')

    train = pd.read_csv(train_path).to_numpy(dtype=np.float32)
    test = pd.read_csv(test_path).to_numpy(dtype=np.float32)
    labels = pd.read_csv(labels_path).to_numpy().reshape(-1).astype(np.int64)

    if len(test) != len(labels):
        raise ValueError(
            f'SWaT test data/label length mismatch: test={len(test)} labels={len(labels)}'
        )

    return train, test, labels


def gen_ano_train_data(all_train_data):
    maxl = np.max([len(all_train_data[k]) for k in all_train_data])
    pretrain_data = []
    for k in all_train_data:
        train_data = pad_nan_to_target(all_train_data[k], maxl, axis=0)
        pretrain_data.append(train_data)
    pretrain_data = np.expand_dims(np.stack(pretrain_data), 2)
    return pretrain_data
