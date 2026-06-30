import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


LABEL_NORMAL_TOKENS = {
    'normal',
    '0',
    '0.0',
    'normal/attack',
    'normal attack',
}
LABEL_ATTACK_TOKENS = {
    'attack',
    '1',
    '1.0',
    'anomaly',
    'anomalous',
}


def _read_sheet(path):
    return pd.read_excel(path, header=None)


def _normalize_label_value(value):
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    return text


def _looks_like_timestamp_column(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if series.dtype != object:
        return False
    parsed = pd.to_datetime(series, errors='coerce', dayfirst=True)
    return parsed.notna().mean() >= 0.8


def _looks_like_label_column(series):
    values = series.map(_normalize_label_value)
    values = values.dropna().unique().tolist()
    if not values:
        return False
    unique_values = set(values)
    return unique_values.issubset(LABEL_NORMAL_TOKENS | LABEL_ATTACK_TOKENS)


def _extract_frame(path, expect_label=False):
    df = _read_sheet(path)
    timestamps = None
    labels = None

    if df.shape[1] < 2:
        raise ValueError(f'{path} does not contain enough columns to form SWaT features.')

    first_col = df.iloc[:, 0]
    if _looks_like_timestamp_column(first_col):
        timestamps = pd.to_datetime(first_col, errors='coerce', dayfirst=True)
        df = df.iloc[:, 1:]

    last_col = df.iloc[:, -1]
    if _looks_like_label_column(last_col):
        labels = last_col.map(_normalize_label_value)
        df = df.iloc[:, :-1]
    elif expect_label:
        numeric_last = pd.to_numeric(last_col, errors='coerce')
        numeric_values = numeric_last.dropna().unique().tolist()
        if numeric_values and set(numeric_values).issubset({0, 1}):
            labels = numeric_last.astype('Int64').astype(str)
            df = df.iloc[:, :-1]

    feature_df = df.apply(pd.to_numeric, errors='coerce')
    if feature_df.isna().any().any():
        bad = int(feature_df.isna().sum().sum())
        raise ValueError(f'Found {bad} non-numeric or missing feature values in {path}')

    feature_df.columns = [f'f{i}' for i in range(feature_df.shape[1])]
    return feature_df, labels, timestamps


def _labels_to_binary(labels):
    normalized = labels.map(_normalize_label_value)
    binary = []
    for value in normalized:
        if value in LABEL_NORMAL_TOKENS:
            binary.append(0)
        elif value in LABEL_ATTACK_TOKENS:
            binary.append(1)
        else:
            raise ValueError(f'Unexpected SWaT label value: {value!r}')
    return np.asarray(binary, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description='Prepare SWaT anomaly detection CSV files.')
    parser.add_argument('--normal-xlsx', default='SWaT_Dataset_Normal_v1_wo_header.xlsx',
                        help='Path to the SWaT normal spreadsheet')
    parser.add_argument('--attack-xlsx', default='SWaT_Dataset_Attack_v0_wo_header.xlsx',
                        help='Path to the SWaT attack spreadsheet')
    parser.add_argument('--output-dir', default='datasets/anomaly/swat',
                        help='Directory where prepared CSV files will be written')
    args = parser.parse_args()

    normal_path = Path(args.normal_xlsx)
    attack_path = Path(args.attack_xlsx)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    normal_df, normal_labels, normal_timestamps = _extract_frame(normal_path, expect_label=False)
    attack_df, attack_labels, attack_timestamps = _extract_frame(attack_path, expect_label=True)

    if normal_df.shape[1] != attack_df.shape[1]:
        raise ValueError(
            f'Normal and attack SWaT feature counts do not match: '
            f'{normal_df.shape[1]} vs {attack_df.shape[1]}'
        )

    feature_columns = list(normal_df.columns)
    attack_df = attack_df[feature_columns]

    if normal_labels is not None:
        normal_binary = _labels_to_binary(normal_labels)
        if int(normal_binary.sum()) != 0:
            print(
                f'Warning: normal file contains {int(normal_binary.sum())} non-normal rows; '
                'keeping only normal rows.'
            )
            keep = normal_binary == 0
            normal_df = normal_df.loc[keep].reset_index(drop=True)
            if normal_timestamps is not None:
                normal_timestamps = normal_timestamps.loc[keep].reset_index(drop=True)

    if attack_labels is None:
        raise ValueError('Attack file must include a label column.')

    attack_binary = _labels_to_binary(attack_labels)

    scaler = StandardScaler()
    scaler.fit(normal_df.to_numpy(dtype=np.float32))

    train_scaled = scaler.transform(normal_df.to_numpy(dtype=np.float32)).astype(np.float32)
    test_scaled = scaler.transform(attack_df.to_numpy(dtype=np.float32)).astype(np.float32)

    train_df = pd.DataFrame(train_scaled, columns=feature_columns)
    test_df = pd.DataFrame(test_scaled, columns=feature_columns)
    labels_df = pd.DataFrame({'label': attack_binary.astype(np.int64)})

    train_df.to_csv(output_dir / 'train.csv', index=False)
    test_df.to_csv(output_dir / 'test.csv', index=False)
    labels_df.to_csv(output_dir / 'labels.csv', index=False)

    if normal_timestamps is not None:
        pd.DataFrame({'timestamp': normal_timestamps.astype(str)}).to_csv(
            output_dir / 'train_timestamps.csv',
            index=False,
        )
    if attack_timestamps is not None:
        pd.DataFrame({'timestamp': attack_timestamps.astype(str)}).to_csv(
            output_dir / 'test_timestamps.csv',
            index=False,
        )

    with open(output_dir / 'scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    metadata = {
        'source_normal_xlsx': str(normal_path),
        'source_attack_xlsx': str(attack_path),
        'feature_columns': feature_columns,
        'train_rows': int(train_df.shape[0]),
        'test_rows': int(test_df.shape[0]),
        'attack_rows': int(attack_binary.shape[0]),
        'attack_rate': float(attack_binary.mean()),
        'scaler': 'StandardScaler',
        'label_mapping': {'normal': 0, 'attack': 1},
        'headerless_input': True,
    }
    with open(output_dir / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print(f'Wrote prepared SWaT data to: {output_dir}')
    print(f'  train.csv rows: {train_df.shape[0]}')
    print(f'  test.csv rows:  {test_df.shape[0]}')
    print(f'  positive labels: {int(attack_binary.sum())}')


if __name__ == '__main__':
    main()
