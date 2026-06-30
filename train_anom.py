import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import datautils
import tasks
from run_anom import TSG2L
from utils import init_dl_program


def _load_yaml(path):
    if not path:
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f'Config file must contain a mapping: {path}')
    return loaded


def _resolve_device_name(args):
    if getattr(args, 'device', None):
        return args.device
    gpu = getattr(args, 'gpu', 0)
    if isinstance(gpu, str):
        gpu = gpu.strip()
        if gpu.lower() in ('cpu', 'cpu:0'):
            return 'cpu'
        if gpu.startswith('cuda'):
            return gpu
        if gpu.isdigit():
            return f'cuda:{gpu}'
        return gpu
    return f'cuda:{int(gpu)}'


def _build_parser(defaults):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None,
                        help='Optional YAML config file with default argument values')
    parser.add_argument('--dataset', default=defaults.get('dataset', 'swat'), help='The dataset name')
    parser.add_argument('--dataset_sub', default=defaults.get('dataset_sub', 'machine-2-2'), help='The dataset name')
    parser.add_argument('--device', default=defaults.get('device', None),
                        help='Torch device string, e.g. cpu, cuda, cuda:0')
    parser.add_argument('--data-root', default=defaults.get('data_root', 'datasets/anomaly/swat'),
                        help='Root folder for prepared anomaly CSV files')
    parser.add_argument('--run_name', default=defaults.get('run_name', 'swat_run'),
                        help='The folder name used to save model checkpoints and metrics')
    parser.add_argument('--output_dir', default=defaults.get('output_dir', 'training/anomaly'),
                        help='Directory where run folders will be created')
    parser.add_argument('--checkpoint_name', default=defaults.get('checkpoint_name', 'checkpoint.pt'),
                        help='Checkpoint filename inside the run folder')
    parser.add_argument('--size_cent', type=int, default=defaults.get('size_cent', 30),
                        help='Batch size for the first stage')
    parser.add_argument('--size_1', type=int, default=defaults.get('size_1', 30),
                        help='Batch size for the second stage')
    parser.add_argument('--epoch', type=int, default=defaults.get('epoch', 6),
                        help='Number of epochs for single-scale training in the first stage')
    parser.add_argument('--epoch_1', type=int, default=defaults.get('epoch_1', 1),
                        help='Number of epochs for the second stage')
    parser.add_argument('--gru_dime', type=int, default=defaults.get('gru_dime', 150),
                        help='GRU hidden layer dimension')
    parser.add_argument('--a_3', type=int, default=defaults.get('a_3', 300),
                        help='Representation dimension')
    parser.add_argument('--c', type=int, default=defaults.get('c', 12),
                        help='Aggregation window length, should not be too large due to remainder')
    parser.add_argument('--pred_len', type=int, default=defaults.get('pred_len', 34),
                        help='Prediction length')
    parser.add_argument('--pre_len', type=int, default=defaults.get('pre_len', 100),
                        help='Downstream task data preprocessing length')
    parser.add_argument('--batch_size', type=int, default=defaults.get('batch_size', 100))
    parser.add_argument('--p_recon', type=float, default=defaults.get('p_recon', 0.5),
                        help='Noise probability for the first stage')
    parser.add_argument('--p', type=float, default=defaults.get('p', 0.5),
                        help='Mask probability for the second stage')
    parser.add_argument('--multi', type=int, default=defaults.get('multi', 3),
                        help='Number of sampling times in the first stage')
    parser.add_argument('--count', type=int, default=defaults.get('count', 3),
                        help='Must be less than epoch')
    parser.add_argument('--port', type=int, default=defaults.get('port', 20),
                        help='Number of data splits when calculating Fourier scales')
    parser.add_argument('--gpu', type=int, default=defaults.get('gpu', 0),
                        help='Legacy GPU index; use --device for an explicit torch device string')
    parser.add_argument('--seed', type=int, default=defaults.get('seed', 42), help='The random seed')
    parser.add_argument('--max-threads', type=int, default=defaults.get('max_threads', 8),
                        help='The maximum allowed number of threads used by this process')
    parser.add_argument('--delay', type=int, default=defaults.get('delay', 7),
                        help='Detection delay window used during evaluation')
    return parser


def _load_anomaly_data(args):
    dataset = args.dataset.lower()
    if dataset == 'swat':
        train_data, test_data, test_label = datautils.load_swat(args.data_root)
        dataset_sub = None
    elif dataset in ('smd', 'smap', 'msl'):
        train_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/{args.dataset_sub}_train.csv', sep=',').to_numpy()
        test_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/{args.dataset_sub}_test.csv', sep=',').to_numpy()
        test_label = pd.read_csv(f'datasets/anomaly/{args.dataset}/{args.dataset_sub}_labels.csv', sep=',').to_numpy()
        test_label = np.any(test_label == 1, axis=1).astype(int)
        dataset_sub = args.dataset_sub
    elif dataset == 'anomaly_detection_falling_people':
        train_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/train.csv', sep=',').to_numpy()
        test_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/test.csv', sep=',').to_numpy()
        train_data = train_data[:, :-1]
        test_label = test_data[:, -1]
        test_data = test_data[:, :-1]
        dataset_sub = None
    else:
        train_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/train.csv', sep=',').to_numpy()
        test_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/test.csv', sep=',').to_numpy()
        test_label = pd.read_csv(f'datasets/anomaly/{args.dataset}/labels.csv', sep=',').to_numpy()
        test_label = np.any(test_label == 1, axis=1).astype(int)
        dataset_sub = args.dataset_sub

    return train_data, test_data, test_label, dataset_sub


if __name__ == '__main__':
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--config', type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    defaults = _load_yaml(pre_args.config)
    parser = _build_parser(defaults)
    args = parser.parse_args()

    print('Dataset:', args.dataset)
    print('Arguments:', str(args))

    device = init_dl_program(_resolve_device_name(args), seed=args.seed, max_threads=args.max_threads)

    print('Loading data... ', end='')
    train_data, test_data, test_label, dataset_sub = _load_anomaly_data(args)
    print('done')

    name = args.dataset
    batchsize = args.batch_size
    pre_len = args.pre_len

    model = TSG2L(
        input_dims=train_data.shape[1],
        device=device,
        size_cent=args.size_cent,
        size_1=args.size_1,
        epoch=args.epoch,
        epoch_1=args.epoch_1,
        gru_dime=args.gru_dime,
        a_3=args.a_3,
        c=args.c,
        pred_len=args.pred_len,
        p_recon=args.p_recon,
        p=args.p,
        multi=args.multi,
        count=args.count,
        port=args.port,
    )

    t = time.time()
    c, max_size_dict = model.fit(train_data)
    t = time.time() - t

    if max_size_dict > pre_len:
        pre_len = max_size_dict

    out, eval_res = tasks.eval_anomaly_detection(model, pre_len, batchsize, train_data, test_data, test_label, args.delay, c)

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / args.checkpoint_name
    checkpoint = {
        'dataset': args.dataset,
        'dataset_sub': dataset_sub,
        'input_dims': int(train_data.shape[1]),
        'config': vars(args),
        'model_state_dict': model.model.state_dict(),
        'model_1_state_dict': model.model_1.state_dict(),
        'c': int(c),
        'max_size_dict': int(max_size_dict),
        'pre_len_used': int(pre_len),
        'size_dict': list(getattr(model, 'size_dict', [])),
    }
    torch.save(checkpoint, checkpoint_path)

    with open(run_dir / 'resolved_config.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'dataset': args.dataset,
                'dataset_sub': dataset_sub,
                'checkpoint': str(checkpoint_path),
                'config': vars(args),
                'evaluation': eval_res,
            },
            f,
            indent=2,
        )

    print(f'\nTraining time: {datetime.timedelta(seconds=t)}\n')
    print(name)
    if dataset_sub is not None:
        print(dataset_sub)
    model.output()
    print(' downstream preprocessing length len ', pre_len)
    print(batchsize)
    for key, value in eval_res.items():
        print(f'{key}:  {value}')
    print(f'Checkpoint saved to: {checkpoint_path}')
