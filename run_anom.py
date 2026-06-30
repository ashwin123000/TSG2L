# -*- coding: cp936 -*-
import torch
from torch.utils.data import TensorDataset, DataLoader
from models import joint,joint_test
import numpy as np
import argparse
import json
from pathlib import Path
import yaml


# import keras
torch.backends.cudnn.enabled = False
torch.set_printoptions(precision=8)
import matplotlib.pyplot as plt



#三个个尺度
class TSG2L:
    def __init__(
            self,
            input_dims,
            device, size_cent, size_1, epoch, epoch_1, gru_dime, a_3, c, pred_len, p_recon, p,
            multi, count, port,
        ): 

        super().__init__()
        self.lr = 0.001

        # s=24*24
        self.input_dims = input_dims
        self.device = device

        self.size_cent = size_cent
        self.size_1 = size_1
        self.epoch = epoch
        self.epoch_1 = epoch_1
        self.gru_dime = gru_dime
        self.a_3 = a_3
        self.c = c
        self.pred_len = pred_len
        self.p_recon = p_recon
        self.p = p
        self.multi = multi
        self.count = count
        self.port = port

        self.n_covars = 0
        self.max_len=1000
        self.dime=input_dims
        self.n_convars =0
        self.list_model = []
        #sin模块处定义

        self.epo =self.epoch+self.epoch_1
        self.model=joint(dimension=input_dims,dimension_nihe=input_dims-self.n_convars,a_3=self.a_3,pred_len=self.pred_len,p=self.p,
                         c=self.c,n_covars=self.n_convars,gru_dime=self.gru_dime,multi=self.multi,count=self.count, device=self.device).to(self.device)
        self.model_1= joint_test(dimension=input_dims, dimension_nihe=input_dims - self.n_convars, a_3=self.a_3,
                           pred_len=self.pred_len,  c=self.c, gru_dime=self.gru_dime,count=self.count, device=self.device).to(self.device)

        self.n_epochs = 0
        self.n_iters = 0
        self.input_dims=input_dims

    def fit(self, data):

        ############top  k处理
        data_train = torch.from_numpy(data).to(torch.float).squeeze(0).to(self.device)
        remain = data_train.shape[0] % self.port
        if (remain != 0):
            data_train = data_train[0:-remain]
        data_train = data_train.reshape(self.port, -1, data_train.shape[1])

        xf = torch.fft.rfft(data_train[:, :, self.n_convars:], dim=0)
        frequency_list = abs(xf)
        period = frequency_list.detach().cpu().numpy()
        period =np.mean(np.mean(period, axis=-1),axis=0)
        period = data_train.shape[1] // period
        period = np.unique(np.sort(period, axis=-1)[1:-1])
        temp = np.sort(period, axis=-1)

        self.size_dict=[]
        for i in range(period.shape[0]):
            if (int(period[i]) > self.c):
                self.size_dict.append(int(period[i]))

        ##################第一阶段训练##############################
        #########################################################
        epoch = 0
        pred_len = self.pred_len

        data_y = np.stack([data[i:1 + data.shape[0] + i - pred_len, ] for i in range(pred_len)], axis=1)
        data_y = data_y[pred_len - 1:]

        data_z = np.stack([data[pred_len - i - 1:data.shape[0] - i, ] for i in range(pred_len)], axis=1)
        data_z = data_z[:-(pred_len - 1)]
        data_x = data[pred_len - 1:-(pred_len - 1)]

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()

        max_size_dict = 0
        for i in range(len(self.size_dict)):
            if(self.size_dict[i]>max_size_dict): max_size_dict=self.size_dict[i]

        selected_dict = []
        self.unit = len(self.size_dict) // self.count
        for i in range(1, self.count + 1):
            selected_dict.append(i * self.unit)
        self.size_dict = selected_dict
        for e in range(self.count):
            for i in range(self.epoch):
                loss = 0
                itr = 0
                index = 0

                # self.size=self.size_cent
                self.size = self.size_dict[e]

                if (data_x.shape[0] % self.size != 0):
                    remain = data_x.shape[0] % self.size
                    input_x = data_x[0:-remain]
                else:
                    input_x = data_x
                input_x = torch.from_numpy(input_x.reshape(self.size, -1, data_x.shape[1])).to(torch.float).permute(1,
                                                                                                                    0,
                                                                                                                    2)
                indices = torch.randperm(input_x.size(1))
                input_x = input_x[:, indices]

                for k in range(input_x.shape[0]):
                    x = input_x[k]
                    window_length = self.size
                    #############################
                    x = x.reshape(-1, 1)
                    n_samples = self.multi
                    sampled_tensor = torch.zeros((window_length, n_samples, 1))
                    for j in range(n_samples):
                        if (i == 2):
                            s = 0
                        start_index = torch.randint(0, x.shape[0] - window_length + 1, (1,)).item()
                        sample = x[start_index:start_index + window_length]
                        #######################################
                        # sampled_tensor[:, j, 0] = sample.ravel()
                        ########################################
                        noise = torch.randn(sample.shape)

                        #########新加入代码
                        mask = torch.bernoulli(torch.full_like(noise, self.p_recon))
                        noise = noise * mask

                        sample_with_noise = sample + noise
                        sampled_tensor[:, j, 0] = sample_with_noise.ravel()

                    x = sampled_tensor
                    #################################
                    # x = x.unsqueeze(-1)

                    optimizer.zero_grad()
                    x_true = x.squeeze(-1).to(self.device)
                    x = x.numpy()

                    if (i == 4):
                        s = 0
                    output_1, repr = self.model(x, e)

                    loss_1 = 0
                    mse_1 = torch.nn.MSELoss()
                    loss_1 += mse_1(output_1, x_true)
                    loss_1 = loss_1.requires_grad_()
                    loss_1.backward()

                    loss += loss_1
                    itr += 1

                    optimizer.step()

                    torch.cuda.empty_cache()
            print(' trian_1:','  count:  ',e,'  ', i, ' / ', self.epo, ' loss ', loss.item() / itr)
        ##################第二阶段训练##############################
        #########################################################
        self.rep=[]
        for i in range(self.count):
            loss = 0
            itr = 0
            index = 0


            self.size = self.size_dict[i]
            # self.size=self.size_cent
            flag=False
            if (data_x.shape[0] % self.size != 0):
                pad = self.size-data_x.shape[0] % self.size
                x_pad=torch.from_numpy(data_x[-1]).unsqueeze(0).repeat(pad,1)
                input_x = torch.cat([torch.from_numpy(data_x),x_pad],dim=0)
                flag=True
            else:
                input_x = torch.from_numpy(data_x)
            input_x = input_x.reshape( self.size, -1,data_x.shape[1]).to(torch.float).permute(1, 0, 2)


            for k in range(input_x.shape[0]):
                x=input_x[k]
                window_length = self.size
                x=x.reshape(-1,1)
                x = x.numpy()
                output_1, repr = self.model(x, i)

                repr = repr.reshape(-1, self.dime, repr.shape[1])

                torch.cuda.empty_cache()
                if(k==0):
                    featu=repr.unsqueeze(0).detach()
                else:
                    featu=torch.cat([featu,repr.unsqueeze(0).detach()],dim=0)
            featu = featu.permute(1, 0, 2, 3)
            featu = featu.reshape(-1, featu.shape[2], featu.shape[3])
            if(flag==True):
                self.rep.append(featu[0:-pad])
            else:
                self.rep.append(featu)
        #########################第二阶段开始训练
        data_y=torch.from_numpy(data_y).to(torch.float).to(self.device)
        data_z=torch.from_numpy(data_z).to(torch.float).to(self.device)
        optimizer = torch.optim.Adam(self.model_1.parameters(), lr=self.lr)
        self.model_1.train()
        for i in range(self.epoch_1):
            loss = 0
            itr = 0
            index = 0
            ############第一个尺度
            #################
            for index in  range(0,self.rep[0].shape[0],self.size_1):

                optimizer.zero_grad()

                x_true=[]
                for j in range(len(self.rep)):
                    x_true.append(self.rep[j][index:index+self.size_1])
                y = data_y[index:index+self.size_1].to(self.device)  # 多变量
                z = data_z[index:index+self.size_1].to(self.device)

                flag = False
                if (index + self.size_1 > self.rep[0].shape[0]):
                    pad = index + self.size_1 - self.rep[0].shape[0]
                    for j in range(len(self.rep)):
                        x_pad = x_true[j][-1].unsqueeze(0).repeat(pad, 1,1)
                        x_true[j] = torch.cat([ x_true[j], x_pad], dim=0)
                    flag = True

                output_1,output_2, _ = self.model_1(x_true, True)

                if(flag==True):
                    output_1=output_1[0:-pad]
                    output_2 = output_2[0:-pad]
                #####################################
                drop_mask = torch.rand(output_1.size(1), device=output_1.device) > self.p
                if not drop_mask.any():
                    drop_mask[0] = True
                output_1 = output_1[:, drop_mask, :]
                y = y[:, drop_mask, :]
                #####################################
                drop_mask = torch.rand(output_2.size(1), device=output_2.device) > self.p
                if not drop_mask.any():
                    drop_mask[0] = True
                output_2 = output_2[:, drop_mask, :]
                z = z[:, drop_mask, :]
                ######################################
                loss_1 = 0
                mse_1 = torch.nn.MSELoss()
                loss_1 += mse_1(output_1,y)
                loss_1 += mse_1(output_2,z)
                loss_1 = loss_1.requires_grad_()
                loss_1.backward()

                loss += loss_1
                itr += 1

                optimizer.step()


                torch.cuda.empty_cache()
            print(' trian_2 :', i+self.epoch, ' / ', self.epo, ' loss ', loss.item() / itr)
        return self.c, max_size_dict

    def encode(self, data):

        self.model.eval()
        self.model_1.eval()

        self.rep = []
        for i in range(self.count):
            loss = 0
            itr = 0
            index = 0

            self.size = self.size_dict[i ]
            # self.size = self.size_cent

            flag=False
            if (data.shape[1] % self.size != 0):
                pad = self.size - data.shape[1] % self.size
                x_pad = torch.from_numpy(data[:,-1]).unsqueeze(1).repeat(1,pad, 1)
                input_x = torch.cat([torch.from_numpy(data), x_pad], dim=1)
                flag=True
            else:
                input_x = torch.from_numpy(data)
            temp=input_x
            input_x = input_x.reshape(input_x.shape[0],self.size, -1, input_x.shape[2]).to(torch.float).permute(0,2,1,3)


            for k in range(input_x.shape[1]):
                x = input_x[:,k]

                x=x.reshape(x.shape[0],-1,1).numpy()
                output_1, repr = self.model.parallel(x, i)
                repr = repr.reshape(-1, self.dime, repr.shape[1],repr.shape[2]).permute(2,0,1,3)
                torch.cuda.empty_cache()
                if (k == 0):
                    featu = repr.unsqueeze(1).detach()
                else:
                    featu = torch.cat([featu, repr.unsqueeze(1).detach()], dim=1)
            featu=featu.permute(0,2,1,3,4)
            featu=featu.reshape(featu.shape[0],-1,featu.shape[3],featu.shape[4])
            if(flag==True):
                self.rep.append(featu[:,0:-pad])
            else:
                self.rep.append(featu)
        max_len = self.size_1
        for index in range(0, self.rep[0].shape[1], max_len):

            x_input = []
            for j in range(len(self.rep)):
                x_input.append(self.rep[j][:,index:index + self.size_1])

            flag = False
            if (index + self.size_1 > self.rep[0].shape[1]):
                pad = index + self.size_1 - self.rep[0].shape[1]
                for j in range(len(self.rep)):
                    x_pad = x_input[j][:,-1].unsqueeze(1).repeat(1,pad, 1, 1)
                    x_input[j] = torch.cat([x_input[j], x_pad], dim=1)
                flag = True

            _,_, rep = self.model_1.parallel(x_input, False)
            if(flag==True):
                rep=rep[:,0:-pad]
            if (index == 0):
                featu_1 = rep.cpu().detach().numpy()
            else:
                featu_1= np.concatenate([featu_1,rep.cpu().detach().numpy()], axis=1)
            torch.cuda.empty_cache()

        return featu_1

    def select_numbers(self,size_dict, size, num_count):
        closest_index = None
        min_diff = float('inf')

        # 找到最接近size的数字的索引
        for i, num in enumerate(size_dict):
            diff = abs(size - num)
            if diff < min_diff:
                min_diff = diff
                closest_index = i

        # 以最接近的数字为中心，向左右等范围扩张，选择num个整数
        selected_numbers = []
        left = max(0, closest_index - num_count// 2)
        right = min(len(size_dict), closest_index + num_count // 2 + 1)
        selected_numbers.extend(size_dict[left:right])

        # 如果选取的数量不足num个，则向右扩张
        while len(selected_numbers) < num_count and right < len(size_dict):
            selected_numbers.append(size_dict[right])
            right += 1

        # 如果选取的数量仍然不足num个，则向左扩张
        while len(selected_numbers) < num_count and left > 0:
            left -= 1
            selected_numbers.insert(0, size_dict[left])

        return selected_numbers

    def output(self):
        print(' size_cent ',self.size_cent,' size_1 ',self.size_1,' epoch ',self.epoch,' epoch_1 ',self.epoch_1,' gru_dime ',self.gru_dime)
        print(' a_3: ',self.a_3,' c ',self.c,' pred_len ',self.pred_len,' p ',self.p,' multi ',self.multi,' count',self.count,' port',self.port)
        print(' self.p_recon ', self.p_recon)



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
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to a checkpoint produced by train_anom.py')
    parser.add_argument('--dataset', default=defaults.get('dataset', 'swat'), help='The dataset name')
    parser.add_argument('--dataset_sub', default=defaults.get('dataset_sub', 'machine-2-2'), help='The dataset name')
    parser.add_argument('--device', default=defaults.get('device', None),
                        help='Torch device string, e.g. cpu, cuda, cuda:0')
    parser.add_argument('--data-root', default=defaults.get('data_root', 'datasets/anomaly/swat'),
                        help='Root folder for prepared anomaly CSV files')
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
                        help='Aggregation window length')
    parser.add_argument('--pred_len', type=int, default=defaults.get('pred_len', 34),
                        help='Prediction length')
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
    parser.add_argument('--batch_size', type=int, default=defaults.get('batch_size', 100))
    parser.add_argument('--pre_len', type=int, default=defaults.get('pre_len', 100))
    parser.add_argument('--delay', type=int, default=defaults.get('delay', 7))
    return parser


if __name__ == '__main__':
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument('--config', type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()
    defaults = _load_yaml(pre_args.config)
    parser = _build_parser(defaults)
    args = parser.parse_args()

    from utils import init_dl_program
    import datautils
    import tasks
    import pandas as pd

    print('Dataset:', args.dataset)
    print('Arguments:', str(args))

    device = init_dl_program(_resolve_device_name(args), seed=args.seed, max_threads=args.max_threads)

    dataset = args.dataset.lower()
    if dataset == 'swat':
        train_data, test_data, test_label = datautils.load_swat(args.data_root)
    elif dataset in ('smd', 'smap', 'msl'):
        train_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/{args.dataset_sub}_train.csv', sep=',').to_numpy()
        test_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/{args.dataset_sub}_test.csv', sep=',').to_numpy()
        test_label = pd.read_csv(f'datasets/anomaly/{args.dataset}/{args.dataset_sub}_labels.csv', sep=',').to_numpy()
        test_label = np.any(test_label == 1, axis=1).astype(int)
    elif dataset == 'anomaly_detection_falling_people':
        train_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/train.csv', sep=',').to_numpy()
        test_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/test.csv', sep=',').to_numpy()
        train_data = train_data[:, :-1]
        test_label = test_data[:, -1]
        test_data = test_data[:, :-1]
    else:
        train_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/train.csv', sep=',').to_numpy()
        test_data = pd.read_csv(f'datasets/anomaly/{args.dataset}/test.csv', sep=',').to_numpy()
        test_label = pd.read_csv(f'datasets/anomaly/{args.dataset}/labels.csv', sep=',').to_numpy()
        test_label = np.any(test_label == 1, axis=1).astype(int)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    ckpt_cfg = checkpoint.get('config', {})
    model = TSG2L(
        input_dims=int(checkpoint.get('input_dims', train_data.shape[1])),
        device=device,
        size_cent=int(ckpt_cfg.get('size_cent', args.size_cent)),
        size_1=int(ckpt_cfg.get('size_1', args.size_1)),
        epoch=int(ckpt_cfg.get('epoch', args.epoch)),
        epoch_1=int(ckpt_cfg.get('epoch_1', args.epoch_1)),
        gru_dime=int(ckpt_cfg.get('gru_dime', args.gru_dime)),
        a_3=int(ckpt_cfg.get('a_3', args.a_3)),
        c=int(ckpt_cfg.get('c', args.c)),
        pred_len=int(ckpt_cfg.get('pred_len', args.pred_len)),
        p_recon=float(ckpt_cfg.get('p_recon', args.p_recon)),
        p=float(ckpt_cfg.get('p', args.p)),
        multi=int(ckpt_cfg.get('multi', args.multi)),
        count=int(ckpt_cfg.get('count', args.count)),
        port=int(ckpt_cfg.get('port', args.port)),
    )
    model.model.load_state_dict(checkpoint['model_state_dict'])
    model.model_1.load_state_dict(checkpoint['model_1_state_dict'])

    pre_len = int(ckpt_cfg.get('pre_len', args.pre_len))
    if checkpoint.get('pre_len_used') is not None:
        pre_len = max(pre_len, int(checkpoint['pre_len_used']))
    batchsize = int(ckpt_cfg.get('batch_size', args.batch_size))
    delay = int(ckpt_cfg.get('delay', args.delay))

    _, eval_res = tasks.eval_anomaly_detection(
        model,
        pre_len,
        batchsize,
        train_data,
        test_data,
        test_label,
        delay,
        int(checkpoint.get('c', args.c)),
    )

    print(f'Loaded checkpoint: {args.checkpoint}')
    print(f'Dataset: {args.dataset}')
    for key, value in eval_res.items():
        print(f'{key}:  {value}')


