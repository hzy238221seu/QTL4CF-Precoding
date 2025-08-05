import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
import random
from torch.utils.data import Dataset


random.seed(0)


class Team_Dataset(Dataset):
    def __init__(self, cfg, group_idx, topology, type='train', adopt_full4loss=True):
        L = cfg.dataset.L
        N = cfg.dataset.N
        K = cfg.dataset.K
        N_cdf = cfg.dataset.N_cdf
        N_sim = cfg.dataset.N_sim
        data_path = f'{cfg.dataset.data_root}/N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy'
        # NC x TS x L x K x K
        AB = np.load(data_path)
        AB_instantaneous = np.copy(AB)
        # NC x TS x L x N x K
        B = np.load(f'{cfg.dataset.data_root}/basic-N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy')[:, :, group_idx]
        data_size = AB.shape[1]
        divide_size = int(data_size // 4 * 3)
        if type == 'train':
            AB = AB[:, :divide_size]
            AB_instantaneous = AB_instantaneous[:, :divide_size]
            B = B[:, :divide_size]
        elif type == 'test':
            AB = AB[:, divide_size:]
            AB_instantaneous = AB_instantaneous[:, divide_size:]
            B = B[:, divide_size:]
        else:
            raise ValueError(f'Unknown Dataset Type: {type}')

        if len(topology.shape) == 2:
            for g_have in range(L):
                for nc in range(AB.shape[0]):
                    if topology[group_idx, g_have] == 0 and g_have != group_idx:
                        AB[nc, :, g_have] = AB[nc, :, g_have].mean(axis=0)
                    if adopt_full4loss is False:
                        AB_instantaneous[nc, :, g_have] = AB[nc, :, g_have].mean(axis=0)
        elif len(topology.shape) == 3:
            for nc in range(AB.shape[0]):
                EH_mean = AB[nc].mean(axis=0)
                for ts in range(AB.shape[1]):
                    for g_have in range(L):
                            if topology[ts, group_idx, g_have] == 0 and g_have != group_idx:
                                AB[nc, ts, g_have] = EH_mean[g_have]
                            if adopt_full4loss is False:
                                AB_instantaneous[nc, ts, g_have] = EH_mean[g_have]

        AB = AB.reshape(-1, L, K, K)
        AB_instantaneous = AB_instantaneous.reshape(-1, L, K, K)
        AB_instantaneous[:, group_idx] = np.eye(K)
        B = B.reshape(-1, N, K)

        AB = (np.concatenate((np.expand_dims(AB.real, axis=1), np.expand_dims(AB.imag, axis=1)), axis=1)).reshape(-1, 2 * L, K, K)
        AB_instantaneous = (np.concatenate((np.expand_dims(AB_instantaneous.real, axis=1), np.expand_dims(AB_instantaneous.imag, axis=1)), axis=1))
        B = (np.concatenate((np.expand_dims(B.real, axis=1), np.expand_dims(B.imag, axis=1)), axis=1))
        self.inputs = np.array(AB, dtype='float32')
        self.inputs = torch.from_numpy(self.inputs)
        self.loss_inputs = np.array(AB_instantaneous, dtype='float32')
        self.loss_inputs = torch.from_numpy(self.loss_inputs)
        self.basic = np.array(B, dtype='float32')
        self.basic = torch.from_numpy(self.basic)

    def __getitem__(self, index):
        return self.inputs[index], self.loss_inputs[index], self.basic[index]

    def __len__(self):
        return len(self.inputs)


class CompositeDataset(Dataset):
    def __init__(self, cfg, topology, type='train', benchmark=False, only_benchmark=False):
        L = cfg.dataset.L
        self.datasets = [Team_Dataset(cfg, group_idx, topology, type=type) for group_idx in range(L)] if not (benchmark and only_benchmark) else []
        self.benchmark = [SE_Dataset(cfg, group_idx, type=type) for group_idx in range(L)] if benchmark else []

    def __getitem__(self, index):
        return tuple([dataset[index][0] for dataset in self.datasets] + [dataset[index][1] for dataset in self.datasets] + [dataset[index][2] for dataset in self.datasets] + [dataset[index][0] for dataset in self.benchmark] + [dataset[index][1] for dataset in self.benchmark])

    def __len__(self):
        return len(self.datasets[0]) if len(self.datasets)>0 else len(self.benchmark[0])


class SE_Dataset(Dataset):
    def __init__(self, cfg, group_idx, type='train'):
        L = cfg.dataset.L
        N = cfg.dataset.N
        K = cfg.dataset.K
        N_cdf = cfg.dataset.N_cdf
        N_sim = cfg.dataset.N_sim
        data_path = f'{cfg.dataset.data_root}/N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy'
        # NC x TS x G x K x K
        AB = np.load(data_path)[:, :, group_idx]
        # NC x TS x G*K x K
        C_benchamark = np.load(f'{cfg.dataset.data_root}/benchmark-N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy')[:, :,
                       group_idx * K:(group_idx + 1) * K]
        # NC x TS x L x N x K
        B = np.load(f'{cfg.dataset.data_root}/basic-N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy')[:, :, group_idx]
        data_size = AB.shape[1]
        divide_size = int(data_size // 4 * 3)
        if type == 'train':
            AB = AB[:, :divide_size]
            C_benchamark = C_benchamark[:, :divide_size]
            B = B[:, :divide_size]
        elif type == 'test':
            AB = AB[:, divide_size:]
            C_benchamark = C_benchamark[:, divide_size:]
            B = B[:, divide_size:]
        else:
            raise ValueError(f'Unknown Dataset Type: {type}')

        AB = AB.reshape(-1, K, K)
        C_benchamark = C_benchamark.reshape(-1, K, K)
        B = B.reshape(-1, N, K)

        B = (np.concatenate((np.expand_dims(B.real, axis=1), np.expand_dims(B.imag, axis=1)), axis=1))
        self.basic = np.array(B, dtype='float32')
        self.basic = torch.from_numpy(self.basic)

        AB = (np.concatenate((np.expand_dims(AB.real, axis=1), np.expand_dims(AB.imag, axis=1)), axis=1))
        self.inputs = np.array(AB, dtype='float32')
        self.inputs = torch.from_numpy(self.inputs)
        C_benchamark = np.concatenate(
            (np.expand_dims(C_benchamark.real, axis=1), np.expand_dims(C_benchamark.imag, axis=1)), axis=1)
        self.targets = np.array(C_benchamark, dtype='float32')
        self.targets = torch.from_numpy(self.targets)

    def __getitem__(self, index):
        inputs = self.inputs[index]
        targets = self.targets[index]
        return inputs, targets, self.basic[index]

    def __len__(self):
        return len(self.inputs)
