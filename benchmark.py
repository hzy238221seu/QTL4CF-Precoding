import os
import json
import hydra
import torch
import numpy as np
from pprint import pprint
from qtl.data import CompositeDataset
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from qtl.net import get_object_mse_ridge


@hydra.main(config_path="config/model-train", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    get_benchmark(cfg)


def merge_benchmark_data(excel_data, benchmark_data):
    for ridge_weight in benchmark_data:
        for setup in benchmark_data[ridge_weight]:
            for k in benchmark_data[ridge_weight][setup]:
                for ratio in benchmark_data[ridge_weight][setup][k]:
                    excel_data[ridge_weight][setup][k][ratio]['RCT'] = benchmark_data[ridge_weight][setup][k][ratio].get('RCT')
                    excel_data[ridge_weight][setup][k][ratio]['LTMMSE'] = benchmark_data[ridge_weight][setup][k][ratio].get('LTMMSE')
                    excel_data[ridge_weight][setup][k][ratio]['LSFP'] = benchmark_data[ridge_weight][setup][k][ratio].get('LSFP')


def get_benchmark(cfg):
    pprint(dict(cfg))
    if os.path.exists('benchmark.json'):
        with open('benchmark.json', encoding='utf-8') as f:
            store = json.load(f)
        if 'L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N) in store['0']:
            if str(cfg.dataset.K) in store['0']['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)]:
                if str(cfg.train.ratio) in store['0']['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)][str(cfg.dataset.K)]:
                    if 'RCT' in store['0']['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)][str(cfg.dataset.K)][str(cfg.train.ratio)]:
                        if store['0']['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)][str(cfg.dataset.K)][str(cfg.train.ratio)]['RCT'] is not None:
                            return
    L = cfg.dataset.L
    topology = np.random.binomial(n=1, p=cfg.train.ratio, size=(cfg.dataset.N_sim, cfg.dataset.L, cfg.dataset.L))
    testset = CompositeDataset(cfg, topology, 'test', True)
    mse_ltmmse, mse_lsfp, mse_rct = 0, 0, 0
    for batch in DataLoader(testset, batch_size=cfg.dataset.N_sim):
        basics, inputs_perfect, decision_perfect = batch[2*L:3*L], batch[-2*L:-L], batch[-L:]
        # RCT
        decision_rct = [torch.from_numpy(np.repeat(output.numpy().mean(axis=0, keepdims=True), cfg.dataset.N_sim, axis=0)) \
                        if np.random.uniform(0, 1) > cfg.train.ratio else output for output in decision_perfect]
        mse_list_rct, _ = get_object_mse_ridge(inputs_perfect, decision_rct, basics)
        mse_rct += (mse_list_rct.mean() / (len(testset) / cfg.dataset.N_sim))
        # LTMMSE
        decision_ltmmse = [torch.from_numpy(np.repeat(output.numpy().mean(axis=0, keepdims=True), cfg.dataset.N_sim, axis=0)) for output in
                   decision_perfect]
        mse_list_ltmmse, _ = get_object_mse_ridge(inputs_perfect, decision_ltmmse, basics)
        mse_ltmmse += (mse_list_ltmmse.mean() / (len(testset) / cfg.dataset.N_sim))
        # LSFP
        decision_lsfp = [torch.from_numpy(output.numpy() * np.array([np.eye(cfg.dataset.K), np.zeros((cfg.dataset.K, cfg.dataset.K))], dtype='float32')) for output in
                   decision_ltmmse]
        mse_list_lsfp, _ = get_object_mse_ridge(inputs_perfect, decision_lsfp, basics)
        mse_lsfp += (mse_list_lsfp.mean() / (len(testset) / cfg.dataset.N_sim))
    mse_ltmmse, mse_lsfp, mse_rct = mse_ltmmse.item(), mse_lsfp.item(), mse_rct.item()
    
    ridge_weight_list = ['0', '0.002', '0.0025', '0.005', '0.01']
    scenario_list = [('2', '18'), ('4', '9'), ('6', '6'), ('9', '4')]
    user_list = ['10', '12', '14', '16', '18', '20']
    ratio_list = ['0', '0.2', '0.4', '0.6', '0.8', '1']
    
    excel_data = {ridge_weight: {'L' + setup[0] + 'N' + setup[1]:
                     {k: {ratio: {'RCT': None, 'LTMMSE': None, 'LSFP': None} for ratio in ratio_list} for k in
                      user_list}
                 for setup in scenario_list} for ridge_weight in ridge_weight_list}

    if os.path.exists('benchmark.json'):
        with open('benchmark.json', encoding='utf-8') as f:
            store = json.load(f)
        merge_benchmark_data(excel_data, store)
    for ridge_weight in ridge_weight_list:
        excel_data[ridge_weight]['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)][str(cfg.dataset.K)][str(cfg.train.ratio)]['RCT'] = mse_rct
        excel_data[ridge_weight]['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)][str(cfg.dataset.K)][str(cfg.train.ratio)]['LTMMSE'] = mse_ltmmse
        excel_data[ridge_weight]['L'+str(cfg.dataset.L)+'N'+str(cfg.dataset.N)][str(cfg.dataset.K)][str(cfg.train.ratio)]['LSFP'] = mse_lsfp
    
    with open('benchmark.json', 'w', encoding='utf-8') as f:
        json.dump(excel_data, f, indent=4)
        
    print('done.')


if __name__ == '__main__':
    main()
    