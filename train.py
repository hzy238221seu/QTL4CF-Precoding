import numpy as np
import random
import torch
import json
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import os
import sys
from pprint import pprint
import matplotlib.pyplot as plt

from qtl.net import ParallelNetworks, generate_stationary_target, team_stationary_loss, get_object_mse_ridge, cost
from qtl.data import CompositeDataset

import hydra
from omegaconf import DictConfig, OmegaConf


json_path = None


@hydra.main(config_path="config/model-train", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    if json_path is not None:
        # 使用当前cfg作为基础配置
        with open(json_path, 'r') as f:
            json_overrides = json.load(f)
        for override in json_overrides:
            new_cfg = OmegaConf.merge(cfg, override)
            pprint(dict(new_cfg))
            train(new_cfg)
    else:
        pprint(dict(cfg))
        train(cfg)


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE = {device}")


def save_acc_file(save_path, prefix=None, acc_list=None):
    filename = "%s/%s.txt" % (save_path, prefix)
    if filename:
        with open(filename, 'w') as f:
            json.dump(list(map(float, acc_list)), f)


def seed_everything():
    """
    """"""
    设置整个开发环境的seed
    :param seed:
    :param device:
    :return:
    """

    seed = 2024
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # some cudnn methods can be random even after fixing the seed
    # unless you tell it to be deterministic
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True


def train(cfg):
    K = cfg.dataset.K
    L = cfg.dataset.L
    N = cfg.dataset.N
    N_sim = cfg.dataset.N_sim
    N_cdf = cfg.dataset.N_cdf
    if K <= L * N:
        if os.path.exists(f'{cfg.dataset.data_root}/N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy'):
            save_path = f'./{cfg.save_root}/N_cdf{N_cdf}N_sim{N_sim}/L{L}/N{N}/K{K}/ratio{cfg.train.ratio}/ridge_weight{cfg.train.sigma}/loss_{cfg.train.loss}'

            if not os.path.exists(save_path):
                os.makedirs(save_path)
            with open(f'{save_path}/parameters.json', 'w', encoding='utf-8') as f:
                json.dump(OmegaConf.to_container(cfg, resolve=True), f, indent=4)
            from tqdm.auto import tqdm


            """ 04. Seed Fixed """
            seed_everything()
            """ """

            """ 06. Model Building """
            print('===> Building Model')
            model_network = ParallelNetworks(L)
            model_network.to(device)
            optimizer = optim.Adam(model_network.parameters(), lr=cfg.train.lr)
            # scheduler = MultiStepLR(optimizer, milestones=[20, 80], gamma=0.2)
            # scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
            scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5, min_lr=1e-7)
            """ """

            """ 07. Dataset """
            topology = np.random.binomial(n=1, p=cfg.train.ratio, size=(cfg.dataset.N_sim, L, L))
            trainset = CompositeDataset(cfg, topology, 'train')
            testset = CompositeDataset(cfg, topology, 'test', True)
            train_loader = DataLoader(trainset, batch_size=cfg.train.batch_size, shuffle=True)
            test_loader = DataLoader(testset, batch_size=cfg.train.batch_size)
            B = generate_stationary_target(L, K, cfg.train.batch_size, device)
            B_residual_train = generate_stationary_target(L, K, len(trainset) % cfg.train.batch_size, device)

            upper_bound, lower_bound = 0, 0
            upper_ridge, lower_ridge = 0, 0
            for batch in DataLoader(testset, batch_size=cfg.dataset.N_sim):
                inputs, outputs, basics = batch[-2*L:-L], batch[-L:], batch[2*L:3*L]
                mse_list, ridge_list = get_object_mse_ridge(inputs, outputs, basics)
                upper_bound += (mse_list.mean() / (len(testset) / cfg.dataset.N_sim))
                upper_ridge += (ridge_list.mean() / (len(testset) / cfg.dataset.N_sim))
                outputs = [torch.from_numpy(np.repeat(output.numpy().mean(axis=0, keepdims=True), cfg.dataset.N_sim, axis=0)) for output in
                           outputs]
                mse_list, ridge_list = get_object_mse_ridge(inputs, outputs, basics)
                lower_bound += (mse_list.mean() / (len(testset) / cfg.dataset.N_sim))
                lower_ridge += (ridge_list.mean() / (len(testset) / cfg.dataset.N_sim))
            upper_bound, upper_ridge, lower_bound, lower_ridge = upper_bound.item(), upper_ridge.item(), lower_bound.item(), lower_ridge.item()
            print('Upper: (mse) ', upper_bound, ', (ridge) ', upper_ridge, ', (cost) ', cost(upper_bound, upper_ridge, cfg.train.sigma), ';\n Lower: (mse) ', lower_bound, ', (ridge) ', lower_ridge, ', (cost) ', cost(lower_bound, lower_ridge, cfg.train.sigma))

            train_loss_list, train_loss_mse_list, train_loss_ridge_list, test_cost_list, test_ridge_list, test_mse_list = [], [], [], [], [], []
            best_mse, best_ridge, best_cost = np.inf, np.inf, np.inf
            if cfg.train.skip and os.path.exists(os.path.join(save_path, 'test_cost_list.txt')):
                with open(os.path.join(save_path, 'test_cost_list.txt')) as f:
                    test_cost_list = json.load(f)
                with open(os.path.join(save_path, 'test_mse_list.txt')) as f:
                    test_mse_list = json.load(f)
                with open(os.path.join(save_path, 'test_ridge_list.txt')) as f:
                    test_ridge_list = json.load(f)
                with open(os.path.join(save_path, 'train_loss_list.txt')) as f:
                    train_loss_list = json.load(f)
                with open(os.path.join(save_path, 'train_loss_mse_list.txt')) as f:
                    train_loss_mse_list = json.load(f)
                with open(os.path.join(save_path, 'train_loss_ridge_list.txt')) as f:
                    train_loss_ridge_list = json.load(f)
                best_cost = np.min(test_cost_list)
                best_mse = test_mse_list[np.argmin(test_cost_list)]
                best_ridge = test_ridge_list[np.argmin(test_cost_list)]
            else:
                """ 08. Model Training """
                for epoch in tqdm(range(cfg.train.epoch), desc='epoch', position=0):
                    model_network.train()
                    epoch_loss = []
                    epoch_loss_mse = []
                    epoch_loss_ridge = []
                    tqdm.write('================================')
                    tqdm.write(f'({cfg.train.ratio}) L {L}, N {N}, K {K}, lambda {cfg.train.sigma}; Best Cost {best_cost} Best MSE {best_mse} Best Ridge {best_ridge}')
                    tqdm.write(f'Benchmark: cost {lower_bound + cfg.train.sigma*lower_ridge} mse {lower_bound} ridge {lower_ridge}')
                    for step, batch in tqdm(enumerate(train_loader), desc='batch', leave=False,
                                            total=int(np.ceil(len(trainset) / cfg.train.batch_size)), position=1):
                        optimizer.zero_grad()
                        inputs, inputs4loss, basics = [ten.to(device) for ten in batch[:L]], [ten.to(device) for ten in batch[L:2*L]], [ten.to(device) for ten in batch[2*L:3*L]]
                        outputs = model_network(inputs)
                        loss_mse, loss_ridge = team_stationary_loss(inputs4loss, outputs, basics, B if step < int(
                            np.ceil(len(trainset) / cfg.train.batch_size)) - 1 else B_residual_train, cfg.train.loss == 'origin')
                        loss = loss_mse + cfg.train.sigma * loss_ridge
                        epoch_loss.append(loss.item())
                        epoch_loss_mse.append(loss_mse.item())
                        epoch_loss_ridge.append(loss_ridge.item())
                        loss.backward()
                        optimizer.step()
                    # scheduler.step()
                    loss_mean = np.average(epoch_loss)
                    loss_mse_mean = np.average(epoch_loss_mse)
                    loss_ridge_mean = np.average(epoch_loss_ridge)
                    train_loss_list.append(loss_mean)
                    train_loss_mse_list.append(loss_mse_mean)
                    train_loss_ridge_list.append(loss_ridge_mean)
                    tqdm.write(f'Epoch {epoch + 1} Lr {optimizer.param_groups[0]["lr"]} Loss {loss_mean} Loss_mse {loss_mse_mean} Loss_ridge {loss_ridge_mean}')

                    model_network.eval()
                    with torch.no_grad():
                        mse_list = []
                        ridge_list = []
                        for step, batch in tqdm(enumerate(test_loader), desc='test batch', leave=False,
                                                total=int(np.ceil(len(testset) / cfg.train.batch_size)), position=1):
                            inputs, inputs4loss, basics, input4obj = [ten.to(device) for ten in batch[:L]], \
                                [ten.to(device) for ten in batch[L:2 * L]], [ten.to(device) for ten in batch[2*L:3*L]], \
                                [ten.to(device) for ten in batch[-2*L:-L]]
                            outputs = model_network(inputs)
                            mse_, ridge_ = get_object_mse_ridge(input4obj, outputs, basics)
                            mse_list.append(mse_.mean().item())
                            ridge_list.append(ridge_.mean().item())
                        mse_mean = np.average(mse_list)
                        ridge_mean = np.average(ridge_list)
                        cost_mean = mse_mean + cfg.train.sigma * ridge_mean
                        test_mse_list.append(mse_mean)

                        scheduler.step(cost_mean)

                        test_ridge_list.append(ridge_mean)
                        test_cost_list.append(cost_mean)
                        tqdm.write(f'Cost {cost_mean} MSE {mse_mean} Ridge {ridge_mean}')
                        if cfg.train.save_model and epoch % (int(cfg.train.epoch/20) if cfg.train.epoch >= 20 else 1) == 0 and epoch > 0:
                            torch.save(model_network, f'{save_path}/epoch{epoch}.pt')
                        if best_cost > cost_mean:
                            best_mse = mse_mean
                            best_ridge = ridge_mean
                            best_cost = cost_mean
                            if cfg.train.save_model:
                                torch.save(model_network, f'{save_path}/best.pt')
                """ 11. Results Saving """
                save_acc_file(save_path, prefix='train_loss_list', acc_list=train_loss_list)
                save_acc_file(save_path, prefix='train_loss_mse_list', acc_list=train_loss_mse_list)
                save_acc_file(save_path, prefix='train_loss_ridge_list', acc_list=train_loss_ridge_list)
                save_acc_file(save_path, prefix='test_cost_list', acc_list=test_cost_list)
                save_acc_file(save_path, prefix='test_mse_list', acc_list=test_mse_list)
                save_acc_file(save_path, prefix='test_ridge_list', acc_list=test_ridge_list)
                """ """

            with open(os.path.join(save_path, 'results.json'), 'w') as f:
                json.dump(
                    {'benchmark': {'cost': lower_bound + cfg.train.sigma*lower_ridge, 'mse': lower_bound, 'ridge': lower_ridge},
                     'result': {'cost': best_cost, 'mse': best_mse, 'ridge': best_ridge}}, f, indent=4)
            fig1, axes = plt.subplots(1, 3, figsize=(15, 4))
            axes[0].plot(range(1, cfg.train.epoch+1), train_loss_list)
            axes[0].set_ylim(np.percentile(train_loss_list, 1), np.percentile(train_loss_list, 99))
            axes[0].set_xlabel('epoch')
            axes[0].set_ylabel('loss')
            axes[1].plot(range(1, cfg.train.epoch + 1), train_loss_mse_list)
            axes[1].set_ylim(np.percentile(train_loss_mse_list, 1), np.percentile(train_loss_mse_list, 99))
            axes[1].set_xlabel('epoch')
            axes[1].set_ylabel('loss mse')
            axes[2].plot(range(1, cfg.train.epoch + 1), train_loss_ridge_list)
            axes[2].set_ylim(np.percentile(train_loss_ridge_list, 1), np.percentile(train_loss_ridge_list, 99))
            axes[2].set_xlabel('epoch')
            axes[2].set_ylabel('loss ridge')
            plt.savefig(f'{save_path}/train.jpg')

            fig2, axes = plt.subplots(1, 3, figsize=(15, 4))
            axes[0].plot(range(1, cfg.train.epoch + 1), test_cost_list)
            axes[0].set_ylim(np.percentile(test_cost_list, 1), np.percentile(test_cost_list, 99))
            axes[0].set_xlabel('epoch')
            axes[0].set_ylabel('cost')
            axes[1].plot(range(1, cfg.train.epoch + 1), test_mse_list)
            axes[1].set_ylim(np.percentile(test_mse_list, 1), np.percentile(test_mse_list, 99))
            axes[1].set_xlabel('epoch')
            axes[1].set_ylabel('mse')
            axes[2].plot(range(1, cfg.train.epoch + 1), test_ridge_list)
            axes[2].set_ylim(np.percentile(test_ridge_list, 1), np.percentile(test_ridge_list, 99))
            axes[2].set_xlabel('epoch')
            axes[2].set_ylabel('ridge')
            plt.savefig(f'{save_path}/test.jpg')
        else:
            print(f'dataset {cfg.dataset.data_root}/N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}.npy has not been found!')
    else:
        print('invalid')


def filter_json_args(args) -> tuple:
    """从参数列表中提取并移除--json参数"""
    if "--json" not in args:
        return args, None

    json_index = args.index("--json")
    if json_index + 1 >= len(args):
        raise ValueError("Missing JSON file path after --json")

    json_path = args[json_index + 1]
    # 创建新的参数列表（排除--json和json路径）
    new_args = [arg for i, arg in enumerate(args)
               if i not in (json_index, json_index + 1)]
    return json_path


if __name__ == "__main__":
    if "--json" in sys.argv:
        json_path = filter_json_args(sys.argv[1:])
        json_index = sys.argv.index("--json")
        json_path = sys.argv[json_index + 1]
        # 移除--json参数，避免Hydra报错
        sys.argv.pop(json_index)
        sys.argv.pop(json_index)
    main()
