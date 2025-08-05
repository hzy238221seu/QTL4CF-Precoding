import os
import numpy as np
from tqdm import tqdm
from pprint import pprint
from cf_tools.precoder import cascaded_precode
from cf_tools.channel_generator import generate_scenario, get_channel_realizations

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="config/data-generate", config_name="generate", version_base="1.3")
def main(cfg: DictConfig):
    pprint(cfg)
    generate(cfg)


def generate(cfg: DictConfig):
    K = cfg.dataset.K
    L = cfg.dataset.L
    N = cfg.dataset.N
    N_sim = cfg.dataset.N_sim
    N_cdf = cfg.dataset.N_cdf
    if K <= L*N:
        if cfg.dataset.name == 'precoding':
            save_name = f'N_cdf{N_cdf}N_sim{N_sim}L{cfg.dataset.G}N{int(L / cfg.dataset.G)}K{K}'
        elif cfg.dataset.name == 'simu':
            save_name = f'N_cdf{N_cdf}N_sim{N_sim}L{L}N{N}K{K}'
        if cfg.skip and os.path.exists(f'{cfg.dataset.save_root}/{save_name}.npy'):
            print('skip')
        else:
            if cfg.dataset.name == 'precoding':
                AB = np.zeros((N_cdf, N_sim, cfg.dataset.G, K, K), dtype=complex)
                B = np.zeros((N_cdf, N_sim, cfg.dataset.G, int(L / cfg.dataset.G), K), dtype=complex)
                C_benchmark = np.zeros((N_cdf, N_sim, cfg.dataset.G * K, K), dtype=complex)
            elif cfg.dataset.name == 'simu':
                AB = np.zeros((N_cdf, N_sim, L, K, K), dtype=complex)
                B = np.zeros((N_cdf, N_sim, L, N, K), dtype=complex)
                C_benchmark = np.zeros((N_cdf, N_sim, L * K, K), dtype=complex)
            for i in tqdm(range(N_cdf), desc='batch', total=N_cdf):
                next_batch = False
                while not next_batch:
                    try:
                        if cfg.dataset.name == 'precoding':
                            R = generate_scenario(K, L, cfg.dataset.region)
                            A = get_channel_realizations(R, N_sim, N, cfg.dataset.kappa)
                            ABi, Bi, Ci = cascaded_precode(A, 1e30, cfg.dataset.G, 1)
                            AB[i], B[i], C_benchmark[i] = ABi, Bi, Ci.reshape(-1, cfg.dataset.G * K, K)
                        elif cfg.dataset.name == 'simu':
                            A = (np.random.randn(N_sim, L * N, K) + 1j * np.random.randn(N_sim, L * N, K)) / np.sqrt(2)
                            ABi, Bi, Ci = cascaded_precode(A, 1e30, L, 1)
                            AB[i], B[i], C_benchmark[i] = ABi, Bi, Ci.reshape(-1, L * K, K)
                        next_batch = True
                    except:
                        pass

            np.save(os.path.join(f'{cfg.dataset.save_root}/{save_name}.npy'), AB)
            np.save(os.path.join(f'{cfg.dataset.save_root}/basic-{save_name}.npy'), B)
            np.save(os.path.join(f'{cfg.dataset.save_root}/benchmark-{save_name}.npy'), C_benchmark)
            print('done.')
    else:
        print('invalid')


if __name__ == '__main__':
    main()
