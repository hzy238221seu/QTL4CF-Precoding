# Quadratic Team Learning & Its Application for CF-mMIMO Precoding

***

## Environment
We have conducted experiments with RTX 4090 on Ubuntu 20.04 and the required Python packages are listed in *requirements.txt*. **./data/** and **./model-results/** directories are necessary to run this program.

***

## Data Generation
Generate quadratic team decision problem parameters as
> python generate_data.py --multirun dataset=precoding dataset.G=2,4,6,9 dataset.K=10,12,14,16,18,20

Then, data generated will be stored in ./data/ directory with a nested structure.

***

## Training
With **dataset.L** and **dataset.N** pairs, the model training can be started by
> python train.py --multirun dataset.L=2 dataset.N=18 dataset.K=20,18,16,14,12,10 dataset.data_root=./data/precoding save_root=./model-results/precoding train.ratio=0,0.2,0.4,0.6,0.8,1 train.sigma=0.01,0.005,0.0025,0.002,0 train.loss=team,origin

## Noticing
- We use **Hydra** to configure the setups and a basic knowledge about it is recommended.
- Everybody can use this project for arbitrary legal usages with cite our work as
> @ARTICLE{qtl2025hong,
  author={Ziyao Hong and Ting Li and Shu Xu and Chunguo Li and Dongming Wang and Xiaohu You},
  journal={submitted to IEEE Transactions on Wireless Communications},
  title={Cell-Free Distributed Precoding without Iterations on Unreliable Fronthaul by Quadratic Team Learning},
  year={2025}}
