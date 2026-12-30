"""合成时间序列数据生成核心."""
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import igraph as ig


def simulate_dag(n, s0):
    """生成随机 DAG (Erdos-Renyi + 上三角无环定向)."""
    def _graph_to_adjmat(G):
        return np.array(G.get_adjacency().data)

    G_und = ig.Graph.Erdos_Renyi(n=n, m=s0)
    B_und = _graph_to_adjmat(G_und)
    return np.triu(B_und, k=1)


def simulate_digraph(n, s0):
    """生成随机有向图 (可有环), s0 条边."""
    G_dir = ig.Graph.Erdos_Renyi(n=n, m=s0, directed=True)
    return np.array(G_dir.get_adjacency().data)


def generate_noise_params(n, default_mean=0, default_std_range=(0.5, 2)):
    """为 n 个变量生成随机噪声参数."""
    min_std, max_std = default_std_range
    stds = torch.rand(n) * (max_std - min_std) + min_std
    return [(default_mean, std.item()) for std in stds]


def generate_time_series(G, T, max_lag, type="LR", noise_params=None, noise_type="laplace"):
    """Generate time series data based on a ground truth DAG.
    
    Args:
        G (np.ndarray): [n, n] binary adjacency matrix of DAG
        T (int): Number of time steps
        tau (int): Time window for causal influence
        linear (bool): Whether the generation function is linear
        noise_params (list of tuple): List of (mean, std) for each variable's noise
    
    Returns:
        fulldata (np.ndarray): Complete time series data of shape [T, n]
        epsilon (np.ndarray): Noise matrix of shape [T, n]
    """
    # print(G)
    n = G.shape[1]
    total_time = T 
    if noise_params is None:
        if noise_type == "gaussian":
            noise_params = [(0.0, 1.0)] * n  # Default N(0,1)
        elif noise_type == "laplace":
            noise_params = [(0.0, 1.0)] * n  # Default Laplace(0,1)
        elif noise_type == "uniform":
            noise_params = [(-1.0, 1.0)] * n  # Default U(-1,1)
    fulldata = torch.zeros((total_time, n), dtype=torch.float32, device=G.device)
    epsilon = torch.zeros((total_time, n), dtype=torch.float32, device=G.device)
    
    for i in range(n):
        params = noise_params[i]
        if noise_type == 'gaussian':
            mean, std = params
            epsilon[:, i] = torch.normal(mean=mean, std=std, size=(total_time,), device=G.device)
            fulldata[0, i] = torch.normal(mean=mean, std=5, size=(1,), device=G.device)
        elif noise_type == 'laplace':
            loc, scale = params
            epsilon[:, i] = torch.distributions.Laplace(loc=loc, scale=scale).sample((total_time,)).to(G.device)
            fulldata[0, i] = torch.distributions.Laplace(loc=loc, scale=5).sample((1,)).to(G.device)
        elif noise_type == 'uniform':
            low, high = params
            epsilon[:, i] = torch.distributions.Uniform(low=low, high=high).sample((total_time,)).to(G.device)
            fulldata[0, i] = torch.distributions.Uniform(low=low, high=high).sample((1,)).to(G.device)
        # Generate time series data
    
    if type == "LR":
        fulldata[0, :] += epsilon[0]
        for i in range(1, total_time):
            for tau in range(1, max_lag+1):
                if i-tau < 0:
                    break
                fulldata[i] += fulldata[i-tau] @ G[tau-1].float()
            fulldata[i] += epsilon[i]

    elif type == "SIN":
        fulldata[0, :] = torch.sin(fulldata[0, :]) + epsilon[0]
        for i in range(1, total_time):
            for tau in range(1, max_lag+1):
                if i-tau < 0:
                    break
                # print(fulldata.shape, fulldata[i-tau].shape, G[tt-1].shape)
                fulldata[i] += torch.sin(fulldata[i-tau]) @ G[tau-1].float()
            fulldata[i] += epsilon[i]

    elif type == "TANH":
        fulldata[0, :] = torch.tanh(fulldata[0, :]) + epsilon[0]
        for i in range(1, total_time):
            for tau in range(1, max_lag+1):
                if i-tau < 0:
                    break
                fulldata[i] += torch.tanh(fulldata[i-tau]) @ G[tau-1].float()
            fulldata[i] += epsilon[i]
    return fulldata, epsilon


def gen_data_given_model(ground_truth_G, T, tau, n_sample=10, alpha=1,
                         type="LR", noise_params=None, noise_type="laplace"):
    """从多阶滞后 DAG 生成多样本数据.

    Args:
        ground_truth_G: [tau, n, n] 真值多阶滞后图 (二值)
        T: 时间步, tau: 最大滞后阶数, n_sample: 样本数
        type: LR | SIN | TANH | SIGMOID

    Returns:
        data: [n_sample, T, n], noise: [n_sample, T, n],
        W_lag: [tau, n, n] 二值真值图
    """
    n = ground_truth_G.shape[1]
    device = ground_truth_G.device
    data = torch.zeros((n_sample, T, n), dtype=torch.float32, device=device)
    noise = torch.zeros((n_sample, T, n), dtype=torch.float32, device=device)

    if type in ("LR", "SIN", "TANH", "SIGMOID", "POLY"):
        uniform_samples = torch.rand(n, n, device=device)
        weights = torch.where(uniform_samples < 0.5, 1.0, -1.0).to(device)
        weights = weights * alpha
        # weights.diagonal()[:] /= alpha / (1 - alpha)
        base_matrix = ground_truth_G * weights
        inputG = torch.zeros((tau, n, n), device=device)
        inputG[0] = base_matrix.clone()
        for k in range(1, tau):
            mask = torch.rand((n, n), device=device) >= 0.4
            inputG[k] = inputG[k - 1] * mask.float()
    else:
        inputG = ground_truth_G

    for i in range(n_sample):
        fulldata, epsilon_i = generate_time_series(
            inputG, T, tau, type, noise_params, noise_type)
        data[i] = fulldata
        noise[i] = epsilon_i

    W = torch.where(inputG != 0, 1, 0)
    return data, noise, W


def mask_data(fulldata, missing_rate=0.1, max_lag=1):
    """随机掩码模拟缺失值 (MCAR).

    Returns:
        miss_data: [n_sample, T, n] (NaN = 缺失)
        miss_matrixs: [n_sample, T, n] (True = 缺失)
    """
    n_sample, T, n = fulldata.shape
    device = fulldata.device
    num_missing = int(missing_rate * T * n)
    eligible = range(n * max_lag, T * n)
    if not 0 <= missing_rate <= 1 or num_missing > len(eligible):
        raise ValueError("Insufficient positions after the initial history")
    miss_matrixs = torch.zeros_like(fulldata, dtype=torch.bool)
    for sample in miss_matrixs:
        indices = random.sample(eligible, num_missing)
        sample.view(-1)[indices] = True
    miss_data = fulldata.masked_fill(miss_matrixs, float("nan"))
    return miss_data, miss_matrixs


class loadDataset(Dataset):
    """按批返回时序、缺失掩码、完整序列和全局样本索引。"""

    def __init__(self, data, mask, fulldata, batch_size):
        self.data = data
        self.mask = mask
        self.fulldata = fulldata
        self.batch_size = batch_size

    def __len__(self):
        return (len(self.data) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, idx):
        start = idx * self.batch_size
        end = min(start + self.batch_size, len(self.data))
        indices = torch.arange(start, end, dtype=torch.long)
        return (
            self.data[start:end].float(),
            self.mask[start:end].bool(),
            self.fulldata[start:end].float(),
            indices,
        )
