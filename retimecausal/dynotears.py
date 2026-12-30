import torch
import torch.nn.functional as F
import torch.nn as nn
from sklearn.kernel_approximation import RBFSampler


def dynotears(
    data: torch.Tensor,
    lambda_a: float = 0.1,
    max_lag: int = 1,
    max_iter: int = 100,
    a_threshold: float = 0.0,
    lr: float = 0.01
) -> torch.Tensor:
    """
    线性 DYNOTEARS: 稀疏回归用于多变量时序因果发现.

    Args:
        data: [n_sample, T, n_vars]
        lambda_a: L1 正则化强度
        max_lag: 最大滞后阶数
        max_iter: 最大迭代次数
        a_threshold: 边权重阈值
        lr: 学习率

    Returns:
        A: [max_lag, n_vars, n_vars]
    """
    n_sample, T, n_vars = data.shape

    X = data[:, max_lag:, :].reshape(-1, n_vars)
    Xlags_list = []
    for lag in range(1, max_lag + 1):
        Xlags = data[:, max_lag - lag:T - lag, :].reshape(-1, n_vars)
        Xlags_list.append(Xlags)

    A_list = []
    for _ in range(max_lag):
        A = torch.zeros((n_vars, n_vars), requires_grad=True, device=data.device)
        A_list.append(A)

    optimizer = torch.optim.Adam(A_list, lr=lr)

    def compute_loss(X, Xlags_list, A_list):
        pred = torch.zeros_like(X)
        for lag in range(max_lag):
            pred += Xlags_list[lag] @ A_list[lag]
        loss = 0.5 * F.mse_loss(pred, X, reduction='sum') / X.shape[0]
        l1_penalty = sum(lambda_a * torch.sum(torch.abs(A_list[lag])) for lag in range(max_lag))
        return loss + l1_penalty

    patience = 10
    best_loss = float('inf')
    no_improve_count = 0
    delta = 1e-4

    for iteration in range(max_iter):
        optimizer.zero_grad()
        loss = compute_loss(X, Xlags_list, A_list)
        loss.backward()
        optimizer.step()

        if loss < best_loss and best_loss - loss > delta:
            best_loss = loss
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                break

    with torch.no_grad():
        for lag in range(max_lag):
            A_list[lag] = torch.where(
                torch.abs(A_list[lag]) > a_threshold,
                A_list[lag],
                torch.zeros_like(A_list[lag])
            )

    return torch.stack(A_list, dim=0).detach()


def modified_dynotears_nonlinear(
    data: torch.Tensor,
    lambda_a: float = 0.1,
    max_lag: int = 1,
    max_iter: int = 100,
    a_threshold: float = 0.0,
    lr: float = 0.01,
    gamma: float = 1.0,
    n_components: int = 100,
    early_stop: bool = True
) -> torch.Tensor:
    """
    非线性 DYNOTEARS (修正版): 使用 RFF 核近似, 对每组高维权重独立施加 L1 正则化.

    Args:
        data: [n_sample, T, n_vars]
        lambda_a: L1 正则化强度
        max_lag: 最大滞后阶数
        max_iter: 最大迭代次数
        a_threshold: 边权重阈值
        lr: 学习率
        gamma: RBF 核 gamma
        n_components: RFF 高维特征数
        early_stop: 是否早停

    Returns:
        A: [max_lag, n_vars, n_vars]
    """
    n_sample, T, n_vars = data.shape
    if not torch.isfinite(data).all():
        bad_count = torch.numel(data) - torch.isfinite(data).sum().item()
        raise FloatingPointError(
            f"modified_dynotears_nonlinear received {bad_count} non-finite values. "
            "Check imputation/noise generation before RBFSampler."
        )

    X = data[:, max_lag:, :].reshape(-1, n_vars)
    Xlags_list = []
    for lag in range(1, max_lag + 1):
        Xlags = data[:, max_lag - lag:T - lag, :].reshape(-1, n_vars)
        Xlags_list.append(Xlags)

    rbf = RBFSampler(gamma=gamma, n_components=n_components, random_state=42)
    Zlags_list = [rbf.fit_transform(Xlags.cpu()) for Xlags in Xlags_list]

    Phi = torch.tensor(rbf.random_weights_, dtype=torch.float32, device=data.device)
    Zlags_list = [torch.tensor(Zlags, dtype=torch.float32, device=data.device) for Zlags in Zlags_list]

    W_high_list = []
    for _ in range(max_lag):
        with torch.random.fork_rng():
            torch.manual_seed(42)
            W_high = torch.empty(n_components, n_vars, device=data.device)
            nn.init.xavier_uniform_(W_high, gain=nn.init.calculate_gain('linear'))
            W_high = torch.nn.Parameter(W_high, requires_grad=True)
            W_high_list.append(W_high)

    optimizer = torch.optim.Adam(W_high_list, lr=lr)

    def compute_loss(X, Zlags_list, W_high_list):
        pred = torch.zeros_like(X)
        for lag in range(max_lag):
            pred += Zlags_list[lag] @ W_high_list[lag]
        mse_loss = 0.5 * F.mse_loss(pred, X, reduction='sum') / X.shape[0]
        l1_penalty = sum(lambda_a * torch.sum(torch.abs(W_high_list[lag])) for lag in range(max_lag))
        return mse_loss + l1_penalty

    patience = 10
    best_loss = float('inf')
    no_improve_count = 0
    delta = 1e-4

    for iteration in range(max_iter):
        optimizer.zero_grad()
        loss = compute_loss(X, Zlags_list, W_high_list)
        loss.backward()
        optimizer.step()

        if loss < best_loss and best_loss - loss > delta:
            best_loss = loss
            no_improve_count = 0
        elif early_stop:
            no_improve_count += 1
            if no_improve_count >= patience:
                break

    A_list = []
    with torch.no_grad():
        for lag in range(max_lag):
            A_lag = Phi @ W_high_list[lag]
            A_lag = torch.where(torch.abs(A_lag) > a_threshold, A_lag, torch.zeros_like(A_lag))
            A_list.append(A_lag)

    return torch.stack(A_list, dim=0).detach()
