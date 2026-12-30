import numpy as np
import torch
from pygam import LinearGAM
from statsmodels.stats.multitest import multipletests


def _as_bool_graph(G, device):
    if isinstance(G, torch.Tensor):
        return G.detach().to(device=device).bool()
    return torch.as_tensor(G, device=device).bool()


def _bspline_basis_1d(x, num_basis: int, degree: int = 3, eps: float = 1e-8):
    """Build a univariate open-uniform B-spline basis on the tensor device."""
    if num_basis < 1:
        raise ValueError("num_basis must be >= 1")

    x = x.reshape(-1)
    dtype = x.dtype
    device = x.device
    degree = min(degree, num_basis - 1)

    x_min = torch.min(x)
    x_max = torch.max(x)
    span = x_max - x_min
    if span <= eps:
        return torch.zeros((x.numel(), num_basis), dtype=dtype, device=device)

    x_unit = ((x - x_min) / (span + eps)).clamp(0.0, 1.0)

    if degree == 0:
        knots = torch.linspace(0.0, 1.0, num_basis + 1, dtype=dtype, device=device)
    else:
        interior_count = num_basis - degree - 1
        if interior_count > 0:
            interior = torch.linspace(
                0.0, 1.0, interior_count + 2, dtype=dtype, device=device
            )[1:-1]
            knots = torch.cat([
                torch.zeros(degree + 1, dtype=dtype, device=device),
                interior,
                torch.ones(degree + 1, dtype=dtype, device=device),
            ])
        else:
            knots = torch.cat([
                torch.zeros(degree + 1, dtype=dtype, device=device),
                torch.ones(degree + 1, dtype=dtype, device=device),
            ])

    n0 = knots.numel() - 1
    basis = torch.zeros((x_unit.numel(), n0), dtype=dtype, device=device)
    for i in range(n0):
        left = knots[i]
        right = knots[i + 1]
        if i == n0 - 1:
            active = (x_unit >= left) & (x_unit <= right)
        else:
            active = (x_unit >= left) & (x_unit < right)
        basis[:, i] = active.to(dtype)

    for k in range(1, degree + 1):
        n_funcs = knots.numel() - k - 1
        next_basis = torch.zeros((x_unit.numel(), n_funcs), dtype=dtype, device=device)
        for i in range(n_funcs):
            denom_left = knots[i + k] - knots[i]
            if denom_left > eps:
                next_basis[:, i] += ((x_unit - knots[i]) / denom_left) * basis[:, i]

            denom_right = knots[i + k + 1] - knots[i + 1]
            if denom_right > eps:
                next_basis[:, i] += (
                    (knots[i + k + 1] - x_unit) / denom_right
                ) * basis[:, i + 1]
        basis = next_basis

    basis[x_unit >= 1.0 - eps, :] = 0.0
    basis[x_unit >= 1.0 - eps, -1] = 1.0
    return basis


def gpu_cam_pruning_multilag(
    X,
    G,
    cut_off: float = 0.05,
    num_basis: int = 10,
    output: bool = False,
    ridge: float = 1e-4,
    spline_degree: int = 3,
):
    """
    GPU CAM/GAM-style pruning for multi-lag candidate graphs.

    Each candidate lagged parent is represented by a univariate B-spline
    smooth term. For every target variable, we fit one additive ridge model
    on GPU and test each parent's whole smooth-term coefficient block with
    a Wald/F test followed by Benjamini-Hochberg FDR correction.

    Args:
        X: Data [n_samples, T, n_vars] (torch.Tensor, CPU or GPU).
        G: Candidate graph [max_lag, n_vars, n_vars] (binary numpy/tensor).
        cut_off: FDR-corrected p-value threshold.
        num_basis: Number of spline basis functions per candidate parent.
        output: Whether to print debug information.
        ridge: Small ridge penalty for stable GAM-style least squares.
        spline_degree: B-spline degree, capped by num_basis - 1.

    Returns:
        final_G: [max_lag, n_vars, n_vars] numpy int array.
    """
    from scipy.stats import f as f_dist

    if not isinstance(X, torch.Tensor):
        X = torch.as_tensor(X, dtype=torch.float32)
    device = X.device
    X = X.float()
    G_bool = _as_bool_graph(G, device)

    max_lag, n_vars, _ = G_bool.shape
    n_samples, T, _ = X.shape
    if T <= max_lag:
        raise ValueError("T must be larger than max_lag for pruning.")

    X_flat = X.reshape(-1, n_vars)
    mean = X_flat.mean(dim=0, keepdim=True)
    std = X_flat.std(dim=0, keepdim=True) + 1e-8
    X_std = (X - mean) / std

    X_curr = X_std[:, max_lag:, :]
    X_lagged_list = []
    for lag in range(1, max_lag + 1):
        X_lagged_list.append(X_std[:, max_lag - lag:T - lag, :])
    X_lagged = torch.cat(X_lagged_list, dim=-1)

    y_all = X_curr.reshape(-1, n_vars)
    X_lag_flat = X_lagged.reshape(-1, n_vars * max_lag)
    n_total = y_all.shape[0]
    final_G = torch.zeros_like(G_bool, dtype=torch.bool, device=device)

    for target in range(n_vars):
        candidate_indices = []
        for lag in range(1, max_lag + 1):
            parents = torch.where(G_bool[lag - 1, :, target])[0]
            for parent in parents:
                candidate_indices.append((parent.item(), lag))

        if len(candidate_indices) == 0:
            continue

        design_parts = [torch.ones((n_total, 1), device=device, dtype=X.dtype)]
        group_slices = []
        col_start = 1

        for parent, lag in candidate_indices:
            col_idx = (lag - 1) * n_vars + parent
            basis = _bspline_basis_1d(
                X_lag_flat[:, col_idx], num_basis=num_basis, degree=spline_degree
            )
            basis = basis - basis.mean(dim=0, keepdim=True)
            basis_std = basis.std(dim=0, keepdim=True) + 1e-8
            basis = basis / basis_std
            design_parts.append(basis)
            col_end = col_start + basis.shape[1]
            group_slices.append(slice(col_start, col_end))
            col_start = col_end

        design = torch.cat(design_parts, dim=1)
        y_target = y_all[:, target]
        n_params = design.shape[1]
        df_resid = max(n_total - n_params, 1)

        XtX = design.T @ design
        penalty = torch.eye(n_params, device=device, dtype=X.dtype)
        penalty[0, 0] = 0.0
        XtX_reg = XtX + ridge * n_total * penalty
        Xty = design.T @ y_target

        try:
            beta = torch.linalg.solve(XtX_reg, Xty)
        except Exception:
            beta = torch.linalg.lstsq(XtX_reg, Xty).solution[:n_params]

        residuals = y_target - design @ beta
        sigma2 = residuals.pow(2).sum() / df_resid

        try:
            XtX_inv = torch.linalg.inv(XtX_reg)
        except Exception:
            XtX_inv = torch.linalg.pinv(XtX_reg)

        p_values = []
        for group_slice in group_slices:
            beta_group = beta[group_slice]
            cov_group = sigma2 * XtX_inv[group_slice, group_slice]
            cov_group = cov_group + 1e-8 * torch.eye(
                cov_group.shape[0], device=device, dtype=X.dtype
            )
            try:
                solved = torch.linalg.solve(cov_group, beta_group)
            except Exception:
                solved = torch.linalg.pinv(cov_group) @ beta_group

            q = beta_group.numel()
            f_stat = (beta_group @ solved).clamp_min(0.0) / max(q, 1)
            if not torch.isfinite(f_stat):
                p_values.append(1.0)
            else:
                p_values.append(float(f_dist.sf(f_stat.detach().cpu().item(), q, df_resid)))

        reject, p_corrected, _, _ = multipletests(p_values, alpha=cut_off, method="fdr_bh")

        for keep, p_corr, (parent, lag) in zip(reject, p_corrected, candidate_indices):
            if keep:
                final_G[lag - 1, parent, target] = True
            if output:
                print(
                    f"target={target}, parent={parent}, lag={lag}, "
                    f"p_adj={p_corr:.4g}, keep={bool(keep)}"
                )

    return final_G.detach().cpu().numpy().astype(int)


def cam_pruning_multilag(X, G, output=False, cut_off=0.05, num_basis=10, cv_folds=3):
    """
    基于 GAM/CAM 的多阶滞后图剪枝 (CPU).

    Args:
        X: 数据 [n_samples, T, n_vars]
        G: 候选图 [max_lag, n_vars, n_vars] (二值, numpy or torch)
        output: 是否打印调试信息
        cut_off: FDR 校正后的 p 值截断阈值
        num_basis: GAM 样条基函数数
        cv_folds: 交叉验证折数

    Returns:
        final_G: [max_lag, n_vars, n_vars] numpy array
    """
    max_lag, n_vars, _ = G.shape
    n_samples, T, _ = X.shape
    final_G = np.zeros_like(G, dtype=int)

    X_std = X.cpu().numpy() if isinstance(X, torch.Tensor) else X

    X_curr = X_std[:, max_lag:, :]
    X_prev_list = []
    for lag in range(1, max_lag + 1):
        X_prev_list.append(X_std[:, max_lag - lag: T - lag, :])
    X_prev = np.concatenate(X_prev_list, axis=-1)

    X_prev = X_prev.reshape(-1, X_prev.shape[-1])
    X_curr = X_curr.reshape(-1, n_vars)

    for target in range(n_vars):
        parents_all_lags = []
        for lag in range(1, max_lag + 1):
            parents = np.where(G[lag - 1, :, target])[0]
            parents_all_lags.extend([(p, lag) for p in parents])

        if not parents_all_lags:
            continue

        parent_features = []
        for (p, lag) in parents_all_lags:
            start_idx = (lag - 1) * n_vars + p
            parent_features.append(X_prev[:, start_idx])

        parent_features = np.column_stack(parent_features)
        parent_features = np.hstack([np.ones((parent_features.shape[0], 1)), parent_features])

        try:
            lam = np.logspace(-5, 5, 50)
            gam = LinearGAM(n_splines=num_basis)
            gam.gridsearch(parent_features, X_curr[:, target], lam=lam, cv=cv_folds)
        except Exception:
            gam = LinearGAM(n_splines=num_basis, lam=0.6).fit(parent_features, X_curr[:, target])

        p_values = gam.statistics_['p_values'][1:]
        _, pvals_corrected, _, _ = multipletests(p_values, alpha=cut_off, method='fdr_bh')

        for idx, (p, lag) in enumerate(parents_all_lags):
            if pvals_corrected[idx] < cut_off:
                final_G[lag - 1, p, target] = 1

    return final_G


def graph_prunned_by_coef_multilag(X, g, threshold=0.1):
    """
    基于回归系数的多阶滞后图剪枝 (线性).

    Args:
        X: [n_sample, T, n]
        g: 候选图 [max_lag, n, n] (torch tensor, 二值)
        threshold: 系数绝对值阈值

    Returns:
        prunned_G: [max_lag, n, n]
    """
    max_lag, n_vars, _ = g.shape
    n_sample, T, _ = X.shape
    prunned_G = g.clone()

    X_target = X[:, max_lag:, :]
    X_lagged_list = []
    for lag in range(1, max_lag + 1):
        X_lagged_list.append(X[:, max_lag - lag:T - lag, :])

    for i in range(n_vars):
        parents_all_lags = []
        for lag in range(max_lag):
            parents_lag = torch.nonzero(g[lag, :, i], as_tuple=True)[0].tolist()
            parents_all_lags.extend([(p, lag) for p in parents_lag])

        if not parents_all_lags:
            continue

        X_design_parts = [torch.ones((X_target.shape[0], X_target.shape[1], 1), device=X.device)]
        for p, lag in parents_all_lags:
            X_design_parts.append(X_lagged_list[lag][:, :, p:p + 1])

        try:
            X_design = torch.cat(X_design_parts, dim=2)
        except RuntimeError:
            continue

        Y = X_target[:, :, i]

        XTX = torch.bmm(X_design.transpose(1, 2), X_design)
        XTY = torch.bmm(X_design.transpose(1, 2), Y.unsqueeze(-1))

        try:
            beta = torch.linalg.solve(XTX, XTY)
        except Exception:
            beta = torch.linalg.lstsq(XTX, XTY).solution

        beta_parents = beta[:, 1:, :].squeeze(-1)
        mean_abs_beta = beta_parents.abs().mean(dim=0)

        for idx, (p, lag) in enumerate(parents_all_lags):
            if mean_abs_beta[idx] < threshold:
                prunned_G[lag, p, i] = 0

    return prunned_G


def new_pruning_V2_multilag_GPU(
    X,
    G,
    cut_off: float = 0.05,
    *,
    output: bool = False
):
    """
    基于 GPU 岭回归 + FDR 校正的非线性图剪枝.

    Args:
        X: [n_samples, T, n_vars] (GPU torch.Tensor)
        G: [max_lag, n_vars, n_vars] (numpy or torch, binary)
        cut_off: FDR 校正后 p 值阈值
        output: 是否打印调试信息

    Returns:
        final_G: [max_lag, n_vars, n_vars] numpy int array
    """
    from scipy.stats import t as t_dist

    device = X.device
    max_lag = G.shape[0]
    n_vars = G.shape[2]
    n_samples, T, _ = X.shape

    X_flat = X.reshape(-1, n_vars)
    mean = X_flat.mean(dim=0, keepdim=True)
    std = X_flat.std(dim=0, keepdim=True) + 1e-8
    X_std = (X - mean) / std
    X_std = X_std.float()

    X_curr = X_std[:, max_lag:, :]
    X_lagged_list = []
    for lag in range(1, max_lag + 1):
        X_lagged_list.append(X_std[:, max_lag - lag: T - lag, :])
    X_lagged = torch.cat(X_lagged_list, dim=-1)

    y = X_curr.reshape(-1, n_vars)
    X_lag_flat = X_lagged.reshape(-1, n_vars * max_lag)

    N_total = y.shape[0]
    final_G = np.zeros_like(G, dtype=bool)

    for target in range(n_vars):
        candidate_indices = []
        for lag in range(1, max_lag + 1):
            parents = torch.where(torch.tensor(G[lag - 1, :, target]))[0]
            for p in parents:
                candidate_indices.append((p.item(), lag))

        if len(candidate_indices) == 0:
            continue

        cols = [torch.ones(N_total, device=device)]
        feature_names = []
        for p, lag in candidate_indices:
            col_idx = (lag - 1) * n_vars + p
            cols.append(X_lag_flat[:, col_idx])
            feature_names.append((p, lag))

        X_parents = torch.stack(cols, dim=1)
        lam_ridge = 1.0
        y_target = y[:, target]

        XtX = X_parents.T @ X_parents
        XtX.diagonal().add_(lam_ridge * N_total)
        Xty = X_parents.T @ y_target

        try:
            beta = torch.linalg.solve(XtX, Xty)
        except Exception:
            beta = torch.linalg.lstsq(X_parents, y_target).solution[:XtX.shape[0]]

        residuals = y_target - X_parents @ beta
        rss = residuals.pow(2).sum()
        sigma2 = rss / (N_total - X_parents.shape[1])

        try:
            XtX_inv = torch.inverse(XtX)
            var_beta = sigma2 * XtX_inv.diagonal()
        except Exception:
            var_beta = sigma2 * (X_parents.T @ X_parents).pinverse().diagonal()

        se_beta = var_beta.sqrt()
        t_stats = beta[1:] / (se_beta[1:] + 1e-8)
        p_values = 2 * t_dist.sf(torch.abs(t_stats).cpu().numpy(), df=N_total - X_parents.shape[1])

        reject, p_corrected, _, _ = multipletests(p_values, alpha=cut_off, method='fdr_bh')

        for i, (p, lag) in enumerate(feature_names):
            if reject[i]:
                final_G[lag - 1, p, target] = 1

    return final_G.astype(int)
