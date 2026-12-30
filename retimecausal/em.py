import torch
import torch.nn as nn
import time


class FunctionF(nn.Module):
    def __init__(self, input_dim):
        super(FunctionF, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)


def em_imputation_quicker(data, CausalG, miss_M, models, optimizers, noise_vars, max_lag, device,
                          train=True, type="LR", noise_type="gaussian", noise_scale=0.2,
                          learn_noise=False, noise_ema_alpha=0.95,
                          noise_scale_min=1e-6, noise_scale_max=None,
                          noise_residual_clip=None, return_deterministic=False):
    """批量 EM 填补: 按时间步批量填充 + 批量 M-step 更新."""
    batch_size, T, n = data.shape
    filled_data = data.clone()
    deterministic_data = data.clone()
    parent_node = CausalG.clone()

    def clamp_noise_scale(scale):
        scale = torch.as_tensor(scale, dtype=data.dtype, device=device)
        scale = scale.clamp_min(float(noise_scale_min))
        if noise_scale_max is not None:
            scale = scale.clamp_max(float(noise_scale_max))
        return scale

    # ===== E-step: 按时间顺序批量填充缺失数据 =====
    with torch.no_grad():
        for t in range(max_lag, T):
            missing_mask_t = miss_M[:, t, :]

            if not missing_mask_t.any():
                continue

            for i in range(n):
                missing_batches = torch.nonzero(missing_mask_t[:, i], as_tuple=False).squeeze(-1)
                if len(missing_batches) == 0:
                    continue

                num_missing = len(missing_batches)
                Pa_values = torch.zeros(num_missing, n * max_lag, device=device)

                for tau in range(max_lag):
                    time_lag = t - 1 - tau
                    if time_lag >= 0:
                        parent_vals = deterministic_data[missing_batches, time_lag, :]
                        parent_mask = parent_node[tau, :, i]
                        Pa_values[:, tau * n:(tau + 1) * n] = parent_vals * parent_mask

                predictions_mean = models[i](Pa_values).squeeze()

                if type != "LR":
                    scale = clamp_noise_scale(noise_vars[i] if learn_noise else noise_scale)
                    if noise_type == "laplace":
                        eps = torch.finfo(data.dtype).eps
                        u = torch.rand(num_missing, device=device).clamp(eps, 1.0 - eps) - 0.5
                        noise = -scale * torch.sign(u) * torch.log1p(-2 * torch.abs(u))
                    elif noise_type == "gaussian":
                        noise = torch.randn(num_missing, device=device) * scale
                    elif noise_type == "uniform":
                        noise = (torch.rand(num_missing, device=device) - 0.5) * 2 * scale
                    else:
                        raise ValueError(f"Unsupported noise_type: {noise_type}")
                else:
                    noise = 0

                deterministic_data[missing_batches, t, i] = predictions_mean
                filled_data[missing_batches, t, i] = predictions_mean + noise

    if not torch.isfinite(filled_data).all():
        raise FloatingPointError("EM imputation produced NaN/Inf values before structure learning.")

    if not train:
        if return_deterministic:
            return filled_data, deterministic_data
        return filled_data

    # ===== M-step: 批量更新模型参数 =====
    for i in range(n):
        optimizer = optimizers[i]
        optimizer.zero_grad()

        valid_mask = ~miss_M[:, max_lag:, i]
        valid_indices = torch.nonzero(valid_mask, as_tuple=False)

        if len(valid_indices) == 0:
            continue

        batch_idx = valid_indices[:, 0]
        time_idx = valid_indices[:, 1] + max_lag

        num_valid = len(valid_indices)
        Pa_values = torch.zeros(num_valid, n * max_lag, device=device)

        for tau in range(max_lag):
            time_lag = time_idx - 1 - tau
            parent_vals = deterministic_data[batch_idx, time_lag, :]
            parent_mask = parent_node[tau, :, i]
            Pa_values[:, tau * n:(tau + 1) * n] = parent_vals * parent_mask

        targets = data[batch_idx, time_idx, i]
        predictions = models[i](Pa_values).squeeze()

        residuals = predictions - targets
        if learn_noise and type != "LR":
            alpha = float(noise_ema_alpha)
            alpha = min(max(alpha, 0.0), 0.999)
            residuals_detached = residuals.detach()
            current_scale = clamp_noise_scale(noise_vars[i])
            if noise_residual_clip is not None:
                clip_value = float(noise_residual_clip) * current_scale
                residuals_detached = residuals_detached.clamp(-clip_value, clip_value)

            if noise_type == "laplace":
                scale_est = torch.mean(torch.abs(residuals_detached))
            elif noise_type == "gaussian":
                scale_est = torch.sqrt(torch.mean(residuals_detached ** 2) + 1e-8)
            elif noise_type == "uniform":
                scale_est = torch.sqrt(3.0 * torch.mean(residuals_detached ** 2) + 1e-8)
            else:
                raise ValueError(f"Unsupported noise_type: {noise_type}")

            scale_est = clamp_noise_scale(scale_est)
            noise_vars[i] = clamp_noise_scale(alpha * current_scale + (1 - alpha) * scale_est)

        loss = torch.mean((predictions - targets) ** 2)
        loss.backward()
        optimizer.step()

    if return_deterministic:
        return filled_data, noise_vars, deterministic_data
    return filled_data, noise_vars

