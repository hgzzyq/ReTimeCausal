"""数据集生成与保存 (对齐 generate.ipynb 的 generate_data)."""
import os
import torch
from .utils import simulate_dag, simulate_digraph, gen_data_given_model, mask_data


def generate_data(nodes_num, edges_num, T, max_lag, n_sample, missing_rates, device,
                  is_dag=True, type="LR", noise_type="laplace",
                  save_dir=None, idx=None):
    """生成合成时序数据集并保存.

    Args:
        nodes_num: 变量数
        edges_num: 每阶滞后图的边数
        T: 时间步
        max_lag: 最大滞后阶数
        n_sample: 样本数
        missing_rates: 缺失率列表, 如 [0.1, 0.2, 0.8]
        device: torch device
        is_dag: 是否生成 DAG (False=有向图)
        type: LR | SIN | TANH | SIGMOID
        noise_type: laplace | gaussian | uniform
        save_dir: 保存根目录 (None 则不写磁盘)
        idx: 数据集索引, 附加到目录名末尾

    Returns:
        list of (miss_data, mask_m, fulldata, W_lag, true_G)
        每个缺失率对应一组
    """
    if noise_type == "uniform":
        noise_params = [(-1.0, 1.0)] * nodes_num
    else:
        noise_params = [(0.0, 1.0)] * nodes_num

    if is_dag:
        true_G = torch.from_numpy(simulate_dag(nodes_num, edges_num)).to(device)
    else:
        true_G = torch.from_numpy(simulate_digraph(nodes_num, edges_num)).to(device)

    fulldata, epsilon, W_lag = gen_data_given_model(
        true_G, T, max_lag, n_sample, alpha=0.7,
        type=type, noise_params=noise_params, noise_type=noise_type
    )

    results = []
    for missing_rate in missing_rates:
        miss_data, mask_m = mask_data(fulldata, missing_rate, max_lag)

        if save_dir:
            if is_dag:
                folder = (f"DAG_{type}-{noise_type}-node-{nodes_num}-"
                          f"edges-{edges_num}-T-{T}-MR-{missing_rate}-"
                          f"sample-{n_sample}-lag-{max_lag}")
            else:
                folder = (f"{type}-{noise_type}-node-{nodes_num}-"
                          f"edges-{edges_num}-T-{T}-MR-{missing_rate}-"
                          f"sample-{n_sample}-lag-{max_lag}")
            if idx is not None:
                folder += f"-idx-{idx}"

            full_dir = os.path.join(save_dir, folder)
            os.makedirs(full_dir, exist_ok=True)
            torch.save(fulldata, os.path.join(full_dir, "fulldata.pt"))
            torch.save(miss_data, os.path.join(full_dir, "data.pt"))
            torch.save(mask_m, os.path.join(full_dir, "mask_m.pt"))
            torch.save(true_G, os.path.join(full_dir, "true_G.pt"))
            torch.save(W_lag, os.path.join(full_dir, "W_lag.pt"))

        results.append((miss_data, mask_m, fulldata, W_lag, true_G))

    return results
