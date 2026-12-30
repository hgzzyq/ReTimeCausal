import torch
import numpy as np


def count_accuracy_dig(B_true, B) -> dict:
    """计算有向图的 FDR/TPR/FPR/SHD."""
    d = B_true.shape[0]

    B_true = B_true.long()
    B = B.long()

    def count_edges(mat):
        edges = torch.nonzero(mat).t()
        return edges.cpu().numpy() if edges.numel() else np.array([], dtype=int).reshape(2, 0)

    true_edges = count_edges(B_true)
    true_set = set(map(tuple, true_edges.T))
    cond_size = true_edges.shape[1]

    pred_edges = count_edges(B)
    pred_set = set(map(tuple, pred_edges.T))
    pred_size = pred_edges.shape[1]

    true_pos = len(true_set & pred_set)
    false_pos = len(pred_set - true_set)

    fdr = false_pos / max(pred_size, 1) if pred_size > 0 else 0.0
    tpr = true_pos / max(cond_size, 1) if cond_size > 0 else 0.0
    total_possible_edges = d * d  # Self-lags are eligible.
    fpr = false_pos / max(total_possible_edges - cond_size, 1) if (total_possible_edges - cond_size) > 0 else 0.0
    shd = len(true_set.symmetric_difference(pred_set))

    return {
        'fdr': fdr,
        'tpr': tpr,
        'fpr': fpr,
        'shd': shd,
        'pred_size': pred_size
    }


def calculate_f1_score(true_graph, pred_graph):
    """计算二值因果图的 F1 分数."""
    true_graph, pred_graph = true_graph.bool(), pred_graph.bool()
    TP = torch.sum(true_graph & pred_graph)
    FP = torch.sum(pred_graph & ~true_graph)
    FN = torch.sum(~pred_graph & true_graph)

    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    return f1, precision, recall


def calculate_f1_score_multilag(true_graphs, pred_graphs):
    """计算多阶滞后因果图的整体 F1 分数."""
    true_flat = true_graphs.reshape(-1).bool()
    pred_flat = pred_graphs.reshape(-1).bool()

    TP = torch.sum(true_flat & pred_flat)
    FP = torch.sum(pred_flat & ~true_flat)
    FN = torch.sum(~pred_flat & true_flat)

    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

    return f1.item(), precision.item(), recall.item()


def count_accuracy_multilag(B_true: torch.Tensor, B_pred: torch.Tensor) -> dict:
    """计算多阶滞后因果图的结构指标."""
    assert B_true.shape == B_pred.shape
    L, d, _ = B_true.shape

    B_true = B_true.long()
    B_pred = B_pred.long()

    def count_edges(mat_3d):
        edges = []
        for lag in range(L):
            lag_edges = torch.nonzero(mat_3d[lag], as_tuple=False)
            for (i, j) in lag_edges:
                edges.append((lag, i.item(), j.item()))
        return set(edges)

    true_set = count_edges(B_true)
    pred_set = count_edges(B_pred)

    cond_size = len(true_set)
    pred_size = len(pred_set)

    true_pos = len(true_set & pred_set)
    false_pos = len(pred_set - true_set)

    total_possible_edges = L * d * d  # Self-lags are eligible.

    fdr = false_pos / max(pred_size, 1)
    tpr = true_pos / max(cond_size, 1)
    fpr = false_pos / max(total_possible_edges - cond_size, 1)
    shd = len(true_set.symmetric_difference(pred_set))

    return {
        'fdr': fdr,
        'tpr': tpr,
        'fpr': fpr,
        'shd': shd,
        'pred_size': pred_size
    }
