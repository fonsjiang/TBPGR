"""Retrieval evaluation metrics for TBPGR (Rank@K and multi-positive mAP).

Computes cosine similarity ranking between generated visual
query embeddings and pre-indexed real pedestrian gallery embeddings.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def cosine_similarity_matrix(query_feats: torch.Tensor, gallery_feats: torch.Tensor) -> torch.Tensor:
    """Compute L2-normalised cosine similarity matrix S in R^{N_q x N_g}."""
    q = F.normalize(query_feats.float(), p=2, dim=-1)
    g = F.normalize(gallery_feats.float(), p=2, dim=-1)
    return q @ g.t()


def compute_reid_metrics(
    query_feats: torch.Tensor,
    query_pids: Sequence[int] | np.ndarray | torch.Tensor,
    gallery_feats: torch.Tensor,
    gallery_pids: Sequence[int] | np.ndarray | torch.Tensor,
    ranks: Iterable[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Compute Rank@K (%) and multi-positive mAP (%) for cross-domain query->gallery search."""
    sim = cosine_similarity_matrix(query_feats, gallery_feats).cpu().numpy()
    q_ids = np.asarray(query_pids, dtype=np.int64)
    g_ids = np.asarray(gallery_pids, dtype=np.int64)

    order = np.argsort(-sim, axis=1)
    matches = (g_ids[order] == q_ids[:, None]).astype(np.int32)

    valid_queries = matches.sum(axis=1) > 0
    if not np.any(valid_queries):
        out = {f"R@{k}": 0.0 for k in ranks}
        out["mAP"] = 0.0
        return out

    matches = matches[valid_queries]
    num_valid = matches.shape[0]
    num_gallery = matches.shape[1]

    metrics: Dict[str, float] = {}
    for k in ranks:
        k_eff = min(int(k), num_gallery)
        hit_at_k = (matches[:, :k_eff].sum(axis=1) > 0).mean()
        metrics[f"R@{k}"] = float(hit_at_k * 100.0)

    # Multi-positive Average Precision across all gallery instances sharing query identity
    aps = []
    rank_positions = np.arange(1, num_gallery + 1, dtype=np.float64)
    for row in matches:
        cum_hits = np.cumsum(row)
        precisions = cum_hits / rank_positions
        ap = float((precisions * row).sum() / max(int(row.sum()), 1))
        aps.append(ap)
    metrics["mAP"] = float(np.mean(aps) * 100.0)
    metrics["num_valid_queries"] = float(num_valid)
    return metrics
