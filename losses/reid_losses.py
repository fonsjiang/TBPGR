"""Multi-objective metric learning losses for TBPGR Module C.

Computes the composite visual Re-ID loss:
    L = lambda_id * L_id + lambda_con * L_con + lambda_tri * L_tri

with cosine instance-scaling factor `ins_gamma = 32` for identity classification,
pairwise contrastive loss over same/different identity pairs, and margin-based
batch-hard triplet loss.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineIdentityLoss(nn.Module):
    """Cross-entropy identity loss over global and/or PCB stripe logits (ins-gamma scaled)."""

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits: torch.Tensor | List[torch.Tensor],
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(logits, (list, tuple)):
            return sum(self.ce(part_logit, labels) for part_logit in logits) / max(len(logits), 1)
        return self.ce(logits, labels)


class PairwiseContrastiveLoss(nn.Module):
    """Pairwise Euclidean contrastive loss over binary same-identity indicators y_ij in {0, 1}."""

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, p=2, dim=-1)
        dist_mat = torch.cdist(z, z, p=2)  # [B, B]
        bsz = z.size(0)
        eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
        same_id = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        diff_id = (labels.unsqueeze(0) != labels.unsqueeze(1)) & (~eye)

        pos_loss = dist_mat.pow(2)[same_id].mean() if same_id.any() else z.new_tensor(0.0)
        neg_loss = (
            F.relu(self.margin - dist_mat[diff_id]).pow(2).mean()
            if diff_id.any()
            else z.new_tensor(0.0)
        )
        return 0.5 * (pos_loss + neg_loss)


class BatchHardTripletLoss(nn.Module):
    """Identity-aware batch-hard triplet ranking loss on L2-normalised visual embeddings."""

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, p=2, dim=-1)
        dist_mat = torch.cdist(z, z, p=2)
        bsz = z.size(0)
        eye = torch.eye(bsz, dtype=torch.bool, device=z.device)

        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        neg_mask = labels.unsqueeze(0) != labels.unsqueeze(1)

        losses = []
        for i in range(bsz):
            if not pos_mask[i].any() or not neg_mask[i].any():
                continue
            hardest_pos = dist_mat[i][pos_mask[i]].max()
            hardest_neg = dist_mat[i][neg_mask[i]].min()
            losses.append(F.relu(hardest_pos - hardest_neg + self.margin))

        if not losses:
            return z.new_tensor(0.0)
        return torch.stack(losses).mean()


class TBPGRCompositeLoss(nn.Module):
    """Joint multi-objective Re-ID loss: L = lambda_id*L_id + lambda_con*L_con + lambda_tri*L_tri."""

    def __init__(
        self,
        lambda_id: float = 1.0,
        lambda_con: float = 0.5,
        lambda_tri: float = 0.5,
        triplet_margin: float = 0.3,
        contrastive_margin: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_id = lambda_id
        self.lambda_con = lambda_con
        self.lambda_tri = lambda_tri
        self.id_loss = CosineIdentityLoss()
        self.con_loss = PairwiseContrastiveLoss(margin=contrastive_margin)
        self.tri_loss = BatchHardTripletLoss(margin=triplet_margin)

    def forward(
        self,
        embeddings: torch.Tensor,
        logits: torch.Tensor | List[torch.Tensor],
        labels: torch.Tensor,
        global_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        l_id = self.id_loss(logits, labels)
        if global_logits is not None:
            l_id = 0.5 * (l_id + self.id_loss(global_logits, labels))
        l_con = self.con_loss(embeddings, labels)
        l_tri = self.tri_loss(embeddings, labels)
        total = self.lambda_id * l_id + self.lambda_con * l_con + self.lambda_tri * l_tri
        return {
            "total": total,
            "id": l_id.detach(),
            "con": l_con.detach(),
            "tri": l_tri.detach(),
        }
