"""Module C: Generated-Query Visual Person Re-ID Backbones.

Implements all four visual Re-ID backbones:
1. ResNet50_SA_PCB_IBN (Primary configuration):
   - ResNet-50 with Instance-Batch Normalization (IBN-a, Pan et al. 2020) in
     stages 1-3 to reduce synthetic-to-real style and illumination shift
   - Spatial Self-Attention block over feature map F in R^{H x W x C}
   - Part-based Convolutional Baseline (PCB, Sun et al. 2018) partitioning F into
     M horizontal body stripes {F_1, ..., F_M}
   - Dropout (0.5) and instance-scaled cosine classifier (ins-gamma = 32)
2. DenseNetReID (DenseNet-121)
3. EfficientNetReID (EfficientNet-B0)
4. SwinReID (Swin-T)
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class IBN(nn.Module):
    """Instance-Batch Normalization (IBN-a): splits channels 50/50 between IN and BN."""

    def __init__(self, planes: int) -> None:
        super().__init__()
        half = planes // 2
        self.half = half
        self.IN = nn.InstanceNorm2d(half, affine=True)
        self.BN = nn.BatchNorm2d(planes - half)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.half, x.size(1) - self.half], dim=1)
        return torch.cat([self.IN(x1), self.BN(x2)], dim=1)


def _apply_ibn_a_to_resnet(resnet: nn.Module) -> None:
    """Convert bn1 inside Bottleneck blocks of layer1, layer2, layer3 to IBN-a (Pan et al., 2020)."""
    for layer_name in ("layer1", "layer2", "layer3"):
        layer = getattr(resnet, layer_name)
        for block in layer:
            if hasattr(block, "bn1") and isinstance(block.bn1, nn.BatchNorm2d):
                planes = block.bn1.num_features
                ibn = IBN(planes)
                with torch.no_grad():
                    half = ibn.half
                    ibn.BN.weight.copy_(block.bn1.weight[half:])
                    ibn.BN.bias.copy_(block.bn1.bias[half:])
                    ibn.BN.running_mean.copy_(block.bn1.running_mean[half:])
                    ibn.BN.running_var.copy_(block.bn1.running_var[half:])
                block.bn1 = ibn


class SpatialSelfAttention(nn.Module):
    """Non-local spatial self-attention over spatial feature map F in R^{B x C x H x W}."""

    def __init__(self, in_channels: int, reduction: int = 8) -> None:
        super().__init__()
        inter = max(in_channels // reduction, 64)
        self.query_conv = nn.Conv2d(in_channels, inter, kernel_size=1, bias=False)
        self.key_conv = nn.Conv2d(in_channels, inter, kernel_size=1, bias=False)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.shape
        n = h * w
        q = self.query_conv(x).view(bsz, -1, n).transpose(1, 2)  # [B, N, C']
        k = self.key_conv(x).view(bsz, -1, n)                    # [B, C', N]
        v = self.value_conv(x).view(bsz, ch, n)                  # [B, C, N]

        attn = torch.softmax(torch.bmm(q, k) / (q.size(-1) ** 0.5), dim=-1)  # [B, N, N]
        out = torch.bmm(v, attn.transpose(1, 2)).view(bsz, ch, h, w)
        return x + self.gamma * out


class CosineClassifier(nn.Module):
    """Cosine-normalised identity classifier scaled by instance factor `ins_gamma` (= 32)."""

    def __init__(self, in_dim: int, num_classes: int, ins_gamma: float = 32.0) -> None:
        super().__init__()
        self.ins_gamma = ins_gamma
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.ins_gamma * F.linear(x_norm, w_norm)


class ResNet50_SA_PCB_IBN(nn.Module):
    """Primary TBPGR visual Re-ID model: ResNet-50 + Self-Attention + PCB + IBN-a."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        num_stripes: int = 6,
        part_dim: int = 256,
        use_self_attention: bool = True,
        use_ibn: bool = True,
        dropout: float = 0.5,
        ins_gamma: float = 32.0,
    ) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet50(weights=weights)

        # Standard PCB modification: remove spatial downsampling stride in layer4 (stride 2 -> 1)
        backbone.layer4[0].conv2.stride = (1, 1)
        if backbone.layer4[0].downsample is not None:
            backbone.layer4[0].downsample[0].stride = (1, 1)

        if use_ibn:
            _apply_ibn_a_to_resnet(backbone)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.feat_dim = 2048
        self.num_stripes = num_stripes
        self.part_dim = part_dim
        self.self_attention = SpatialSelfAttention(self.feat_dim) if use_self_attention else nn.Identity()

        # Global branch (2048-d)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_bn = nn.BatchNorm1d(self.feat_dim)
        self.global_dropout = nn.Dropout(p=dropout)
        self.global_classifier = CosineClassifier(self.feat_dim, num_classes, ins_gamma=ins_gamma)

        # PCB horizontal stripes: F = {F_1, ..., F_M}
        self.part_pool = nn.AdaptiveAvgPool2d((num_stripes, 1))
        self.part_bottlenecks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.feat_dim, part_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(part_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=dropout),
                )
                for _ in range(num_stripes)
            ]
        )
        self.part_classifiers = nn.ModuleList(
            [CosineClassifier(part_dim, num_classes, ins_gamma=ins_gamma) for _ in range(num_stripes)]
        )

    def backbone_parameters(self):
        modules = [
            self.conv1,
            self.bn1,
            self.layer1,
            self.layer2,
            self.layer3,
            self.layer4,
        ]
        for m in modules:
            yield from m.parameters()

    def head_parameters(self):
        modules = [
            self.self_attention,
            self.global_bn,
            self.global_classifier,
            self.part_bottlenecks,
            self.part_classifiers,
        ]
        for m in modules:
            yield from m.parameters()

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        feat_map = self.self_attention(x)  # [B, 2048, H', W']

        # Global representation
        g_feat = self.global_pool(feat_map).flatten(1)
        g_bn = self.global_bn(g_feat)
        global_logits = self.global_classifier(self.global_dropout(g_bn))

        # PCB stripe representations
        stripe_map = self.part_pool(feat_map)  # [B, 2048, M, 1]
        part_feats: List[torch.Tensor] = []
        part_logits: List[torch.Tensor] = []
        for idx in range(self.num_stripes):
            stripe = stripe_map[:, :, idx : idx + 1, :]
            p_feat = self.part_bottlenecks[idx](stripe).flatten(1)
            part_feats.append(F.normalize(p_feat, p=2, dim=-1))
            part_logits.append(self.part_classifiers[idx](p_feat))

        # Concatenated L2-normalised retrieval embedding (global + PCB stripes)
        retrieval_emb = F.normalize(torch.cat([F.normalize(g_bn, p=2, dim=-1)] + part_feats, dim=-1), p=2, dim=-1)

        return {
            "embedding": retrieval_emb,
            "global_embedding": F.normalize(g_bn, p=2, dim=-1),
            "part_embeddings": part_feats,
            "logits": part_logits,
            "global_logits": global_logits,
        }


class _GenericVisualReID(nn.Module):
    """Shared Re-ID wrapper for DenseNet, EfficientNet, and Swin Transformer backbones."""

    def __init__(
        self,
        encoder: nn.Module,
        feat_dim: int,
        num_classes: int,
        dropout: float = 0.5,
        ins_gamma: float = 32.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.bn = nn.BatchNorm1d(feat_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = CosineClassifier(feat_dim, num_classes, ins_gamma=ins_gamma)

    def backbone_parameters(self):
        return self.encoder.parameters()

    def head_parameters(self):
        yield from self.bn.parameters()
        yield from self.classifier.parameters()

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        feat = self.encoder(x)
        if feat.ndim == 4:
            feat = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        bn_feat = self.bn(feat)
        logits = self.classifier(self.dropout(bn_feat))
        emb = F.normalize(bn_feat, p=2, dim=-1)
        return {
            "embedding": emb,
            "global_embedding": emb,
            "logits": logits,
            "global_logits": None,
        }


class DenseNetReID(_GenericVisualReID):
    """DenseNet-121 visual Re-ID backbone."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.5,
        ins_gamma: float = 32.0,
    ) -> None:
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.densenet121(weights=weights)
        feat_dim = net.classifier.in_features
        encoder = nn.Sequential(net.features, nn.ReLU(inplace=True))
        super().__init__(encoder, feat_dim, num_classes, dropout=dropout, ins_gamma=ins_gamma)


class EfficientNetReID(_GenericVisualReID):
    """EfficientNet-B0 visual Re-ID backbone."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.5,
        ins_gamma: float = 32.0,
    ) -> None:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        feat_dim = net.classifier[1].in_features
        super().__init__(net.features, feat_dim, num_classes, dropout=dropout, ins_gamma=ins_gamma)


class SwinReID(_GenericVisualReID):
    """Swin Transformer (Swin-T) visual Re-ID backbone."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.5,
        ins_gamma: float = 32.0,
    ) -> None:
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.swin_t(weights=weights)
        feat_dim = net.head.in_features
        net.head = nn.Identity()
        super().__init__(net, feat_dim, num_classes, dropout=dropout, ins_gamma=ins_gamma)


def build_reid_backbone(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    num_stripes: int = 6,
    part_dim: int = 256,
    use_self_attention: bool = True,
    use_ibn: bool = True,
    dropout: float = 0.5,
    ins_gamma: float = 32.0,
) -> nn.Module:
    """Factory for all four visual Re-ID architectures in TBPGR."""
    key = name.lower()
    if key in ("resnet50_pcb_ibn", "resnet50", "resnet"):
        return ResNet50_SA_PCB_IBN(
            num_classes=num_classes,
            pretrained=pretrained,
            num_stripes=num_stripes,
            part_dim=part_dim,
            use_self_attention=use_self_attention,
            use_ibn=use_ibn,
            dropout=dropout,
            ins_gamma=ins_gamma,
        )
    if key in ("densenet", "densenet121"):
        return DenseNetReID(num_classes=num_classes, pretrained=pretrained, dropout=dropout, ins_gamma=ins_gamma)
    if key in ("efficientnet", "efficientnet_b0"):
        return EfficientNetReID(num_classes=num_classes, pretrained=pretrained, dropout=dropout, ins_gamma=ins_gamma)
    if key in ("swin", "swin_t", "swin_transformer"):
        return SwinReID(num_classes=num_classes, pretrained=pretrained, dropout=dropout, ins_gamma=ins_gamma)
    raise ValueError(
        f"Unknown backbone '{name}'. Choose from: resnet50_pcb_ibn, densenet, efficientnet, swin."
    )
