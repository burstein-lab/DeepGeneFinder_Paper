"""Encoder building blocks of the per-ORF screen models (screen_models.py).

Code copied unchanged from gene_finder/model.py of the version that trained the window-grid runs. Needs torch, bioenc.
"""

import logging
from typing import Optional

import bioenc
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = bioenc.vocab_size(k=1)
logger = logging.getLogger(__name__)


def _coding_output_len(input_len: int, stride: int = 3) -> int:
    """Compute output length after the frame-locking (stride) layer."""
    return (input_len + stride - 1) // stride


# init std of the narrow-output layers (attention scorer, classifier)
POOL_INIT_STD = 0.01


def _make_activation(name: str) -> "nn.Module":
    """Activation factory: "relu" or "silu"."""
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"activation must be silu|relu, got {name!r}")


def _crop_center(t: torch.Tensor, target_len: int) -> torch.Tensor:
    """Crop tensor to target_len from center along last dim."""
    if t.shape[-1] <= target_len:
        return t
    diff = t.shape[-1] - target_len
    left = diff // 2
    return t[..., left : left + target_len]


def _choose_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(channels, max_groups), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(2, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


# ---- tower components ----


class BoundaryPositionalEncoding(nn.Module):
    """Learnable positional encoding relative to ORF boundaries.

    ``right_aligned=True`` anchors it to the buffer's right edge (assumes left padding); inert when L == max_len.
    """

    def __init__(self, max_len: int, dim: int, right_aligned: bool = False):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.right_aligned = right_aligned
        nn.init.normal_(self.pos_embed, mean=0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) -> (B, L, C) with the positional encoding added."""
        L = x.shape[1]
        max_len = self.pos_embed.shape[1]
        if L > max_len:
            raise ValueError(
                f"Input sequence length ({L}) exceeds positional encoding max_len ({max_len}). "
                f"Increase context length parameters or check model configuration."
            )
        if self.right_aligned:
            return x + self.pos_embed[:, max_len - L :, :]
        return x + self.pos_embed[:, :L, :]


class AttentionPooling(nn.Module):
    """Multi-head attention pooling over positions; padding is masked out."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        if num_heads == 1:
            self.attention = nn.Linear(dim, 1)
        else:
            self.attention = nn.Linear(dim, num_heads)
            self.head_proj = nn.Linear(dim * num_heads, dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x (B, L, C), mask (B, L) True = valid (None: all valid) -> (B, C)."""
        attn_logits = self.attention(x)  # (B, L, 1) or (B, L, H)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)
            attn_logits = attn_logits.masked_fill(~mask_expanded, float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=1)  # (B, L, H)

        # all positions masked -> NaN
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        if self.num_heads == 1:
            pooled = (x * attn_weights).sum(dim=1)  # (B, C)
        else:
            pooled = torch.einsum("blc,blh->bhc", x, attn_weights).flatten(1)  # (B, H * C)
            pooled = self.head_proj(pooled)  # (B, C)

        return pooled


def masked_group_norm(
    x: torch.Tensor,
    mask: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """GroupNorm over valid positions only: x (B, C, L), mask (B, L) True = valid. Padding outputs are not zeroed."""
    B, C, L = x.shape
    cpg = C // num_groups
    m = mask.view(B, 1, 1, L).to(torch.float32)
    xg = x.to(torch.float32).view(B, num_groups, cpg, L)
    n = m.sum(dim=(2, 3), keepdim=True).clamp(min=1.0) * cpg
    mean = (xg * m).sum(dim=(2, 3), keepdim=True) / n
    var = ((xg - mean).pow(2) * m).sum(dim=(2, 3), keepdim=True) / n
    out = ((xg - mean) / torch.sqrt(var + eps)).view(B, C, L).to(x.dtype)
    return out * weight.view(1, -1, 1) + bias.view(1, -1, 1)


def _downsample_mask(mask: Optional[torch.Tensor], stride: int, target_len: int) -> Optional[torch.Tensor]:
    """Map a validity mask to a strided conv's output (left-aligned: output i is valid iff input stride*i is)."""
    if mask is None:
        return None
    if stride == 1:
        return mask[:, :target_len]
    return mask[:, ::stride][:, :target_len]


class ResidualConvBlock(nn.Module):
    """1D conv block: conv -> norm -> activation -> dropout -> SE, plus an optional cropped residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
        dropout: float = 0.1,
        num_groups: int = 8,
        alignment: str = "center",  # 'center' or 'left'
        use_residual: bool = True,
        depthwise_separable: bool = False,
        use_se: bool = False,
        se_reduction: int = 4,
        masked_norm: bool = False,
        norm: str = "groupnorm",
        activation: str = "silu",
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.alignment = alignment
        self.use_residual = use_residual
        self.masked_norm = masked_norm
        self.norm_type = norm

        if depthwise_separable:
            self.conv = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    in_channels,
                    kernel_size,
                    stride=stride,
                    dilation=dilation,
                    padding=0,
                    bias=False,
                    groups=in_channels,
                ),
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
            )
        else:
            self.conv = nn.Conv1d(
                in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, padding=0, bias=False
            )

        groups = _choose_groups(out_channels, num_groups)
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels) if norm == "groupnorm" else None
        self.activation = _make_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.se = SEBlock(out_channels, reduction=se_reduction) if use_se else nn.Identity()

        self.projection = None
        if use_residual and (in_channels != out_channels or stride != 1):
            self.projection = nn.Conv1d(in_channels, out_channels, 1, stride)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        L_in = x.shape[-1]
        L_out = (L_in + self.stride - 1) // self.stride
        k_eff = self.kernel_size + (self.kernel_size - 1) * (self.dilation - 1)
        pad_total = max(0, (L_out - 1) * self.stride + k_eff - L_in)

        if self.alignment == "center":
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
        else:  # left
            pad_left = 0
            pad_right = pad_total

        x_padded = F.pad(x, (pad_left, pad_right), value=0.0)

        conv_out = self.conv(x_padded)
        mask_out = None
        if self.norm is None:
            normed = conv_out
        elif self.masked_norm and mask is not None:
            mask_out = _downsample_mask(mask, self.stride, conv_out.shape[-1])
            normed = masked_group_norm(
                conv_out, mask_out, self.norm.num_groups, self.norm.weight, self.norm.bias, self.norm.eps
            )
        else:
            normed = self.norm(conv_out)
        out = self.se(self.dropout(self.activation(normed)))

        if self.use_residual:
            identity = x
            if self.projection is not None:
                identity = self.projection(identity)

            if identity.shape[-1] != out.shape[-1]:
                # center crop keeps motif position, left crop keeps the reading frame
                target_len = min(identity.shape[-1], out.shape[-1])

                if self.alignment == "center":
                    identity = _crop_center(identity, target_len)
                    out = _crop_center(out, target_len)
                else:  # left alignment
                    identity = identity[..., :target_len]
                    out = out[..., :target_len]

            out = out + identity

        # re-zero padding so it does not leak into the next conv
        if mask_out is not None:
            out = out * mask_out[:, : out.shape[-1]].unsqueeze(1).to(out.dtype)

        return out


class _ConvStack(nn.Module):
    """A stack of ResidualConvBlock (``self.net``) over (B, L, C) input, carrying the mask down each stride."""

    @staticmethod
    def block_kw(
        dropout: float,
        num_groups: int,
        alignment: str,
        depthwise_separable: bool,
        use_se: bool,
        se_reduction: int,
        masked_norm: bool,
        norm: str,
        activation: str,
    ) -> dict:
        return dict(
            dropout=dropout,
            num_groups=num_groups,
            alignment=alignment,
            depthwise_separable=depthwise_separable,
            use_se=use_se,
            se_reduction=se_reduction,
            masked_norm=masked_norm,
            norm=norm,
            activation=activation,
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # (B, C, L)
        for block in self.net:
            x = block(x, mask)
            mask = _downsample_mask(mask, block.stride, x.shape[-1])
        return x.permute(0, 2, 1)  # (B, L, C)


class NonCodingRegionEncoder(_ConvStack):
    """Deep Dilated Residual CNN (Center Alignment) for the screen models (GridModel)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
        kernel_size: int = 5,
        dilations: tuple = (1, 2, 4, 4, 4),
        region_len: int = 120,
        num_groups: int = 8,
        depthwise_separable: bool = False,
        use_se: bool = False,
        se_reduction: int = 4,
        masked_norm: bool = False,
        norm: str = "groupnorm",
        activation: str = "silu",
    ):
        super().__init__()
        if not dilations:
            raise ValueError("dilations must be a non-empty sequence")

        max_k_eff = int(0.5 * region_len)
        for d in dilations:
            k_eff = 1 + (kernel_size - 1) * d
            if k_eff > max_k_eff:
                logger.warning(
                    f"Dilation {d} (k_eff={k_eff}) exceeds half of region_len={region_len} "
                    f"(max_k_eff={max_k_eff}). Consider reducing dilation."
                )

        kw = self.block_kw(
            dropout, num_groups, "center", depthwise_separable, use_se, se_reduction, masked_norm, norm, activation
        )
        self.net = nn.Sequential(
            *(
                ResidualConvBlock(in_channels if i == 0 else out_channels, out_channels, kernel_size, 1, d, **kw)
                for i, d in enumerate(dilations)
            )
        )


class CodingRegionEncoder(_ConvStack):
    """Frame-locking encoder (Left Alignment) for the screen models (GridModel)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
        num_layers: int = 2,
        num_groups: int = 8,
        depthwise_separable: bool = False,
        use_se: bool = False,
        se_reduction: int = 4,
        masked_norm: bool = False,
        norm: str = "groupnorm",
        activation: str = "silu",
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        kw = self.block_kw(
            dropout, num_groups, "left", depthwise_separable, use_se, se_reduction, masked_norm, norm, activation
        )
        # layer 1 locks the frame (stride 3, no residual); layers 2+ stride 1 with residual
        self.net = nn.Sequential(
            ResidualConvBlock(in_channels, out_channels, 3, 3, 1, use_residual=False, **kw),
            *(
                ResidualConvBlock(out_channels, out_channels, 3, 1, 1, use_residual=True, **kw)
                for _ in range(num_layers - 1)
            ),
        )

