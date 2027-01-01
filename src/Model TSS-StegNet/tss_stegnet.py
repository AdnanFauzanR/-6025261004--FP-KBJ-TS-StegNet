"""TSS-StegNet: Tri-Scale Spatial Steganalysis Network.

Architecture (256x256 grayscale input, 594,773 train | 592,463 infer params | 4.7565 GMAC):
  - SRMTLU            : 30 normalized 5x5 SRM filters with **ZeroMeanConv2d** -> TLU(3.0) -> BatchRenorm2d
  - SharedStem        : full-resolution residual blocks -> AvgPool2d -> Conv3x3(s=1) -> ``48x128x128``
  - Active Paths      : subset of Macro (CSP-VAM, 1x), Meso (Siamese CSP-CBDI, 2x),
                        Micro (Siamese CSP-QLVG, 4x) at 64x64 equivalent resolution
  - RegionStatBiNeck  : decoupled cross-scale bidirectional hierarchy (1 <-> 2 <-> 4)
                        returning per-path maps ``n1 (B,96,64,64)``, ``n2 (2B,96,64,32)``, ``p3 (4B,96,32,32)``
  - Head              : per-path RegionGeMStd -> 64-d LayerNorm projection +
                        lightweight iSQRT-COV (d=16) -> 64-d projection -> Concat
                        -> SharedPairDropout(0.2) -> FC(2)
  - Auxiliary Heads   : pre-neck per-path supervision during training (unused at inference)

Parameters (full 3-path): 594,773 train | 592,463 infer | 4.757 GMAC (256x256).
ZeroMeanConv2d adds 0 parameters and 0 extra MACs while guaranteeing zero-sum high-pass
SRM filters across all training updates and EMA copies. Q-LVG gates each quadrant pixel by
both its 3x3 log-variance and its relative deviation from its own quadrant mean.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar, Literal, cast, overload

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "ALL_PATHS",
    "ARCHITECTURE",
    "PATH_NAMES",
    "BatchRenorm1d",
    "BatchRenorm2d",
    "TSSStegNet",
    "TSSStegNetConfig",
    "TSStegNet",
    "TSStegNetConfig",
    "count_parameters",
    "estimate_gmacs",
    "inference_parameters",
    "parameter_table",
    "self_test",
    "srm_kernels",
]

ARCHITECTURE = "tss_stegnet"
_COMPAT_ARCHITECTURES = (ARCHITECTURE, "s2_zero")
ALL_PATHS = ("macro", "meso", "micro")
_PATH_LABEL = {"macro": "makro", "meso": "meso", "micro": "mikro"}
_PATH_REGIONS = {"macro": 1, "meso": 2, "micro": 4}
PATH_NAMES = ("makro", "meso", "mikro")
_SRM_NPY = Path(__file__).resolve().parent / "SRM_Kernels.npy"


def _normalize_active_paths(paths: Iterable[str] | str | None) -> tuple[str, ...]:
    if paths is None:
        return ALL_PATHS
    if isinstance(paths, str):
        raw = [p.strip().lower() for p in paths.split(",") if p.strip()]
    else:
        raw = [str(p).strip().lower() for p in paths]
    alias = {"makro": "macro", "mikro": "micro"}
    mapped = [alias.get(p, p) for p in raw]
    unknown = set(mapped) - set(ALL_PATHS)
    if unknown:
        raise ValueError(f"Unknown active_paths entries: {sorted(unknown)}; expected subset of {ALL_PATHS}.")
    canonical = tuple(p for p in ALL_PATHS if p in mapped)
    if not canonical:
        raise ValueError("active_paths must contain at least one path from ('macro', 'meso', 'micro').")
    return canonical


def _reassemble_meso(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0] // 2
    return torch.cat((x[:b], x[b:]), dim=3)


def _reassemble_micro(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0] // 4
    q1, q2, q3, q4 = x.split(b, dim=0)
    return torch.cat((torch.cat((q1, q2), dim=3), torch.cat((q3, q4), dim=3)), dim=2)


def _reassemble_3to2(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0] // 4
    q1, q2, q3, q4 = x.split(b, dim=0)
    return torch.cat((torch.cat((q1, q3), dim=2), torch.cat((q2, q4), dim=2)), dim=0)


# --------------------------------------------------------------------------- #
# Batch Renormalization (Ioffe, NeurIPS 2017)
# --------------------------------------------------------------------------- #
class _BatchRenorm(nn.Module):
    """Per-channel normalization with stop-gradient (r, d) running-stats correction.

    Minibatch moments are accumulated in FP32 (FP64 for double inputs).
    Corrections ``r`` and ``d`` are detached from autograd and computed before
    updating EMA running moments so training normalization converges smoothly
    toward population evaluation behavior.
    """

    running_mean: torch.Tensor
    running_var: torch.Tensor
    num_batches_tracked: torch.Tensor
    warmup_steps: torch.Tensor
    ramp_steps: torch.Tensor

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.01,
                 rmax: float = 3.0, dmax: float = 5.0):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.rmax = float(rmax)
        self.dmax = float(dmax)

        self.weight = nn.Parameter(torch.ones(self.num_features))
        self.bias = nn.Parameter(torch.zeros(self.num_features))
        self.register_buffer("running_mean", torch.zeros(self.num_features))
        self.register_buffer("running_var", torch.ones(self.num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        self.register_buffer("warmup_steps", torch.tensor(1875, dtype=torch.long))
        self.register_buffer("ramp_steps", torch.tensor(5625, dtype=torch.long))

    def limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute active clipping bounds ``(r_limit, d_limit)`` for the current step."""
        progress = (
            (self.num_batches_tracked - self.warmup_steps).to(self.running_mean.dtype)
            / self.ramp_steps.clamp_min(1)
        ).clamp(0.0, 1.0)
        return 1.0 + (self.rmax - 1.0) * progress, self.dmax * progress

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input_dim(x)
        if not self.training:
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps
            )
        count = x.numel() // x.shape[1]
        if count <= 1:
            raise ValueError("Batch Renorm requires more than one element per channel during training.")
        with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            work = x.detach().to(torch.float64 if x.dtype == torch.float64 else torch.float32)
            dims = (0,) + tuple(range(2, x.ndim))
            variance, mean = torch.var_mean(work, dim=dims, unbiased=False)
            batch_std = (variance + self.eps).sqrt()
            running_std = (self.running_var + self.eps).sqrt()
            rlimit, dlimit = self.limits()
            r = (batch_std / running_std).clamp(min=1.0 / rlimit, max=rlimit)
            d = ((mean - self.running_mean) / running_std).clamp(min=-dlimit, max=dlimit)
            self.running_mean.lerp_(mean.to(self.running_mean), self.momentum)
            self.running_var.lerp_((variance * count / (count - 1)).to(self.running_var), self.momentum)
            self.num_batches_tracked.add_(1)
        return F.batch_norm(
            x, None, None, self.weight * r, self.bias + self.weight * d, True, 0.0, self.eps
        )


class BatchRenorm1d(_BatchRenorm):
    def _check_input_dim(self, x: torch.Tensor) -> None:
        if x.ndim not in (2, 3):
            raise ValueError("BatchRenorm1d expects shape (N, C) or (N, C, L).")


class BatchRenorm2d(_BatchRenorm):
    def _check_input_dim(self, x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError("BatchRenorm2d expects shape (N, C, H, W).")


def _use_batch_renorm(module: nn.Module, config: dict[str, Any]) -> None:
    """Replace all BatchNorm1d/2d layers in-place with BatchRenorm keeping parameter names intact."""
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d)):
            kind = BatchRenorm1d if isinstance(child, nn.BatchNorm1d) else BatchRenorm2d
            norm = kind(
                child.num_features,
                eps=child.eps,
                momentum=config["renorm_momentum"],
                rmax=config["renorm_rmax"],
                dmax=config["renorm_dmax"],
            )
            with torch.no_grad():
                for key in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    getattr(norm, key).copy_(getattr(child, key))
            setattr(module, name, norm)
        else:
            _use_batch_renorm(child, config)


def _normalization_buffers(block: nn.Module) -> list[tuple[nn.Module, dict[str, torch.Tensor]]]:
    return [
        (mod, {name: val.clone() for name, val in mod.named_buffers(recurse=False)})
        for mod in block.modules()
        if isinstance(mod, (_BatchRenorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    ]


def _restore_normalization(state: list[tuple[nn.Module, dict[str, torch.Tensor]]]) -> None:
    with torch.no_grad():
        for module, buffers in state:
            for name, val in buffers.items():
                getattr(module, name).copy_(val)


# --------------------------------------------------------------------------- #
# Gradient checkpointing helper for VRAM-constrained GPUs (recompute SRM+Stem)
# --------------------------------------------------------------------------- #
def _autocast_state(device_type: str) -> tuple[bool, torch.dtype]:
    if device_type != "cuda" or not torch.is_autocast_enabled():
        return False, torch.float16
    return True, torch.get_autocast_dtype("cuda")


class _Recompute(torch.autograd.Function):
    """Run forward without keeping activations; recompute during backward preserving BRN buffers."""

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        block, state, x, *_params = args
        ctx.block = block
        ctx.state = state
        ctx.norm_state = _normalization_buffers(block)
        ctx.save_for_backward(x)
        return cast(torch.Tensor, block(x))

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, ...]:
        (grad_out,) = grad_outputs
        (x,) = ctx.saved_tensors
        block, (enabled, dtype) = ctx.block, ctx.state
        params = [p for p in block.parameters() if p.requires_grad]
        need_x = ctx.needs_input_grad[2]
        current_state = _normalization_buffers(block)
        try:
            _restore_normalization(ctx.norm_state)
            with torch.enable_grad(), torch.autocast(
                device_type=x.device.type, dtype=dtype, enabled=enabled
            ):
                source = x.detach().requires_grad_(need_x)
                out = block(source)
            grads = torch.autograd.grad(
                out, ([source] if need_x else []) + params, grad_out, allow_unused=True
            )
        finally:
            _restore_normalization(current_state)
        grad_x = grads[0] if need_x else None
        return (None, None, grad_x, *grads[1 if need_x else 0 :])


def run_block(block: nn.Module, x: torch.Tensor, recompute: bool) -> torch.Tensor:
    """Execute a block normally or with backward recomputation when ``recompute=True``."""
    if not (recompute and block.training and torch.is_grad_enabled()):
        return block(x)
    params = [p for p in block.parameters() if p.requires_grad]
    if not params:
        return block(x)
    return cast(torch.Tensor, _Recompute.apply(block, _autocast_state(x.device.type), x, *params))


# --------------------------------------------------------------------------- #
# Pair-consistent regularization (DropPath and SharedPairDropout)
# --------------------------------------------------------------------------- #
class DropPath(nn.Module):
    """Stochastic depth sharing identical drop masks across consecutive (cover, stego) pairs."""

    def __init__(self, drop_prob: float = 0.0, paired: bool = True):
        super().__init__()
        self.drop_prob = float(drop_prob)
        self.paired = bool(paired)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        if self.paired and x.shape[0] >= 2 and x.shape[0] % 2 == 0:
            shape = (x.shape[0] // 2,) + (1,) * (x.ndim - 1)
            mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
            mask = mask.repeat_interleave(2, dim=0)
        else:
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x.div(keep_prob).mul_(mask)


class SharedPairDropout(nn.Module):
    """Dropout applying identical Bernoulli masks to each sequential (cover_i, stego_i) pair.

    Because paired steganalysis batches are interleaved ``[cover_0, stego_0, ...]``,
    sharing the mask prevents independent random drops from corrupting the
    cover-vs-stego logit margin.
    """

    def __init__(self, p: float = 0.0, paired: bool = True):
        super().__init__()
        self.p = float(p)
        self.paired = bool(paired)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        if self.paired and x.shape[0] >= 2 and x.shape[0] % 2 == 0:
            ones = torch.ones((x.shape[0] // 2, *x.shape[1:]), device=x.device, dtype=x.dtype)
            mask = F.dropout(ones, self.p, True, False).repeat_interleave(2, dim=0)
            return x * mask
        return F.dropout(x, self.p, True, False)


# --------------------------------------------------------------------------- #
# Front-End: Normalized SRM 5x5 -> TLU -> BatchRenorm2d
# --------------------------------------------------------------------------- #
def srm_kernels(normalize: bool = True) -> torch.Tensor:
    """Return the 30 basic 5x5 SRM high-pass filters (Fridrich & Kodovsky, IEEE TIFS 2012; Ye-Net, IEEE TIFS 2017).

    Reads ``SRM_Kernels.npy`` when present, falling back to the exact analytical
    construction of the 8 order-1, 4 order-2, 8 order-3, Square 3x3, 4 Edge 3x3,
    Square 5x5, and 4 Edge 5x5 high-pass kernels.
    """
    if _SRM_NPY.is_file():
        bank = torch.from_numpy(np.load(_SRM_NPY)).float().clone()
        if bank.shape == (30, 1, 5, 5):
            if normalize:
                bank = bank / bank.abs().amax(dim=(1, 2, 3), keepdim=True)
            return bank.contiguous()

    directions = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    kernels: list[torch.Tensor] = []

    def blank() -> torch.Tensor:
        return torch.zeros(5, 5)

    for dy, dx in directions:
        k = blank()
        k[2, 2], k[2 + dy, 2 + dx] = -1, 1
        kernels.append(k)
    for dy, dx in directions[:4]:
        k = blank()
        k[2, 2], k[2 + dy, 2 + dx], k[2 - dy, 2 - dx] = -2, 1, 1
        kernels.append(k)
    for dy, dx in directions:
        k = blank()
        k[2 + 2 * dy, 2 + 2 * dx], k[2 + dy, 2 + dx] = -1, 3
        k[2, 2], k[2 - dy, 2 - dx] = -3, 1
        kernels.append(k)

    square3 = torch.tensor([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]])
    k = blank()
    k[1:4, 1:4] = square3
    kernels.append(k)
    edge3 = blank()
    edge3[1:3, 1:4] = square3[:2]
    kernels.extend(torch.rot90(edge3, r) for r in (0, 3, 2, 1))

    square5 = torch.tensor(
        [
            [-1.0, 2.0, -2.0, 2.0, -1.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-2.0, 8.0, -12.0, 8.0, -2.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-1.0, 2.0, -2.0, 2.0, -1.0],
        ]
    )
    kernels.append(square5.clone())
    edge5 = blank()
    edge5[:3] = square5[:3]
    kernels.extend(torch.rot90(edge5, r) for r in (0, 3, 2, 1))

    bank = torch.stack(kernels).unsqueeze(1)
    if normalize:
        bank = bank / bank.abs().amax(dim=(1, 2, 3), keepdim=True)
    return bank.contiguous()


def _normalize_srm_init(value: str) -> str:
    norm = str(value).strip().lower()
    if norm not in ("srm", "random"):
        raise ValueError(f"Unsupported srm_init '{value}'; expected 'srm' or 'random'.")
    return norm


class ZeroMeanConv2d(nn.Conv2d):
    """Convolution whose filters are always zero-mean, so smooth content cannot leak into TLU."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight - self.weight.mean(dim=(1, 2, 3), keepdim=True)
        return self._conv_forward(x, weight, self.bias)


class SRMTLU(nn.Module):
    """Normalized zero-mean 5x5 SRM residual bank (reflection padded) -> TLU(3.0) -> BRN."""

    def __init__(
        self,
        threshold: float = 3.0,
        srm_init: str = "srm",
        trainable: bool = True,
    ):
        super().__init__()
        self.threshold = float(threshold)
        self.srm_init = _normalize_srm_init(srm_init)
        self.conv = ZeroMeanConv2d(1, 30, 5, padding=2, padding_mode="reflect", bias=False)
        with torch.no_grad():
            if self.srm_init == "srm":
                self.conv.weight.copy_(srm_kernels(normalize=True))
            else:
                nn.init.kaiming_normal_(self.conv.weight, a=0.2, mode="fan_out", nonlinearity="leaky_relu")
        self.conv.weight.requires_grad_(bool(trainable))
        self.bn = nn.BatchNorm2d(30)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled() and x.dtype != self.conv.weight.dtype:
            x = x.to(self.conv.weight.dtype)
        raw = self.conv(x)
        return self.bn(F.hardtanh_(raw, -self.threshold, self.threshold))


# --------------------------------------------------------------------------- #
# Shared building blocks
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    """Standard 3x3 Conv (no bias) -> BatchRenorm2d -> optional LeakyReLU(0.2)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, act: bool = True):
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        super().__init__(*layers)


def _make_avgpool_down(in_channels: int, out_channels: int) -> nn.Sequential:
    """Anti-aliased 2x downsampling: AvgPool2d(2, 2) -> Conv3x3(s=1) -> BRN -> LReLU."""
    return nn.Sequential(nn.AvgPool2d(2, 2), ConvBNAct(in_channels, out_channels, stride=1))


def _make_transition_1x1(in_channels: int, out_channels: int) -> nn.Sequential:
    """Resolution-preserving 1x1 CSP transition preserving 64x64 spatial features."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2, inplace=True),
    )


def channel_variance(x: torch.Tensor) -> torch.Tensor:
    """Spatial variance per channel ``(B, C, H, W) -> (B, C)`` computed in FP32."""
    work = torch.promote_types(x.dtype, torch.float32)
    x_safe = x.clamp(-250.0, 250.0) if x.dtype == torch.float16 else x
    mean = torch.mean(x_safe, dim=(2, 3), dtype=work)
    mean_sq = torch.mean(x_safe * x_safe, dim=(2, 3), dtype=work)
    return (mean_sq - mean * mean).clamp(0.0, 1e4)


class VarianceAttention(nn.Module):
    """VAM: log1p(channel variance) -> LayerNorm -> MLP -> sigmoid gate X * (1 + scale * a)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.norm = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = torch.log1p(channel_variance(x)).to(x.dtype)
        attention = torch.sigmoid(self.fc2(F.leaky_relu(self.fc1(self.norm(variance)), 0.2)))
        gate = (self.scale.to(x.dtype) * attention)[:, :, None, None]
        return torch.addcmul(x, x, gate)


class _LocalVariance(torch.autograd.Function):
    """V = max(0, A(X^2) - A(X)^2), A = 3x3 valid-pixel neighbor average (count_include_pad=False)."""

    _EDGE_CACHE: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    @staticmethod
    def _box(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=True)

    @staticmethod
    def _edge_correction(x: torch.Tensor) -> torch.Tensor:
        key = (int(x.shape[2]), int(x.shape[3]), x.device, x.dtype)
        cached = _LocalVariance._EDGE_CACHE.get(key)
        if cached is not None:
            return cached
        ones = torch.ones(1, 1, x.shape[2], x.shape[3], device=x.device, dtype=torch.float32)
        corr = (9.0 / F.avg_pool2d(ones, 3, 1, 1, divisor_override=1)).to(x.dtype)
        if len(_LocalVariance._EDGE_CACHE) >= 32:
            _LocalVariance._EDGE_CACHE.clear()
        _LocalVariance._EDGE_CACHE[key] = corr
        return corr

    @staticmethod
    def forward(ctx: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        (x,) = args
        x_safe = x.clamp(-250.0, 250.0) if x.dtype == torch.float16 else x
        correction = _LocalVariance._edge_correction(x_safe)
        mean = _LocalVariance._box(x_safe).mul_(correction)
        out = _LocalVariance._box(x_safe * x_safe).mul_(correction)
        out.addcmul_(mean, mean, value=-1).clamp_(0.0, 3e4)
        ctx.save_for_backward(x_safe, out)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor:
        (grad_out,) = grad_outputs
        x, out = ctx.saved_tensors
        correction = _LocalVariance._edge_correction(x)
        g = grad_out.masked_fill(out <= 0, 0).mul_(correction)
        first = _LocalVariance._box(g)
        mean = _LocalVariance._box(x).mul_(correction)
        second = _LocalVariance._box(g.mul_(mean))
        return torch.addcmul(second.neg_(), x, first).mul_(2)


def local_variance(x: torch.Tensor) -> torch.Tensor:
    return cast(torch.Tensor, _LocalVariance.apply(x))


class LocalVarianceGate(nn.Module):
    """Quadrant-aware local variance gate (Q-LVG).

    Each batch element is one image quadrant. A pixel is gated by its 3x3 log-variance and by how
    that variance deviates from the mean of its own quadrant (zero cross-quadrant leakage).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(2 * channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.log1p(local_variance(x.to(torch.promote_types(x.dtype, torch.float32))))
        relative = var - var.mean(dim=(2, 3), keepdim=True)
        return torch.sigmoid(self.bn(self.conv(torch.cat((var, relative), dim=1).to(x.dtype))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.addcmul(x, x, (self.scale.to(x.dtype) * self.gate(x)).to(x.dtype))


class FastNormalizedFusion(nn.Module):
    """EfficientDet-style fast normalized fusion supporting 2 or 3 aligned inputs."""

    def __init__(self, n_inputs: int = 2, eps: float = 1e-4):
        super().__init__()
        if n_inputs < 2:
            raise ValueError("FastNormalizedFusion requires at least 2 inputs.")
        self.weight = nn.Parameter(torch.ones(int(n_inputs)))
        self.eps = eps

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if len(inputs) != self.weight.numel():
            raise ValueError(f"Expected {self.weight.numel()} inputs, got {len(inputs)}.")
        weight = F.relu(self.weight)
        weight = (weight / (weight.sum() + self.eps)).to(inputs[0].dtype)
        out = weight[0] * inputs[0]
        for idx in range(1, len(inputs)):
            out = out + weight[idx] * inputs[idx]
        return out


# --------------------------------------------------------------------------- #
# Full-resolution Shared Stem
# --------------------------------------------------------------------------- #
class ResidualBlock(nn.Module):
    """Full-resolution residual block: LReLU(x + DropPath(Conv-BRN-LReLU-Conv-BRN(x)))."""

    def __init__(self, channels: int, drop_path: float = 0.0):
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels)
        self.conv2 = ConvBNAct(channels, channels, act=False)
        self.drop_path = DropPath(drop_path)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.drop_path(self.conv2(self.conv1(x))), 0.2)


class SharedStem(nn.Module):
    """Intact-image feature stem: ``(B, 30, H, W) -> (B, width, H/2, W/2)``."""

    def __init__(self, in_channels: int, stem_width: int, blocks: int, out_channels: int):
        super().__init__()
        self.entry = ConvBNAct(in_channels, stem_width)
        self.blocks = nn.ModuleList(ResidualBlock(stem_width) for _ in range(blocks))
        self.down = _make_avgpool_down(stem_width, out_channels)

    def forward(self, s: torch.Tensor, recompute: bool = False) -> torch.Tensor:
        x = run_block(self.entry, s, recompute)
        for block in self.blocks:
            x = run_block(block, x, recompute)
        return self.down(x)


# --------------------------------------------------------------------------- #
# Branch 1 - Macro Path (CSP + VAM)
# --------------------------------------------------------------------------- #
class CSPVAMBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float):
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels)
        self.vam = VarianceAttention(channels)
        self.conv2 = ConvBNAct(channels, channels, act=False)
        self.drop_path = DropPath(drop_path)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.drop_path(self.conv2(self.vam(self.conv1(x)))), 0.2)


class CSPVAMStage(nn.Module):
    """Split channels in half: one identity half, one dense half of Conv-VAM-Conv blocks."""

    def __init__(self, channels: int, blocks: int = 1, drop_path: float = 0.0):
        super().__init__()
        self.blocks = nn.Sequential(*(CSPVAMBlock(channels // 2, drop_path) for _ in range(blocks)))

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity, dense = x.chunk(2, dim=1)
        return torch.cat((identity, self.blocks(dense)), dim=1)


class MacroPath(nn.Module):
    """Full-image branch: ``(B, width, H/2, W/2) -> (B, C, H/4, W/4)``."""

    def __init__(self, width: int, mid: int, out_channels: int, blocks: int, drop_path: float):
        super().__init__()
        self.csp1 = CSPVAMStage(width, blocks, drop_path)
        self.down1 = _make_avgpool_down(width, mid)
        self.csp2 = CSPVAMStage(mid, blocks, drop_path)
        self.down2 = _make_transition_1x1(mid, out_channels)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.down2(self.csp2(self.down1(self.csp1(t))))


# --------------------------------------------------------------------------- #
# Branch 2 - Meso Path (2 Halves Siamese + CSP-CBDI)
# --------------------------------------------------------------------------- #
class CBDI(nn.Module):
    """Cross-Branch Differential Interaction across paired left and right halves.

    Combines spatial element-wise disparity ``|F_L - F_R|`` with alignment-invariant
    log-variance disparity ``|ln(1 + Var(F_L)) - ln(1 + Var(F_R))|``.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.norm = nn.LayerNorm(channels)
        self.fc = nn.Linear(channels, channels)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.bn(self.conv((left - right).abs()))
        stat = (torch.log1p(channel_variance(left)) - torch.log1p(channel_variance(right))).abs()
        logits = logits + self.fc(self.norm(stat.to(left.dtype)))[:, :, None, None].to(logits.dtype)
        gate = (self.scale.to(left.dtype) * torch.sigmoid(logits)).to(left.dtype)
        return torch.addcmul(left, left, gate), torch.addcmul(right, right, gate)


class CSPCBDIBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0):
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels)
        self.cbdi = CBDI(channels)
        self.conv2 = ConvBNAct(channels, channels, act=False)
        self.drop_path = DropPath(drop_path)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0] // 2
        h = self.conv1(x)
        left, right = self.cbdi(h[:batch], h[batch:])
        out = self.conv2(torch.cat((left, right), dim=0))
        return F.leaky_relu(x + self.drop_path(out), 0.2)


class CSPCBDIStage(nn.Module):
    """Split channels in half: one identity half, one dense half of Conv-CBDI-Conv blocks."""

    def __init__(self, channels: int, blocks: int = 1, drop_path: float = 0.0):
        super().__init__()
        self.blocks = nn.Sequential(*(CSPCBDIBlock(channels // 2, drop_path) for _ in range(blocks)))

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity, dense = x.chunk(2, dim=1)
        return torch.cat((identity, self.blocks(dense)), dim=1)


class MesoPath(nn.Module):
    """Two-half Siamese branch: ``(B, width, H/2, W/2) -> (2B, C, H/4, W/8)``."""

    def __init__(self, width: int, mid: int, out_channels: int, blocks: int, drop_path: float):
        super().__init__()
        self.csp1 = CSPCBDIStage(width, blocks, drop_path)
        self.down1 = _make_avgpool_down(width, mid)
        self.csp2 = CSPCBDIStage(mid, blocks, drop_path)
        self.down2 = _make_transition_1x1(mid, out_channels)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = t.shape[3] // 2
        feature = torch.cat((t[..., :half], t[..., half:]), dim=0)
        return self.down2(self.csp2(self.down1(self.csp1(feature))))


# --------------------------------------------------------------------------- #
# Branch 3 - Micro Path (4 Quadrants Siamese + CSP-LVG)
# --------------------------------------------------------------------------- #
class CSPLVGBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0):
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels)
        self.gate = LocalVarianceGate(channels)
        self.conv2 = ConvBNAct(channels, channels, act=False)
        self.drop_path = DropPath(drop_path)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.gate(self.conv1(x)))
        return F.leaky_relu(x + self.drop_path(out), 0.2)


class CSPLVGStage(nn.Module):
    """Split channels in half: one identity half, one dense half of Conv-LVG-Conv blocks."""

    def __init__(self, channels: int, blocks: int = 1, drop_path: float = 0.0):
        super().__init__()
        self.blocks = nn.Sequential(*(CSPLVGBlock(channels // 2, drop_path) for _ in range(blocks)))

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity, dense = x.chunk(2, dim=1)
        return torch.cat((identity, self.blocks(dense)), dim=1)


class MicroPath(nn.Module):
    """Four-quadrant Siamese branch: ``(B, width, H/2, W/2) -> (4B, C, H/8, W/8)``."""

    def __init__(self, width: int, mid: int, out_channels: int, blocks: int, drop_path: float):
        super().__init__()
        self.csp1 = CSPLVGStage(width, blocks, drop_path)
        self.down1 = _make_avgpool_down(width, mid)
        self.csp2 = CSPLVGStage(mid, blocks, drop_path)
        self.down2 = _make_transition_1x1(mid, out_channels)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        h, w = t.shape[2] // 2, t.shape[3] // 2
        quadrants = torch.cat(
            (t[:, :, :h, :w], t[:, :, :h, w:], t[:, :, h:, :w], t[:, :, h:, w:]), dim=0
        )
        return self.down2(self.csp2(self.down1(self.csp1(quadrants))))


# --------------------------------------------------------------------------- #
# Decoupled Cross-Scale Region Stat-BiNeck (exact 1 <-> 2 <-> 4 reassembly)
# --------------------------------------------------------------------------- #
class RegionVarianceGate(nn.Module):
    """Top-down statistical gate computed from aligned parent region slices."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.norm = nn.LayerNorm(channels)
        self.fc = nn.Linear(channels, channels)
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, parent: torch.Tensor) -> torch.Tensor:
        work = torch.promote_types(parent.dtype, torch.float32)
        spatial = torch.log1p(parent.to(work).var(dim=1, keepdim=True, unbiased=False)).to(parent.dtype)
        region = torch.log1p(channel_variance(parent)).to(parent.dtype)
        logits = self.bn(self.conv(spatial))
        logits = logits + self.fc(self.norm(region))[:, :, None, None].to(logits.dtype)
        return (self.scale.to(parent.dtype) * torch.sigmoid(logits)).to(parent.dtype)


class Evidence(nn.Sequential):
    """Region-isolated bottom-up anomaly extractor: Conv1x1 (C->C/2) -> Conv3x3 (C/2->C)."""

    def __init__(self, channels: int):
        layers: OrderedDict[str, nn.Module] = OrderedDict(
            [
                ("reduce", nn.Conv2d(channels, channels // 2, 1, bias=False)),
                ("reduce_bn", nn.BatchNorm2d(channels // 2)),
                ("reduce_act", nn.LeakyReLU(0.2, inplace=True)),
                ("conv", ConvBNAct(channels // 2, channels)),
            ]
        )
        super().__init__(layers)


class RegionStatBiNeck(nn.Module):
    """Decoupled cross-scale bidirectional neck returning per-path refined maps."""

    def __init__(self, channels: int, active_paths: tuple[str, ...] = ALL_PATHS):
        super().__init__()
        self.active_paths = active_paths
        if len(active_paths) < 2:
            raise ValueError("RegionStatBiNeck requires at least 2 active paths.")

        self.gate1: RegionVarianceGate | None = None
        self.gate2: RegionVarianceGate | None = None
        self.gate_1to3: RegionVarianceGate | None = None
        self.evidence2: Evidence | None = None
        self.evidence3: Evidence | None = None
        self.fuse1: FastNormalizedFusion | None = None
        self.fuse2: FastNormalizedFusion | None = None

        if active_paths == ("macro", "meso", "micro"):
            self.gate1 = RegionVarianceGate(channels)
            self.gate2 = RegionVarianceGate(channels)
            self.gate_1to3 = RegionVarianceGate(channels)
            with torch.no_grad():
                self.gate2.scale.fill_(0.25)
                self.gate_1to3.scale.fill_(0.25)
            self.evidence3 = Evidence(channels)
            self.evidence2 = Evidence(channels)
            self.fuse2 = FastNormalizedFusion(2)
            self.fuse1 = FastNormalizedFusion(3)
        elif active_paths == ("macro", "meso"):
            self.gate1 = RegionVarianceGate(channels)
            self.evidence2 = Evidence(channels)
            self.fuse1 = FastNormalizedFusion(2)
        elif active_paths == ("macro", "micro"):
            self.gate_1to3 = RegionVarianceGate(channels)
            self.evidence3 = Evidence(channels)
            self.fuse1 = FastNormalizedFusion(2)
        elif active_paths == ("meso", "micro"):
            self.gate2 = RegionVarianceGate(channels)
            self.evidence3 = Evidence(channels)
            self.fuse2 = FastNormalizedFusion(2)
        else:
            raise ValueError(f"Unsupported active_paths combination: {active_paths}")

    @staticmethod
    def _split_4_from_meso(meso: torch.Tensor, batch: int) -> torch.Tensor:
        half_h = meso.shape[2] // 2
        left, right = meso[:batch], meso[batch:]
        return torch.cat(
            (left[:, :, :half_h], right[:, :, :half_h], left[:, :, half_h:], right[:, :, half_h:]),
            dim=0,
        )

    @staticmethod
    def _split_4_from_macro(macro: torch.Tensor) -> torch.Tensor:
        half_h, half_w = macro.shape[2] // 2, macro.shape[3] // 2
        return torch.cat(
            (
                macro[:, :, :half_h, :half_w],
                macro[:, :, :half_h, half_w:],
                macro[:, :, half_h:, :half_w],
                macro[:, :, half_h:, half_w:],
            ),
            dim=0,
        )

    def forward(self, feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.active_paths == ("macro", "meso", "micro"):
            assert self.gate1 and self.gate2 and self.gate_1to3 and self.evidence2 and self.evidence3 and self.fuse1 and self.fuse2
            f1, f2, f3 = feats["macro"], feats["meso"], feats["micro"]
            batch, half_w = f1.shape[0], f1.shape[3] // 2
            parents_2 = torch.cat((f1[..., :half_w], f1[..., half_w:]), dim=0)
            p2 = torch.addcmul(f2, f2, self.gate1(parents_2))
            p3 = torch.addcmul(
                f3,
                f3,
                self.gate2(self._split_4_from_meso(p2, batch)) + self.gate_1to3(self._split_4_from_macro(f1)),
            )
            ev3 = self.evidence3(f3)
            e3_to_2 = _reassemble_3to2(ev3)
            n2 = self.fuse2(p2, e3_to_2)
            e2_to_1 = _reassemble_meso(self.evidence2(n2))
            e3_to_1 = _reassemble_micro(ev3)
            n1 = self.fuse1(f1, e2_to_1, e3_to_1)
            return {"macro": n1, "meso": n2, "micro": p3}

        if self.active_paths == ("macro", "meso"):
            assert self.gate1 and self.evidence2 and self.fuse1
            f1, f2 = feats["macro"], feats["meso"]
            half_w = f1.shape[3] // 2
            parents_2 = torch.cat((f1[..., :half_w], f1[..., half_w:]), dim=0)
            p2 = torch.addcmul(f2, f2, self.gate1(parents_2))
            e2_to_1 = _reassemble_meso(self.evidence2(p2))
            n1 = self.fuse1(f1, e2_to_1)
            return {"macro": n1, "meso": p2}

        if self.active_paths == ("macro", "micro"):
            assert self.gate_1to3 and self.evidence3 and self.fuse1
            f1, f3 = feats["macro"], feats["micro"]
            p3 = torch.addcmul(f3, f3, self.gate_1to3(self._split_4_from_macro(f1)))
            e3_to_1 = _reassemble_micro(self.evidence3(f3))
            n1 = self.fuse1(f1, e3_to_1)
            return {"macro": n1, "micro": p3}

        assert self.gate2 and self.evidence3 and self.fuse2
        f2, f3 = feats["meso"], feats["micro"]
        batch = f2.shape[0] // 2
        p3 = torch.addcmul(f3, f3, self.gate2(self._split_4_from_meso(f2, batch)))
        e3_to_2 = _reassemble_3to2(self.evidence3(f3))
        n2 = self.fuse2(f2, e3_to_2)
        return {"meso": n2, "micro": p3}


# --------------------------------------------------------------------------- #
# Head: Region GeM + Std Pooling and Lightweight Second-Order iSQRT-COV
# --------------------------------------------------------------------------- #
class ISqrtCovPool(nn.Module):
    """Lightweight second-order cross-channel matrix power normalized covariance pooling (Li et al., CVPR 2018)."""

    def __init__(self, in_channels: int, cov_dim: int = 16, n_iter: int = 5, eps: float = 1e-4):
        super().__init__()
        if cov_dim < 2:
            raise ValueError("cov_dim must be >= 2 when ISqrtCovPool is enabled.")
        self.cov_dim = int(cov_dim)
        self.n_iter = int(n_iter)
        self.eps = float(eps)
        self.out_dim = self.cov_dim * (self.cov_dim + 1) // 2
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, self.cov_dim, 1, bias=False),
            nn.BatchNorm2d(self.cov_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        triu = torch.triu_indices(self.cov_dim, self.cov_dim)
        self.register_buffer("triu_row", triu[0], persistent=False)
        self.register_buffer("triu_col", triu[1], persistent=False)

    triu_row: torch.Tensor
    triu_col: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            work = torch.promote_types(z.dtype, torch.float32)
            zw = z.to(work).flatten(2)
            zw = zw - zw.mean(dim=2, keepdim=True)
            n = zw.shape[2]
            eye = torch.eye(self.cov_dim, device=zw.device, dtype=work)
            cov = torch.bmm(zw, zw.transpose(1, 2)) / max(1, n) + self.eps * eye
            tr = cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-5)
            y = cov / tr
            z_ns = eye.expand_as(cov)
            for _ in range(self.n_iter):
                t = 0.5 * (3.0 * eye - torch.bmm(z_ns, y))
                y = torch.bmm(y, t)
                z_ns = torch.bmm(t, z_ns)
            sqrt_cov = y * tr.sqrt()
            return sqrt_cov[:, self.triu_row, self.triu_col]


class RegionGeMStd(nn.Module):
    """Pool each region ``(N, C, h, w) -> (N, 2C)`` via learnable GeM(|X|) + spatial std (FP32)."""

    def __init__(self, p_init: float = 2.5, p_max: float = 6.0, eps: float = 1e-4):
        super().__init__()
        if p_init <= 1.0:
            raise ValueError("p_init must be strictly greater than 1.0.")
        self.raw_p = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(p_init) - 1.0))))
        self.p_max = float(p_max)
        self.eps = float(eps)

    @property
    def p(self) -> torch.Tensor:
        return (1.0 + F.softplus(self.raw_p)).clamp(max=self.p_max)

    def _check_input_dim(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            p = self.p
            x = x.to(p.dtype)
            gem = x.abs().clamp_min(self.eps).pow(p).mean(dim=(2, 3)).pow(1.0 / p)
            std = (x.var(dim=(2, 3), unbiased=False) + self.eps).sqrt()
            return torch.cat((gem, std), dim=1)


def _by_region(v: torch.Tensor, regions: int) -> torch.Tensor:
    return v.view(regions, v.shape[0] // regions, v.shape[1]).transpose(0, 1)


# --------------------------------------------------------------------------- #
# Configuration & Full Model
# --------------------------------------------------------------------------- #
class TSSStegNetConfig(dict[str, Any]):
    """Hyperparameter configuration stored inside checkpoints for reconstruction."""

    DEFAULTS: ClassVar[dict[str, Any]] = {
        "architecture": ARCHITECTURE,
        "content_prior": False,
        "srm_init": "srm",
        "srm_trainable": True,
        "tlu_threshold": 3.0,
        "stem_width": 24,
        "stem_blocks": 3,
        "width": 48,
        "mid_channels": 96,
        "feature_channels": 96,
        "csp_blocks": 1,
        "active_paths": ("macro", "meso", "micro"),
        "use_bineck": True,
        "embed": 64,
        "embed_norm": "layer",
        "cov_dim": 16,
        "dropout": 0.2,
        "drop_path": 0.0,
        "paired_dropout": True,
        "gem_p": 2.5,
        "num_classes": 2,
        "normalization": "batchrenorm",
        "renorm_momentum": 0.01,
        "renorm_rmax": 3.0,
        "renorm_dmax": 5.0,
    }
    CHECKPOINT_FALLBACK: ClassVar[dict[str, Any]] = {
        "architecture": ARCHITECTURE,
        "content_prior": False,
        "active_paths": ("macro", "meso", "micro"),
        "use_bineck": True,
        "embed_norm": "layer",
        "normalization": "batchrenorm",
        "cov_dim": 16,
    }

    def __init__(self, **overrides: Any):
        unknown = set(overrides) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown TSSStegNetConfig arguments: {sorted(unknown)}")
        merged = dict(self.DEFAULTS)
        merged.update(overrides)
        merged["active_paths"] = _normalize_active_paths(merged["active_paths"])
        merged["use_bineck"] = bool(merged["use_bineck"])
        merged["srm_init"] = _normalize_srm_init(str(merged["srm_init"]))
        merged["cov_dim"] = int(merged["cov_dim"])
        merged["embed"] = int(merged["embed"])
        super().__init__(merged)

        if self["architecture"] not in _COMPAT_ARCHITECTURES:
            raise ValueError(f"Expected architecture '{ARCHITECTURE}', got '{self['architecture']}'.")
        if self["content_prior"] is not False:
            raise ValueError("content_prior must be False: TSS-StegNet is 100% blind.")
        if self["embed_norm"] not in ("layer", "batch"):
            raise ValueError("embed_norm must be 'layer' or 'batch'.")
        if self["embed"] < 1:
            raise ValueError("embed must be >= 1.")
        if self["normalization"] not in ("batchrenorm", "batch"):
            raise ValueError("normalization must be 'batchrenorm' or 'batch'.")
        if self["cov_dim"] != 0 and self["cov_dim"] < 2:
            raise ValueError("cov_dim must be 0 (disabled) or >= 2.")
        if int(self["csp_blocks"]) < 1:
            raise ValueError("csp_blocks must be >= 1.")
        if not (0 < self["renorm_momentum"] <= 1 and self["renorm_rmax"] >= 1 and self["renorm_dmax"] >= 0):
            raise ValueError("Renorm bounds: 0 < momentum <= 1, rmax >= 1, dmax >= 0.")


class TSSStegNet(nn.Module):
    """Tri-Scale Spatial Steganalysis Network."""

    MEMORY_MODES = ("off", "balanced")
    PATH_NAMES = PATH_NAMES

    def __init__(self, memory_saver: str = "balanced", **overrides: Any):
        super().__init__()
        if memory_saver not in self.MEMORY_MODES:
            raise ValueError(f"memory_saver must be one of {self.MEMORY_MODES}")
        self.memory_saver = memory_saver
        cfg = TSSStegNetConfig(**overrides)
        self.config: dict[str, Any] = dict(cfg)

        width = cfg["width"]
        mid = cfg["mid_channels"]
        channels = cfg["feature_channels"]
        csp_blocks = cfg["csp_blocks"]
        classes = cfg["num_classes"]
        embed_dim = cfg["embed"]
        self.active_paths: tuple[str, ...] = cfg["active_paths"]
        self.path_names: tuple[str, ...] = tuple(_PATH_LABEL[p] for p in self.active_paths)
        self.use_bineck: bool = bool(cfg["use_bineck"])
        self.cov_dim: int = cfg["cov_dim"]

        self.srm = SRMTLU(
            threshold=cfg["tlu_threshold"],
            srm_init=cfg["srm_init"],
            trainable=cfg["srm_trainable"],
        )
        self.stem = SharedStem(30, cfg["stem_width"], cfg["stem_blocks"], width)
        self.macro: MacroPath | None = MacroPath(width, mid, channels, csp_blocks, cfg["drop_path"]) if "macro" in self.active_paths else None
        self.meso: MesoPath | None = MesoPath(width, mid, channels, csp_blocks, cfg["drop_path"]) if "meso" in self.active_paths else None
        self.micro: MicroPath | None = MicroPath(width, mid, channels, csp_blocks, cfg["drop_path"]) if "micro" in self.active_paths else None

        self.neck: RegionStatBiNeck | None = (
            RegionStatBiNeck(channels, active_paths=self.active_paths)
            if (len(self.active_paths) >= 2 and self.use_bineck)
            else None
        )

        self.regions: tuple[int, ...] = tuple(_PATH_REGIONS[p] for p in self.active_paths)
        self.pool = nn.ModuleList(RegionGeMStd(cfg["gem_p"]) for _ in self.active_paths)

        embed_norm = nn.LayerNorm if cfg["embed_norm"] == "layer" else nn.BatchNorm1d
        self.embed = nn.ModuleList(
            nn.Sequential(
                nn.Linear(regions * 2 * channels, embed_dim),
                embed_norm(embed_dim),
                nn.LeakyReLU(0.2),
            )
            for regions in self.regions
        )
        if self.cov_dim > 0:
            self.cov_pool: ISqrtCovPool | None = ISqrtCovPool(channels, self.cov_dim)
            self.cov_embed: nn.Sequential | None = nn.Sequential(
                nn.LayerNorm(self.cov_pool.out_dim),
                nn.Linear(self.cov_pool.out_dim, embed_dim),
                embed_norm(embed_dim),
                nn.LeakyReLU(0.2),
            )
            head_in_dim = (len(self.active_paths) + 1) * embed_dim
        else:
            self.cov_pool = None
            self.cov_embed = None
            head_in_dim = len(self.active_paths) * embed_dim

        self.head = nn.Sequential(
            SharedPairDropout(cfg["dropout"], paired=bool(cfg["paired_dropout"])),
            nn.Linear(head_in_dim, classes),
        )
        self.aux = nn.ModuleList(
            nn.Sequential(nn.BatchNorm1d(2 * channels), nn.Linear(2 * channels, classes))
            for _ in self.active_paths
        )

        self.reset_parameters()
        if cfg["normalization"] == "batchrenorm":
            _use_batch_renorm(self, cfg)

    def configure_renorm(self, warmup_steps: int, ramp_steps: int) -> None:
        for module in self.modules():
            if isinstance(module, _BatchRenorm):
                module.warmup_steps.fill_(int(warmup_steps))
                module.ramp_steps.fill_(max(1, int(ramp_steps)))

    def reset_parameters(self) -> None:
        gate_convs = {
            id(m.conv) for m in self.modules() if isinstance(m, (CBDI, RegionVarianceGate, LocalVarianceGate))
        }
        for name, module in self.named_modules():
            if isinstance(module, nn.Conv2d) and not name.startswith("srm."):
                if id(module) in gate_convs:
                    nn.init.normal_(module.weight, std=0.01)
                else:
                    nn.init.kaiming_normal_(module.weight, a=0.2, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(module, (_BatchRenorm, nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, (CSPVAMBlock, CSPCBDIBlock, CSPLVGBlock)):
                bn2 = module.conv2[1]
                if isinstance(bn2, (_BatchRenorm, nn.BatchNorm2d)) and bn2.weight is not None:
                    nn.init.constant_(bn2.weight, 0.1)
            elif isinstance(module, (CBDI, RegionVarianceGate)):
                nn.init.normal_(module.fc.weight, std=0.01)
        last_head = self.head[-1]
        if isinstance(last_head, nn.Linear):
            nn.init.normal_(last_head.weight, std=0.01)
        for aux in self.aux:
            if isinstance(aux, nn.Sequential) and isinstance(aux[-1], nn.Linear):
                nn.init.normal_(aux[-1].weight, std=0.01)

    def _cov_map(self, maps: dict[str, torch.Tensor]) -> torch.Tensor:
        if "macro" in maps:
            return maps["macro"]
        if "meso" in maps:
            return _reassemble_meso(maps["meso"])
        return _reassemble_micro(maps["micro"])

    def paths(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        saver = self.memory_saver != "off"
        t = self.stem(run_block(self.srm, x, saver), saver)
        out: dict[str, torch.Tensor] = {}
        if self.macro is not None:
            out["macro"] = self.macro(t)
        if self.meso is not None:
            out["meso"] = self.meso(t)
        if self.micro is not None:
            out["micro"] = self.micro(t)
        return out

    def pooled(self, features: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        return [
            _by_region(pool(features[name]), regions)
            for name, pool, regions in zip(self.active_paths, self.pool, self.regions)
        ]

    @overload
    def forward(self, x: torch.Tensor, return_aux: Literal[False] = False) -> torch.Tensor: ...

    @overload
    def forward(self, x: torch.Tensor, return_aux: Literal[True]) -> tuple[torch.Tensor, list[torch.Tensor]]: ...

    @overload
    def forward(
        self, x: torch.Tensor, return_aux: bool
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]: ...

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if x.dim() != 4 or x.shape[1] != 1 or x.shape[2] % 16 or x.shape[3] % 16:
            raise ValueError(f"Expected (B, 1, H, W) with H, W multiples of 16; got {tuple(x.shape)}")
        features = self.paths(x)
        neck_out = self.neck(features) if self.neck is not None else features
        dtype = next(self.head.parameters()).dtype
        fused = [
            embed(v.flatten(1).to(dtype))
            for embed, v in zip(self.embed, self.pooled(neck_out))
        ]
        if self.cov_pool is not None and self.cov_embed is not None:
            fused.append(self.cov_embed(self.cov_pool(self._cov_map(neck_out)).to(dtype)))
        logits = self.head(torch.cat(fused, dim=1))
        if not return_aux:
            return logits
        aux_out = [head(v.mean(dim=1).to(dtype)) for head, v in zip(self.aux, self.pooled(features))]
        return logits, aux_out

    def diagnostics(self) -> dict[str, Any]:
        def rounded(vals: Any) -> list[float]:
            return [round(float(v), 3) for v in vals]

        norms = [m for m in self.modules() if isinstance(m, _BatchRenorm)]
        renorm = (
            {"steps": int(norms[0].num_batches_tracked), "limits": rounded(norms[0].limits())}
            if norms
            else {}
        )
        gates: list[torch.Tensor] = []
        if self.meso is not None:
            gates.extend(m.scale.detach() for m in self.meso.modules() if isinstance(m, CBDI))
        if self.micro is not None:
            gates.extend(m.scale.detach() for m in self.micro.modules() if isinstance(m, LocalVarianceGate))
        fuse1_vals: list[float] = []
        fuse2_vals: list[float] = []
        if self.neck is not None:
            for g in (self.neck.gate1, self.neck.gate2, self.neck.gate_1to3):
                if g is not None:
                    gates.append(g.scale.detach())
            if self.neck.fuse1 is not None:
                fuse1_vals = rounded(F.relu(self.neck.fuse1.weight.detach()))
            if self.neck.fuse2 is not None:
                fuse2_vals = rounded(F.relu(self.neck.fuse2.weight.detach()))
        gem_ps = [pool.p.detach() for pool in self.pool if isinstance(pool, RegionGeMStd)]
        return {
            "renorm": renorm,
            "gem_p": rounded(gem_ps),
            "fuse1": fuse1_vals,
            "fuse2": fuse2_vals,
            "gate_scale": rounded(gates),
        }


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def inference_parameters(model: TSSStegNet) -> int:
    return sum(
        p.numel() for name, p in model.named_parameters() if not name.startswith("aux.")
    )


def parameter_table(model: TSSStegNet) -> list[tuple[str, int]]:
    blocks: list[tuple[str, nn.Module]] = [
        ("SRM-ZeroMean-TLU-BRN", model.srm),
        ("Shared Stem (full resolution)", model.stem),
    ]
    if model.macro is not None:
        blocks.append(("Macro Path (CSP-VAM)", model.macro))
    if model.meso is not None:
        blocks.append(("Meso Path (Siamese CSP-CBDI)", model.meso))
    if model.micro is not None:
        blocks.append(("Micro Path (Siamese CSP-QLVG)", model.micro))
    if model.neck is not None:
        blocks.append(("Region Stat-BiNeck", model.neck))
    blocks.append(("GeM+Std Pooling", model.pool))
    if model.cov_pool is not None and model.cov_embed is not None:
        blocks.append(("iSQRT-COV + Embed", nn.ModuleList([model.cov_pool, model.cov_embed])))
    blocks.append(("Embedding + Joint Head", nn.ModuleList([model.embed, model.head])))
    blocks.append(("Auxiliary Heads (train only)", model.aux))
    rows = [(name, count_parameters(mod, trainable_only=False)) for name, mod in blocks]
    rows.append(("TOTAL (train)", count_parameters(model, trainable_only=False)))
    rows.append(("TOTAL (inference)", inference_parameters(model)))
    return rows


def estimate_gmacs(model: TSSStegNet, image_size: tuple[int, int] = (256, 256), include_aux: bool = False) -> float:
    macs = 0
    handles: list[Any] = []

    def conv_hook(mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        nonlocal macs
        assert isinstance(mod, nn.Conv2d) and isinstance(out, torch.Tensor)
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        macs += b * c_out * h_out * w_out * (mod.in_channels // mod.groups) * k_h * k_w

    def linear_hook(mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
        nonlocal macs
        assert isinstance(mod, nn.Linear)
        batch_elems = inp[0].numel() // mod.in_features
        macs += batch_elems * mod.in_features * mod.out_features

    for name, mod in model.named_modules():
        if not include_aux and name.startswith("aux."):
            continue
        if isinstance(mod, nn.Conv2d):
            handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(linear_hook))

    was_training = model.training
    param_device = next(model.parameters()).device
    param_dtype = next(model.parameters()).dtype
    is_cl = any(p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last) for p in model.parameters())
    model.eval()
    try:
        dummy = torch.zeros((1, 1, int(image_size[0]), int(image_size[1])), device=param_device, dtype=param_dtype)
        if is_cl:
            dummy = dummy.to(memory_format=torch.channels_last)
        with torch.no_grad():
            model(dummy, return_aux=include_aux)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return macs / 1e9



# Backward-compatible aliases
TSStegNet = TSSStegNet
TSStegNetConfig = TSSStegNetConfig

# --------------------------------------------------------------------------- #
# Self-test: python tss_stegnet.py
# --------------------------------------------------------------------------- #
def self_test(device: str | None = None, batch_size: int = 4, verbose: bool = True, **overrides: Any) -> TSSStegNet:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    say = print if verbose else (lambda *a, **k: None)
    torch.manual_seed(0)

    # 1. LocalVariance double-precision gradcheck
    probe = torch.randn(2, 3, 6, 5, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(local_variance, (probe,), eps=1e-6, atol=1e-5), "local_variance gradcheck failed"
    ref = (
        F.avg_pool2d(probe * probe, 3, 1, 1, count_include_pad=False)
        - F.avg_pool2d(probe, 3, 1, 1, count_include_pad=False) ** 2
    ).clamp_min(0)
    assert torch.allclose(local_variance(probe), ref, atol=1e-10)

    # 2. Normalized 30-kernel zero-sum SRM bank + ZeroMeanConv2d DC-rejection test
    bank = srm_kernels(normalize=True)
    assert bank.shape == (30, 1, 5, 5) and float(bank.sum(dim=(1, 2, 3)).abs().max()) < 1e-6
    assert torch.allclose(bank.abs().amax(dim=(1, 2, 3)), torch.ones(30), atol=1e-6)

    dc_probe = SRMTLU(threshold=3.0).to(device)
    with torch.no_grad():
        dc_probe.conv.weight.add_(0.15)  # inject artificial DC drift
        flat = torch.full((1, 1, 16, 16), 128.0, device=device)
        dc_leak = float(dc_probe.conv(flat).abs().max())
    assert dc_leak < 1e-4, f"ZeroMeanConv2d DC leak too high: {dc_leak}"
    say(f"ZeroMeanConv2d DC-rejection verified (max leak={dc_leak:.2e} at DC=+0.15, I=128).")

    # 2b. Q-LVG quadrant-isolation check (perturbing Q1 only changes Q1; Q2/Q3/Q4 unchanged)
    qlvg = LocalVarianceGate(8).to(device).eval()
    q_in = torch.randn(4, 8, 16, 16, device=device)
    q_mod = q_in.clone()
    q_mod[0, :, 2, 2] += 5.0
    with torch.no_grad():
        q_out = qlvg(q_in)
        q_out_mod = qlvg(q_mod)
    assert not torch.equal(q_out[0], q_out_mod[0]), "Q-LVG did not respond to Q1 perturbation"
    assert torch.equal(q_out[1:], q_out_mod[1:]), "Q-LVG leaked Q1 perturbation into Q2/Q3/Q4"
    say("Q-LVG quadrant isolation verified (Q1 changed, Q2/Q3/Q4 bit-exact).")

    # 3. memory_saver='balanced' vs 'off' exact gradient & BRN buffer equivalence
    ref_model = TSSStegNet(memory_saver="off", **overrides).double()
    x_chk = torch.randint(0, 256, (4, 1, 64, 64)).double()
    y_chk = torch.tensor([0, 1, 0, 1])
    results: dict[str, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
    for mode in TSSStegNet.MEMORY_MODES:
        clone = TSSStegNet(memory_saver=mode, **overrides).double()
        clone.load_state_dict(ref_model.state_dict())
        clone.train()
        clone.configure_renorm(0, 1)
        for norm in clone.modules():
            if isinstance(norm, _BatchRenorm):
                norm.num_batches_tracked.fill_(10)
        torch.manual_seed(1)
        logits, aux = clone(x_chk, return_aux=True)
        (F.cross_entropy(logits, y_chk) + torch.stack([F.cross_entropy(a, y_chk) for a in aux]).sum()).backward()
        results[mode] = (
            {n: p.grad.clone() for n, p in clone.named_parameters() if p.grad is not None},
            {n: b.clone() for n, b in clone.named_buffers() if "running" in n or "num_batches_tracked" in n},
        )
    for part in (0, 1):
        for name, val in results["off"][part].items():
            assert torch.allclose(val, results["balanced"][part][name], rtol=1e-6, atol=1e-9), name
    say("Memory saver equivalence verified.")

    # 4. Print default model breakdown + shape/region-isolation check
    model = TSSStegNet(**overrides).to(device)
    for name, count in parameter_table(model):
        say(f"  {name:<32} {count:>12,}")
    say(f"  Estimated GMAC (256x256)         {estimate_gmacs(model):>12.3f}")

    if model.active_paths == ALL_PATHS and model.neck is not None:
        model.eval()
        channels = model.config["feature_channels"]
        h_out, half = 64, 32
        x = torch.randint(0, 256, (2, 1, 256, 256), device=device).float()
        with torch.no_grad():
            feats = model.paths(x)
            nout = model.neck(feats)
            logits, aux = model(x, return_aux=True)
        f1, f2, f3 = feats["macro"], feats["meso"], feats["micro"]
        n1, n2, p3 = nout["macro"], nout["meso"], nout["micro"]
        assert f1.shape == n1.shape == (2, channels, h_out, h_out)
        assert f2.shape == n2.shape == (4, channels, h_out, half)
        assert f3.shape == p3.shape == (8, channels, half, half)
        assert logits.shape == (2, 2) and all(a.shape == (2, 2) for a in aux)

        with torch.no_grad():
            neck = model.neck.float()
            g1, g2, g3 = (torch.randn_like(f.float()) for f in (f1, f2, f3))
            base_out = neck({"macro": g1, "meso": g2, "micro": g3})
            g1_mod = g1.clone()
            g1_mod[..., :half] += 1.0
            td_out = neck({"macro": g1_mod, "meso": g2, "micro": g3})
            assert not torch.equal(td_out["meso"][:2], base_out["meso"][:2]) and torch.equal(td_out["meso"][2:], base_out["meso"][2:])
            assert torch.equal(td_out["micro"][2:4], base_out["micro"][2:4]) and torch.equal(td_out["micro"][6:], base_out["micro"][6:])
            g3_mod = g3.clone()
            g3_mod[6:] += 1.0
            bu_out = neck({"macro": g1, "meso": g2, "micro": g3_mod})
            assert torch.equal(bu_out["meso"][:2], base_out["meso"][:2]) and not torch.equal(bu_out["meso"][2:], base_out["meso"][2:])
            assert torch.equal(bu_out["macro"][..., :half], base_out["macro"][..., :half])
        say("  Full 3-path TSS-StegNet shapes & region isolation verified.")

    # 5. Sweep ALL 11 ablation variants
    variants: list[tuple[tuple[str, ...], bool]] = [
        (("macro",), False),
        (("meso",), False),
        (("micro",), False),
        (("macro", "meso"), False),
        (("macro", "meso"), True),
        (("macro", "micro"), False),
        (("macro", "micro"), True),
        (("meso", "micro"), False),
        (("meso", "micro"), True),
        (("macro", "meso", "micro"), False),
        (("macro", "meso", "micro"), True),
    ]
    xb = torch.randint(0, 256, (batch_size, 1, 256, 256), device=device).float()
    yb = torch.arange(batch_size, device=device) % 2
    for paths, use_bn in variants:
        m = TSSStegNet(memory_saver="off", active_paths=paths, use_bineck=use_bn).to(device)
        m.train()
        logits, aux = m(xb, return_aux=True)
        assert logits.shape == (batch_size, 2) and len(aux) == len(paths)
        loss = F.cross_entropy(logits.float(), yb) + torch.stack([F.cross_entropy(a.float(), yb) for a in aux]).sum()
        loss.backward()
        for pname, param in m.named_parameters():
            if not param.requires_grad:
                continue
            assert param.grad is not None, f"[{paths}, bineck={use_bn}] Missing grad: {pname}"
            assert torch.isfinite(param.grad).all(), f"[{paths}, bineck={use_bn}] Non-finite grad: {pname}"
            assert float(param.grad.abs().sum()) > 0, f"[{paths}, bineck={use_bn}] Zero grad: {pname}"
        say(f"  PASS variant {str(paths):<30} bineck={str(use_bn):<5} infer={inference_parameters(m):>7,} gmac={estimate_gmacs(m):.3f}")
        del m
    say(f"self_test TSS-StegNet PASS ({device}, all 11 variants verified).")
    return model


if __name__ == "__main__":
    self_test(batch_size=4)
