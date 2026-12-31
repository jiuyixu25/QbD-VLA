"""Rotation of the two operands of a linear layer before rounding (no calibration data).

For a linear layer ``y = x W^T`` and an orthogonal matrix ``R`` (``R R^T = I``),

    (x R) (W R)^T = x W^T,

so rotating the input and every row of the weight with the same ``R`` leaves the layer unchanged at full
precision; only the rounding grids see the rotated operands. A token whose magnitude sits in a few channels
becomes dense after the rotation, so the step of its per-token grid is no longer set by its largest channel, and
the rows of the weight lose their outlier columns in the same way. This is the mechanism of the rotation-based
quantizers (QuIP, QuaRot, DuQuant); the variant here draws ``R`` at random and estimates nothing from data.

``R`` is a product of ``rounds`` factors ``P D H``: a random permutation of the input features, random signs, and
a block-diagonal orthonormal Hadamard matrix with blocks of ``block`` features. A width that is not a multiple of
``block`` ends in smaller power-of-two blocks (the binary digits of the remainder), so every width is covered and
``R`` stays orthogonal. One round spreads a channel over ``block`` features, two rounds over up to ``block**2``.
The permutations and signs are drawn from ``(seed, width)``: layers of one input width share one rotation, so
layers that read the same tensor (the query, key and value projections of an attention block, the two input
projections of a gated MLP) share one rotated, rounded input, and a configuration is reproducible across
processes and machines. ``per_layer`` draws an independent rotation for every layer instead.

At run time the rotation of the input is one gather, one sign flip and one small matrix product per round; the
rotated weight is stored, so the layer itself runs unchanged. By default a layer is rotated only where its input
is quantized: a weight-only level keeps the original basis and needs no rotation at run time.
"""

from __future__ import annotations

import hashlib
import math

import torch

__all__ = ["LayerRotation", "RotationBank"]


def _hadamard(n: int) -> torch.Tensor:
    """Orthonormal Hadamard matrix of size ``n`` (a power of two), Sylvester construction."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.ones(1, 1, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def _segments(width: int, block: int) -> list[tuple[int, int, int]]:
    """``(offset, length, size)``: the full blocks as one segment, then the remainder in powers of two."""
    out: list[tuple[int, int, int]] = []
    n_full = width // block
    off = n_full * block
    if n_full:
        out.append((0, off, block))
    rem = width - off
    size = block
    while rem:
        size //= 2
        if size < 1:
            raise AssertionError("unreachable: the remainder is below the block size")
        if rem >= size:
            out.append((off, size, size))
            off += size
            rem -= size
    return out


class LayerRotation:
    """The rotation of one layer: ``apply`` maps ``[..., width]`` float32 to ``[..., width]`` float32."""

    def __init__(self, width: int, block: int, perms: list[torch.Tensor], signs: list[torch.Tensor]):
        if block < 2 or block & (block - 1):
            raise ValueError(f"block must be a power of two >= 2, got {block}")
        self.width = int(width)
        self.block = int(block)
        self.perms = perms
        self.signs = signs
        self.segments = _segments(self.width, self.block)
        self._dev: dict = {}

    @property
    def rounds(self) -> int:
        return len(self.perms)

    def _on(self, device):
        got = self._dev.get(device)
        if got is None:
            sizes = sorted({size for _, _, size in self.segments if size > 1})
            got = ([p.to(device) for p in self.perms], [s.to(device) for s in self.signs],
                   {size: _hadamard(size).to(device) for size in sizes})
            self._dev[device] = got
        return got

    @torch.no_grad()
    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.width:
            raise ValueError(f"rotation built for width {self.width}, got a tensor of width {x.shape[-1]}")
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        perms, signs, hs = self._on(x.device)
        lead = x.shape[:-1]
        for perm, sign in zip(perms, signs):
            x = x.index_select(-1, perm) * sign
            parts = []
            for off, length, size in self.segments:
                seg = x[..., off:off + length]
                if size > 1:
                    seg = (seg.reshape(*lead, length // size, size) @ hs[size]).reshape(*lead, length)
                parts.append(seg)
            x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return x


class RotationBank:
    """Rotations by input width (by layer name with ``per_layer``), built on first use; ``get(name, width)`` is
    deterministic in ``(seed, width)``, respectively ``(seed, name, width)``."""

    def __init__(self, block: int = 64, rounds: int = 2, seed: int = 0, act_clip: float = 1.0,
                 per_layer: bool = False, weight_only_levels: bool = False):
        if block < 2 or block & (block - 1):
            raise ValueError(f"block must be a power of two >= 2, got {block}")
        if rounds < 1:
            raise ValueError(f"rounds must be >= 1, got {rounds}")
        if not 0.0 < act_clip <= 1.0:
            raise ValueError(f"act_clip must be in (0, 1], got {act_clip}")
        self.block = int(block)
        self.rounds = int(rounds)
        self.seed = int(seed)
        #: range of the per-token input grid as a fraction of the largest rotated magnitude of the token
        #: (1.0: the grid of the plain quantizer; a rotated token is dense, so a tighter range trades a few
        #: clipped features for a finer step)
        self.act_clip = float(act_clip)
        self.per_layer = bool(per_layer)
        #: by default a layer is rotated only where its input is quantized; ``True`` rotates the layers of a
        #: weight-only level as well (their inputs are then rotated, not rounded)
        self.weight_only_levels = bool(weight_only_levels)
        self._rot: dict[tuple[str, int], LayerRotation] = {}

    def get(self, name: str, width: int) -> LayerRotation | None:
        """The rotation of layer ``name``; ``None`` for a width below 2 (nothing to mix)."""
        if width < 2:
            return None
        key = (name if self.per_layer else "", int(width))
        rot = self._rot.get(key)
        if rot is None:
            digest = hashlib.sha1(f"{self.seed}|{key[0]}|{width}".encode()).digest()
            gen = torch.Generator().manual_seed(int.from_bytes(digest[:7], "little"))
            perms = [torch.randperm(width, generator=gen) for _ in range(self.rounds)]
            signs = [torch.randint(0, 2, (width,), generator=gen).to(torch.float32) * 2 - 1 for _ in range(self.rounds)]
            rot = LayerRotation(width, self.block, perms, signs)
            self._rot[key] = rot
        return rot

    def describe(self) -> dict:
        return {"kind": "block Hadamard with random permutations and signs", "block": self.block,
                "rounds": self.rounds, "seed": self.seed, "act_clip": self.act_clip,
                "shared": "per layer" if self.per_layer else "per input width",
                "layers": "all quantized layers" if self.weight_only_levels else "layers with quantized inputs"}

    def __len__(self) -> int:
        return len(self._rot)
