"""
Disentanglement via Latent Quantization
 - https://arxiv.org/abs/2305.18378
Code adapted from Jax version in https://github.com/kylehkhsu/latent_quantization

LatentQuantize performs *scalar* (per-dimension) quantization rather than
vector quantization. Each latent dimension is independently snapped to one of a
small set of learnable scalar `levels`. Concretely:

  - For codebook dimension i there is a 1-D grid `values_per_latent[i]` of
    `levels[i]` scalar values spanning [-0.5, 0.5] (zero kept in the middle).
    These grid values are LEARNABLE nn.Parameters when `optimize_values=True`.
  - Quantizing a latent vector = snap each coordinate to its nearest grid value.
  - The full (implicit) codebook is the Cartesian product of the per-dim grids;
    its size is prod(levels). A code is mapped to/from a single integer index via
    a mixed-radix `_basis` (cumulative product of levels).

The paper's claim: this factorized scalar grid acts as a strong inductive bias
for *disentanglement* — each latent axis is quantized independently, encouraging
axis-aligned, interpretable factors of variation.

Losses:
  - commitment_loss:   MSE(z.detach(), zhat) — pull the encoder output toward the
                       quantized code (encoder commits to the code).
  - quantization_loss: MSE(zhat.detach(), z) — pull the code toward the encoder
                       output (codebook/grid moves toward the data).
Total loss = commitment_loss_weight * commitment + quantization_loss_weight * quant.
Gradients pass through the snap via a straight-through estimator (STE).
"""

from __future__ import annotations
from typing import Callable, List

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from torch import Tensor, int32, nn
from torch.nn import Module
from torch.optim import Optimizer

# ===================================
# Helper Functions
# ===================================


def pack_one(t, pattern):
    # Flatten arbitrary middle dims into one axis (e.g. 'b * d' -> (b, n, d)),
    # returning the packed tensor and the shape spec `ps` needed to invert it.
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    # Inverse of pack_one: restore the flattened axis back to original dims.
    return unpack(t, ps, pattern)[0]


# ===================================
# LatentQuantize Class
# ===================================

class LatentQuantize(Module):
    """Scalar (per-dimension) quantizer with learnable level grids.

    Each of the `codebook_dim` latent coordinates is independently snapped to its
    nearest value on a learnable 1-D grid (`values_per_latent[i]`, length
    `levels[i]`). The implicit codebook is the Cartesian product of these grids
    (size = prod(levels)); codes map to integer indices via a mixed-radix
    `_basis`. This factorized scalar scheme is the paper's inductive bias for
    disentanglement.

    Key __init__ args:
        levels:                 per-dim level counts (list) or a single int reused
                                across all `codebook_dim` dims.
        dim:                    input feature dimension (input is (b, d, ...)).
        commitment_loss_weight: weight on MSE(z.detach(), zhat).
        quantization_loss_weight: weight on MSE(zhat.detach(), z).
        num_codebooks:          parallel codebooks; effective dim = codebook_dim * num_codebooks.
        codebook_dim:           number of quantized dims; if levels is a list, len(levels).
        keep_num_codebooks_dim: keep the codebook axis in outputs (forced True if num_codebooks>1).
        optimize_values:        make the per-dim grid values learnable nn.Parameters.
        in_place_codebook_optimizer: optional optimizer to update the grids in-place
                                during forward (used when values are NOT directly optimized).

    Shapes:
        forward in:  z   -> (b, d, ...) channel-first
        forward out: out -> (b, d, ...), indices -> (b, n[, c]), loss -> scalar
    """
    def __init__(
        self,
        levels: List[int] | int,
        dim: int,
        commitment_loss_weight: float | None = 0.1,
        quantization_loss_weight: float | None = 0.1,
        num_codebooks: int = 1,
        codebook_dim: int = -1,
        keep_num_codebooks_dim: bool | None = None,
        optimize_values: bool | None = True,
        in_place_codebook_optimizer: Callable[
            ..., Optimizer
        ] = None,  # Optimizer used to update the codebook embedding if using learnable_codebook
    ):
        """
        Initializes the LatentQuantization module.

        Args:
            levels (List[int]|init): The number of levels per codebook.
                If an int is provided, it is used for all codebooks.
            dim (int): The dimensionality of the input tensor.
                The input tensor is expected to be of shape [B D ...]
            num_codebooks (int): The number of codebooks to use.
                (default is 1)
            codebook_dim (int): the dimension of the codebook.
                If levels is a list, codebook_dim is the length of the list.
                (default to -1)
            keep_num_codebooks_dim (Optional[bool]): Whether to keep the number of codebooks dimension in the output tensor. If not provided, it is set to True if num_codebooks > 1, otherwise False.
            optimize_values (Optional[bool]): Whether to optimize the values of the codebook. If not provided, it is set to True.
        """
        super().__init__()

        self.dim = dim
        self.in_place_codebook_optimizer = in_place_codebook_optimizer
        # _levels: number of quantization steps per latent dimension (int32 tensor).
        _levels = torch.tensor(levels, dtype=int32)

        # if levels is an int, use it for all codebooks
        # Broadcast a scalar level to every codebook dimension.
        if isinstance(levels, int):
            try:
                _levels = _levels.repeat(codebook_dim)
            except RuntimeError as e:
                raise e
        self.register_buffer(
            "commitment_loss_weight",
            torch.tensor(commitment_loss_weight, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "quantization_loss_weight",
            torch.tensor(quantization_loss_weight, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("_levels", _levels, persistent=False)

        # _basis: mixed-radix place values [1, L0, L0*L1, ...] = cumprod of the
        # levels shifted by one. Dotting a per-dim code vector with _basis yields
        # a single flat integer index into the Cartesian-product codebook (and
        # // / % with _basis inverts it). Same trick as positional number systems.
        _basis = torch.cumprod(
            torch.concat([torch.tensor([1], dtype=int32), _levels[:-1]], dim=0), dim=0
        )
        self.register_buffer("_basis", _basis, persistent=False)

        self.codebook_dim = codebook_dim if codebook_dim > 0 else len(_levels)

        effective_codebook_dim = self.codebook_dim * num_codebooks
        self.num_codebooks = num_codebooks
        self.effective_codebook_dim = effective_codebook_dim

        keep_num_codebooks_dim = (
            keep_num_codebooks_dim if keep_num_codebooks_dim else num_codebooks > 1
        )
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        has_projections = self.dim != effective_codebook_dim
        self.project_in = (
            nn.Linear(self.dim, effective_codebook_dim)
            if has_projections
            else nn.Identity()
        )
        self.project_out = (
            nn.Linear(effective_codebook_dim, self.dim)
            if has_projections
            else nn.Identity()
        )
        self.has_projections = has_projections

        # Total codebook = Cartesian product of per-dim grids -> prod(levels).
        self.codebook_size = self._levels.prod().item()

        # Materialize every code once (enumerate 0..codebook_size-1) for reference.
        implicit_codebook = self.indices_to_codes(
            torch.arange(self.codebook_size), project_out=False
        )
        self.register_buffer("implicit_codebook", implicit_codebook, persistent=False)

        # Per-dimension scalar grids spanning [-0.5, 0.5]. Odd level counts use
        # linspace (includes endpoints AND exactly hits 0 in the middle); even
        # counts use arange/level - 0.5 so the grid still starts at -0.5 with 0
        # centered. Keeping 0 at the center stabilizes the quantized representation.
        values_per_latent = [
            torch.linspace(-0.5, 0.5, level)
            if level % 2 == 1
            else torch.arange(level) / level - 0.5
            for level in _levels
        ]  # ensure zero is in the middle and start is always -0.5

        # test, and check whether it would be in the parameters of the model or not
        # If optimize_values: register each grid as a learnable Parameter so the
        # quantization levels themselves are trained by the main optimizer.
        if optimize_values:
            self.values_per_latent = nn.ParameterList(
                [nn.Parameter(values) for values in values_per_latent]
            )
            # Optionally hand the grids to a dedicated in-place optimizer instead.
            if in_place_codebook_optimizer is not None:
                self.in_place_codebook_optimizer = in_place_codebook_optimizer(
                    self.values_per_latent
                )
        else:
            # Fixed (non-learnable) grids — plain tensors, no gradient updates.
            self.values_per_latent = values_per_latent  # are there any scenarios where this would have its gradients updated?

    # ===================================
    # Losses
    # ===================================

    def quantization_loss(self, z: Tensor, zhat: Tensor, reduce="mean") -> Tensor:
        """Quantization loss: moves the codebook/grid toward the encoder output.
        MSE between the (detached) quantized code and the live latent z, so only
        the codebook side receives gradient.
        """
        return F.mse_loss(zhat.detach(), z, reduction=reduce)

    def commitment_loss(self, z: Tensor, zhat: Tensor, reduce="mean") -> Tensor:
        """Commitment loss: makes the encoder commit to the chosen code.
        MSE between the (detached) latent z and the quantized code zhat, so only
        the encoder side receives gradient.
        """
        return F.mse_loss(z.detach(), zhat, reduction=reduce)

    # ===================================
    # Quantization Core
    # ===================================

    def quantize(self, z: Tensor) -> Tensor:
        """Quantizes z, returns quantized zhat, same shape as z.
        The quantization is done by measuring the distance between the input and the codebook values per latent dimension
        and returning the index of the closest codebook value.

        Flow (per codebook dim i):
            index_i = argmin_k |z[...,i] - values_per_latent[i][k]|   # nearest grid pt
            zhat_i  = values_per_latent[i][index_i]                   # snapped value
        Stacked over i -> zhat of shape (..., codebook_dim). The final
        `z + (quantize - z).detach()` is the straight-through estimator: forward
        value is the snapped grid point, but the gradient flows straight to z.
        """

        def distance(x, y):
            return torch.abs(x - y)

        index = torch.stack(
            [
                torch.argmin(
                    distance(z[..., i, None], self.values_per_latent[i]), dim=-1
                )
                for i in range(self.codebook_dim)
            ],
            dim=-1,
        )
        quantize = torch.stack(
            [
                self.values_per_latent[i][index[..., i]]
                for i in range(self.codebook_dim)
            ],
            dim=-1,
        )

        # Straight-through estimator (STE): forward = snapped `quantize`,
        # backward gradient = identity w.r.t. z (the snap is treated as a no-op).
        quantize = z + (quantize - z).detach()
        # half_width = self._levels // 2 / 2  # Renormalize to [-0.5, 0.5].
        return quantize  # / half_width

    # ===================================
    # Index <-> Code Conversions
    # ===================================

    def _scale_and_shift(self, zhat_normalized: Tensor) -> Tensor:
        """scale and shift zhat from [-0.5, 0.5] to [0, level_per_dim]"""
        half_width = self._levels // 2
        return (zhat_normalized * 2 * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat: Tensor) -> Tensor:
        """normalize zhat to [-0.5, 0.5]"""
        half_width = self._levels // 2
        return (zhat - half_width) / half_width / 2

    def codes_to_indices(self, zhat: Tensor) -> Tensor:
        """Converts a `code` which contains the number per latent to an index in the codebook.
        Scales each centered coordinate to integer level [0, level) then dots with
        the mixed-radix `_basis` to fold the per-dim levels into one flat index.
        """
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim=-1).to(int32)

    def indices_to_codes(self, indices: Tensor, project_out=True) -> Tensor:
        """Inverse of `codes_to_indices`.
        Recovers the per-dim integer levels via mixed-radix decode
        (idx // basis) % levels, then re-centers them back to [-0.5, 0.5].
        """

        indices = rearrange(indices, "... -> ... 1")
        # Mixed-radix decode: extract each dim's level index from the flat index.
        codes_non_centered = (indices // self._basis) % self._levels
        codes = self._scale_and_shift_inverse(codes_non_centered)

        if self.keep_num_codebooks_dim:
            codes = rearrange(codes, "... c d -> ... (c d)")

        if project_out:
            codes = self.project_out(codes)

        codes = rearrange(codes, "b ... d -> b d ...")

        return codes

    # ===================================
    # Forward / Projection
    # ===================================

    def quantize_and_project(self, z: Tensor, is_img_or_video, ps) -> Tensor:
        # Quantize -> integer indices -> merge codebook axes -> project back to
        # dim -> unpack spatial dims -> channel-first. Returns (codes, out, indices).
        codes = self.quantize(z)
        indices = self.codes_to_indices(codes)

        codes = rearrange(codes, "b n c d -> b n (c d)")

        out = self.project_out(codes)
        out = unpack_one(out, ps, "b * d")
        out = rearrange(out, "b ... d -> b d ...")

        indices = unpack_one(indices, ps, "b * c")

        if not self.keep_num_codebooks_dim:
            indices = rearrange(indices, "... 1 -> ...")
        return codes, out, indices

    def forward(self, z: Tensor) -> Tensor:
        """
        einstein notation
        b - batch
        n - sequence (or flattened spatial dimensions)
        d - feature dimension
        c - number of codebook dim

        Step-by-step:
            1. permute channel-first (b, d, ...) -> (b, ..., d); pack -> (b, n, d).
            2. project_in to effective codebook dim; split into codebooks:
               (b, n, c*d) -> (b, n, c, d).
            3. quantize: snap each coord to its nearest learnable grid value (STE).
            4. codes_to_indices: fold per-dim levels into flat integer indices.
            5. merge codebooks (b, n, c, d) -> (b, n, c*d); project_out -> dim.
            6. unpack spatial dims; permute back to channel-first (b, d, ...).
            7. (optional) in-place codebook optimizer step, then re-quantize.
            8. compute commitment + quantization losses vs. the ORIGINAL input;
               total = weighted sum.

        Returns: (out, indices, loss).
        """

        original_input = z
        should_inplace_optimize = self.in_place_codebook_optimizer is not None

        z = rearrange(z, "b d ... -> b ... d")
        z, ps = pack_one(z, "b * d")

        assert (
            z.shape[-1] == self.dim
        ), f"expected dimension of {self.dim} but found dimension of {z.shape[-1]}"

        # project in
        # Map dim -> effective_codebook_dim, then split the codebook axis out.
        z = self.project_in(z)
        z = rearrange(z, "b n (c d) -> b n c d", c=self.num_codebooks)

        codes = self.quantize(z)
        indices = self.codes_to_indices(codes)

        codes = rearrange(codes, "b n c d -> b n (c d)")

        out = self.project_out(codes)
        out = unpack_one(out, ps, "b * d")
        out = rearrange(out, "b ... d -> b d ...")

        indices = unpack_one(indices, ps, "b * c")

        if not self.keep_num_codebooks_dim:
            indices = rearrange(indices, "... 1 -> ...")

        # In-place codebook update: when grids are NOT directly optimized by the
        # main optimizer, run a local optimizer step on them mid-forward, then
        # re-quantize with the freshly-updated grids.
        if should_inplace_optimize and self.training and not self.optimize_values:
            # update codebook
            loss = (
                self.commitment_loss(z, out)
                if self.commitment_loss_weight != 0
                else torch.tensor(0.0)
            )
            loss += (
                self.quantization_loss(z, out)
                if self.quantization_loss_weight != 0
                else torch.tensor(0.0)
            )
            loss.backward()
            self.in_place_codebook_optimizer.step()
            self.in_place_codebook_optimizer.zero_grad()
            # quantize again
            codes = self.quantize(z)
            indices = self.codes_to_indices(codes)
            codes = rearrange(codes, "b n c d -> b n (c d)")
            out = self.project_out(codes)

            out = unpack_one(out, ps, "b * d")
            out = rearrange(out, "b ... d -> b d ...")

            indices = unpack_one(indices, ps, "b * c")

            if not self.keep_num_codebooks_dim:
                indices = rearrange(indices, "... 1 -> ...")

        # calculate losses
        # Both measured against the ORIGINAL pre-projection input. Commitment
        # pulls encoder->code; quantization pulls code->encoder. Either term is
        # skipped (zeroed) when not training or its weight is 0.
        commitment_loss = (
            self.commitment_loss(original_input, out)
            if self.training and self.commitment_loss_weight != 0
            else torch.tensor(0.0)
        )
        quantization_loss = (
            self.quantization_loss(original_input, out)
            if self.training and self.quantization_loss_weight != 0
            else torch.tensor(0.0)
        )

        loss = (
            self.commitment_loss_weight * commitment_loss
            + self.quantization_loss_weight * quantization_loss
        )

        return out, indices, loss
