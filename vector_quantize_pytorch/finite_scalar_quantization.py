"""
Finite Scalar Quantization (FSQ): VQ-VAE Made Simple - https://arxiv.org/abs/2309.15505
Code adapted from Jax version in Appendix A.1

Idea
----
FSQ replaces the learned (and EMA-updated) VQ-VAE codebook with a *fixed*,
parameter-free quantization scheme. Each latent channel `i` is squashed into a
bounded range and then rounded to one of `L_i` evenly-spaced levels. The
"codebook" is never trained: it is the implicit Cartesian product of the
per-dimension level sets, so the codebook size is simply

    codebook_size = prod(levels) = L_0 * L_1 * ... * L_{d-1}

A code (vector of rounded levels) maps to / from a single integer index via a
mixed-radix (positional) number system whose digit weights are the cumulative
products of the levels (`_basis`). Because there is no learned codebook, there
is no codebook-collapse problem and no auxiliary commitment/entropy losses are
required - gradients flow through the rounding via the straight-through
estimator (STE).
"""

from __future__ import annotations
from functools import wraps, partial
from contextlib import nullcontext
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn import Module
from torch import tensor, Tensor, int32, tanh, atanh, clamp
from torch.amp import autocast

import einx
from einops import rearrange, pack, unpack

import random

# ===================================
# Helper Functions
# ===================================

def exists(v):
    return v is not None

def default(*args):
    for arg in args:
        if exists(arg):
            return arg
    return None

def identity(t):
    return t

def maybe(fn):
    @wraps(fn)
    def inner(x, *args, **kwargs):
        if not exists(x):
            return x
        return fn(x, *args, **kwargs)
    return inner

def pack_one(t, pattern):
    return pack([t], pattern)

def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]

# ===================================
# Straight-Through Tensor Helpers
# ===================================

def round_ste(z):
    """ round with straight through gradients. """
    # Forward: z.round() (non-differentiable). Backward: gradient passes through
    # as identity (d/dz = 1), because `(zhat - z).detach()` has zero gradient.
    # i.e. value == round(z), grad == grad of z. This is the straight-through estimator.
    zhat = z.round()
    return z + (zhat - z).detach()

def floor_ste(z):
    """ floor with straight through gradients. """
    # Same STE trick as round_ste but with floor() in the forward pass.
    zhat = z.floor()
    return z + (zhat - z).detach()

# ===================================
# Main Class: FSQ
# ===================================

class FSQ(Module):
    """
    Finite Scalar Quantization module.

    Purpose
    -------
    A drop-in vector-quantizer that needs no learned codebook. Each of the
    `len(levels)` codebook channels is bounded (tanh / hard-clamp) and rounded
    via STE to one of `levels[i]` discrete values. The set of all reachable
    quantized vectors is the implicit codebook; its size is `prod(levels)`.

    Idea
    ----
    - bound(z): map z into the symmetric interval covering `L_i` levels, then
      round_ste to the nearest integer level and normalize to ~[-1, 1].
    - codes <-> indices: treat the per-dim level digits as a mixed-radix number
      with weights `_basis = cumprod([1, L_0, L_1, ...])`; the scalar index is
      `sum(level_digit_i * basis_i)`.

    Key __init__ args
    -----------------
    - levels: list/tuple of per-channel level counts L_i. Defines codebook_dim
      (= len(levels)) and codebook_size (= prod(levels)).
    - dim: input/output feature dim. If it differs from
      `len(levels) * num_codebooks`, linear in/out projections are inserted.
    - num_codebooks: number of independent FSQ codebooks applied in parallel
      (feature dim split into this many groups).
    - keep_num_codebooks_dim: whether to retain the explicit codebook axis `c`
      in the returned indices (forced True when num_codebooks > 1).
    - channel_first / return_indices / force_quantization_f32: I/O layout and
      numeric-precision toggles.

    Input / output shapes
    ---------------------
    Input z: (b, n, d) sequence, or (b, d, ...) image/video (channel-first).
    Output: (out, indices). `out` has the same spatial layout as the input;
    `indices` has shape (b, n[, c]) of int32 codebook indices (or None).
    """
    def __init__(
        self,
        levels: list[int] | tuple[int, ...],
        dim: int | None = None,
        num_codebooks = 1,
        keep_num_codebooks_dim: bool | None = None,
        scale: float | None = None,
        allowed_dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.float64),
        channel_first = False,
        projection_has_bias = True,
        return_indices = True,
        force_quantization_f32 = True,
        preserve_symmetry = False,
        noise_dropout = 0.,
        bound_hard_clamp = False,                   # for residual fsq, if input is pre-softclamped to the right range
        orthogonal_rotation = False                 # increase codebook utilization. ensure levels are symmetric! https://arxiv.org/abs/2307.13304v2
    ):
        super().__init__()

        assert not (any([l == 2 for l in levels]) and not preserve_symmetry), 'turn on `preserve_symmetry` for using any levels == 2, or use a greater level'

        if isinstance(levels, tuple):
            levels = list(levels)

        # _levels: per-channel level counts L_i, e.g. [8, 5, 5, 5].
        _levels = tensor(levels, dtype = int32)
        self.register_buffer('_levels', _levels, persistent = False)

        # _basis: positional (mixed-radix) digit weights = cumulative product of
        # the preceding levels, e.g. levels [8,5,5,5] -> basis [1, 8, 40, 200].
        # Used to fold a per-dim level vector into one scalar index (and back).
        _basis = torch.cumprod(tensor([1] + levels[:-1]), dim = 0, dtype = int32)
        self.register_buffer('_basis', _basis, persistent = False)

        self.scale = scale

        assert not (noise_dropout > 0 and not preserve_symmetry)
        self.preserve_symmetry = preserve_symmetry
        self.noise_dropout = noise_dropout

        # codebook_dim == number of quantized channels == len(levels).
        codebook_dim = len(levels)
        self.codebook_dim = codebook_dim

        # effective dim seen by quantizer = per-codebook dim times number of codebooks.
        effective_codebook_dim = codebook_dim * num_codebooks
        self.num_codebooks = num_codebooks
        self.effective_codebook_dim = effective_codebook_dim

        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        self.dim = default(dim, len(_levels) * num_codebooks)

        self.channel_first = channel_first

        # If input feature dim != quantized dim, add linear in/out projections;
        # otherwise quantize the features directly (Identity).
        has_projections = self.dim != effective_codebook_dim
        self.project_in = nn.Linear(self.dim, effective_codebook_dim, bias = projection_has_bias) if has_projections else nn.Identity()
        self.project_out = nn.Linear(effective_codebook_dim, self.dim, bias = projection_has_bias) if has_projections else nn.Identity()

        self.has_projections = has_projections

        self.return_indices = return_indices

        if return_indices:
            # The implicit codebook is the full product set of levels; size = prod(L_i).
            self.codebook_size = self._levels.prod().item()
            # Materialize every code by decoding all indices [0, codebook_size) -
            # purely for inspection/utilities; it is never trained.
            implicit_codebook = self._indices_to_codes(torch.arange(self.codebook_size))
            self.register_buffer('implicit_codebook', implicit_codebook, persistent = False)

        self.allowed_dtypes = allowed_dtypes
        self.force_quantization_f32 = force_quantization_f32

        # allow for a hard clamp

        self.bound_hard_clamp = bound_hard_clamp

        self.orthogonal_rotation = orthogonal_rotation

        if orthogonal_rotation:
            is_symmetric = len(set(levels)) == 1
            if not is_symmetric:
                print('orthogonal_rotation is not recommended for FSQ with asymmetric levels (i.e. where the number of bins differ across dimensions)')

            orthogonal_rot = torch.empty(codebook_dim, codebook_dim)
            nn.init.orthogonal_(orthogonal_rot)
            self.register_buffer('orthogonal_rot', orthogonal_rot)

    # ===================================
    # Bounding / Quantization
    # ===================================

    def bound(self, z, eps = 1e-3, hard_clamp = False):
        """
        Bound `z`, an array of shape (..., d), and round it onto the L_i levels.

        Flow (per channel i with L = levels[i]):
          1. Squash z into [-1, 1] with tanh (or hard clamp for pre-clamped input).
          2. Affine scale/shift it to span the L_i integer levels: width
             `half_l ~= (L-1)/2`. For even L, an extra 0.5 `offset` (and a
             matching `shift = atanh(offset/half_l)` applied before tanh)
             re-centers the grid so levels stay symmetric about 0.
          3. round_ste to the nearest integer level (STE keeps it differentiable).
          4. Normalize by `half_width = L // 2` so codes live in ~[-1, 1].
        """
        # tanh (smooth, invertible via atanh) vs hard clamp (used when the input
        # is already pre-softclamped, e.g. residual FSQ); atanh inverts the shift.
        maybe_tanh = tanh if not hard_clamp else partial(clamp, min = -1., max = 1.)
        maybe_atanh = atanh if not hard_clamp else identity

        half_l = (self._levels - 1) * (1 + eps) / 2          # half the span across L levels (eps avoids saturating tanh at the edges)
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0) # even L: shift grid by 0.5 to keep it symmetric about 0
        shift = maybe_atanh(offset / half_l)                  # pre-tanh shift so the post-tanh offset lands correctly
        bounded_z = maybe_tanh(z + shift) * half_l - offset   # map to the centered integer-level grid
        half_width = self._levels // 2
        return round_ste(bounded_z) / half_width              # round to a level, then normalize to ~[-1, 1]

    # symmetry-preserving and noise-approximated quantization, section 3.2 in https://arxiv.org/abs/2411.19842

    def symmetry_preserving_bound(self, z, hard_clamp = False):
        """
        QL(x) = 2 / (L - 1) * [(L - 1) * (tanh(x) + 1) / 2 + 0.5] - 1

        Alternative bounding (section 3.2 of arxiv 2411.19842) that keeps the
        quantization grid symmetric about 0 even for L == 2, by mapping tanh(z)
        from [-1,1] into level bins via floor_ste, then back to [-1, 1].
        """
        maybe_tanh = tanh if not hard_clamp else partial(clamp, min = -1., max = 1.)

        levels_minus_1 = (self._levels - 1)
        scale = 2. / levels_minus_1                              # spacing between adjacent normalized levels
        bracket = (levels_minus_1 * (maybe_tanh(z) + 1) / 2.) + 0.5  # map tanh(z) in [-1,1] -> bin space, +0.5 to round via floor
        bracket = floor_ste(bracket)                            # pick the level bin (STE-differentiable)
        return scale * bracket - 1.                             # back to normalized symmetric range

    def quantize(self, z):
        """
        Quantizes z, returns quantized zhat, same shape as z.

        Dispatches to either `symmetry_preserving_bound` or `bound`; both bound
        then round (via STE) so the output is one of the fixed per-channel levels.
        """

        shape, device, preserve_symmetry = z.shape[0], z.device, self.preserve_symmetry
        bound_fn = self.symmetry_preserving_bound if preserve_symmetry else self.bound

        return bound_fn(z, hard_clamp = self.bound_hard_clamp)

    def maybe_apply_noise(self, bounded_z):
        # Optional training-time regularizer: randomly perturb some quantized
        # values by a uniform offset in [-0.5, 0.5] (noise-approximated
        # quantization), then re-clamp to [-1, 1].
        noise_dropout = self.noise_dropout

        if not self.training or noise_dropout == 0.:
            return bounded_z

        # determine where to add a random offset elementwise
        # if using noise dropout

        offset_mask = torch.full_like(bounded_z, noise_dropout).bernoulli_().bool()
        offset = torch.rand_like(bounded_z) - 0.5

        bounded_z = torch.where(offset_mask, bounded_z + offset, bounded_z)

        return bounded_z.clamp(-1., 1.)

    # ===================================
    # Code <-> Index Conversion (mixed-radix)
    # ===================================

    def _scale_and_shift(self, zhat_normalized):
        # Map a normalized code in ~[-1, 1] -> non-negative integer level digit
        # in [0, L-1] (the inverse of bound()'s final normalization), so it can
        # be combined with `_basis` into an index.
        if self.preserve_symmetry:
            return (zhat_normalized + 1.) / (2. / (self._levels - 1))

        half_width = self._levels // 2
        return (zhat_normalized * half_width) + half_width

    def _scale_and_shift_inverse(self, zhat):
        # Inverse of `_scale_and_shift`: integer level digit -> normalized code in ~[-1, 1].
        if self.preserve_symmetry:
            return zhat * (2. / (self._levels - 1)) - 1.

        half_width = self._levels // 2
        return (zhat - half_width) / half_width

    def _indices_to_codes(self, indices):
        # index -> per-dim level digits -> normalized code vector.
        level_indices = self.indices_to_level_indices(indices)
        codes = self._scale_and_shift_inverse(level_indices)
        return codes

    def indices_to_level_indices(self, indices):
        """ Converts indices to indices at each level, perhaps needed for a transformer with factorized embeddings """
        # Decode the scalar index in mixed-radix: digit_i = (index // basis_i) % L_i.
        # Adds a trailing dim so the integer-divmod broadcasts against `_basis`/`_levels`.
        indices = rearrange(indices, '... -> ... 1')
        codes_non_centered = (indices // self._basis) % self._levels
        return codes_non_centered

    def codes_to_indices(self, zhat):
        """ Converts a `code` to an index in the codebook. """
        # Encode: turn the normalized code into integer level digits, then take
        # the mixed-radix dot product with `_basis`: index = sum_i(digit_i * basis_i).
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return (zhat * self._basis).sum(dim = -1).round().to(int32)

    def indices_to_codes(self, indices):
        """
        Inverse of `codes_to_indices`: decode codebook indices back to (optionally
        projected) feature vectors, restoring the original spatial layout.
        """
        assert exists(indices)

        is_img_or_video = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))

        codes = self._indices_to_codes(indices)

        if self.orthogonal_rotation:
            codes = codes @ self.orthogonal_rot.t()

        if self.keep_num_codebooks_dim:
            codes = rearrange(codes, '... c d -> ... (c d)')

        codes = self.project_out(codes)

        if is_img_or_video or self.channel_first:
            codes = rearrange(codes, 'b ... d -> b d ...')

        return codes

    # ===================================
    # Forward
    # ===================================

    def forward(self, z):
        """
        einstein notation
        b - batch
        n - sequence (or flattened spatial dimensions)
        d - feature dimension
        c - number of codebook dim

        Step-by-step
        ------------
        1. (img/video or channel_first) move channels last: (b, d, ...) -> (b, n, d),
           packing spatial dims into `n`.
        2. project_in: (b, n, dim) -> (b, n, c*d).
        3. split codebooks: 'b n (c d) -> b n c d'.
        4. quantize: bound + round_ste each channel -> codes in ~[-1, 1].
        5. (if return_indices) codes_to_indices -> (b, n, c) int32 indices.
        6. merge codebooks 'b n c d -> b n (c d)' and project_out -> (b, n, dim).
        7. restore original image/video layout; squeeze the codebook axis from
           indices unless keep_num_codebooks_dim.
        Returns (out, indices).
        """

        is_img_or_video = z.ndim >= 4
        need_move_channel_last = is_img_or_video or self.channel_first

        # standardize image or video into (batch, seq, dimension)

        if need_move_channel_last:
            z = rearrange(z, 'b d ... -> b ... d')
            z, ps = pack_one(z, 'b * d')

        assert z.shape[-1] == self.dim, f'expected dimension of {self.dim} but found dimension of {z.shape[-1]}'

        z = self.project_in(z)

        # split the projected features into `c` independent codebooks of width `d`.
        z = rearrange(z, 'b n (c d) -> b n c d', c = self.num_codebooks)

        if self.orthogonal_rotation:
            z = z @ self.orthogonal_rot

        # whether to force quantization step to be full precision or not

        force_f32 = self.force_quantization_f32
        quantization_context = partial(autocast, 'cuda', enabled = False) if force_f32 else nullcontext

        with quantization_context():
            orig_dtype = z.dtype

            if force_f32 and orig_dtype not in self.allowed_dtypes:
                z = z.float()

            # bound + STE-round each channel onto its fixed levels.
            codes = self.quantize(z)

            # returning indices could be optional

            indices = None

            if self.return_indices:
                # fold the per-dim levels into a single mixed-radix codebook index.
                indices = self.codes_to_indices(codes)

            codes = self.maybe_apply_noise(codes)

            if self.orthogonal_rotation:
                codes = codes @ self.orthogonal_rot.t()

            codes = rearrange(codes, 'b n c d -> b n (c d)')

            codes = codes.to(orig_dtype)

        # project out

        out = self.project_out(codes)

        # reconstitute image or video dimensions

        if need_move_channel_last:
            out = unpack_one(out, ps, 'b * d')
            out = rearrange(out, 'b ... d -> b d ...')

            indices = maybe(unpack_one)(indices, ps, 'b * c')

        if not self.keep_num_codebooks_dim and self.return_indices:
            indices = maybe(rearrange)(indices, '... 1 -> ...')

        # return quantized output and indices

        return out, indices
