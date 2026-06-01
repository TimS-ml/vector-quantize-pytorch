"""
Residual Finite Scalar Quantization (Residual FSQ).

This module stacks several FSQ quantizers in a *residual* (coarse-to-fine)
cascade, mirroring the Residual Vector Quantization (RVQ) idea from SoundStream
(Algorithm 1, arXiv:2107.03312) but using FSQ (Finite Scalar Quantization,
arXiv:2309.15505) as the per-layer base quantizer instead of a learned VQ
codebook.

Key idea of residual stacking:
    Each layer quantizes the *residual* left over by the previous layers. The
    first layer captures the coarse structure; subsequent layers refine the
    error. The final reconstruction is the SUM of all per-layer code vectors.

Why FSQ changes the meaning of "residual":
    Unlike RVQ, FSQ has NO learned codebook and NO EMA updates — its codebook is
    an *implicit*, fixed grid defined by `levels` (the bounded scalar
    quantization lattice). To make stacked FSQ layers see residuals of
    decreasing magnitude, this class applies a fixed geometric per-layer `scale`
    (levels ** -ind): the residual is divided by `scale` before quantization and
    the quantized result is multiplied back by `scale`. This effectively shrinks
    the quantization step size at each deeper layer so finer detail can be
    represented, even though every layer shares the same fixed FSQ grid.

GroupedResidualFSQ splits the feature dimension into independent groups, each
processed by its own ResidualFSQ, then concatenates the outputs.

einops axis conventions used throughout:
    b = batch, n = sequence length, d = (codebook) feature dim,
    q = num_quantizers (residual layers), g = groups,
    h/w = image feature-map spatial dims (when accept_image_fmap).
"""

from __future__ import annotations

import random
from math import ceil
from functools import partial

import torch
from torch import nn, tensor
from torch.nn import Module, ModuleList
import torch.nn.functional as F
from torch.amp import autocast
import torch.distributed as dist

from vector_quantize_pytorch.finite_scalar_quantization import FSQ

from einops import rearrange, repeat, reduce, pack, unpack

from einx import get_at

# ===================================
# Helper functions
# ===================================

def exists(val):
    return val is not None

def first(l):
    return l[0]

def default(val, d):
    return val if exists(val) else d

def round_up_multiple(num, mult):
    return ceil(num / mult) * mult

# ===================================
# Distributed helpers
# ===================================

def is_distributed():
    return dist.is_initialized() and dist.get_world_size() > 1

def get_maybe_sync_seed(device, max_size = 10_000):
    # Draw a random integer seed on-device, then (under DDP) all-reduce it so
    # every rank agrees on the SAME quantize-dropout cutoff index. Without this
    # sync, different ranks would drop different numbers of residual layers and
    # the gradients/activations would diverge across the data-parallel group.
    rand_int = torch.randint(0, max_size, (), device = device)

    if is_distributed():
        dist.all_reduce(rand_int)

    return rand_int.item()

# ===================================
# Main class: ResidualFSQ
# ===================================

class ResidualFSQ(Module):
    """
    Residual stack of FSQ quantizers (coarse-to-fine), following Algorithm 1 of
    SoundStream (arXiv:2107.03312), with FSQ (arXiv:2309.15505) as the base
    quantizer per layer.

    Key __init__ args:
        levels:            Per-dimension FSQ levels (list[int]); len(levels) is
                           the codebook feature dim. Defines the fixed implicit
                           grid every layer shares.
        num_quantizers:    Number of residual layers q stacked.
        dim:               Input feature dim; linearly projected to codebook_dim
                           (= len(levels)) only if they differ.
        is_channel_first:  If True, inputs are 'b d ...' and are rearranged to
                           channels-last internally, then restored on output.
        quantize_dropout:  If True (and q > 1), randomly truncate the residual
                           cascade during training so the model learns to
                           reconstruct from coarse-only codes (variable-rate).
        quantize_dropout_cutoff_index: Lowest layer index eligible for dropout
                           (layers below are always kept).
        quantize_dropout_multiple_of:  Round the kept-layer count to a multiple
                           (structured dropout, EnCodec-style; typically 4).
        soft_clamp_input_value / bound_hard_clamp: Control input bounding before
                           the residual layers (see __init__ body).

    Stacking mechanism:
        Each layer ind owns a fixed per-layer `scale = levels ** -ind` (geometric
        decay). In forward, residual is divided by scale, quantized by the shared
        FSQ grid, then multiplied back by scale — shrinking the effective step
        size at deeper layers so they encode finer residual detail. The residual
        is updated by subtracting the (detached) quantized output; the running
        sum of quantized outputs is the reconstruction.

    Shapes:
        Input  x:           (b, n, d)  [or (b, d, ...) if is_channel_first]
        quantized_out:      (b, n, dim)
        all_indices:        (b, n, q)  — one code index per layer
        all_codes (opt):    (q, b, n, codebook_dim)
    """

    def __init__(
        self,
        *,
        levels: list[int],
        num_quantizers,
        dim = None,
        is_channel_first = False,
        quantize_dropout = False,
        quantize_dropout_cutoff_index = 0,
        quantize_dropout_multiple_of = 1,
        soft_clamp_input_value: float | list[float] | Tensor | None = None,
        bound_hard_clamp = True,
        **kwargs
    ):
        super().__init__()
        # codebook_dim is fully determined by the FSQ grid (one axis per level).
        codebook_dim = len(levels)
        dim = default(dim, codebook_dim)

        # Project in/out only if the external feature dim differs from the FSQ
        # grid dim; otherwise these are no-op Identities (zero parameters).
        requires_projection = codebook_dim != dim
        self.project_in = nn.Linear(dim, codebook_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim) if requires_projection else nn.Identity()
        self.has_projections = requires_projection

        self.is_channel_first = is_channel_first
        self.num_quantizers = num_quantizers

        # layers

        self.levels = levels
        self.layers = nn.ModuleList([])

        levels_tensor = tensor(levels)
        assert (levels_tensor > 1).all()

        scales = []

        # Build one FSQ layer per residual depth. Each layer gets a fixed
        # per-dimension geometric scale levels ** -ind: layer 0 -> 1, layer 1 ->
        # 1/levels, layer 2 -> 1/levels**2, ... This is the FSQ analogue of an
        # RVQ codebook getting progressively finer; the FSQ grid itself is shared
        # and unlearned, so the scale is what makes deeper layers resolve smaller
        # residuals.
        for ind in range(num_quantizers):
            scales.append(levels_tensor.float() ** -ind)

            fsq = FSQ(
                levels = levels,
                dim = codebook_dim,
                preserve_symmetry = True,
                bound_hard_clamp = bound_hard_clamp,
                **kwargs
            )

            self.layers.append(fsq)

        # Every FSQ layer must operate directly in codebook_dim (projections are
        # handled once at the ResidualFSQ level, not per layer).
        assert all([not fsq.has_projections for fsq in self.layers])

        self.codebook_size = self.layers[0].codebook_size

        # Stack the per-layer scales into a (q, d) buffer. Non-persistent: it is
        # deterministically recomputable from `levels`, so it stays out of the
        # state_dict.
        self.register_buffer('scales', torch.stack(scales), persistent = False)

        self.quantize_dropout = quantize_dropout and num_quantizers > 1

        assert quantize_dropout_cutoff_index >= 0

        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.quantize_dropout_multiple_of = quantize_dropout_multiple_of  # encodec paper proposes structured dropout, believe this was set to 4

        # soft clamping the input value

        # When hard bound-clamping is on, derive a per-dimension soft-clamp limit
        # 1 + 1/(levels-1): a tanh-based soft clamp keeps the input just inside
        # the FSQ bound so gradients don't vanish at saturation while still
        # respecting the lattice extent.
        if bound_hard_clamp:
            assert not exists(soft_clamp_input_value)
            soft_clamp_input_value = 1 + (1 / (levels_tensor - 1))

        if isinstance(soft_clamp_input_value, (list, float)):
            soft_clamp_input_value = tensor(soft_clamp_input_value)

        self.register_buffer('soft_clamp_input_value', soft_clamp_input_value, persistent = False)

    @property
    def codebooks(self):
        # FSQ has no learned codebook; instead it exposes an `implicit_codebook`
        # — the enumerated set of all lattice points. Stack them across layers to
        # shape (q, codebook_size, d) for index -> code lookup.
        codebooks = [layer.implicit_codebook for layer in self.layers]
        codebooks = torch.stack(codebooks, dim = 0)
        return codebooks

    def get_codes_from_indices(self, indices):
        """
        Map per-layer code indices back to their code vectors (reconstruction
        helper, not used in forward).

        Flow:
            1. indices: (b, n, q) [or 'b h w q']; pack spatial dims into n.
            2. If fewer than q quantizers were provided (coarse codes from
               quantize dropout), right-pad the missing layers with -1.
            3. mask = (indices == -1); temporarily fill -1 -> 0 so the gather
               doesn't index out of range.
            4. get_at('q [c] d, b n q -> q b n d', codebooks, indices): for each
               layer q, look up code c per (b, n). -> (q, b, n, d).
            5. Zero out the masked (dropped) layers.
            6. Multiply each layer's codes by its per-layer scale (q -> 'q 1 1 d')
               to restore residual magnitudes.
            7. Unpack back to the original (possibly image) layout.

        Returns codes of shape (q, b, n, d) [or (q, b, h, w, d)].
        """

        batch, quantize_dim = indices.shape[0], indices.shape[-1]

        # may also receive indices in the shape of 'b h w q' (accept_image_fmap)

        indices, ps = pack([indices], 'b * q')

        # because of quantize dropout, one can pass in indices that are coarse
        # and the network should be able to reconstruct

        if quantize_dim < self.num_quantizers:
            assert self.quantize_dropout > 0., 'quantize dropout must be greater than 0 if you wish to reconstruct from a signal with less fine quantizations'
            indices = F.pad(indices, (0, self.num_quantizers - quantize_dim), value = -1)

        # take care of quantizer dropout

        mask = indices == -1
        indices = indices.masked_fill(mask, 0) # have it fetch a dummy code to be masked out later

        # Gather: for each layer q, fetch code [c] (the masked dim) per (b, n).
        all_codes = get_at('q [c] d, b n q -> q b n d', self.codebooks, indices)

        # mask out any codes that were dropout-ed

        # Re-apply the dropout mask: dropped layers contribute zero so they sum
        # to nothing in the reconstruction.
        all_codes = all_codes.masked_fill(rearrange(mask, 'b n q -> q b n 1'), 0.)

        # scale the codes

        # Apply the same geometric per-layer scaling used in forward, so summed
        # codes match the original residual magnitudes.
        scales = rearrange(self.scales, 'q d -> q 1 1 d')
        all_codes = all_codes * scales

        # if (accept_image_fmap = True) then return shape (quantize, batch, height, width, dimension)

        all_codes, = unpack(all_codes, ps, 'q b * d')

        return all_codes

    def get_output_from_indices(self, indices):
        """
        Full decode path: indices -> reconstructed output.

        Sum the per-layer scaled codes over the quantizer axis q
        ('q ... -> ...'), then project back to the input dim. This reproduces
        forward()'s quantized_out purely from stored indices.
        """
        codes = self.get_codes_from_indices(indices)
        codes_summed = reduce(codes, 'q ... -> ...', 'sum')
        return self.project_out(codes_summed)

    def forward(
        self,
        x,
        return_all_codes = False,
        rand_quantize_dropout_fixed_seed = None
    ):
        """
        Encode x through the residual FSQ cascade.

        Ordered steps:
            1. (channel-first) rearrange 'b d ...' -> 'b ... d' and pack spatial
               dims -> (b, n, d).
            2. project_in: dim -> codebook_dim (if needed).
            3. Optional tanh soft-clamp to keep inputs inside the FSQ bound.
            4. Init residual = x, quantized_out = 0.
            5. If training with quantize_dropout, sample (seed-synced across DDP)
               a cutoff layer; layers beyond it emit null (-1) indices.
            6. Residual loop over (layer, scale), under autocast disabled (FSQ
               math runs in fp32 for stability):
                   q_i, idx_i = layer(residual / scale)   # quantize scaled-down residual
                   q_i = q_i * scale                      # restore magnitude
                   residual = residual - q_i.detach()     # peel off captured part
                   quantized_out += q_i                   # accumulate reconstruction
               Note residual uses .detach(): each layer's gradient flows only
               through its own quantization, not back through earlier residuals.
            7. project_out: codebook_dim -> dim.
            8. Stack per-layer indices -> (b, n, q).
            9. (channel-first) unpack + rearrange back to 'b d ...'.

        Returns (quantized_out, all_indices) and optionally all_codes.
        """
        num_quant, quant_dropout_multiple_of, device = self.num_quantizers, self.quantize_dropout_multiple_of, x.device

        # handle channel first

        # Move channels last and flatten any spatial dims into n so the residual
        # loop always sees a uniform (b, n, d) layout.
        if self.is_channel_first:
            x = rearrange(x, 'b d ... -> b ... d')
            x, ps = pack([x], 'b * d')

        # maybe project in

        x = self.project_in(x)

        # maybe softclamp input before residual layers

        if exists(self.soft_clamp_input_value):
            clamp_value = self.soft_clamp_input_value
            x = (x / clamp_value).tanh() * clamp_value

        # ready some variables to be accumulated

        # quantized_out accumulates the SUM of per-layer codes (reconstruction);
        # residual holds what is left to be quantized by deeper layers.
        quantized_out = 0.
        residual = x

        all_indices = []

        # Quantize dropout is only active in training with grad enabled.
        should_quantize_dropout = self.training and self.quantize_dropout and torch.is_grad_enabled()

        # sample a layer index at which to dropout further residual quantization
        # also prepare null indices

        if should_quantize_dropout:

            # check if seed is manually passed in

            if not exists(rand_quantize_dropout_fixed_seed):
                rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device)

            # Seeded RNG so the cutoff is reproducible (and DDP-consistent).
            rand = random.Random(rand_quantize_dropout_fixed_seed)

            # Layers strictly after this index are dropped (emit null indices).
            rand_quantize_dropout_index = rand.randrange(self.quantize_dropout_cutoff_index, num_quant)

            # Structured dropout: round the number of KEPT layers up to a multiple
            # (EnCodec-style), giving quantizer rates that are friendly multiples.
            if quant_dropout_multiple_of != 1:
                rand_quantize_dropout_index = round_up_multiple(rand_quantize_dropout_index + 1, quant_dropout_multiple_of) - 1

            # Sentinel -1 indices mark dropped layers; decoded as zero codes.
            null_indices = torch.full(x.shape[:2], -1., device = device, dtype = torch.long)

        # go through the layers

        # autocast disabled: run the FSQ quantization/residual arithmetic in fp32
        # for numerical stability regardless of outer mixed-precision context.
        with autocast('cuda', enabled = False):
            for quantizer_index, (layer, scale) in enumerate(zip(self.layers, self.scales)):

                # Drop this (and every deeper) layer for variable-rate training.
                if should_quantize_dropout and quantizer_index > rand_quantize_dropout_index:
                    all_indices.append(null_indices)
                    continue

                # Quantize the residual at this layer's resolution: divide by the
                # geometric scale so the residual lands within the shared FSQ grid.
                quantized, indices = layer(residual / scale)

                # Restore the layer's magnitude after quantization.
                quantized = quantized * scale

                # Peel the captured component off the residual (detached so this
                # layer's gradient doesn't propagate into earlier residuals), and
                # accumulate it into the running reconstruction.
                residual = residual - quantized.detach()
                quantized_out = quantized_out + quantized

                all_indices.append(indices)

        # project out, if needed

        quantized_out = self.project_out(quantized_out)

        # stack all indices

        # Stack per-layer index tensors along a new last axis -> (b, n, q).
        all_indices = torch.stack(all_indices, dim = -1)

        # channel first out

        # Reverse the channel-first packing/rearrange done at entry, for both the
        # quantized output and the index tensor.
        if self.is_channel_first:
            quantized_out, = unpack(quantized_out, ps, 'b * d')
            all_indices, = unpack(all_indices, ps, 'b * d')

            quantized_out = rearrange(quantized_out, 'b ... d -> b d ...')
            all_indices = rearrange(all_indices, 'b ... d -> b d ...')

        # return

        ret = (quantized_out, all_indices)

        if not return_all_codes:
            return ret

        # whether to return all codes from all codebooks across layers

        all_codes = self.get_codes_from_indices(all_indices)

        # will return all codes in shape (quantizer, batch, sequence length, codebook dimension)

        return (*ret, all_codes)

# ===================================
# Grouped residual FSQ
# ===================================

class GroupedResidualFSQ(Module):
    """
    Split the feature dim into `groups` independent slices and run a separate
    ResidualFSQ on each, then concatenate. This multiplies effective capacity
    (each group has its own residual cascade) while keeping per-group dims small.

    Key __init__ args:
        dim:               Total feature dim; must be divisible by groups.
        groups:            Number g of independent ResidualFSQ sub-quantizers.
        accept_image_fmap: If True, the group/split axis is dim=1 (channels of an
                           image feature map 'b c h w'); else it is the last dim.
        **kwargs:          Forwarded to each ResidualFSQ (levels, num_quantizers,
                           quantize_dropout, ...).

    Shapes:
        Input  x:        (..., dim) split into g chunks of dim/groups.
        quantized:       (..., dim)  — chunks concatenated back along split_dim.
        all_indices:     (g, b, n, q) — stacked over groups.
    """
    def __init__(
        self,
        *,
        dim,
        groups = 1,
        accept_image_fmap = False,
        **kwargs
    ):
        super().__init__()
        self.dim = dim
        self.groups = groups
        # Feature dim must divide evenly so groups are equal-width.
        assert (dim % groups) == 0
        dim_per_group = dim // groups

        self.accept_image_fmap = accept_image_fmap

        self.rvqs = nn.ModuleList([])

        # One fully independent ResidualFSQ per group.
        for _ in range(groups):
            self.rvqs.append(ResidualFSQ(
                dim = dim_per_group,
                **kwargs
            ))

        self.codebook_size = self.rvqs[0].codebook_size

    @property
    def codebooks(self):
        # Stack each group's (q, codebook_size, d) codebooks -> (g, q, ...).
        return torch.stack(tuple(rvq.codebooks for rvq in self.rvqs))

    @property
    def split_dim(self):
        # Channel axis to split/concat on: dim=1 for image feature maps (b c h w),
        # last dim otherwise.
        return 1 if self.accept_image_fmap else -1

    def get_codes_from_indices(self, indices):
        # Per-group decode: indices is iterated group-wise (leading axis g) and
        # each group's ResidualFSQ resolves its own codes; stack -> (g, q, b, n, d).
        codes = tuple(rvq.get_codes_from_indices(chunk_indices) for rvq, chunk_indices in zip(self.rvqs, indices))
        return torch.stack(codes)

    def get_output_from_indices(self, indices):
        # Per-group decode to outputs, then concatenate along the feature/split
        # dim to rebuild the full-width reconstruction.
        outputs = tuple(rvq.get_output_from_indices(chunk_indices) for rvq, chunk_indices in zip(self.rvqs, indices))
        return torch.cat(outputs, dim = self.split_dim)

    def forward(
        self,
        x,
        return_all_codes = False
    ):
        """
        Run grouped residual FSQ.

        Steps:
            1. Assert the split axis equals dim, then chunk x into `groups`
               equal-width slices along split_dim.
            2. Build shared forward kwargs, including ONE dropout seed
               (DDP-synced) so all groups drop the same residual depth.
            3. Apply each group's ResidualFSQ to its chunk.
            4. Transpose the list of per-group output tuples (zip(*out)) into
               grouped fields, concatenate quantized along split_dim, stack
               indices -> (g, ...).

        Returns (quantized, all_indices, [all_codes]).
        """
        shape, split_dim, device = x.shape, self.split_dim, x.device
        assert shape[split_dim] == self.dim

        # split the feature dimension into groups

        # Slice features into g contiguous chunks; each goes to its own RVQ.
        x = x.chunk(self.groups, dim = split_dim)

        # Single seed shared by all groups so the sampled dropout depth is
        # identical across groups (and across DDP ranks).
        forward_kwargs = dict(
            return_all_codes = return_all_codes,
            rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device) if self.training else None
        )

        # invoke residual vq on each group

        # out: tuple over groups, each a (quantized, indices, [codes]) tuple.
        out = tuple(rvq(chunk, **forward_kwargs) for rvq, chunk in zip(self.rvqs, x))
        # Transpose group-major -> field-major: ([q0,q1,..], [idx0,idx1,..], ...).
        out = tuple(zip(*out))

        # otherwise, get all the zipped outputs and combine them

        quantized, all_indices, *maybe_all_codes = out

        # Concatenate group outputs back to full width; stack indices over groups.
        quantized = torch.cat(quantized, dim = split_dim)
        all_indices = torch.stack(all_indices)

        ret = (quantized, all_indices, *maybe_all_codes)
        return ret
