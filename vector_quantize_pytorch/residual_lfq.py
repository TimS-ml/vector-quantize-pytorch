"""
Residual Lookup-Free Quantization (Residual LFQ).

This module stacks several LFQ quantizers in a *residual* (coarse-to-fine)
cascade, mirroring the Residual Vector Quantization (RVQ) idea from SoundStream
(Algorithm 1, arXiv:2107.03312) but using LFQ (Lookup-Free Quantization,
arXiv:2310.05737, from MAGVIT-v2) as the per-layer base quantizer instead of a
learned VQ codebook.

Key idea of residual stacking:
    Each layer quantizes the *residual* left by the previous layers (coarse ->
    fine); the reconstruction is the SUM of all per-layer quantized vectors.

Why LFQ changes the meaning of "residual":
    LFQ has NO learned codebook and NO EMA. Its "codebook" is implicit: each
    feature dimension is independently binarized (sign-based), so a code is a
    point on a scaled hypercube {-s, +s}^d, giving codebook_size = 2 ** dim. To
    make stacked LFQ layers resolve progressively finer residuals, each layer is
    constructed with a fixed geometric `codebook_scale = 2 ** -ind` (and the
    optional soft-clamp input bound is halved per layer). Unlike ResidualFSQ —
    which divides/multiplies the residual by an external scale in forward — here
    the scale is baked into each LFQ layer's own hypercube radius, so the layer
    simply quantizes the raw residual.

GroupedResidualLFQ splits the feature dim into independent groups, each handled
by its own ResidualLFQ, then concatenates the outputs.

einops axis conventions used throughout:
    b = batch, n = sequence length, d = (codebook) feature dim,
    q = num_quantizers (residual layers), g = groups,
    h/w = image feature-map spatial dims (when accept_image_fmap).
"""

import random
from math import ceil, log2
from functools import partial, cache

import torch
from torch import nn
from torch.nn import Module, ModuleList
import torch.nn.functional as F
from torch.amp import autocast
import torch.distributed as dist

from vector_quantize_pytorch.lookup_free_quantization import LFQ

from einops import rearrange, repeat, reduce, pack, unpack

from einx import get_at

# ===================================
# Helper functions
# ===================================

def exists(val):
    return val is not None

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
    # Draw a random seed on-device, then (under DDP) all-reduce it so every rank
    # agrees on the SAME quantize-dropout cutoff index; otherwise ranks would
    # drop different residual depths and diverge.
    rand_int = torch.randint(0, max_size, (), device = device)

    if is_distributed():
        dist.all_reduce(rand_int)

    return rand_int.item()

# ===================================
# Main class: ResidualLFQ
# ===================================

class ResidualLFQ(Module):
    """
    Residual stack of LFQ quantizers (coarse-to-fine), following Algorithm 1 of
    SoundStream (arXiv:2107.03312), with LFQ (arXiv:2310.05737) as the base
    quantizer per layer.

    Key __init__ args:
        dim:               Input feature dim; projected to codebook_dim
                           (= log2(codebook_size)) only if they differ.
        num_quantizers:    Number of residual layers q stacked.
        codebook_size:     Per-layer effective codebook size; must be a power of
                           two since LFQ binarizes log2(codebook_size) dims.
        quantize_dropout:  If True (and q > 1), randomly truncate the cascade in
                           training so coarse-only codes can reconstruct
                           (variable-rate).
        quantize_dropout_cutoff_index / _multiple_of: dropout floor and
                           structured-dropout rounding (EnCodec-style).
        soft_clamp_input_value: Optional input soft-clamp bound; halved per layer
                           so deeper (smaller-radius) layers clamp more tightly.

    Stacking mechanism:
        Each layer ind is built with codebook_scale = 2 ** -ind (geometric decay
        of the LFQ hypercube radius). In forward, layer i quantizes the raw
        residual; the residual is updated by subtracting the (detached) quantized
        output, and the running sum of quantized outputs is the reconstruction.
        Each LFQ layer also returns an entropy/commitment loss term.

    Shapes:
        Input  x:        (b, n, d)
        quantized_out:   (b, n, dim)
        all_indices:     (b, n, q)
        all_losses:      (..., q)  — per-layer LFQ losses
        all_codes (opt): (q, b, n, codebook_dim)
    """

    def __init__(
        self,
        *,
        dim,
        num_quantizers,
        codebook_size,
        quantize_dropout = False,
        quantize_dropout_cutoff_index = 0,
        quantize_dropout_multiple_of = 1,
        soft_clamp_input_value = None,
        **kwargs
    ):
        super().__init__()
        # LFQ binarizes one dimension per bit, so codebook_dim = log2(size) and
        # codebook_size must be a power of two.
        codebook_dim = int(log2(codebook_size))

        # Project in/out only when the external dim differs from the LFQ bit-dim;
        # otherwise no-op Identity (handled once here, not per layer).
        requires_projection = codebook_dim != dim
        self.project_in = nn.Linear(dim, codebook_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim) if requires_projection else nn.Identity()
        self.has_projections = requires_projection

        self.num_quantizers = num_quantizers

        self.layers = nn.ModuleList([])

        # Build one LFQ layer per residual depth. The geometric codebook_scale
        # (1, 1/2, 1/4, ...) shrinks each layer's hypercube radius so deeper
        # layers quantize ever-smaller residuals — the LFQ analogue of RVQ's
        # increasing codebook resolution. The scale is baked into the layer here,
        # so forward quantizes the raw residual (no external divide/multiply).
        for ind in range(num_quantizers):
            codebook_scale = 2 ** -ind

            lfq = LFQ(
                dim = codebook_dim,
                codebook_scale = codebook_scale,
                soft_clamp_input_value = soft_clamp_input_value,
                **kwargs
            )

            self.layers.append(lfq)

            # Tighten the input soft-clamp bound for the next (finer) layer in
            # step with its halved hypercube radius.
            if exists(soft_clamp_input_value):
                soft_clamp_input_value *= 0.5

        # Each LFQ must operate in codebook_dim directly; projections live at the
        # ResidualLFQ level only.
        assert all([not lfq.has_projections for lfq in self.layers])

        self.quantize_dropout = quantize_dropout and num_quantizers > 1

        assert quantize_dropout_cutoff_index >= 0

        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.quantize_dropout_multiple_of = quantize_dropout_multiple_of  # encodec paper proposes structured dropout, believe this was set to 4

    @property
    def codebooks(self):
        # LFQ exposes its enumerated implicit codebook (all 2**dim hypercube
        # points, already scaled per layer). Stack across layers -> (q, size, d).
        codebooks = [layer.codebook for layer in self.layers]
        codebooks = torch.stack(codebooks, dim = 0)
        return codebooks

    def get_codes_from_indices(self, indices):
        """
        Map per-layer code indices back to their code vectors (reconstruction
        helper; not used in forward).

        Flow:
            1. indices: (b, n, q) [or 'b h w q']; pack spatial dims into n.
            2. If fewer than q layers provided (coarse codes from dropout),
               right-pad missing layers with -1.
            3. mask = (indices == -1); fill -1 -> 0 so gather stays in range.
            4. get_at('q [c] d, b n q -> q b n d', codebooks, indices): per layer
               q, look up code c per (b, n) -> (q, b, n, d).
            5. Zero out the masked (dropped) layers.
            6. Unpack back to original (possibly image) layout.

        Note: no explicit re-scaling step here (unlike ResidualFSQ) because each
        LFQ layer's codebook is already pre-scaled by its codebook_scale.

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

        mask = indices == -1.
        indices = indices.masked_fill(mask, 0) # have it fetch a dummy code to be masked out later

        # Gather: per layer q, fetch code [c] (masked dim) per (b, n).
        all_codes = get_at('q [c] d, b n q -> q b n d', self.codebooks, indices)

        # mask out any codes that were dropout-ed

        # Dropped layers contribute zero so they vanish in the summed reconstruction.
        all_codes = all_codes.masked_fill(rearrange(mask, 'b n q -> q b n 1'), 0.)

        # if (accept_image_fmap = True) then return shape (quantize, batch, height, width, dimension)

        all_codes, = unpack(all_codes, ps, 'q b * d')

        return all_codes

    def get_output_from_indices(self, indices):
        """
        Full decode path: indices -> reconstructed output.

        Sum the per-layer codes over the quantizer axis q ('q ... -> ...'), then
        project back to the input dim — reproducing forward()'s quantized_out
        purely from stored indices.
        """
        codes = self.get_codes_from_indices(indices)
        codes_summed = reduce(codes, 'q ... -> ...', 'sum')
        return self.project_out(codes_summed)

    def forward(
        self,
        x,
        mask = None,
        return_all_codes = False,
        rand_quantize_dropout_fixed_seed = None
    ):
        """
        Encode x through the residual LFQ cascade.

        Ordered steps:
            1. project_in: dim -> codebook_dim (if needed).
            2. Init residual = x, quantized_out = 0.
            3. If training with quantize_dropout, sample (seed-synced across DDP)
               a cutoff layer; layers beyond it emit null (-1) indices and zero
               loss.
            4. Residual loop over layers, under autocast disabled (LFQ math in
               fp32):
                   q_i, idx_i, loss_i = layer(residual, mask = mask)
                   residual = residual - q_i.detach()   # peel captured part
                   quantized_out += q_i                 # accumulate reconstruction
               Each LFQ layer already carries its codebook_scale, so the raw
               residual is quantized directly (no external scaling). .detach()
               keeps each layer's gradient out of earlier residuals.
            5. project_out: codebook_dim -> dim.
            6. Stack per-layer losses and indices along a new last axis -> (..., q).

        Returns (quantized_out, all_indices, all_losses) and optionally all_codes.
        """
        num_quant, quant_dropout_multiple_of, device = self.num_quantizers, self.quantize_dropout_multiple_of, x.device

        x = self.project_in(x)

        # quantized_out accumulates the SUM of per-layer codes (reconstruction);
        # residual holds what deeper layers still need to quantize.
        quantized_out = 0.
        residual = x

        all_losses = []
        all_indices = []

        # Quantize dropout only active in training with grad enabled.
        should_quantize_dropout = self.training and self.quantize_dropout and torch.is_grad_enabled()

        # sample a layer index at which to dropout further residual quantization
        # also prepare null indices and loss

        if should_quantize_dropout:

            # check if seed is manually passed in

            if not exists(rand_quantize_dropout_fixed_seed):
                rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device)

            # Seeded RNG so the cutoff is reproducible (and DDP-consistent).
            rand = random.Random(rand_quantize_dropout_fixed_seed)

            # Layers strictly after this index are dropped.
            rand_quantize_dropout_index = rand.randrange(self.quantize_dropout_cutoff_index, num_quant)

            # Structured dropout: round the KEPT-layer count up to a multiple.
            if quant_dropout_multiple_of != 1:
                rand_quantize_dropout_index = round_up_multiple(rand_quantize_dropout_index + 1, quant_dropout_multiple_of) - 1

            # Sentinels for dropped layers: -1 indices (decoded as zero) and zero loss.
            null_indices = torch.full(x.shape[:2], -1., device = device, dtype = torch.long)
            null_loss = torch.tensor(0., device = device, dtype = x.dtype)

        # go through the layers

        # autocast disabled: run LFQ quantization/residual arithmetic in fp32 for
        # numerical stability regardless of outer mixed-precision context.
        with autocast('cuda', enabled = False):
            for quantizer_index, layer in enumerate(self.layers):

                # Drop this (and deeper) layers for variable-rate training.
                if should_quantize_dropout and quantizer_index > rand_quantize_dropout_index:
                    all_indices.append(null_indices)
                    all_losses.append(null_loss)
                    continue

                # Quantize the raw residual (scale is internal to this layer);
                # returns code, index, and the layer's entropy/commit loss.
                quantized, indices, loss = layer(residual, mask = mask)

                # Peel captured part off the residual (detached so this layer's
                # gradient doesn't flow into earlier residuals) and accumulate.
                residual = residual - quantized.detach()
                quantized_out = quantized_out + quantized

                all_indices.append(indices)
                all_losses.append(loss)

        # project out, if needed

        quantized_out = self.project_out(quantized_out)

        # stack all losses and indices

        # Stack both lists along a new last axis -> losses (..., q), indices (b, n, q).
        all_losses, all_indices = map(partial(torch.stack, dim = -1), (all_losses, all_indices))

        ret = (quantized_out, all_indices, all_losses)

        if not return_all_codes:
            return ret

        # whether to return all codes from all codebooks across layers

        all_codes = self.get_codes_from_indices(all_indices)

        # will return all codes in shape (quantizer, batch, sequence length, codebook dimension)

        return (*ret, all_codes)

# ===================================
# Grouped residual LFQ
# ===================================

class GroupedResidualLFQ(Module):
    """
    Split the feature dim into `groups` independent slices and run a separate
    ResidualLFQ on each, then concatenate. Multiplies effective capacity (each
    group has its own residual cascade) while keeping per-group dims small.

    Key __init__ args:
        dim:               Total feature dim; must be divisible by groups.
        groups:            Number g of independent ResidualLFQ sub-quantizers.
        accept_image_fmap: If True, split/concat on dim=1 (image channels
                           'b c h w'); else on the last dim.
        **kwargs:          Forwarded to each ResidualLFQ (num_quantizers,
                           codebook_size, quantize_dropout, ...).

    Shapes:
        Input  x:        (..., dim) split into g chunks of dim/groups.
        quantized:       (..., dim)  — chunks concatenated back along split_dim.
        all_indices:     (g, b, n, q)  — stacked over groups.
        commit_losses:   (g, ...)      — stacked over groups.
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

        # One fully independent ResidualLFQ per group.
        for _ in range(groups):
            self.rvqs.append(ResidualLFQ(
                dim = dim_per_group,
                **kwargs
            ))

    @property
    def codebooks(self):
        # Stack each group's (q, size, d) codebooks -> (g, q, ...).
        return torch.stack(tuple(rvq.codebooks for rvq in self.rvqs))

    @property
    def split_dim(self):
        # Channel axis to split/concat on: dim=1 for image feature maps (b c h w),
        # last dim otherwise.
        return 1 if self.accept_image_fmap else -1

    def get_codes_from_indices(self, indices):
        # Per-group decode (indices iterated over leading group axis g); each
        # group resolves its own codes; stack -> (g, q, b, n, d).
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
        mask = None,
        return_all_codes = False
    ):
        """
        Run grouped residual LFQ.

        Steps:
            1. Assert the split axis equals dim, then chunk x into `groups`
               equal-width slices along split_dim.
            2. Build shared forward kwargs, including ONE dropout seed
               (DDP-synced) so all groups drop the same residual depth.
            3. Apply each group's ResidualLFQ to its chunk.
            4. Transpose per-group output tuples (zip(*out)) into grouped fields;
               concatenate quantized along split_dim, stack indices and losses
               over groups.

        Returns (quantized, all_indices, commit_losses, [all_codes]).
        """
        shape, split_dim, device = x.shape, self.split_dim, x.device
        assert shape[split_dim] == self.dim

        # split the feature dimension into groups

        # Slice features into g contiguous chunks; each goes to its own RVQ.
        x = x.chunk(self.groups, dim = split_dim)

        # Single shared seed so the sampled dropout depth is identical across
        # groups (and across DDP ranks).
        forward_kwargs = dict(
            mask = mask,
            return_all_codes = return_all_codes,
            rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device) if self.training else None
        )

        # invoke residual vq on each group

        # out: tuple over groups, each (quantized, indices, loss, [codes]).
        out = tuple(rvq(chunk, **forward_kwargs) for rvq, chunk in zip(self.rvqs, x))
        # Transpose group-major -> field-major.
        out = tuple(zip(*out))

        # otherwise, get all the zipped outputs and combine them

        quantized, all_indices, commit_losses, *maybe_all_codes = out

        # Concatenate group outputs to full width; stack indices/losses over groups.
        quantized = torch.cat(quantized, dim = split_dim)
        all_indices = torch.stack(all_indices)
        commit_losses = torch.stack(commit_losses)

        ret = (quantized, all_indices, commit_losses, *maybe_all_codes)
        return ret
