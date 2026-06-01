"""Residual Vector Quantization (RVQ) and Grouped Residual VQ.

This module implements Residual Vector Quantization as described in the
SoundStream paper, "SoundStream: An End-to-End Neural Audio Codec"
(Zeghidour et al., https://arxiv.org/abs/2107.03312, Algorithm 1).

Core idea
---------
A single ``VectorQuantize`` (VQ) layer maps each input vector to its nearest
codebook entry, incurring quantization error. RVQ stacks ``num_quantizers`` VQ
layers and quantizes the *residual* (the error left over) at each stage:

    residual_0 = x
    for i in range(num_quantizers):
        quantized_i  = VQ_i(residual_i)        # nearest code at layer i
        residual_{i+1} = residual_i - quantized_i
        quantized_out += quantized_i

The sum of all per-layer codes approximates ``x`` with increasing fidelity as
more layers are used. Each layer therefore refines the previous reconstruction,
yielding a coarse-to-fine multi-stage code (q indices per input position).

This file provides:
  * ``ResidualVQ``        - the stacked residual quantizer (Algorithm 1).
  * ``GroupedResidualVQ`` - splits the feature dim into ``groups`` and runs an
                            independent ``ResidualVQ`` on each group in parallel.
  * ``MLP``               - implicit-neural-codebook transform (QINCo,
                            Huijben et al., https://arxiv.org/abs/2401.14732).

Einops shape conventions used throughout:
  b = batch, n = sequence length, d = (feature / codebook) dim,
  q = number of quantizers (codebook layers), g = groups,
  h/w = image feature-map height/width (when accept_image_fmap=True).
"""

from __future__ import annotations

import random
from math import ceil
from functools import partial, cache
from itertools import zip_longest

import torch
import torch.nn.functional as F
from torch import nn, Tensor, tensor, arange, cat
from torch.nn import Module, ModuleList

import torch.distributed as dist
from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize

from einops import rearrange, repeat, reduce, pack, unpack

import einx
from einx import get_at

# ===================================
# Helper functions
# ===================================

def exists(val):
    return val is not None

def first(it):
    return it[0]

def default(val, d):
    # return `val` if it is not None, otherwise fall back to default `d`
    return val if exists(val) else d

def cast_tuple(t, length = 1):
    # normalize a scalar into a length-`length` tuple; pass tuples through unchanged
    return t if isinstance(t, tuple) else ((t,) * length)

def unique(arr):
    return list({*arr})

def round_up_multiple(num, mult):
    # smallest multiple of `mult` that is >= `num` (used for structured dropout)
    return ceil(num / mult) * mult

def frac_gradient(t, frac):
    # Straight-through-style gradient scaling: forward value is unchanged (`t`),
    # but only fraction `frac` of the gradient flows back. With frac=0 the tensor
    # is fully detached, so a layer cannot push gradients into the previous one.
    detached = t.detach()

    if frac <= 0:
        return detached

    return frac * t + (1. - frac) * detached

# ===================================
# Tensor helpers
# ===================================

def pad_at_dim(
    t,
    pad: tuple[int, int],
    dim = -1,
    value = 0.
):
    # Pad an arbitrary dim of `t` by (left, right) with `value`. F.pad expects
    # the pad spec ordered from the LAST dim inward, so we prepend (0, 0) pairs
    # for every dim to the right of `dim` to target the desired axis.
    if pad == (0, 0):
        return t

    dims_from_right = (- dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = ((0, 0) * dims_from_right)
    return F.pad(t, (*zeros, *pad), value = value)

def pack_one(t, pattern):
    # Pack a single tensor (collapsing the `*` axes of `pattern` into one) and
    # return both the packed tensor and an `inverse` closure to restore shape.
    packed, packed_shape = pack([t], pattern)

    def inverse(out, inv_pattern = None):
        inv_pattern = default(inv_pattern, pattern)
        return first(unpack(out, packed_shape, inv_pattern))

    return packed, inverse

def batch_select(t, indices, pattern = None):
    # Per-batch gather: select rows of `t` along dim 1 using `indices`, where
    # each batch element `b` picks its own set of columns. Used by beam search to
    # keep, for every batch position, the top-k surviving beams.

    if exists(pattern):
        # flatten everything but the last (k) axis of indices, and pack `t` into
        # (batch, ...) so the same advanced-indexing trick works for any rank
        indices = rearrange(indices, '... k -> (...) k')
        t, inv_pack = pack_one(t, pattern)


    batch_indices = arange(t.shape[0], device = t.device)
    batch_indices = rearrange(batch_indices, 'b -> b 1')  # broadcast over k

    out = t[batch_indices, indices]  # advanced indexing: out[b, k] = t[b, indices[b, k]]

    if exists(pattern):
        out = inv_pack(out)  # restore the original (unpacked) leading shape

    return out

# ===================================
# Distributed helpers
# ===================================

def is_distributed():
    return dist.is_initialized() and dist.get_world_size() > 1

def get_maybe_sync_seed(device, max_size = 10_000):
    # Draw a random integer seed; under DDP, all-reduce it so every rank agrees
    # on the same value. This guarantees identical quantize-dropout decisions
    # across processes (otherwise ranks would drop different quantizer counts).
    rand_int = torch.randint(0, max_size, (), device = device)

    if is_distributed():
        dist.all_reduce(rand_int)

    return rand_int.item()

# ===================================
# Implicit neural codebook MLP (QINCo)
# ===================================
# the mlp for generating the neural implicit codebook
# from Huijben et al. https://arxiv.org/abs/2401.14732

class MLP(Module):
    """Conditioning MLP for QINCo-style *implicit neural codebooks*.

    Instead of storing a fixed codebook at each residual layer, QINCo transforms
    the previous layer's codebook entries conditioned on the running quantized
    output, making each layer's effective codebook input-dependent.

    Args:
        dim:           feature/codebook dimension.
        dim_hidden:    hidden width (defaults to ``dim``).
        depth:         number of residual MLP blocks (paper uses 4).
        l2norm_output: if True, L2-normalize the output codes (used when the VQ
                       layer measures distance by cosine similarity).

    Forward shapes:
        codes:     (h, c, d) or (c, d)  -> per-head codebook entries
        condition: (b, n, d)            -> the running quantized output context
        output:    one code per (head, batch, seq, code) combination, shape
                   (h, b, n, c, d) (head axis dropped when input was 2-D).
    """
    def __init__(
        self,
        dim,
        dim_hidden = None,
        depth = 4,             # they used 4 layers in the paper
        l2norm_output = False
    ):
        super().__init__()
        dim_hidden = default(dim_hidden, dim)

        self.proj_in = nn.Linear(2 * dim, dim)

        layers = ModuleList([])

        for _ in range(depth):
            layers.append(nn.Sequential(
                nn.Linear(dim, dim_hidden),
                nn.SiLU(),
                nn.Linear(dim_hidden, dim)
            ))

        self.layers = layers
        self.l2norm_output = l2norm_output

    def forward(
        self,
        codes,
        *,
        condition
    ):
        one_headed = codes.ndim == 2  # (c, d) -> add a singleton head axis below

        condition, _ = pack([condition], 'b * d') # handle condition with ndim 2 - (batch, dim)

        if one_headed:
            codes = rearrange(codes, 'c d -> 1 c d')

        heads, num_codes, batch, seq_len = codes.shape[0], codes.shape[-2], condition.shape[0], condition.shape[-2]

        # broadcast codes and condition to a common (h, b, n, c, d) grid so every
        # codebook entry `c` is paired with every (batch, seq) condition vector
        codes = repeat(codes, 'h c d -> h b n c d', n = seq_len, b = batch)
        condition = repeat(condition, 'b n d -> h b n c d', c = num_codes, h = heads)

        x = torch.cat((condition, codes), dim = -1)  # (..., 2*d): concat condition + code
        x = self.proj_in(x)                           # project 2*d -> d

        for layer in self.layers:
            x = layer(x) + x  # residual MLP blocks

        if self.l2norm_output:
            x = F.normalize(x, dim = -1)  # unit-norm codes for cosine-sim VQ

        if not one_headed:
            return x

        return rearrange(x, '1 ... -> ...')  # drop the singleton head axis we added

# ===================================
# Main class: ResidualVQ
# ===================================

class ResidualVQ(Module):
    """ Follows Algorithm 1. in https://arxiv.org/pdf/2107.03312.pdf

    Residual Vector Quantization (SoundStream, https://arxiv.org/abs/2107.03312).

    Stacks ``num_quantizers`` independent ``VectorQuantize`` layers. The first
    layer quantizes the input; each subsequent layer quantizes the *residual*
    error left by the sum of all previous layers. The final reconstruction is the
    sum of one code per layer, giving a coarse-to-fine multi-stage code.

    Key __init__ args:
        dim:                  input feature dimension.
        num_quantizers:       number of stacked VQ layers (= codes per position).
                              Optional if ``codebook_size`` is a per-layer tuple.
        codebook_size:        int (shared across layers) or tuple (per-layer
                              sizes; its length then defines num_quantizers).
        codebook_dim:         dimension codes live in (defaults to ``dim``;
                              linear project_in/out added if it differs).
        shared_codebook:      if True, all layers share ONE codebook object
                              (requires uniform codebook size); EMA / optimizer
                              updates are deferred and applied once at the end.
        heads:                must be 1 (RVQ is incompatible with multi-head VQ).
        quantize_dropout:     if True (and num_quantizers>1), during training a
                              random number of trailing quantizers is dropped so
                              the model learns to reconstruct from coarse codes
                              (variable-bitrate). Disabled when computing loss.
        quantize_dropout_cutoff_index:
                              lowest layer index that may become the dropout
                              boundary (layers below this are always kept).
        quantize_dropout_multiple_of:
                              round the number of active quantizers up to a
                              multiple of this (EnCodec "structured" dropout).
        accept_image_fmap:    if True, inputs are image feature maps (b c h w)
                              instead of sequences (b n d).
        implicit_neural_codebook:
                              QINCo mode; per-layer codebooks are produced by
                              MLPs conditioned on the running quantized output.
        shared/uniform notes: shared_codebook asserts uniform codebook size.

    Input / output shapes:
        forward input  x:           (b, n, d)   [or image-fmap variant].
        quantized_out:              (b, n, d).
        all_indices:                (b, n, q)   one codebook index per layer.
        all_losses (commit losses): (q,).
        (return_all_codes) codes:   (q, b, n, d) per-layer dequantized codes.
    """
    def __init__(
        self,
        *,
        dim,
        num_quantizers: int | None = None,
        codebook_size: int | tuple[int, ...],
        codebook_dim = None,
        shared_codebook = False,
        heads = 1,
        quantize_dropout = False,
        quantize_dropout_cutoff_index = 0,
        quantize_dropout_multiple_of = 1,
        accept_image_fmap = False,
        implicit_neural_codebook = False, # QINCo from https://arxiv.org/abs/2401.14732
        mlp_kwargs: dict = dict(),
        beam_size = None,
        eval_beam_size = None,
        beam_score_quantizer_weights: list[float] | None = None,
        quant_grad_frac = 0.,
        **vq_kwargs
    ):
        super().__init__()
        assert heads == 1, 'residual vq is not compatible with multi-headed codes'
        # need either an explicit quantizer count or a per-layer codebook-size tuple
        assert exists(num_quantizers) or isinstance(codebook_size, tuple)

        codebook_dim = default(codebook_dim, dim)
        codebook_input_dim = codebook_dim * heads
        self.codebook_dim = codebook_dim

        # if codes live in a different dim than the input, project in/out once here
        # (rather than inside every VQ layer) so residual math stays in codebook_dim
        requires_projection = codebook_input_dim != dim
        self.project_in = nn.Linear(dim, codebook_input_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Linear(codebook_input_dim, dim) if requires_projection else nn.Identity()
        self.has_projections = requires_projection

        self.accept_image_fmap = accept_image_fmap

        self.implicit_neural_codebook = implicit_neural_codebook

        if implicit_neural_codebook:
            # QINCo codebooks are MLP-derived, so they must be learnable and are
            # trained by gradient (not EMA)
            vq_kwargs.update(
                learnable_codebook = True,
                ema_update = False
            )

        if shared_codebook:
            # with one shared codebook, defer EMA / optimizer updates so they are
            # applied a single time at the end of forward (not once per layer)
            vq_kwargs.update(
                manual_ema_update = True,
                manual_in_place_optimizer_update = True
            )

        # take care of maybe different codebook sizes across depth

        # broadcast a scalar codebook_size to one-per-layer, or keep the tuple
        codebook_sizes = cast_tuple(codebook_size, num_quantizers)

        # if num_quantizers wasn't given, it is the length of the per-layer tuple
        num_quantizers = default(num_quantizers, len(codebook_sizes))
        assert len(codebook_sizes) == num_quantizers

        self.num_quantizers = num_quantizers

        self.codebook_sizes = codebook_sizes

        # True only when every layer has the same codebook size (enables a fast
        # vectorized codebook stack & is required for shared_codebook)
        self.uniform_codebook_size = len(unique(codebook_sizes)) == 1

        # define vq across layers

        # one VectorQuantize per residual stage; projections are handled here in
        # ResidualVQ, so the inner VQ layers must not add their own
        self.layers = ModuleList([VectorQuantize(dim = codebook_dim, codebook_size = layer_codebook_size, codebook_dim = codebook_dim, accept_image_fmap = accept_image_fmap, **vq_kwargs) for layer_codebook_size in codebook_sizes])

        assert all([not vq.has_projections for vq in self.layers])

        # dropout is only meaningful when there is more than one quantizer to drop
        self.quantize_dropout = quantize_dropout and num_quantizers > 1

        assert quantize_dropout_cutoff_index >= 0

        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.quantize_dropout_multiple_of = quantize_dropout_multiple_of  # encodec paper proposes structured dropout, believe this was set to 4

        # determine whether is using ema update

        self.vq_is_ema_updating = first(self.layers).ema_update

        # gradient related - how much can one layer influence the previous

        self.quant_grad_frac = quant_grad_frac

        # beam size

        assert not (exists(eval_beam_size) and not exists(beam_size))

        self.beam_size = beam_size
        self.eval_beam_size = default(eval_beam_size, beam_size)

        # able to assign a different weight for the scoring at each quantizer layer

        beam_score_quantizer_weights = default(beam_score_quantizer_weights, [1.] * num_quantizers)
        assert len(beam_score_quantizer_weights) == num_quantizers

        self.register_buffer('beam_score_weights', tensor(beam_score_quantizer_weights), persistent = False)

        # setting up the MLPs for implicit neural codebooks

        self.mlps = None

        if implicit_neural_codebook:
            # one transform MLP per layer AFTER the first (layer 0 uses its raw
            # codebook); each conditions on the running quantized output
            self.mlps = ModuleList([MLP(dim = codebook_dim, l2norm_output = first(self.layers).use_cosine_sim, **mlp_kwargs) for _ in range(num_quantizers - 1)])
        else:
            self.mlps = (None,) * (num_quantizers - 1)

        # sharing codebook logic

        self.shared_codebook = shared_codebook

        if not shared_codebook:
            return

        assert self.uniform_codebook_size

        # point every layer's ``_codebook`` at the first layer's object so all
        # layers read/write the SAME embedding table (independent otherwise)
        first_vq, *rest_vq = self.layers
        codebook = first_vq._codebook

        for vq in rest_vq:
            vq._codebook = codebook

    @property
    def codebook_size(self):
        return self.layers[0].codebook_size

    @property
    def codebooks(self):
        # Gather every layer's embedding table. Returns a stacked tensor of shape
        # (q, codebook_size, d) when all layers share a uniform size, otherwise a
        # tuple of per-layer (codebook_size_i, d) tensors (cannot be stacked).
        codebooks = [layer._codebook.embed for layer in self.layers]

        codebooks = tuple(rearrange(codebook, '1 ... -> ...') for codebook in codebooks)  # drop head axis

        if not self.uniform_codebook_size:
            return codebooks

        codebooks = torch.stack(codebooks)
        return codebooks

    def get_codes_from_indices(self, indices):
        """Dequantize: map per-layer codebook indices back to their code vectors.

        Args:
            indices: (b, n, q) long tensor (or (b, h, w, q) for image fmaps).
                     A value of -1 marks a dropped quantizer (quantize_dropout)
                     and yields a zero code.
        Returns:
            all_codes: (q, b, n, d) — the code vector chosen at each layer for
                       each position (sum over q reconstructs the latent).

        Flow:
          1. pack spatial/seq axes into `n`.
          2. pad missing fine quantizers with -1 if fewer than num_quantizers.
          3. remember which entries are -1 (dropped), set them to 0 to gather.
          4. gather codes — vectorized for uniform/static codebooks, or layer by
             layer when codebooks are implicit (QINCo) or non-uniform.
          5. zero out the dropped positions, then unpack back to original shape.
        """

        batch, quantize_dim = indices.shape[0], indices.shape[-1]

        # may also receive indices in the shape of 'b h w q' (accept_image_fmap)

        indices, ps = pack([indices], 'b * q')

        # because of quantize dropout, one can pass in indices that are coarse
        # and the network should be able to reconstruct

        # if fewer than num_quantizers were supplied, pad the missing fine layers
        # with -1 (treated as "dropped" -> zero code)
        if quantize_dim < self.num_quantizers:
            assert self.quantize_dropout > 0., 'quantize dropout must be greater than 0 if you wish to reconstruct from a signal with less fine quantizations'
            indices = F.pad(indices, (0, self.num_quantizers - quantize_dim), value = -1)

        # take care of quantizer dropout

        mask = indices == -1.
        indices = indices.masked_fill(mask, 0) # have it fetch a dummy code to be masked out later

        if not self.implicit_neural_codebook and self.uniform_codebook_size:

            # fast path: gather from the stacked (q, c, d) codebook in one op,
            # [c] = the indexed (codebook entry) axis -> (q, b, n, d)
            all_codes = get_at('q [c] d, b n q -> q b n d', self.codebooks, indices)

        else:
            # else if using implicit neural codebook, or non uniform codebook sizes, codes will need to be derived layer by layer

            # layer 0 has no transform MLP; layers 1.. each get their MLP
            code_transform_mlps = (None, *self.mlps)

            all_codes = []
            quantized_out = 0.  # running reconstruction conditions later MLPs

            for codes, indices, maybe_transform_mlp in zip(self.codebooks, indices.unbind(dim = -1), code_transform_mlps):

                if exists(maybe_transform_mlp):
                    # QINCo: transform this layer's codebook conditioned on the
                    # reconstruction so far, then gather per (b, n)
                    codes = maybe_transform_mlp(codes, condition = quantized_out)
                    layer_codes = get_at('b n [c] d, b n -> b n d', codes, indices)
                else:
                    layer_codes = get_at('[c] d, b n -> b n d', codes, indices)

                all_codes.append(layer_codes)
                quantized_out += layer_codes  # accumulate so next MLP sees it

            all_codes = torch.stack(all_codes)  # -> (q, b, n, d)

        # mask out any codes that were dropout-ed

        # zero the code vectors at dropped (index == -1) positions
        all_codes = all_codes.masked_fill(rearrange(mask, 'b n q -> q b n 1'), 0.)

        # if (accept_image_fmap = True) then return shape (quantize, batch, height, width, dimension)

        all_codes, = unpack(all_codes, ps, 'q b * d')

        return all_codes

    def get_output_from_indices(self, indices):
        """Full reconstruction from indices: dequantize, sum across the q layers,
        then project back to input dim.

            indices (b, n, q) -> codes (q, b, n, d) -> sum_q -> (b, n, d)
                              -> project_out -> (b, n, dim)
        """
        codes = self.get_codes_from_indices(indices)
        codes_summed = reduce(codes, 'q ... -> ...', 'sum')  # sum the per-layer codes
        return self.project_out(codes_summed)

    def forward(
        self,
        x,
        mask = None,
        indices: Tensor | list[Tensor] | None = None,
        return_all_codes = False,
        sample_codebook_temp = None,
        freeze_codebook = False,
        beam_size = None,
        rand_quantize_dropout_fixed_seed = None
    ):
        """Run residual quantization over the stack of VQ layers.

        Args:
            x:                   input latents, (b, n, d) [or image fmap].
            mask:                optional (b, n) bool mask of valid positions.
            indices:             if provided, run in "return cross-entropy loss"
                                 mode against these target indices (b, n, q).
            return_all_codes:    also return per-layer codes (q, b, n, d).
            sample_codebook_temp/freeze_codebook: passed through to each VQ.
            beam_size:           >1 enables beam search over code combinations.
            rand_quantize_dropout_fixed_seed: shared seed (set by Grouped RVQ /
                                 DDP) so dropout depth is identical everywhere.

        Ordered flow:
            1. project_in(x); init quantized_out = 0, residual = x.
            2. (training) sample a dropout boundary layer index.
            3. for each quantizer layer i:
                 a. if past the dropout boundary -> pad index/loss with -1/0, skip.
                 b. quantized, idx, loss = VQ_i(residual).
                 c. residual     -= quantized   (core RVQ step).
                    quantized_out += quantized.
                 d. append idx -> all_indices[..., i], loss -> all_losses[i].
            4. (beam search) collapse beam axis, average losses, EMA update.
            5. (shared codebook) apply the single deferred EMA/optimizer update.
            6. project_out(quantized_out).
            7. return (quantized_out, all_indices(b,n,q), all_losses(q)[, codes]).
               In return_loss mode instead return (quantized_out, sum(ce_losses)).
        """

        # variables

        input_shape, num_quant, quant_dropout_multiple_of, return_loss, device = x.shape, self.num_quantizers, self.quantize_dropout_multiple_of, exists(indices), x.device

        beam_size = default(beam_size, self.beam_size if self.training else self.eval_beam_size)

        is_beam_search = exists(beam_size) and beam_size > 1

        # projecting in

        x = self.project_in(x)

        assert not (self.accept_image_fmap and exists(indices))

        # quantized_out accumulates the per-layer codes; residual starts as the
        # full input and is whittled down by each layer
        quantized_out = torch.zeros_like(x)
        residual = x

        # empty accumulators that grow one slot per quantizer layer
        all_losses = torch.empty((0,), device = device, dtype = torch.float32)
        all_indices = torch.empty((*input_shape[:-1], 0), device = device, dtype = torch.long)

        if isinstance(indices, list):
            indices = torch.stack(indices)

        if return_loss:
            # cross-entropy / supervised-index mode: targets must be fully fine
            # (no dropped -1 entries), so derive them in eval mode
            assert not torch.any(indices == -1), 'some of the residual vq indices were dropped out. please use indices derived when the module is in eval mode to derive cross entropy loss'
            ce_losses = []

        # only drop quantizers while training, when enabled, and not in loss mode
        should_quantize_dropout = self.training and self.quantize_dropout and not return_loss

        # sample a layer index at which to dropout further residual quantization

        if should_quantize_dropout:

            # check if seed is manually passed in

            # use a synced seed so all DDP ranks / groups drop the same depth
            if not exists(rand_quantize_dropout_fixed_seed):
                rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device)

            rand = random.Random(rand_quantize_dropout_fixed_seed)

            # choose the boundary layer: layers > this index are skipped this step
            rand_quantize_dropout_index = rand.randrange(self.quantize_dropout_cutoff_index, num_quant)

            if quant_dropout_multiple_of != 1:
                # structured dropout (EnCodec): round active-quantizer count up to
                # a multiple, e.g. so bitrate steps are aligned
                rand_quantize_dropout_index = round_up_multiple(rand_quantize_dropout_index + 1, quant_dropout_multiple_of) - 1

        # save all inputs across layers, for use during expiration at end under shared codebook setting, or ema update during beam search

        # record each layer's residual input (per layer) so codebook EMA / expiry
        # can be applied later (especially needed for shared codebook & beam search)
        all_residuals = torch.empty((*input_shape[:-1], 0, self.codebook_dim), dtype = residual.dtype, device = device)

        # maybe prepare beam search

        if is_beam_search:
            # add a beam axis (size 1 initially) before the feature dim; search
            # over multiple candidate code sequences scored by negative loss
            prec_dims = x.shape[:-1]

            search_scores = torch.zeros((*prec_dims, 1), device = device, dtype = x.dtype)

            residual = rearrange(residual, '... d -> ... 1 d')
            quantized_out = rearrange(quantized_out, '... d -> ... 1 d')

            all_residuals = rearrange(all_residuals, '... l d -> ... 1 l d')
            all_indices = rearrange(all_indices, '... l -> ... 1 l')

            all_losses = all_losses.reshape(*input_shape[:-1], 1, 0)

        # setup the mlps for implicit neural codebook

        # per-layer code transform: None for plain RVQ; (None, *mlps) for QINCo
        maybe_code_transforms = (None,) * len(self.layers)

        if self.implicit_neural_codebook:
            maybe_code_transforms = (None, *self.mlps)

        # go through the layers

        for quantizer_index, (vq, maybe_mlp) in enumerate(zip(self.layers, maybe_code_transforms)):

            # last step = final layer normally, or the dropout boundary if dropping
            is_last_step = (quantizer_index == (len(self.layers) - 1)) if not should_quantize_dropout else quantizer_index == rand_quantize_dropout_index

            # layers beyond the dropout boundary contribute nothing: record a
            # dropped (-1) index and zero loss for them, then skip the VQ call
            if should_quantize_dropout and quantizer_index > rand_quantize_dropout_index:
                all_indices = pad_at_dim(all_indices, (0, 1), value = -1, dim = -1)
                all_losses = pad_at_dim(all_losses, (0, 1), value = 0, dim = -1)
                continue

            layer_indices = None
            if return_loss:
                # in loss mode, feed the target indices for this layer to the VQ
                layer_indices = indices[..., quantizer_index]

            # setup the transform code function to be passed into VectorQuantize forward

            if exists(maybe_mlp):
                # bind the running reconstruction as the QINCo conditioning input
                maybe_mlp = partial(maybe_mlp, condition = quantized_out)

            # save the residual input for maybe expiration as well as ema update after beam search

            all_residuals = cat((all_residuals, rearrange(residual, '... d -> ... 1 d')), dim = -2)

            # vector quantize forward

            # quantize the CURRENT residual with this layer's codebook
            quantized, *rest = vq(
                residual,
                mask = mask,
                indices = layer_indices,
                sample_codebook_temp = sample_codebook_temp,
                freeze_codebook = freeze_codebook,
                codebook_transform_fn = maybe_mlp,
                topk = beam_size if is_beam_search else None
            )

            # cross entropy loss for some old paper

            if return_loss:
                ce_loss = first(rest)
                ce_losses.append(ce_loss)
                continue

            embed_indices, loss = rest

            # handle expanding first residual if doing beam search

            if is_beam_search:

                # accumulate scores: each of the j existing beams branches into k
                # new candidates (the topk codes), scored by -loss * layer weight
                score_weight = self.beam_score_weights[quantizer_index]
                search_scores = einx.add('... j, ... j k -> ... (j k)', search_scores, -loss * score_weight)

                residual = rearrange(residual, '... j d -> ... j 1 d')
                quantized_out = rearrange(quantized_out, '... j d -> ... j 1 d')

                all_residuals = repeat(all_residuals, '... j l d -> ... (j k) l d', k = beam_size)

            # core residual vq logic

            # subtract this layer's code from the residual (what the next layer
            # must still explain); frac_gradient limits gradient flow backwards
            residual = residual - frac_gradient(quantized, self.quant_grad_frac)
            # add this layer's code into the running reconstruction
            quantized_out = quantized_out + quantized

            # handle sort and topk beams

            if is_beam_search:
                # flatten the j-beams x k-candidates grid into a single beam axis
                residual = rearrange(residual, '... j k d -> ... (j k) d')
                quantized_out = rearrange(quantized_out, '... j k d -> ... (j k) d')

                # broadcat the indices

                # append this layer's chosen index onto every candidate's history
                all_indices = repeat(all_indices, '... j l -> ... j k l', k = embed_indices.shape[-1])
                embed_indices = rearrange(embed_indices, '... j k -> ... j k 1')

                all_indices = cat((all_indices, embed_indices), dim = -1)
                all_indices = rearrange(all_indices, '... j k l -> ... (j k) l')

                # broadcat the losses

                # likewise grow each candidate's per-layer loss history
                all_losses = repeat(all_losses, '... j l -> ... j k l', k = loss.shape[-1])
                loss = rearrange(loss, '... -> ... 1')

                all_losses = cat((all_losses, loss), dim = -1)
                all_losses = rearrange(all_losses, '... j k l -> ... (j k) l')

                # handle sort and selection of highest beam size

                # prune candidates back down to beam_size (or 1 on the last step)
                layer_beam_size = beam_size if not is_last_step else 1

                if search_scores.shape[-1] > layer_beam_size:
                    # keep the top-scoring beams and select the matching state for
                    # every tracked tensor (residual, output, indices, losses, ...)
                    search_scores, select_indices = search_scores.topk(layer_beam_size, dim = -1)

                    residual = batch_select(residual, select_indices, '* k d')
                    quantized_out = batch_select(quantized_out, select_indices, '* k d')

                    all_indices = batch_select(all_indices, select_indices, '* k l')
                    all_losses = batch_select(all_losses, select_indices, '* k l')

                    all_residuals = batch_select(all_residuals, select_indices, '* k l d')
            else:
                # aggregate indices and losses

                # non-beam path: append this layer's index and loss as a new
                # slot along the quantizer axis -> all_indices (b,n,q), all_losses (q,)
                all_indices = cat((all_indices, rearrange(embed_indices, '... -> ... 1')), dim = -1)

                all_losses = cat((all_losses, rearrange(loss, '... -> ... 1')), dim = -1)

        # handle beam search

        if is_beam_search:

            # select the single best (index 0) surviving beam and drop the beam axis
            quantized_out, all_indices, all_losses, all_residuals = [t[..., 0, :] for t in (quantized_out, all_indices, all_losses, all_residuals)]

            # handle commit loss, which should be the average

            if exists(mask):
                # average per-layer loss only over valid (unmasked) positions
                all_losses = einx.where('..., ... l,', mask, all_losses, 0.)
                all_losses = reduce(all_losses, '... l -> l', 'sum') / mask.sum(dim = -1).clamp_min(1e-4)
            else:
                all_losses = reduce(all_losses, '... l -> l', 'mean')

            # handle updating ema

            if self.training:
                # beam search detached the codebook from the graph, so EMA / code
                # expiry must be driven explicitly from the chosen beam's inputs
                for vq, layer_input, indices in zip(self.layers, all_residuals.unbind(dim = -2), all_indices.unbind(dim = -1)): # in the case of quantize dropout, zip will terminate with the shorter sequence, which should be all_residuals

                    if self.vq_is_ema_updating:
                        vq.update_ema_indices(layer_input, indices, mask = mask)

                    batch_samples = layer_input[mask] if exists(mask) else layer_input
                    vq.expire_codes_(batch_samples)

        # if shared codebook, update ema only at end

        if self.training and self.shared_codebook:

            # all layers share one codebook, so apply the deferred EMA / optimizer
            # / dead-code-expiry once, using residual inputs pooled across layers
            shared_layer = first(self.layers)
            shared_layer._codebook.update_ema()
            shared_layer.update_in_place_optimizer()

            all_codes_for_expire = rearrange(all_residuals, '... n l d -> ... (n l) d')
            shared_layer.expire_codes_(all_codes_for_expire)

        # project out, if needed

        # map the summed codes back to the input dimension
        quantized_out = self.project_out(quantized_out)

        # whether to early return the cross entropy loss

        if return_loss:
            # supervised-index mode returns reconstruction + summed CE loss
            return quantized_out, sum(ce_losses)

        # stack all losses and indices

        # all_indices: (b, n, q); all_losses: (q,)
        ret = (quantized_out, all_indices, all_losses)

        if return_all_codes:
            # whether to return all codes from all codebooks across layers
            all_codes = self.get_codes_from_indices(all_indices)

            # will return all codes in shape (quantizer, batch, sequence length, codebook dimension)
            ret = (*ret, all_codes)

        return ret

# ===================================
# Grouped residual vq
# ===================================

class GroupedResidualVQ(Module):
    """Group-wise Residual VQ.

    Splits the feature dimension into ``groups`` equal chunks and runs one
    INDEPENDENT ``ResidualVQ`` per chunk in parallel (each with its own stacked
    codebooks). This is like multi-head quantization across the feature axis:
    cheaper/larger effective codebooks than a single RVQ over the full dim.

    Key __init__ args:
        dim:               full feature dimension (must be divisible by groups).
        groups:            number of feature-dim chunks / parallel ResidualVQs.
        accept_image_fmap: if True, split along the channel axis (dim 1) of an
                           image fmap; otherwise split along the last dim.
        **kwargs:          forwarded to each inner ResidualVQ (num_quantizers,
                           codebook_size, shared_codebook, quantize_dropout, ...).

    Shapes:
        input  x:      (b, n, dim)            split into g x (b, n, dim/groups).
        quantized:     (b, n, dim)            chunks concatenated back together.
        all_indices:   (g, b, n, q)           stacked across the group axis.
        commit_losses: (g, q)                 stacked across the group axis.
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
        assert (dim % groups) == 0
        dim_per_group = dim // groups  # each group quantizes this many features

        self.accept_image_fmap = accept_image_fmap

        self.rvqs = ModuleList([])

        # one fully independent ResidualVQ per group
        for _ in range(groups):
            self.rvqs.append(ResidualVQ(
                dim = dim_per_group,
                accept_image_fmap = accept_image_fmap,
                **kwargs
            ))

    @property
    def codebooks(self):
        # stack every group's codebooks along a new leading group axis
        return torch.stack(tuple(rvq.codebooks for rvq in self.rvqs))

    @property
    def split_dim(self):
        # channel axis for image fmaps (b c h w), else the last (feature) dim
        return 1 if self.accept_image_fmap else -1

    def get_codes_from_indices(self, indices):
        # dequantize each group from its own indices, then stack over groups
        codes = tuple(rvq.get_codes_from_indices(chunk_indices) for rvq, chunk_indices in zip(self.rvqs, indices))
        return torch.stack(codes)

    def get_output_from_indices(self, indices):
        # reconstruct each group then concatenate chunks back to the full dim
        outputs = tuple(rvq.get_output_from_indices(chunk_indices) for rvq, chunk_indices in zip(self.rvqs, indices))
        return torch.cat(outputs, dim = self.split_dim)

    def forward(
        self,
        x,
        indices = None,
        return_all_codes = False,
        sample_codebook_temp = None,
        freeze_codebook = False,
        mask = None,
    ):
        """Quantize each feature-group with its own ResidualVQ, then recombine.

        Flow:
          1. split x along split_dim into `groups` chunks of dim/groups.
          2. run rvqs[g] on chunk g (sharing one synced dropout seed so all
             groups drop the same number of quantizers).
          3. transpose the per-group outputs and recombine:
               quantized chunks -> concat back to (b, n, dim),
               indices / losses -> stacked along a new group axis.
        """
        shape, split_dim, device = x.shape, self.split_dim, x.device
        assert shape[split_dim] == self.dim

        # split the feature dimension into groups

        x = x.chunk(self.groups, dim = split_dim)  # g chunks of (b, n, dim/groups)

        indices = default(indices, tuple())
        return_ce_loss = len(indices) > 0  # presence of targets => loss mode
        assert len(indices) == 0 or len(indices) == self.groups

        forward_kwargs = dict(
            return_all_codes = return_all_codes,
            sample_codebook_temp = sample_codebook_temp,
            mask = mask,
            freeze_codebook = freeze_codebook,
            # one shared seed across all groups -> identical dropout depth per group
            rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device) if self.training else None
        )

        # invoke residual vq on each group

        # run each group's ResidualVQ; zip_longest pairs chunks with (maybe empty) indices
        out = tuple(rvq(chunk, indices = chunk_indices, **forward_kwargs) for rvq, chunk, chunk_indices in zip_longest(self.rvqs, x, indices))
        out = tuple(zip(*out))  # transpose: from per-group tuples to per-field tuples

        # if returning cross entropy loss to rvq codebooks

        if return_ce_loss:
            quantized, ce_losses = out
            return torch.cat(quantized, dim = split_dim), sum(ce_losses)

        # otherwise, get all the zipped outputs and combine them

        quantized, all_indices, commit_losses, *maybe_all_codes = out

        quantized = torch.cat(quantized, dim = split_dim)  # (b, n, dim)
        all_indices = torch.stack(all_indices)             # (g, b, n, q)
        commit_losses = torch.stack(commit_losses)         # (g, q)

        ret = (quantized, all_indices, commit_losses, *maybe_all_codes)
        return ret
