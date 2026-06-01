"""
ResidualSimVQ — a residual (multi-stage) vector quantizer built on top of SimVQ.

Idea
----
Residual VQ (RVQ; see SoundStream/EnCodec, Algorithm 1 of
https://arxiv.org/pdf/2107.03312.pdf) quantizes a vector with a *cascade* of
quantizers. Each stage quantizes the residual left over by the previous stages:

    residual_0 = x
    q_i        = SimVQ_i(residual_i)          # quantize current residual
    residual_{i+1} = residual_i - q_i.detach()  # what's left to encode
    output     = sum_i q_i                      # progressive reconstruction

This yields a coarse-to-fine code, where later quantizers refine the earlier
approximation. Here each stage is a `SimVQ` (frozen-basis + learned-transform
codebook), so the whole stack inherits SimVQ's collapse resistance.

Optionally supports *quantize dropout* (structured dropout of trailing
quantizers during training, à la EnCodec) so the model learns to reconstruct
from variable-length / coarse code prefixes.
"""

from __future__ import annotations

import random
from math import ceil
from functools import partial, cache
from itertools import zip_longest

import torch
from torch import nn, Tensor
from torch.nn import Module, ModuleList
import torch.nn.functional as F
import torch.distributed as dist

from vector_quantize_pytorch.sim_vq import SimVQ, pack_one

from einx import get_at
from einops import rearrange, repeat, reduce, pack, unpack

# ===================================
# Helper Functions
# ===================================

def exists(val):
    return val is not None

def first(it):
    return it[0]

def default(val, d):
    return val if exists(val) else d

def round_up_multiple(num, mult):
    return ceil(num / mult) * mult

# ===================================
# Distributed Helpers
# ===================================

def is_distributed():
    return dist.is_initialized() and dist.get_world_size() > 1

def get_maybe_sync_seed(device, max_size = 10_000):
    # Draw a random int and, under DDP, all-reduce it so every rank picks the
    # SAME quantize-dropout cutoff index. Otherwise ranks would dropout
    # different numbers of quantizers and the loss/grad shapes would diverge.
    rand_int = torch.randint(0, max_size, (), device = device)

    if is_distributed():
        dist.all_reduce(rand_int)

    return rand_int.item()

# ===================================
# ResidualSimVQ Class
# ===================================

class ResidualSimVQ(Module):
    """Residual (cascaded) vector quantizer with SimVQ stages.

    Follows Algorithm 1 in https://arxiv.org/pdf/2107.03312.pdf. Holds a
    ModuleList of `num_quantizers` SimVQ layers. The forward pass quantizes the
    running residual with each stage in turn, summing the quantized outputs to
    form a progressively-refined reconstruction.

    Key __init__ args:
        dim:                     feature dimension shared by all stages.
        num_quantizers:          number of cascaded SimVQ stages (q).
        codebook_size:           code count per stage.
        heads:                   must be 1 (RVQ is incompatible with multi-head codes).
        quantize_dropout:        enable structured dropout of trailing quantizers
                                 during training (only if num_quantizers > 1).
        quantize_dropout_cutoff_index:
                                 earliest stage index eligible for dropout.
        quantize_dropout_multiple_of:
                                 round the kept-quantizer count up to a multiple
                                 (EnCodec uses 4 for structured dropout).
        channel_first:           passed through to each SimVQ (image-style inputs).
        rotation_trick:          passed through to each SimVQ.
        **sim_vq_kwargs:         extra kwargs forwarded to every SimVQ stage.

    Shapes:
        forward in:  x         -> (b, ..., d) (or channel_first variant)
        forward out: quantized_out (same shape as x),
                     all_indices  -> (..., q),
                     all_losses   -> (..., q) stacked per-stage commit losses.
    """

    def __init__(
        self,
        *,
        dim,
        num_quantizers,
        codebook_size,
        heads = 1,
        quantize_dropout = False,
        quantize_dropout_cutoff_index = 0,
        quantize_dropout_multiple_of = 1,
        channel_first = False,
        rotation_trick = True, # rotation trick from @cfifty, on top of sim vq
        **sim_vq_kwargs
    ):
        super().__init__()
        assert heads == 1, 'residual vq is not compatible with multi-headed codes'

        self.channel_first = channel_first

        self.num_quantizers = num_quantizers

        # define sim vq across layers
        # One independent SimVQ per residual stage; each has its own frozen basis
        # and learned transform, so each stage learns a distinct refinement code.

        self.layers = ModuleList([SimVQ(dim = dim, codebook_size = codebook_size, rotation_trick = rotation_trick, channel_first = channel_first, **sim_vq_kwargs) for _ in range(num_quantizers)])

        # quantize dropout
        # Only meaningful with more than one quantizer (need trailing stages to drop).

        self.quantize_dropout = quantize_dropout and num_quantizers > 1

        assert quantize_dropout_cutoff_index >= 0

        self.quantize_dropout_cutoff_index = quantize_dropout_cutoff_index
        self.quantize_dropout_multiple_of = quantize_dropout_multiple_of  # encodec paper proposes structured dropout, believe this was set to 4

    @property
    def codebook_size(self):
        return first(self.layers).codebook_size

    @property
    def codebook_dim(self):
        return first(self.layers).codebook_dim

    @property
    def codebooks(self):
        # Stack each stage's implicit codebook -> (q, c, d) for batched gather.
        codebooks = [layer.codebook for layer in self.layers]
        codebooks = torch.stack(codebooks)
        return codebooks

    def get_codes_from_indices(self, indices):
        """Gather the per-stage code vectors for a tensor of indices.

        indices: (b, ..., q). Returns all_codes of shape (q, b, ..., d), with
        dropout-ed entries (index == -1) zeroed out. Handles coarse indices
        (fewer than num_quantizers stages) by padding with -1 when dropout is on.
        """

        batch, quantize_dim = indices.shape[0], indices.shape[-1]

        # may also receive indices in the shape of 'b h w q' (images)

        indices, inverse = pack_one(indices, 'b * q')

        # because of quantize dropout, one can pass in indices that are coarse
        # and the network should be able to reconstruct

        if quantize_dim < self.num_quantizers:
            assert self.quantize_dropout > 0., 'quantize dropout must be greater than 0 if you wish to reconstruct from a signal with less fine quantizations'
            indices = F.pad(indices, (0, self.num_quantizers - quantize_dim), value = -1)

        # take care of quantizer dropout

        mask = indices == -1.
        indices = indices.masked_fill(mask, 0) # have it fetch a dummy code to be masked out later

        # Batched gather across all q codebooks at once: for each stage q, look up
        # code `indices[...,q]` in codebook q. (q,c,d) x (b,n,q) -> (q,b,n,d).
        all_codes = get_at('q [c] d, b n q -> q b n d', self.codebooks, indices)

        # mask out any codes that were dropout-ed
        # Re-apply the dropout mask so the dummy (index-0) codes contribute 0.

        all_codes = all_codes.masked_fill(rearrange(mask, 'b n q -> q b n 1'), 0.)

        # if (channel_first = True) then return shape (quantize, batch, height, width, dimension)

        all_codes = inverse(all_codes, 'q b * d')

        if self.channel_first:
            all_codes = rearrange(all_codes, 'q b ... d -> q b d ...')

        return all_codes

    def get_output_from_indices(self, indices):
        # Reconstruct the final (summed) quantized vector from indices alone:
        # sum the per-stage codes over the quantizer axis q.
        all_codes = self.get_codes_from_indices(indices)
        summed_residual_codes = reduce(all_codes, 'q ... -> ...', 'sum')
        return summed_residual_codes

    def forward(
        self,
        x,
        return_all_codes = False,
        rand_quantize_dropout_fixed_seed = None
    ):
        """Cascade-quantize x through all stages, summing per-stage outputs.

        Step-by-step:
            1. residual = x; quantized_out = 0.
            2. (training + dropout) pick a random cutoff stage; stages beyond it
               emit null indices (-1) and zero loss this step.
            3. for each stage i:
                 q_i               = SimVQ_i(residual)
                 residual          = residual - q_i.detach()   # peel off encoded part
                 quantized_out    += q_i                       # accumulate output
                 collect indices_i and commit_loss_i
            4. stack per-stage losses and indices along last axis -> (..., q).

        Returns: (quantized_out, all_indices, all_losses) and optionally
        all_codes (q, b, ..., d) when return_all_codes=True.
        """
        num_quant, quant_dropout_multiple_of, device = self.num_quantizers, self.quantize_dropout_multiple_of, x.device

        quantized_out = 0.
        residual = x

        all_losses = []
        all_indices = []

        should_quantize_dropout = self.training and self.quantize_dropout

        # sample a layer index at which to dropout further residual quantization
        # also prepare null indices and loss

        if should_quantize_dropout:

            # check if seed is manually passed in

            if not exists(rand_quantize_dropout_fixed_seed):
                rand_quantize_dropout_fixed_seed = get_maybe_sync_seed(device)

            rand = random.Random(rand_quantize_dropout_fixed_seed)

            rand_quantize_dropout_index = rand.randrange(self.quantize_dropout_cutoff_index, num_quant)

            if quant_dropout_multiple_of != 1:
                rand_quantize_dropout_index = round_up_multiple(rand_quantize_dropout_index + 1, quant_dropout_multiple_of) - 1

            null_indices_shape = (x.shape[0], *x.shape[2:]) if self.channel_first else tuple(x.shape[:2])
            null_indices = torch.full(null_indices_shape, -1., device = device, dtype = torch.long)
            null_loss = torch.full((), 0., device = device, dtype = x.dtype)

        # save all inputs across layers, for use during expiration at end under shared codebook setting

        all_residuals = []

        # go through the layers

        for quantizer_index, sim_vq in enumerate(self.layers):

            # Quantize dropout: stages past the sampled cutoff are skipped this
            # step and emit null (-1) indices + zero loss, so the model learns to
            # reconstruct from a coarse prefix of the code cascade.
            if should_quantize_dropout and quantizer_index > rand_quantize_dropout_index:
                all_indices.append(null_indices)
                all_losses.append(null_loss)
                continue

            # save for expiration

            all_residuals.append(residual)

            # sim vq forward

            quantized, *rest = sim_vq(residual)

            # Peel off the just-encoded part using a DETACHED quantized value so
            # this stage's quantizer is not credited for the next stage's target,
            # then accumulate the (non-detached) quantized into the output sum.
            residual = residual - quantized.detach()
            quantized_out = quantized_out + quantized

            embed_indices, loss = rest

            all_indices.append(embed_indices)
            all_losses.append(loss)

        # stack all losses and indices
        # Per-stage lists -> tensors with the quantizer axis appended last (..., q).

        all_losses, all_indices = map(partial(torch.stack, dim = -1), (all_losses, all_indices))

        ret = (quantized_out, all_indices, all_losses)

        if not return_all_codes:
            return ret

        # whether to return all codes from all codebooks across layers

        all_codes = self.get_codes_from_indices(all_indices)

        # will return all codes in shape (quantizer, batch, sequence length, codebook dimension)

        return (*ret, all_codes)
