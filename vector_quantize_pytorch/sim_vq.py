"""
SimVQ — "Addressing Representation Collapse in Vector Quantized Models with
Improved (Implicit) Codebook" (https://arxiv.org/abs/2411.02038).

Core idea
---------
Standard VQ-VAE codebooks suffer "representation collapse": only a small
fraction of code vectors ever get selected, so most of the codebook is dead.
SimVQ's fix is deceptively simple:

  1. Keep a FROZEN, randomly-initialized codebook (a fixed random basis). It is
     never trained — registered as a buffer, not a Parameter.
  2. Expose the *effective* codebook as a LEARNED linear transform of that
     frozen basis:  codebook = code_transform(frozen_codebook).

Because the only trainable thing touching the codebook is a single shared
linear map (a learned rotation/transform of the whole basis at once), the codes
move *together* through the latent space. The optimizer cannot selectively kill
individual codes; updating the linear layer reshapes the entire codebook
coherently. This keeps the full codebook "alive" and dramatically improves
utilization vs. independently-trained per-code embeddings.

On top of this, SimVQ optionally uses the *rotation trick* (Fifty et al.,
https://arxiv.org/abs/2410.06424) instead of the classic straight-through
estimator (STE) to pass gradients from the quantized output back to the encoder.
"""

from __future__ import annotations
from typing import Callable

import torch
from torch import nn
from torch.nn import Module
import torch.nn.functional as F

from einx import get_at
from einops import rearrange, pack, unpack

from vector_quantize_pytorch.vector_quantize_pytorch import rotate_to

# ===================================
# Helper Functions
# ===================================

def exists(v):
    return v is not None

def identity(t):
    return t

def default(v, d):
    return v if exists(v) else d

def pack_one(t, pattern):
    # Flatten arbitrary leading/middle dims into a single axis via einops `pack`,
    # returning the packed tensor plus an `inverse` closure that restores the
    # original shape. e.g. pattern 'b * d' collapses (b, ..., d) -> (b, n, d),
    # where n is the product of the starred dims. `inverse` reverses it.
    packed, packed_shape = pack([t], pattern)

    def inverse(out, inv_pattern = None):
        inv_pattern = default(inv_pattern, pattern)
        out, = unpack(out, packed_shape, inv_pattern)
        return out

    return packed, inverse

# ===================================
# SimVQ Class
# ===================================

class SimVQ(Module):
    """Vector quantizer with an *implicit* codebook that resists collapse.

    The effective codebook is never stored or trained directly. Instead a frozen
    random matrix `frozen_codebook` (shape: c d, registered as a buffer) is fed
    through a learned linear/MLP `code_transform` to produce the live codebook on
    demand (see the `codebook` property). Training the single shared transform
    moves all codes coherently, avoiding the dead-code / representation-collapse
    failure mode of conventional VQ.

    Key __init__ args:
        dim:                    feature dimension of inputs and of the produced codes.
        codebook_size:          number of code vectors (c).
        codebook_transform:     Module mapping frozen_codebook_dim -> dim. Defaults
                                to a single bias-free nn.Linear (the "rotation" of
                                the frozen basis). May be an MLP for more capacity.
        init_fn:                optional transform applied to the frozen codebook at init.
        channel_first:          if True, inputs are (b, d, ...) (e.g. images) and are
                                permuted to channels-last internally, then back on output.
        rotation_trick:         if True, use Fifty et al.'s rotation trick to pass
                                gradients encoder<-quantized; else use plain STE.
        input_to_quantize_commit_loss_weight:
                                down-weights the input->quantize direction of the
                                commit loss (crucial for stability per the paper).
        commitment_weight:      overall scale on the returned commit loss.
        frozen_codebook_dim:    dimensionality of the frozen basis (may differ from dim).

    Input/output shapes (forward):
        in:  x        -> (b, ..., d)        (or (b, d, ...) if channel_first)
        out: quantized-> same shape as x
             indices  -> (b, ...)           (per-token chosen code id, range [0, c))
             commit_loss -> scalar
    """
    def __init__(
        self,
        dim,
        codebook_size,
        codebook_transform: Module | None = None,
        init_fn: Callable = identity,
        channel_first = False,
        rotation_trick = True,  # works even better with rotation trick turned on, with no straight through and the commit loss from input to quantize
        input_to_quantize_commit_loss_weight = 0.25,
        commitment_weight = 1.,
        frozen_codebook_dim = None # frozen codebook dim could have different dimensions than projection
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.channel_first = channel_first

        frozen_codebook_dim = default(frozen_codebook_dim, dim)
        # Build the FROZEN random basis: (codebook_size, frozen_codebook_dim).
        # Scaled by frozen_codebook_dim**-0.5 to keep unit-ish variance per code.
        codebook = torch.randn(codebook_size, frozen_codebook_dim) * (frozen_codebook_dim ** -0.5)
        codebook = init_fn(codebook)

        # the codebook is actually implicit from a linear layer from frozen gaussian or uniform


        # The ONLY trainable part of the codebook: a shared transform applied to
        # the frozen basis. A single bias-free Linear is a learned rotation/linear
        # map of the entire basis at once -> codes move together, never collapse.
        if not exists(codebook_transform):
            codebook_transform = nn.Linear(frozen_codebook_dim, dim, bias = False)

        self.code_transform = codebook_transform

        # frozen_codebook is a buffer (no gradients) — it is never updated.
        self.register_buffer('frozen_codebook', codebook)


        # whether to use rotation trick from Fifty et al.
        # https://arxiv.org/abs/2410.06424

        self.rotation_trick = rotation_trick

        # commit loss weighting - weighing input to quantize a bit less is crucial for it to work

        self.input_to_quantize_commit_loss_weight = input_to_quantize_commit_loss_weight

        # total commitment loss weight

        self.commitment_weight = commitment_weight

    @property
    def codebook(self):
        # The live ("implicit") codebook is computed on demand: a learned
        # transform of the frozen random basis. (c, frozen_dim) -> (c, dim).
        return self.code_transform(self.frozen_codebook)

    def indices_to_codes(
        self,
        indices
    ):
        """Decode integer code ids back into code vectors.

        Flow:
            frozen_codes = frozen_codebook[indices]   # gather from frozen basis
            quantized    = code_transform(frozen_codes)  # apply learned transform
        Note we gather from the FROZEN basis first then transform, which is
        equivalent to indexing the implicit codebook but cheaper.

        Shapes: indices (b, ...) -> quantized (b, ..., d), or (b, d, ...) if
        channel_first.
        """
        implicit_codebook = self.codebook

        frozen_codes = get_at('[c] d, b ... -> b ... d', self.frozen_codebook, indices)
        quantized = self.code_transform(frozen_codes)

        if self.channel_first:
            quantized = rearrange(quantized, 'b ... d -> b d ...')

        return quantized

    def forward(
        self,
        x
    ):
        """Quantize inputs against the implicit codebook.

        Step-by-step:
            1. (channel_first) permute (b, d, ...) -> (b, ..., d).
            2. pack spatial/sequence dims:        (b, ..., d) -> (b, n, d).
            3. build implicit codebook:           (c, d) = code_transform(frozen).
            4. nearest-neighbour search (no grad): dist = cdist(x, codebook)
               -> indices = argmin over c           -> (b, n).
            5. gather chosen codes:                quantized (b, n, d).
            6. commit loss: symmetric MSE between x and quantized, with the
               x->quantized direction down-weighted (paper finding).
            7. gradient bridge encoder<-quantized: rotation trick OR STE.
            8. unpack back to (b, ..., d); permute back if channel_first.

        Returns: (quantized, indices, weighted_commit_loss).
        """
        if self.channel_first:
            x = rearrange(x, 'b d ... -> b ... d')

        x, inverse_pack = pack_one(x, 'b * d')

        implicit_codebook = self.codebook

        # Nearest-neighbour code assignment is non-differentiable -> no_grad.
        with torch.no_grad():
            dist = torch.cdist(x, implicit_codebook)
            indices = dist.argmin(dim = -1)

        # select codes

        quantized = get_at('[c] d, b n -> b n d', implicit_codebook, indices)

        # commit loss and straight through, as was done in the paper
        # Two MSE terms: codebook->input (full weight) and input->codebook
        # (down-weighted). Weighting the input-to-quantize direction less is
        # crucial for SimVQ to train stably.

        commit_loss = (
            F.mse_loss(x.detach(), quantized) +
            F.mse_loss(x, quantized.detach()) * self.input_to_quantize_commit_loss_weight
        )

        if self.rotation_trick:
            # rotation trick from @cfifty
            # Rotates x onto quantized so gradients flow back to the encoder
            # along a structure-preserving rotation rather than a hard copy.
            quantized = rotate_to(x, quantized)
        else:
            # Straight-through estimator (STE): forward value is `quantized`,
            # but gradient flows as if it were `x` (the (q - x).detach() + x trick).
            quantized = (quantized - x).detach() + x

        quantized = inverse_pack(quantized)
        indices = inverse_pack(indices, 'b *')

        if self.channel_first:
            quantized = rearrange(quantized, 'b ... d-> b d ...')

        return quantized, indices, commit_loss * self.commitment_weight

# main

if __name__ == '__main__':

    x = torch.randn(1, 512, 32, 32)

    sim_vq = SimVQ(
        dim = 512,
        codebook_transform = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512)
        ),
        codebook_size = 1024,
        channel_first = True
    )

    quantized, indices, commit_loss = sim_vq(x)

    assert x.shape == quantized.shape
