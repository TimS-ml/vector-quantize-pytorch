"""RandomProjectionQuantizer — the quantizer from BEST-RQ.

Paper: "Self-supervised Learning with Random-projection Quantizer for Speech
Recognition" (BEST-RQ), https://arxiv.org/abs/2202.01855.

Key idea: discrete target labels for self-supervised pre-training are produced by
a *frozen, randomly initialized* pipeline — there is nothing to learn here. An
input vector is (optionally) layer-normalized, projected through a fixed random
matrix, then matched to its nearest entry in a fixed random codebook (via cosine
similarity / argmin). Because both the projection and the codebook are frozen and
never receive gradients, the assigned indices are stable pseudo-labels that a
separate encoder is trained to predict.
"""

import torch
from torch import nn, einsum
import torch.nn.functional as F
from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize

from einops import rearrange, repeat, pack, unpack

def exists(val):
    return val is not None

# ===================================
# RandomProjectionQuantizer
# ===================================

class RandomProjectionQuantizer(nn.Module):
    """Frozen random-projection quantizer (BEST-RQ), https://arxiv.org/abs/2202.01855.

    Purpose: turn continuous features into discrete indices using only frozen
    random parameters — no training, no losses, parameter-free in the learnable
    sense (the random projection lives in a buffer, the codebook is frozen by
    putting the inner VQ in ``eval()`` mode each forward).

    Idea / flow:
      - normalize input (LayerNorm without affine, per the paper, to prevent
        codebook collapse),
      - apply a fixed random linear projection per codebook head,
      - look up the nearest fixed random codebook vector via cosine similarity
        (delegated to an inner ``VectorQuantize`` with ``use_cosine_sim=True``).

    Key __init__ args:
        dim: input feature dim.
        codebook_size: number of discrete codes (per head).
        codebook_dim: dim of each random projection / codebook vector.
        num_codebooks: number of independent heads (each with its own random
            projection and codebook); produces ``num_codebooks`` index streams.
        norm: if True use affine-free LayerNorm, else Identity.

    Shapes: input ``x`` is ``(b, n, dim)``; output ``indices`` is
    ``(b, n, num_codebooks)`` (or a single ce loss scalar in the indices path).
    """

    def __init__(
        self,
        *,
        dim,
        codebook_size,
        codebook_dim,
        num_codebooks = 1,
        norm = True,
        **kwargs
    ):
        super().__init__()
        self.num_codebooks = num_codebooks

        # the frozen random projection: (num_codebooks, dim, codebook_dim).
        # xavier-init once, then stored as a buffer so it is NOT a learnable
        # Parameter and never receives gradients.
        rand_projs = torch.empty(num_codebooks, dim, codebook_dim)
        nn.init.xavier_normal_(rand_projs)

        self.register_buffer('rand_projs', rand_projs)

        # in section 3 of https://arxiv.org/abs/2202.01855
        # "The input data is normalized to have 0 mean and standard deviation of 1 ... to prevent collapse"

        # affine-free LayerNorm (no learnable gamma/beta) per BEST-RQ section 3;
        # normalizing to ~0 mean / unit std prevents the codebook from collapsing.
        self.norm = nn.LayerNorm(dim, elementwise_affine = False) if norm else nn.Identity()

        # inner VQ used purely as a frozen nearest-codebook lookup table:
        #  - use_cosine_sim=True: l2-normalized cosine match -> argmin nearest code,
        #  - separate_codebook_per_head: each of the num_codebooks heads has its
        #    own fixed random codebook. It is forced into eval() before every
        #    forward so its codebook never updates (no EMA, no learning).
        self.vq = VectorQuantize(
            dim = codebook_dim * num_codebooks,
            heads = num_codebooks,
            codebook_size = codebook_size,
            use_cosine_sim = True,
            separate_codebook_per_head = True,
            **kwargs
        )

    def forward(
        self,
        x,
        indices = None
    ):
        """Map features to frozen discrete codes (or score given indices).

        Steps (shapes use b=batch, n=sequence, d=dim, e=codebook_dim,
        h=num_codebooks):
        1. ``return_loss`` is set when ``indices`` is provided — then we score
           those target indices and return a cross-entropy-style loss instead.
        2. normalize: ``x`` -> ``(b, n, d)`` (affine-free LayerNorm).
        3. random project per head: ``einsum('b n d, h d e -> b n h e')`` giving
           ``(b, n, h, e)``.
        4. ``pack(... 'b n *')`` flattens heads+dim -> ``(b, n, h*e)`` to feed VQ.
        5. ``self.vq.eval()`` freezes the codebook, then run the inner VQ:
           nearest-code lookup via cosine sim.
        6. if scoring: return the ce loss; else return ``indices`` of shape
           ``(b, n, h)``. Parameter-free / frozen: nothing here is trained.
        """
        return_loss = exists(indices)

        x = self.norm(x)

        # frozen random projection: (b,n,d) x (h,d,e) -> (b,n,h,e)
        x = einsum('b n d, h d e -> b n h e', x, self.rand_projs)
        # collapse head + projected dim into one feature axis for the inner VQ
        x, ps = pack([x], 'b n *')

        # force eval so the inner codebook is treated as frozen (no EMA updates)
        self.vq.eval()
        out = self.vq(x, indices = indices)

        # scoring path: caller passed target indices, return the matching loss
        if return_loss:
            _, ce_loss = out
            return ce_loss

        # encoding path: return the argmin nearest-code indices (b, n, h)
        _, indices, _ = out
        return indices
