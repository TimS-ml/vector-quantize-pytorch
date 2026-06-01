"""BinaryMapper — binary latent codes from the "Free Transformer".

Paper: https://arxiv.org/abs/2510.17558 (François Fleuret), proposed as a more
stable alternative to the VAE for learning discrete latents.

Key idea: instead of a single softmax over ``2**bits`` codes, model each latent
as ``bits`` *independent* Bernoulli bits. A network emits one logit per bit; each
bit is sampled independently (Bernoulli during training, or thresholded at 0.5
when deterministic), and the sampled bit-vector is read as a binary number to
yield an integer code index in ``[0, 2**bits)``. Training uses a straight-through
estimator (the discrete one-hot gets gradients from a soft, factorized
distribution ``soft_G``) plus a KL-style auxiliary loss that keeps the per-latent
entropy near a target so the code budget is actually used (anti-collapse).
"""

from __future__ import annotations

# proposed in https://arxiv.org/abs/2510.17558 as a more stable alternative to VAE by François Fleuret

from math import log

import torch
from torch import nn, tensor, arange
import torch.nn.functional as F
from torch.nn import Module

from einops import einsum, pack, unpack

# constants

NAT = log(2)  # one nat = log(2) nats per bit; max binary entropy per bit

# ===================================
# helper functions
# ===================================

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# ===================================
# tensor helpers
# ===================================

def binary_entropy(logits):
    # entropy (in nats) of independent Bernoulli bits given logits, summed over
    # the last (bits) dim. Uses logsigmoid for numerical stability:
    #   H = -[ p*log(sigmoid(l)) + (1-p)*log(sigmoid(-l)) ] summed over bits.
    prob = logits.sigmoid()
    not_prob = 1. - prob
    return -(prob * F.logsigmoid(logits) + not_prob * F.logsigmoid(-logits)).sum(dim = -1)

def pack_with_inverse(t, pattern):
    # einops pack that also returns a closure to undo the pack, restoring the
    # original leading dims. Lets methods flatten arbitrary leading dims to '*',
    # operate, then unflatten — supporting any (b, n, ...) shape uniformly.
    packed, ps = pack([t], pattern)

    def inverse(out, inv_pattern = None):
        inv_pattern = default(inv_pattern, pattern)
        unpacked, = unpack(out, ps, inv_pattern)
        return unpacked

    return packed, inverse

# ===================================
# BinaryMapper
# ===================================

class BinaryMapper(Module):
    """Map per-bit logits to a discrete code via independent Bernoulli bits.

    From the "Free Transformer" (https://arxiv.org/abs/2510.17558).

    Purpose: a discrete-latent layer that represents each code as ``bits``
    independent binary digits rather than one big softmax. Returns a (sparse)
    one-hot over ``2**bits`` codes plus an anti-collapse auxiliary loss; can also
    return the integer indices.

    Idea: emit one logit per bit -> sample each bit independently -> interpret the
    bit-vector as a binary integer -> that integer is the code index. A
    straight-through estimator routes gradients through a soft factorized
    distribution; an auxiliary KL/entropy loss keeps per-latent entropy near a
    target.

    Key __init__ args:
        bits: number of binary digits; ``num_codes = 2**bits``.
        kl_loss_threshold: entropy slack (in nats) before the aux loss activates;
            default ``NAT`` (= 1 bit of allowed entropy reduction).
        deterministic_on_eval: if True, use the 0.5-threshold (argmax-like)
            instead of Bernoulli sampling when in eval mode (reproducible codes).

    Shapes: input ``logits`` is ``(..., bits)``; ``one_hot`` is
    ``(..., 2**bits)``; ``indices`` is ``(...)``; aux loss is scalar (reduced) or
    ``(...)`` (unreduced).
    """

    def __init__(
        self,
        bits = 1,
        kl_loss_threshold = NAT, # 1 bit
        deterministic_on_eval = False
    ):
        super().__init__()

        self.bits = bits
        self.num_codes = 2 ** bits

        # power_two = [1, 2, 4, ...]; used to fold a bit-vector into an integer
        # index via dot product, and to build the codebook below.
        power_two = 2 ** arange(bits)
        # codes: (num_codes, bits) boolean table — row i is the binary expansion
        # of integer i. Lets us go index -> bit pattern (used in log_prob / STE).
        codes = (arange(self.num_codes)[:, None].bitwise_and(power_two) != 0).byte().bool()

        self.register_buffer('power_two', power_two, persistent = False)
        self.register_buffer('codes', codes, persistent = False)

        # aux loss

        self.kl_loss_threshold = kl_loss_threshold
        self.register_buffer('zero', tensor(0.), persistent = False)  # cached scalar when aux loss is off

        # eval behavior

        # if True, eval-time sampling becomes deterministic (prob > 0.5 threshold)
        self.deterministic_on_eval = deterministic_on_eval

    def binary_entropy(self, logits):
        # instance wrapper around the module-level binary_entropy helper
        return binary_entropy(logits)

    def calc_aux_loss(
        self,
        logits,
        reduce_aux_kl_loss = True
    ):
        """Anti-collapse auxiliary loss (KL of the per-latent bit distribution).

        ``self.bits * NAT`` is the max possible entropy (uniform over all bits);
        subtracting the actual entropy gives a KL-to-uniform term per latent.
        ``relu(kl_div - threshold)`` only penalizes latents whose distribution is
        *too peaked* (entropy fallen below the allowed slack), discouraging code
        collapse. Flattens leading dims to ``*`` first; returns mean scalar when
        ``reduce_aux_kl_loss`` else per-latent ``(...)``.
        """
        logits, inverse_pack_lead_dims = pack_with_inverse(logits, '* bits')
        kl_div = self.bits * NAT - self.binary_entropy(logits)
        aux_kl_loss = F.relu(kl_div - self.kl_loss_threshold)

        if reduce_aux_kl_loss:
            return aux_kl_loss.mean()

        return inverse_pack_lead_dims(aux_kl_loss, '*')

    def log_prob(
        self,
        logits,
        *,
        indices = None,
        one_hot = None,
        sum_bits = True
    ):
        """Log-probability of a chosen code under the per-bit Bernoulli model.

        Accepts EITHER integer ``indices`` XOR a ``one_hot`` (from which indices
        are recovered by argmax). Steps:
        1. flatten leading dims to ``*``.
        2. ``sampled_bits = self.codes[indices]`` -> the ``(..., bits)`` binary
           pattern of the chosen code.
        3. per-bit log-prob: ``logsigmoid(logits)`` for a 1-bit,
           ``logsigmoid(-logits)`` for a 0-bit, selected by ``where``.
        4. if ``sum_bits`` (joint independence), sum over bits -> ``(...)``;
           else return per-bit log-probs ``(..., bits)``.
        """
        assert exists(indices) ^ exists(one_hot), 'either indices or one_hot must be provided'

        # if given a one-hot, recover the integer index it points to
        if exists(one_hot):
            indices = one_hot.argmax(dim=-1)

        # allow for any number of leading dimensions

        logits, inverse_pack_lead_dims = pack_with_inverse(logits, '* bits')
        indices, _ = pack_with_inverse(indices, '*')

        # sampled bits representation

        # index -> its (bits,) binary pattern via the precomputed codes table
        sampled_bits = self.codes[indices]

        # calculate log probability

        # log P(bit=1) and log P(bit=0) for every bit position
        log_probs_1 = F.logsigmoid(logits)
        log_probs_0 = F.logsigmoid(-logits)

        # pick the correct per-bit log-prob according to the chosen bit pattern
        log_probs = torch.where(sampled_bits, log_probs_1, log_probs_0)

        if not sum_bits:
            return inverse_pack_lead_dims(log_probs)

        # bits are independent: joint log-prob = sum of per-bit log-probs
        log_probs = log_probs.sum(dim = -1)
        return inverse_pack_lead_dims(log_probs, '*')

    def forward(
        self,
        logits,
        temperature = 1.,
        straight_through = None,
        calc_aux_loss = None,
        deterministic = None,
        return_indices = False,
        reduce_aux_kl_loss = True
    ):
        """Sample a discrete code from per-bit logits.

        Steps (leading dims flattened to ``*``; ``bits`` and ``c=2**bits``):
        1. resolve defaults: ``deterministic`` (true only on eval when enabled),
           ``straight_through`` and ``calc_aux_loss`` default to training mode.
        2. ``prob_for_sample = sigmoid(logits / temperature)`` -> per-bit prob.
        3. sample bits: Bernoulli draw when stochastic, else ``> 0.5`` threshold.
        4. fold bits to an integer index: ``sum(power_two * sampled_bits)`` over
           the bits dim -> ``indices (...)``.
        5. ``one_hot`` over ``c`` codes ``(..., c)``.
        6. optionally compute the anti-collapse aux loss from the ORIGINAL logits.
        7. optionally apply straight-through: build a soft factorized
           distribution ``soft_G`` over all codes (product of per-bit
           probabilities, computed in log-space then exp'd) and graft its
           gradient onto the hard one-hot via ``x + soft_G - soft_G.detach()``.
        8. unflatten and return ``(one_hot, aux_loss)`` or, if ``return_indices``,
           ``(one_hot, indices, aux_loss)``.

        Trainable: yes — gradients flow through the straight-through ``soft_G``;
        the aux KL loss must be added to the outer objective by the caller.
        """
        # deterministic only when explicitly asked, or on eval if configured
        deterministic = default(deterministic, self.deterministic_on_eval and not self.training)

        # straight-through + aux loss are on by default during training only
        straight_through = default(straight_through, self.training)
        calc_aux_loss = default(calc_aux_loss, self.training)

        assert logits.shape[-1] == self.bits, f'logits must have a last dimension of {self.bits}'

        orig_logits = logits  # keep un-flattened logits for the aux-loss call
        # allow for any number of leading dimensions

        logits, inverse_pack_lead_dims = pack_with_inverse(logits, '* bits')

        # temperature and prob for sampling

        # temperature sharpens/softens the per-bit Bernoulli probabilities
        prob_for_sample = (logits / temperature).sigmoid()

        # sampling

        if not deterministic:
            sampled_bits = prob_for_sample.bernoulli().long()  # stochastic draw
        else:
            sampled_bits = (prob_for_sample > 0.5).long()       # MAP / argmax-like

        # bit-vector -> integer code index via dot with powers of two
        indices = (self.power_two * sampled_bits).sum(dim = -1)

        one_hot = F.one_hot(indices, self.num_codes).float()

        # maybe calculate aux loss

        aux_kl_loss = self.zero  # default no-op scalar when aux loss disabled

        if calc_aux_loss:
            aux_kl_loss = self.calc_aux_loss(orig_logits, reduce_aux_kl_loss = reduce_aux_kl_loss)

        # maybe straight through

        if straight_through:
            # get the soft G for the gradients and do a straight through

            # soft_G[..., code] = prod over bits of P(bit = code's bit), computed
            # in log-space (sum of logsigmoid terms) then exp'd. This is the
            # differentiable factorized distribution over all 2**bits codes.
            soft_G = (
                einsum(F.logsigmoid(logits), self.codes.float(), '... bits, codes bits -> ... codes') +
                einsum(F.logsigmoid(-logits), (~self.codes).float(), '... bits, codes bits -> ... codes')
            ).exp()

            # straight through

            # forward value stays the hard one-hot; gradient comes from soft_G
            one_hot = one_hot + soft_G - soft_G.detach()

        # inverse pack

        one_hot = inverse_pack_lead_dims(one_hot)
        indices = inverse_pack_lead_dims(indices, '*')

        # returning

        if not return_indices:
            return one_hot, aux_kl_loss

        # also allow for returning indices, even though it can be derived from sparse output with an argmax

        return one_hot, indices, aux_kl_loss

# allow for quick copy paste

if __name__ == '__main__':

    binary_mapper = BinaryMapper(bits = 8)

    logits = torch.randn(3, 4, 8)

    sparse_one_hot, indices, aux_loss = binary_mapper(logits, return_indices = True, reduce_aux_kl_loss = False)

    assert sparse_one_hot.shape == (3, 4, 2 ** 8)
    assert indices.shape == (3, 4)
    assert aux_loss.shape == (3, 4)

    joint_log_prob = binary_mapper.log_prob(logits, indices = indices)
    assert joint_log_prob.shape == (3, 4)

    joint_log_prob_one_hot = binary_mapper.log_prob(logits, one_hot = sparse_one_hot)
    assert torch.allclose(joint_log_prob, joint_log_prob_one_hot)

    binary_mapper.eval()
    sparse_one_hot1, _ = binary_mapper(logits, deterministic = True)
    sparse_one_hot2, _ = binary_mapper(logits, deterministic = True)
    assert torch.allclose(sparse_one_hot1, sparse_one_hot2)
