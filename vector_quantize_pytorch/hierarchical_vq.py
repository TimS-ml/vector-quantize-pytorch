"""HierarchicalVQ — multi-scale / multi-resolution residual vector quantization.

Idea (a residual, coarse-to-fine quantizer over spatial *scales*, in the spirit of
multi-resolution / VAR-style tokenizers): a single shared :class:`VectorQuantize`
codebook is applied at a sequence of increasing spatial resolutions
``scales = (s0 < s1 < ... < sK)``. At each scale the current residual feature map
is downsampled to ``scale x scale``, quantized, upsampled back to the full
resolution (with an optional learned convolutional refinement ``phi``), added to a
running reconstruction, and subtracted from the residual. Coarse scales capture
global structure; finer scales add detail. The total commitment loss is the mean
across scales, and each scale yields its own index map.

This differs from plain ResidualVQ: residuals are taken across *spatial scales*
(downsample/upsample) rather than across stacked codebooks at a fixed resolution.
Operates on image feature maps ``(batch, channels=dim, height, width)`` and
requires ``accept_image_fmap = True``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize


def exists(v):
    return v is not None


# ===================================
# _Phi2D (per-scale residual refinement)
# ===================================

class _Phi2D(nn.Module):
    """Optional learned 3x3-conv refinement applied to an upsampled quantized map.

    Acts as a residual-mixing block: blends the input with a convolved version,
    ``(1 - r) * x + r * conv(x)``, where ``r = resi_ratio`` controls how much
    refinement is applied. ``r ~ 0`` is an identity passthrough (no-op),
    smoothing the blocky artifacts introduced by upsampling low-resolution
    quantized codes. Shapes are preserved: ``(b, dim, h, w) -> (b, dim, h, w)``.
    """

    def __init__(self, dim: int, resi_ratio: float):
        super().__init__()
        self.resi_ratio = float(abs(resi_ratio))
        self.conv = nn.Conv2d(dim, dim, 3, padding = 1)

    def forward(self, x):
        # near-zero ratio -> skip the conv entirely (pure identity)
        if self.resi_ratio <= 1e-8:
            return x
        # convex blend of identity and convolutional refinement
        return (1. - self.resi_ratio) * x + self.resi_ratio * self.conv(x)


# ===================================
# HierarchicalVQ
# ===================================

class HierarchicalVQ(nn.Module):
    """Coarse-to-fine residual VQ across multiple spatial resolutions.

    Purpose: tokenize an image feature map into several index maps at increasing
    resolutions using one shared codebook, reconstructing the map as a sum of
    upsampled per-scale quantizations (a residual / multi-resolution scheme).

    Idea: process ``scales`` from coarse to fine. At each scale, downsample the
    running residual to ``scale x scale``, quantize it, upsample (+ optional phi
    refinement) back to full size, accumulate into the reconstruction, and remove
    it from the residual so the next finer scale only encodes what is left.

    Key __init__ args:
        dim: channel count of the image feature map.
        codebook_size: shared codebook size (one VQ reused across all scales).
        scales: strictly increasing positive ints; each is a square spatial side
            length. Must be sorted ascending (asserted).
        decay / commitment_weight / kmeans_* / threshold_ema_dead_code /
            stochastic_sample_codes / sample_codebook_temp / orthogonal_reg_*:
            forwarded straight to the inner :class:`VectorQuantize`.
        quant_resi: residual ratio for the ``_Phi2D`` refinement blocks.
        share_quant_resi: how phi blocks are shared across scales —
            ``1`` -> a single shared phi for every scale; ``<= 0`` -> one phi per
            scale; otherwise -> ``min(len(scales), share_quant_resi)`` phis,
            mapped to scales by position.
        accept_image_fmap: must be True; this module only handles ``(b,d,h,w)``.

    Input/Output shapes: input ``x`` is ``(b, dim, height, width)``. forward
    returns ``(reconstruction (b,dim,h,w), tuple_of_index_maps, mean_commit_loss)``
    where each index map has shape ``(b, scale, scale)``.

    Trainable: yes — the inner VQ codebook learns (EMA + commitment loss) and the
    phi conv blocks are learnable.
    """

    def __init__(
        self,
        *,
        dim: int,
        codebook_size: int,
        scales: Sequence[int],
        decay: float = 0.99,
        commitment_weight: float = 1.,
        rotation_trick: bool = False,
        kmeans_init: bool = True,
        kmeans_iters: int = 10,
        threshold_ema_dead_code: int = 2,
        stochastic_sample_codes: bool = False,
        sample_codebook_temp: float = 0.1,
        orthogonal_reg_weight: float = 0.,
        orthogonal_reg_max_codes: int = 128,
        orthogonal_reg_active_codes_only: bool = False,
        quant_resi: float = 0.5,
        share_quant_resi: int = 1,
        accept_image_fmap: bool = False
    ):
        super().__init__()
        assert accept_image_fmap, 'HierarchicalVQ currently expects accept_image_fmap = True'

        # scales must be strictly increasing positive ints (coarse -> fine order)
        scales = [int(scale) for scale in scales]
        assert len(scales) > 0
        assert scales == sorted(scales)
        assert all(scale > 0 for scale in scales)

        self.dim = dim
        self.scales = tuple(scales)
        self.accept_image_fmap = True

        # ONE shared codebook reused at every scale (key to the residual scheme)
        self.vq = VectorQuantize(
            dim = dim,
            codebook_size = codebook_size,
            decay = decay,
            commitment_weight = commitment_weight,
            rotation_trick = rotation_trick,
            kmeans_init = kmeans_init,
            kmeans_iters = kmeans_iters,
            threshold_ema_dead_code = threshold_ema_dead_code,
            stochastic_sample_codes = stochastic_sample_codes,
            sample_codebook_temp = sample_codebook_temp,
            orthogonal_reg_weight = orthogonal_reg_weight,
            orthogonal_reg_max_codes = orthogonal_reg_max_codes,
            orthogonal_reg_active_codes_only = orthogonal_reg_active_codes_only,
            accept_image_fmap = True
        )

        # phi-sharing policy across scales:
        if share_quant_resi == 1:
            # one shared refinement block reused for all scales
            self.phi_shared = _Phi2D(dim, quant_resi)
            self.phi_levels = None
        else:
            # <=0 => one phi per scale; otherwise a fixed pool of phis spread
            # across scales by position (see _choose_phi)
            num_phi_levels = len(self.scales) if share_quant_resi <= 0 else min(len(self.scales), int(share_quant_resi))
            self.phi_shared = None
            self.phi_levels = nn.ModuleList([_Phi2D(dim, quant_resi) for _ in range(num_phi_levels)])

    def _choose_phi(self, scale_index: int):
        """Select the refinement block for a given scale index.

        - shared mode: always return the single ``phi_shared``.
        - one-per-scale: direct index ``phi_levels[scale_index]``.
        - pooled (fewer phis than scales): map the scale's normalized position in
          ``[0, 1]`` onto the phi pool, rounding to the nearest phi (clamped).
        """
        if exists(self.phi_shared):
            return self.phi_shared

        assert exists(self.phi_levels)

        # one phi per scale -> direct lookup
        if len(self.phi_levels) == len(self.scales):
            return self.phi_levels[scale_index]

        if len(self.scales) == 1:
            return self.phi_levels[0]

        # fewer phis than scales: spread by normalized position then round
        position = scale_index / float(len(self.scales) - 1)
        phi_index = round(position * (len(self.phi_levels) - 1))
        phi_index = max(0, min(len(self.phi_levels) - 1, phi_index))
        return self.phi_levels[phi_index]

    def _upsample_to_full(self, q, full_hw, scale_index: int):
        """Bring a low-res quantized map back to full resolution, then refine.

        Bilinearly interpolates ``q`` from ``(scale, scale)`` up to ``full_hw``
        (skips if already full size), then applies the scale's phi refinement.
        Input/output: ``(b, dim, scale, scale) -> (b, dim, H, W)``.
        """
        if q.shape[-2:] != full_hw:
            q = F.interpolate(q, size = full_hw, mode = 'bilinear', align_corners = False)

        phi = self._choose_phi(scale_index)
        if exists(phi):
            q = phi(q)

        return q

    def forward(
        self,
        x,
        indices = None,
        sample_codebook_temp = None,
        **kwargs
    ):
        """Coarse-to-fine residual quantization over the configured scales.

        Step-by-step (b=batch, d=dim=channels, H/W=full resolution, s=scale):
        1. validate ``x`` is ``(b, d, H, W)`` and ``d == self.dim``.
        2. init ``residual = x`` and ``reconstruction = 0`` (same shape).
        3. for each scale ``s`` (coarse -> fine):
           a. downsample residual: ``adaptive_avg_pool2d -> (b, d, s, s)``.
           b. quantize with the shared VQ -> ``quantized (b,d,s,s)``,
              ``scale_indices (b, s, s)``, ``commit_loss``.
           c. upsample + phi-refine back to ``(b, d, H, W)``.
           d. ``reconstruction += quantized``; ``residual -= quantized`` so the
              next finer scale only encodes the leftover detail.
           e. stash this scale's index map and commitment loss.
        4. return ``(reconstruction, tuple(index_maps), mean_commit_loss)`` where
           the loss is averaged over scales.

        Note: the indices-reconstruction path is not handled here (asserted None);
        use :meth:`get_output_from_indices` for that.
        """
        assert indices is None, 'reconstruction-from-indices path not implemented in forward'
        del kwargs

        assert x.ndim == 4, 'expected image fmap of shape (batch, channels, height, width)'
        batch, dim, height, width = x.shape
        assert dim == self.dim

        # running residual to encode and running sum-of-scales reconstruction
        residual = x
        reconstruction = torch.zeros_like(x)
        all_indices = []
        all_commit_losses = []

        for scale_index, scale in enumerate(self.scales):
            # downsample current residual to this scale's resolution (s x s)
            residual_down = F.adaptive_avg_pool2d(residual, output_size = (scale, scale))

            # allow per-call override of the codebook sampling temperature
            vq_kwargs = {}
            if exists(sample_codebook_temp):
                vq_kwargs.update(sample_codebook_temp = sample_codebook_temp)

            # quantize the downsampled residual with the shared codebook
            quantized, scale_indices, commit_loss = self.vq(residual_down, **vq_kwargs)
            # upsample back to full resolution (+ phi refinement) before accumulating
            quantized = self._upsample_to_full(quantized, (height, width), scale_index)

            # accumulate into reconstruction and peel off from the residual
            reconstruction = reconstruction + quantized
            residual = residual - quantized

            all_indices.append(scale_indices)
            all_commit_losses.append(commit_loss)

        # single scalar loss = mean commitment loss across all scales
        mean_commit_loss = torch.stack(all_commit_losses).mean()
        return reconstruction, tuple(all_indices), mean_commit_loss

    def get_output_from_indices(self, indices):
        """Reconstruct the full-resolution map from per-scale index maps.

        Inverse of forward's encoding: for each scale, look up the shared
        codebook by its index map, upsample + refine to full resolution, and sum
        across scales. Expects ``indices`` as a tuple/list of length
        ``len(scales)`` whose first entry is ``(b, h, w)``; full resolution is
        taken as ``(scales[-1], scales[-1])``. Returns ``(b, dim, H, W)``.
        """
        assert isinstance(indices, (tuple, list))
        assert len(indices) == len(self.scales)

        first = indices[0]
        assert first.ndim == 3
        batch, height, width = first.shape
        # target reconstruction resolution = the finest scale
        full_hw = (self.scales[-1], self.scales[-1])
        if (height, width) != full_hw:
            full_hw = (self.scales[-1], self.scales[-1])

        reconstructed = None

        for scale_index, scale_indices in enumerate(indices):
            # index map -> quantized codes via the shared codebook
            q = self.vq.get_output_from_indices(scale_indices)
            q = self._upsample_to_full(q, full_hw, scale_index)
            # accumulate scales into the final reconstruction
            reconstructed = q if reconstructed is None else reconstructed + q

        return reconstructed
