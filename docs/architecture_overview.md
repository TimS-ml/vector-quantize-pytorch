# Architecture Overview

`vector-quantize-pytorch` is a collection of **discrete bottleneck** layers for
PyTorch. Every quantizer takes a continuous tensor from an encoder, maps each
vector to a discrete code, and returns the de-quantized tensor (so a decoder can
keep training end-to-end), the integer indices, and any auxiliary loss needed to
train the bottleneck.

This document gives the big picture: the common contract every module obeys, the
design axes that distinguish the variants, and a map of the source files.

> Version documented: **1.29.1** (merged from upstream `lucidrains/vector-quantize-pytorch`).

---

## 1. The common contract

Almost every public module is an `nn.Module` whose `forward` follows the same
shape and return convention:

```
quantized, indices, loss = quantizer(x)
```

- `x` — encoder output. Layout is configurable: sequence `(b, n, d)` (default),
  image feature map `(b, c, h, w)` via `accept_image_fmap`/`channel_first`,
  video `(b, c, t, h, w)`, or a single token `(b, d)`.
- `quantized` — same shape/layout as `x`, but each vector replaced by (a
  differentiable surrogate of) its code. This is what the decoder consumes.
- `indices` — integer code id(s) per position. Shape gains a trailing axis for
  multi-codebook / multi-quantizer variants (`...,  q` or `..., h`).
- `loss` — scalar auxiliary loss to add to the reconstruction loss (commitment,
  entropy, etc.). `0.` outside training for most modules.

Shape notation (einops) used throughout the code and these docs:

| symbol | meaning |
|--------|---------|
| `b` | batch |
| `n` | sequence length / flattened spatial positions |
| `d` | (codebook) feature dim |
| `c` | codebook size (number of codes) |
| `h` | heads / number of parallel codebooks |
| `q` | number of residual quantizers (depth) |
| `g` | number of groups (width) |

---

## 2. The three core questions that separate the variants

Every quantizer in this repo is a point in a small design space. Understanding
these axes makes the whole library legible.

### Axis A — Where do the codes come from?

| Strategy | Modules | Notes |
|----------|---------|-------|
| **Explicit learned table** | `VectorQuantize`, `ResidualVQ`, `HierarchicalVQ` | A real `codebook_size x d` table; needs nearest-neighbour search + anti-collapse machinery. |
| **Implicit, transformed basis** | `SimVQ` | A *frozen random* table passed through a *learned linear map*; optimizing the map moves all codes coherently → no collapse. |
| **Implicit, parameter-free lattice** | `FSQ`, `LFQ`, `LatentQuantize` | The "codebook" is the Cartesian product of per-dimension levels; nothing (or only a tiny per-dim grid) is learned. No nearest-neighbour search. |
| **Frozen random** | `RandomProjectionQuantizer` | Random projection + random codebook, never trained (BEST-RQ pseudo-labels). |
| **Factorized Bernoulli bits** | `BinaryMapper` | Each code = a vector of independent bits; index = bits read as binary. |

### Axis B — How is the code table updated?

- **EMA** (exponential moving average of usage + sums, with Laplace smoothing):
  the original VQ-VAE recipe — `VectorQuantize` default.
- **Gradient** (`learnable_codebook=True`, or an inner `in_place_codebook_optimizer`):
  the table is a normal `nn.Parameter`.
- **None / frozen**: parameter-free quantizers (FSQ/LFQ) and BEST-RQ.

### Axis C — How do gradients cross the non-differentiable `argmin`?

Implemented in `vector_quantize_pytorch.py` and reused widely:

- **Straight-through estimator (STE)** — `src + (tgt - src).detach()`. Forward =
  code, backward = identity to the encoder.
- **Rotation trick** ([2410.06424](https://arxiv.org/abs/2410.06424)) — return a
  vector equal to the code, obtained by *rotating + rescaling* the encoder
  output, with the rotation detached. Lower-bias than STE; the default for
  `VectorQuantize` when `dim > 1`.
- **Directional reparameterization / DiVeQ** — reconstruct the code along a
  (noised, detached) unit direction scaled by the error magnitude.

---

## 3. Composition: depth, width, and scale

The base quantizers are combined by three orthogonal wrappers:

- **Residual (depth)** — `Residual*` modules stack `q` quantizers; each one
  quantizes the *residual* left by the sum of the previous ones (SoundStream
  RVQ, [2107.03312](https://arxiv.org/abs/2107.03312)). Gives coarse-to-fine
  codes and variable bitrate via `quantize_dropout`.
- **Grouped (width)** — `GroupedResidual*` split the feature dim into `g` chunks
  and run an independent residual stack on each in parallel.
- **Hierarchical (spatial scale)** — `HierarchicalVQ` is residual *across image
  resolutions*: quantize a downsampled map, upsample, subtract, repeat
  (VAR-style coarse-to-fine tokenizer).

```mermaid
graph TD
    subgraph Base["Base quantizers (one code per position)"]
        VQ[VectorQuantize]
        FSQ[FSQ]
        LFQ[LFQ]
        SVQ[SimVQ]
        LQ[LatentQuantize]
    end
    subgraph Compose["Composition wrappers"]
        RVQ[ResidualVQ / Grouped]
        RFSQ[ResidualFSQ / Grouped]
        RLFQ[ResidualLFQ / Grouped]
        RSVQ[ResidualSimVQ]
        HVQ[HierarchicalVQ]
    end
    VQ -->|stack over residual| RVQ
    FSQ -->|stack over residual| RFSQ
    LFQ -->|stack over residual| RLFQ
    SVQ -->|stack over residual| RSVQ
    VQ  -->|stack over scales| HVQ
    RPQ[RandomProjectionQuantizer] -.uses internally.-> VQ
```

---

## 4. Class / dependency map

```mermaid
graph LR
    Codebook["Codebook<br/>(Euclidean / Cosine)"] --> VectorQuantize
    VectorQuantize --> ResidualVQ
    ResidualVQ --> GroupedResidualVQ
    VectorQuantize --> HierarchicalVQ
    VectorQuantize --> RandomProjectionQuantizer

    FSQ --> ResidualFSQ --> GroupedResidualFSQ
    LFQ --> ResidualLFQ --> GroupedResidualLFQ
    SimVQ --> ResidualSimVQ

    LatentQuantize
    BinaryMapper

    classDef core fill:#e8f0ff,stroke:#3b6;
    class VectorQuantize,Codebook core;
```

`utils.Sequential` is a thin wrapper that lets you drop exactly one quantizer
into a `Sequential`-style stack and routes its `(quantized, *rest)` tuple.

---

## 5. File map

| File | Public classes | Paper |
|------|----------------|-------|
| `vector_quantize_pytorch.py` | `VectorQuantize` (+ internal `Codebook`, STE / rotation-trick / DiVeQ, EMA, k-means, dead-code expiry, orthogonal reg) | VQ-VAE [1711.00937](https://arxiv.org/abs/1711.00937) |
| `residual_vq.py` | `ResidualVQ`, `GroupedResidualVQ` | RVQ / SoundStream [2107.03312](https://arxiv.org/abs/2107.03312); QINCo [2401.14732](https://arxiv.org/abs/2401.14732) |
| `finite_scalar_quantization.py` | `FSQ` | FSQ [2309.15505](https://arxiv.org/abs/2309.15505) |
| `lookup_free_quantization.py` | `LFQ` | MagViT2 / LFQ [2310.05737](https://arxiv.org/abs/2310.05737) |
| `residual_fsq.py` | `ResidualFSQ`, `GroupedResidualFSQ` | RVQ + FSQ |
| `residual_lfq.py` | `ResidualLFQ`, `GroupedResidualLFQ` | RVQ + LFQ |
| `latent_quantization.py` | `LatentQuantize` | Disentanglement via Latent Quantization [2305.18378](https://arxiv.org/abs/2305.18378) |
| `sim_vq.py` | `SimVQ` | SimVQ [2411.02038](https://arxiv.org/abs/2411.02038) |
| `residual_sim_vq.py` | `ResidualSimVQ` | RVQ + SimVQ |
| `binary_mapper.py` | `BinaryMapper` | Free Transformer [2510.17558](https://arxiv.org/abs/2510.17558) |
| `hierarchical_vq.py` | `HierarchicalVQ` | multi-scale residual VQ (VAR-style) |
| `random_projection_quantizer.py` | `RandomProjectionQuantizer` | BEST-RQ [2202.01855](https://arxiv.org/abs/2202.01855) |
| `utils.py` | `Sequential` | — |

See [`core_components.md`](./core_components.md) for a per-class breakdown and
[`model_inference_flow.md`](./model_inference_flow.md) for the data-flow diagrams.
