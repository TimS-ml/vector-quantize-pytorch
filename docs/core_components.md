# Core Components

Per-class reference for every quantizer and the shared building blocks. For the
big picture read [`architecture_overview.md`](./architecture_overview.md); for
the runtime data flow read [`model_inference_flow.md`](./model_inference_flow.md).

---

## 1. Shared building blocks (`vector_quantize_pytorch.py`)

These free functions are the toolkit reused across the codebase.

| Helper | What it does |
|--------|--------------|
| `straight_through(src, tgt)` | STE: `src + (tgt - src).detach()` → value `tgt`, gradient to `src`. |
| `efficient_rotation_trick_transform(u, q, e)` | Householder-style rotation of `e` mapping unit `u`→unit `q`, no full matrix; `u,q` detached. |
| `rotate_to(src, tgt)` | Rotation-trick gradient estimator ([2410.06424](https://arxiv.org/abs/2410.06424)): value `tgt`, obtained by rotating+rescaling `src` with rotation/scale detached. |
| `directional_reparam(src, tgt)` | DiVeQ estimator: `src + unit_dir(tgt-src).detach() * ‖tgt-src‖`. |
| `kmeans(...)` | k-means (euclidean or cosine) for codebook init from the first batch. |
| `ema_inplace`, `laplace_smoothing` | EMA accumulation and Laplace-smoothed normalization for the EMA codebook. |
| `gumbel_sample` | Argmax or Gumbel-stochastic code selection (temperature, top-k). |
| `orthogonal_loss_fn(t)` | Codebook orthogonal regularization ([2112.00384](https://arxiv.org/abs/2112.00384)). |
| `cdist(x, y)` | Numerically-stable squared-euclidean distance via `‖x‖²+‖y‖²-2x·y`. |

---

## 2. `Codebook` (internal) — the code table

The engine behind `VectorQuantize`. A single class handles **both** Euclidean and
cosine-similarity regimes via `use_cosine_sim`.

- **State / buffers:** `embed (h c d)` the codes; `cluster_size (h c)` EMA usage
  mass; `embed_avg (h c d)` EMA running vector-sum; `initted` (k-means deferred
  init flag). With `learnable_codebook`, `embed` becomes an `nn.Parameter`.
- **`forward(x)`** → `(quantize, embed_ind, distances)`:
  1. flatten to `(h, N, d)`; lazily k-means-init on the first batch;
  2. compute distance `(h N c)` — cosine: `einsum('h n d, h c d -> h n c')`;
     euclidean: `-cdist`;
  3. select via `gumbel_sample` → `embed_ind`, one-hot;
  4. quantize: training uses one-hot `@ embed` (keeps a grad path); inference uses `gather`;
  5. if training: accumulate EMA stats, apply EMA to `embed`, expire dead codes.
- **EMA math:** `embed = embed_avg / laplace_smoothing(cluster_size)`.
- **Dead-code expiry:** entries with `cluster_size < threshold_ema_dead_code` are
  re-seeded from the current batch — the main defense against codebook collapse.

---

## 3. `VectorQuantize` — the user-facing core

The canonical VQ-VAE bottleneck ([1711.00937](https://arxiv.org/abs/1711.00937))
wrapping `Codebook` with projection, multi-head, layout handling, gradient
estimators, and auxiliary losses.

**Key args**

| Arg | Effect |
|-----|--------|
| `dim`, `codebook_size` | model dim and number of codes `c`. |
| `codebook_dim` | code space dim; if `≠ dim`, inserts `project_in`/`project_out` (low-dim codebook). |
| `heads`, `separate_codebook_per_head` | multi-head; separate → one codebook per head, shared → heads folded into batch. |
| `decay` | EMA decay (→1 = slower codebook). |
| `commitment_weight` | weight of the commitment loss `‖sg[code] - x‖²` style term. |
| `use_cosine_sim` | cosine codebook (unit-sphere) instead of euclidean. |
| `kmeans_init`, `kmeans_iters` | seed codebook from the first batch. |
| `threshold_ema_dead_code` | dead-code expiry threshold (0 disables). |
| `orthogonal_reg_weight` | codebook orthogonal regularization. |
| `codebook_diversity_loss_weight` | negative-entropy of mean code usage (spread usage). |
| `rotation_trick` / `straight_through` / DiVeQ | gradient estimator (rotation trick is default for `dim>1`). |
| `learnable_codebook`, `in_place_codebook_optimizer` | gradient-trained codebook + optional inner optimizer step. |
| `stochastic_sample_codes`, `sample_codebook_temp` | Gumbel stochastic selection. |
| `channel_last`, `accept_image_fmap`, `accept_3d_fmap` | input layout. |

**Returns** `(quantize, embed_ind, loss)`, or with `return_loss_breakdown=True`
also a `LossBreakdown(commitment, codebook_diversity, orthogonal_reg, inplace_optimize)`.
`embed_ind` is `-1` at masked positions.

---

## 4. `ResidualVQ` / `GroupedResidualVQ` (`residual_vq.py`)

**`ResidualVQ`** — stack of `num_quantizers` independent `VectorQuantize` layers;
each quantizes the residual left by the sum of the previous layers (RVQ /
SoundStream, [2107.03312](https://arxiv.org/abs/2107.03312)). Projections are
hoisted to the RVQ level; inner VQs carry none.

Core loop per layer `i`:
```
quantized, idx, loss = layer_i(residual)
residual      = residual - frac_gradient(quantized, quant_grad_frac)   # detach-controlled
quantized_out = quantized_out + quantized
```
Notable args: `shared_codebook` (all layers share layer-0's codebook; EMA/expiry
deferred to end of forward), `quantize_dropout` (+`cutoff_index`, `multiple_of`)
for variable-bitrate training, `implicit_neural_codebook` (QINCo
[2401.14732](https://arxiv.org/abs/2401.14732): per-layer codebooks produced by
MLPs conditioned on the running quantized output), and `beam_size` for beam
search over code sequences.

Reconstruction: `get_codes_from_indices(indices (b,n,q)) → (q,b,n,d)` (fast
batched gather, or layer-by-layer when QINCo/non-uniform); `get_output_from_indices`
sums over `q` then `project_out`.

**`GroupedResidualVQ`** — split feature dim into `g` chunks, one independent
`ResidualVQ` per chunk in parallel (shared synced dropout depth across groups).

---

## 5. `FSQ` (`finite_scalar_quantization.py`)

Finite Scalar Quantization ([2309.15505](https://arxiv.org/abs/2309.15505)):
**parameter-free**. Each latent channel is bounded (`tanh`-based `bound()`) then
rounded (`round_ste`) to one of `L_i` fixed levels. The implicit codebook is the
Cartesian product of per-dim levels → `codebook_size = prod(levels)`. No learned
codebook, no EMA, no commitment/entropy loss — just STE through rounding.

- Key args: `levels` (list of `L_i`, defines `codebook_dim = len(levels)`), `dim`
  (projections added if `dim ≠ len(levels)*num_codebooks`), `num_codebooks`,
  `keep_num_codebooks_dim`.
- `codes ↔ indices` via **mixed-radix**: `basis = cumprod([1, L_0, L_1, …])`,
  `index = Σ digit_i · basis_i`.
- No losses.

---

## 6. `LFQ` (`lookup_free_quantization.py`)

Lookup-Free Quantization (MagViT2, [2310.05737](https://arxiv.org/abs/2310.05737)):
quantizes each dim to a single sign bit, so the codebook is *all* sign patterns
and an index is the sign bit-string read as binary → `codebook_size = 2 ** dim`.
No nearest-neighbour search.

- `q = sign(x) * codebook_scale`; STE in training. Index via powers of two:
  `index = Σ (q>0)_i · 2^i`.
- **Losses** (the substitute for codebook learning):
  - **entropy loss** — minimize per-sample entropy (confident codes) minus
    `diversity_gamma ·` batch entropy (uniform usage);
  - **commitment loss** — pull encoder output to its detached code.
- Key args: `dim`/`codebook_size` (power of 2), `entropy_loss_weight`,
  `commitment_loss_weight`, `diversity_gamma`, `frac_per_sample_entropy`
  (subsample tokens to save memory). Distance uses only `-2⟨x, code⟩` (drops
  constant norms — same argmax/softmax ranking).

---

## 7. `ResidualFSQ` / `ResidualLFQ` (+ Grouped) (`residual_fsq.py`, `residual_lfq.py`)

Residual stacking of the parameter-free quantizers. Since FSQ/LFQ have **no
learned codebook**, "residual" works by *scaling*:

- **ResidualFSQ**: a precomputed geometric `scales` buffer (`levels ** -i`) is
  applied **externally** — `quantized = layer(residual / scale) * scale` — so each
  deeper layer sees a finer grid. Reconstruction multiplies codes by `scales`.
- **ResidualLFQ**: the scale `2**-i` is **baked into each LFQ layer's**
  `codebook_scale` (hypercube radius), so forward quantizes the raw residual and
  reconstruction needs **no** re-scaling. (Easy to confuse with FSQ — the scale
  lives in a different place.)

Both run the residual loop under `autocast(enabled=False)` (fp32 quantization),
support `quantize_dropout`, sync the dropout depth across DDP ranks, and stack
indices on a trailing `q` axis. Grouped variants split the feature dim into `g`
parallel stacks.

---

## 8. `SimVQ` / `ResidualSimVQ` (`sim_vq.py`, `residual_sim_vq.py`)

**`SimVQ`** ([2411.02038](https://arxiv.org/abs/2411.02038)) attacks
representation collapse. The codebook is an implicit, **frozen random basis**
passed through a **single learned linear transform** (`code_transform`). Because
only the shared transform is trainable, the optimizer moves *all* codes
coherently and cannot selectively kill individual codes → high utilization.

- forward: build `codebook = code_transform(frozen_codebook)`; `cdist`+`argmin`
  under `no_grad`; gather code; gradient bridge via rotation trick or STE;
  commit loss `mse(sg[x], q) + 0.25·mse(x, sg[q])`.
- Key args: `codebook_transform` (default bias-free Linear, may be MLP),
  `frozen_codebook_dim`, `rotation_trick`, `commitment_weight`,
  `input_to_quantize_commit_loss_weight` (default 0.25, important).

**`ResidualSimVQ`** stacks `num_quantizers` SimVQ stages over the residual (same
RVQ pattern, `heads` must be 1), with optional structured `quantize_dropout`.

---

## 9. `LatentQuantize` (`latent_quantization.py`)

Disentanglement via Latent Quantization
([2305.18378](https://arxiv.org/abs/2305.18378)). A **scalar** quantizer: each
latent coordinate is snapped to its nearest value on a *learnable 1-D grid*
(`values_per_latent[i]`, length `levels[i]`, centered on 0). Implicit codebook =
Cartesian product of grids (`prod(levels)`); `codes ↔ index` via mixed-radix
`_basis`. The factorized scalar grid is an inductive bias for axis-aligned
disentanglement.

- STE through the snap; grids are `nn.Parameter`s when `optimize_values=True`.
- **Losses** (vs the original input): `commitment = mse(sg[z], out)` and
  `quantization = mse(sg[out], z)`, weighted by `commitment_loss_weight` (0.1) and
  `quantization_loss_weight` (0.1).

---

## 10. `BinaryMapper` (`binary_mapper.py`)

From the **Free Transformer** ([2510.17558](https://arxiv.org/abs/2510.17558)).
Represents each latent as `bits` *independent Bernoulli bits* (one logit per bit)
instead of one softmax over `2**bits` codes. The index is the bit-vector read as
a binary integer.

- forward: `prob = sigmoid(logits/temperature)` → sample bits (Bernoulli, or
  `>0.5` when `deterministic_on_eval`) → fold to index → one-hot. STE grafts a
  soft factorized distribution onto the hard one-hot.
- **Aux KL loss** = `relu(bits·NAT − binary_entropy − kl_loss_threshold)`
  (anti-collapse). Trainable via STE; the caller must add the aux loss.

---

## 11. `HierarchicalVQ` (`hierarchical_vq.py`) — new in 1.29.x

Multi-scale **residual VQ over an image feature map** with one *shared* codebook
(VAR-style coarse-to-fine tokenizer). The residual is across **spatial scales**,
not stacked codebooks at fixed resolution.

- forward `(b, d, H, W)`: for each scale `s` in ascending `scales`:
  1. `adaptive_avg_pool2d → (b, d, s, s)`;
  2. shared `VectorQuantize` → `quantized`, `scale_indices (b,s,s)`, `commit_loss`;
  3. bilinear `_upsample_to_full → (b, d, H, W)` + optional conv refinement `phi`;
  4. `reconstruction += q`, `residual -= q`.
- Returns `(reconstruction, tuple(index_maps per scale), mean_commit_loss)`.
- `phi` (`_Phi2D`: `(1-r)·x + r·conv3x3(x)`) smooths upsampling artifacts;
  `share_quant_resi` controls how many phis are shared across scales.
- Reconstruct from indices with `get_output_from_indices(tuple_of_index_maps)`.

---

## 12. `RandomProjectionQuantizer` (`random_projection_quantizer.py`)

BEST-RQ ([2202.01855](https://arxiv.org/abs/2202.01855)): produces discrete
pseudo-labels for self-supervised pretraining. **Everything is frozen/random** —
nothing is learned.

- forward: affine-free `LayerNorm` → fixed random projection
  (`einsum('b n d, h d e -> b n h e')`) → inner cosine-sim `VectorQuantize`
  forced to `eval()` every call (freezes codebook) → indices `(b, n, h)`.
- `num_codebooks` gives independent heads (each its own projection + codebook).
- Not trainable; no losses (returns CE loss only when scoring given indices).

---

## 13. `Sequential` (`utils.py`)

A `Sequential`-style container that must hold **exactly one** quantizer (asserted
against `QUANTIZE_KLASSES`). Plain modules are `tensor → tensor`; the quantizer is
`tensor → (quantized, *rest)`. It threads `quantized` forward and returns
`(x, *rest)`, letting you write `enc → quantizer → dec` in one module while still
surfacing the indices/loss.

---

## Summary table

| Module | Codebook | Learned? | Update | Gradient | Losses |
|--------|----------|----------|--------|----------|--------|
| `VectorQuantize` | explicit table | yes | EMA or grad | rotation/STE/DiVeQ | commitment, orthogonal, diversity |
| `ResidualVQ` | `q` explicit tables | yes | EMA or grad | per-layer | sum of per-layer |
| `FSQ` | implicit lattice | no | — | STE | none |
| `LFQ` | implicit `2^d` | no | — | STE | entropy + commitment |
| `LatentQuantize` | learnable grids | partly | grad | STE | commitment + quantization |
| `SimVQ` | frozen basis + linear | transform only | grad | rotation/STE | commitment |
| `BinaryMapper` | Bernoulli bits | yes (logits) | grad | STE | KL anti-collapse |
| `HierarchicalVQ` | shared explicit | yes | EMA | (inner VQ) | commitment (mean) |
| `RandomProjectionQuantizer` | frozen random | no | — | none | none |
