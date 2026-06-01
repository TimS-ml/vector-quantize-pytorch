# Model & Inference Flow

How data moves through the quantizers at runtime. Read alongside
[`core_components.md`](./core_components.md).

---

## 1. `VectorQuantize.forward` — the canonical path

The core module does a lot of layout bookkeeping around a small quantization
core. The full path (`vector_quantize_pytorch.py`, `VectorQuantize.forward`):

```mermaid
flowchart TD
    A["x (b n d) / (b c h w) / (b d)"] --> B[normalize layout<br/>lens→mask, single-token,<br/>image/3d→b n d, transpose]
    B --> C["project_in<br/>(b n d) → (b n codebook_dim)"]
    C --> D[split heads<br/>maybe_split_heads_from_input]
    D --> E[transform_input<br/>l2norm if cosine, else identity]
    E --> F["Codebook.forward"]

    subgraph CB["Codebook (inner)"]
        F --> F1["distance (h n c)<br/>cosine: einsum · / euclidean: -cdist"]
        F1 --> F2[gumbel_sample → embed_ind, one_hot]
        F2 --> F3["quantize<br/>train: one_hot @ embed / eval: gather"]
        F3 --> F4{training?}
        F4 -->|yes| F5[EMA update +<br/>expire dead codes]
        F4 -->|no| F6[skip]
    end

    F3 --> G{in-place codebook<br/>optimizer?}
    G -->|yes, train| G1[step on MSE quantize,x.detach<br/>re-quantize]
    G --> H[gradient estimator<br/>rotation_trick / DiVeQ / STE]
    H --> I[losses: commitment +<br/>codebook diversity + orthogonal]
    I --> J[merge heads → project_out]
    J --> K[restore layout + masking]
    K --> L["return (quantize, embed_ind, loss)"]
```

**Training vs inference**

- **Training** (`self.training`): EMA stats accumulate and dead codes are
  expired inside `Codebook`; the gradient estimator wires the encoder to the
  code; commitment / diversity / orthogonal losses are computed.
- **Inference**: quantization is a plain `gather`; no codebook updates; `loss`
  is `0.`. The straight-through bridge is skipped when the input does not require
  grad.

---

## 2. The straight-through bridge

The single line that makes the discrete bottleneck trainable:

```python
quantize = x + (quantize - x).detach()    # STE
```

Forward value is the code; backward gradient flows to `x` (the encoder output)
as identity. The **rotation trick** replaces this with `rotate_to(x, quantize)`:
the returned value still equals the code, but it is produced by rotating and
rescaling `x` (rotation/scale detached), so the encoder receives a less biased
gradient that respects the input→code direction change.

```mermaid
flowchart LR
    x[encoder out x] -->|forward identity| q
    q[code] -->|"value = code"| out[quantize]
    out -. "backward grad" .-> x
    note["STE: grad ≈ identity<br/>rotation trick: grad ≈ rotation-aware"]
```

---

## 3. Residual quantization loop (`Residual*`)

`ResidualVQ`, `ResidualFSQ`, `ResidualLFQ`, `ResidualSimVQ` all share this
coarse-to-fine loop; only the per-layer quantizer (and where the scale lives)
differs.

```mermaid
flowchart TD
    A["x → project_in"] --> B["residual = x<br/>quantized_out = 0"]
    B --> C{for layer i in 1..q}
    C -->|active| D["q_i, idx_i, loss_i = layer_i(residual)"]
    D --> E["quantized_out += q_i"]
    E --> F["residual -= q_i (detached / frac_gradient)"]
    F --> C
    C -->|dropped by quantize_dropout| G["idx_i = -1, loss_i = 0"]
    G --> C
    C -->|done| H["project_out(quantized_out)"]
    H --> I["stack indices → (b n q)<br/>stack losses → (q,)"]
    I --> J["return (quantized_out, all_indices, all_losses)"]
```

Per-family notes:

- **ResidualVQ** — each layer is a full `VectorQuantize` (real learned codebook,
  EMA). `quantize_dropout` randomly drops trailing layers for variable bitrate;
  the dropout depth is synced across DDP ranks. QINCo and beam search plug in
  here.
- **ResidualFSQ** — scale applied **externally**: `q_i = layer(residual/scale_i) * scale_i`.
- **ResidualLFQ** — scale **baked into the layer** (`codebook_scale = 2**-i`);
  raw residual is quantized, no external scaling.
- **Grouped\*** — the whole loop runs `g` times in parallel on feature-dim chunks.

---

## 4. Parameter-free scalar path (FSQ / LFQ)

No codebook, no nearest-neighbour search — just bounded rounding / sign.

```mermaid
flowchart TD
    subgraph FSQ
      A1["x → project_in → (b n c d)"] --> A2["bound(): tanh scale+shift"]
      A2 --> A3["round_ste → fixed levels"]
      A3 --> A4["codes_to_indices: mixed-radix Σ digit·basis"]
      A3 --> A5["project_out → (b n dim)"]
    end
    subgraph LFQ
      B1["x → project_in → (b n c d)"] --> B2["q = sign(x) · codebook_scale"]
      B2 --> B3["index = Σ (q>0)·2^i"]
      B2 --> B4["STE: x + (q-x).detach()"]
      B4 --> B5["entropy loss + commitment loss (train)"]
      B4 --> B6["project_out → (b n dim)"]
    end
```

The "codebook" is implicit: FSQ = product of per-dim levels, LFQ = `2^dim` sign
patterns. Gradients flow through `round_ste` / `sign` via STE.

---

## 5. Encode / decode by indices

For generation or analysis you often want to go between **indices** and
**vectors** without the encoder:

```mermaid
flowchart LR
    subgraph Encode["forward (encode)"]
        E1[x] --> E2[quantize] --> E3["indices"]
    end
    subgraph Decode["get_output_from_indices (decode)"]
        D1["indices (b n q)"] --> D2["get_codes_from_indices<br/>gather codes per layer → (q b n d)"]
        D2 --> D3["sum over q"]
        D3 --> D4["project_out → (b n dim)"]
    end
    E3 -.store / sample.-> D1
```

- `VectorQuantize.get_codes_from_indices` / `get_output_from_indices` gather from
  the learned codebook.
- `Residual*` versions reconstruct each layer's code (padding dropped layers with
  `-1` → zero) and sum. FSQ multiplies by `scales` on decode; LFQ does not.
- `FSQ.indices_to_codes` / `LFQ.indices_to_codes` invert the mixed-radix /
  powers-of-two packing analytically — no table lookup.

---

## 6. Layout handling cheat-sheet

All base quantizers accept several input layouts and restore them on output:

| Flag | Input | Internal |
|------|-------|----------|
| default (`channel_last`) | `(b, n, d)` | `(b, n, d)` |
| single token | `(b, d)` | `(b, 1, d)` |
| `accept_image_fmap` / `channel_first` | `(b, c, h, w)` | `(b, h·w, c)` |
| `accept_3d_fmap` | `(b, c, t, h, w)` | `(b, t·h·w, c)` |
| `mask` / `lens` | variable length | masked positions get index `-1` |

The flatten happens right after layout normalization and is reversed just before
returning, so the quantization core always sees a clean `(b, n, d)` (or
`(h, b·n, d)` with heads).
