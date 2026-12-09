# How Gemma 4 processes information, and where the eta compression intervenes

This note walks through the four diagrams in `assets/`. It explains the transformer architecture that Google designed for Gemma 4, step by step, and marks the exact places where Stage 1 and Stage 2 of the eta pipeline touch the weights. Everything that is not marked as touched is passed through unchanged.

---

## 1. The full forward pass

![Complete forward pass](../assets/01_full_forward.png)

A sequence of `input_ids` of shape `(B, T)` enters the model. The first thing that happens is unusual compared with most LLMs: the same token ids go through **two embedding tables at once**.

The first table, `embed_tokens`, is the ordinary 262 144 × 2 560 lookup that produces the initial residual stream `h₀`. A per-token scale factor equal to √2560 is applied so that the lm_head (which is tied with this table) sees a distribution of the right dynamic range at the end of the model.

The second table, `embed_tokens_per_layer`, is a wider 262 144 × 10 752 lookup. Its row for each token is sliced into 42 vectors of 256 floats, one per decoder layer. These are the Per-Layer Embeddings (PLE). They are **not** part of the residual stream; they are injected at the entry of each layer independently.

The residual stream `h₀` then runs through the 42 decoder layers. The first 24 of them are standard autoregressive decoders; the last 18 are pre-fill layers whose KV cache is shared with specific global layers, which is the main memory saving of Gemma 4 for long contexts. After the last layer, a final RMSNorm cleans up the activations and `lm_head` projects back to the 262 144-token vocabulary to produce the next-token logits.

The intervention zones on this diagram, for orientation: the two embedding tables are both compressed (`embed_tokens` by GPTQ, `embed_tokens_per_layer` by the QAT path of Stage 1); every linear inside the 42 layers is compressed by GPTQ; the final RMSNorm, `lm_head` (tied), and the handful of normalisation tensors stay in BF16.

---

## 2. Inside a single transformer block

![One Gemma4TextDecoderLayer](../assets/02_transformer_block.png)

Zoom on one of the 42 blocks. A Gemma 4 decoder layer is a pre-norm transformer block with three sublayers chained in sequence: self-attention, gated MLP, and PLE injection.

**Self-attention.** The residual stream goes through an RMSNorm and then branches into three projections. Gemma 4 uses grouped-query attention with an 8:1 ratio: there are **8 query heads** per **1 key-value head**, so `q_proj` goes from 2 560 to 8 × 256 while `k_proj` and `v_proj` each go from 2 560 to 1 × 256. On the 18 global layers the K and V matrices are tied in the weights, halving the KV storage on that side.

The query and key tensors are then rotated by **PROPE** — Partial Rotary Position Embedding — which applies the usual rotary transform only to the first `r × head_dim` channels of each head and leaves the remainder untouched. This halves the compute of the rotary without losing the positional information that matters in Gemma 4's regime.

The KV-share diamond decides whether this layer uses its own KV cache (the 24 decode-only layers) or aliases the cache of a global layer (the 18 pre-fill layers). Either way, the scaled dot-product attention computes `softmax(QKᵀ/√d)·V` and `o_proj` projects back to the hidden size. A residual add closes the sublayer.

**Gated MLP.** The second sublayer is a SwiGLU feed-forward. Two parallel projections take the residual from 2 560 up to 10 240: `gate_proj` whose output is passed through SiLU, and `up_proj` whose output is multiplied element-wise with the gate. The result is then projected back down to 2 560 by `down_proj`, and a second residual add closes the sublayer.

**PLE injection.** The PLE slice of this layer, a vector of 256 floats sitting in the PLE buffer prepared at the embedding step, goes through `per_layer_input_gate` which projects it to 2 560 and adds it to the residual. This is the Gemma 4 mechanism for pushing per-layer, per-token information into the stream without inflating the width of the embedding table shared with `lm_head`.

Every red block (attention), every green block (MLP) and both yellow PLE blocks carry parameters, and all of them are touched by the eta compression. Everything else — the RMSNorms, the PROPE transform, the softmax, the residual adds — is kept in BF16.

---

## 3. The compression zones, mapped onto the architecture

![Where the intervention happens](../assets/03_compression_zones.png)

This is the central diagram for understanding the intervention. The legend at the top names four zones; every box in the rest of the figure is coloured accordingly.

The **Stage 2 — GPTQ W4A16** zone (dark blue) holds everything that Stage 2 touches at post-training: `embed_tokens`, and the seven linears inside every decoder layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). GPTQ reads a calibration batch of activations, solves a small least-squares problem per column, and replaces each weight with its best INT4 approximation on a symmetric grid with 128-element groups. The algorithm proceeds block by block from the input to the output of the decoder.

The **Stage 1 — QAT distillation** zone (purple) holds the PLE path: `embed_tokens_per_layer`, `per_layer_input_gate` and `per_layer_projection`. These tensors were pre-aligned to the INT4 grid during Stage 1 through a straight-through estimator, under the KL distillation loss against the frozen teacher. By the time Stage 2 sees them, they already lie almost exactly on the INT4 lattice, so GPTQ's reconstruction error on the PLE path is below the noise floor.

The **Preserved BF16 — normalisations and tied head** zone (grey) covers everything whose per-parameter contribution to the final loss is so large that quantising it would spend most of the budget on one tensor: the 2 × 42 + 1 = 85 RMSNorm scale vectors, and `lm_head` (which is tied with `embed_tokens` and inherits whatever is done to it).

The **Preserved BF16 — towers not touched** zone (orange) covers the two multimodal towers in full: the sixteen-block vision encoder, the twelve-layer Conformer audio encoder, and the multi-modal projector that bridges them to the language model. The towers use custom Linear subclasses that do not expose a `.weight` attribute at the top level of the wrapping module, and vLLM 0.23's `ReplicatedLinear` wrapper cannot find it. Three variants of the checkpoint were produced to pin this down exactly: `lambda` (both towers quantised, crashes on audio), `mu` (audio preserved, crashes on vision), `eta` (both towers preserved, runs). The stack traces are in `debugging_journey.md`.

---

## 4. One block, before and after

![Before vs after on a single decoder block](../assets/04_before_after.png)

Side-by-side view of a single decoder block before and after the eta compression. The two subgraphs are the same structurally — same shapes, same connections, same residual paths. What changes is the colour and the physical storage of the ten tensors that carry the parameters.

Before the pipeline, every tensor in the block is BF16: two bytes per float, roughly 95 MB per layer when you add the two embedding projections, the four attention projections, the three MLP projections and the PLE gate. Multiplied by 42 layers, this is where the bulk of the base model's 16 GB BF16 footprint comes from.

After the pipeline, the ten linears are **INT4 packed** with per-column BF16 scales at 128-element groups. The RMSNorms are kept in BF16 and marked as preserved in orange. The per-layer footprint drops to roughly 24 MB — about four times smaller — and the total disk size of the checkpoint falls from ~16 GB to the 11 GB measured on the final artefact (the gap from the strict 4× is accounted for by the preserved towers, the RMSNorms, the lm_head and a small amount of metadata in `compressed-tensors` format).

A few things worth noting at this level:

- **The forward graph does not change.** The compressed block consumes a BF16 input and produces a BF16 output, exactly like the base block. The only difference is that each linear dequantises its INT4 weight to BF16 on the fly before the matmul, which is what the vLLM 0.23 GPTQ-marlin kernel is specialised for. This is also why no retraining of the surrounding code paths was necessary.
- **The shapes are identical.** The pack format stores the weights as a sequence of 8-bit nibbles that encode two INT4 values each, plus a BF16 scale per group of 128 columns, plus a zero-point. When the kernel reads them back, the matrix it hands to the matmul has the same shape as the BF16 original.
- **The PLE gate is a special case.** Because it was pre-aligned by Stage 1 QAT, the GPTQ pass on it is almost a no-op: the INT4 values are already the ones the algorithm would pick. Keeping the two stages separate (QAT first, GPTQ second) rather than running a single PTQ pass is what preserves the KL between student and teacher under the 80 percent gate of the challenge.

---

## Summary

Google's design of Gemma 4 has three features that the compression leans on explicitly: (a) a two-table embedding that routes per-layer information through a wider PLE table, which is the main target of Stage 1; (b) a KV-shared pre-fill subset that caps the KV cache in long context, which stays untouched because its structure is in the attention masks, not in the weights; (c) a Conformer audio tower and a sixteen-block vision tower that use custom Linear subclasses, which forced the design decision to preserve both towers in BF16 after two earlier variants crashed on vLLM 0.23.

The eta checkpoint therefore touches the **language model** (every decoder linear, both embedding tables, and the PLE path), keeps the **RMSNorms and the tied lm_head** in BF16 for stability, and preserves the **two multimodal towers** in BF16 for compatibility. The result is an 11 GB checkpoint that loads natively on vLLM 0.23 under the challenge Docker image, runs at 11.8 J/sample on an L4, and crosses the 80 percent quality gate.
