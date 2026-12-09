# Gemma 4 E4B-it — Architecture walk-through

This note is the long-form companion to the compact diagram in the main README. It describes the base model component by component and signals, for each piece, whether the eta pipeline quantises it to W4A16 or leaves it in BF16, and why.

## The top-level module

The reference implementation is `Gemma4ForConditionalGeneration`. It owns four children:

- `language_model` — the text decoder and the two embedding tables;
- `vision_tower` — a sixteen-block encoder for images;
- `audio_tower` — a twelve-layer Conformer stack for audio;
- `multi_modal_projector` — a thin bridge that aligns the hidden sizes of the two towers with the decoder.

The total parameter count is 7.94 billion. The language model carries the bulk of it; the two towers together account for roughly half a billion parameters.

## Two embedding tables

Gemma 4 does not use the familiar `embed_tokens` lookup alone. It uses two:

```
embed_tokens              : 262 144 × 2 560
embed_tokens_per_layer    : 262 144 × 10 752  (= 42 × 256)
```

Both are instances of a custom subclass called `Gemma4TextScaledWordEmbedding`. It applies a per-token scale factor before returning the hidden states, which lets the model keep the lm_head tied to `embed_tokens` without losing the dynamic range the softmax needs on a 262 144-entry vocabulary.

The second table, `embed_tokens_per_layer`, is the Per-Layer Embedding (PLE) path. Its 10 752-wide rows are sliced into 42 pieces of 256 floats, one per decoder layer, and each slice is added to the residual stream at the entry of its layer. This is the construction that Stage 1 of the pipeline targets: the Linear modules that gate and project the PLE slices are forced onto an INT4 grid through a straight-through estimator before GPTQ ever sees them. On the exported checkpoint, every tensor whose fully-qualified name contains `embed_tokens_per_layer`, `per_layer_input_gate` or `per_layer_projection` lies on the W4A16 lattice.

## The decoder stack

Forty-two `Gemma4TextDecoderLayer` blocks sit on top of the embedding tables. They are not uniform:

- **24 decode-only layers**: ordinary self-attention plus MLP. They carry their own K and V cache during generation.
- **18 KV-shared pre-fill layers**: their K and V tensors are tied to the K and V of specific global layers. The savings on the KV cache during long-context inference are substantial, and the attention output is mathematically unchanged because the share goes through aliased views, not copies.

Inside each block we find:

- **RMSNorm** on the residual stream (pre-norm). Kept in BF16; one tensor per layer.
- **Self-attention** with grouped-query attention at an 8:1 ratio: eight query heads per KV head. On the global layers, K and V have been tied in the weights, which halves their storage on that side.
- **Partial RoPE (PROPE)**: rotary position embedding applied only to a fixed fraction of the head dimension. The remainder goes through the attention untouched. This halves the computation of the rotary without losing the positional information that matters in this model's regime.
- **MLP**: the usual gated feed-forward (`gate_proj`, `up_proj`, `down_proj`). All three are quantised to W4A16 with 128-element groups and per-column activation order.

Every Linear in the forty-two blocks is quantised. That is the bulk of the compression gain.

## The vision tower

`vision_tower` is a sixteen-layer `GemmaVisEncoderLayer` stack preceded by a `patch_embedder` that chops a 224 × 224 image into 16 × 16 patches and projects them to the hidden size. The projection goes through a module named `input_proj`, which in the Hugging Face implementation is a custom Linear subclass. The custom subclass does not expose a top-level `weight` attribute directly — it stores the parameter under a sub-attribute — and vLLM 0.23's `ReplicatedLinear` wrapper looks for `module.weight` at load time. When it cannot find it, the engine raises `AttributeError: 'ReplicatedLinear' object has no attribute 'weight'` at `modeling_gemma4.py:613` and the whole checkpoint is rejected.

The eta pipeline therefore keeps `vision_tower` and `multi_modal_projector` in BF16. The quality cost is zero — these tensors are identical to the base model — and the compression cost is modest because the vision tower is a small fraction of the total.

## The audio tower

`audio_tower` is a Conformer stack: twelve layers, each with a feed-forward submodule (`ffw_layer_1` and `ffw_layer_2`), a self-attention submodule, a convolution submodule and a second feed-forward submodule, in that order. The two feed-forward submodules are the ones that carry most of the parameters, and their Linear children are hidden behind the attribute names `ffw_layer_1.linear` and `ffw_layer_2.linear`. Same structural problem as the vision tower: vLLM 0.23's `ReplicatedLinear` wrapper cannot find the expected weight at the expected place, and the load crashes.

The eta pipeline keeps the full `audio_tower` in BF16. The three variants that preceded the final one tell the story: lambda quantised both towers and failed on the audio tower first, mu kept the audio tower but still quantised the vision tower and failed there, eta keeps both towers and succeeds.

## The lm_head

`lm_head` is tied with `embed_tokens`, so quantising one quantises the other. The eta pipeline treats this through the ignore list on `lm_head` — the actual compression is carried by the embedding table, and the tied output head follows automatically.

## What ends up on disk

The exported checkpoint is a single `model.safetensors` of 11 GB (down from ~16 GB for the base model in BF16) plus the tokenizer files, the chat template, the GPTQ recipe, the vLLM configuration and a 467-entry ignore list inside `config.json`. The ignore list is the detailed enumeration of every module that must stay in BF16. It is generated once by `quantization/quantize_eta.py` and does not need to be regenerated unless the model's class hierarchy changes.
