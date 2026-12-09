# Gemma 4 E4B-it — Compressed Variant (eta)

A W4A16 quantised and PLE-distilled checkpoint of Google's Gemma 4 E4B-it, prepared for the PEReN Resilient AI Challenge 2026 (Round 2). The model keeps the full multimodal capability of the base model while cutting weight memory roughly in half and dropping measured inference energy to around 11.8 J/sample on an NVIDIA L4 under the evaluation conditions imposed by the challenge.

The repository gathers the scripts, recipes, configurations and notes used to produce the final checkpoint published at [Achta/gemma-4-E4B-it-distilled-awq](https://huggingface.co/Achta/gemma-4-E4B-it-distilled-awq). It is meant as a readable record of the full pipeline, not a fresh codebase: everything here was driven from a single A100 run for distillation and an L4 run for quantisation and benchmarking.

---

## What the model is

The base model is `google/gemma-4-E4B-it`, an instruction-tuned member of the Gemma 4 family. It has 7.94 billion parameters, a 262 144-token vocabulary, a text decoder of 42 blocks, a Conformer-based audio tower of about 300 million parameters and a 16-layer vision tower. The architecture mixes several ideas that matter for compression and that are discussed in the `docs/` folder: a two-level Per-Layer Embedding scheme (PLE), a Partial Rotary Position Embedding on a fraction of the head dimension (PROPE), grouped-query attention with an 8:1 ratio, and a block layout that pairs 24 "decode-only" layers with 18 "pre-fill" layers that share their KV cache with the global layers.

The checkpoint distributed in this repository performs the same tasks as the base model (text, vision and audio instruction following) but runs with 4-bit packed weights for the language model and the PLE path, and with the two multimodal towers kept in BF16. The reasoning behind that split is the single most important design decision in the whole project and is documented in `docs/debugging_journey.md`.

---

## The pipeline, in one picture

![Pipeline overview](assets/pipeline.png)

```mermaid
flowchart LR
    A[google/gemma-4-E4B-it<br/>BF16, 7.94B params] --> B[Stage 1<br/>Flash-Aware PLE Distillation<br/>QAT snap-to-INT4 grid]
    B --> C[Teacher outputs<br/>+ aligned PLE weights]
    C --> D[Stage 2<br/>GPTQ W4A16 Quantisation<br/>language_model only]
    D --> E[Preserve BF16<br/>audio_tower + vision_tower]
    E --> F[Achta/gemma-4-E4B-it-distilled-awq<br/>pack-quantised W4A16]
    F --> G[vLLM 0.23 eval<br/>L4 16GB CUDA 13]
```

Stage 1 is a knowledge-distillation pass whose target is not the final logits of the teacher but the Per-Layer Embedding path of the student. The scheduler enforces a quantisation-aware grid on the PLE Linears, so by the time the weights leave the stage they already lie on the INT4 lattice that GPTQ will later freeze. Stage 2 is a classical post-training quantisation pass driven by llmcompressor and the GPTQ algorithm of Frantar et al. (2022), applied only to the language model and to the 84 distilled PLE Linears. The two towers that handle vision and audio are copied through in BF16; this is what distinguishes the submitted variant (eta) from two earlier attempts (lambda and mu) that failed on the evaluation server for structural reasons unrelated to accuracy.

---

## Gemma 4 architecture, in detail

The second diagram zooms into the model so that the compression zones are readable at a glance. Everything in blue is W4A16-packed in the final checkpoint, everything in orange is kept in BF16.

![Gemma 4 architecture with compression zones](assets/gemma4_architecture.png)

```mermaid
flowchart TB
    subgraph TOP[Gemma4ForConditionalGeneration]
        direction TB
        subgraph LM[language_model — W4A16]
            direction TB
            E1[embed_tokens<br/>262144 × 2560]
            E2[embed_tokens_per_layer<br/>262144 × 10752<br/>PLE path]
            L0[42 Gemma4TextDecoderLayer]
            L0 --> S1[24 decode-only layers<br/>self-attn + MLP]
            L0 --> S2[18 pre-fill / KV-shared layers<br/>global KV cache]
            NORM[RMSNorm]
            HEAD[lm_head<br/>tied with embed_tokens]
        end
        subgraph VT[vision_tower — BF16 preserved]
            VPE[patch_embedder.input_proj]
            VL[16 × GemmaVisEncoderLayer]
        end
        subgraph AT[audio_tower — BF16 preserved]
            AC[audio_feature_extractor]
            AL[12 × Conformer layer<br/>ffw_layer_1.linear<br/>ffw_layer_2.linear]
        end
        MM[multi_modal_projector]
    end
    E1 --> L0
    E2 --> L0
    L0 --> NORM --> HEAD
    VL --> MM
    AL --> MM
    MM --> L0

    style LM fill:#1e40af,stroke:#1e3a8a,color:#fff
    style VT fill:#c2410c,stroke:#9a3412,color:#fff
    style AT fill:#c2410c,stroke:#9a3412,color:#fff
```

A few points deserve attention because they shape the whole compression strategy.

The two embedding tables are not symmetrical. `embed_tokens` is the usual 262 144 × 2560 lookup that produces the input stream of the decoder. `embed_tokens_per_layer` is a much wider 262 144 × 10752 table whose rows are sliced into 42 per-layer vectors added to the residual stream. The two tables are implemented as a custom subclass called `Gemma4TextScaledWordEmbedding` that applies a per-token scale factor before returning the hidden states. The PLE path is what Stage 1 of the pipeline targets.

The 42 decoder blocks are not uniform. Twenty-four of them are standard self-attention blocks and are used during decoding. The other eighteen are "pre-fill" blocks: their keys and values are shared with specific global layers, which removes a large fraction of the KV cache that a naive implementation would carry. The partial rotary embedding applies the RoPE transform only to a fixed fraction of the head dimension, leaving the remainder untouched; this halves the computation of the rotary without losing positional information in the regime that matters for this model.

Grouped-query attention runs with eight query heads per key-value head. For the global layers the matrices K and V have been tied in the weights, which halves their storage on that side of the model. GPTQ is applied block by block to all the linear layers of the decoder, including the MLP projections.

The vision tower is a stack of sixteen encoder blocks. The patch embedder has a custom `input_proj` module whose attribute names do not match the shape expected by vLLM's `ReplicatedLinear` wrapper. The audio tower is a Conformer stack of twelve layers whose feed-forward submodules are hidden behind custom `ffw_layer_1.linear` and `ffw_layer_2.linear` names, with the same wrapping problem. Those two detours are what forced the final design decision of preserving both towers in BF16; the full story is in `docs/debugging_journey.md`.

---

## How information flows through Gemma 4, and where the eta pipeline intervenes

Four diagrams in `assets/` give a precise picture of the transformer architecture that Google designed and show, zone by zone, where the compression actually touches the weights. The full walk-through with mathematical detail is in [`docs/information_flow_and_intervention.md`](docs/information_flow_and_intervention.md); the short version follows.

### Complete forward pass

![Complete forward pass](assets/01_full_forward.png)

The same `input_ids` go through two embedding tables at once: `embed_tokens` produces the ordinary residual stream `h₀`, while `embed_tokens_per_layer` prepares a buffer of 42 PLE slices of 256 floats that will be injected into each layer independently. The residual stream then runs through 24 decode-only layers followed by 18 KV-shared pre-fill layers, a final RMSNorm, and the tied `lm_head` that projects back to the 262 144-token vocabulary.

### Inside one decoder block

![Gemma4TextDecoderLayer, as designed by Google](assets/02_transformer_block.png)

A Gemma 4 decoder layer chains three sublayers: a self-attention sublayer with grouped-query attention 8:1, partial RoPE and an optional KV-share; a gated SwiGLU MLP; and a PLE injection that adds the current layer's per-layer embedding slice to the residual stream. The red, green and yellow blocks all carry parameters — these are the tensors touched by the compression.

### Where the eta compression intervenes

![Compression zones mapped onto the architecture](assets/03_compression_zones.png)

The legend names four zones. Dark blue is Stage 2 — GPTQ W4A16, applied post-training to `embed_tokens` and the seven linears of every decoder layer. Purple is Stage 1 — Flash-Aware PLE distillation, which pre-aligns `embed_tokens_per_layer`, `per_layer_input_gate` and `per_layer_projection` on the INT4 grid through a straight-through estimator. Grey is preserved BF16: the 85 RMSNorms and the tied `lm_head`. Orange is preserved BF16 too, but for a structural reason: both multimodal towers use custom Linear subclasses that do not expose a top-level `.weight` attribute and crash vLLM 0.23's `ReplicatedLinear` wrapper, so they are copied through untouched.

### One block, before and after

![Side-by-side view of one block, before and after compression](assets/04_before_after.png)

The forward graph is identical before and after. The shapes are identical. What changes is the physical storage of the ten linear tensors per layer: BF16 (two bytes per float) becomes INT4 packed (half a byte per weight, plus one BF16 scale per 128-element group). Per-layer memory drops from about 95 MB to about 24 MB, and the whole checkpoint falls from 16 GB to 11 GB on disk, with the preserved towers and the preserved norms accounting for the gap from the strict 4× reduction.

---

## The compression step by step

### Stage 1 — Flash-Aware PLE Distillation (QAT)

Stage 1 trains the student on a calibration set drawn from standard instruction data while asking two things of it at once: match the teacher distribution (in the sense of Kullback–Leibler divergence, following Hinton, Vinyals and Dean, 2015) and keep the PLE Linear weights on an INT4 grid. The second constraint is a quantisation-aware training (QAT) target: at every forward pass the weights are rounded to the nearest point of the INT4 lattice before being used, while the backward pass is computed as if the rounding step were the identity (the straight-through estimator of Bengio et al., 2013). The result is a set of weights that already behave as if they were quantised, so the actual quantiser in Stage 2 has almost nothing to lose.

The KL loss is computed in FP32 because the Gemma 4 vocabulary of 262 144 entries makes any BF16 softmax numerically unstable near the tail of the distribution. The full run took 73 minutes on a single A100 80GB, consumed 0.248 kWh as measured by CodeCarbon, and finished with a final KL of 0.022 and no NaN event along the way. The script and recipe for this stage sit in `distillation/`.

### Stage 2 — GPTQ W4A16 Quantisation

Stage 2 is the actual compression. GPTQ (Frantar, Ashkboos, Hoefler and Alistarh, 2022) solves a small linear-algebra problem for each column of each weight matrix: given a calibration batch of activations, choose the rounded 4-bit value that minimises the output reconstruction error, and propagate the residual to the remaining columns through the Hessian. The algorithm is a second-order variant of OBQ (Frantar and Alistarh, 2022) and runs in a few minutes on the whole language model for a 7B-class network.

GPTQ was preferred to AWQ (Lin et al., 2023) and SmoothQuant (Xiao et al., 2022) for a precise reason. vLLM 0.23 has a native kernel for GPTQ-marlin pack-quantised weights, which means the checkpoint loads and runs with no custom code path on the challenge evaluation image. AWQ would have needed either a conversion step or a kernel that was not yet merged in the pinned version of vLLM; SmoothQuant would have required an activation-scaling pass that the Gemma 4 attention mask does not accept cleanly. The dry weight of the argument is that GPTQ is the one that runs, not the one that wins on paper benchmarks.

The recipe covers 84 PLE Linears, the embed_tokens module and the full stack of 42 decoder blocks. It explicitly ignores the two multimodal towers through a 467-entry list in `config.json`. The script is `quantization/quantize_eta.py`.

### Preserving the two towers

The custom Linear subclasses used inside `audio_tower` and `vision_tower` do not expose a plain `weight` attribute at the top level of their modules. When vLLM 0.23 wraps those modules with `ReplicatedLinear` to apply pack-quantisation, it looks for `module.weight` and fails with `AttributeError`. Three variants of the checkpoint ran into this: lambda crashed on the audio tower, mu crashed on the vision tower, and eta (the one shipped) keeps both towers in BF16 and crashes nowhere. The debug thread, with stack traces and the exact `modeling_gemma4.py` line (613) that fires, is written up in `docs/debugging_journey.md`.

### Evaluation under PEReN rules

The challenge imposes deterministic sampling at temperature 1.0, top-p 0.95 and top-k 64, a `max_new_tokens` set per round, and a 16 GB L4 GPU inside a Docker image pinned to `vllm/vllm-openai:v0.23.0-cu129`. The gate is 80 percent recovery of base-model quality on a multimodal benchmark; past the gate, the ranking is on energy per generated sample. The eta checkpoint cleared the gate and reached 11.8 J/sample at `max_new_tokens=40`, down from 25.3 J/sample at 32 (which was polluted by the JIT warm-up of Triton on the first batch) and essentially flat at 11.3 J/sample for 48. The benchmark script is `benchmark/benchmark_eta.py`.

---

## Repository layout

```
gemma4-eta-compressed/
├── README.md                       ← this file
├── distillation/
│   ├── distill_ple.py              ← Stage 1 trainer, Flash-Aware QAT
│   └── recipe_qat.yaml             ← straight-through INT4 schedule
├── quantization/
│   ├── quantize_eta.py             ← Stage 2, GPTQ via llmcompressor
│   └── recipe.yaml                 ← targets and ignore list
├── benchmark/
│   ├── benchmark_eta.py            ← CodeCarbon + vLLM 0.23 chat API
│   └── results.json                ← measured J/sample for 32/40/48
├── configs/
│   ├── vllm_config.yaml            ← engine options matching PEReN
│   └── generation_config.json      ← sampling imposed by the rules
└── docs/
    ├── gemma4_architecture.md      ← full walk-through of the base model
    ├── debugging_journey.md        ← lambda → mu → eta, with stack traces
    └── references.md               ← bibliography with DOIs
```

---

## Reproducing the checkpoint

The full run assumes a CUDA 12.9 or 13 host, an A100 80GB for Stage 1 and an L4 (or any 16 GB Ampere/Ada card) for Stage 2 and the benchmark.

```bash
# Stage 1 — Flash-Aware PLE Distillation (A100 80GB, ~73 min)
python distillation/distill_ple.py \
    --teacher google/gemma-4-E4B-it \
    --output ./ple-distilled \
    --recipe distillation/recipe_qat.yaml

# Stage 2 — GPTQ W4A16 on the language model only (L4 16GB, ~12 min)
python quantization/quantize_eta.py \
    --model ./ple-distilled \
    --output ./eta \
    --recipe quantization/recipe.yaml

# Benchmark under PEReN sampling (L4 16GB, CodeCarbon)
python benchmark/benchmark_eta.py \
    --model ./eta \
    --max-new-tokens 40 \
    --output benchmark/results.json
```

The final artefact is a 10-file directory that includes `model.safetensors` (11 GB), the ignore list in `config.json`, the GPTQ recipe, the vLLM configuration, the generation config, the chat template and the tokenizer files.

---

## Published checkpoint

The weights are hosted on the Hugging Face Hub at [Achta/gemma-4-E4B-it-distilled-awq](https://huggingface.co/Achta/gemma-4-E4B-it-distilled-awq). Access is gated through the `resilientchallenge2026` whitelist used by the PEReN jury. The commit that carries the final submission is 681811ef.

---

## References

Full bibliography with DOIs and arXiv identifiers is kept in `docs/references.md`. The core papers behind the pipeline are:

- Hinton, Vinyals, Dean (2015), *Distilling the Knowledge in a Neural Network*, arXiv:1503.02531
- Frantar, Ashkboos, Hoefler, Alistarh (2022), *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, arXiv:2210.17323
- Lin, Tang, Tang, Yang, Dang, Han (2023), *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, arXiv:2306.00978
- Xiao, Lin, Seznec, Wu, Demouth, Han (2022), *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, arXiv:2211.10438
- Bengio, Léonard, Courville (2013), *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*, arXiv:1308.3432
- Gemma Team, Google DeepMind (2026), *Gemma 4 Technical Report*

---

## Author

Achta — FR ECE-ILAB, PEReN Resilient AI Challenge 2026.
