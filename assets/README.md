# Assets

Diagrams referenced from the main README and from `docs/information_flow_and_intervention.md`.

| File | What it is |
|------|------------|
| `pipeline.mmd` / `.png` | End-to-end eta pipeline (teacher → distillation → GPTQ → eval). |
| `gemma4_architecture.mmd` / `.png` | High-level map of Gemma 4 with the two multimodal towers and the compression zones. |
| `01_full_forward.mmd` / `.png` | Complete forward pass: two-table embedding → 42 decoder layers → final RMSNorm → tied lm_head → logits. |
| `02_transformer_block.mmd` / `.png` | Inside one `Gemma4TextDecoderLayer`: self-attention (GQA 8:1, PROPE, optional KV-share), SwiGLU MLP, PLE injection. |
| `03_compression_zones.mmd` / `.png` | Where Stage 1 (QAT), Stage 2 (GPTQ) and the BF16 preservation each intervene, colour-coded on the architecture. |
| `04_before_after.mmd` / `.png` | Side-by-side view of a single decoder block, before and after the eta compression. |

To re-render after an edit (Mermaid CLI, `npm i -g @mermaid-js/mermaid-cli`):

```bash
mmdc -i pipeline.mmd -o pipeline.png -s 2 -b transparent
mmdc -i gemma4_architecture.mmd -o gemma4_architecture.png -s 2 -b transparent
```
