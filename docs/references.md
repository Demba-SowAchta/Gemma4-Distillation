# References

The pipeline is built on a small set of well-understood results. The papers below are the ones actually used — they are not a literature review.

## Distillation

- **Hinton, G., Vinyals, O., Dean, J. (2015).** *Distilling the Knowledge in a Neural Network.* NeurIPS Deep Learning and Representation Learning Workshop. arXiv:1503.02531. Introduces the temperature-softened KL-divergence objective that Stage 1 uses to transfer the teacher distribution to the student.

## Quantisation-aware training

- **Bengio, Y., Léonard, N., Courville, A. (2013).** *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432. The straight-through estimator that makes the forward quantisation step differentiable from the point of view of the optimiser.

- **Jacob, B. et al. (2018).** *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. The modern formulation of QAT; the per-channel scale and the symmetric grid used in `STEQuantize` come from here.

## Post-training quantisation

- **Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2022).** *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.* ICLR 2023. arXiv:2210.17323. The block-wise second-order algorithm used in Stage 2.

- **Frantar, E., Alistarh, D. (2022).** *Optimal Brain Quantization.* NeurIPS 2022. arXiv:2208.11580. The OBQ algorithm that GPTQ specialises for generative models.

- **Lin, J. et al. (2023).** *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.* MLSys 2024. arXiv:2306.00978. Considered and set aside because the vLLM 0.23 kernel was not yet merged on the pinned image.

- **Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., Han, S. (2022).** *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.* ICML 2023. arXiv:2211.10438. Considered and set aside because the activation-scaling pass does not accept Gemma 4's attention mask cleanly.

## Model

- **Gemma Team, Google DeepMind (2026).** *Gemma 4 Technical Report.* The base model `google/gemma-4-E4B-it`. Architectural details used in the pipeline (PLE, PROPE, GQA 8:1, KV-shared pre-fill layers, two-table embedding) are documented in the report and cross-checked against the Hugging Face implementation.

## Infrastructure

- **Kwon, W. et al. (2023).** *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. The vLLM serving engine used by the evaluation image.

- **Dao, T. (2023).** *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* arXiv:2307.08691. Used indirectly through vLLM's attention backend.

## Tooling

- `llmcompressor` — the one-shot GPTQ driver that applies the recipe in `quantization/recipe.yaml`. https://github.com/vllm-project/llm-compressor
- `compressed-tensors` — the pack format used by vLLM for W4A16 weights. https://github.com/neuralmagic/compressed-tensors
- `codecarbon` — the energy meter used in `benchmark/benchmark_eta.py`. https://github.com/mlco2/codecarbon
