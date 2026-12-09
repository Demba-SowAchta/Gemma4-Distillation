# Debugging journey — from lambda to eta

Three variants of the checkpoint were produced before the pipeline stabilised. All three used the same GPTQ W4A16 recipe on the language model; what changed was the handling of the two multimodal towers. The trajectory is worth preserving because the structural root cause is a single line in `modeling_gemma4.py` and the symptom is a one-line error the first time, a different one the second time.

## Variant lambda — full W4A16, both towers quantised

This was the straightforward first attempt. GPTQ ran on every Linear in the model, towers included. The weights looked clean, the checkpoint loaded on a local GPU through plain `transformers` and produced sensible completions.

On the PEReN evaluation server (`vllm/vllm-openai:v0.23.0-cu129`, L4 16 GB), the load crashed at the first prefill with:

```
ValueError: no module 'audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight_packed'
```

The message points at the Conformer's first feed-forward submodule. GPTQ had packed the weights of `ffw_layer_1.linear` into a `weight_packed` tensor, and `compressed-tensors` stored them under the fully-qualified name that vLLM's `ReplicatedLinear` wrapper was asked to locate. The wrapper wraps `ffw_layer_1` (the parent), not `ffw_layer_1.linear` (the actual Linear), so the path it tries is `ffw_layer_1.weight_packed`, which does not exist.

The quick diagnosis was that the Conformer's custom Linear subclass hides the real parameter one level below the attribute that `transformers.utils.fx` traces. vLLM's `ReplicatedLinear` wrapping cannot see it.

## Variant mu — audio tower preserved in BF16

Variant mu kept the audio tower untouched and ran GPTQ on everything else. The export was clean, the audio tower loaded fine on the L4, and the first vision prompt crashed:

```
AttributeError: 'ReplicatedLinear' object has no attribute 'weight'
  File "/vllm/model_executor/models/gemma4/modeling_gemma4.py", line 613, in forward
    hidden_states = self.patch_embedder.input_proj(hidden_states)
```

Different symptom, same cause. `patch_embedder.input_proj` is another custom Linear subclass; the parameter is one level below, and the wrapper hits the same `AttributeError`.

The lesson at this point was explicit: **every custom Linear subclass in a Gemma 4 tower is a trap for the vLLM 0.23 quantisation wrapper**, because vLLM looks for `module.weight` on the wrapped module and the subclass does not expose it at that level.

## Variant eta — both towers preserved

Variant eta is the one that was submitted. The ignore list in the GPTQ recipe covers both towers and the multimodal projector. The language model, the two embedding tables and the eighty-four PLE Linears are the only tensors quantised. The weight budget is 11 GB on disk and the model loads, runs and benches on the L4 under the challenge image.

```
Testing eta checkpoint ...
  "What color is this image?"  →  "This image is red."
  "Capital of France?"          →  "Paris."
Benchmark (max_new_tokens=40)   :  11.8 J/sample
```

## Side quest — the HF cache wipe

A separate frustration, worth recording because it took an hour to recover from: `rm -rf /root/.cache/huggingface` deletes the stored token along with the shards. The repeated attempts to run `huggingface-cli login` through a browser timed out on the L4 pod. The fix was the direct form of the command:

```bash
hf auth login --token <HF_TOKEN>
```

Nothing deep, but worth leaving a note so the next person does not rediscover it.

## Side quest — the streaming calibration download

The calibration dataset triggered a `No space left on device` during the first attempt because the full `train_sft` split was being pulled down to disk before the slice was taken. The fix is to let `datasets` stream:

```python
ds = load_dataset("HuggingFaceH4/ultrachat_200k",
                  split="train_sft", streaming=True)
ds = ds.take(2000)
```

The streaming mode writes only the records it yields to the loader, which on the L4 fits comfortably.

## Side quest — the chat API for multimodal prompts

Two errors in a row on the benchmark:

```
AssertionError: Failed to apply prompt replacement for mm_items['image'][0]
```

came from calling `llm.generate()` with raw multimodal prompts. The fix is to use `llm.chat()` with messages.

```
VLLMValidationError: Unsupported chat content part type: 'image'
```

came from using the older content-part type. In vLLM 0.23 a PIL Image must be declared as:

```python
{"type": "image_pil", "image_pil": pil_object}
```

not as:

```python
{"type": "image", "image": pil_object}
```

Both oddities are captured in the comments of `benchmark/benchmark_eta.py`, so the next time someone writes a multimodal benchmark they will find the right form on the first try.
