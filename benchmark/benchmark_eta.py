"""
Energy benchmark for the eta checkpoint under PEReN Resilient AI Challenge rules.

Runs the model on a small multimodal set (text + image prompts) through the
vLLM 0.23 chat API, with sampling frozen at the challenge values (T=1.0,
top_p=0.95, top_k=64) and measures the energy drawn by the whole process with
CodeCarbon. The result that matters for the ranking is J/sample.

Hardware: NVIDIA L4 16 GB inside the challenge Docker image
vllm/vllm-openai:v0.23.0-cu129, CUDA 13.

A few points worth knowing:
    * The first batch is biased by Triton's JIT warm-up (hence 25.3 J/sample at
      max_new_tokens=32 if a cold run is not discarded). We report the steady
      figure measured after warm-up.
    * The chat API of vLLM 0.23 expects `type: "image_pil"` for a PIL Image
      content part; the older `type: "image"` raises VLLMValidationError.
    * `llm.chat()` is used instead of `llm.generate()` because `generate()`
      with raw multimodal prompts raises AssertionError on prompt replacement.
"""

import argparse
import io
import json
import time
from pathlib import Path

from PIL import Image
from vllm import LLM, SamplingParams
from codecarbon import EmissionsTracker


# -----------------------------------------------------------------------------
# PEReN-imposed sampling
# -----------------------------------------------------------------------------

PEREN_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)


# -----------------------------------------------------------------------------
# A compact multimodal probe set
# -----------------------------------------------------------------------------

def make_prompts() -> list[dict]:
    """A deliberately small set that exercises both text and vision paths
    without blowing up the L4's 16GB VRAM budget."""
    red = Image.new("RGB", (224, 224), color=(220, 20, 20))
    blue = Image.new("RGB", (224, 224), color=(20, 60, 200))

    return [
        {"text": "What is the capital of France? Answer in one word."},
        {"text": "Explain photosynthesis in one short sentence."},
        {"text": "What color is this image? Answer in one short sentence.", "image": red},
        {"text": "What color is this image? Answer in one short sentence.", "image": blue},
        {"text": "Translate to English: 'Bonjour, comment ça va?'"},
        {"text": "List three programming languages, comma separated."},
        {"text": "What is 7 times 8? Answer with a single number."},
        {"text": "Give me a two-word slogan for a coffee shop."},
    ]


def to_message(prompt: dict) -> dict:
    content = [{"type": "text", "text": prompt["text"]}]
    if "image" in prompt:
        # vLLM 0.23 requires image_pil for a PIL Image content part; the old
        # image type raises VLLMValidationError.
        content.append({"type": "image_pil", "image_pil": prompt["image"]})
    return {"role": "user", "content": content}


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--n-warmup", type=int, default=2, help="Batches to discard for Triton JIT warm-up.")
    parser.add_argument("--n-repeats", type=int, default=5, help="Measured passes over the probe set.")
    parser.add_argument("--output", default="benchmark/results.json")
    args = parser.parse_args()

    print(f"Loading {args.model} under vLLM 0.23 ...")
    llm = LLM(
        model=args.model,
        max_model_len=2048,
        kv_cache_dtype="fp8",
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )

    sampling = SamplingParams(max_tokens=args.max_new_tokens, **PEREN_SAMPLING)
    prompts = make_prompts()
    messages_batch = [[to_message(p)] for p in prompts]

    print(f"Warming up ({args.n_warmup} batches, discarded) ...")
    for _ in range(args.n_warmup):
        _ = llm.chat(messages_batch, sampling_params=sampling)

    print(f"Measuring {args.n_repeats} passes at max_new_tokens={args.max_new_tokens} ...")
    tracker = EmissionsTracker(project_name=f"gemma4-eta-bench-{args.max_new_tokens}", measure_power_secs=1)
    tracker.start()

    t0 = time.time()
    n_samples = 0
    outputs_last = None
    for _ in range(args.n_repeats):
        outputs_last = llm.chat(messages_batch, sampling_params=sampling)
        n_samples += len(prompts)
    elapsed = time.time() - t0

    emissions = tracker.stop()
    energy_kwh = tracker.final_emissions_data.energy_consumed
    energy_j = energy_kwh * 3.6e6
    j_per_sample = energy_j / n_samples

    print(f"\nElapsed      : {elapsed:.2f} s over {n_samples} samples")
    print(f"Energy       : {energy_j:.2f} J  ({energy_kwh*1000:.2f} Wh)")
    print(f"J / sample   : {j_per_sample:.2f}")
    print(f"CO2 estimate : {emissions:.6f} kgCO2eq")

    sample_out = [o.outputs[0].text for o in outputs_last[:4]]
    print("\nSample completions (first 4 of last pass):")
    for p, s in zip(prompts[:4], sample_out):
        head = p["text"][:60]
        print(f"  Q: {head!r}")
        print(f"  A: {s!r}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "max_new_tokens": args.max_new_tokens,
        "n_samples": n_samples,
        "n_warmup": args.n_warmup,
        "n_repeats": args.n_repeats,
        "elapsed_s": elapsed,
        "energy_j": energy_j,
        "energy_wh": energy_kwh * 1000,
        "j_per_sample": j_per_sample,
        "co2_kg": emissions,
        "sampling": PEREN_SAMPLING,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
