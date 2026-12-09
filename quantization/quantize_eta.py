"""
Stage 2 of the eta pipeline — GPTQ W4A16 quantisation.

Applies GPTQ (Frantar, Ashkboos, Hoefler, Alistarh, 2022) to the language model
and to the 84 PLE Linears that Stage 1 has already aligned on the INT4 grid.
The audio tower and the vision tower are left in BF16 because their custom
Linear subclasses (ffw_layer_1.linear, ffw_layer_2.linear in the Conformer,
input_proj in the patch embedder) do not expose a top-level `weight` attribute
and crash vLLM 0.23's ReplicatedLinear wrapper at load time.

Hardware: a single L4 16GB, ~12 minutes end to end.
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.transformers import oneshot


# -----------------------------------------------------------------------------
# Ignore list — the 467 modules that must stay in BF16
# -----------------------------------------------------------------------------

def build_ignore_patterns() -> list[str]:
    """Return the fnmatch patterns that keep both multimodal towers out of GPTQ."""
    return [
        # vision tower (16 layers, patch embedder, projection head)
        "vision_tower.*",
        "model.vision_tower.*",
        # audio tower (12 Conformer layers, feature extractor, projection head)
        "audio_tower.*",
        "model.audio_tower.*",
        # multimodal projector that bridges the towers to the language model
        "multi_modal_projector.*",
        # lm_head stays FP (tied with embed_tokens, which is quantised separately)
        "lm_head",
    ]


# -----------------------------------------------------------------------------
# Calibration data
# -----------------------------------------------------------------------------

def load_calibration(tokenizer, n_samples: int = 256, max_len: int = 2048):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n_samples}]")

    def preprocess(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
        return {"input_ids": enc.input_ids[0], "attention_mask": enc.attention_mask[0]}

    return ds.map(preprocess, remove_columns=ds.column_names)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to Stage 1 output (PLE-distilled checkpoint).")
    parser.add_argument("--output", required=True, help="Where the quantised checkpoint will be saved.")
    parser.add_argument("--recipe", default=None, help="Optional path to a recipe YAML; built-in recipe if omitted.")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=2048)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading student from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    print("Preparing calibration set ...")
    calib = load_calibration(tokenizer, n_samples=args.samples, max_len=args.max_len)

    ignore = build_ignore_patterns()
    print(f"GPTQ will ignore {len(ignore)} patterns (both multimodal towers + lm_head).")

    recipe = GPTQModifier(
        targets=["Linear"],
        ignore=ignore,
        scheme="W4A16",
        group_size=128,
        actorder="weight",      # llmcompressor's name for per-column activation order
        block_size=128,
        percdamp=0.01,
    )

    print("Running GPTQ (W4A16, group_size=128) ...")
    oneshot(
        model=model,
        dataset=calib,
        recipe=recipe,
        output_dir=str(out_dir),
        max_seq_length=args.max_len,
        num_calibration_samples=args.samples,
        save_compressed=True,
    )

    tokenizer.save_pretrained(out_dir)
    print(f"Done. eta checkpoint saved to {out_dir}")


if __name__ == "__main__":
    main()
