"""
Flash-Aware PLE Distillation for Gemma 4 E4B-it.

Stage 1 of the eta pipeline. Trains the student on a KL-divergence loss against
the frozen teacher while enforcing a quantisation-aware INT4 grid on the 84
Per-Layer Embedding Linears through a straight-through estimator.

The computation of the KL divergence is kept in FP32 because the Gemma 4
vocabulary of 262 144 entries makes any BF16 softmax numerically unstable in
the tail of the distribution.

Hardware: a single A100 80GB, ~73 minutes, ~0.248 kWh as measured by CodeCarbon.
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from datasets import load_dataset
from codecarbon import EmissionsTracker


# -----------------------------------------------------------------------------
# Quantisation-aware training utilities
# -----------------------------------------------------------------------------

class STEQuantize(torch.autograd.Function):
    """Straight-through estimator for INT4 round-to-nearest.

    Forward pass: snap weights to the nearest point of the symmetric INT4 grid
    with per-channel scales. Backward pass: identity (Bengio et al., 2013).
    """

    @staticmethod
    def forward(ctx, weight: torch.Tensor, bits: int = 4) -> torch.Tensor:
        qmax = 2 ** (bits - 1) - 1
        scale = weight.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
        q = torch.round(weight / scale).clamp(-qmax - 1, qmax)
        return q * scale

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None


def apply_qat_hooks(model: torch.nn.Module, target_substrings: list[str]) -> list:
    """Register pre-forward hooks on every Linear whose fully-qualified name
    contains one of the target substrings. The hook replaces the underlying
    weight with its INT4-snapped version for the duration of the forward pass.
    Returns the list of handles so they can be removed cleanly.
    """
    handles = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if not any(key in name for key in target_substrings):
            continue

        def make_hook():
            def hook(mod, inputs):
                with torch.no_grad():
                    mod._fp_weight = mod.weight.data.clone()
                mod.weight.data = STEQuantize.apply(mod.weight.data, 4)
            return hook

        def make_post_hook():
            def hook(mod, inputs, output):
                if hasattr(mod, "_fp_weight"):
                    mod.weight.data = mod._fp_weight
                    del mod._fp_weight
                return output
            return hook

        handles.append(module.register_forward_pre_hook(make_hook()))
        handles.append(module.register_forward_hook(make_post_hook()))

    return handles


# -----------------------------------------------------------------------------
# Loss
# -----------------------------------------------------------------------------

def kl_loss_fp32(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """Kullback-Leibler divergence between student and teacher, computed in
    FP32 because Gemma 4's 262 144-entry vocabulary overflows BF16 softmax at
    the tail. The softened temperature follows Hinton, Vinyals, Dean (2015).
    """
    s = F.log_softmax(student_logits.float() / T, dim=-1)
    t = F.softmax(teacher_logits.float() / T, dim=-1)
    return F.kl_div(s, t, reduction="batchmean") * (T ** 2)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", default="google/gemma-4-E4B-it")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
    parser.add_argument("--split", default="train_sft[:2000]")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    print("Loading tokenizer and teacher ...")
    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16, device_map=device
    ).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    print("Loading student (same weights, trainable) ...")
    student = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16, device_map=device
    )
    student.gradient_checkpointing_enable()

    # Snap the 84 PLE Linears to an INT4 grid during every forward pass.
    ple_targets = ["embed_tokens_per_layer", "per_layer_input_gate", "per_layer_projection"]
    handles = apply_qat_hooks(student, ple_targets)
    print(f"QAT hooks installed on PLE Linears matching {ple_targets}")

    print("Preparing calibration data ...")
    ds = load_dataset(args.dataset, split=args.split)

    def collate(batch: list[dict]) -> dict:
        texts = [tokenizer.apply_chat_template(b["messages"], tokenize=False) for b in batch]
        enc = tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len
        )
        return {k: v.to(device) for k, v in enc.items()}

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    optim = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    num_steps = (len(loader) * args.epochs) // args.grad_accum
    sched = get_cosine_schedule_with_warmup(optim, args.warmup, num_steps)

    tracker = EmissionsTracker(project_name="gemma4-eta-distill", output_dir=str(out_dir))
    tracker.start()

    step = 0
    last_kl = float("inf")
    student.train()
    for epoch in range(args.epochs):
        for i, batch in enumerate(loader):
            with torch.no_grad():
                teacher_logits = teacher(**batch).logits

            student_logits = student(**batch).logits
            loss = kl_loss_fp32(student_logits, teacher_logits, T=args.kd_temperature)
            (loss / args.grad_accum).backward()

            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                step += 1
                last_kl = loss.item()
                if step % 10 == 0:
                    print(f"step {step:4d}  kl={last_kl:.4f}  lr={sched.get_last_lr()[0]:.2e}")

    emissions = tracker.stop()
    print(f"Finished. final KL={last_kl:.4f}  emissions={emissions:.6f} kgCO2eq")

    # Remove hooks before saving so the exported weights carry their FP values.
    for h in handles:
        h.remove()

    # Freeze the PLE weights on the INT4 grid in the saved checkpoint so that
    # GPTQ in Stage 2 has (almost) nothing to reconstruct.
    with torch.no_grad():
        for name, module in student.named_modules():
            if isinstance(module, torch.nn.Linear) and any(k in name for k in ple_targets):
                module.weight.data = STEQuantize.apply(module.weight.data, 4)

    print(f"Saving to {out_dir} ...")
    student.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


if __name__ == "__main__":
    main()
