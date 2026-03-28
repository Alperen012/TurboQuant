"""Run Hugging Face CausalLM baseline vs TurboQuant KV-cache emulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from turboquant.hf_integration import quantize_past_key_values, summarize_kv_stats


def _load_hf(model_id: str, device: str, trust_remote_code: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
    model.eval()
    model.to(device)
    return tok, model


def _greedy_decode_with_cache(model, input_ids, attention_mask, steps: int, cache_transform=None):
    import torch

    out_ids = input_ids
    am = attention_mask

    with torch.no_grad():
        out = model(input_ids=out_ids, attention_mask=am, use_cache=True, return_dict=True)
        past = out.past_key_values
        if cache_transform is not None:
            past, _ = cache_transform(past)
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

        generated = [next_token]
        for _ in range(max(steps - 1, 0)):
            am = torch.cat([am, torch.ones_like(next_token)], dim=1)
            out = model(
                input_ids=next_token,
                attention_mask=am,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            if cache_transform is not None:
                past, _ = cache_transform(past)
            next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            generated.append(next_token)

    return torch.cat(generated, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="HF model id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="Explain TurboQuant in one paragraph.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--qjl", action="store_true", default=True)
    parser.add_argument("--qjl-sketch-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument("--output-json", default="reports/hf_demo_results.json")
    args = parser.parse_args()

    tok, model = _load_hf(args.model_id, args.device, args.trust_remote_code)

    batch = tok(args.prompt, return_tensors="pt")
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)

    # Baseline generation (normal cache)
    baseline_tokens = _greedy_decode_with_cache(
        model,
        input_ids,
        attention_mask,
        steps=args.max_new_tokens,
        cache_transform=None,
    )

    # Quantized-cache emulation generation (cache is quantized->dequantized each step)
    def transform_cache(past):
        return quantize_past_key_values(
            past,
            bits=args.bits,
            use_qjl=args.qjl,
            qjl_sketch_dim=args.qjl_sketch_dim,
            seed=args.seed,
        )

    quant_tokens = _greedy_decode_with_cache(
        model,
        input_ids,
        attention_mask,
        steps=args.max_new_tokens,
        cache_transform=transform_cache,
    )

    # One-shot prefill stats for report
    import torch

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, return_dict=True)
    _, prefill_stats = transform_cache(out.past_key_values)
    summary = summarize_kv_stats(prefill_stats)

    baseline_text = tok.decode(baseline_tokens[0], skip_special_tokens=True)
    quant_text = tok.decode(quant_tokens[0], skip_special_tokens=True)

    same_prefix = int(np.mean((baseline_tokens.cpu().numpy() == quant_tokens.cpu().numpy()).astype(np.float32)) * 100)

    result = {
        "model_id": args.model_id,
        "device": args.device,
        "bits": args.bits,
        "use_qjl": args.qjl,
        "qjl_sketch_dim": args.qjl_sketch_dim,
        "max_new_tokens": args.max_new_tokens,
        "token_match_percent": same_prefix,
        "kv_prefill_summary": summary,
        "baseline_text": baseline_text,
        "quantized_cache_text": quant_text,
    }

    print("=== HF TurboQuant Demo ===")
    print(json.dumps({k: v for k, v in result.items() if k not in ("baseline_text", "quantized_cache_text")}, indent=2))
    print("\n--- baseline ---\n", baseline_text)
    print("\n--- quantized-cache emulation ---\n", quant_text)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
