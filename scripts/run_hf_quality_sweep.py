"""Run quality sweep across bit-widths for HF TurboQuant KV-cache emulation."""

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

    am = attention_mask

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=am, use_cache=True, return_dict=True)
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


def _run_single(model, tok, prompt: str, max_new_tokens: int, bits: int, use_qjl: bool, qjl_sketch_dim: int, seed: int):
    import torch

    batch = tok(prompt, return_tensors="pt")
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)

    baseline_tokens = _greedy_decode_with_cache(
        model,
        input_ids,
        attention_mask,
        steps=max_new_tokens,
        cache_transform=None,
    )

    def transform_cache(past):
        return quantize_past_key_values(
            past,
            bits=bits,
            use_qjl=use_qjl,
            qjl_sketch_dim=qjl_sketch_dim,
            seed=seed,
        )

    quant_tokens = _greedy_decode_with_cache(
        model,
        input_ids,
        attention_mask,
        steps=max_new_tokens,
        cache_transform=transform_cache,
    )

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True, return_dict=True)
    _, prefill_stats = transform_cache(out.past_key_values)
    summary = summarize_kv_stats(prefill_stats)

    match_percent = int(np.mean((baseline_tokens.cpu().numpy() == quant_tokens.cpu().numpy()).astype(np.float32)) * 100)

    return {
        "bits": bits,
        "token_match_percent": match_percent,
        "kv_prefill_summary": summary,
        "baseline_text": tok.decode(baseline_tokens[0], skip_special_tokens=True),
        "quantized_cache_text": tok.decode(quant_tokens[0], skip_special_tokens=True),
    }


def _write_markdown_report(path: Path, payload: dict) -> None:
    lines = []
    lines.append("# HF TurboQuant Quality Sweep Report")
    lines.append("")
    lines.append(f"Model: `{payload['model_id']}`")
    lines.append(f"Device: `{payload['device']}`")
    lines.append(f"Prompt: `{payload['prompt']}`")
    lines.append(f"max_new_tokens: `{payload['max_new_tokens']}`")
    lines.append("")
    lines.append("| bits | token_match_% | mean_key_mse | mean_value_mse | key_compression | value_compression |")
    lines.append("|---:|---:|---:|---:|---:|---:|")

    for row in payload["runs"]:
        s = row["kv_prefill_summary"]
        lines.append(
            f"| {row['bits']} | {row['token_match_percent']} | {s['mean_key_mse']:.6f} | {s['mean_value_mse']:.6f} | {s['mean_key_compression']:.2f}x | {s['mean_value_compression']:.2f}x |"
        )

    best = max(payload["runs"], key=lambda r: r["token_match_percent"])
    lines.append("")
    lines.append(f"Best token-match run: bits={best['bits']} ({best['token_match_percent']}%)")
    lines.append("")
    lines.append("## Best run output excerpts")
    lines.append("")
    lines.append("Baseline:")
    lines.append("")
    lines.append("```text")
    lines.append(best["baseline_text"])
    lines.append("```")
    lines.append("")
    lines.append("Quantized-cache emulation:")
    lines.append("")
    lines.append("```text")
    lines.append(best["quantized_cache_text"])
    lines.append("```")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--prompt", default="Explain TurboQuant in one paragraph.")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bits-list", default="3,4,5,6")
    parser.add_argument("--qjl", action="store_true", default=True)
    parser.add_argument("--qjl-sketch-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument("--output-json", default="reports/hf_quality_sweep.json")
    parser.add_argument("--output-md", default="reports/hf_quality_sweep.md")
    args = parser.parse_args()

    bits_list = [int(x.strip()) for x in args.bits_list.split(",") if x.strip()]

    tok, model = _load_hf(args.model_id, args.device, args.trust_remote_code)

    runs = []
    for b in bits_list:
        print(f"[sweep] running bits={b}")
        runs.append(
            _run_single(
                model,
                tok,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                bits=b,
                use_qjl=args.qjl,
                qjl_sketch_dim=args.qjl_sketch_dim,
                seed=args.seed,
            )
        )

    payload = {
        "model_id": args.model_id,
        "device": args.device,
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "use_qjl": args.qjl,
        "qjl_sketch_dim": args.qjl_sketch_dim,
        "runs": runs,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    _write_markdown_report(out_md, payload)

    print("=== Sweep summary ===")
    for r in runs:
        s = r["kv_prefill_summary"]
        print(
            f"bits={r['bits']} token_match={r['token_match_percent']}% "
            f"key_mse={s['mean_key_mse']:.4f} value_mse={s['mean_value_mse']:.4f}"
        )
    print(f"json: {out_json}")
    print(f"md:   {out_md}")


if __name__ == "__main__":
    main()
