"""Validate TurboQuant via asymmetric attention-score fidelity on real HF KV cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from turboquant.polar_quant import PolarQuantizer
from turboquant.turboquant import TurboQuant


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


def _build_prompt(target_tokens: int, variant: int = 0) -> str:
    filler = (
        "The quarterly financial review discussed budgets, infrastructure plans, "
        "operations cadence, and staffing priorities. "
    )
    needle_codes = ["AURORA-7749", "NOVA-6121", "ORBIT-4902", "HELIOS-9011"]
    needle_code = needle_codes[variant % len(needle_codes)]
    needle = f"The secret project code name is {needle_code}."
    question = "What is the secret project code name?"

    repeats = max(8, target_tokens // 24)
    parts = []
    needle_idx = repeats // 2
    for i in range(repeats):
        if i == needle_idx:
            parts.append(needle + " ")
        parts.append(filler)
    return "".join(parts) + "\n" + question


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _block_bytes(block, *, packed_signs_accounting: bool) -> int:
    total = block.polar_block.packed_indices.nbytes + block.polar_block.norms.nbytes
    if block.qjl_block is not None:
        if packed_signs_accounting:
            total += (block.qjl_block.signs.size + 7) // 8
        else:
            total += block.qjl_block.signs.nbytes
        total += block.qjl_block.residual_norms.nbytes
    return int(total)


def _value_block_bytes(v_block) -> int:
    return int(v_block.packed_indices.nbytes + v_block.norms.nbytes)


def _extract_layers(past_key_values):
    # DynamicCache and legacy tuple/list support.
    if hasattr(past_key_values, "__iter__"):
        return list(iter(past_key_values))
    if isinstance(past_key_values, (tuple, list)):
        return list(past_key_values)
    raise ValueError("Unsupported cache structure")


def _parse_int_list(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def _parse_optional_int_list(value: str | None) -> list[int]:
    if value is None or not value.strip():
        return []
    return _parse_int_list(value)


def _effective_k_bits(
    base_bits: int,
    *,
    adaptive: bool,
    ratio: float,
    thresholds: tuple[float, float],
) -> int:
    if not adaptive:
        return base_bits

    lo, hi = thresholds
    if ratio > hi:
        return min(8, base_bits + 2)
    if ratio > lo:
        return min(8, base_bits + 1)
    return base_bits


def _write_markdown(path: Path, payload: dict) -> None:
    lines: list[str] = []
    lines.append("# HF Asymmetric Attention Validation Report")
    lines.append("")
    lines.append(f"Model: `{payload['model_id']}`")
    lines.append(f"Device: `{payload['device']}`")
    lines.append("")
    lines.append("| bits | context | compression_x | cosine_mean | top1_% | top5_% |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for row in payload["results"]:
        lines.append(
            f"| {row['bits']} | {row['context_len']} | {row['compression_ratio']:.2f} | "
            f"{row['cosine_mean']:.6f} | {row['top1_match_percent']:.1f} | {row['top5_match_percent']:.1f} |"
        )

    best = max(payload["results"], key=lambda r: r["cosine_mean"])
    lines.append("")
    lines.append(
        f"Best cosine run: bits={best['bits']}, context={best['context_len']}, cosine={best['cosine_mean']:.6f}"
    )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--contexts", default="512,2048")
    parser.add_argument("--bits-list", default="2,3,4")
    parser.add_argument(
        "--v-bits-list",
        default="",
        help="Optional value-bit list. If omitted, uses --bits-list.",
    )
    parser.add_argument(
        "--k-bits-list",
        default="",
        help="Optional key-bit list when adaptive mode is off. If omitted, uses --bits-list.",
    )
    parser.add_argument("--num-prompts", type=int, default=1)
    parser.add_argument(
        "--adaptive-k-by-norm",
        action="store_true",
        default=False,
        help="If set, choose K bits per head by K/V RMS norm ratio (base, base+1, base+2).",
    )
    parser.add_argument(
        "--kv-norm-thresholds",
        default="10,60",
        help="Two comma-separated thresholds for adaptive K bit selection.",
    )
    parser.add_argument(
        "--no-packed-signs-accounting",
        action="store_true",
        default=False,
        help="If set, counts QJL signs as int8 storage (legacy overestimate).",
    )
    parser.add_argument("--qjl-sketch-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    parser.add_argument("--output-json", default="reports/hf_attention_asymmetric_validation.json")
    parser.add_argument("--output-md", default="reports/hf_attention_asymmetric_validation.md")
    args = parser.parse_args()

    contexts = _parse_int_list(args.contexts)
    bit_list = _parse_int_list(args.bits_list)
    k_bit_list = _parse_optional_int_list(args.k_bits_list)
    v_bit_list = _parse_optional_int_list(args.v_bits_list)
    if not k_bit_list:
        k_bit_list = bit_list
    if not v_bit_list:
        v_bit_list = bit_list
    if len(k_bit_list) != len(bit_list) or len(v_bit_list) != len(bit_list):
        raise ValueError("k-bits-list and v-bits-list must match bits-list length when provided")

    thresholds_raw = _parse_int_list(args.kv_norm_thresholds)
    if len(thresholds_raw) != 2:
        raise ValueError("--kv-norm-thresholds must contain exactly two values")
    thresholds = (float(thresholds_raw[0]), float(thresholds_raw[1]))

    packed_signs_accounting = not args.no_packed_signs_accounting

    tok, model = _load_hf(args.model_id, args.device, args.trust_remote_code)

    results: list[dict] = []

    import torch

    for ctx in contexts:
        for i, bits in enumerate(bit_list):
            base_k_bits = int(k_bit_list[i])
            v_bits = int(v_bit_list[i])
            checks = 0
            cosines: list[float] = []
            top1 = 0
            top5 = 0
            compressed_bytes = 0.0
            fp16_bytes = 0.0
            seq_len_observed = 0
            layers_observed = 0
            heads_observed = 0

            for pidx in range(max(args.num_prompts, 1)):
                prompt = _build_prompt(ctx, variant=pidx)
                batch = tok(prompt, return_tensors="pt", truncation=True, max_length=ctx)
                input_ids = batch["input_ids"].to(model.device)
                attention_mask = batch["attention_mask"].to(model.device)

                with torch.no_grad():
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=True,
                        return_dict=True,
                    )

                layers = _extract_layers(out.past_key_values)

                sample_k = layers[0][0]
                _, n_heads, seq_len, head_dim = sample_k.shape
                seq_len_observed = int(seq_len)
                layers_observed = int(len(layers))
                heads_observed = int(n_heads)

                for li, layer in enumerate(layers):
                    key_t = layer[0]
                    value_t = layer[1]
                    k = key_t.detach().float().cpu().numpy()[0]  # (H, S, D)
                    v = value_t.detach().float().cpu().numpy()[0]  # (H, S, D)

                    for h in range(n_heads):
                        keys_h = k[h]  # (S, D)
                        vals_h = v[h]  # (S, D)

                        # Outlier-aware heuristic: allocate more K bits where K/V norm ratio is high.
                        k_rms = float(np.sqrt(np.mean(keys_h * keys_h)))
                        v_rms = float(np.sqrt(np.mean(vals_h * vals_h)))
                        kv_ratio = k_rms / max(v_rms, 1e-8)
                        k_bits = _effective_k_bits(
                            base_k_bits,
                            adaptive=args.adaptive_k_by_norm,
                            ratio=kv_ratio,
                            thresholds=thresholds,
                        )

                        tq = TurboQuant(
                            dim=head_dim,
                            bits=k_bits,
                            use_qjl=True,
                            qjl_sketch_dim=args.qjl_sketch_dim,
                            rotation_seed=args.seed + li * 131 + h,
                            codebook_seed=args.seed + li * 131 + h,
                            qjl_seed=args.seed + li * 131 + h,
                        )
                        k_block = tq.quantize(keys_h)

                        vq = PolarQuantizer(
                            dim=head_dim,
                            bits=v_bits,
                            rotation_seed=args.seed + 5000 + li * 97 + h,
                            codebook_seed=args.seed + 5000 + li * 97 + h,
                        )
                        v_block = vq.quantize(vals_h)

                        q = keys_h[-1:, :]  # (1, D)

                        real = (q @ keys_h.T).reshape(-1)
                        est = tq.estimate_inner_products(q, k_block).reshape(-1)

                        cosines.append(_cosine(real, est))

                        real_top1 = int(np.argmax(real))
                        est_top1 = int(np.argmax(est))
                        if real_top1 == est_top1:
                            top1 += 1

                        k_top = min(5, est.shape[0])
                        est_topk = np.argpartition(est, -k_top)[-k_top:]
                        if real_top1 in est_topk:
                            top5 += 1

                        checks += 1
                        compressed_bytes += _block_bytes(
                            k_block,
                            packed_signs_accounting=packed_signs_accounting,
                        ) + _value_block_bytes(v_block)
                        fp16_bytes += (keys_h.nbytes + vals_h.nbytes)

            results.append(
                {
                    "bits": bits,
                    "k_bits_base": base_k_bits,
                    "v_bits": v_bits,
                    "context_len": seq_len_observed,
                    "layers": layers_observed,
                    "heads": heads_observed,
                    "prompts": max(args.num_prompts, 1),
                    "adaptive_k_by_norm": bool(args.adaptive_k_by_norm),
                    "packed_signs_accounting": bool(packed_signs_accounting),
                    "checks": checks,
                    "cosine_mean": float(np.mean(cosines) if cosines else 0.0),
                    "top1_match_percent": float(100.0 * top1 / max(checks, 1)),
                    "top5_match_percent": float(100.0 * top5 / max(checks, 1)),
                    "compression_ratio": float(fp16_bytes / max(compressed_bytes, 1.0)),
                }
            )

            print(
                f"ctx={seq_len_observed} bits={bits} kbits={base_k_bits} vbits={v_bits} "
                f"prompts={max(args.num_prompts, 1)} cos={results[-1]['cosine_mean']:.6f} "
                f"top1={results[-1]['top1_match_percent']:.1f}% "
                f"top5={results[-1]['top5_match_percent']:.1f}% "
                f"comp={results[-1]['compression_ratio']:.2f}x"
            )

    payload = {
        "model_id": args.model_id,
        "device": args.device,
        "contexts": contexts,
        "bits_list": bit_list,
        "k_bits_list": k_bit_list,
        "v_bits_list": v_bit_list,
        "num_prompts": max(args.num_prompts, 1),
        "adaptive_k_by_norm": bool(args.adaptive_k_by_norm),
        "kv_norm_thresholds": list(thresholds),
        "packed_signs_accounting": bool(packed_signs_accounting),
        "results": results,
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    _write_markdown(out_md, payload)

    print(f"json: {out_json}")
    print(f"md:   {out_md}")


if __name__ == "__main__":
    main()
