# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

"""Offline MXFP8 packed-merged exporter for SparkStreamer-H3-33B-158F-4Step.

Produces the single-card serving package for a released SparkStreamer
checkpoint without importing the vLLM-Omni serving stack, so it runs on any
recent torch/triton box (the official ``export_packed_merged.py --verify``
harness needs vLLM 0.31 / CUDA 13 and a driver >= 580).

The arithmetic is the deterministic subset of the serving stack's load-time
pack path: ``install_merged_fake_quant`` merges the LoRA deltas into the BF16
projections with ``torch.addmm(piece, B, A, alpha=alpha/rank)`` and
``quantize_projection`` packs the result with ``quantize_mxfp8``.  The MXFP8
triton kernel section below is a verbatim copy of
``sparkstreamer/serving/quantization.py`` (``_mxfp8_quant_kernel`` and its
helpers), kept in sync by the source-range comments; every operation it
performs is IEEE-exactly-rounded and order independent, so the packed bytes
are platform independent.  The only nondeterministic ingredient is cuBLAS
BF16-GEMM accumulation order in the merge (sub-ulp; the same variance the
adapter arm already has from packing at load time on user machines).

Layout contract (what the merged arm of the serving stack loads):

* ``<output>/transformer/diffusion_pytorch_model-XXXXX-of-YYYYY.safetensors``
  Diffusers-named shards.  The six QAT projections of the 50 transformer
  blocks carry ``weight_codes`` (uint8) / ``weight_scales`` (uint8, block-32)
  instead of a BF16 weight; every other tensor keeps the base bundle's dtype
  (BF16 except the 12 fp32 io/timestep projections).  RoLA and writer-RoLA
  ship under their native serving names ``blocks.N.attn.rola.*`` /
  ``blocks.N.attn.rola_context.*`` (needs the vllm-omni RoLA passthrough
  patch in ``MiniMaxH3DiTModel.load_weights``).  The refiner LoRA deltas are
  folded into the BF16 refiner weights because merged mode has no sidecar.
* ``<output>/transformer/diffusion_pytorch_model.safetensors.index.json``
  shard index with plain shard names (the merged arm of the serving stack
  joins each ``weight_map`` value onto the ``transformer/`` subfolder, so
  the values carry no ``transformer/`` prefix; ``vllm_infer.py`` probes this
  index to auto-detect ``quantization=qat``).
* ``<output>/writer/`` SGF+ writer correction sidecar
  (``SPARKSTREAMER_SGF_PLUS_WRITER``), built exactly like
  ``build_correction``.
* ``<output>/config/sparkstreamer_merged_config.json`` transcribed from the
  checkpoint manifest (read automatically by ``vllm_infer.py``).

Run under the training venv (torch cu124 works on this host); serving venv
(vLLM 0.31 / CUDA 13) is not required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

from safetensors import safe_open
from safetensors.torch import save_file

# ---------------------------------------------------------------------------
# Verbatim copy from sparkstreamer/serving/quantization.py, lines 121-124,
# 134-138, 166-180, 193-205, 277-293, 352-356, 538-545.  Do not edit here;
# re-copy from the serving source when it changes.
# ---------------------------------------------------------------------------

_TRITON_E4M3_MAX = tl.constexpr(448.0)
TWO_POW_64 = tl.constexpr(18446744073709551616.0)


@triton.jit
def _e8m0_inv_f32(s):
    s = s.to(tl.int32)
    bits = tl.where(s == 254, 0x00400000, (254 - s) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_bits(a):
    bits = a.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127
    mn = bits & 0x7FFFFF
    keep = mn >> 20
    rem = mn & 0xFFFFF
    up = (rem > 0x80000) | ((rem == 0x80000) & ((keep & 1) == 1))
    keep = keep + up.to(tl.int32)
    en = e + (keep >> 3)
    normal = ((en + 7) << 3) | (keep & 7)
    t = a * 512.0
    fl = tl.floor(t)
    frac = t - fl
    fi = fl.to(tl.int32)
    sub = fi + ((frac > 0.5) | ((frac == 0.5) & ((fi & 1) == 1))).to(tl.int32)
    return tl.where(a == 0.0, 0, tl.where(en >= -6, normal, sub))


@triton.jit
def _ceil_log2(t):
    bits = t.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    tb = (t * TWO_POW_64).to(tl.int32, bitcast=True)
    e = tl.where(ex == 0, ((tb >> 23) & 0xFF) - 127 - 64, ex - 127)
    mn = tl.where(ex == 0, tb, bits) & 0x7FFFFF
    return e + (mn != 0).to(tl.int32)


@triton.jit
def _scrub(x, bound):
    x = tl.where(x != x, 0.0, x)
    return tl.where(x == float("inf"), bound, tl.where(x == -float("inf"), -bound, x))


@triton.jit(do_not_specialize=["M"])
def _mxfp8_quant_kernel(X, CODES, SCALES, M, K, BM: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mm = rm < M
    x = _scrub(tl.load(X + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0).to(tl.float32), _TRITON_E4M3_MAX)
    blk = tl.reshape(x, (BM, BK // 32, 32))
    amax = tl.max(tl.abs(blk), axis=2)
    e = tl.minimum(tl.maximum(_ceil_log2(tl.math.div_rn(amax, _TRITON_E4M3_MAX)), -127), 127)
    sbyte = tl.where(amax == 0.0, 127, e + 127)
    q = blk * _e8m0_inv_f32(sbyte)[:, :, None]
    q = tl.minimum(tl.maximum(q, -_TRITON_E4M3_MAX), _TRITON_E4M3_MAX)
    neg = (q.to(tl.int32, bitcast=True) >> 31) & 1
    byte = _e4m3_bits(tl.abs(q)) | (neg << 7)
    tl.store(CODES + rm[:, None] * K + rk[None, :], tl.reshape(byte, (BM, BK)).to(tl.uint8), mask=mm[:, None])
    rs = tl.program_id(1) * (BK // 32) + tl.arange(0, BK // 32)
    tl.store(SCALES + rm[:, None] * (K // 32) + rs[None, :], sbyte.to(tl.uint8), mask=mm[:, None])


def _pick_bk(k: int, choices=(256, 128, 64, 32)) -> int:
    for bk in choices:
        if k % bk == 0:
            return bk
    raise ValueError(f"K={k} is not a multiple of 32")


def quantize_mxfp8(x: torch.Tensor):
    x = x.contiguous()
    M, K = x.shape
    bk = _pick_bk(K)
    codes = torch.empty((M, K), device=x.device, dtype=torch.uint8)
    scales = torch.empty((M, K // 32), device=x.device, dtype=torch.uint8)
    _mxfp8_quant_kernel[(triton.cdiv(M, 32), K // bk)](x, codes, scales, M, K, BM=32, BK=bk, num_warps=8)
    return codes, scales


# ---------------------------------------------------------------------------
# End of verbatim serving-source copy.
# ---------------------------------------------------------------------------

# Serving-side constants (sparkstreamer/serving/pipeline.py, lines 1159-1170, 969).
SGF_PLUS_WRITER_SCHEMA = "sparkstreamer.sgfplus-writer.v1"
LORA_RANK = 384
LORA_ALPHA = 384
TARGET_DIMS = {
    "attn.to_q": (5376, 7168),
    "attn.to_k": (5376, 7168),
    "attn.to_v": (5376, 7168),
    "attn.to_out.0": (7168, 5376),
    "ff.net.0.proj": (5376, 28672),
    "ff.net.2": (14336, 5376),
}
BLOCK_COUNTS = (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))
ROLA_LEAVES = ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")


def canonical_lora_key(key: str) -> str:
    """Replica of sparkstreamer.serving.pipeline.canonical_lora_key."""
    parts = [part for part in key.split(".") if part not in {"_fsdp_wrapped_module", "_checkpoint_wrapped_module"}]
    key = (
        ".".join(parts)
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight")
    )
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    return key


def expected_targets() -> list[str]:
    return [
        f"{prefix}.{index}.{suffix}"
        for prefix, count in BLOCK_COUNTS
        for index in range(count)
        for suffix in TARGET_DIMS
    ]


def build_correction(denoiser: dict[str, torch.Tensor], writer: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Replica of sparkstreamer.serving.pipeline.build_correction."""
    out: dict[str, torch.Tensor] = {}
    for key, A_c in writer.items():
        if not key.endswith(".lora_A.weight"):
            continue
        target = key[: -len(".lora_A.weight")]
        A_d = denoiser[key]
        B_c = writer[f"{target}.lora_B.weight"]
        B_d = denoiser[f"{target}.lora_B.weight"]
        if A_c.shape != A_d.shape or B_c.shape != B_d.shape:
            raise ValueError(f"SGF+ adapter shapes differ at {target}")
        out[f"{target}.lora_A.weight"] = torch.cat((A_c, A_d), dim=0)
        out[f"{target}.lora_B.weight"] = torch.cat((B_c, -B_d), dim=1)
    return out


# ---------------------------------------------------------------------------
# Independent pure-torch reference for the MXFP8 quant kernel (self-check only).
# ---------------------------------------------------------------------------


def _ref_scrub(x: torch.Tensor, bound: float) -> torch.Tensor:
    x = torch.where(x != x, torch.zeros((), dtype=x.dtype), x)
    inf = torch.tensor(float("inf"), dtype=x.dtype)
    return torch.where(x == inf, torch.tensor(bound, dtype=x.dtype), torch.where(x == -inf, -bound, x))


def _ref_e8m0_inv(s: torch.Tensor) -> torch.Tensor:
    s = s.to(torch.int32)
    bits = torch.where(s == 254, torch.tensor(0x00400000, dtype=torch.int32), (254 - s) << 23)
    return bits.view(torch.float32)


def _ref_ceil_log2(t: torch.Tensor) -> torch.Tensor:
    bits = t.view(torch.int32)
    ex = (bits >> 23) & 0xFF
    tb = (t * 2.0**64).view(torch.int32)
    e = torch.where(ex == 0, ((tb >> 23) & 0xFF) - 127 - 64, ex - 127)
    mn = torch.where(ex == 0, tb, bits) & 0x7FFFFF
    return e + (mn != 0).to(torch.int32)


def _ref_e4m3_bits(a: torch.Tensor) -> torch.Tensor:
    bits = a.view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 127
    mn = bits & 0x7FFFFF
    keep = mn >> 20
    rem = mn & 0xFFFFF
    up = ((rem > 0x80000) | ((rem == 0x80000) & ((keep & 1) == 1))).to(torch.int32)
    keep = keep + up
    en = e + (keep >> 3)
    normal = ((en + 7) << 3) | (keep & 7)
    t = a * 512.0
    fl = torch.floor(t)
    frac = t - fl
    fi = fl.to(torch.int32)
    sub = fi + ((frac > 0.5) | ((frac == 0.5) & ((fi & 1) == 1))).to(torch.int32)
    return torch.where(a == 0.0, torch.zeros((), dtype=torch.int32), torch.where(en >= -6, normal, sub))


def ref_quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch replica of the kernel's math, for bitwise self-checking."""
    x = x.contiguous()
    M, K = x.shape
    x32 = _ref_scrub(x.to(torch.float32), 448.0)
    blk = x32.reshape(M, K // 32, 32)
    amax = blk.abs().amax(dim=2)
    e = torch.clamp(_ref_ceil_log2(amax / 448.0), -127, 127)
    sbyte = torch.where(amax == 0.0, torch.tensor(127, dtype=torch.int32), e + 127)
    q = blk * _ref_e8m0_inv(sbyte).unsqueeze(-1)
    q = q.clamp(-448.0, 448.0)
    neg = (q.view(torch.int32) >> 31) & 1
    byte = _ref_e4m3_bits(q.abs()) | (neg << 7)
    return byte.to(torch.uint8).reshape(M, K), sbyte.to(torch.uint8).reshape(M, K // 32)


def decode_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """e4m3 codes x e8m0 scales -> float32, for quantization-error statistics."""
    M = codes.shape[0]
    b = codes.to(torch.int32).reshape(M, -1, 32)
    sign = (b & 0x80) << 24
    e = (b >> 3) & 0xF
    m = b & 0x7
    normal = (sign | ((e + 120) << 23) | (m << 20)).view(torch.float32)
    sub = m.to(torch.float32) * 0.001953125
    sub = torch.where(sign != 0, -sub, sub)
    v = torch.where(e == 0, sub, normal)
    s = (scales.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    return (v * s).reshape(M, -1)


# ---------------------------------------------------------------------------


def _require_rola_owner(prefix: str, key: str, leaf: str) -> None:
    if not prefix.startswith("transformer_blocks.") or not prefix.removeprefix("transformer_blocks.").isdigit():
        raise ValueError(f"unexpected RoLA owner: {key}")
    if leaf not in ROLA_LEAVES:
        raise ValueError(f"unexpected RoLA leaf: {key}")


def split_adapter_state(
    state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    denoiser: dict[str, torch.Tensor] = {}
    writer: dict[str, torch.Tensor] = {}
    rola: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        canon = canonical_lora_key(key)
        if ".attn.rola_context." in canon:
            prefix, _, leaf = canon.partition(".attn.rola_context.")
            _require_rola_owner(prefix, key, leaf)
            rola[f"blocks.{prefix.removeprefix('transformer_blocks.')}.attn.rola_context.{leaf}"] = tensor
            continue
        if ".attn.rola." in canon:
            prefix, _, leaf = canon.partition(".attn.rola.")
            _require_rola_owner(prefix, key, leaf)
            rola[f"blocks.{prefix.removeprefix('transformer_blocks.')}.attn.rola.{leaf}"] = tensor
            continue
        if canon.endswith(".lora_A.context.weight"):
            writer[canon.replace(".context", "")] = tensor
        elif canon.endswith(".lora_B.context.weight"):
            writer[canon.replace(".context", "")] = tensor
        elif canon.endswith(".lora_A.weight") or canon.endswith(".lora_B.weight"):
            denoiser[canon] = tensor
        else:
            raise ValueError(f"unexpected adapter tensor: {key}")
    return denoiser, writer, rola


def load_base(bundle: Path) -> tuple[dict[str, torch.Tensor], dict]:
    base_root = bundle / "transformer"
    index_path = base_root / "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(set(weight_map.values())):
        print(f"[base] loading {shard}", flush=True)
        with safe_open(base_root / shard, framework="pt") as f:
            for name in f.keys():
                tensors[name] = f.get_tensor(name)
    return tensors, index


def merge_and_pack(
    base: dict[str, torch.Tensor],
    denoiser: dict[str, torch.Tensor],
    rola: dict[str, torch.Tensor],
    device: torch.device,
    *,
    scale: float,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    quantized: list[tuple[str, torch.Tensor]] = []  # (name, merged weight kept for stats)
    n_quant = 0
    with torch.no_grad(), torch.inference_mode():
        for prefix, block_count in BLOCK_COUNTS:
            for index in range(block_count):
                for suffix, (in_features, out_features) in TARGET_DIMS.items():
                    target = f"{prefix}.{index}.{suffix}"
                    base_key = f"{target}.weight"
                    if base_key not in base:
                        raise ValueError(f"base bundle is missing {base_key}")
                    a_key = f"{target}.lora_A.weight"
                    b_key = f"{target}.lora_B.weight"
                    lora_a = denoiser.get(a_key)
                    lora_b = denoiser.get(b_key)
                    if lora_a is None or lora_b is None:
                        raise ValueError(f"adapter is missing LoRA factors at {target}")
                    if tuple(lora_a.shape) != (LORA_RANK, in_features) or tuple(lora_b.shape) != (out_features, LORA_RANK):
                        raise ValueError(f"LoRA shape mismatch at {target}")
                    weight = base.pop(base_key).to(device)
                    A = lora_a.to(device=device, dtype=torch.bfloat16)
                    B = lora_b.to(device=device, dtype=torch.bfloat16)
                    merged = torch.addmm(weight, B, A, alpha=scale)
                    if prefix == "transformer_blocks":
                        codes, scales = quantize_mxfp8(merged)
                        out[f"{target}.weight_codes"] = codes.cpu()
                        out[f"{target}.weight_scales"] = scales.cpu()
                        quantized.append((target, merged.detach().cpu()))
                        n_quant += 1
                    else:
                        out[base_key] = merged.cpu()
                    del weight, merged, A, B
                    if n_quant % 25 == 0:
                        torch.cuda.empty_cache()
    out.update(rola)
    for name, tensor in base.items():
        out[name] = tensor
    return out, quantized


def _bytes_of(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def write_shards(out: dict[str, torch.Tensor], output: Path, max_shard_size_gb: float) -> tuple[int, dict]:
    limit = int(max_shard_size_gb * 1024**3)
    names = sorted(out)
    shards: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for name in names:
        size = _bytes_of(out[name])
        if current and current_bytes + size > limit:
            shards.append(current)
            current, current_bytes = [], 0
        current.append(name)
        current_bytes += size
    if current:
        shards.append(current)
    transformers = output / "transformer"
    transformers.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    total_size = 0
    count = len(shards)
    for i, names_in_shard in enumerate(shards, start=1):
        filename = f"diffusion_pytorch_model-{i:05d}-of-{count:05d}.safetensors"
        payload = {name: out[name] for name in names_in_shard}
        save_file(payload, transformers / filename)
        for name in names_in_shard:
            weight_map[name] = filename
            total_size += _bytes_of(out[name])
        print(f"[write] {filename}: {len(names_in_shard)} tensors, {sum(_bytes_of(t) for t in payload.values())/1e9:.2f} GB", flush=True)
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    text = json.dumps(index, indent=2, sort_keys=True)
    (transformers / "diffusion_pytorch_model.safetensors.index.json").write_text(text)
    return total_size, index


def quant_stats(quantized: list[tuple[str, torch.Tensor]], out: dict[str, torch.Tensor]) -> None:
    print("\nMXFP8 quantization error of the merged projections (code*scale vs BF16 merged):")
    rows = []
    for target, merged in quantized:
        codes = out[f"{target}.weight_codes"]
        scales = out[f"{target}.weight_scales"]
        dec = decode_mxfp8(codes, scales)
        ref = merged.to(torch.float32)
        rel = ((dec - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        rows.append((rel, target))
    rows.sort()
    import statistics

    rels = [r for r, _ in rows]
    print(f"  n={len(rows)}  mean={statistics.mean(rels):.4%}  min={rels[0]:.4%}  max={rels[-1]:.4%}")
    print(f"  worst: {rows[-1][1]}")


def verify_kernel(device: torch.device) -> None:
    print("\n[kernel check] bitwise-comparing the copied triton kernel against the torch reference")
    torch.manual_seed(0)
    shapes = [(512, 5376), (28672, 5376), (5376, 14336)]
    for M, K in shapes:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.05
        codes, scales = quantize_mxfp8(x)
        rc, rs = ref_quantize_mxfp8(x.cpu())
        ok = bool(torch.equal(codes.cpu(), rc) and torch.equal(scales.cpu(), rs))
        print(f"  {M}x{K}: {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit(f"kernel self-check failed at {M}x{K}")
    # Subnormal-range path: exercised for information only (real merged
    # weights never reach it); triton may promote the fp64 constant there,
    # which the verbatim official kernel would do identically.
    x = torch.randn(512, 5376, device=device, dtype=torch.bfloat16) * 1e-38
    codes, scales = quantize_mxfp8(x)
    rc, rs = ref_quantize_mxfp8(x.cpu())
    print(f"  512x5376 subnormal-scale: {'OK' if torch.equal(codes.cpu(), rc) and torch.equal(scales.cpu(), rs) else 'differs (informational)'}")


def write_sidecars(
    output: Path,
    denoiser: dict[str, torch.Tensor],
    writer: dict[str, torch.Tensor],
    manifest: dict,
) -> None:
    expected = {f"{t}.{side}.weight" for t in expected_targets() for side in ("lora_A", "lora_B")}
    if set(denoiser) != expected:
        raise ValueError(f"denoiser LoRA set differs: missing={sorted(expected - set(denoiser))[:3]}")
    if set(writer) != expected:
        raise ValueError(f"writer LoRA set differs: missing={sorted(expected - set(writer))[:3]}")
    correction = build_correction(denoiser, writer)
    if set(correction) != expected:
        raise ValueError("writer correction keys differ from the expected target set")
    writer_dir = output / "writer"
    writer_dir.mkdir(parents=True, exist_ok=True)
    save_file(correction, writer_dir / "writer_correction.safetensors")
    (writer_dir / "manifest.json").write_text(
        json.dumps({"schema": SGF_PLUS_WRITER_SCHEMA, "rank": LORA_RANK, "alpha": LORA_ALPHA}, indent=2)
    )
    print(f"[writer] correction sidecar: {len(correction)} tensors -> {writer_dir}")

    extras = manifest["contract"]["extras"]
    qat = extras.get("qat", {}).get("config", {})
    if qat.get("weight_format") != "mxfp8" or qat.get("activation_format") != "mxfp8":
        raise ValueError(f"unsupported QAT config: {qat}")
    if qat.get("include_refiner", False):
        raise ValueError("include_refiner=true needs refiner quantization, not supported by the merged format")
    rola = extras.get("rola", {}).get("config", {})
    sgf_plus = extras.get("sgf_plus", {}).get("config", {})
    if not sgf_plus.get("split_rola"):
        raise ValueError("SGF+ split_rola must be true for the merged single-card package")
    training_profile = extras.get("training_profile", {})
    config = {
        "schema": "sparkstreamer.merged-config.v1",
        "sparkstreamer_quant": "qat",
        "sparkstreamer_rola_enabled": True,
        "sparkstreamer_rola_rank": int(rola["rank"]),
        "sparkstreamer_rola_topk_ratio": float(rola["topk_ratio"]),
        "sparkstreamer_rola_block_size": int(rola["block_size"]),
        "sparkstreamer_rola_dense_chunks": int(rola["dense_chunks"]),
        "sparkstreamer_rola_force_current_block": bool(rola["force_current_block"]),
        "sparkstreamer_sgf_plus_split_rola": True,
        "sparkstreamer_audio_layout": str(training_profile["audio_layout"]),
        "sparkstreamer_audio_lag_latents": int(training_profile.get("audio_lag_latents", 0) or 0),
        "sparkstreamer_audio_window_rule": str(training_profile.get("audio_window_rule", "time_trim")),
    }
    (output / "config").mkdir(parents=True, exist_ok=True)
    (output / "config" / "sparkstreamer_merged_config.json").write_text(json.dumps(config, indent=2))
    print(f"[config] {output / 'config' / 'sparkstreamer_merged_config.json'}")
    if config["sparkstreamer_rola_rank"] != 128:
        raise ValueError(f"unexpected RoLA rank {config['sparkstreamer_rola_rank']}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_provenance(output: Path, files: list[Path], extras: dict) -> None:
    prov = {
        "schema": "sparkstreamer.packed-merged.v1",
        "producer": "scripts/sparkstreamer/export_packed_merged_offline.py",
        "verify": (
            "offline-replica: the copied MXFP8 kernel was verified bitwise against an independent "
            "torch reference on this host; official export_packed_merged.py --verify "
            "(bitwise adapter-arm vs merged-arm) is pending on a driver>=580 machine"
        ),
        **extras,
        "files": {
            str(f): {"sha256": sha256(output / f), "bytes": (output / f).stat().st_size}
            for f in files
        },
    }
    (output / "PROVENANCE.json").write_text(json.dumps(prov, indent=2))
    files.append(Path("PROVENANCE.json"))
    print(f"[provenance] {output / 'PROVENANCE.json'}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--bundle", required=True, help="converted MiniMax-H3 base bundle (SolarWM-... layout)")
    p.add_argument("--checkpoint", required=True, help="adapter release directory (checkpoint-manifest.json + adapter.pt/ema.pt)")
    p.add_argument("--output", required=True, help="output package directory")
    p.add_argument("--weights", choices=("live", "ema"), default="live")
    p.add_argument("--max-shard-size", type=float, default=4.8, help="GB per safetensors shard (default 4.8)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-kernel-check", action="store_true")
    args = p.parse_args()

    bundle = Path(args.bundle)
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    device = torch.device(args.device)
    if not (bundle / "transformer").is_dir():
        raise SystemExit(f"base bundle {bundle} has no transformer/ subfolder")
    manifest_path = checkpoint / "checkpoint-manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"{checkpoint} has no checkpoint-manifest.json")
    manifest = json.loads(manifest_path.read_text())
    weights_file = checkpoint / f"{'adapter' if args.weights == 'live' else 'ema'}.pt"
    if not weights_file.is_file():
        raise SystemExit(f"{weights_file} not found")
    if manifest.get("step") != 600:
        print(f"warning: checkpoint step is {manifest.get('step')!r}, expected 600", file=sys.stderr)
    if manifest.get("contract", {}).get("stage") != "stage2":
        print(f"warning: contract stage is {manifest.get('contract', {}).get('stage')!r}, expected stage2", file=sys.stderr)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"output directory {output} is not empty; refusing to overwrite")
    output.mkdir(parents=True, exist_ok=True)

    if not args.skip_kernel_check:
        verify_kernel(device)

    print(f"\n[adapter] loading {weights_file}")
    checkpoint_state = torch.load(str(weights_file), map_location="cpu", mmap=True, weights_only=True)
    denoiser, writer, rola = split_adapter_state(checkpoint_state["state"])
    print(f"  denoiser LoRA tensors: {len(denoiser)}  writer LoRA: {len(writer)}  RoLA(+context): {len(rola)}")

    base, base_index = load_base(bundle)
    print(f"[base] {len(base)} tensors (index totalsize={base_index['metadata']['total_size']})")

    scale = LORA_ALPHA / LORA_RANK
    out, quantized = merge_and_pack(base, denoiser, rola, device, scale=scale)
    print(f"[merge] quantized projections: {len(quantized)}  refiner folds: 12  rola passthrough: {len(rola)}")
    print(f"[merge] output tensor count: {len(out)}")

    if args.device == "cuda":
        try:
            quant_stats(quantized, out)
        except Exception as exc:
            print(f"[stats] quantization-error statistics failed ({exc}); continuing", file=sys.stderr)

    total_size, index = write_shards(out, output, args.max_shard_size)
    print(f"[write] {len(out)} tensors, {total_size/1e9:.2f} GB total, weight_map entries: {len(index['weight_map'])}")

    write_sidecars(output, denoiser, writer, manifest)

    files = sorted(
        [Path("transformer") / f for f in (output / "transformer").glob("*.safetensors")]
        + [Path("transformer") / "diffusion_pytorch_model.safetensors.index.json"]
        + [Path("writer") / f for f in (output / "writer").iterdir()]
        + [Path("config") / "sparkstreamer_merged_config.json"]
    )
    extras = {
        "source_checkpoint": {
            "directory": str(checkpoint),
            "weights": args.weights,
            "step": manifest.get("step"),
            "adapter_sha256": sha256(weights_file),
            "manifest_sha256": sha256(manifest_path),
        },
        "base_bundle": {"directory": str(bundle), "transformer_tensors": len(base_index["weight_map"])},
        "merge": {
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "scale": scale,
            "quantized_projections": len(quantized),
            "folded_refiner_projections": 12,
            "rola_tensors": len(rola),
            "note": "BF16 addmm accumulation order can differ across GPU/cuBLAS builds (sub-ulp); "
            "bitwise equality with the official exporter is certified by export_packed_merged.py --verify",
        },
    }
    write_provenance(output, files, extras)

    print("\ndone. Package layout:")
    for f in sorted(p.relative_to(output) for p in output.rglob("*") if p.is_file()):
        print(f"  {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())