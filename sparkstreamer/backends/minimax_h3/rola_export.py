# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sparkstreamer.errors import BackendContractError

from .weights import canonical_lora_key

ROLA_LEAVES = ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")
_TRAINING_KEY = re.compile(r"(?:base_model\.model\.)?transformer_blocks\.(\d+)\.attn\.rola\.(.+)")


def inference_rola_state(values: Mapping[str, Any], *, num_blocks: int = 50) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for key, value in values.items():
        canonical = canonical_lora_key(key)
        if ".attn.rola_context." in canonical or ".lora_A.context." in canonical:
            raise BackendContractError(
                "SGF+ checkpoint (writer adapter / attn.rola_context): the RoLA sidecar cannot carry "
                "the context writer; run it with native sparkstreamer infer and model.sgf_plus"
            )
        if ".attn.rola." not in canonical:
            continue
        match = _TRAINING_KEY.fullmatch(canonical)
        if match is None or match.group(2) not in ROLA_LEAVES:
            raise BackendContractError(f"unexpected RoLA training key {key!r}")
        name = f"blocks.{int(match.group(1))}.attn.rola.{match.group(2)}"
        if name in state:
            raise BackendContractError(f"duplicate RoLA key after renaming: {name}")
        state[name] = value
    expected = {f"blocks.{i}.attn.rola.{leaf}" for i in range(num_blocks) for leaf in ROLA_LEAVES}
    if set(state) != expected:
        raise BackendContractError(
            "RoLA state is incomplete: "
            f"missing={sorted(expected - set(state))[:4]} extra={sorted(set(state) - expected)[:4]}"
        )
    return state


def export_rola_sidecar(checkpoint: str | Path, output: str | Path, *, source: str = "ema") -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    root = Path(checkpoint)
    if source not in {"ema", "live"}:
        raise BackendContractError("RoLA export source must be 'ema' or 'live'")
    if not (root / "COMPLETE.json").is_file():
        raise BackendContractError(f"checkpoint is incomplete: {root}")
    manifest = json.loads((root / "checkpoint-manifest.json").read_text(encoding="utf-8"))
    rola = manifest.get("contract", {}).get("extras", {}).get("rola")
    if not isinstance(rola, Mapping):
        raise BackendContractError("checkpoint contract has no RoLA section")
    if source == "ema":
        payload = torch.load(root / "ema.pt", map_location="cpu", weights_only=True)
        if payload is None or payload.get("schema") != "sparkstreamer.minimax-h3-ema.v1":
            raise BackendContractError("checkpoint has no compatible EMA")
        values = payload["shadow"]
    else:
        values = torch.load(root / "adapter.pt", map_location="cpu", weights_only=True)["state"]
    state = {key: value.detach().contiguous() for key, value in inference_rola_state(values).items()}
    metadata = {
        "schema": "sparkstreamer.minimax-h3-rola-sidecar.v1",
        "rola_version": str(rola.get("version")),
        "rola_config": json.dumps(rola.get("config", {}), sort_keys=True),
        "source": source,
        "step": str(manifest.get("step")),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(output), metadata=metadata)
    return {"path": str(output), "tensors": len(state), **metadata}


def main(argv: Any = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", help="SparkStreamer checkpoint directory (checkpoint_model_XXXXXX)")
    parser.add_argument("output", help="destination .safetensors")
    parser.add_argument("--source", choices=["ema", "live"], default="ema")
    args = parser.parse_args(argv)
    print(json.dumps(export_rola_sidecar(args.checkpoint, args.output, source=args.source), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ROLA_LEAVES", "export_rola_sidecar", "inference_rola_state"]
