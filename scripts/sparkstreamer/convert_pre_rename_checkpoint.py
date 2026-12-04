# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
import struct
import sys
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_MANIFEST = "checkpoint-manifest.json"
_COMPLETE = "COMPLETE.json"
_OLD = re.compile(r"(?i)solarwm|sparkstream(?!er)")
_UPSTREAM = re.compile(r"SolarWM-Data|SolarWM-h3-33B-|SolarWM-H3-33B|SolarWM-models")
_RULES = (
    (re.compile(r"SPARKSTREAM(?!ER)"), "SPARKSTREAMER"),
    (re.compile(r"SparkStream(?!er)"), "SparkStreamer"),
    (re.compile(r"sparkstream(?!er)"), "sparkstreamer"),
    (re.compile(r"SolarWMH3Pipeline"), "SparkStreamerH3Pipeline"),
    (re.compile(r"SOLARWM"), "SPARKSTREAMER"),
    (re.compile(r"solarwm"), "sparkstreamer"),
)


def rename_identifier(value: str) -> str:

    if not _OLD.search(value) or "/" in value or "\\" in value or any(ch.isspace() for ch in value):
        return value
    if _UPSTREAM.search(value):
        return value
    for pattern, replacement in _RULES:
        value = pattern.sub(replacement, value)
    return value


def rename_tree(value: Any) -> tuple[Any, int]:

    if isinstance(value, str):
        renamed = rename_identifier(value)
        return renamed, int(renamed != value)
    if isinstance(value, Mapping):
        changes, items = 0, []
        for key, item in value.items():
            new_key, key_changes = rename_tree(key) if isinstance(key, str) else (key, 0)
            new_item, item_changes = rename_tree(item)
            changes += key_changes + item_changes
            items.append((new_key, new_item))
        if not changes:
            return value, 0
        try:
            return type(value)(items), changes
        except TypeError:
            return dict(items), changes
    if isinstance(value, (list, tuple)) and not hasattr(value, "_fields"):
        changes, items = 0, []
        for item in value:
            new_item, item_changes = rename_tree(item)
            changes += item_changes
            items.append(new_item)
        if not changes:
            return value, 0
        return type(value)(items), changes
    return value, 0


def _rename_module(module: str) -> str:
    for old in ("solarwm", "sparkstream"):
        if module == old or module.startswith(old + "."):
            return "sparkstreamer" + module[len(old):]
    return module


class _RenamingUnpickler(pickle.Unpickler):

    def find_class(self, module: str, name: str) -> Any:
        return super().find_class(_rename_module(module), name)


renaming_pickle = types.ModuleType("renaming_pickle")
renaming_pickle.Unpickler = _RenamingUnpickler
renaming_pickle.load = lambda file, **kwargs: _RenamingUnpickler(file, **kwargs).load()
renaming_pickle.__name__ = "renaming_pickle"


def _torch():
    import torch

    return torch


def load_pre_rename_pt(path: Path) -> Any:

    return _torch().load(path, map_location="cpu", mmap=True, weights_only=False, pickle_module=renaming_pickle)


def _place(src: Path, dst: Path, *, copy: bool) -> str:
    if not copy:
        try:
            os.link(src, dst)
            return "linked"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copied"


def _convert_json(src: Path, dst: Path) -> int:
    raw = src.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return -1
    renamed, changes = rename_tree(value)
    if not changes:
        return 0
    dst.write_text(json.dumps(renamed, ensure_ascii=False, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    return changes


def _convert_pt(src: Path, dst: Path) -> int:
    value = load_pre_rename_pt(src)
    renamed, changes = rename_tree(value)
    if not changes:
        return 0
    _torch().save(renamed, dst)
    return changes


def _convert_safetensors(src: Path, dst: Path) -> int:
    with src.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
        renamed, changes = rename_tree(header)
        if not changes:
            return 0
        body = json.dumps(renamed, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        body += b" " * (-len(body) % 8)
        with dst.open("wb") as out:
            out.write(struct.pack("<Q", len(body)))
            out.write(body)
            shutil.copyfileobj(handle, out, 64 << 20)
    return changes


def convert_yaml_text(text: str) -> tuple[str, int]:

    changes = 0

    def word(match: re.Match[str]) -> str:
        nonlocal changes
        token = match.group(0)
        if "/" in token or "\\" in token:
            return token
        renamed = re.sub(
            r"[A-Za-z0-9_.-]+", lambda inner: rename_identifier(inner.group(0)), token
        )
        changes += int(renamed != token)
        return renamed

    return re.sub(r"[^\s'\"]+", word, text), changes


def _reseal_checkpoint(dst: Path) -> list[str]:

    from sparkstreamer.runtime.serialization import canonical_json_bytes

    manifest = json.loads((dst / _MANIFEST).read_bytes())
    missing = []
    for record in manifest.get("files", []):
        target = dst / record["path"]
        if target.is_file():
            record["size"] = target.stat().st_size
        else:
            missing.append(record["path"])
    manifest_bytes = canonical_json_bytes(manifest)
    (dst / _MANIFEST).unlink(missing_ok=True)
    (dst / _MANIFEST).write_bytes(manifest_bytes)
    complete = json.loads((dst / _COMPLETE).read_bytes())
    complete["manifest_digest"] = hashlib.blake2s(manifest_bytes).hexdigest()
    complete["step"] = manifest["step"]
    (dst / _COMPLETE).unlink(missing_ok=True)
    (dst / _COMPLETE).write_bytes(canonical_json_bytes(complete))
    return missing


def convert_directory(src: Path, dst: Path, *, copy: bool = False, log=print) -> dict[str, str]:

    src, dst = src.resolve(), dst.resolve()
    if not src.is_dir():
        raise SystemExit(f"not a directory: {src}")
    if dst.exists():
        raise SystemExit(f"output already exists: {dst}")
    if dst == src or src in dst.parents:
        raise SystemExit("output must be outside the source directory")
    report: dict[str, str] = {}
    for path in sorted(src.rglob("*")):
        relative = path.relative_to(src)
        target = dst / relative
        if path.is_symlink():
            raise SystemExit(f"symlinks are not converted: {relative}")
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        changes = 0
        if suffix == ".json":
            changes = _convert_json(path, target)
        elif suffix in (".yaml", ".yml"):
            text, changes = convert_yaml_text(path.read_text(encoding="utf-8"))
            if changes:
                target.write_text(text, encoding="utf-8")
        elif suffix in (".pt", ".pth") and path.stat().st_size > 0:
            changes = _convert_pt(path, target)
        elif suffix == ".bin" and path.stat().st_size > 0:
            try:
                changes = _convert_pt(path, target)
            except Exception:
                changes = 0
        elif suffix == ".safetensors":
            changes = _convert_safetensors(path, target)
        if changes > 0:
            report[str(relative)] = f"rewritten ({changes} names)"
        else:
            report[str(relative)] = _place(path, target, copy=copy)
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / _MANIFEST).is_file() and (dst / _COMPLETE).is_file():
        missing = _reseal_checkpoint(dst)
        if missing:
            report["__missing__"] = ",".join(missing)
            log(
                f"  note: the manifest lists {', '.join(missing)} but the source has no such file; "
                "the recorded size is kept. Loading the components that are present works; "
                "a full-checkpoint verification fails, as it does on the source."
            )
        report[_MANIFEST] = report[_MANIFEST] if report[_MANIFEST].startswith("rewritten") else "rewritten (resealed)"
        report[_COMPLETE] = report[_COMPLETE] if report[_COMPLETE].startswith("rewritten") else "rewritten (resealed)"
    for name, action in report.items():
        if action not in ("linked", "copied") and name != "__missing__":
            log(f"  {name}: {action}")
    kept = sum(1 for name, action in report.items() if action in ("linked", "copied"))
    log(f"  {kept} unchanged files {'copied' if copy else 'linked or copied'}")
    return report


def _compare(old: Any, new: Any, where: str = "") -> None:
    torch = _torch()
    if isinstance(old, torch.Tensor):
        if not isinstance(new, torch.Tensor) or old.dtype != new.dtype or old.shape != new.shape:
            raise SystemExit(f"tensor descriptor differs at {where}")
        if not torch.equal(old.reshape(-1).contiguous().view(torch.uint8), new.reshape(-1).contiguous().view(torch.uint8)):
            raise SystemExit(f"tensor bytes differ at {where}")
        return
    if isinstance(old, str):
        if rename_identifier(old) != new:
            raise SystemExit(f"string differs at {where}: {old!r} -> {new!r}")
        return
    if isinstance(old, Mapping):
        if not isinstance(new, Mapping) or len(old) != len(new):
            raise SystemExit(f"mapping differs at {where}")
        for key, value in old.items():
            new_key = rename_identifier(key) if isinstance(key, str) else key
            _compare(value, new[new_key], f"{where}/{new_key}")
        return
    if isinstance(old, (list, tuple)) and not hasattr(old, "_fields"):
        if not isinstance(new, (list, tuple)) or len(old) != len(new):
            raise SystemExit(f"sequence differs at {where}")
        for index, (a, b) in enumerate(zip(old, new)):
            _compare(a, b, f"{where}[{index}]")
        return
    try:
        equal = old is new or bool(old == new)
    except Exception:
        equal = repr(old) == repr(new)
    if not equal:
        raise SystemExit(f"value differs at {where}")


def check_directory(src: Path, dst: Path, report: Mapping[str, str], log=print) -> None:

    for name, action in report.items():
        if name == "__missing__" or not action.startswith("rewritten"):
            continue
        old, new = src / name, dst / name
        suffix = old.suffix.lower()
        if suffix in (".pt", ".pth", ".bin"):
            _compare(load_pre_rename_pt(old), _torch().load(new, map_location="cpu", mmap=True, weights_only=False), name)
        elif suffix == ".json":
            before, after = json.loads(old.read_bytes()), json.loads(new.read_bytes())
            if name in (_MANIFEST, _COMPLETE):
                for value in (before, after):
                    value.pop("manifest_digest", None)
                    for record in value.get("files", []):
                        record.pop("size", None)
            _compare(before, after, name)
        elif suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(old, "pt") as a, safe_open(new, "pt") as b:
                keys = {rename_identifier(k): k for k in a.keys()}
                if set(keys) != set(b.keys()):
                    raise SystemExit(f"tensor names differ in {name}")
                for new_key, old_key in keys.items():
                    _compare(a.get_tensor(old_key), b.get_tensor(new_key), f"{name}:{new_key}")
        log(f"  checked {name}: only names changed")
    if report.get("__missing__"):
        log(f"  verify_checkpoint skipped: components missing in the source ({report['__missing__']})")
    elif (dst / _MANIFEST).is_file():
        from sparkstreamer.checkpoint import verify_checkpoint

        verified = verify_checkpoint(dst)
        log(f"  verify_checkpoint: step {verified.step}, {len(verified.files)} files, manifest {verified.manifest_digest[:16]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--yaml", action="store_true", help="convert one run-config YAML file instead of a directory")
    parser.add_argument("--copy", action="store_true", help="copy unchanged files instead of hard-linking them")
    parser.add_argument("--check", action="store_true", help="re-read rewritten files and verify the converted checkpoint")
    args = parser.parse_args(argv)
    if args.yaml:
        if args.output.exists():
            raise SystemExit(f"output already exists: {args.output}")
        text, changes = convert_yaml_text(args.source.read_text(encoding="utf-8"))
        args.output.write_text(text, encoding="utf-8")
        print(f"{args.source} -> {args.output}: {changes} names renamed")
        return 0
    print(f"{args.source} -> {args.output}")
    report = convert_directory(args.source, args.output, copy=args.copy)
    if args.check:
        check_directory(args.source.resolve(), args.output.resolve(), report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
