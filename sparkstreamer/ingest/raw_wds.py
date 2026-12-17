# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import base64
import hashlib
import io
import os
import tarfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from sparkstreamer.data.index import validate_relative_key
from sparkstreamer.errors import DataContractError

MEMBER_DIGEST_BYTES = 1 << 16


@dataclass(frozen=True)
class RawShardReceipt:
    relative_path: str
    samples: int
    size: int
    digest: str
    md5_b64: str


class _DigestReader(io.RawIOBase):

    def __init__(self, source: BinaryIO, member_name: str) -> None:
        self.source = source
        self.member_name = member_name
        self.digest = hashlib.blake2s()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk = self.source.read(size)
        if chunk:
            self.digest.update(chunk)
        return chunk

    def readinto(self, buffer: bytes) -> int:
        chunk = self.source.read(len(buffer))
        if not chunk:
            return 0
        buffer[: len(chunk)] = chunk
        self.digest.update(chunk)
        return len(chunk)


def _tar_member(archive: tarfile.TarFile, name: str, size: int, source: BinaryIO) -> str:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    reader = _DigestReader(source, name)
    archive.addfile(info, reader)
    return reader.digest.hexdigest()


def write_raw_shard(
    root: str | Path,
    relative_path: str,
    samples: Sequence[tuple[str, Mapping[str, Path]]],
) -> tuple[RawShardReceipt, tuple[dict[str, str], ...]]:

    relative = validate_relative_key(relative_path)
    if not relative.endswith(".tar"):
        raise DataContractError("raw shards must use the .tar suffix")
    if not samples:
        raise DataContractError("cannot write an empty raw shard")
    keys = [key for key, _members in samples]
    if len(keys) != len(set(keys)):
        raise DataContractError("raw shard contains duplicate sample keys")

    target = Path(root).resolve() / relative
    if target.exists():
        raise DataContractError(f"raw shard already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.partial")
    sample_digests: list[dict[str, str]] = []
    try:
        with tarfile.open(temporary, "w:", format=tarfile.USTAR_FORMAT) as archive:
            for _key, members in samples:
                digests: dict[str, str] = {}
                for name, member_path in sorted(members.items()):
                    if not member_path.is_file():
                        raise DataContractError(f"staged member is missing: {member_path}")
                    size = member_path.stat().st_size
                    with member_path.open("rb") as handle:
                        digests[name] = _tar_member(archive, name, size, handle)
                sample_digests.append(digests)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    digest = hashlib.blake2s()
    md5 = hashlib.md5(usedforsecurity=False)
    with target.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
            md5.update(chunk)
    return (
        RawShardReceipt(relative, len(samples), target.stat().st_size, digest.hexdigest(),
                        base64.b64encode(md5.digest()).decode()),
        tuple(sample_digests),
    )