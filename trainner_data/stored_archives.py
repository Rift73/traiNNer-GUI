"""Worker-local native 7-Zip readers for Store image datasets on Linux/WSL."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import stat
from collections.abc import Generator, Iterable, Sequence
from functools import cache
from typing import BinaryIO

import pybit7z

from . import archive_keys
from .file_version import artifact_version
from .zip_images import _manifest_zip_name, paired_member_names, prefetch_records

# Limit the encoded image returned by the native buffer extraction API.
_MAX_IMAGE = 256 << 20
_AES_COPY = re.compile(r"(?:Copy )?7zAES(?::[0-9]+)?\Z")


@cache
def _library() -> pybit7z.Bit7zLibrary:
    return pybit7z.Bit7zLibrary(pybit7z.default_lib7zip())


def stored_stat(path: str, secure: bool) -> os.stat_result:
    if not path.lower().endswith((".7z", ".zip") if secure else ".7z"):
        raise ValueError(
            "Choose a .7z or .zip Store archive."
            if secure
            else "Choose a .7z Store archive."
        )
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Select a regular dataset archive.")
    return info


class _Reader:
    def __init__(self, raw: BinaryIO, path: str, password: bytes | None) -> None:
        self.raw = raw
        self.version = artifact_version(os.fstat(raw.fileno()))
        self.secure = password is not None
        self.zip = path.lower().endswith(".zip")
        fmt = pybit7z.FormatZip if self.zip else pybit7z.FormatSevenZip
        try:
            # Pin the native reader to the same inode we checked, even on rename.
            self.archive = pybit7z.BitArchiveReader(
                _library(),
                f"/proc/self/fd/{raw.fileno()}",
                fmt,
                password.decode() if password else "",
            )
        except pybit7z.BitException:
            raise ValueError(
                "Cannot open the archive. Check its format, integrity and password."
            ) from None

    def close(self) -> None:
        del self.archive
        self.raw.close()

    def check_version(self) -> None:
        if self.version != artifact_version(os.fstat(self.raw.fileno())):
            raise ValueError("Dataset archive changed while open. Reopen the dataset.")

    def index(
        self, manifest: Sequence[str] | None, paired_template: str | None = None
    ) -> tuple[list[str], list[tuple[int, int]]]:
        entries = {}
        for i in range(self.archive.items_count()):
            member = self.archive.item_at(i)
            name = member.raw_path()
            try:
                canonical = _manifest_zip_name("dataset", name)
            except ValueError:
                raise ValueError("Unsafe archive member path.") from None
            if name != canonical or name in entries:
                raise ValueError("Unsafe or duplicate archive member path.")
            attrs = member.attributes()
            if attrs & 0x400 or stat.S_IFMT(attrs >> 16) not in (
                0,
                stat.S_IFDIR,
                stat.S_IFREG,
            ):
                raise ValueError(
                    "Archive members must be regular files or directories."
                )
            if member.is_dir():
                entries[name] = None
                continue
            method = member.item_property(pybit7z.BitProperty.Method).get_string()
            if self.zip:
                supported = self.secure and method == "AES-256 Store"
            else:
                supported = (
                    bool(_AES_COPY.fullmatch(method))
                    if self.secure
                    else method == "Copy"
                )
            if not supported or member.is_encrypted() != self.secure:
                raise ValueError(
                    "Every image must use Store and match the selected AES-256 or plain archive backend."
                )
            size = member.size()
            if size > _MAX_IMAGE:
                raise ValueError(
                    "An archive member exceeds the 256 MiB encoded image limit."
                )
            if not self.zip and not self.archive.item_has_property(
                i, pybit7z.BitProperty.CRC
            ):
                raise ValueError("7z Store images must have a per-file CRC.")
            entries[name] = (i, size)
        if manifest is None or paired_template is not None:
            visible = (
                name for name, entry in entries.items()
                if entry is not None and all(not part.startswith(".") for part in name.split("/"))
            )
            if paired_template is None:
                names = sorted(visible)
            else:
                try:
                    names = paired_member_names("dataset", visible, paired_template, manifest)
                except ValueError:
                    # Encrypted directory and manifest names must stay out of logs and preflight results.
                    raise ValueError(
                        "Could not pair the encrypted images. Check the HQ/HR/GT and LQ/LR folder "
                        "depths, relative filenames, filename_tmpl and any manifest selection."
                    ) from None
        else:
            names = [_manifest_zip_name("dataset", name) for name in manifest]
        if not names or any(entries.get(name) is None for name in names):
            raise ValueError(
                "The archive has no selected images or a manifest entry is missing."
            )
        self.check_version()
        return names, [entries[name] for name in names]

    def read(self, entry: tuple[int, int]) -> bytes:
        index, size = entry
        try:
            # The numeric overload returns one in-memory buffer after the 7-Zip
            # engine has completed authentication (AES ZIP) or CRC checking (7z).
            data = self.archive.extract_to(index)
        except pybit7z.BitException:
            raise ValueError(
                "Dataset member failed its password or integrity check."
            ) from None
        if len(data) != size:
            raise ValueError("Incomplete dataset image.")
        if self.secure:
            self.check_version()
        return data


def check_archive(
    path: str,
    password: bytes | None,
    manifest: Sequence[str] | None = None,
    sha256: str | None = None,
    *, paired_template: str | None = None,
) -> str:
    """Verify a selected image or the first complete pair before accepting a password."""
    if password is not None and (not 0 < len(password) <= 1024 or b"\x00" in password):
        raise ValueError(
            "Use a password of 1 to 1024 UTF-8 bytes without a NUL character."
        )
    stored_stat(path, password is not None)
    with open(path, "rb") as raw:
        version = artifact_version(os.fstat(raw.fileno()))
        if sha256:
            if not hmac.compare_digest(
                hashlib.file_digest(raw, "sha256").hexdigest(), sha256.lower()
            ):
                raise ValueError("The archive does not match the supplied SHA-256.")
        reader = _Reader(raw, path, password)
        try:
            _, entries = reader.index(manifest, paired_template)
            if paired_template is None:
                reader.read(next((entry for entry in entries if entry[1]), entries[0]))
            else:
                for entry in entries[:2]:
                    reader.read(entry)
            if reader.version != version:
                raise ValueError("Archive changed during verification.")
        finally:
            reader.close()
    return version


class StoredImageReader:
    def __init__(
        self, roots: Sequence[str], manifest: Sequence[str] | None, secure: bool,
        *, paired_template: str | None = None,
    ) -> None:
        self.paths = []
        self.storage = []
        self.entries = []
        self.versions = {}
        self.secure = secure
        self.handles = {}
        self.pid = os.getpid()
        for root in roots:
            path = os.path.abspath(root)
            stored_stat(path, secure)
            with open(path, "rb") as raw:
                version = artifact_version(os.fstat(raw.fileno()))
                password = archive_keys.password_for(version) if secure else None
                reader = _Reader(raw, path, password)
                try:
                    names, entries = reader.index(manifest, paired_template)
                    if reader.version != version:
                        raise ValueError("Archive changed during indexing.")
                finally:
                    reader.close()
            self.versions[path] = version
            if secure and paired_template is not None:
                # Stable member IDs preserve pair order for replay without passing private names to workers.
                self.paths.extend(f"archive-member-{index}" for index, _ in entries)
            else:
                self.paths.extend(names)
            self.storage.extend([path] * len(names))
            self.entries.extend(entries)

    def archive_version(self, archive: str) -> str:
        return self.versions[archive]

    def __getstate__(self) -> dict[str, object]:
        return {**vars(self), "handles": {}}

    def read(self, index: int) -> bytes:
        if self.pid != os.getpid():
            for handle in self.handles.values():
                handle.close()
            self.handles.clear()
            self.pid = os.getpid()
        path = self.storage[index]
        if path not in self.handles:
            raw = open(path, "rb")
            try:
                version = artifact_version(os.fstat(raw.fileno()))
                if version != self.versions[path]:
                    raise ValueError(
                        "Archive changed since dataset indexing. Reopen the dataset."
                    )
                password = archive_keys.password_for(version) if self.secure else None
                self.handles[path] = _Reader(raw, path, password)
            except BaseException:
                raw.close()
                raise
        return self.handles[path].read(self.entries[index])

    def read_ahead(
        self, indices: Iterable[int], *, in_worker: bool
    ) -> Generator[bytes, None, None]:
        requests = ((self.entries[i][1], self.read, (i,)) for i in indices)
        return prefetch_records(requests, in_worker)
