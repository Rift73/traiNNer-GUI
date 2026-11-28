"""Keep GUI credentials in its process keyring and share selected keys at job launch."""

from __future__ import annotations

import ctypes as c
import errno
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import TypeVar

_PROCESS = -2
_SESSION = -3
_store_pid: int | None = None
_T = TypeVar("_T")
_POSSESSOR_ALL = 0x3F000000
_launch_passwords: ContextVar[dict[str, bytes] | None] = ContextVar(
    "launch_passwords", default=None
)


class ArchiveLocked(ValueError):
    def __init__(self, version: str) -> None:
        super().__init__(
            "Unlock this archive at Start training or in Recipe → Datasets."
        )
        self.version = version


@contextmanager
def for_this_launch(passwords: dict[str, bytes]) -> Iterator[None]:
    if _storage_ring() != _PROCESS:
        raise ValueError("This host cannot securely grant archive access.")
    token = _launch_passwords.set(passwords)
    try:
        yield
    finally:
        _launch_passwords.reset(token)


@cache
def _library() -> c.CDLL:
    lib = c.CDLL("libkeyutils.so.1", use_errno=True)
    lib.add_key.argtypes = [c.c_char_p, c.c_char_p, c.c_void_p, c.c_size_t, c.c_int]
    lib.keyctl_join_session_keyring.argtypes = [c.c_char_p]
    lib.keyctl_get_keyring_ID.argtypes = [c.c_int, c.c_int]
    lib.keyctl_link.argtypes = [c.c_int, c.c_int]
    lib.keyctl_search.argtypes = [c.c_int, c.c_char_p, c.c_char_p, c.c_int]
    lib.keyctl_setperm.argtypes = [c.c_int, c.c_uint32]
    lib.keyctl_revoke.argtypes = [c.c_int]
    lib.keyctl_read.argtypes = [c.c_int, c.c_void_p, c.c_size_t]
    lib.keyctl_read.restype = c.c_long
    return lib


def _check(result: int) -> int:
    if result < 0:
        raise OSError(c.get_errno(), "Linux archive keyring operation failed")
    return result


def private_session() -> None:
    lib = _library()
    ring = _check(lib.keyctl_join_session_keyring(None))
    _check(lib.keyctl_setperm(ring, _POSSESSOR_ALL))


def _storage_ring() -> int:
    return _PROCESS if os.getpid() == _store_pid else _SESSION


def private_store() -> None:
    """Initialize once on the service main thread, before accepting passwords."""
    global _store_pid
    private_session()
    lib = _library()
    ring = _check(lib.keyctl_get_keyring_ID(_PROCESS, 1))
    _check(lib.keyctl_setperm(ring, _POSSESSOR_ALL))
    _store_pid = os.getpid()
    # Containers can restrict individual keyctl operations. Check the grant
    # path with a disposable payload before enabling the password dialog.
    probe = "capability-check"

    def verify_link() -> None:
        serial = _check(lib.keyctl_search(_SESSION, b"user", _name(probe), 0))
        if _read_serial(serial) != b"probe":
            raise OSError(errno.EIO, "Archive keyring self-check failed")

    remember(probe, b"probe")
    try:
        with_job_keys([probe], verify_link)
    finally:
        forget(probe)


def with_job_keys(versions: Iterable[str], launch: Callable[[], _T]) -> _T:
    """Launch from a temporary thread whose session contains only the selected keys."""
    if _storage_ring() != _PROCESS:
        # Standalone CLI callers manage their own session keyring.
        return launch()
    passwords = _launch_passwords.get() or {}
    selected = dict.fromkeys(versions)
    if passwords.keys() - selected.keys():
        raise ValueError("The selected archive changed before the run started.")
    serials = [lookup(version) for version in selected if version not in passwords]

    def launch_in_session() -> _T:
        private_session()
        for version in selected:
            if version in passwords:
                _remember(version, passwords[version], _SESSION)
        for serial in serials:
            _check(_library().keyctl_link(serial, _SESSION))
        return launch()

    with ThreadPoolExecutor(max_workers=1) as thread:
        return thread.submit(launch_in_session).result()


def _name(version: str) -> bytes:
    return b"trainner-archive:" + version.encode("ascii")


def lookup(version: str) -> int:
    lib = _library()
    serial = lib.keyctl_search(_storage_ring(), b"user", _name(version), 0)
    if serial < 0 and c.get_errno() in (
        errno.ENOKEY,
        errno.EKEYREVOKED,
        errno.EKEYEXPIRED,
    ):
        raise ArchiveLocked(version)
    return _check(serial)


def password_for(version: str) -> bytes:
    return _read_serial(lookup(version))


def _read_serial(serial: int) -> bytes:
    buf = c.create_string_buffer(1024)
    try:
        length = _check(_library().keyctl_read(serial, buf, len(buf)))
        if not 0 < length <= len(buf):
            raise ValueError("Invalid dataset archive credential.")
        return c.string_at(buf, length)
    finally:
        c.memset(buf, 0, len(buf))


def remember(version: str, password: bytes) -> None:
    _remember(version, password, _storage_ring())


def _remember(version: str, password: bytes, ring: int) -> None:
    lib = _library()
    serial = _check(lib.add_key(b"user", _name(version), password, len(password), ring))
    try:
        _check(lib.keyctl_setperm(serial, _POSSESSOR_ALL))
    except OSError:
        lib.keyctl_revoke(serial)
        raise


def forget(version: str) -> None:
    _check(_library().keyctl_revoke(lookup(version)))
