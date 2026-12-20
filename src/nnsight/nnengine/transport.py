"""Tensor transport for NNEngine outputs: inline bytes, one-off /dev/shm segments, and pooled pinned slabs.

Small outputs travel inline as ``_EncodedTensor`` bytes. Larger outputs are
written to POSIX shared memory and replaced by ``_ShmTensorRef`` entries.
A batch first tries a worker-owned pooled slab (``_SLAB_POOL``), which the
worker registers with ``cudaHostRegister`` when it can so CUDA tensors are
copied by DMA straight into it; when no slab is free the batch falls back to
one one-off segment per dict, which the reader unlinks.

A pooled slab carries a 64-byte header that the worker and the reader both
read and write:

- byte 0: state (``_SLAB_FREE``, ``_SLAB_IN_USE``, ``_SLAB_RETIRED``)
- bytes 4..8: uint32 count of dicts still to be read or released
- bytes 8..12: uint32 pid of the owning worker
- bytes 16..24: uint64 generation, incremented on every write

Every ``_ShmTensorRef`` into a slab records the generation it was written
under, so a dict decoded twice after the slab was reused for a later batch is
rejected instead of returning the later batch's bytes.

Each ``decode_output_dict`` or ``release_output_dict`` call on a dict releases
one reader of each pooled slab the dict references. The reader process
unlinks a slab's name on first open; the memory stays alive through the
worker's and the reader's mappings.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import struct
import threading
from collections import Counter
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Mapping, Optional, Sequence, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

_DTYPES = {
    str(dtype).removeprefix("torch."): dtype
    for dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
}


class _EncodedTensor(msgspec.Struct, frozen=True):
    dtype: str
    shape: Tuple[int, ...]
    raw: bytes


class _ShmTensorRef(msgspec.Struct, frozen=True):
    shm_name: str
    offset: int
    nbytes: int
    dtype: str
    shape: Tuple[int, ...]
    # A pooled slab is owned by the worker; the reader releases it instead of unlinking.
    pooled: bool = False
    # Slab generation at write time; only meaningful when pooled.
    generation: int = 0


_SHM_THRESHOLD_BYTES = 65536
_SHM_ALIGN = 64
# Arbitrary headroom so concurrent tmpfs writers cannot exhaust /dev/shm under us.
_SHM_FREE_MARGIN_BYTES = 4 * 1024 * 1024
_PINNED_STAGING_CAP = 128 * 1024 * 1024
_PINNED_STAGING: Optional[torch.Tensor] = None
_PINNED_STAGING_LOCK = threading.Lock()
_ACTIVE_SHM_NAMES: set[str] = set()

_STALE_SLAB_MESSAGE = (
    "Stale or already-consumed NNEngine SHM slab {name}: it was already consumed "
    "or reused by a later batch"
)


def _untrack_shm(shm: SharedMemory) -> None:
    # resource_tracker keys POSIX segments by the leading-slash name it registered.
    resource_tracker.unregister(f"/{shm.name}", "shared_memory")


def _unlink(shm: SharedMemory) -> None:
    # Re-registering first keeps the tracker balanced whichever process unlinks
    # first, including when worker and reader share one tracker (spawned children).
    resource_tracker.register(f"/{shm.name}", "shared_memory")
    try:
        shm.unlink()
    except FileNotFoundError:
        _untrack_shm(shm)


def _close_quietly(shm: SharedMemory) -> None:
    try:
        shm.close()
    except (BufferError, OSError) as err:
        logger.warning("NNEngine SHM %s close failed: %s", shm.name, err)


def _close_and_unlink(shm: SharedMemory) -> None:
    _close_quietly(shm)
    _unlink(shm)


def _cleanup_orphaned_shms() -> None:
    for name in list(_ACTIVE_SHM_NAMES):
        try:
            shm = SharedMemory(name=name, create=False)
        except FileNotFoundError:
            shm = None
        if shm is not None:
            _close_and_unlink(shm)
        _ACTIVE_SHM_NAMES.discard(name)


atexit.register(_cleanup_orphaned_shms)


def _prune_consumed_shms() -> None:
    if len(_ACTIVE_SHM_NAMES) < 32:
        return
    for name in list(_ACTIVE_SHM_NAMES):
        if not os.path.exists(f"/dev/shm/{name}"):
            _ACTIVE_SHM_NAMES.discard(name)


def _shm_has_room(nbytes: int) -> bool:
    try:
        st = os.statvfs("/dev/shm")
    except OSError:
        return False
    return st.f_bavail * st.f_frsize >= nbytes + _SHM_FREE_MARGIN_BYTES


def _get_pinned_staging(nbytes: int) -> torch.Tensor:
    global _PINNED_STAGING
    if _PINNED_STAGING is not None and _PINNED_STAGING.numel() >= nbytes:
        return _PINNED_STAGING
    if nbytes > _PINNED_STAGING_CAP:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    alloc_size = max(nbytes, 16 * 1024 * 1024)
    _PINNED_STAGING = torch.empty(alloc_size, dtype=torch.uint8, pin_memory=True)
    return _PINNED_STAGING


def _align_up(n: int) -> int:
    return (n + (_SHM_ALIGN - 1)) & ~(_SHM_ALIGN - 1)


def encode_tensor(tensor: torch.Tensor) -> _EncodedTensor:
    cpu = tensor.detach().contiguous().cpu()
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return _EncodedTensor(
        dtype=str(cpu.dtype).removeprefix("torch."),
        shape=tuple(cpu.shape),
        raw=raw,
    )


def decode_tensor(encoded: _EncodedTensor) -> torch.Tensor:
    dtype = _DTYPES[encoded.dtype]
    if not encoded.raw:
        return torch.empty(encoded.shape, dtype=dtype)
    buf = torch.frombuffer(bytearray(encoded.raw), dtype=torch.uint8)
    return buf.view(dtype).reshape(encoded.shape)


def _collect_output_tensors(value: Any, *, out: list[torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_output_tensors(item, out=out)


def _replace_output_tensors(
    value: Any, *, replacements: list[Any], cursor: list[int]
) -> Any:
    if isinstance(value, torch.Tensor):
        idx = cursor[0]
        cursor[0] = idx + 1
        return replacements[idx]
    if isinstance(value, list):
        return [
            _replace_output_tensors(item, replacements=replacements, cursor=cursor)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _replace_output_tensors(item, replacements=replacements, cursor=cursor)
            for item in value
        )
    return value


def _shm_layout(tensors: list[torch.Tensor]) -> Tuple[list[int], list[int], int]:
    offsets: list[int] = []
    sizes: list[int] = []
    pos = 0
    for t in tensors:
        nb = t.numel() * t.element_size()
        offsets.append(pos)
        sizes.append(nb)
        if nb > 0:
            pos = _align_up(pos + nb)
    return offsets, sizes, pos


def _stage_cuda_tensors(
    *,
    shm_u8: torch.Tensor,
    tensors: list[torch.Tensor],
    offsets: list[int],
    sizes: list[int],
    total: int,
) -> None:
    with _PINNED_STAGING_LOCK:
        staging = _get_pinned_staging(total)
        devices = set()
        try:
            for t, off, nb in zip(tensors, offsets, sizes):
                if nb > 0 and t.device.type == "cuda":
                    devices.add(t.device)
                    staging[off : off + nb].copy_(
                        t.reshape(-1).view(torch.uint8), non_blocking=True
                    )
        finally:
            # An enqueued DMA must finish before the staging buffer is reused.
            for dev in devices:
                torch.cuda.current_stream(dev).synchronize()
        # Per-tensor copies keep stale staging bytes out of the zero-filled padding.
        for t, off, nb in zip(tensors, offsets, sizes):
            if nb > 0 and t.device.type == "cuda":
                shm_u8[off : off + nb].copy_(staging[off : off + nb])


def _dma_cuda_tensors(
    *,
    shm_u8: torch.Tensor,
    tensors: list[torch.Tensor],
    offsets: list[int],
    sizes: list[int],
) -> None:
    devices = set()
    try:
        for t, off, nb in zip(tensors, offsets, sizes):
            if nb > 0 and t.device.type == "cuda":
                devices.add(t.device)
                shm_u8[off : off + nb].copy_(
                    t.reshape(-1).view(torch.uint8), non_blocking=True
                )
    finally:
        # An enqueued DMA must finish before the slab can be marked free.
        for dev in devices:
            torch.cuda.current_stream(dev).synchronize()


def _copy_into_shm(
    *,
    shm_u8: torch.Tensor,
    tensors: list[torch.Tensor],
    offsets: list[int],
    sizes: list[int],
    total: int,
    pinned: bool,
) -> None:
    if any(t.device.type == "cuda" and nb > 0 for t, nb in zip(tensors, sizes)):
        if pinned:
            _dma_cuda_tensors(
                shm_u8=shm_u8, tensors=tensors, offsets=offsets, sizes=sizes
            )
        else:
            _stage_cuda_tensors(
                shm_u8=shm_u8,
                tensors=tensors,
                offsets=offsets,
                sizes=sizes,
                total=total,
            )
    for t, off, nb in zip(tensors, offsets, sizes):
        if nb > 0 and t.device.type != "cuda":
            shm_u8[off : off + nb].copy_(t.reshape(-1).view(torch.uint8))


def _fill_shm(
    *,
    shm: SharedMemory,
    tensors: list[torch.Tensor],
    offsets: list[int],
    sizes: list[int],
    total: int,
) -> None:
    shm_u8 = torch.frombuffer(shm.buf, dtype=torch.uint8, count=total)
    try:
        _copy_into_shm(
            shm_u8=shm_u8,
            tensors=tensors,
            offsets=offsets,
            sizes=sizes,
            total=total,
            pinned=False,
        )
    finally:
        # The frombuffer export must be gone before shm.close() or it raises BufferError.
        del shm_u8


# Pooled slab header layout; see the module docstring.
_SLAB_HEADER_BYTES = 64
_SLAB_FREE = 0
_SLAB_IN_USE = 1
_SLAB_RETIRED = 2
_SLAB_U32 = struct.Struct("<I")
_SLAB_U64 = struct.Struct("<Q")
_SLAB_READERS_OFFSET = 4
_SLAB_OWNER_OFFSET = 8
_SLAB_GENERATION_OFFSET = 16
# Arbitrary sizing; a batch above the max slab takes the one-off segment path.
_SLAB_MIN_BYTES = 4 * 1024 * 1024
_SLAB_MAX_BYTES = 512 * 1024 * 1024
_SLAB_POOL_CAP = 4


class _ShmSlab(msgspec.Struct, frozen=True):
    shm: SharedMemory
    # Host address of shm.buf, kept for cudaHostUnregister after the view is gone.
    ptr: int
    pinned: bool


def _clear_cuda_error_fn() -> Optional[Any]:
    # A failed cudaHostRegister leaves a non-sticky last error that torch raises
    # on its next kernel launch; torch exposes no cudaGetLastError to clear it.
    try:
        return ctypes.CDLL(None).cudaGetLastError
    except AttributeError:
        return None


def _host_register(*, ptr: int, nbytes: int) -> bool:
    if not torch.cuda.is_available():
        return False
    clear_error = _clear_cuda_error_fn()
    if clear_error is None:
        return False
    err = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
    if int(err) == 0:
        return True
    clear_error()
    logger.warning("NNEngine cudaHostRegister failed (%s); staging SHM copies", err)
    return False


def _create_slab(size: int) -> Optional[_ShmSlab]:
    try:
        shm = SharedMemory(create=True, size=size)
    except OSError:
        return None
    try:
        u8 = torch.frombuffer(shm.buf, dtype=torch.uint8)
        try:
            # Pre-fault every tmpfs page so neither pinning nor the DMA takes a page fault.
            u8.zero_()
            ptr = u8.data_ptr()
        finally:
            del u8
        _SLAB_U32.pack_into(shm.buf, _SLAB_OWNER_OFFSET, os.getpid())
        pinned = _host_register(ptr=ptr, nbytes=size)
    except BaseException:
        _close_and_unlink(shm)
        raise
    return _ShmSlab(shm=shm, ptr=ptr, pinned=pinned)


def _destroy_slab(slab: _ShmSlab) -> None:
    # A reader may still map this slab after its name is gone; this lets it drop the handle.
    slab.shm.buf[0] = _SLAB_RETIRED
    if slab.pinned:
        # Best-effort: at interpreter exit the CUDA runtime may already be unloading.
        try:
            torch.cuda.cudart().cudaHostUnregister(slab.ptr)
            clear_error = _clear_cuda_error_fn()
            if clear_error is not None:
                clear_error()
        except Exception as err:
            logger.warning("NNEngine cudaHostUnregister failed: %s", err)
    _close_and_unlink(slab.shm)


def _slab_size_for(need: int) -> int:
    return max(_SLAB_MIN_BYTES, 1 << (need - 1).bit_length())


# Worker-owned reusable /dev/shm slabs; a reader frees a slab through its header.
class _ShmSlabPool:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slabs: list[_ShmSlab] = []

    def write(
        self,
        *,
        tensors: list[torch.Tensor],
        offsets: list[int],
        sizes: list[int],
        total: int,
        num_readers: int,
    ) -> Optional[Tuple[str, int]]:
        """Copy ``tensors`` into a free slab; return its name and new generation, or None."""
        need = _SLAB_HEADER_BYTES + total
        if need > _SLAB_MAX_BYTES:
            return None
        with self._lock:
            slab = self._acquire(need)
            if slab is None:
                return None
            buf = slab.shm.buf
            generation = _SLAB_U64.unpack_from(buf, _SLAB_GENERATION_OFFSET)[0] + 1
            _SLAB_U64.pack_into(buf, _SLAB_GENERATION_OFFSET, generation)
            _SLAB_U32.pack_into(buf, _SLAB_READERS_OFFSET, num_readers)
            try:
                shm_u8 = torch.frombuffer(
                    buf, dtype=torch.uint8, count=total, offset=_SLAB_HEADER_BYTES
                )
                buf[0] = _SLAB_IN_USE
                try:
                    _copy_into_shm(
                        shm_u8=shm_u8,
                        tensors=tensors,
                        offsets=offsets,
                        sizes=sizes,
                        total=total,
                        pinned=slab.pinned,
                    )
                finally:
                    del shm_u8
            except BaseException:
                buf[0] = _SLAB_FREE
                raise
            return slab.shm.name, generation

    def _acquire(self, need: int) -> Optional[_ShmSlab]:
        free = [s for s in self._slabs if s.shm.buf[0] == _SLAB_FREE]
        fitting = [s for s in free if s.shm.size >= need]
        if fitting:
            return min(fitting, key=lambda s: s.shm.size)
        if len(self._slabs) >= _SLAB_POOL_CAP:
            if not free:
                return None
            victim = min(free, key=lambda s: s.shm.size)
            self._slabs.remove(victim)
            _destroy_slab(victim)
        size = _slab_size_for(need)
        if not _shm_has_room(size):
            return None
        slab = _create_slab(size)
        if slab is not None:
            self._slabs.append(slab)
        return slab

    def close(self) -> None:
        with self._lock:
            for slab in self._slabs:
                _destroy_slab(slab)
            self._slabs.clear()


_SLAB_POOL = _ShmSlabPool()
atexit.register(_SLAB_POOL.close)


def _encode_tensors_to_shm(tensors: list[torch.Tensor]) -> Optional[list[_ShmTensorRef]]:
    contiguous = [t.detach().contiguous() for t in tensors]
    offsets, sizes, total = _shm_layout(contiguous)
    # A tmpfs write past its free space raises SIGBUS instead of an OSError.
    if total < _SHM_THRESHOLD_BYTES or not _shm_has_room(total):
        return None
    try:
        shm = SharedMemory(create=True, size=total)
    except OSError:
        return None
    _prune_consumed_shms()
    _ACTIVE_SHM_NAMES.add(shm.name)
    try:
        _fill_shm(shm=shm, tensors=contiguous, offsets=offsets, sizes=sizes, total=total)
    except BaseException:
        _close_and_unlink(shm)
        _ACTIVE_SHM_NAMES.discard(shm.name)
        raise
    # The decoding process unlinks the segment.
    _untrack_shm(shm)
    shm.close()
    return [
        _ShmTensorRef(
            shm_name=shm.name,
            offset=off,
            nbytes=nb,
            dtype=str(t.dtype).removeprefix("torch."),
            shape=tuple(t.shape),
        )
        for t, off, nb in zip(contiguous, offsets, sizes)
    ]


def _encode_dict_unpooled(
    values: Mapping[str, Any], tensors: list[torch.Tensor]
) -> dict[str, Any]:
    replacements: Optional[list[Any]] = (
        _encode_tensors_to_shm(tensors) if tensors else None
    )
    if replacements is None:
        replacements = [encode_tensor(t) for t in tensors]
    cursor = [0]
    return {
        name: _replace_output_tensors(value, replacements=replacements, cursor=cursor)
        for name, value in values.items()
    }


def _encode_dicts_to_pool(
    dicts: Sequence[Mapping[str, Any]], per_dict: list[list[torch.Tensor]]
) -> Optional[list[dict[str, Any]]]:
    flat = [t for tensors in per_dict for t in tensors]
    offsets, sizes, total = _shm_layout(flat)
    if total < _SHM_THRESHOLD_BYTES:
        return None
    # One reader per dict with tensors: each decode_output_dict call releases once.
    written = _SLAB_POOL.write(
        tensors=flat,
        offsets=offsets,
        sizes=sizes,
        total=total,
        num_readers=sum(1 for tensors in per_dict if tensors),
    )
    if written is None:
        return None
    shm_name, generation = written
    refs = [
        _ShmTensorRef(
            shm_name=shm_name,
            offset=_SLAB_HEADER_BYTES + off,
            nbytes=nb,
            dtype=str(t.dtype).removeprefix("torch."),
            shape=tuple(t.shape),
            pooled=True,
            generation=generation,
        )
        for t, off, nb in zip(flat, offsets, sizes)
    ]
    out: list[dict[str, Any]] = []
    cursor = [0]
    for values in dicts:
        out.append(
            {
                name: _replace_output_tensors(value, replacements=refs, cursor=cursor)
                for name, value in values.items()
            }
        )
    return out


def _encode_dicts(dicts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    per_dict: list[list[torch.Tensor]] = []
    for values in dicts:
        tensors: list[torch.Tensor] = []
        for value in values.values():
            _collect_output_tensors(value, out=tensors)
        per_dict.append([t.detach().contiguous() for t in tensors])
    pooled = _encode_dicts_to_pool(dicts, per_dict)
    if pooled is not None:
        return pooled
    return [
        _encode_dict_unpooled(values, tensors)
        for values, tensors in zip(dicts, per_dict)
    ]


def encode_output_dict(values: Mapping[str, Any]) -> dict[str, Any]:
    return _encode_dicts([values])[0]


def encode_output_dicts_batch(
    items: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> list[Tuple[dict[str, Any], dict[str, Any]]]:
    """Encode (saves, exports) pairs of many requests into one slab with one sync."""
    flat = _encode_dicts([d for pair in items for d in pair])
    return [(flat[2 * i], flat[2 * i + 1]) for i in range(len(items))]


def _collect_shm_names(
    value: Any, *, oneoff: set[str], pooled: set[Tuple[str, int]]
) -> None:
    if isinstance(value, _ShmTensorRef):
        if value.pooled:
            pooled.add((value.shm_name, value.generation))
        else:
            oneoff.add(value.shm_name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_shm_names(item, oneoff=oneoff, pooled=pooled)


def _decode_output_value(value: Any, *, shms: Mapping[str, SharedMemory]) -> Any:
    if isinstance(value, _EncodedTensor):
        return decode_tensor(value)
    if isinstance(value, _ShmTensorRef):
        dtype = _DTYPES[value.dtype]
        if value.nbytes == 0:
            return torch.empty(value.shape, dtype=dtype)
        buf = torch.frombuffer(
            shms[value.shm_name].buf,
            dtype=torch.uint8,
            count=value.nbytes,
            offset=value.offset,
        )
        try:
            return buf.view(dtype).reshape(value.shape).clone()
        finally:
            del buf
    if isinstance(value, list):
        return [_decode_output_value(item, shms=shms) for item in value]
    if isinstance(value, tuple):
        return tuple(_decode_output_value(item, shms=shms) for item in value)
    return value


# One reader process per slab, since it unlinks the name on first open; readers split
# across processes would need the name kept and an flock on the reader counter.
_CLIENT_SLAB_LOCK = threading.Lock()
_CLIENT_SLABS: dict[str, SharedMemory] = {}
# Decodes currently holding frombuffer views into each cached slab; a stale slab is
# closed only at zero, since closing a mapping with live exports raises BufferError.
_CLIENT_IN_FLIGHT: dict[str, int] = {}


def _owner_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _slab_is_stale(shm: SharedMemory) -> bool:
    owner = _SLAB_U32.unpack_from(shm.buf, _SLAB_OWNER_OFFSET)[0]
    return shm.buf[0] == _SLAB_RETIRED or not _owner_alive(owner)


def _evict_client_slab_if_stale(name: str) -> None:
    # Caller holds _CLIENT_SLAB_LOCK.
    if _CLIENT_IN_FLIGHT[name] == 0 and _slab_is_stale(_CLIENT_SLABS[name]):
        del _CLIENT_IN_FLIGHT[name]
        _close_quietly(_CLIENT_SLABS.pop(name))


def _open_client_slab(name: str) -> SharedMemory:
    # Caller holds _CLIENT_SLAB_LOCK.
    shm = _CLIENT_SLABS.get(name)
    if shm is not None:
        return shm
    for cached in list(_CLIENT_SLABS):
        _evict_client_slab_if_stale(cached)
    shm = SharedMemory(name=name, create=False)
    # Engine shutdown SIGKILLs the worker, so its atexit never unlinks; the worker
    # keeps writing through its own mapping, and the memory goes with the last mapping.
    _unlink(shm)
    _CLIENT_SLABS[name] = shm
    _CLIENT_IN_FLIGHT[name] = 0
    return shm


def _check_slab_generation(shm: SharedMemory, name: str, generation: int) -> None:
    current = _SLAB_U64.unpack_from(shm.buf, _SLAB_GENERATION_OFFSET)[0]
    if current != generation or shm.buf[0] != _SLAB_IN_USE:
        raise RuntimeError(_STALE_SLAB_MESSAGE.format(name=name))


def _release_client_slab(shm: SharedMemory) -> None:
    (remaining,) = _SLAB_U32.unpack_from(shm.buf, _SLAB_READERS_OFFSET)
    if remaining > 1:
        _SLAB_U32.pack_into(shm.buf, _SLAB_READERS_OFFSET, remaining - 1)
        return
    _SLAB_U32.pack_into(shm.buf, _SLAB_READERS_OFFSET, 0)
    # A slab the owner retired meanwhile stays retired, so the reader evicts it.
    if shm.buf[0] == _SLAB_IN_USE:
        shm.buf[0] = _SLAB_FREE


def _close_client_slabs() -> None:
    with _CLIENT_SLAB_LOCK:
        for shm in _CLIENT_SLABS.values():
            _close_quietly(shm)
        _CLIENT_SLABS.clear()
        _CLIENT_IN_FLIGHT.clear()


atexit.register(_close_client_slabs)


def decode_output_dict(values: Mapping[str, Any]) -> dict[str, Any]:
    """Decode one encoded dict into CPU tensors and release its SHM references."""
    oneoff: set[str] = set()
    pooled: set[Tuple[str, int]] = set()
    for value in values.values():
        _collect_shm_names(value, oneoff=oneoff, pooled=pooled)
    shms: dict[str, SharedMemory] = {}
    acquired: list[str] = []
    try:
        for name in oneoff:
            shms[name] = SharedMemory(name=name, create=False)
        with _CLIENT_SLAB_LOCK:
            for name, generation in pooled:
                shm = _open_client_slab(name)
                # A generation mismatch means the slab now holds a later batch.
                _check_slab_generation(shm, name, generation)
                _CLIENT_IN_FLIGHT[name] += 1
                acquired.append(name)
                shms[name] = shm
        return {
            name: _decode_output_value(value, shms=shms)
            for name, value in values.items()
        }
    finally:
        for name in oneoff & shms.keys():
            _close_and_unlink(shms[name])
        with _CLIENT_SLAB_LOCK:
            for name in acquired:
                _release_client_slab(shms[name])
                _CLIENT_IN_FLIGHT[name] -= 1
                _evict_client_slab_if_stale(name)


def _collect_release(
    value: Any, *, oneoff: set[str], readers: Counter[Tuple[str, int]]
) -> None:
    if isinstance(value, Mapping):
        pooled: set[Tuple[str, int]] = set()
        for item in value.values():
            _collect_shm_names(item, oneoff=oneoff, pooled=pooled)
        readers.update(pooled)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_release(item, oneoff=oneoff, readers=readers)
    elif isinstance(value, _ShmTensorRef):
        _collect_release({"": value}, oneoff=oneoff, readers=readers)


def release_output_dict(values: Any) -> None:
    """Release the SHM references of encoded dicts that will never be decoded.

    ``values`` is one encoded dict, or a list/tuple of them (for example the
    (saves, exports) pairs of ``encode_output_dicts_batch``). Each dict releases
    one reader of every pooled slab it references; one-off segments are
    unlinked. Nothing is copied. Raises ``RuntimeError`` after releasing
    everything else if a pooled reference is stale.
    """
    oneoff: set[str] = set()
    readers: Counter[Tuple[str, int]] = Counter()
    _collect_release(values, oneoff=oneoff, readers=readers)
    for name in oneoff:
        try:
            shm = SharedMemory(name=name, create=False)
        except FileNotFoundError:
            continue
        _close_and_unlink(shm)
    stale: list[str] = []
    with _CLIENT_SLAB_LOCK:
        for (name, generation), count in readers.items():
            try:
                shm = _open_client_slab(name)
            except FileNotFoundError:
                stale.append(name)
                continue
            for _ in range(count):
                try:
                    _check_slab_generation(shm, name, generation)
                except RuntimeError:
                    stale.append(name)
                    break
                _release_client_slab(shm)
            _evict_client_slab_if_stale(name)
    if stale:
        raise RuntimeError(_STALE_SLAB_MESSAGE.format(name=", ".join(sorted(stale))))
