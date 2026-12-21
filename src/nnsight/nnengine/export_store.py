"""Disk export for nnengine programs, on the vLLM worker's export store.

An ``export(name, value)`` node hands its rows to `NNEngineExportSink.put_batch`
at the tap: ``Store.put_batch`` (``modeling/vllm/store.py``) copies them on the
device, the drain thread moves them to the pinned host ring and the writer
threads append them to the shard files. The executor keeps only the small
records that come back, one per request, so no exported tensor stays on the
GPU or rides in the step's reply. `read_export` reads a record (or the
records of a chunked prefill, or a tuple of them) back from disk.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from ..modeling.vllm import store as _store
from ..modeling.vllm.store import Store, read as store_read

__all__ = ["NNEngineExportSink", "read_export"]


def _setting(explicit: Any, variable: str, cast: Any, default: Any) -> Any:
    """``explicit``, else ``NNSIGHT_EXPORT_*``, else the vLLM store's ``NNSIGHT_VLLM_EXPORT_*``, else ``default``."""
    if explicit is not None:
        return explicit
    for name in (variable.replace("NNSIGHT_VLLM_", "NNSIGHT_", 1), variable):
        if name in os.environ:
            return cast(os.environ[name])
    return default


class NNEngineExportSink:
    """One rank's export files for nnengine programs.

    The `Store` (its pinned ring, drain and writer threads) is made on the
    first `put_batch`, so a sink that never exports holds no memory. Under
    tensor parallelism every rank runs the same exports in the same order and
    the ranks take turns writing, as ``store.put`` does for vLLM: write ``n`` of
    step ``s`` (`begin_step`) falls to rank ``(s + n) % tp_size``. Rank 0
    returns a record for its own writes and a handle naming another rank's
    write by ``key``, which `read_export` finds in that rank's index; the other
    ranks return ``None``.
    """

    def __init__(
        self,
        directory: str,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        pp_rank: int = 0,
        run_id: str | None = None,
        capacity: int | None = None,
        staging: int | None = None,
        shards: int | None = None,
        watermark: float | None = None,
    ) -> None:
        if not isinstance(directory, str) or not directory:
            raise ValueError(f"the export directory must be a non-empty str, got {directory!r}")
        if tp_size < 1:
            raise ValueError(f"tp_size must be at least 1, got {tp_size}")
        if not 0 <= tp_rank < tp_size:
            raise ValueError(f"tp_rank must be in [0, {tp_size}), got {tp_rank}")
        if pp_rank < 0:
            raise ValueError(f"pp_rank must be at least 0, got {pp_rank}")
        os.makedirs(directory, exist_ok=True)
        self.directory = directory
        self.tp_rank, self.tp_size, self.pp_rank = tp_rank, tp_size, pp_rank
        self.run_id = run_id if run_id is not None else os.environ.get("NNSIGHT_EXPORT_RUN") or os.environ.get(_store.EXPORT_RUN, "")
        # The defaults of `store._ensure_store`: one engine's ring, staging budget and writers split across its ranks.
        self.capacity = _setting(capacity, _store.EXPORT_BUFFER, int, 1 << max(30, ((4 << 30) // tp_size).bit_length() - 1))
        self.staging = _setting(staging, _store.EXPORT_STAGING, int, max(1 << 30, (2 << 30) // tp_size))
        self.shards = _setting(shards, _store.EXPORT_SHARDS, int, max(1, _store._WRITERS // tp_size))
        self.watermark = _setting(watermark, _store.EXPORT_WB_THRESHOLD, float, 0.0)
        self._store: Store | None = None
        self._step = 0
        self._turn = 0

    def _ensure_store(self) -> Store:
        if self._store is None:
            self._store = Store(self.directory, self.capacity, self.staging, self.shards, self.watermark)
        return self._store

    def begin_step(self) -> None:
        """Start counting writes for a new engine step; every rank calls it once per forward batch."""
        self._step += 1
        self._turn = 0

    def put_batch(self, packed: torch.Tensor, shapes: list[list[int]], **tags: Any) -> list[dict[str, Any] | None]:
        """Write the tensors laid end to end in ``packed`` (``Store.put_batch``); one record or handle (or ``None``) per tensor."""
        if "key" in tags:
            # Records are found by key, so the sink names them itself (as `store.export` does).
            raise ValueError("export reserves the key tag for the engine's own handles; tag the export by another name")
        if not shapes:
            return []
        store = self._ensure_store()
        # Every rank checks the write before it takes a turn, so a refused write
        # raises on every rank and leaves the ranks' counts alike.
        store._room(packed, shapes)
        turn = self._turn
        self._turn += 1
        writer = (self._step + turn) % self.tp_size
        keys = [[self.run_id, self.pp_rank, self._step, turn, index] for index in range(len(shapes))]
        if self.tp_size == 1:
            return store.put_batch(packed, shapes, keys=keys, **tags)
        tags = {**tags, "rank": writer}
        if self.tp_rank == writer:
            written = store.put_batch(packed, shapes, keys=keys, **tags)
            if writer == 0:
                return written
        if self.tp_rank != 0:
            return [None] * len(shapes)
        return [{"shape": list(shape), "dtype": str(packed.dtype), **tags, "key": key} for key, shape in zip(keys, shapes)]

    def flush(self) -> None:
        """Return once every tensor handed to `put_batch` is in its file."""
        if self._store is not None:
            self._store.flush()

    def close(self) -> None:
        """Flush, stop the store's threads and free its ring; a later `put_batch` opens a new store."""
        if self._store is not None:
            try:
                self._store.close()
            finally:
                self._store = None


def read_export(handle: Any, directory: str | None = None) -> Any:
    """The tensor (or tuple or list of tensors) an export handle points at.

    ``directory`` is needed for a handle naming another rank's write by key;
    it defaults to ``NNSIGHT_EXPORT_DIR``, then the vLLM store's ``NNSIGHT_VLLM_EXPORT_DIR``.
    """
    if directory is None:
        directory = os.environ.get("NNSIGHT_EXPORT_DIR")
    if isinstance(handle, dict) and "chunks" in handle:
        if not handle["chunks"]:
            return torch.empty(handle["shape"], dtype=getattr(torch, handle["dtype"].removeprefix("torch.")))
        return torch.cat([read_export(chunk, directory=directory) for chunk in handle["chunks"]], dim=0)
    if isinstance(handle, tuple):
        return tuple(read_export(item, directory=directory) for item in handle)
    if isinstance(handle, list):
        return [read_export(item, directory=directory) for item in handle]
    return store_read(handle, directory=directory)
