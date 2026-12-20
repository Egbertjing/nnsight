"""NNEngine tensor transport: pooled slab reader accounting, stale-reference detection,
release without decode, eviction under concurrent decodes, and error-path cleanup."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
import threading

import msgspec
import pytest
import torch

from nnsight.nnengine import transport

BIG = (256, 512)  # 512 KiB in float32, above _SHM_THRESHOLD_BYTES


@pytest.fixture
def pool(monkeypatch):
    p = transport._ShmSlabPool()
    monkeypatch.setattr(transport, "_SLAB_POOL", p)
    yield p
    p.close()
    transport._close_client_slabs()


def _header(pool, name: str) -> tuple[int, int, int]:
    (slab,) = [s for s in pool._slabs if s.shm.name == name]
    buf = slab.shm.buf
    return (
        buf[0],
        transport._SLAB_U32.unpack_from(buf, transport._SLAB_READERS_OFFSET)[0],
        transport._SLAB_U64.unpack_from(buf, transport._SLAB_GENERATION_OFFSET)[0],
    )


def _refs(encoded) -> list[transport._ShmTensorRef]:
    return [r for v in encoded.values() for r in v]


def _assert_tree_equal(got, want):
    assert got.keys() == want.keys()
    for key in want:
        assert len(got[key]) == len(want[key])
        for g, w in zip(got[key], want[key]):
            torch.testing.assert_close(g, w.cpu())


def test_batch_shares_one_slab_and_frees_it_on_last_reader(pool):
    a = torch.randn(*BIG)
    b = torch.randn(*BIG, dtype=torch.float64)
    items = [
        ({"acts": [a]}, {}),
        ({}, {"proj": (b, b[:2])}),
        ({"acts": [a[:7]]}, {"proj": [b[:3]]}),
        ({}, {}),
    ]
    pairs = transport.encode_output_dicts_batch(items)
    refs = [r for pair in pairs for d in pair for r in _refs(d)]
    assert all(r.pooled for r in refs)
    name = refs[0].shm_name
    assert {r.shm_name for r in refs} == {name}
    assert _header(pool, name) == (transport._SLAB_IN_USE, 4, 1)

    headers = []
    for pair, want_pair in zip(pairs, items):
        for d, want in zip(pair, want_pair):
            _assert_tree_equal(transport.decode_output_dict(d), want)
            headers.append(_header(pool, name)[:2])
    assert headers == [(1, 3), (1, 3), (1, 3), (1, 2), (1, 1)] + [(0, 0)] * 3
    assert not os.path.exists(f"/dev/shm/{name}")

    again = transport.encode_output_dict({"acts": [a]})
    assert again["acts"][0].shm_name == name and len(pool._slabs) == 1
    assert _header(pool, name) == (transport._SLAB_IN_USE, 1, 2)
    transport.decode_output_dict(again)


def test_stale_decode_after_reuse_raises_and_keeps_later_batch_readers(pool):
    first = transport.encode_output_dict({"x": [torch.full(BIG, 1.0)]})
    transport.decode_output_dict(first)
    later = torch.full(BIG, 2.0)
    (saves, exports), = transport.encode_output_dicts_batch(
        [({"x": [later]}, {"y": [later[:4]]})]
    )
    name = saves["x"][0].shm_name
    assert first["x"][0].shm_name == name
    assert _header(pool, name) == (transport._SLAB_IN_USE, 2, 2)

    with pytest.raises(RuntimeError, match="Stale or already-consumed"):
        transport.decode_output_dict(first)
    with pytest.raises(RuntimeError, match="Stale or already-consumed"):
        transport.release_output_dict(first)
    assert _header(pool, name) == (transport._SLAB_IN_USE, 2, 2)

    torch.testing.assert_close(transport.decode_output_dict(saves)["x"][0], later)
    torch.testing.assert_close(transport.decode_output_dict(exports)["y"][0], later[:4])
    assert _header(pool, name)[:2] == (transport._SLAB_FREE, 0)


def test_release_output_dict_frees_pooled_slab_without_reading_tensors(pool, monkeypatch):
    pairs = transport.encode_output_dicts_batch(
        [({"x": [torch.randn(*BIG)]}, {"y": [torch.randn(16)]}), ({"z": []}, {})]
    )
    name = pairs[0][0]["x"][0].shm_name
    assert _header(pool, name)[:2] == (transport._SLAB_IN_USE, 2)

    def _no_read(*args, **kwargs):
        raise AssertionError("release must not map tensor bytes")

    monkeypatch.setattr(transport.torch, "frombuffer", _no_read)
    transport.release_output_dict(pairs)
    assert _header(pool, name)[:2] == (transport._SLAB_FREE, 0)
    with pytest.raises(RuntimeError, match="Stale or already-consumed"):
        transport.release_output_dict(pairs[0][0])
    assert _header(pool, name)[:2] == (transport._SLAB_FREE, 0)


def test_release_output_dict_unlinks_one_off_segments(pool, monkeypatch):
    monkeypatch.setattr(pool, "write", lambda **kwargs: None)
    pairs = transport.encode_output_dicts_batch(
        [({"x": [torch.randn(*BIG)]}, {"y": (torch.randn(*BIG),)})]
    )
    refs = [r for d in pairs[0] for r in _refs(d)]
    assert refs and not any(r.pooled for r in refs)
    names = {r.shm_name for r in refs}
    assert len(names) == 2 and all(os.path.exists(f"/dev/shm/{n}") for n in names)
    transport.release_output_dict(pairs)
    assert not any(os.path.exists(f"/dev/shm/{n}") for n in names)


def test_stale_eviction_waits_for_in_flight_decode(pool, monkeypatch):
    held = torch.randn(*BIG)
    encoded = transport.encode_output_dict({"x": [held]})
    name = encoded["x"][0].shm_name

    acquired, resume = threading.Event(), threading.Event()
    real_decode_value = transport._decode_output_value

    def _blocking_decode_value(value, *, shms):
        if isinstance(value, list) and value and value[0].shm_name == name:
            acquired.set()
            resume.wait(10)
        return real_decode_value(value, shms=shms)

    monkeypatch.setattr(transport, "_decode_output_value", _blocking_decode_value)
    result: dict = {}
    reader = threading.Thread(
        target=lambda: result.update(transport.decode_output_dict(encoded))
    )
    reader.start()
    assert acquired.wait(10)

    # The owner retires the first slab while the reader is still decoding it, and a
    # decode from a second pool sweeps the client cache for stale slabs.
    pool.close()
    other = transport._ShmSlabPool()
    monkeypatch.setattr(transport, "_SLAB_POOL", other)
    try:
        transport.decode_output_dict(transport.encode_output_dict({"y": [held * 2]}))
        assert name in transport._CLIENT_SLABS
        assert transport._CLIENT_IN_FLIGHT[name] == 1
        resume.set()
        reader.join(10)
        torch.testing.assert_close(result["x"][0], held)
        assert name not in transport._CLIENT_SLABS
    finally:
        resume.set()
        other.close()


def test_destroy_slab_unlinks_every_slab_when_host_unregister_raises(pool, monkeypatch, caplog):
    held = [transport.encode_output_dict({"x": [torch.randn(*BIG)]}) for _ in range(2)]
    names = [s.shm.name for s in pool._slabs]
    assert len(names) == 2
    pool._slabs[:] = [msgspec.structs.replace(s, pinned=True) for s in pool._slabs]

    class _DeadRuntime:
        def cudaHostUnregister(self, ptr):
            raise RuntimeError("CUDA runtime unloaded")

    monkeypatch.setattr(transport.torch.cuda, "cudart", lambda: _DeadRuntime())
    with caplog.at_level(logging.WARNING, logger=transport.__name__):
        pool.close()
    assert pool._slabs == []
    assert not any(os.path.exists(f"/dev/shm/{n}") for n in names)
    assert caplog.text.count("cudaHostUnregister failed") == 2
    del held


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_tensors_round_trip_through_pinned_slab(pool):
    a = torch.randn(*BIG, device="cuda", dtype=torch.bfloat16)
    b = torch.randint(0, 100, (64, 1024), device="cuda")
    (saves, exports), = transport.encode_output_dicts_batch([({"a": [a]}, {"b": (b[:5], a[:1])})])
    assert pool._slabs[0].pinned
    _assert_tree_equal(transport.decode_output_dict(saves), {"a": [a]})
    _assert_tree_equal(transport.decode_output_dict(exports), {"b": (b[:5], a[:1])})


@pytest.mark.parametrize("fail_at", ["frombuffer", "copy"])
def test_pooled_write_failure_leaves_slab_free(pool, monkeypatch, fail_at):
    transport.decode_output_dict(transport.encode_output_dict({"x": [torch.randn(*BIG)]}))
    (slab,) = pool._slabs

    def _fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    if fail_at == "frombuffer":
        monkeypatch.setattr(transport.torch, "frombuffer", _fail)
    else:
        monkeypatch.setattr(transport, "_copy_into_shm", _fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        transport.encode_output_dict({"x": [torch.randn(*BIG)]})
    assert slab.shm.buf[0] == transport._SLAB_FREE


def test_create_slab_unlinks_segment_when_host_register_raises(pool, monkeypatch):
    created: list[str] = []
    real_shm = transport.SharedMemory

    def _recording_shm(*args, **kwargs):
        shm = real_shm(*args, **kwargs)
        created.append(shm.name)
        return shm

    def _fail(**kwargs):
        raise RuntimeError("injected register failure")

    monkeypatch.setattr(transport, "SharedMemory", _recording_shm)
    monkeypatch.setattr(transport, "_host_register", _fail)
    with pytest.raises(RuntimeError, match="injected register failure"):
        transport.encode_output_dict({"x": [torch.randn(*BIG)]})
    assert created and not any(os.path.exists(f"/dev/shm/{n}") for n in created)
    assert pool._slabs == []


_WORKER = textwrap.dedent(
    """
    import sys, msgspec, torch
    from nnsight.nnengine import transport

    x = torch.arange(256 * 512, dtype=torch.float32).reshape(256, 512)
    (saves, exports), = transport.encode_output_dicts_batch([({"x": [x]}, {"y": [x[:3]]})])
    real_write = transport._SLAB_POOL.write
    transport._SLAB_POOL.write = lambda **kwargs: None
    oneoff = transport.encode_output_dict({"z": [x + 1]})
    transport._SLAB_POOL.write = real_write
    """
)

# The writer process hands the encoded dicts to the test process and waits.
_SEPARATE_WRITER = _WORKER + textwrap.dedent(
    """
    print(msgspec.msgpack.encode([saves, exports, oneoff]).hex(), flush=True)
    sys.stdin.readline()
    """
)

# One process writes and reads, so both sides share one resource tracker.
_SAME_PROCESS = _WORKER + textwrap.dedent(
    """
    names = {r.shm_name for d in (saves, exports, oneoff) for v in d.values() for r in v}
    transport.decode_output_dict(saves)
    transport.release_output_dict([exports, oneoff])
    again = transport.encode_output_dict({"x": [x]})
    print(" ".join(names | {again["x"][0].shm_name}))
    """
)


def _run_env() -> dict:
    return {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}


def _assert_clean_exit(proc: subprocess.CompletedProcess | subprocess.Popen, err: bytes):
    assert proc.returncode == 0, err.decode()
    assert b"resource_tracker" not in err and b"Traceback" not in err, err.decode()


def test_no_leaks_when_writer_and_reader_are_separate_processes():
    writer = subprocess.Popen(
        [sys.executable, "-c", _SEPARATE_WRITER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_run_env(),
    )
    # A line, not EOF: the writer's resource tracker child inherits its stdout.
    raw = bytes.fromhex(writer.stdout.readline().decode())
    saves, exports, oneoff = [
        {k: [msgspec.convert(r, transport._ShmTensorRef) for r in v] for k, v in d.items()}
        for d in msgspec.msgpack.decode(raw)
    ]
    names = {r.shm_name for d in (saves, exports, oneoff) for r in _refs(d)}
    want = torch.arange(256 * 512, dtype=torch.float32).reshape(256, 512)
    torch.testing.assert_close(transport.decode_output_dict(saves)["x"][0], want)
    transport.release_output_dict([exports, oneoff])
    _, err = writer.communicate(b"\n", timeout=120)
    _assert_clean_exit(writer, err)
    assert not any(os.path.exists(f"/dev/shm/{n}") for n in names)
    transport._close_client_slabs()


def test_no_leaks_when_writer_and_reader_share_a_process():
    proc = subprocess.run(
        [sys.executable, "-c", _SAME_PROCESS], capture_output=True, env=_run_env(), timeout=120
    )
    _assert_clean_exit(proc, proc.stderr)
    names = proc.stdout.decode().split()
    assert len(names) == 2  # the pooled slab (reused by `again`) and the one-off segment
    assert not any(os.path.exists(f"/dev/shm/{n}") for n in names)
