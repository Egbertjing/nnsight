"""``export()`` in nnengine programs: values go to the disk export store at the tap and come back as records."""

from __future__ import annotations

import glob
import os

import msgspec
import pytest
import torch

from _nnengine_tiny import VOCAB, WIDTH, prompts, tiny_model
from nnsight.modeling.vllm import store as vllm_store
from nnsight.nnengine import (
    BatchLayout,
    ModelSchema,
    NNEngineExportSink,
    Scalar,
    StepExecutor,
    decode_program,
    export,
    prefill,
    program,
    read_export,
    run_program_on_model,
    save,
    step,
    trace_program,
    verify_program,
)
from nnsight.nnengine import transport


def _sink(directory, **kwargs) -> NNEngineExportSink:
    return NNEngineExportSink(str(directory), capacity=16 << 20, staging=16 << 20, shards=2, **kwargs)


def _records(directory) -> list[dict]:
    return [record for path in glob.glob(os.path.join(str(directory), "*.bin")) for record in vllm_store.records(path)]


def _run(directory, ir, batch, **kwargs) -> dict:
    sink = _sink(directory)
    try:
        out = run_program_on_model(tiny_model(), ir, prompts=batch, export_sink=sink, **kwargs)
        sink.flush()
    finally:
        sink.close()
    return out


def _assert_exports_match_saves(out: dict, names: list[str]) -> None:
    for req, result in out.items():
        for name in names:
            handles = result.exports[name]
            saved = list(zip(result.saves["top_values"], result.saves["top_indices"])) if name == "top" else result.saves[name]
            assert len(handles) == len(saved), (req, name)
            for handle, value in zip(handles, saved):
                assert not isinstance(handle, torch.Tensor)
                got = read_export(handle)
                if isinstance(value, tuple):
                    assert isinstance(handle, tuple) and all(isinstance(h, dict) for h in handle)
                    assert all(torch.equal(a, b) for a, b in zip(got, value, strict=True))
                else:
                    assert isinstance(handle, dict)
                    assert got.dtype == value.dtype and torch.equal(got, value), (req, name)


@program
class EveryKind:
    @step
    def body(self, model):
        h = model.decoder_blocks[1].output
        values = {"rows": h * 3, "last": h[-1], "peak": h.amax(), "const": torch.arange(4, dtype=torch.float64)}
        for name, value in values.items():
            save(name, value)
            export(name, value)
        top = h.topk(2, dim=-1)
        save("top_values", top[0])
        save("top_indices", top[1])
        export("top", top[0])


def _every_kind_ir():
    """`EveryKind` with the "top" export taking the whole ``(values, indices)`` pair of ``topk``.

    The tracer splits a pair into two values, so only IR built by hand hands a tuple to export.
    """
    ir = trace_program(EveryKind())

    def rewire(graph):
        nodes = list(graph.nodes)
        topk = next(n.id for n in nodes if n.op == "call_torch" and "topk" in str(n.attrs))
        for i, node in enumerate(nodes):
            if node.op == "export" and node.attrs["name"] == "top":
                nodes[i] = msgspec.structs.replace(node, inputs=(topk,))
        return msgspec.structs.replace(graph, nodes=tuple(nodes))

    return msgspec.structs.replace(ir, prefill=rewire(ir.prefill), decode=rewire(ir.decode))


def test_export_without_a_sink_raises():
    with pytest.raises(RuntimeError, match="export_dir"):
        run_program_on_model(tiny_model(), trace_program(EveryKind()), prompts=prompts(3))


@pytest.mark.parametrize("lengths", [(5,), (5, 2, 7)])
def test_every_kind_of_export_matches_save_bit_for_bit(tmp_path, lengths):
    out = _run(tmp_path, _every_kind_ir(), prompts(*lengths), max_new_tokens=2)
    _assert_exports_match_saves(out, ["rows", "last", "peak", "const", "top"])
    first = next(iter(out.values())).exports["rows"][0]
    assert first["shape"] == [lengths[0], WIDTH] and first["name"] == "rows"


@program
class MaskedExports:
    flag: Scalar["bool"]

    @step
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        save("late", h, where=ctx.positions >= 4)
        export("late", h, where=ctx.positions >= 4)
        save("flagged", h[-1], where=self.flag)
        export("flagged", h[-1], where=self.flag)


def test_where_masks_write_only_flagged_rows_and_requests(tmp_path):
    batch, flags = prompts(6, 3, 8), {"req0": True, "req1": False, "req2": True}
    bindings = {req: {"flag": flags[req]} for req in batch}
    out = _run(tmp_path, trace_program(MaskedExports()), batch, bindings=bindings)
    _assert_exports_match_saves(out, [])
    for req, result in out.items():
        assert result.exports.keys() == result.saves.keys()
        for name in result.saves:
            assert all(torch.equal(read_export(h), v) for h, v in zip(result.exports[name], result.saves[name], strict=True))
    assert "late" not in out["req1"].exports and "flagged" not in out["req1"].exports  # 3 rows, all before position 4
    # One record per kept request per name: req1 wrote nothing.
    assert len(_records(tmp_path)) == 4


def test_an_all_false_mask_writes_nothing(tmp_path):
    batch = prompts(3, 4)
    sink = _sink(tmp_path)
    out = run_program_on_model(tiny_model(), trace_program(MaskedExports()), prompts=batch, bindings={r: {"flag": False} for r in batch}, export_sink=sink)
    assert all(result.exports == {} for result in out.values())
    assert sink._store is None and glob.glob(os.path.join(str(tmp_path), "*.bin")) == []


@program
class RowsAndLast:
    @step
    def body(self, model):
        h = model.decoder_blocks[2].output
        export("rows", h)
        export("last", h[-1])
        save("rows", h)
        save("last", h[-1])


def test_a_chunked_prefill_joins_its_chunks_and_writes_per_request_values_once(tmp_path):
    batch = prompts(7, 2, 5)
    whole = _run(tmp_path / "whole", trace_program(RowsAndLast()), batch)
    chunked = _run(tmp_path / "chunked", trace_program(RowsAndLast()), batch, chunk_size=3)
    for req, prompt in batch.items():
        rows = chunked[req].exports["rows"][0]
        if len(prompt) > 3:
            assert len(rows["chunks"]) == -(-len(prompt) // 3) and rows["shape"] == [len(prompt), WIDTH]
        assert torch.equal(read_export(rows), chunked[req].saves["rows"][0])
        assert torch.equal(read_export(chunked[req].exports["last"][0]), chunked[req].saves["last"][0])
        # Chunked attention rounds differently from the whole prompt's.
        assert torch.allclose(read_export(rows), read_export(whole[req].exports["rows"][0]), atol=1e-10)
    # "last" is written on each prompt's final chunk only: one record per request.
    assert sum(record["name"] == "last" for record in _records(tmp_path / "chunked")) == len(batch)


@decode_program(steps=slice(0, 2))
def decode_rows(model):
    h = model.decoder_blocks[1].output
    export("h", h)
    save("h", h)


def test_a_decode_window_exports_only_its_active_requests(tmp_path):
    model, ir, batch = tiny_model(), trace_program(decode_rows()), prompts(4, 6)
    sink = _sink(tmp_path)
    try:
        executor = StepExecutor(model, ir, export_sink=sink)
        layout = BatchLayout(
            req_ids=tuple(batch), spans=((0, 1), (1, 2)), prompt_lengths=(4, 6), chunk_starts=(4, 6), is_decode=True, decode_steps=(1, 2)
        )
        kv = {}
        for req, prompt in batch.items():  # fill each request's cache
            executor.step(input_ids=prompt, layout=BatchLayout(req_ids=(req,), spans=((0, len(prompt)),), prompt_lengths=(len(prompt),), chunk_starts=(0,)), bindings={req: {}}, kv=kv)
        result = executor.step(input_ids=torch.tensor([3, 5]), layout=layout, bindings={req: {} for req in batch}, kv=kv)
        sink.flush()
    finally:
        sink.close()
    assert list(result.exports["req0"]) == ["h"] and result.exports["req1"] == {}
    assert torch.equal(read_export(result.exports["req0"]["h"]), result.saves["req0"]["h"])
    assert executor.exports["req1"] == {} and len(_records(tmp_path)) == 1


def test_tensor_parallel_ranks_take_turns_and_rank_zero_reads_every_write(tmp_path, monkeypatch):
    ir, batch = _every_kind_ir(), prompts(5, 3)
    sinks = [_sink(tmp_path, tp_rank=rank, tp_size=2, run_id="run") for rank in range(2)]
    for rank, sink in enumerate(sinks):
        # Ranks are separate processes on separate hosts or pids; here two stores share a process, so name them apart.
        monkeypatch.setattr(vllm_store, "_HOST", f"rank{rank}")
        sink._ensure_store()
    try:
        outs = [run_program_on_model(tiny_model(), ir, prompts=batch, export_sink=sink, max_new_tokens=2, chunk_size=2) for sink in sinks]
        for sink in sinks:
            sink.flush()
    finally:
        for sink in sinks:
            sink.close()

    def leaves(handle):
        if isinstance(handle, tuple):
            return [leaf for item in handle for leaf in leaves(item)]
        return [*handle["chunks"]] if "chunks" in handle else [handle]

    ranks = set()
    for req, result in outs[0].items():
        assert all(h is None for hs in outs[1][req].exports.values() for h in hs)
        for name, handles in result.exports.items():
            for handle in handles:
                for leaf in leaves(handle):
                    run, pp, step_, turn, _ = leaf["key"]
                    assert leaf["rank"] == (step_ + turn) % 2 and run == "run" and pp == 0
                    assert ("file" in leaf) == (leaf["rank"] == 0)  # another rank's write is named by key
                    ranks.add(leaf["rank"])
        for name, handles in result.exports.items():
            saved = list(zip(result.saves["top_values"], result.saves["top_indices"])) if name == "top" else result.saves[name]
            for handle, value in zip(handles, saved, strict=True):
                got = read_export(handle, directory=str(tmp_path))
                same = all(map(torch.equal, got, value)) if isinstance(value, tuple) else torch.equal(got, value)
                assert same, (req, name)
    assert ranks == {0, 1}
    assert {record["rank"] for record in _records(tmp_path)} == {0, 1}


SHAPED = ModelSchema(
    layer_order=tuple(f"decoder_blocks.{i}" for i in range(3)) + ("final_norm", "output_projection"),
    tokenwise_modules=frozenset({"final_norm", "output_projection"}),
    dims={"d": WIDTH, "vocab": VOCAB},
    site_shapes={"decoder_blocks.*.output": ("d",)},
)


@program
class BadMask:
    @step
    def body(self, model):
        h = model.decoder_blocks[0].output
        export("h", h, where=h > 0)  # one bool per element, not per row


def test_the_verifier_checks_exports_without_a_sink():
    assert verify_program(trace_program(EveryKind()), schema=SHAPED).ok
    assert verify_program(trace_program(MaskedExports()), schema=SHAPED).ok
    result = verify_program(trace_program(BadMask()), schema=SHAPED)
    assert not result.ok and result.rule == "shape_bounds" and "where" in result.reason


def test_close_is_idempotent_and_a_closed_store_refuses_writes(tmp_path):
    sink = _sink(tmp_path)
    assert sink.put_batch(torch.ones(2, 3), []) == [] and sink._store is None
    record = sink.put_batch(torch.arange(6.0), [[2, 3]], name="x")[0]
    store = sink._store
    sink.close()
    sink.close()
    assert sink._store is None and not any(t.is_alive() for t in (store._drain_thread, *store._write_threads))
    assert torch.equal(read_export(record), torch.arange(6.0).view(2, 3))
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.put_batch(torch.ones(2), [[2]])


def test_handles_pass_through_the_output_transport_without_shared_memory(tmp_path):
    out = _run(tmp_path, trace_program(RowsAndLast()), prompts(7, 3), chunk_size=4)
    exports = {name: handles for name, handles in out["req0"].exports.items()}
    (saves, encoded), = transport.encode_output_dicts_batch([({}, exports)])
    oneoff, pooled = set(), set()
    for value in encoded.values():
        transport._collect_shm_names(value, oneoff=oneoff, pooled=pooled)
    assert oneoff == set() and pooled == set() and saves == {}
    decoded = transport.decode_output_dict(encoded)
    assert decoded == exports
    assert torch.equal(read_export(decoded["rows"][0]), out["req0"].saves["rows"][0])


def test_requests_laid_out_out_of_order_read_back_their_own_rows(tmp_path):
    # req1's single token comes first in the batch and req0's two tokens after it.
    model, ir, batch = tiny_model(), trace_program(RowsAndLast()), {"req0": prompts(2)["req0"], "req1": prompts(1, seed=7)["req0"]}
    layout = BatchLayout(req_ids=("req0", "req1"), spans=((1, 3), (0, 1)), prompt_lengths=(2, 1), chunk_starts=(0, 0))
    # The block's whole batched output, which each request's export must slice by its own span.
    seen = []
    hook = model.decoder_blocks[2].register_forward_hook(lambda module, args, output: seen.append(output.detach().clone()))
    sink = _sink(tmp_path)
    try:
        executor = StepExecutor(model, ir, export_sink=sink)
        result = executor.step(input_ids=torch.cat([batch["req1"], batch["req0"]]), layout=layout, bindings={r: {} for r in batch}, kv={})
        sink.flush()
    finally:
        sink.close()
        hook.remove()
    for req, (lo, hi) in zip(layout.req_ids, layout.spans):
        rows = read_export(result.exports[req]["rows"])
        assert torch.equal(rows, seen[0][lo:hi]) and torch.equal(rows, result.saves[req]["rows"])


@pytest.mark.parametrize("watermark", [0.0, 0.5])
def test_store_close_writes_what_is_held_and_is_safe_to_repeat(tmp_path, watermark):
    store = vllm_store.Store(str(tmp_path), capacity=1 << 20, staging=1 << 20, shards=2, watermark=watermark)
    records = [store.put(torch.full((3,), float(i)), name=f"t{i}") for i in range(4)]
    store.close()
    store.close()
    store.flush()
    assert store.arena is None and store.files == [] and not any(t.is_alive() for t in (store._drain_thread, *store._write_threads))
    for i, record in enumerate(records):
        assert torch.equal(vllm_store.read(record), torch.full((3,), float(i)))
    with pytest.raises(RuntimeError, match="closed"):
        store.put(torch.ones(2))


def test_read_export_finds_a_keyed_handle_through_the_export_dir_variable(tmp_path, monkeypatch):
    sink = _sink(tmp_path, run_id="run")
    try:
        record = sink.put_batch(torch.arange(4.0), [[2, 2]], name="x")[0]
        sink.flush()
    finally:
        sink.close()
    monkeypatch.delenv(vllm_store.EXPORT_DIR, raising=False)
    monkeypatch.setenv("NNSIGHT_EXPORT_DIR", str(tmp_path))
    assert torch.equal(read_export({"key": record["key"]}), torch.arange(4.0).view(2, 2))


def test_an_export_after_a_module_call_runs_at_its_tap():
    from nnsight.nnengine.executor import _CallModuleWave, _compile_schedule

    @program
    class ExportedLens:
        @prefill
        def body(self, model):
            for li in range(3):
                export(f"lens_{li}", model.final_norm(model.decoder_blocks[li].output[-1]))

    graph = trace_program(ExportedLens()).prefill
    items = list(_compile_schedule(graph).items)
    flat = [n for item in items for n in (item.nodes if isinstance(item, _CallModuleWave) else (item,))]
    order = [n.id for n in flat]
    # Each export runs right after its own norm call, before the next layer's block output is read.
    assert order == [n.id for n in graph.nodes]
