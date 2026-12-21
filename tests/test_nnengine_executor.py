"""The batched executor on a real PyTorch model, against hand-written single-request references."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from _nnengine_tiny import (
    VOCAB,
    WIDTH,
    LogitLens,
    Monitor,
    Steer,
    TinySAE,
    attribution,
    prompts,
    single_layout,
    tiny_model,
)
from nnsight.nnengine import (
    BatchLayout,
    ContinuationState,
    ModuleHandle,
    NNEngineExportSink,
    Scalar,
    State,
    StepExecutor,
    Tensor,
    TokenTensor,
    decode,
    decode_program,
    deserialize_continuation,
    export,
    is_linearized_backward,
    linearized_mode,
    prefill,
    program,
    read_export,
    run_program_on_model,
    save,
    serialize_continuation,
    step,
    step_program,
    stop_if,
    trace_program,
    validate_request_bindings,
)
from test_nnengine_part1 import SHAPED as SIZED
from test_nnengine_part1 import KernelReader, ReadsHiddenUnitsPastWidth

pytestmark = pytest.mark.filterwarnings("ignore:index_reduce")


def reference_generate(model, prompt: torch.Tensor, *, edits: dict, new_tokens: int) -> tuple[list[int], torch.Tensor]:
    """Greedy generation for one request with plain forward hooks ``edits[layer](output, is_decode)``."""
    kv: dict = {}
    phase = {"decode": False}
    hooks = [
        model.decoder_blocks[layer].register_forward_hook(lambda _m, _a, out, fn=fn: fn(out, phase["decode"]))
        for layer, fn in edits.items()
    ]
    try:
        with torch.no_grad():
            logits = model(prompt, single_layout(len(prompt)), kv)
            first_logits = logits[-1]
            tokens = [int(logits[-1].argmax())]
            phase["decode"] = True
            for offset in range(new_tokens):
                layout = single_layout(1, start=len(prompt) + offset, prompt=len(prompt), decode=True)
                tokens.append(int(model(torch.tensor([tokens[-1]]), layout, kv)[-1].argmax()))
    finally:
        for hook in hooks:
            hook.remove()
    return tokens, first_logits


def test_steering_with_per_request_bindings_matches_hooks():
    model, ir = tiny_model(), trace_program(Steer(layer=1))
    batch = prompts(5, 8, 3)
    generator = torch.Generator().manual_seed(7)
    bindings = {req: {"vec": torch.randn(WIDTH, generator=generator, dtype=torch.float64), "alpha": 2.0 + i} for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=4)
    for req, prompt in batch.items():
        vec, alpha = bindings[req]["vec"], bindings[req]["alpha"]
        expected, _ = reference_generate(model, prompt, edits={1: lambda h, _d: h + alpha * vec}, new_tokens=4)
        assert out[req].tokens == expected
    assert any(out[req].tokens != reference_generate(model, p, edits={}, new_tokens=4)[0] for req, p in batch.items())


def test_one_batched_step_returns_the_steered_logits():
    model, ir = tiny_model(), trace_program(Steer(layer=0))
    batch = prompts(4, 6)
    vec = torch.linspace(-1, 1, WIDTH, dtype=torch.float64)
    bindings = {req: {"vec": vec * (i + 1), "alpha": 1.5} for i, req in enumerate(batch)}
    ids = torch.cat(list(batch.values()))
    layout = BatchLayout(req_ids=tuple(batch), spans=((0, 4), (4, 10)), prompt_lengths=(4, 6), chunk_starts=(0, 0))
    result = StepExecutor(model, ir).step(input_ids=ids, layout=layout, bindings=bindings, kv={})
    for g, (req, prompt) in enumerate(batch.items()):
        steer = bindings[req]["vec"] * 1.5
        _, logits = reference_generate(model, prompt, edits={0: lambda h, _d: h + steer}, new_tokens=0)
        assert torch.allclose(result.logits[g], logits, atol=1e-10)


def test_logit_lens_matches_the_captured_hidden_state():
    model, ir = tiny_model(), trace_program(LogitLens(layer=1))
    batch = prompts(5, 9)
    out = run_program_on_model(model, ir, prompts=batch)
    for req, prompt in batch.items():
        captured = {}
        hook = model.decoder_blocks[1].register_forward_hook(lambda _m, _a, h: captured.setdefault("h", h))
        with torch.no_grad():
            model(prompt, single_layout(len(prompt)), {})
        hook.remove()
        expected = model.output_projection(model.final_norm(captured["h"][-1])).log_softmax(-1)
        assert torch.allclose(out[req].saves["lens"][0], expected, atol=1e-10)


def _monitor_reference(model, sae, prompt, threshold, new_tokens):
    carried = {"fired": torch.tensor(0.0, dtype=torch.float64)}
    saves = {"fired": [], "peak": []}

    def edit(h, is_decode):
        features = sae(h)
        if not is_decode:
            carried["peak"] = features.amax()
            return h
        carried["fired"] = carried["fired"] + (features.amax(-1) > threshold).double().sum()
        carried["peak"] = torch.maximum(carried["peak"], features.amax())
        saves["fired"].append(carried["fired"])
        saves["peak"].append(carried["peak"])
        return h * (0.5 if carried["fired"] > 1 else 1.0)

    tokens, _ = reference_generate(model, prompt, edits={1: edit}, new_tokens=new_tokens)
    return tokens, saves


def test_stateful_monitor_carries_state_from_prefill_through_decode():
    model, sae, ir = tiny_model(), TinySAE(), trace_program(Monitor(layer=1))
    batch = prompts(4, 7, 5)
    thresholds = {"req0": 0.9, "req1": 1.4, "req2": 5.0}
    bindings = {req: {"sae": sae, "threshold": thresholds[req]} for req in batch}
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=5)
    for req, prompt in batch.items():
        tokens, saves = _monitor_reference(model, sae, prompt, thresholds[req], 5)
        assert out[req].tokens == tokens
        for name in ("fired", "peak"):
            assert torch.allclose(torch.stack(out[req].saves[name]), torch.stack(saves[name]), atol=1e-10), (req, name)
    assert [float(out[req].saves["fired"][-1]) for req in batch] != [0.0] * 3


def _grads_reference(model, prompt, target, layer):
    captured = {}
    hooks = [model.decoder_blocks[i].register_forward_hook(lambda _m, _a, h, i=i: captured.setdefault(i, h)) for i in (layer, layer + 1)]
    logits = model(prompt, single_layout(len(prompt)), {})
    for hook in hooks:
        hook.remove()
    return logits[-1].log_softmax(-1), captured[layer], captured[layer + 1]


@pytest.mark.parametrize("cut", [False, True])
def test_standard_dx_matches_autograd_and_a_grad_write_flows_back(cut):
    model, ir = tiny_model(), trace_program(attribution("standard_dx")(layer=0, cut=cut))
    batch = prompts(5, 8, 3)
    targets = {req: F.one_hot(torch.tensor(7 * i + 2), VOCAB).double() for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": t} for req, t in targets.items()})
    for req, prompt in batch.items():
        logp, h, h_next = _grads_reference(model, prompt, targets[req], 0)
        g, g_next = torch.autograd.grad((logp * targets[req]).sum(), [h, h_next])
        assert g.abs().sum() > 0
        saves = out[req].saves
        assert torch.allclose(saves["g_next"][0], g_next, atol=1e-10)
        assert torch.allclose(saves["g"][0], torch.zeros_like(g) if cut else g, atol=1e-10)


def test_batched_vjp_returns_one_gradient_per_root_component():
    model, ir = tiny_model(), trace_program(attribution("batched_vjp")(layer=1, cut=False))
    batch = prompts(6, 4)
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": torch.zeros(VOCAB, dtype=torch.float64)} for req in batch})
    for req, prompt in batch.items():
        logp, h, _ = _grads_reference(model, prompt, None, 1)
        top = logp.topk(2).values
        expected = torch.stack([torch.autograd.grad(top[k], h, retain_graph=True)[0] for k in range(2)], 1)
        assert out[req].saves["g"][0].shape == (len(prompt), 2, WIDTH)
        assert torch.allclose(out[req].saves["g"][0], expected, atol=1e-10)


def test_linearized_dx_is_the_gradient_with_attention_and_norm_scales_frozen():
    model, ir = tiny_model(), trace_program(attribution("linearized_dx")(layer=0, cut=False))
    batch = prompts(7, 5)
    targets = {req: F.one_hot(torch.tensor(11 + i), VOCAB).double() for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": t} for req, t in targets.items()})
    assert not is_linearized_backward()
    for req, prompt in batch.items():
        with linearized_mode():
            logp, h, h_next = _grads_reference(model, prompt, targets[req], 0)
        frozen, frozen_next = torch.autograd.grad((logp * targets[req]).sum(), [h, h_next])
        logp, h, _ = _grads_reference(model, prompt, targets[req], 0)
        (full,) = torch.autograd.grad((logp * targets[req]).sum(), [h])
        saved = out[req].saves["g"][0]
        assert torch.allclose(saved, frozen, atol=1e-10)
        assert torch.allclose(out[req].saves["g_next"][0], frozen_next, atol=1e-10)
        assert not torch.allclose(saved, full, atol=1e-6)  # the stop-gradients changed the result
        assert not torch.allclose(saved, full * h.detach(), atol=1e-6)


def test_kernel_probabilities_match_each_request_alone():
    model, ir = tiny_model(), trace_program(KernelReader())
    batch = prompts(4, 9, 6)
    out = run_program_on_model(model, ir, prompts=batch, chunk_size=3, max_new_tokens=2)
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, max_new_tokens=2)[req].saves["probs"]
        for batched, single in zip(out[req].saves["probs"], alone, strict=True):
            width = single.shape[-1]
            assert batched.shape[1] == 2 and torch.allclose(batched[..., :width], single, atol=1e-10)
            assert torch.all(batched[..., width:] == 0)
        assert torch.allclose(out[req].saves["probs"][0].sum(-1), torch.ones(len(prompt), 2, dtype=torch.float64))


@program
class PerRequestProjections:
    weight: Tensor[("d", "k"), "float64"]
    rows: Tensor[("k", "d"), "float64"]
    bias: Tensor[("k",), "float64"]
    direction: Tensor[("d",), "float64"]

    @prefill
    def body(self, model):
        h = model.decoder_blocks[2].output
        save("matmul", h @ self.weight)
        save("linear", F.linear(h, self.rows, self.bias))
        save("einsum", torch.einsum("td,dk->tk", h, self.weight))
        save("dot", h @ self.direction)
        save("cosine", F.cosine_similarity(h, self.direction, dim=-1))


def test_per_request_weights_apply_to_their_own_rows():
    model, ir = tiny_model(), trace_program(PerRequestProjections())
    batch = prompts(5, 3, 6)
    generator = torch.Generator().manual_seed(2)
    bindings = {
        req: {
            "weight": torch.randn(WIDTH, 3, generator=generator, dtype=torch.float64),
            "rows": torch.randn(3, WIDTH, generator=generator, dtype=torch.float64),
            "bias": torch.randn(3, generator=generator, dtype=torch.float64),
            "direction": torch.randn(WIDTH, generator=generator, dtype=torch.float64),
        }
        for req in batch
    }
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings)
    for req, prompt in batch.items():
        captured = {}
        hook = model.decoder_blocks[2].register_forward_hook(lambda _m, _a, h: captured.setdefault("h", h))
        with torch.no_grad():
            model(prompt, single_layout(len(prompt)), {})
        hook.remove()
        h, b = captured["h"], bindings[req]
        expected = {
            "matmul": h @ b["weight"], "linear": F.linear(h, b["rows"], b["bias"]), "einsum": h @ b["weight"],
            "dot": h @ b["direction"], "cosine": F.cosine_similarity(h, b["direction"], dim=-1),
        }
        for name, value in expected.items():
            assert torch.allclose(out[req].saves[name][0], value, atol=1e-10), (req, name)


class Centering(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(0)


@program
class SpanCentering:
    probe: ModuleHandle["span"]

    @prefill
    def body(self, model):
        save("centered", self.probe(model.decoder_blocks[0].output))


def test_span_module_sees_each_request_alone():
    model, ir, probe = tiny_model(), trace_program(SpanCentering()), Centering()
    batch = prompts(3, 7)
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"probe": probe} for req in batch})
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, bindings={req: {"probe": probe}})[req]
        assert torch.allclose(out[req].saves["centered"][0], alone.saves["centered"][0], atol=1e-12)
        assert torch.allclose(out[req].saves["centered"][0].mean(0), torch.zeros(WIDTH, dtype=torch.float64), atol=1e-12)


@program
class BanAndForce:
    banned: Tensor[("vocab",), "float64"]

    @step
    def body(self, model, ctx):
        model.logits = model.logits - 1e9 * self.banned
        save("argmax", model.logits.argmax(-1))
        save("step", ctx.decode_step)


def test_logits_writes_steer_sampling_per_request():
    model, ir = tiny_model(), trace_program(BanAndForce())
    batch = prompts(4, 6)
    free = run_program_on_model(model, ir, prompts=batch, bindings={req: {"banned": torch.zeros(VOCAB, dtype=torch.float64)} for req in batch}, max_new_tokens=3)
    banned = {req: F.one_hot(torch.tensor(free[req].tokens[0]), VOCAB).double() for req in batch}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"banned": banned[req]} for req in batch}, max_new_tokens=3)
    for req in batch:
        assert free[req].tokens[0] not in out[req].tokens
        # decode_step is positions - prompt_len: -L..-1 over the prompt rows, then 0, 1, 2.
        steps = out[req].saves["step"]
        assert steps[0].tolist() == list(range(-len(batch[req]), 0)) and [int(s) for s in steps[1:]] == [0, 1, 2]
        assert [int(s) for s in out[req].saves["argmax"]] == out[req].tokens


@program
class SoftmaxOverPositions:
    @prefill
    def body(self, model, ctx):
        save("weights", ctx.positions.double().softmax(-1))


@program
class StackAcrossTokens:
    @prefill
    def body(self, model):
        h = model.decoder_blocks[0].output
        save("y", torch.stack([h, 2 * h], dim=-3).sum(1))


@program
class TransposeLastTwo:
    @prefill
    def body(self, model):
        save("y", model.decoder_blocks[0].output.transpose(-1, -2))


@program
class SumOverNegativeTuple:
    @prefill
    def body(self, model):
        save("y", model.decoder_blocks[0].output.sum((-2,)))


@program
class CosineNegativeDimOnSecondOperand:
    direction: Tensor[("d",), "float64"]

    @prefill
    def body(self, model):
        save("y", F.cosine_similarity(self.direction, model.decoder_blocks[0].output, dim=-2))


@program
class KeywordSoftmaxNegativeDim:
    @prefill
    def body(self, model):
        save("y", torch.softmax(input=model.decoder_blocks[0].output, dim=-2))


# Prompts of 10 and 14 tokens give 24 rows, the model's width, so a token-axis
# op keeps the row count and only the dim check can refuse it.
@pytest.mark.parametrize(
    "bound",
    [SoftmaxOverPositions(), StackAcrossTokens(), TransposeLastTwo(), SumOverNegativeTuple(), CosineNegativeDimOnSecondOperand(), KeywordSoftmaxNegativeDim()],
)
def test_a_dim_that_resolves_to_the_token_axis_is_refused_at_run_time(bound):
    model, ir = tiny_model(), trace_program(bound)
    bindings = {req: {"direction": torch.ones(WIDTH, dtype=torch.float64)} for req in ("req0", "req1")}
    with pytest.raises(RuntimeError, match="token rows"):
        run_program_on_model(model, ir, prompts=prompts(10, 14), bindings=bindings)


@program
class ProductOfTokenScalars:
    weight: Tensor[("d", "k"), "float64"]

    @prefill
    def body(self, model):
        flat = model.decoder_blocks[0].output.sum(-1)  # one number per token: [T]
        if self.form == "const":
            save("y", flat @ torch.ones(WIDTH, WIDTH, dtype=torch.float64))
        elif self.form == "request":
            save("y", flat @ self.weight)
        else:
            save("y", torch.outer(flat, torch.ones(3, dtype=torch.float64)))


@pytest.mark.parametrize("form", ["const", "request", "outer"])
def test_a_product_of_one_number_per_token_is_refused(form):
    # 24 rows: [T] @ [24, 24] contracts the token axis of both requests and still returns 24 numbers.
    model, ir = tiny_model(), trace_program(ProductOfTokenScalars(form=form))
    bindings = {req: {"weight": torch.ones(WIDTH, 3, dtype=torch.float64)} for req in ("req0", "req1")}
    with pytest.raises(RuntimeError, match="rank >= 1"):
        run_program_on_model(model, ir, prompts=prompts(10, 14), bindings=bindings)


@program
class PerRequestDotWithBias:
    direction: Tensor[("d",), "float64"]
    offset: Tensor[(), "float64"]

    @prefill
    def body(self, model):
        save("y", F.linear(model.decoder_blocks[1].output, self.direction, self.offset))


def test_a_per_request_bias_aligns_to_the_product_rank():
    model, ir = tiny_model(), trace_program(PerRequestDotWithBias())
    batch = prompts(4, 7, 5)
    generator = torch.Generator().manual_seed(9)
    bindings = {req: {"direction": torch.randn(WIDTH, generator=generator, dtype=torch.float64), "offset": float(i + 1)} for i, req in enumerate(batch)}
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings)
    for req, prompt in batch.items():
        h = _capture(model, prompt, 1)
        expected = h @ bindings[req]["direction"] + bindings[req]["offset"]  # F.linear refuses a 1-D weight with a bias
        assert out[req].saves["y"][0].shape == (len(prompt),)
        assert torch.allclose(out[req].saves["y"][0], expected, atol=1e-10)


def _capture(model, prompt, layer):
    captured = {}
    hook = model.decoder_blocks[layer].register_forward_hook(lambda _m, _a, h: captured.setdefault("h", h))
    with torch.no_grad():
        model(prompt, single_layout(len(prompt)), {})
    hook.remove()
    return captured["h"]


@program
class PeakIntoWideState:
    peak = State(shape=(3,), dtype="float64")

    @prefill
    def body(self, model, state):
        state["peak"] = model.decoder_blocks[0].output.amax()  # one number per request into a [3] state


def test_a_state_write_of_the_wrong_shape_is_refused():
    # Three requests and a 3-wide state: a [G] value would broadcast across [G, 3] without the shape check.
    model, ir = tiny_model(), trace_program(PeakIntoWideState())
    with pytest.raises(RuntimeError, match="holds"):
        run_program_on_model(model, ir, prompts=prompts(4, 5, 6))


@program
class PositionWeightedLastToken:
    @step
    def body(self, model, ctx):
        h = model.decoder_blocks[0].output
        save("weighted", ctx.positions.double() * h[-1])
        save("scaled", ctx.is_generated * torch.ones(3, dtype=torch.float64))


def test_lower_rank_operands_broadcast_per_row():
    model, ir = tiny_model(), trace_program(PositionWeightedLastToken())
    batch = prompts(5, 2, 24)
    out = run_program_on_model(model, ir, prompts=batch, max_new_tokens=2)
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, max_new_tokens=2)[req]
        for name in ("weighted", "scaled"):
            for batched, single in zip(out[req].saves[name], alone.saves[name], strict=True):
                assert torch.allclose(batched, single, atol=1e-12)
        weighted, last = out[req].saves["weighted"][0], out[req].saves["weighted"][0][-1] / (len(prompt) - 1)
        assert weighted.shape == (len(prompt), WIDTH)
        assert torch.allclose(weighted, torch.arange(len(prompt), dtype=torch.float64)[:, None] * last, atol=1e-10)
        # In decode is_generated is per-request: each request has one row.
        assert out[req].saves["scaled"][1].shape == (3,) and bool(out[req].saves["scaled"][1].eq(1).all())


@step_program
def steer_fn(model, vec: Tensor[("d",), "float64"], alpha: Scalar["float64"], *, layer: int = 0):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + alpha * vec


def _steer_bindings(batch):
    generator = torch.Generator().manual_seed(11)
    return {req: {"vec": torch.randn(WIDTH, generator=generator, dtype=torch.float64), "alpha": 1.0 + i} for i, req in enumerate(batch)}


def test_a_flat_step_program_runs_like_the_class_form():
    model, batch = tiny_model(), prompts(5, 8, 3)
    bindings = _steer_bindings(batch)
    flat = run_program_on_model(model, trace_program(steer_fn(layer=2)), prompts=batch, bindings=bindings, max_new_tokens=3)
    cls = run_program_on_model(model, trace_program(Steer(layer=2)), prompts=batch, bindings=bindings, max_new_tokens=3)
    assert {req: out.tokens for req, out in flat.items()} == {req: out.tokens for req, out in cls.items()}


@decode_program(steps=slice(0, 2))
def early_steer(model, vec: Tensor[("d",), "float64"], *, layer: int):
    h = model.decoder_blocks[layer].output
    model.decoder_blocks[layer].output = h + vec
    save("steered", h + vec)


def test_a_decode_window_steers_only_its_steps():
    model, ir, batch = tiny_model(), trace_program(early_steer(layer=1)), prompts(5, 8, 3)
    bindings = _steer_bindings(batch)
    out = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=5)
    for req, prompt in batch.items():
        vec, seen = bindings[req]["vec"], {"step": -1}

        def edit(h, is_decode, vec=vec, seen=seen):
            seen["step"] += is_decode
            return h + vec if is_decode and seen["step"] < 2 else h

        expected, _ = reference_generate(model, prompt, edits={1: edit}, new_tokens=5)
        assert out[req].tokens == expected
        assert len(out[req].saves["steered"]) == 2


def _decode_reference(model, prompt, token, edit):
    kv: dict = {}
    with torch.no_grad():
        model(prompt, single_layout(len(prompt)), kv)
        hook = model.decoder_blocks[0].register_forward_hook(lambda _m, _a, h: edit(h))
        try:
            return model(token, single_layout(1, start=len(prompt), prompt=len(prompt), decode=True), kv)[-1]
        finally:
            hook.remove()


def test_a_decode_window_leaves_requests_outside_it_untouched():
    # One decode step batching a request at step 1 (inside the window) with one at step 2 (outside it).
    model, ir, batch = tiny_model(), trace_program(early_steer(layer=0)), prompts(4, 6)
    bindings = _steer_bindings(batch)
    executor, kv = StepExecutor(model, ir), {}
    prefill_layout = BatchLayout(req_ids=tuple(batch), spans=((0, 4), (4, 10)), prompt_lengths=(4, 6), chunk_starts=(0, 0))
    executor.step(input_ids=torch.cat(list(batch.values())), layout=prefill_layout, bindings=bindings, kv=kv)
    ids = torch.tensor([7, 9])
    layout = BatchLayout(
        req_ids=tuple(batch), spans=((0, 1), (1, 2)), prompt_lengths=(4, 6), chunk_starts=(4, 6), is_decode=True, decode_steps=(1, 2)
    )
    result = executor.step(input_ids=ids, layout=layout, bindings=bindings, kv=kv)
    vec = bindings["req0"]["vec"]
    assert torch.allclose(result.logits[0], _decode_reference(model, batch["req0"], ids[:1], lambda h: h + vec), atol=1e-10)
    assert torch.allclose(result.logits[1], _decode_reference(model, batch["req1"], ids[1:], lambda h: h), atol=1e-10)
    assert list(result.saves["req0"]) == ["steered"] and result.saves["req1"] == {}
    assert executor.saves["req1"] == {}


@program
class MaskedDumps:
    flag: Scalar["bool"]

    @step
    def body(self, model, ctx):
        h = model.decoder_blocks[1].output
        save("late_rows", h, where=ctx.positions >= 3)
        save("flagged_rows", h * 2, where=self.flag)
        export("peak", h.amax(-1), where=self.flag)


def test_where_masks_record_only_flagged_rows_and_requests(tmp_path):
    model, ir, batch = tiny_model(), trace_program(MaskedDumps()), prompts(5, 2, 7)
    flags = {"req0": True, "req1": False, "req2": True}
    bindings = {req: {"flag": flags[req]} for req in batch}
    sink = NNEngineExportSink(str(tmp_path), capacity=16 << 20, staging=16 << 20, shards=2)
    try:
        whole = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=2, export_sink=sink)
        chunked = run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=2, chunk_size=2, export_sink=sink)
        sink.flush()
    finally:
        sink.close()
    for req, prompt in batch.items():
        h = _capture(model, prompt, 1)
        late = whole[req].saves["late_rows"]
        # One entry for the prompt's rows from position 3 on, if any, and one per decode step at position >= 3.
        assert len(late) == (len(prompt) > 3) + sum(p >= 3 for p in (len(prompt), len(prompt) + 1))
        if len(prompt) > 3:
            assert torch.allclose(late[0], h[3:], atol=1e-10)
        if flags[req]:
            assert torch.allclose(whole[req].saves["flagged_rows"][0], 2 * h, atol=1e-10)
            assert len(whole[req].saves["flagged_rows"]) == len(whole[req].exports["peak"]) == 3
            assert torch.equal(read_export(whole[req].exports["peak"][0]), h.amax(-1))
        else:
            assert "flagged_rows" not in whole[req].saves and whole[req].exports == {}
        for which in ("saves", "exports"):
            got, ref = getattr(chunked[req], which), getattr(whole[req], which)
            assert got.keys() == ref.keys()
            for name in ref:
                if which == "exports":
                    got[name], ref[name] = read_export(got[name]), read_export(ref[name])
                assert all(torch.allclose(a, b, atol=1e-10) for a, b in zip(got[name], ref[name], strict=True))


@program
class StopAfter:
    limit: Scalar["int64"]

    @decode
    def body(self, model, ctx):
        save("step", ctx.decode_step)
        stop_if(ctx.decode_step >= self.limit)


def test_stop_if_ends_generation_per_request():
    model, ir, batch = tiny_model(), trace_program(StopAfter()), prompts(5, 8, 3)
    limits = {"req0": 1, "req1": 0, "req2": 99}
    out = run_program_on_model(model, ir, prompts=batch, bindings={req: {"limit": limits[req]} for req in batch}, max_new_tokens=4)
    for req, prompt in batch.items():
        full, _ = reference_generate(model, prompt, edits={}, new_tokens=4)
        # Decode step s stops after its own token: the prefill's token plus s + 1 more.
        kept = min(limits[req] + 2, len(full))
        assert out[req].tokens == full[:kept]
        assert out[req].stopped == (limits[req] < 4)


# Admission: each request's bindings are checked on the CPU before it joins a batch.


@program
class BindsEveryKind:
    target: Scalar["int64", 0, "vocab"]
    direction: Tensor[("d",), "float64"]
    clean: TokenTensor[("d",), "float64"]
    probe: ModuleHandle["tokenwise"]

    @prefill
    def body(self, model):
        save("x", model.logits[self.target])


def _good_bindings() -> dict:
    return {"target": 3, "direction": torch.zeros(WIDTH, dtype=torch.float64), "clean": torch.zeros(5, WIDTH, dtype=torch.float64), "probe": nn.Identity()}


@pytest.mark.parametrize(
    ("change", "schema", "match"),
    [
        ({"target": 999999}, SIZED, "outside"),
        ({"target": -1}, SIZED, "outside"),
        ({"target": 3.5}, SIZED, "cast"),
        ({"direction": torch.zeros(WIDTH + 1, dtype=torch.float64)}, SIZED, "shape"),
        ({"direction": torch.zeros(2, WIDTH, dtype=torch.float64)}, SIZED, "shape"),
        ({"direction": torch.zeros(WIDTH + 1, dtype=torch.float64)}, None, "shape"),  # unsized: `d` must agree with `clean`
        ({"clean": torch.zeros(4, WIDTH, dtype=torch.float64)}, SIZED, "row per prompt token"),
        ({"clean": torch.zeros(5, WIDTH + 2, dtype=torch.float64)}, SIZED, "shape"),
        ({"probe": torch.ones(3)}, SIZED, "Module"),
        ({"probe": None}, SIZED, "needs bindings"),
    ],
)
def test_admission_refuses_a_bad_binding(change, schema, match):
    ir = trace_program(BindsEveryKind())
    validate_request_bindings(ir, _good_bindings(), schema=schema, prompt_len=5)
    bindings = {name: value for name, value in {**_good_bindings(), **change}.items() if value is not None}
    with pytest.raises(ValueError, match=match):
        validate_request_bindings(ir, bindings, schema=schema, prompt_len=5)


@program
class LogitOfToken:
    token: Scalar["int64"]

    @prefill
    def body(self, model):
        save("logit", model.logits[self.token])
        save("pair", model.logits[torch.stack([self.token, self.token - 1])])


@program
class LogitOfBoundedToken:
    token: Scalar["int64", 0, VOCAB]

    @prefill
    def body(self, model):
        save("logit", model.logits[self.token])


@pytest.mark.parametrize("together", [True, False])
def test_out_of_range_dynamic_indices_are_clamped_not_sent_to_the_kernel(together):
    # An unbounded index reads the edge row: 999999 the last vocabulary entry, -999999 the first.
    model, ir, batch = tiny_model(), trace_program(LogitOfToken()), prompts(5, 8, 3)
    tokens = {"req0": 7, "req1": 999999, "req2": -999999}
    edge = {"req0": (7, 6), "req1": (VOCAB - 1, VOCAB - 1), "req2": (0, 0)}
    bindings = {req: {"token": tokens[req]} for req in batch}
    groups = [batch] if together else [{req: prompt} for req, prompt in batch.items()]
    for group in groups:
        out = run_program_on_model(model, ir, prompts=group, bindings=bindings)
        for req, prompt in group.items():
            with torch.no_grad():
                logits = model(prompt, single_layout(len(prompt)), {})[-1]
            assert torch.allclose(out[req].saves["logit"][0], logits[edge[req][0]], atol=1e-10)
            assert torch.allclose(out[req].saves["pair"][0], logits[list(edge[req])], atol=1e-10)


def test_bounded_and_constant_indices_raise_on_the_cpu():
    model, batch = tiny_model(), prompts(5, 8)
    with pytest.raises(ValueError, match="outside"):  # admission, before any forward
        run_program_on_model(model, trace_program(LogitOfBoundedToken()), prompts=batch, bindings={req: {"token": 999999} for req in batch})
    with pytest.raises(IndexError, match="out of bounds"):  # a constant list is checked on the host
        run_program_on_model(model, trace_program(ReadsHiddenUnitsPastWidth()), prompts=batch)


@program
class PoolThenRescale:
    """Streaming statistics, a prefill write that reads state, and a decode that reads the state the prefill stored."""

    gain = State(shape=(), dtype="float64", init=2.0)

    @prefill
    def warm(self, model, state):
        h = model.decoder_blocks[0].output
        model.decoder_blocks[0].output = h * (0.3 * state["gain"] + 0.1)
        pooled = model.decoder_blocks[2].output
        values, where = pooled.max(0)
        save("mean", pooled.mean(0))
        save("var", pooled.var(0))
        save("max_where", where)
        state["gain"] = pooled.mean(0).norm()

    @decode
    def watch(self, model, state):
        save("gain", state["gain"])


def _finish(executor, model, prompt, *, req, start, kv, new_tokens):
    # The rest of one request's prefill from `start`, then greedy decode, as run_program_on_model does.
    layout = BatchLayout(req_ids=(req,), spans=((0, len(prompt) - start),), prompt_lengths=(len(prompt),), chunk_starts=(start,))
    tokens = [int(executor.step(input_ids=prompt[start:], layout=layout, bindings={req: {}}, kv=kv).samples[0])]
    for step in range(new_tokens):
        layout = BatchLayout(
            req_ids=(req,), spans=((0, 1),), prompt_lengths=(len(prompt),), chunk_starts=(len(prompt) + step,),
            is_decode=True, decode_steps=(step,),
        )
        tokens.append(int(executor.step(input_ids=torch.tensor([tokens[-1]]), layout=layout, bindings={req: {}}, kv=kv).samples[0]))
    return tokens, executor.output(req)


def test_a_prefill_resumed_from_a_snapshot_at_a_cached_prefix_matches_a_cold_run():
    model, ir = tiny_model(), trace_program(PoolThenRescale())
    turn1 = prompts(12)["req0"]
    turn2 = torch.cat([turn1, prompts(7, seed=9)["req0"]])  # a later turn that extends the first
    cold = run_program_on_model(model, ir, prompts={"t2": turn2}, max_new_tokens=3)["t2"]
    first, kv = StepExecutor(model, ir), {}
    layout = BatchLayout(req_ids=("t1",), spans=((0, 12),), prompt_lengths=(12,), chunk_starts=(0,))
    snapshots = first.step(input_ids=turn1, layout=layout, bindings={"t1": {}}, kv=kv, snapshots={"t1": (4, 8, 12, 16)}).snapshots["t1"]
    assert sorted(snapshots) == [4, 8, 12]  # 16 lies past this step's rows
    for cut in (4, 8, 12):
        # Taken before the step's commit: the state still holds its initial gain, the accumulators cover tokens [0, cut).
        assert snapshots[cut].computed_tokens == cut and "gain" not in snapshots[cut].state
        resumed = StepExecutor(model, ir)
        wire = serialize_continuation(state=snapshots[cut])
        resumed.import_state("t2", deserialize_continuation(payload=wire, device=torch.device("cpu")))
        cached = {("t2", layer): (keys[:cut], values[:cut]) for (_, layer), (keys, values) in kv.items()}
        tokens, out = _finish(resumed, model, turn2, req="t2", start=cut, kv=cached, new_tokens=3)
        assert tokens == cold.tokens
        assert out.saves.keys() == cold.saves.keys()
        for name, values in cold.saves.items():
            for got, want in zip(out.saves[name], values, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=1e-10)


def test_a_prefill_resumed_without_its_state_is_refused_and_reset_forgets_a_request():
    model, ir = tiny_model(), trace_program(PoolThenRescale())
    prompt = prompts(12)["req0"]
    executor = StepExecutor(model, ir)
    layout = BatchLayout(req_ids=("r",), spans=((0, 4),), prompt_lengths=(12,), chunk_starts=(8,))
    with pytest.raises(RuntimeError, match="import its ContinuationState"):
        executor.step(input_ids=prompt[8:], layout=layout, bindings={"r": {}}, kv={})
    with pytest.raises(ValueError, match="cannot resume"):
        executor.import_state("r", ContinuationState(request_id="r", ir_hash="another", step=0, computed_tokens=8, state={}))
    executor.reset_state("r")
    tokens, out = _finish(executor, model, prompt, req="r", start=0, kv={}, new_tokens=1)
    assert executor.export_state("r").computed_tokens == 13 and len(out.saves["gain"]) == 1
    executor.reset_state("r")
    assert "r" not in executor.continuations and executor.output("r").saves == {}


def test_alap_fuses_all_layer_logit_lens_into_one_norm_and_one_lm_head_call():
    from nnsight.nnengine.executor import _CallModuleWave, _compile_schedule

    @program
    class AllLayerLogitLens:
        @prefill
        def body(self, model):
            for li in range(3):
                h = model.decoder_blocks[li].output[-1]
                save(f"layer_{li}", model.output_projection(model.final_norm(h)))

    model, ir, batch = tiny_model(), trace_program(AllLayerLogitLens()), prompts(5, 8, 3)
    sched = _compile_schedule(ir.prefill)
    waves = [item for item in sched.items if isinstance(item, _CallModuleWave)]
    assert len(waves) == 2
    assert len(waves[0].nodes) == len(model.decoder_blocks)
    assert len(waves[1].nodes) == len(model.decoder_blocks)

    calls: list[tuple[str, tuple[int, ...]]] = []

    def tracking_caller(mod, tensor):
        tag = "norm" if mod is model.final_norm else "head" if mod is model.output_projection else "other"
        calls.append((tag, tuple(tensor.shape)))
        return mod(tensor)

    executor = StepExecutor(model, ir, module_caller=tracking_caller)
    req_ids = tuple(batch)
    pieces = [batch[r] for r in req_ids]
    ends = torch.tensor([len(p) for p in pieces]).cumsum(0).tolist()
    starts = [0, *ends[:-1]]
    layout = BatchLayout(
        req_ids=req_ids,
        spans=tuple(zip(starts, ends)),
        prompt_lengths=tuple(len(p) for p in pieces),
        chunk_starts=(0,) * len(req_ids),
    )
    res = executor.step(
        input_ids=torch.cat(pieces),
        layout=layout,
        bindings={r: {} for r in req_ids},
        kv={},
    )
    n_layers = len(model.decoder_blocks)
    # 1 fused final_norm call + 1 fused output_projection call across all layers and all 3 requests.
    assert calls == [
        ("norm", (n_layers * len(req_ids), WIDTH)),
        ("head", (n_layers * len(req_ids), WIDTH)),
    ]
    # Bit-exact check against independent per-request forward.
    for req in req_ids:
        with torch.no_grad():
            captured = []
            hooks = [
                blk.register_forward_hook(lambda _m, _a, out, c=captured: c.append(out[-1]))
                for blk in model.decoder_blocks
            ]
            model(batch[req], single_layout(len(batch[req])), {})
            for h in hooks:
                h.remove()
            for li, h_last in enumerate(captured):
                want = model.output_projection(model.final_norm(h_last))
                torch.testing.assert_close(res.saves[req][f"layer_{li}"], want, rtol=0, atol=1e-10)


def test_alap_3d_coalesces_across_requests_layers_and_distinct_programs():
    from nnsight.nnengine.executor import run_module_calls

    @program
    class AllLayerLogitLens:
        @prefill
        def body(self, model):
            for li in range(3):
                h = model.decoder_blocks[li].output[-1]
                save(f"layer_{li}", model.output_projection(model.final_norm(h)))

    @program
    class ScaledLogitLens:
        @prefill
        def body(self, model):
            for li in range(3):
                h = model.decoder_blocks[li].output[-1] * 0.5
                save(f"scaled_{li}", model.output_projection(model.final_norm(h)))

    model = tiny_model()
    ir_a = trace_program(AllLayerLogitLens())
    ir_b = trace_program(ScaledLogitLens())
    batch = prompts(6, 4)

    calls: list[tuple[str, tuple[int, ...]]] = []

    def tracking_caller(mod, tensor):
        tag = "norm" if mod is model.final_norm else "head" if mod is model.output_projection else "other"
        calls.append((tag, tuple(tensor.shape)))
        return mod(tensor)

    ex_a = StepExecutor(model, ir_a, module_caller=tracking_caller)
    ex_b = StepExecutor(model, ir_b, module_caller=tracking_caller)
    layout_a = BatchLayout(req_ids=("req0",), spans=((0, 6),), prompt_lengths=(6,), chunk_starts=(0,))
    layout_b = BatchLayout(req_ids=("req1",), spans=((0, 4),), prompt_lengths=(4,), chunk_starts=(0,))
    step_a = ex_a.begin(layout=layout_a, bindings={"req0": {}}, device=torch.device("cpu"))
    step_b = ex_b.begin(layout=layout_b, bindings={"req1": {}}, device=torch.device("cpu"))

    def drive_site(key, val_a, val_b):
        while True:
            step_a.visit(key, val_a, coalesce=True)
            step_b.visit(key, val_b, coalesce=True)
            waiting = [s for s in (step_a, step_b) if s.waiting]
            if not waiting:
                break
            errs = run_module_calls(waiting)
            assert not errs

    with torch.no_grad():
        h_a, h_b = [], []
        for req, store in (("req0", h_a), ("req1", h_b)):
            hooks = [blk.register_forward_hook(lambda _m, _a, out, s=store: s.append(out)) for blk in model.decoder_blocks]
            model(batch[req], single_layout(len(batch[req])), {})
            for h in hooks:
                h.remove()
        for li in range(len(model.decoder_blocks)):
            drive_site((f"decoder_blocks.{li}", "output"), h_a[li], h_b[li])

    # 3D coalescing: 2 distinct programs x 3 layers x 1 req = 1 norm call [6, WIDTH] + 1 head call [6, WIDTH].
    assert calls == [("norm", (6, WIDTH)), ("head", (6, WIDTH))]
    # Liveness check: all dead intermediates freed by end of step.
    assert step_a.env.values == {}
    assert step_b.env.values == {}


def test_causal_call_module_feeding_write_site_is_never_sunk():
    @program
    class CausalEditThenReadout:
        proj: ModuleHandle["tokenwise"]

        @prefill
        def body(self, model):
            h0 = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h0 + self.proj(h0) * 0.1
            save("r1", self.proj(model.decoder_blocks[1].output[-1:]))
            save("r2", self.proj(model.decoder_blocks[2].output[-1:]))

    model = tiny_model()
    torch.manual_seed(99)
    proj = nn.Linear(WIDTH, WIDTH, bias=False, dtype=torch.float64)
    ir = trace_program(CausalEditThenReadout())
    batch = prompts(5, 7)
    proj_calls: list[tuple[int, ...]] = []

    def tracking_caller(mod, tensor):
        if mod is proj:
            proj_calls.append(tuple(tensor.shape))
        return mod(tensor)

    executor = StepExecutor(model, ir, module_caller=tracking_caller)
    req_ids = tuple(batch)
    pieces = [batch[r] for r in req_ids]
    ends = torch.tensor([len(p) for p in pieces]).cumsum(0).tolist()
    starts = [0, *ends[:-1]]
    layout = BatchLayout(
        req_ids=req_ids,
        spans=tuple(zip(starts, ends)),
        prompt_lengths=tuple(len(p) for p in pieces),
        chunk_starts=(0,) * len(req_ids),
    )
    res = executor.step(
        input_ids=torch.cat(pieces),
        layout=layout,
        bindings={r: {"proj": proj} for r in req_ids},
        kv={},
    )
    # Call 1: causal write at layer 0 on all 12 tokens (anchored!).
    # Call 2: fused readout wave across layers 1 & 2 (2 layers * 2 reqs = 4 rows)!
    assert proj_calls == [(12, WIDTH), (4, 1, WIDTH)]
    # Verify causal edit actually propagated to layers 1 and 2.
    for req in req_ids:
        with torch.no_grad():
            captured = []
            h0_hook = model.decoder_blocks[0].register_forward_hook(
                lambda _m, _a, out: out + proj(out) * 0.1
            )
            h1_hook = model.decoder_blocks[1].register_forward_hook(
                lambda _m, _a, out: captured.append(proj(out[-1:]))
            )
            h2_hook = model.decoder_blocks[2].register_forward_hook(
                lambda _m, _a, out: captured.append(proj(out[-1:]))
            )
            model(batch[req], single_layout(len(batch[req])), {})
            for h in (h0_hook, h1_hook, h2_hook):
                h.remove()
            torch.testing.assert_close(res.saves[req]["r1"], captured[0], rtol=0, atol=1e-10)
            torch.testing.assert_close(res.saves[req]["r2"], captured[1], rtol=0, atol=1e-10)


def test_alap_fuses_shared_weight_linear_across_layers():
    from nnsight.nnengine.executor import _CallModuleWave, _LinearWave, _compile_schedule

    @program
    class SharedLinearJacobianLens:
        J: Tensor[(WIDTH, WIDTH), "float64"]

        @prefill
        def body(self, model):
            for li in range(3):
                h = model.decoder_blocks[li].output[-1]
                mapped = F.linear(h, self.J)
                save(f"l{li}", model.output_projection(model.final_norm(mapped)))

    model, ir, batch = tiny_model(), trace_program(SharedLinearJacobianLens()), prompts(5, 7)
    sched = _compile_schedule(ir.prefill)
    lin_waves = [item for item in sched.items if isinstance(item, _LinearWave)]
    mod_waves = [item for item in sched.items if isinstance(item, _CallModuleWave)]
    assert len(lin_waves) == 1 and len(lin_waves[0].nodes) == 3
    assert len(mod_waves) == 2

    torch.manual_seed(7)
    J = torch.randn(WIDTH, WIDTH, dtype=torch.float64)
    req_ids = tuple(batch)
    pieces = [batch[r] for r in req_ids]
    ends = torch.tensor([len(p) for p in pieces]).cumsum(0).tolist()
    starts = [0, *ends[:-1]]
    layout = BatchLayout(
        req_ids=req_ids,
        spans=tuple(zip(starts, ends)),
        prompt_lengths=tuple(len(p) for p in pieces),
        chunk_starts=(0,) * len(req_ids),
    )
    res = StepExecutor(model, ir).step(
        input_ids=torch.cat(pieces),
        layout=layout,
        bindings={r: {"J": J} for r in req_ids},
        kv={},
    )
    for req in req_ids:
        with torch.no_grad():
            captured = []
            hooks = [
                blk.register_forward_hook(lambda _m, _a, out, c=captured: c.append(out[-1]))
                for blk in model.decoder_blocks
            ]
            model(batch[req], single_layout(len(batch[req])), {})
            for h in hooks:
                h.remove()
            for li, h_last in enumerate(captured):
                want = model.output_projection(model.final_norm(F.linear(h_last, J)))
                torch.testing.assert_close(res.saves[req][f"l{li}"], want, rtol=0, atol=1e-10)


def test_holistic_prefill_allows_mean_norm_write_and_forces_holistic_contract():
    from nnsight.nnengine import Factorizability, KVEffect, derive_contract
    from nnsight.nnengine.verify import verify_program

    @program
    class MeanNormSteer:
        direction: Tensor[(WIDTH,), "float64"]

        @prefill(holistic=True)
        def body(self, model):
            h = model.decoder_blocks[1].output
            scale = 2.0 * h.norm(dim=-1).mean()
            model.decoder_blocks[1].output = h + scale * self.direction
            save("logits", model.logits)

    model = tiny_model()
    ir = trace_program(MeanNormSteer())
    verify_program(ir)
    contract = derive_contract(ir)
    assert contract.prefill_factorizability is Factorizability.HOLISTIC
    assert contract.prefill_kv_effect is KVEffect.OPAQUE_WRITE

    batch = prompts(6, 4)
    direction = torch.ones(WIDTH, dtype=torch.float64) * 0.25
    req_ids = tuple(batch)
    pieces = [batch[r] for r in req_ids]
    ends = torch.tensor([len(p) for p in pieces]).cumsum(0).tolist()
    starts = [0, *ends[:-1]]
    layout = BatchLayout(
        req_ids=req_ids,
        spans=tuple(zip(starts, ends)),
        prompt_lengths=tuple(len(p) for p in pieces),
        chunk_starts=(0,) * len(req_ids),
    )
    res = StepExecutor(model, ir).step(
        input_ids=torch.cat(pieces),
        layout=layout,
        bindings={r: {"direction": direction} for r in req_ids},
        kv={},
    )
    for req in req_ids:
        with torch.no_grad():
            hook = model.decoder_blocks[1].register_forward_hook(
                lambda _m, _a, out: out + (2.0 * out.norm(dim=-1).mean()) * direction
            )
            want_logits = model(batch[req], single_layout(len(batch[req])), {})
            hook.remove()
            torch.testing.assert_close(res.saves[req]["logits"], want_logits[-1], rtol=0, atol=1e-10)


def _strided(t: torch.Tensor) -> torch.Tensor:
    """The same values as a non-contiguous view (every other element of a doubled last axis)."""
    return torch.stack([t, torch.zeros_like(t)], dim=-1).flatten(-2)[..., ::2]


@pytest.mark.parametrize("x_kind", ["tokens", "requests"])
@pytest.mark.parametrize("w_kind", ["const", "requests"])
@pytest.mark.parametrize("bias", ["vector", "scalar", "strided_vector", "strided_scalar"])
def test_a_fused_linear_wave_gives_each_request_its_own_bias(x_kind, w_kind, bias):
    from nnsight.nnengine.executor import _Env, _eval_linear_wave, _LinearWave, _Val
    from nnsight.nnengine.ir import IRNode, ValueKind

    if x_kind == "tokens" and "scalar" in bias:
        pytest.skip("one number per request does not broadcast over [T, out] rows")
    size, d_in, d_out = 5, 6, 5  # d_out == size, so a [G] bias read as an [out] bias still broadcasts
    lengths = (3, 1, 4, 2, 2)
    ends = torch.tensor(lengths).cumsum(0).tolist()
    layout = BatchLayout(req_ids=tuple("abcde"), spans=tuple(zip([0, *ends[:-1]], ends)), prompt_lengths=lengths, chunk_starts=(0,) * size)
    env = _Env(layout=layout, device=torch.device("cpu"), model=nn.Module(), plan=None)
    gen = torch.Generator().manual_seed(3)
    rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    rows = sum(lengths) if x_kind == "tokens" else size
    xs = [rand(rows, d_in) for _ in range(3)]
    w = rand(d_out, d_in) if w_kind == "const" else rand(size, d_out, d_in)
    b = rand(size, d_out) if "vector" in bias else rand(size)
    if bias.startswith("strided"):
        b = _strided(b)
        assert not b.is_contiguous()
    x_vk = ValueKind.TOKENS if x_kind == "tokens" else ValueKind.REQUESTS
    env.values = {i: _Val(x, x_vk) for i, x in enumerate(xs)}
    env.values[3] = _Val(w, ValueKind.CONST if w_kind == "const" else ValueKind.REQUESTS)
    env.values[4] = _Val(b, ValueKind.REQUESTS)
    args = [{"$in": 0}, {"$in": 1}, {"$in": 2}]
    nodes = tuple(
        IRNode(id=10 + i, op="call_torch", inputs=(i, 3, 4), out_kind=x_vk, attrs={"fn": "torch.nn.functional.linear", "args": args, "kwargs": {}})
        for i in range(3)
    )
    _eval_linear_wave(env, _LinearWave(nodes=nodes))
    owner = env.owner.tolist() if x_kind == "tokens" else list(range(size))
    for i, x in enumerate(xs):
        want = torch.stack([F.linear(x[r], w if w_kind == "const" else w[g], b[g]) for r, g in enumerate(owner)])
        torch.testing.assert_close(env.values[10 + i].data, want, rtol=0, atol=1e-12)


def test_linear_wave_key_skips_a_dict_argument_that_is_not_an_input_reference():
    from nnsight.nnengine.executor import _linear_wave_key
    from nnsight.nnengine.ir import IRNode, ValueKind

    def node(args, kwargs):
        return IRNode(id=3, op="call_torch", inputs=(0, 1), out_kind=ValueKind.TOKENS,
                      attrs={"fn": "torch.nn.functional.linear", "args": args, "kwargs": kwargs})

    x, w = {"$in": 0}, {"$in": 1}
    assert _linear_wave_key(node((x, w), {})) == ("linear", 1, None, ValueKind.TOKENS)
    assert _linear_wave_key(node((x, {"scale": 2}), {})) is None
    assert _linear_wave_key(node((x, w), {"bias": {"scale": 2}})) is None
    assert _linear_wave_key(node((x, w, {"scale": 2}), {})) is None


class GatherOnce:
    """A stand-in sharding adapter: each prepare all-gathers its input in place and counts the gathers per input."""

    def __init__(self, tp: int) -> None:
        self.tp, self.gathers = tp, {}

    def prepare_call_module(self, env, node):
        inp = node.inputs[0]
        self.gathers[inp] = self.gathers.get(inp, 0) + 1
        shard = env.values[inp]
        env.values[inp] = type(shard)(torch.cat([shard.data] * self.tp, dim=-1), shard.kind)
        return lambda: env.values.__setitem__(inp, shard)


def test_a_call_module_wave_prepares_a_shared_sharded_input_once():
    from nnsight.nnengine.executor import _CallModuleWave, _Env, _Val, _call_module_wave
    from nnsight.nnengine.ir import IRNode, ValueKind

    proj = nn.Linear(4, 3, dtype=torch.float64)
    layout = BatchLayout(req_ids=("a", "b"), spans=((0, 2), (2, 5)), prompt_lengths=(2, 3), chunk_starts=(0, 0))
    adapter = GatherOnce(tp=2)
    env = _Env(layout=layout, device=torch.device("cpu"), model=nn.ModuleDict({"proj": proj}), plan=None, adapter=adapter)
    shard, other = torch.randn(5, 2, dtype=torch.float64), torch.randn(5, 2, dtype=torch.float64)
    env.values = {0: _Val(shard, ValueKind.TOKENS), 1: _Val(other, ValueKind.TOKENS)}
    calls = tuple(
        IRNode(id=nid, op="call_module", inputs=(inp,), out_kind=ValueKind.TOKENS, attrs={"module": "proj"})
        for nid, inp in ((10, 0), (11, 0), (12, 1))
    )
    gen = _call_module_wave(env, _CallModuleWave(nodes=calls))
    with pytest.raises(StopIteration):
        next(gen)
    assert adapter.gathers == {0: 1, 1: 1}
    with torch.no_grad():
        for nid, src in ((10, shard), (11, shard), (12, other)):
            torch.testing.assert_close(env.values[nid].data, proj(torch.cat([src, src], dim=-1)), rtol=0, atol=1e-12)
    assert env.values[0].data is shard and env.values[1].data is other  # restored after the wave


def _eager_index(layout: BatchLayout) -> dict[str, torch.Tensor]:
    # The index tensors as _Env built them eagerly before they became lazy.
    size = len(layout.req_ids)
    lengths = torch.tensor([e - s for s, e in layout.spans])
    owner = torch.repeat_interleave(torch.arange(size), lengths)
    starts = torch.tensor([s for s, _ in layout.spans])
    local = torch.arange(len(owner)) - starts[owner]
    done = [c + (e - s) >= p for c, (s, e), p in zip(layout.chunk_starts, layout.spans, layout.prompt_lengths)]
    return {
        "owner": owner, "starts": starts, "local": local, "ends": torch.tensor([e for _, e in layout.spans]),
        "positions": torch.tensor(layout.chunk_starts)[owner] + local, "prompt_lengths": torch.tensor(layout.prompt_lengths),
        "final": torch.tensor([layout.is_decode or d for d in done]),
    }


@pytest.mark.parametrize(
    "layout",
    [
        BatchLayout(req_ids=tuple("abcd"), spans=((0, 1), (1, 2), (2, 3), (3, 4)), prompt_lengths=(5, 3, 9, 2), chunk_starts=(7, 4, 12, 2), is_decode=True),
        BatchLayout(req_ids=("x",), spans=((0, 1),), prompt_lengths=(1,), chunk_starts=(0,)),  # a one-token prompt
        BatchLayout(req_ids=("a", "b"), spans=((1, 2), (0, 1)), prompt_lengths=(4, 4), chunk_starts=(5, 6), is_decode=True),  # rows swapped
        BatchLayout(req_ids=tuple("abc"), spans=((0, 3), (3, 4), (4, 6)), prompt_lengths=(3, 8, 2), chunk_starts=(0, 6, 0)),  # mixed lengths
        BatchLayout(req_ids=("p", "q"), spans=((0, 4), (4, 6)), prompt_lengths=(10, 6), chunk_starts=(4, 2)),  # middle chunk, last chunk
    ],
)
def test_lazy_index_tensors_equal_the_eager_ones(layout):
    from nnsight.nnengine.executor import _Env

    env = _Env(layout=layout, device=torch.device("cpu"), model=nn.Module(), plan=None)
    for name, want in _eager_index(layout).items():
        got = getattr(env, name)
        assert got.dtype == want.dtype and torch.equal(got, want), name
        assert getattr(env, name) is got  # built once
    assert env.final_rows == _eager_index(layout)["final"].tolist()


@program
class CaptureDecode:
    @decode
    def body(self, model):
        save("h", model.decoder_blocks[1].output)


@pytest.mark.parametrize("steer", [False, True])
def test_decode_steps_build_no_index_tensor(monkeypatch, steer):
    from nnsight.nnengine import executor as ex

    model, batch = tiny_model(), prompts(4, 6, 3)
    ir = trace_program(Steer(layer=1) if steer else CaptureDecode())
    bindings = {req: {"vec": torch.randn(WIDTH, dtype=torch.float64), "alpha": 0.5} if steer else {} for req in batch}
    envs = []
    real_open = ex.StepExecutor._open
    monkeypatch.setattr(ex.StepExecutor, "_open", lambda self, **kw: envs.append(out := real_open(self, **kw)) or out)
    run_program_on_model(model, ir, prompts=batch, bindings=bindings, max_new_tokens=3)
    decodes = [env for env, _ in envs if env.layout.is_decode]
    assert len(decodes) == 3
    cached = ex._ROW_INDEX[torch.device("cpu")][0]
    for env in decodes:
        for name in ("starts", "positions", "local", "prompt_lengths", "final"):
            assert getattr(env, f"_{name}") is None, name
        # Steering repeats each request's vector to its row (`owner`); every request's logits row is read through `ends`.
        assert env._owner._base is cached if steer else env._owner is None
        assert env._ends._base is cached


def test_requests_sharing_one_binding_tensor_match_their_own_copies_with_kept_bindings():
    from nnsight.nnengine import backward, backward_root, keep_for_backward
    from nnsight.nnengine.executor import _install

    @program
    class SteerGrad:
        vec: Tensor[("d",), "float64"]
        target: Tensor[("vocab",), "float64"]

        @prefill
        def forward(self, model):
            keep_for_backward("vec", self.vec)
            h = model.decoder_blocks[0].output
            model.decoder_blocks[0].output = h + self.vec
            backward_root("loss", (model.logits.log_softmax(-1) * self.target).sum(-1))

        @backward(mode="standard_dx")
        def grads_of(self, grads):
            save("g", grads["vec"])

    model, ir = tiny_model(), trace_program(SteerGrad())
    batch = prompts(5, 3, 4)
    shared, target = torch.randn(WIDTH, dtype=torch.float64), F.one_hot(torch.tensor(5), VOCAB).double()
    lengths = [len(p) for p in batch.values()]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    layout = BatchLayout(req_ids=tuple(batch), spans=tuple(zip([0, *ends[:-1]], ends)), prompt_lengths=tuple(lengths), chunk_starts=(0,) * 3)

    def run(vecs):
        ex = StepExecutor(model, ir)
        bindings = {req: {"vec": v, "target": target} for req, v in zip(batch, vecs)}
        open_step = ex.begin(layout=layout, bindings=bindings, device=torch.device("cpu"), allow_backward=True, grad_bindings=True)
        handles = _install(model, ir.prefill, open_step.driver)
        try:
            out = model(torch.cat(list(batch.values())), layout, {})
        finally:
            for handle in handles:
                handle.remove()
        logits = open_step.visit(("", "logits"), out.index_select(0, open_step.env.ends - 1))
        result = ex.end(open_step, logits=logits, samples=open_step.visit(("", "samples"), logits.argmax(-1)))
        return result

    before = shared.clone()
    one, own = run([shared] * 3), run([shared.clone() for _ in range(3)])
    assert torch.equal(one.logits, own.logits)
    for req in batch:
        assert one.saves[req]["g"].abs().sum() > 0
        assert torch.equal(one.saves[req]["g"], own.saves[req]["g"])
    assert torch.equal(shared, before) and shared.grad is None and not shared.requires_grad


# --- per-request ops: elementwise ops run directly on the batch, the rest under vmap at every group size ---

from types import SimpleNamespace

from nnsight.nnengine.executor import _call_requests, _Val
from nnsight.nnengine.ir import IRNode, ValueKind
from nnsight.nnengine.ops import TENSOR_METHODS, TENSOR_PROPERTIES, TORCH_FNS, resolve


def _requests_call(fn: str, args: list, kwargs: dict, values: list[_Val]):
    node = IRNode(id=0, op="call", attrs={"fn": fn, "args": args, "kwargs": kwargs}, out_kind=ValueKind.REQUESTS)
    return _call_requests(SimpleNamespace(size=next(len(v.data) for v in values if v.kind is ValueKind.REQUESTS)), node, values)


def _per_request(fn: str, args: list, kwargs: dict, values: list[_Val]) -> torch.Tensor:
    # The reference: the op on each request's own values, stacked.
    from nnsight.nnengine.executor import _fill

    rows = []
    for g in range(next(len(v.data) for v in values if v.kind is ValueKind.REQUESTS)):
        given = [v.data[g] if v.kind is ValueKind.REQUESTS else v.data for v in values]
        rows.append(resolve(fn)(*_fill(args, given), **{k: _fill(t, given) for k, t in kwargs.items()}))
    return torch.stack(rows)


def _req(*shape, dtype=torch.float64):
    return _Val(torch.randn(*shape, dtype=torch.float64).to(dtype), ValueKind.REQUESTS)


def _const(data):
    return _Val(data, ValueKind.CONST)


A, B = {"$in": 0}, {"$in": 1}
DIRECT_CASES = {
    "scalar per request plus a constant vector": ("torch.add", [A, B], {}, lambda: [_req(3), _const(torch.randn(4, dtype=torch.float64))]),
    "column plus row": ("torch.add", [A, B], {}, lambda: [_req(3, 3, 1), _req(3, 4)]),
    "scalar times a matrix": ("torch.mul", [A, B], {}, lambda: [_req(3), _req(3, 3, 4)]),
    "constant of higher rank": ("torch.sub", [A, B], {}, lambda: [_req(3, 4), _const(torch.randn(2, 4, dtype=torch.float64))]),
    "three-argument where on a per-request flag": ("torch.where", [A, 1.0, 0.0], {}, lambda: [_Val(torch.tensor([True, False, True]), ValueKind.REQUESTS)]),
    "where with keyword other": ("torch.where", [A, B], {"other": {"$in": 2}}, lambda: [_Val(torch.randn(3, 4) > 0, ValueKind.REQUESTS), _req(3, 4), _req(3)]),
    "clamp with a per-request scalar minimum": ("torch.clamp", [A], {"min": B}, lambda: [_req(3, 4), _req(3)]),
    "method clamp with a per-request maximum": ("Tensor.clamp", [A], {"max": B}, lambda: [_req(3, 2, 4), _req(3)]),
    "comparison": ("torch.gt", [A, B], {}, lambda: [_req(3, 4), _req(3, 1)]),
    "unary exp": ("torch.exp", [A], {}, lambda: [_req(3, 4)]),
    "functional gelu": ("torch.nn.functional.gelu", [A], {}, lambda: [_req(3, 2, 4)]),
    "logical not": ("torch.logical_not", [A], {}, lambda: [_Val(torch.randn(3, 4) > 0, ValueKind.REQUESTS)]),
    "full_like": ("torch.full_like", [A, 2.5], {}, lambda: [_req(3, 4)]),
    "half cast": ("Tensor.half", [A], {}, lambda: [_req(3, 4)]),
    "long cast": ("Tensor.long", [A], {}, lambda: [_req(3, 4)]),
    "to a dtype": ("Tensor.to", [A, {"$dtype": "float32"}], {}, lambda: [_req(3, 4)]),
    "to the dtype of a higher-rank constant": ("Tensor.to", [A, B], {}, lambda: [_req(3, 4), _const(torch.zeros(2, 5, dtype=torch.float32))]),
}


@pytest.mark.parametrize("case", DIRECT_CASES, ids=list(DIRECT_CASES))
def test_elementwise_per_request_ops_run_without_vmap_and_match_each_request(case, monkeypatch):
    fn, args, kwargs, make = DIRECT_CASES[case]
    values = make()
    expected = _per_request(fn, args, kwargs, values)

    def no_vmap(*a, **k):
        raise AssertionError("elementwise op went through vmap")

    monkeypatch.setattr(torch, "vmap", no_vmap)
    out = _requests_call(fn, args, kwargs, values)
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)  # a vectorized kernel may round the last bit differently


# Argument forms tried on every allowlisted op; an op keeps the forms PyTorch accepts.
def _forms():
    x, y = _req(3, 4, 3), _req(3, 4, 3)
    mask, mask2 = _Val(x.data > 0, ValueKind.REQUESTS), _Val(y.data > 0, ValueKind.REQUESTS)
    ints, idx = _Val((x.data.abs() * 4).long() + 1, ValueKind.REQUESTS), _Val(torch.tensor([[2, 0], [1, 3], [3, 3]]), ValueKind.REQUESTS)
    w, wt, v = _req(3, 5, 3), _req(3, 3, 5), _req(3, 4)
    C = {"$in": 2}
    return [
        ([A], [x]), ([A, -1], [x]), ([A, 1], [x]), ([A, 2], [x]), ([A, B], [x, y]), ([A, B], [mask, mask2]), ([A, B], [ints, ints]),
        ([A], [mask]), ([A], [ints]), ([A, B, C], [mask, x, y]), ([A, 2.0], [x]), ([A, -1, [3, 1]], [x]), ([A, 0, 1], [x]),
        ([A, [1, 0]], [x]), ([A, [12]], [x]), ([A, {"$dtype": "float32"}], [x]), ([A, B], [x, w]), ([A, B], [x, wt]),
        ([A, B], [v, v]), ([[A, B]], [x, y]), ([[A, B], -1], [x, y]), (["ij,ij->i", A, B], [x, y]),
        ([A, 0], [x]), ([A, B], [x, mask]), ([A, B], [x, idx]), ([A, [0, 1]], [x]),
    ]


def _outcome(fn, args, values):
    try:
        return _requests_call(fn, args, {}, values)
    except Exception as error:  # the failure itself is the outcome compared across group sizes
        return type(error)


def _first_row(value):
    return tuple(_first_row(item) for item in value) if isinstance(value, tuple) else value[:1] if isinstance(value, torch.Tensor) else value


def _same(a, b) -> bool:
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and torch.allclose(a.double(), b.double(), equal_nan=True)
    return a is b


ALL_OPS = sorted(TORCH_FNS) + [f"Tensor.{name}" for name in sorted(TENSOR_METHODS | set(TENSOR_PROPERTIES))]


@pytest.mark.parametrize("fn", ALL_OPS)
def test_one_request_and_three_requests_agree_on_every_op(fn):
    torch.manual_seed(0)
    succeeded = 0
    for args, values in _forms():
        many = _outcome(fn, args, values)
        one = _outcome(fn, args, [_Val(v.data[:1], v.kind) for v in values])
        assert _same(one, _first_row(many)), (fn, args, one, many)
        succeeded += not isinstance(many, type)
    assert succeeded, f"no argument form ran {fn}"


@pytest.mark.parametrize(
    "fn, args, values",
    [
        ("Tensor.__getitem__", [A, B], lambda x: [x, _Val(x.data > 0, ValueKind.REQUESTS)]),
        ("torch.where", [B], lambda x: [x, _Val(x.data > 0, ValueKind.REQUESTS)]),
    ],
    ids=["bool mask index", "one-argument where"],
)
def test_data_dependent_shapes_fail_for_a_group_of_one_too(fn, args, values):
    for size in (1, 3):
        with pytest.raises(RuntimeError):
            _requests_call(fn, args, {}, values(_req(size, 4)))


def test_a_constant_cast_to_a_per_request_tensor_gains_the_request_axis():
    const = torch.randn(4, dtype=torch.float64)
    outs = {}
    for size in (1, 3):
        out = _requests_call("Tensor.to", [A, B], {}, [_const(const), _req(size, 8, dtype=torch.float16)])
        assert out.shape == (size, 4) and out.dtype == torch.float16
        outs[size] = out
    assert torch.equal(outs[1], outs[3][:1])


@pytest.mark.parametrize("mode", ["standard_dx", "batched_vjp", "linearized_dx"])
def test_a_backward_on_one_request_matches_the_same_request_in_a_batch(mode):
    model, ir = tiny_model(), trace_program(attribution(mode)(layer=0, cut=False))
    batch = prompts(5, 8, 3)
    targets = {req: F.one_hot(torch.tensor(3 * i + 1), VOCAB).double() for i, req in enumerate(batch)}
    together = run_program_on_model(model, ir, prompts=batch, bindings={req: {"target": t} for req, t in targets.items()})
    for req, prompt in batch.items():
        alone = run_program_on_model(model, ir, prompts={req: prompt}, bindings={req: {"target": targets[req]}})
        for name in ("loss", "g", "g_next"):
            assert torch.allclose(alone[req].saves[name][0], together[req].saves[name][0], atol=1e-10), (mode, name)
