"""Adversarial tests for the bounded single-use replay model transport.

No network, model, credential or real billing rate is involved. These tests
prove that budget/single-use enforcement lives in the wrapper, not in boolean
markers, and that only one complete, validated, settled response can reach the
writer.
"""

from __future__ import annotations

import copy
import json

import pytest

from tests.dec7_bounded_transport import (
    BoundedSingleUseTransport,
    BoundedTransportError,
    ReplayAggregateBudget,
    canonical_request,
    read_record_events,
    request_digest,
)

MODEL = "pinned-replay-model"
_DELETE = object()
REQUEST = {
    "system": "system instructions",
    "user": "user instructions with evidence",
    "payload": {
        "temperature": 0.4,
        "max_tokens": 100,
        "response_format": {"type": "json_object"},
    },
    "model": MODEL,
}
RESPONSE = {
    "model": MODEL,
    "choices": [
        {
            "finish_reason": "stop",
            "message": {"content": json.dumps({"title": "Recorded draft"})},
        }
    ],
    "usage": {
        "prompt_tokens": 20,
        "completion_tokens": 30,
        "total_tokens": 50,
    },
}
REQUEST_DIGEST = request_digest(REQUEST)


def _base_config(tmp_path, name="record.jsonl"):
    return {
        "run_record_path": tmp_path / name,
        "pinned_model": MODEL,
        "max_output_tokens": 100,
        "input_rate_units_per_token": 3,
        "output_rate_units_per_token": 7,
        "approved_ceiling_units": 1000,
    }


def _config(tmp_path, name="record.jsonl", **overrides):
    kwargs = _base_config(tmp_path, name)
    kwargs.update(
        {
            "approved_request_digest": REQUEST_DIGEST,
            "request_input_token_upper_bound": 100,
        }
    )
    if "input_token_counter" in overrides:
        kwargs.pop("approved_request_digest")
        kwargs.pop("request_input_token_upper_bound")
    kwargs.update(overrides)
    return kwargs


_DEFAULT_RESPONSE = object()


class _Inner:
    def __init__(self, response=_DEFAULT_RESPONSE, *, error=None, on_call=None):
        self.response = RESPONSE if response is _DEFAULT_RESPONSE else response
        self.error = error
        self.on_call = on_call
        self.calls: list[dict] = []

    def __call__(self, request):
        import copy as _copy

        self.calls.append(_copy.deepcopy(request))
        if self.on_call is not None:
            self.on_call(request)
        if self.error is not None:
            raise self.error
        return _copy.deepcopy(self.response)


def _transport(tmp_path, inner, name="record.jsonl", **overrides):
    return BoundedSingleUseTransport(inner=inner, **_config(tmp_path, name, **overrides))


def test_success_reserves_before_dispatch_and_settles_exact_cost(tmp_path):
    record_path = tmp_path / "record.jsonl"
    seen_at_dispatch: list[list[dict]] = []

    def on_call(request):
        assert record_path.is_file()
        seen_at_dispatch.append(read_record_events(record_path))

    inner = _Inner(on_call=on_call)
    transport = _transport(tmp_path, inner)
    response = transport(REQUEST)

    assert transport.call_count == 1
    assert transport.used is True
    assert transport.request == REQUEST
    assert transport.response == RESPONSE
    assert response == RESPONSE
    assert response is not RESPONSE
    assert transport.usage == RESPONSE["usage"]
    assert transport.usage is not transport.response["usage"]
    assert transport.actual_units == 20 * 3 + 30 * 7
    assert transport.reserved_units == 100 * 3 + 100 * 7
    assert seen_at_dispatch == [
        [
            {
                "schema": "dec7-bounded-transport-record/1",
                "state": "reserved",
                "pinned_model": MODEL,
                "request_digest": REQUEST_DIGEST,
                "approved_request_digest": REQUEST_DIGEST,
                "input_bound_source": "approved_request_digest",
                "request_input_token_upper_bound": 100,
                "max_output_tokens": 100,
                "input_rate_units_per_token": 3,
                "output_rate_units_per_token": 7,
                "approved_ceiling_units": 1000,
                "reserved_units": 1000,
            }
        ]
    ]

    events = read_record_events(record_path)
    assert [event["state"] for event in events] == ["reserved", "settled"]
    settled = events[1]
    assert settled["reserved_units"] == 1000
    assert settled["actual_units"] == 270
    assert settled["prompt_tokens"] == 20
    assert settled["completion_tokens"] == 30
    assert settled["total_tokens"] == 50
    assert settled["pinned_model"] == MODEL
    assert settled["request_digest"] == transport.last_request_digest
    assert settled["approved_request_digest"] == REQUEST_DIGEST
    assert transport.last_request_digest == REQUEST_DIGEST
    assert transport.last_request_digest.startswith("sha256:")


def test_wrapper_and_restart_cannot_reuse_the_same_run_record(tmp_path):
    record_path = tmp_path / "record.jsonl"
    inner = _Inner()
    transport = _transport(tmp_path, inner)
    transport(REQUEST)
    before = record_path.read_text(encoding="utf-8")

    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == "already_used"
    assert len(inner.calls) == 1

    restarted_inner = _Inner()
    restarted = _transport(tmp_path, restarted_inner)
    with pytest.raises(BoundedTransportError) as exc:
        restarted(REQUEST)
    assert exc.value.code == "run_record_exists"
    assert restarted_inner.calls == []
    assert restarted.used is True
    assert record_path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"pinned_model": None}, "invalid_budget_config"),
        ({"pinned_model": ""}, "invalid_budget_config"),
        ({"pinned_model": "bad model!"}, "invalid_budget_config"),
        ({"pinned_model": 123}, "invalid_budget_config"),
        ({"configured_model": ""}, "invalid_budget_config"),
        ({"configured_model": "bad model!"}, "invalid_budget_config"),
        ({"configured_model": 123}, "invalid_budget_config"),
        ({"request_input_token_upper_bound": 0}, "invalid_budget_config"),
        ({"request_input_token_upper_bound": -1}, "invalid_budget_config"),
        ({"request_input_token_upper_bound": True}, "invalid_budget_config"),
        ({"request_input_token_upper_bound": 1.5}, "invalid_budget_config"),
        ({"request_input_token_upper_bound": "100"}, "invalid_budget_config"),
        ({"max_output_tokens": 0}, "invalid_budget_config"),
        ({"max_output_tokens": -2}, "invalid_budget_config"),
        ({"max_output_tokens": 2.5}, "invalid_budget_config"),
        ({"max_output_tokens": True}, "invalid_budget_config"),
        ({"input_rate_units_per_token": -1}, "invalid_budget_config"),
        ({"input_rate_units_per_token": 1.5}, "invalid_budget_config"),
        ({"input_rate_units_per_token": True}, "invalid_budget_config"),
        ({"output_rate_units_per_token": -1}, "invalid_budget_config"),
        ({"output_rate_units_per_token": 1.5}, "invalid_budget_config"),
        ({"output_rate_units_per_token": False}, "invalid_budget_config"),
        ({"approved_ceiling_units": 0}, "invalid_budget_config"),
        ({"approved_ceiling_units": -1}, "invalid_budget_config"),
        ({"approved_ceiling_units": 10.5}, "invalid_budget_config"),
        ({"approved_ceiling_units": True}, "invalid_budget_config"),
        ({"approved_ceiling_units": 999}, "budget_insufficient"),
        ({"approved_request_digest": None}, "invalid_budget_config"),
        ({"approved_request_digest": ""}, "invalid_budget_config"),
        ({"approved_request_digest": "sha256:abc"}, "invalid_budget_config"),
        ({"approved_request_digest": "sha256:" + "A" * 64}, "invalid_budget_config"),
        ({"approved_request_digest": 123}, "invalid_budget_config"),
        ({"request_input_token_upper_bound": None}, "invalid_budget_config"),
    ],
)
def test_invalid_budget_config_fails_before_any_record_or_call(
    tmp_path, overrides, code
):
    inner = _Inner()
    with pytest.raises(BoundedTransportError) as exc:
        _transport(tmp_path, inner, **overrides)
    assert exc.value.code == code
    assert inner.calls == []
    assert not (tmp_path / "record.jsonl").exists()


def test_non_callable_inner_and_bad_record_paths_are_refused(tmp_path):
    inner = _Inner()
    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(inner="not callable", **_config(tmp_path))
    assert exc.value.code == "invalid_budget_config"

    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(inner=inner, **_config(tmp_path, run_record_path=""))
    assert exc.value.code == "invalid_budget_config"

    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(
            inner=inner,
            **_config(tmp_path, run_record_path=tmp_path / "missing" / "record.jsonl"),
        )
    assert exc.value.code == "run_record_unavailable"

    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(
            inner=inner, **_config(tmp_path, run_record_path=tmp_path)
        )
    assert exc.value.code == "run_record_unavailable"

    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(inner=inner, **_base_config(tmp_path, "no-approval.jsonl"))
    assert exc.value.code == "invalid_budget_config"

    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(
            inner=inner,
            **_base_config(tmp_path, "bad-counter.jsonl"),
            input_token_counter="not callable",
        )
    assert exc.value.code == "invalid_budget_config"

    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(
            inner=inner,
            **_base_config(tmp_path, "mixed-mode.jsonl"),
            input_token_counter=lambda _canonical: 10,
            approved_request_digest=REQUEST_DIGEST,
            request_input_token_upper_bound=100,
        )
    assert exc.value.code == "invalid_budget_config"
    assert inner.calls == []


def _with_request(**changes):
    request = copy.deepcopy(REQUEST)
    for key, value in changes.items():
        if value is _DELETE:
            request.pop(key, None)
        else:
            request[key] = value
    return request


def _bad_requests():
    bad_payload = copy.deepcopy(REQUEST["payload"])
    bad_payload["extra"] = True
    bad_temp_bool = copy.deepcopy(REQUEST["payload"])
    bad_temp_bool["temperature"] = True
    bad_temp_nan = copy.deepcopy(REQUEST["payload"])
    bad_temp_nan["temperature"] = float("nan")
    bad_max_bool = copy.deepcopy(REQUEST["payload"])
    bad_max_bool["max_tokens"] = True
    bad_max_zero = copy.deepcopy(REQUEST["payload"])
    bad_max_zero["max_tokens"] = 0
    bad_max_float = copy.deepcopy(REQUEST["payload"])
    bad_max_float["max_tokens"] = 10.5
    bad_max_over = copy.deepcopy(REQUEST["payload"])
    bad_max_over["max_tokens"] = 101
    bad_format = copy.deepcopy(REQUEST["payload"])
    bad_format["response_format"] = {"type": "text"}
    return [
        ("not an object", None, "invalid_request"),
        ("list", [], "invalid_request"),
        ("missing user", _with_request(user=_DELETE), "invalid_request"),
        ("extra key", _with_request(extra="x"), "invalid_request"),
        ("model mismatch", _with_request(model="other-model"), "model_mismatch"),
        ("blank system", _with_request(system="   "), "invalid_request"),
        ("non-string user", _with_request(user=None), "invalid_request"),
        ("payload not object", _with_request(payload="x"), "invalid_request"),
        ("payload extra key", _with_request(payload=bad_payload), "invalid_request"),
        ("bool temperature", _with_request(payload=bad_temp_bool), "invalid_request"),
        ("nan temperature", _with_request(payload=bad_temp_nan), "invalid_request"),
        ("bool max_tokens", _with_request(payload=bad_max_bool), "invalid_request"),
        ("zero max_tokens", _with_request(payload=bad_max_zero), "invalid_request"),
        ("float max_tokens", _with_request(payload=bad_max_float), "invalid_request"),
        ("max_tokens over bound", _with_request(payload=bad_max_over), "max_output_exceeded"),
        ("wrong response_format", _with_request(payload=bad_format), "invalid_request"),
    ]


@pytest.mark.parametrize(("label", "bad_request", "code"), _bad_requests())
def test_request_validation_fails_before_reservation_or_dispatch(
    tmp_path, label, bad_request, code
):
    inner = _Inner()
    transport = _transport(tmp_path, inner, name="record.jsonl")
    with pytest.raises(BoundedTransportError) as exc:
        transport(bad_request)
    assert exc.value.code == code, label
    assert inner.calls == []
    assert transport.used is True
    assert transport.call_count == 0
    assert not transport.record_path.exists()

    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == "already_used"
    assert inner.calls == []


def test_ambiguous_transport_failure_blocks_retry_and_restart(tmp_path):
    inner = _Inner(error=RuntimeError("connection dropped"))
    transport = _transport(tmp_path, inner)
    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == "transport_error"
    assert exc.value.__cause__ is inner.error
    assert transport.call_count == 1
    assert transport.used is True
    assert transport.response is None
    assert transport.usage is None
    assert transport.actual_units is None

    events = read_record_events(transport.record_path)
    assert [event["state"] for event in events] == ["reserved", "ambiguous"]
    assert events[1]["reason"] == "transport_error"
    assert events[1]["reserved_units"] == 1000

    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == "already_used"
    assert len(inner.calls) == 1

    restart_inner = _Inner()
    restarted = _transport(tmp_path, restart_inner)
    with pytest.raises(BoundedTransportError) as exc:
        restarted(REQUEST)
    assert exc.value.code == "run_record_exists"
    assert restart_inner.calls == []


def _response_with(**changes):
    response = copy.deepcopy(RESPONSE)
    for key, value in changes.items():
        if value is _DELETE:
            response.pop(key, None)
        else:
            response[key] = value
    return response


def _with_choice(**changes):
    response = copy.deepcopy(RESPONSE)
    for key, value in changes.items():
        if value is _DELETE:
            response["choices"][0].pop(key, None)
        else:
            response["choices"][0][key] = value
    return response


def _with_usage(**changes):
    response = copy.deepcopy(RESPONSE)
    for key, value in changes.items():
        if value is _DELETE:
            response["usage"].pop(key, None)
        else:
            response["usage"][key] = value
    return response


def _bad_responses():
    return [
        ("none", None, "missing_response"),
        ("list", [], "missing_response"),
        ("missing model", _response_with(model=_DELETE), "response_model_mismatch"),
        ("model mismatch", _response_with(model="other"), "response_model_mismatch"),
        ("choices not list", _response_with(choices={}), "choice_count_invalid"),
        ("zero choices", _response_with(choices=[]), "choice_count_invalid"),
        (
            "two choices",
            _response_with(choices=copy.deepcopy(RESPONSE["choices"]) * 2),
            "choice_count_invalid",
        ),
        ("choice not object", _response_with(choices=["x"]), "invalid_response"),
        (
            "missing finish_reason",
            _with_choice(finish_reason=_DELETE),
            "finish_reason_not_stop",
        ),
        (
            "truncated finish_reason",
            _with_choice(finish_reason="length"),
            "finish_reason_not_stop",
        ),
        (
            "content filter finish_reason",
            _with_choice(finish_reason="content_filter"),
            "finish_reason_not_stop",
        ),
        ("missing message", _with_choice(message=_DELETE), "missing_message"),
        ("message not object", _with_choice(message="text"), "missing_message"),
        (
            "missing content",
            _with_choice(message={"role": "assistant"}),
            "missing_content",
        ),
        (
            "blank content",
            _with_choice(message={"content": "   "}),
            "missing_content",
        ),
        (
            "non-string content",
            _with_choice(message={"content": {"x": 1}}),
            "missing_content",
        ),
        ("missing usage", _response_with(usage=_DELETE), "missing_usage"),
        ("usage not object", _response_with(usage=[]), "missing_usage"),
        ("zero prompt tokens", _with_usage(prompt_tokens=0), "missing_usage"),
        ("negative prompt tokens", _with_usage(prompt_tokens=-1), "missing_usage"),
        ("bool prompt tokens", _with_usage(prompt_tokens=True), "missing_usage"),
        ("float prompt tokens", _with_usage(prompt_tokens=20.0), "missing_usage"),
        ("zero completion tokens", _with_usage(completion_tokens=0), "missing_usage"),
        (
            "negative completion tokens",
            _with_usage(completion_tokens=-5),
            "missing_usage",
        ),
        (
            "bool completion tokens",
            _with_usage(completion_tokens=True),
            "missing_usage",
        ),
        (
            "float completion tokens",
            _with_usage(completion_tokens=30.0),
            "missing_usage",
        ),
        (
            "prompt tokens over input bound",
            _with_usage(prompt_tokens=101, total_tokens=131),
            "input_usage_exceeds_bound",
        ),
        (
            "completion tokens over output bound",
            _with_usage(completion_tokens=101, total_tokens=121),
            "output_usage_exceeds_bound",
        ),
        (
            "total tokens mismatch",
            _with_usage(total_tokens=51),
            "total_usage_mismatch",
        ),
        (
            "total tokens float",
            _with_usage(total_tokens=50.0),
            "total_usage_mismatch",
        ),
    ]


def test_response_model_must_equal_configured_unprefixed_model_not_wire_model(
    tmp_path,
):
    wire_model = "custom-opencode-go/glm-5.3-flash"
    configured_model = "glm-5.3-flash"
    request = _with_request(model=wire_model)
    digest = request_digest(request)

    def build(response_model, name):
        response = copy.deepcopy(RESPONSE)
        if response_model is _DELETE:
            response.pop("model", None)
        else:
            response["model"] = response_model
        inner = _Inner(response)
        transport = BoundedSingleUseTransport(
            inner=inner,
            run_record_path=tmp_path / name,
            pinned_model=wire_model,
            configured_model=configured_model,
            approved_request_digest=digest,
            request_input_token_upper_bound=100,
            max_output_tokens=100,
            input_rate_units_per_token=3,
            output_rate_units_per_token=7,
            approved_ceiling_units=1000,
        )
        return transport, inner

    transport, inner = build(configured_model, "configured-unprefixed.jsonl")
    response = transport(request)
    assert response["model"] == configured_model
    assert transport.request["model"] == wire_model
    assert transport.pinned_model == wire_model
    assert transport.configured_model == configured_model
    assert transport.call_count == 1
    assert inner.calls == [request]
    events = read_record_events(transport.record_path)
    assert [event["state"] for event in events] == ["reserved", "settled"]
    assert events[0]["pinned_model"] == wire_model

    for label, response_model in (
        ("prefixed-wire", wire_model),
        ("other-model", "other-model"),
        ("missing-model", _DELETE),
    ):
        transport, inner = build(response_model, f"{label}.jsonl")
        with pytest.raises(BoundedTransportError) as exc:
            transport(request)
        assert exc.value.code == "response_model_mismatch", label
        assert transport.response is None
        assert transport.call_count == 1
        assert len(inner.calls) == 1
        events = read_record_events(transport.record_path)
        assert [event["state"] for event in events] == ["reserved", "ambiguous"]
        assert events[1]["reason"] == "response_model_mismatch"


def test_response_model_accepts_prefixed_id_only_when_it_is_configured_model(tmp_path):
    request = _with_request(model=MODEL)
    transport = _transport(tmp_path, _Inner(), configured_model=MODEL)
    response = transport(request)
    assert response["model"] == MODEL
    assert transport.configured_model == MODEL

    response = copy.deepcopy(RESPONSE)
    response["model"] = "custom-opencode-go/" + MODEL
    transport = _transport(
        tmp_path,
        _Inner(response),
        name="prefixed.jsonl",
        configured_model=MODEL,
    )
    with pytest.raises(BoundedTransportError) as exc:
        transport(request)
    assert exc.value.code == "response_model_mismatch"
    events = read_record_events(transport.record_path)
    assert events[1]["reason"] == "response_model_mismatch"


@pytest.mark.parametrize(("label", "bad_response", "code"), _bad_responses())
def test_invalid_completion_is_rejected_and_left_ambiguous(
    tmp_path, label, bad_response, code
):
    inner = _Inner(bad_response)
    transport = _transport(tmp_path, inner)
    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == code, label
    assert len(inner.calls) == 1
    assert transport.call_count == 1
    assert transport.used is True
    assert transport.response is None
    assert transport.usage is None
    assert transport.actual_units is None

    events = read_record_events(transport.record_path)
    assert [event["state"] for event in events] == ["reserved", "ambiguous"]
    assert events[1]["reason"] == code
    assert "actual_units" not in events[1]

    with pytest.raises(BoundedTransportError) as again:
        transport(REQUEST)
    assert again.value.code == "already_used"
    assert len(inner.calls) == 1


@pytest.mark.parametrize(
    ("label", "changed_request", "code"),
    [
        (
            "changed user prompt",
            _with_request(user=REQUEST["user"] + " extra instructions"),
            "request_digest_mismatch",
        ),
        (
            "changed system prompt",
            _with_request(system=REQUEST["system"] + " extra rules"),
            "request_digest_mismatch",
        ),
        (
            "changed temperature",
            _with_request(
                payload={**REQUEST["payload"], "temperature": 0.5}
            ),
            "request_digest_mismatch",
        ),
        (
            "changed lower max_tokens",
            _with_request(payload={**REQUEST["payload"], "max_tokens": 99}),
            "request_digest_mismatch",
        ),
        (
            "changed response_format",
            _with_request(
                payload={
                    **REQUEST["payload"],
                    "response_format": {"type": "text"},
                }
            ),
            "invalid_request",
        ),
        (
            "changed higher max_tokens",
            _with_request(payload={**REQUEST["payload"], "max_tokens": 101}),
            "max_output_exceeded",
        ),
        (
            "changed model",
            _with_request(model="other-model"),
            "model_mismatch",
        ),
    ],
)
def test_changed_prompt_model_or_limits_cannot_reuse_approved_bound(
    tmp_path, label, changed_request, code
):
    inner = _Inner()
    transport = _transport(tmp_path, inner, name=f"changed-{label}.jsonl")
    with pytest.raises(BoundedTransportError) as exc:
        transport(changed_request)
    assert exc.value.code == code, label
    assert inner.calls == []
    assert transport.used is True
    assert transport.call_count == 0
    assert not transport.record_path.exists()


def test_trusted_counter_is_invoked_on_exact_immutable_request_before_reserve(
    tmp_path,
):
    seen: list[str] = []
    record_path = tmp_path / "counter.jsonl"

    def counter(canonical: str) -> int:
        assert not record_path.exists(), "counter must run before reservation/dispatch"
        parsed = json.loads(canonical)
        assert parsed == REQUEST
        assert set(parsed) == {"system", "user", "payload", "model"}
        assert parsed["model"] == MODEL
        assert parsed["payload"] == REQUEST["payload"]
        seen.append(canonical)
        return 80

    inner = _Inner()
    transport = _transport(
        tmp_path,
        inner,
        name="counter.jsonl",
        input_token_counter=counter,
        approved_ceiling_units=1000,
    )
    transport(REQUEST)

    assert seen == [canonical_request(REQUEST)]
    assert transport.bound_source == "trusted_request_input_counter"
    assert transport.approved_request_digest is None
    assert transport.request_input_token_upper_bound == 80
    assert transport.reserved_units == 80 * 3 + 100 * 7
    events = read_record_events(record_path)
    assert [event["state"] for event in events] == ["reserved", "settled"]
    reserved = events[0]
    assert reserved["request_digest"] == REQUEST_DIGEST
    assert reserved["approved_request_digest"] is None
    assert reserved["input_bound_source"] == "trusted_request_input_counter"
    assert reserved["request_input_token_upper_bound"] == 80
    assert reserved["reserved_units"] == 940


def _raising_counter(_canonical: str) -> int:
    raise RuntimeError("counter unavailable")


@pytest.mark.parametrize(
    ("counter", "code"),
    [
        (lambda _canonical: 0, "input_counter_invalid"),
        (lambda _canonical: -1, "input_counter_invalid"),
        (lambda _canonical: True, "input_counter_invalid"),
        (lambda _canonical: 10.5, "input_counter_invalid"),
        (lambda _canonical: "80", "input_counter_invalid"),
        (_raising_counter, "input_counter_failed"),
        (lambda _canonical: 1000, "budget_insufficient"),
    ],
)
def test_trusted_counter_failure_or_over_ceiling_fails_before_record_and_dispatch(
    tmp_path, counter, code
):
    inner = _Inner()
    transport = _transport(
        tmp_path,
        inner,
        name=f"counter-fail-{code}.jsonl",
        input_token_counter=counter,
    )
    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == code
    assert inner.calls == []
    assert transport.call_count == 0
    assert not transport.record_path.exists()


def test_counter_mutation_of_original_request_cannot_change_validation_reservation_or_dispatch(
    tmp_path,
):
    original = copy.deepcopy(REQUEST)
    inner = _Inner()
    mutations: list[dict] = []

    def mutating_counter(canonical: str) -> int:
        assert json.loads(canonical) == REQUEST
        mutations.append(copy.deepcopy(original))
        # A hostile/buggy counter mutates the caller's original dict and nested payload.
        original["system"] = "mutated system prompt"
        original["user"] = "mutated user prompt"
        original["payload"]["max_tokens"] = 1
        original["payload"]["temperature"] = 0.9
        original["model"] = "mutated-model"
        return 80

    transport = _transport(
        tmp_path,
        inner,
        name="mutation.jsonl",
        input_token_counter=mutating_counter,
    )
    response = transport(original)

    assert mutations == [REQUEST]
    assert original != REQUEST
    assert original["model"] == "mutated-model"
    assert transport.request == REQUEST
    assert transport.last_request_digest == REQUEST_DIGEST
    assert transport.request_input_token_upper_bound == 80
    assert transport.reserved_units == 80 * 3 + 100 * 7
    assert inner.calls == [REQUEST]
    assert response == RESPONSE
    events = read_record_events(transport.record_path)
    assert [event["state"] for event in events] == ["reserved", "settled"]
    assert events[0]["request_digest"] == REQUEST_DIGEST
    assert events[0]["reserved_units"] == 940
    assert events[1]["request_digest"] == REQUEST_DIGEST


def test_usage_without_total_tokens_is_accepted_when_bounds_hold(tmp_path):
    response = copy.deepcopy(RESPONSE)
    response["usage"].pop("total_tokens")
    response["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
    inner = _Inner(response)
    transport = _transport(tmp_path, inner)
    assert transport(REQUEST) == response
    assert transport.actual_units == 270
    events = read_record_events(transport.record_path)
    assert events[1]["state"] == "settled"
    assert events[1]["total_tokens"] == 50


def test_aggregate_budget_preallocates_exclusive_stage_ceilings_before_dispatch(
    tmp_path,
):
    budget = ReplayAggregateBudget(approved_ceiling_units=3000)
    assert budget.snapshot() == {
        "approved_ceiling_units": 3000,
        "allocations": {},
        "allocated_units": 0,
        "remaining_units": 3000,
    }
    budget.preallocate("writer", 1000)
    budget.preallocate("extraction", 1000)
    assert budget.remaining_units == 1000
    with pytest.raises(BoundedTransportError) as exc:
        budget.preallocate("review", 1001)
    assert exc.value.code == "aggregate_budget_insufficient"
    assert "review" not in budget.allocations
    assert budget.remaining_units == 1000
    with pytest.raises(BoundedTransportError) as exc:
        budget.preallocate("writer", 1)
    assert exc.value.code == "budget_stage_duplicate"
    for stage, units, code in (
        ("", 1, "invalid_budget_config"),
        ("review", 0, "invalid_budget_config"),
        ("review", -1, "invalid_budget_config"),
        ("review", True, "invalid_budget_config"),
        ("review", 10.5, "invalid_budget_config"),
    ):
        with pytest.raises(BoundedTransportError) as exc:
            budget.preallocate(stage, units)
        assert exc.value.code == code
    budget.preallocate("review", 1000)
    assert budget.snapshot() == {
        "approved_ceiling_units": 3000,
        "allocations": {"writer": 1000, "extraction": 1000, "review": 1000},
        "allocated_units": 3000,
        "remaining_units": 0,
    }


@pytest.mark.parametrize("ceiling", [0, -1, True, 10.5, "3000", None])
def test_aggregate_budget_rejects_invalid_ceiling(ceiling):
    with pytest.raises(BoundedTransportError) as exc:
        ReplayAggregateBudget(approved_ceiling_units=ceiling)
    assert exc.value.code == "invalid_budget_config"


def test_transports_preallocate_shared_aggregate_ceiling_and_refuse_overflow(
    tmp_path,
):
    budget = ReplayAggregateBudget(approved_ceiling_units=2000)
    writer_inner = _Inner()
    extraction_inner = _Inner()
    writer = BoundedSingleUseTransport(
        inner=writer_inner,
        **_config(
            tmp_path,
            "writer.jsonl",
            aggregate_budget=budget,
            budget_stage="writer",
            approved_ceiling_units=1000,
        ),
    )
    extraction = BoundedSingleUseTransport(
        inner=extraction_inner,
        **_config(
            tmp_path,
            "extraction.jsonl",
            aggregate_budget=budget,
            budget_stage="extraction",
            approved_ceiling_units=1000,
        ),
    )
    assert budget.allocations == {"writer": 1000, "extraction": 1000}
    assert writer.aggregate_budget is budget
    assert extraction.aggregate_budget is budget
    review_inner = _Inner()
    review_path = tmp_path / "review.jsonl"
    with pytest.raises(BoundedTransportError) as exc:
        BoundedSingleUseTransport(
            inner=review_inner,
            **_config(
                tmp_path,
                "review.jsonl",
                aggregate_budget=budget,
                budget_stage="review",
                approved_ceiling_units=1000,
            ),
        )
    assert exc.value.code == "aggregate_budget_insufficient"
    assert "review" not in budget.allocations
    assert not review_path.exists()
    assert writer_inner.calls == [] and extraction_inner.calls == []
    assert not (tmp_path / "writer.jsonl").exists()
    assert not (tmp_path / "extraction.jsonl").exists()

    writer(REQUEST)
    extraction(REQUEST)
    assert budget.allocated_units == 2000
    assert writer.actual_units == 270
    assert extraction.actual_units == 270
    assert writer.reserved_units == 1000
    assert extraction.reserved_units == 1000
    writer_events = read_record_events(tmp_path / "writer.jsonl")
    extraction_events = read_record_events(tmp_path / "extraction.jsonl")
    for events, stage in (
        (writer_events, "writer"),
        (extraction_events, "extraction"),
    ):
        assert [event["state"] for event in events] == ["reserved", "settled"]
        assert events[0]["budget_stage"] == stage
        assert events[0]["aggregate_ceiling_units"] == 2000
        assert events[0]["stage_ceiling_units"] == 1000
        assert events[1]["budget_stage"] == stage


def test_transport_requires_budget_and_stage_together_and_does_not_consume_on_error(
    tmp_path,
):
    budget = ReplayAggregateBudget(approved_ceiling_units=2000)
    inner = _Inner()
    with pytest.raises(BoundedTransportError) as exc:
        _transport(tmp_path, inner, name="missing-stage.jsonl", aggregate_budget=budget)
    assert exc.value.code == "invalid_budget_config"
    with pytest.raises(BoundedTransportError) as exc:
        _transport(tmp_path, inner, name="missing-budget.jsonl", budget_stage="writer")
    assert exc.value.code == "invalid_budget_config"
    with pytest.raises(BoundedTransportError) as exc:
        _transport(
            tmp_path,
            inner,
            name="bad-budget.jsonl",
            aggregate_budget=object(),
            budget_stage="writer",
        )
    assert exc.value.code == "invalid_budget_config"
    with pytest.raises(BoundedTransportError) as exc:
        _transport(
            tmp_path,
            inner,
            name="bad-config.jsonl",
            aggregate_budget=budget,
            budget_stage="writer",
            approved_request_digest="not-a-digest",
        )
    assert exc.value.code == "invalid_budget_config"
    assert budget.allocations == {}
    assert inner.calls == []
    assert not (tmp_path / "bad-config.jsonl").exists()


def test_pinned_family_is_validated_and_recorded_with_the_exact_model(tmp_path):
    inner = _Inner()

    def on_call(_request):
        events = read_record_events(tmp_path / "family-record.jsonl")
        assert events[0]["pinned_family"] == "deepseek"

    inner.on_call = on_call
    transport = _transport(
        tmp_path,
        inner,
        name="family-record.jsonl",
        pinned_model=MODEL,
        pinned_family="deepseek",
    )
    assert transport.pinned_family == "deepseek"
    response = transport(REQUEST)
    assert response == RESPONSE
    events = read_record_events(tmp_path / "family-record.jsonl")
    assert [event["state"] for event in events] == ["reserved", "settled"]
    assert events[0]["pinned_family"] == "deepseek"
    assert events[1]["pinned_family"] == "deepseek"

    for bad_family in ("", "bad family", "n/a?", True, 7):
        bad_inner = _Inner()
        record_path = tmp_path / f"bad-family-{bad_family!r}.jsonl"
        with pytest.raises(BoundedTransportError) as exc:
            _transport(
                tmp_path,
                bad_inner,
                name=record_path.name,
                pinned_family=bad_family,
            )
        assert exc.value.code == "invalid_budget_config"
        assert bad_inner.calls == []
        assert not record_path.exists()


@pytest.mark.parametrize(
    ("label", "finish_reason", "expected"),
    [
        ("length", "length", "length"),
        ("content_filter", "content_filter", "content_filter"),
        ("missing", _DELETE, None),
    ],
)
def test_non_stop_finish_reason_is_recorded_on_ambiguous_record(
    tmp_path, label, finish_reason, expected
):
    response = _with_choice(finish_reason=finish_reason)
    transport = _transport(tmp_path, _Inner(response), name=f"{label}.jsonl")
    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == "finish_reason_not_stop"
    events = read_record_events(transport.record_path)
    assert [event["state"] for event in events] == ["reserved", "ambiguous"]
    assert events[1]["reason"] == "finish_reason_not_stop"
    assert events[1]["finish_reason"] == expected
    assert transport.response is None
    assert transport.usage is None


def test_multi_call_stage_reserves_before_every_call_and_honors_max_calls(tmp_path):
    record_path = tmp_path / "multi.jsonl"
    seen_at_dispatch: list[list[str]] = []

    def on_call(request):
        seen_at_dispatch.append(
            [event["state"] for event in read_record_events(record_path)]
        )

    inner = _Inner(on_call=on_call)
    transport = BoundedSingleUseTransport(
        inner=inner,
        run_record_path=record_path,
        pinned_model=MODEL,
        input_token_counter=lambda _canonical: 100,
        max_output_tokens=100,
        input_rate_units_per_token=3,
        output_rate_units_per_token=7,
        approved_ceiling_units=2000,
        max_calls=2,
    )
    second_request = copy.deepcopy(REQUEST)
    second_request["user"] = "second bounded request with evidence"

    transport(REQUEST)
    transport(second_request)

    assert transport.call_count == 2
    assert transport.total_actual_units == 540
    assert transport.actual_units == 270
    assert transport.last_request_digest == request_digest(second_request)
    assert seen_at_dispatch == [
        ["reserved"],
        ["reserved", "settled", "reserved"],
    ]
    events = read_record_events(record_path)
    assert [event["state"] for event in events] == [
        "reserved",
        "settled",
        "reserved",
        "settled",
    ]
    assert events[0]["request_digest"] == REQUEST_DIGEST
    assert events[2]["request_digest"] == request_digest(second_request)
    assert [event["actual_units"] for event in events if "actual_units" in event] == [
        270,
        270,
    ]

    with pytest.raises(BoundedTransportError) as exc:
        transport(REQUEST)
    assert exc.value.code == "already_used"
    assert len(inner.calls) == 2


def test_multi_call_stage_checks_cumulative_reservation_before_dispatch(tmp_path):
    record_path = tmp_path / "multi-ceiling.jsonl"
    inner = _Inner()
    transport = BoundedSingleUseTransport(
        inner=inner,
        run_record_path=record_path,
        pinned_model=MODEL,
        input_token_counter=lambda _canonical: 100,
        max_output_tokens=100,
        input_rate_units_per_token=3,
        output_rate_units_per_token=7,
        approved_ceiling_units=1200,
        max_calls=2,
    )
    transport(REQUEST)
    second_request = copy.deepcopy(REQUEST)
    second_request["user"] = "second bounded request with evidence"
    with pytest.raises(BoundedTransportError) as exc:
        transport(second_request)
    assert exc.value.code == "budget_insufficient"
    assert len(inner.calls) == 1
    assert [event["state"] for event in read_record_events(record_path)] == [
        "reserved",
        "settled",
    ]
