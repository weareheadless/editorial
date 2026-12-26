from editorial.models import Brief, Source
from editorial.providers.voice import BUILTIN
from editorial.providers.writer import OpenAIWriter, WriterError


TEXT = "The source says the kit uses a white epoxy foot and a metal ring."


def brief() -> Brief:
    return Brief.model_validate(
        {"tenant": "demo", "mode": "brief", "topic": {"question": "How is the kit made?"}}
    )


def source() -> Source:
    return Source(id="src_1", url="https://example.org/kit", text=TEXT, passages=[TEXT])


def payload(**overrides):
    data = {
        "title": "How the kit is made",
        "body_markdown": (
            "## Materials\n\nThe kit uses a white epoxy foot and a metal ring. "
            "The source explains the materials used in the construction."
        ),
        "claims": [{
            "text": "The kit uses a white epoxy foot and a metal ring.",
            "quote": TEXT,
            "source_id": "src_1",
        }],
    }
    data.update(overrides)
    return data


def writer_with(payloads):
    writer = OpenAIWriter(model="test")
    calls = []
    responses = iter(payloads)

    def call(system, user):
        calls.append((system, user))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    writer._call = call
    writer.sleep = lambda _: None
    return writer, calls


def write(writer):
    return writer.write(
        brief=brief(), voice=BUILTIN, locale="en", sources=[source()]
    )


def test_reasks_after_build_failure_then_returns_artifact():
    writer, calls = writer_with([payload(claims=[]), payload()])
    artifact = write(writer)
    assert artifact.claims
    assert len(calls) == 2
    assert calls[0] == calls[1]


def test_raises_last_build_error_after_three_attempts():
    writer, calls = writer_with([payload(claims=[])] * 3)
    try:
        write(writer)
    except WriterError as exc:
        assert str(exc) == "the draft attributed none of its facts to a source, so it has no evidence"
    else:
        raise AssertionError("expected WriterError")
    assert len(calls) == 3


def test_reasks_after_any_build_error():
    writer, calls = writer_with([
        payload(body_markdown="Too short."),
        payload(),
    ])
    assert write(writer).claims
    assert len(calls) == 2


def test_call_error_is_not_retried():
    error = WriterError("call failed")
    writer, calls = writer_with([error])
    try:
        write(writer)
    except WriterError as exc:
        assert exc is error
    else:
        raise AssertionError("expected WriterError")
    assert len(calls) == 1
