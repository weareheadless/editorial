"""What a correction round is told about an unsupported claim.

The live failure was a writer reciting a numeric claim under the wrong source
id twice while two other sources in the same read carried the figure and the
claim's own terms. The coroutine cannot reassign evidence or weaken the check;
it can only hand the writer a bounded, verifiable correction hint.
"""

from __future__ import annotations

from editorial.models import Artifact, Claim, PostState, Source
from editorial.providers.verify import verify
from editorial.providers.writer import FakeWriter
from editorial.orchestrator import Hold

from .conftest import make_brief, new_post


CLAIM_TEXT = "Coastal region sales rose 42 percent in the spring quarter."


def _source(source_id: str, text: str) -> Source:
    return Source(
        id=source_id,
        url=f"https://example.test/{source_id}",
        title=source_id,
        text=text,
        passages=[text],
    )


def _artifact(sources: list[Source], *, source_id: str = "src_bad") -> Artifact:
    return Artifact(
        locale="en",
        title="A market reading",
        slug="a-market-reading",
        body_markdown="The market changed.\n\n" + CLAIM_TEXT,
        sources=sources,
        claims=[Claim(text=CLAIM_TEXT, source_id=source_id)],
    )


class CapturingWriter(FakeWriter):
    def __init__(self, build=None):
        self.calls = []
        self.build = build

    def write(self, **kwargs):
        self.calls.append(kwargs)
        if self.build is not None:
            artifact = kwargs["previous"].model_copy(deep=True)
            self.build(artifact, kwargs)
            return artifact
        return super().write(**kwargs)


def _post(store, rounds: int = 1):
    brief = make_brief(
        policy={
            "approval": "none",
            "publish": True,
            "min_words": 20,
            "fact_check_rounds": rounds,
            "on_unverified": "hold",
        }
    )
    return new_post(store, brief)


def test_correction_round_offers_bounded_alternate_sources(store, orchestrator):
    sources = [
        _source("src_bad", "The market slowed in the coastal region."),
        _source(
            "src_good_a",
            "Coastal region sales rose 42 percent in the spring quarter, "
            "the association said.",
        ),
        _source(
            "src_good_b",
            "Sales in the coastal region rose 42 percent during the spring "
            "quarter.",
        ),
    ]
    sources.extend(
        _source(f"src_noise_{index}", f"Unrelated notice number {index}.")
        for index in range(226)
    )
    assert len(sources) == 229

    def fix(artifact, kwargs):
        artifact.claims[0].source_id = "src_good_a"
        artifact.claims[0].quote = next(
            source.text for source in artifact.sources if source.id == "src_good_a"
        )

    writer = CapturingWriter(build=fix)
    orchestrator.writer = writer
    post = _post(store)
    artifact = orchestrator._verify_loop(post, _artifact(sources), orchestrator._voice(post))

    assert artifact.status != "held"
    assert len(writer.calls) == 1
    issues = writer.calls[0]["issues"]
    hint = "\n".join(issues)
    assert "src_bad" in hint
    assert "src_good_a" in hint and "src_good_b" in hint
    assert "42 percent" in hint
    assert "coastal" in hint.lower() and "sales" in hint.lower()
    assert "verify the whole claim" in hint.lower()
    assert "omit" in hint.lower()
    assert "preserve unaffected passages" in hint.lower()
    assert "avoid new facts" in hint.lower()
    assert "verbatim" in hint.lower() and "24 characters" in hint
    # Bounded: 229 sources do not become 229 hints.
    shown_ids = {
        source.id
        for source in sources
        if source.id != "src_bad" and source.id in hint
    }
    assert len(shown_ids) <= 3
    assert not any(source_id.startswith("src_noise_") for source_id in shown_ids)
    # Every offered excerpt is short and verbatim in its source.
    for source in sources:
        if source.id in {"src_good_a", "src_good_b"}:
            assert source.text[:20] in hint


def test_hint_never_reassigns_or_hides_a_failure(store, orchestrator):
    sources = [
        _source("src_bad", "The market slowed in the coastal region."),
        _source(
            "src_good",
            "Coastal region sales rose 42 percent in the spring quarter.",
        ),
    ]
    writer = CapturingWriter(build=lambda artifact, kwargs: None)
    orchestrator.writer = writer
    post = _post(store, rounds=1)
    original = _artifact(sources)

    try:
        orchestrator._verify_loop(post, original, orchestrator._voice(post))
    except Hold:
        pass
    else:
        raise AssertionError("an unproved claim must hold, not pass silently")

    # The writer was told about the alternate, but nothing was reassigned.
    assert len(writer.calls) == 1
    assert "src_good" in "\n".join(writer.calls[0]["issues"])
    assert original.claims[0].source_id == "src_bad"
    assert [source.id for source in original.sources] == ["src_bad", "src_good"]
    assert original.sources[0].text == "The market slowed in the coastal region."

    held = post.artifacts["en"]
    assert held.status == "held"
    assert held.claims and held.claims[0].source_id == "src_bad"
    assert held.editorial["hold"]["issues"]


def test_hint_excerpt_is_bounded_and_verbatim_in_a_long_source(store, orchestrator):
    filler = " ".join(f"Sentence {index} is background filler." for index in range(100))
    relevant = (
        "Coastal region sales rose 42 percent in the spring quarter."
    )
    long_text = filler + " " + relevant + " " + filler
    sources = [
        _source("src_bad", "The market slowed in the coastal region."),
        _source("src_long", long_text),
    ]

    def fix(artifact, kwargs):
        artifact.claims[0].source_id = "src_long"

    writer = CapturingWriter(build=fix)
    orchestrator.writer = writer
    post = _post(store)
    orchestrator._verify_loop(post, _artifact(sources), orchestrator._voice(post))

    hint = "\n".join(writer.calls[0]["issues"])
    start = hint.index('src_long: "') + len('src_long: "')
    end = hint.index('"', start)
    excerpt = hint[start:end]
    assert len(excerpt) <= 240
    assert excerpt in long_text
    assert "42 percent" in excerpt
    assert "coastal" in excerpt.lower()
