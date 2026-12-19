"""Independent extraction + claim review-and-revise as a pipeline stage.

The stage is transport-injected like extraction and claim review themselves:
the caller supplies the exact checker pin and bounded extraction/review
transports. Nothing here calls a network or a model directly.

One round extracts and reviews the whole current draft. When the review passes,
the outcome is ``reviewed``. When it finds an unresolved or contradicted
assertion, an omitted required point, or a required point whose attribution is
missing, the flagged sentences are sent back to the writer as one correction
issue per exact sentence (deduplicated across identical surface paths). Fresh
extraction and review then run on the whole revised draft. After the configured
correction rounds a still-failing draft is held as ``needs_reporting`` with the
remaining issues. An envelope/protocol/transport failure is ``failed`` and is
never sent to the writer as a correction.

Facts come first. Only a draft the review finds complete on facts is corrected
for style, and it gets at most one style-only round; that round is told to
change no factual content or attribution. Being under the length target is a
warning, never a correction request.

Every facts-complete revision is ranked (fewest style warnings, then supported
assertions, then present points, then the earlier round) and remembered. A
correction whose fresh review regresses against the revision it was issued
from, or fails structurally, is discarded together with its result and the
stage resumes from the best facts-complete revision while rounds remain. The
run therefore never ends worse than its best verified revision: a facts-complete
revision makes the outcome ``reviewed`` with its residual style warnings, and
every discarded attempt is recorded with its reason.

Every round records the exact provider request/response digests, usage,
finish reason and verdict counts; no raw model output or passage text is put
into those records.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Callable, Mapping, Sequence

from ..models import Artifact, Source
from ..quality_surfaces import inventory_artifact
from . import claim_review
from . import extraction as _extraction
from . import quality_report

ALLOWED_FIXES = (
    "correct to evidence",
    "add attribution",
    "narrow to source",
    "delete",
)
_OUTCOME_REVIEWED = "reviewed"
_OUTCOME_NEEDS_REPORTING = "needs_reporting"
_OUTCOME_FAILED = "failed"
_OUTCOME_DISCARDED = "discarded"
_OUTCOME_CORRECTED = "corrected"


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(
        _canonical_json(value).encode("utf-8")
    ).hexdigest()


def _response_digest(envelope: Any) -> str:
    if isinstance(envelope, Mapping) and isinstance(envelope.get("raw"), str):
        return "sha256:" + hashlib.sha256(
            envelope["raw"].encode("utf-8")
        ).hexdigest()
    return _digest(envelope)


def _transport_metrics(transport: Any, envelope: Any) -> tuple[Any, str | None]:
    response = None
    for attr in ("last_model_response", "last_response", "response"):
        candidate = getattr(transport, attr, None)
        if isinstance(candidate, Mapping):
            response = candidate
            break
    usage = None
    for attr in ("last_usage", "usage"):
        candidate = getattr(transport, attr, None)
        if isinstance(candidate, Mapping):
            usage = copy.deepcopy(candidate)
            break
    if usage is None and response is not None and isinstance(response.get("usage"), Mapping):
        usage = copy.deepcopy(response["usage"])
    finish: Any = None
    for attr in ("last_finish_reason", "finish_reason"):
        candidate = getattr(transport, attr, None)
        if isinstance(candidate, str) and candidate:
            finish = candidate
            break
    if finish is None and response is not None:
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            candidate = choices[0].get("finish_reason")
            if isinstance(candidate, str) and candidate:
                finish = candidate
    if finish is None and isinstance(envelope, Mapping):
        routing = envelope.get("routing")
        if isinstance(routing, Mapping) and isinstance(routing.get("finish"), str):
            finish = routing.get("finish")
    return usage, finish


def _call_record(
    stage: str,
    request: dict[str, Any],
    transport: Any,
    envelope: Any,
) -> dict[str, Any]:
    usage, finish = _transport_metrics(transport, envelope)
    return {
        "stage": stage,
        "request_digest": _digest(request),
        "response_digest": _response_digest(envelope),
        "usage": usage,
        "finish_reason": finish,
    }


def _failed_call_record(stage: str, request: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": stage,
        "request_digest": _digest(request),
        "response_digest": None,
        "usage": None,
        "finish_reason": None,
    }


def writer_call_record(
    writer: Any,
    *,
    issues: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Digest/usage/finish record of one correction writer call."""
    request = getattr(writer, "last_request", None)
    response = getattr(writer, "last_response", None)
    usage, finish = _transport_metrics(writer, None)
    if response is None:
        for attr in ("last_model_response", "response"):
            candidate = getattr(writer, attr, None)
            if isinstance(candidate, Mapping):
                response = candidate
                usage, finish = _transport_metrics(writer, None)
                break
    return {
        "stage": "correction",
        "request_digest": _digest(request) if isinstance(request, Mapping) else None,
        "response_digest": (
            _digest(response) if isinstance(response, Mapping) else None
        ),
        "usage": usage,
        "finish_reason": finish,
        "issue_count": len(issues),
        "model": getattr(writer, "last_model", None),
    }


def _verdict_counts(report: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    verdicts = report.get("verdicts") if isinstance(report, Mapping) else {}
    assertions = list(verdicts.get("assertions") or [])
    points = list(verdicts.get("required_points") or [])
    return {
        "assertions": {
            verdict: sum(1 for item in assertions if item.get("verdict") == verdict)
            for verdict in ("supported", "contradicted", "unresolved")
        },
        "required_points": {
            verdict: sum(1 for item in points if item.get("verdict") == verdict)
            for verdict in ("present", "omitted")
        },
    }


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(0, min(start, len(text)))
    right = max(left, min(end, len(text)))
    while left > 0 and text[left - 1] not in ".!?\n":
        left -= 1
    if right > 0 and text[right - 1] in ".!?":
        return text[left:right].strip()
    while right < len(text) and text[right] not in ".!?\n":
        right += 1
    if right < len(text) and text[right] in ".!?":
        right += 1
    return text[left:right].strip()


def _unique(values: Sequence[Any]) -> list[Any]:
    seen: set[Any] = set()
    result: list[Any] = []
    for value in values:
        key = (
            tuple(sorted(value.items()))
            if isinstance(value, Mapping)
            else value
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


# -- deterministic prose lint ------------------------------------------------
#
# These checks are style, not fact. They run on every draft, they go back to the
# writer with the fact issues in the same correction, and they never decide
# whether a facts-complete draft is reviewed: residual lint is recorded as
# ``style_warnings`` and the review passes.

_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)
_NAME_RE = re.compile(r"[^\W_]+(?:['\u2019.-][^\W_]+)*", re.UNICODE)
_SENTENCE_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\u00c1\u00c9\u00cd\u00d3\u00da\u00d1\u00dc0-9\"\u201c'(\[\u00bf\u00a1])"
)
_PHRASE_MIN_WORDS = 4
_PHRASE_MAX_WORDS = 8
_PHRASE_MIN_REPEATS = 3
_PHRASE_MAX_ISSUES = 5
_PUBLISHER_OPENINGS_MAX = 2
_PARAGRAPH_MAX_WORDS = 170
_NAME_LIST_MAX = 8
_NAME_LIST_MAX_ISSUES = 5

_NAME_STOPWORDS = frozenset(
    """
    the a an and or but if when while as at by for from in into of on onto
    over under to with within without after before between during since
    until about above across against along among around behind below beneath
    beside beyond despite except inside near off out outside past per through
    toward towards upon via
    it its they them their theirs he him his she her hers we us our ours
    i me my mine you your yours this that these those there here who whom
    whose which what where why how
    is are was were be been being am do does did done has have had having
    can could may might must shall should will would
    not no nor so yet still also however meanwhile according report reports
    reported reports says said say stating noted noting added adding
    one two three four five six seven eight nine ten
    january february march april may june july august september october
    november december monday tuesday wednesday thursday friday saturday sunday
    mr mrs ms miss dr prof president governor mayor
    """.split()
)


def _word_tokens(text: str) -> list[str]:
    return [token.casefold() for token in _WORD_RE.findall(text or "")]


def _paragraphs(body: str) -> list[str]:
    blocks = re.split(r"\n[ \t]*\n", body or "")
    result: list[str] = []
    for block in blocks:
        text = block.strip()
        if not text or text.startswith("#"):
            continue
        result.append(text)
    return result


def _sentences_of(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_RE.split(text or "") if part.strip()]


def _body_sentences(body: str) -> list[str]:
    sentences: list[str] = []
    for paragraph in _paragraphs(body):
        sentences.extend(_sentences_of(paragraph))
    return sentences


def _normalized_name(value: Any) -> str:
    text = re.sub(r"[^\w\s'\u2019.-]", " ", str(value or "").casefold())
    return " ".join(text.split())


def _finding_origins(findings: Sequence[Any]) -> set[str]:
    origins: set[str] = set()
    for item in findings or ():
        if isinstance(item, Mapping):
            attribution = item.get("attribution") or ""
            support = item.get("support") or ()
        else:
            attribution = getattr(item, "attribution", "") or ""
            support = getattr(item, "support", ()) or ()
        key = _normalized_name(attribution)
        if key:
            origins.add(key)
        for row in support:
            origin = (
                row.get("origin")
                if isinstance(row, Mapping)
                else getattr(row, "origin", "")
            )
            key = _normalized_name(origin)
            if key:
                origins.add(key)
    return origins


def _prose_issue(
    kind: str,
    *,
    sentence: str,
    reason: str,
    allowed_fixes: Sequence[str],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "id": kind,
        "ids": [kind],
        "sentence": sentence,
        "path": "/body_markdown",
        "paths": ["/body_markdown"],
        "reason": reason,
        "reasons": [reason],
        "cited_passage_literal": "",
        "cited_passage_literals": [],
        "citations": [],
        "allowed_fixes": list(allowed_fixes),
        "style": True,
    }


def _repeated_phrase_issues(body: str) -> list[dict[str, Any]]:
    tokens = _word_tokens(body)
    if len(tokens) < _PHRASE_MIN_WORDS:
        return []
    counts: dict[tuple[str, ...], int] = {}
    for length in range(_PHRASE_MIN_WORDS, _PHRASE_MAX_WORDS + 1):
        for start in range(len(tokens) - length + 1):
            gram = tuple(tokens[start : start + length])
            counts[gram] = counts.get(gram, 0) + 1
    repeated = {
        gram: count for gram, count in counts.items() if count >= _PHRASE_MIN_REPEATS
    }
    if not repeated:
        return []

    def contained(shorter: tuple[str, ...], longer: tuple[str, ...]) -> bool:
        span = len(shorter)
        return any(
            longer[start : start + span] == shorter
            for start in range(len(longer) - span + 1)
        )

    maximal = [
        gram
        for gram in repeated
        if not any(
            len(other) > len(gram) and contained(gram, other) for other in repeated
        )
    ]
    sentences = _body_sentences(body)
    sentence_tokens = [(sentence, _word_tokens(sentence)) for sentence in sentences]
    issues: list[dict[str, Any]] = []
    for gram in sorted(maximal, key=lambda item: (-repeated[item], -len(item), item))[
        :_PHRASE_MAX_ISSUES
    ]:
        sentence = ""
        for text, toks in sentence_tokens:
            width = len(gram)
            if any(
                tuple(toks[start : start + width]) == gram
                for start in range(max(0, len(toks) - width + 1))
            ):
                sentence = text
                break
        phrase = " ".join(gram)
        issues.append(
            _prose_issue(
                "prose_repeated_phrase",
                sentence=sentence,
                reason=(
                    f'the phrase "{phrase}" appears {repeated[gram]} times; '
                    "say it once and vary the wording elsewhere"
                ),
                allowed_fixes=("vary the wording", "delete the repetition"),
            )
        )
    return issues


def _publisher_opening_issues(
    body: str,
    *,
    sources: Sequence[Source],
    findings: Sequence[Any],
) -> list[dict[str, Any]]:
    origins = _finding_origins(findings)
    publishers: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for source in sources or ():
        publisher = " ".join(str(getattr(source, "publisher", "") or "").split())
        key = _normalized_name(publisher)
        if not publisher or not key or key in seen or key in origins:
            continue
        tokens = _word_tokens(publisher)
        if not tokens:
            continue
        seen.add(key)
        publishers.append((publisher, tokens))
    if not publishers:
        return []
    flagged: list[tuple[str, str]] = []
    for sentence in _body_sentences(body):
        tokens = _word_tokens(sentence)
        for publisher, publisher_tokens in publishers:
            width = len(publisher_tokens)
            if tokens[:width] == publisher_tokens:
                flagged.append((publisher, sentence))
                break
    if len(flagged) <= _PUBLISHER_OPENINGS_MAX:
        return []
    names: list[str] = []
    for publisher, _sentence in flagged:
        if publisher not in names:
            names.append(publisher)
    return [
        _prose_issue(
            "prose_publisher_opening",
            sentence=flagged[0][1],
            reason=(
                f"{len(flagged)} sentences open with a publisher name "
                f"({', '.join(names)}); name the party the fact comes from "
                "instead of the publisher reporting it"
            ),
            allowed_fixes=("name the origin of the fact", "attribute to the party that said it"),
        )
    ]


def _long_paragraph_issues(body: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for paragraph in _paragraphs(body):
        words = len(_word_tokens(paragraph))
        if words <= _PARAGRAPH_MAX_WORDS:
            continue
        sentences = _sentences_of(paragraph)
        lead = sentences[0] if sentences else paragraph
        if len(lead) > 240:
            lead = lead[:240].rstrip() + "\u2026"
        issues.append(
            _prose_issue(
                "prose_long_paragraph",
                sentence=lead,
                reason=(
                    f"paragraph is {words} words; split it and cut the least "
                    f"decision-relevant detail (limit {_PARAGRAPH_MAX_WORDS})"
                ),
                allowed_fixes=("split the paragraph", "cut the least decision-relevant detail"),
            )
        )
    return issues


_NAME_GAP_SPLIT = re.compile(r"[-,;:.!?()\[\]\"\u201c\u201d\u2014\u2013]")


def _is_name_token(sentence: str, match: "re.Match[str]") -> bool:
    token = match.group(0)
    return (
        match.start() > 0
        and token[:1].isupper()
        and token.casefold() not in _NAME_STOPWORDS
        and any(char.isalpha() for char in token)
    )


def _name_snippet(sentence: str, segment: list["re.Match[str]"]) -> str:
    """The readable part of one name-bearing run, from its first name token."""
    first = next(
        (index for index, match in enumerate(segment) if _is_name_token(sentence, match)),
        None,
    )
    if first is None:
        return ""
    shown = segment[first : first + 4]
    return " ".join(match.group(0) for match in shown)


def _name_list_issues(body: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for sentence in _body_sentences(body):
        matches = list(_NAME_RE.finditer(sentence))
        names = [match.group(0) for match in matches if _is_name_token(sentence, match)]
        if len(names) <= _NAME_LIST_MAX:
            continue
        segments: list[list["re.Match[str]"]] = []
        previous_end = 0
        for match in matches:
            gap = sentence[previous_end : match.start()]
            if segments and _NAME_GAP_SPLIT.search(gap):
                segments.append([])
            elif not segments:
                segments.append([])
            segments[-1].append(match)
            previous_end = match.end()
        shown_names: list[str] = []
        for segment in segments:
            snippet = _name_snippet(sentence, segment)
            if snippet:
                shown_names.append(snippet)
            if len(shown_names) >= 3:
                break
        shown = ", ".join(shown_names)
        issues.append(
            _prose_issue(
                "prose_name_list",
                sentence=sentence,
                reason=(
                    f"sentence lists {len(names)} proper names ({shown}, and more); "
                    "compress the list to a count plus the two or three names that matter"
                ),
                allowed_fixes=("compress to a count plus the names that matter",),
            )
        )
        if len(issues) >= _NAME_LIST_MAX_ISSUES:
            break
    return issues


def prose_lint_issues(
    artifact: Artifact,
    *,
    sources: Sequence[Source] = (),
    findings: Sequence[Any] = (),
) -> list[dict[str, Any]]:
    """Deterministic style issues for one draft; nothing here inspects a source."""
    body = artifact.body_markdown or ""
    issues: list[dict[str, Any]] = []
    issues.extend(_repeated_phrase_issues(body))
    issues.extend(
        _publisher_opening_issues(body, sources=sources, findings=findings)
    )
    issues.extend(_long_paragraph_issues(body))
    issues.extend(_name_list_issues(body))
    return issues


def _length_issues(
    artifact: Artifact,
    *,
    target_words: int | None,
    required_points: Sequence[Mapping[str, Any]],
    thesis: str = "",
) -> list[dict[str, Any]]:
    if target_words is None or type(target_words) is not int or target_words <= 0:
        return []
    words = int(artifact.word_count())
    low = target_words * 0.85
    high = target_words * 1.15
    if low <= words <= high:
        return []
    kind = "length_over" if words > high else "length_under"
    reason = (
        f"draft is {words} words against a target of {target_words} words "
        f"(15% tolerance)"
    )
    return [
        {
            "kind": kind,
            "id": kind,
            "ids": [kind],
            "sentence": "",
            "path": None,
            "paths": [],
            "reason": reason,
            "reasons": [reason],
            "word_count": words,
            "target_words": target_words,
            "tolerance": 0.15,
            "thesis": thesis,
            "required_points": [
                str(point.get("description") or point.get("id") or "")
                for point in required_points
            ],
            "cited_passage_literal": "",
            "cited_passage_literals": [],
            "citations": [],
            "allowed_fixes": ["rewrite to target length"],
        }
    ]


_STYLE_ONLY_INSTRUCTION = (
    "do not remove, add or alter any factual content or attribution; "
    "only rephrase, merge, split or cut repetition"
)


def _blocker_codes(value: Any) -> set[str]:
    """Blocker codes from a report, a blocker list or a single blocker."""
    if isinstance(value, str):
        return {value}
    blockers = value.get("blockers") if isinstance(value, Mapping) else value
    codes: set[str] = set()
    if isinstance(blockers, list):
        for item in blockers:
            if isinstance(item, str):
                codes.add(item)
            elif isinstance(item, Mapping) and isinstance(item.get("code"), str):
                codes.add(item["code"])
    return codes


def _best_key(
    style_warnings: Sequence[Mapping[str, Any]],
    counts: Mapping[str, Any],
    round_index: int,
) -> tuple[int, int, int, int]:
    assertions = counts.get("assertions") or {}
    points = counts.get("required_points") or {}
    return (
        len(style_warnings),
        -int(assertions.get("supported", 0)),
        -int(points.get("present", 0)),
        round_index,
    )


def _style_only_copy(issues: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    marked: list[dict[str, Any]] = []
    for issue in issues:
        copy_issue = copy.deepcopy(dict(issue))
        copy_issue["style_only"] = True
        marked.append(copy_issue)
    return marked


class ReviewStage:
    """One configured independent review-and-revise stage."""

    def __init__(
        self,
        *,
        pin: Mapping[str, Any],
        required_points: Sequence[Mapping[str, Any]],
        extraction_transport: Callable[[dict[str, Any]], dict[str, Any]],
        review_transport: Callable[[dict[str, Any]], dict[str, Any]],
        target_words: int | None = None,
    ) -> None:
        try:
            self.pin = _extraction._validate_pin(copy.deepcopy(dict(pin)))
        except _extraction.ExtractionError:
            raise
        self.required_points = claim_review._validate_required_points(
            copy.deepcopy(list(required_points))
        )
        if target_words is not None and (
            type(target_words) is not int or target_words <= 0
        ):
            raise claim_review.ClaimReviewError(
                "invalid_target_words", "target_words must be a positive integer"
            )
        self.target_words = target_words
        if not callable(extraction_transport):
            raise claim_review.ClaimReviewError(
                "invalid_transport", "extraction transport must be callable"
            )
        if not callable(review_transport):
            raise claim_review.ClaimReviewError(
                "invalid_transport", "review transport must be callable"
            )
        self.extraction_transport = extraction_transport
        self.review_transport = review_transport

    def evaluate_round(
        self,
        artifact: Artifact,
        sources: Sequence[Source],
        bindings: quality_report.QualityBindings,
        *,
        required_points: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        calls: dict[str, list[dict[str, Any]]] = {"extraction": [], "review": []}
        effective_points = (
            self.required_points
            if required_points is None
            else claim_review._validate_required_points(
                copy.deepcopy(list(required_points))
            )
        )

        def wrap(
            stage: str,
            inner: Callable[[dict[str, Any]], dict[str, Any]],
        ) -> Callable[[dict[str, Any]], dict[str, Any]]:
            def transport(request: dict[str, Any]) -> dict[str, Any]:
                snapshot = copy.deepcopy(request)
                try:
                    envelope = inner(request)
                except Exception:
                    calls[stage].append(_failed_call_record(stage, snapshot))
                    raise
                calls[stage].append(_call_record(stage, snapshot, inner, envelope))
                return envelope

            return transport

        def evaluate() -> dict[str, Any]:
            return quality_report.evaluate_quality_report(
                artifact,
                list(sources),
                bindings=bindings,
                required_points=effective_points,
                pin=self.pin,
                extraction_transport=wrap("extraction", self.extraction_transport),
                review_transport=wrap("review", self.review_transport),
            )

        evaluated = evaluate()
        extraction_attempts = calls["extraction"]
        if (
            evaluated["report"].get("status") == quality_report.STATUS_FAILED
            and "unchecked_span"
            in _blocker_codes(evaluated["report"].get("blockers"))
            and len(extraction_attempts) == 1
            and extraction_attempts[0].get("response_digest") is None
        ):
            # A single span the extractor could not place is not a verdict on
            # the draft: retry this round's extraction once before failing it.
            evaluated = evaluate()
        report = evaluated["report"]
        review_result = evaluated["review_result"]
        review_request = evaluated["review_request"]
        expected_hash = quality_report.canonical_report_hash(copy.deepcopy(report))
        captured_digest = (
            review_request.get("digest")
            if isinstance(review_request, Mapping)
            and isinstance(review_request.get("digest"), str)
            else None
        )
        validation = quality_report.validate_quality_report(
            copy.deepcopy(report),
            copy.deepcopy(artifact),
            [copy.deepcopy(source) for source in sources],
            bindings=bindings,
            required_points=effective_points,
            pin=self.pin,
            expected_report_hash=expected_hash,
            review_input_digest=(
                captured_digest if report.get("status") != quality_report.STATUS_FAILED else None
            ),
        )
        return {
            "report": report,
            "review_result": review_result,
            "review_request": review_request,
            "report_validation": validation,
            "extraction_calls": calls["extraction"],
            "review_calls": calls["review"],
        }

    def issues_from_round(
        self,
        *,
        artifact: Artifact,
        report: Mapping[str, Any],
        review_result: Any,
        review_request: Any,
        required_points: Sequence[Mapping[str, Any]] | None = None,
        target_words: int | None = None,
        thesis: str = "",
        include_length: bool = True,
    ) -> list[dict[str, Any]]:
        if not isinstance(review_result, Mapping) or not isinstance(
            review_request, Mapping
        ):
            return []
        effective_points = (
            self.required_points
            if required_points is None
            else claim_review._validate_required_points(
                copy.deepcopy(list(required_points))
            )
        )
        raw_assertions = {
            item["id"]: item
            for item in review_result.get("assertion_reviews", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        }
        request_assertions = {
            item["id"]: item
            for item in review_request.get("assertions", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        }
        try:
            surface_texts = {
                surface["path"]: _extraction._surface_text(surface)
                for surface in inventory_artifact(artifact)["surfaces"]
            }
        except Exception:
            surface_texts = {}

        issues: list[dict[str, Any]] = []
        assertion_groups: dict[str, dict[str, Any]] = {}
        verdicts = report.get("verdicts") if isinstance(report, Mapping) else {}
        for entry in verdicts.get("assertions") or []:
            if entry.get("verdict") == "supported":
                continue
            raw = raw_assertions.get(entry.get("id"), {})
            request_item = request_assertions.get(entry.get("id"), {})
            surface_text = surface_texts.get(entry.get("path"), "")
            anchor = str(raw.get("text") or request_item.get("text") or "")
            sentence = ""
            if surface_text and anchor:
                span_start = max(0, min(int(entry.get("start", 0)), len(surface_text)))
                span_end = max(
                    span_start,
                    min(int(entry.get("end", len(surface_text))), len(surface_text)),
                )
                segment = surface_text[span_start:span_end]
                position = segment.find(anchor)
                if position >= 0:
                    anchor_start = span_start + position
                    sentence = _sentence_around(
                        surface_text,
                        anchor_start,
                        anchor_start + len(anchor),
                    )
            if not sentence and anchor:
                sentence = anchor
            if not sentence and surface_text:
                sentence = _sentence_around(
                    surface_text,
                    int(entry.get("start", 0)),
                    int(entry.get("end", 0)),
                )
            sentence = str(sentence)
            reason = str(raw.get("reason") or entry.get("reason") or "")
            literals = [
                str(citation.get("literal"))
                for citation in raw.get("citations", [])
                if isinstance(citation, Mapping)
                and isinstance(citation.get("literal"), str)
            ]
            citations = [
                {
                    "source_id": citation.get("source_id"),
                    "passage_id": citation.get("passage_id"),
                    "literal": citation.get("literal"),
                }
                for citation in raw.get("citations", [])
                if isinstance(citation, Mapping)
            ]
            kind = (
                "assertion_unresolved"
                if entry.get("verdict") == "unresolved"
                else "assertion_contradicted"
            )
            group = assertion_groups.get(sentence)
            if group is None:
                group = {
                    "kind": kind,
                    "id": entry.get("id"),
                    "ids": [],
                    "sentence": sentence,
                    "path": entry.get("path"),
                    "paths": [],
                    "reason": reason,
                    "reasons": [],
                    "cited_passage_literal": literals[0] if literals else "",
                    "cited_passage_literals": [],
                    "citations": [],
                    "allowed_fixes": list(ALLOWED_FIXES),
                }
                assertion_groups[sentence] = group
                issues.append(group)
            if entry.get("id") not in group["ids"]:
                group["ids"].append(entry.get("id"))
            if entry.get("path") and entry.get("path") not in group["paths"]:
                group["paths"].append(entry.get("path"))
            if reason and reason not in group["reasons"]:
                group["reasons"].append(reason)
            for literal in literals:
                if literal not in group["cited_passage_literals"]:
                    group["cited_passage_literals"].append(literal)
            group["citations"] = _unique(group["citations"] + citations)
            if not group["cited_passage_literal"] and literals:
                group["cited_passage_literal"] = literals[0]

        raw_points = {
            item["id"]: item
            for item in review_result.get("required_point_reviews", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        }
        points_by_id = {item["id"]: item for item in effective_points}
        for entry in verdicts.get("required_points") or []:
            if entry.get("verdict") != "omitted":
                continue
            raw = raw_points.get(entry.get("id"), {})
            point = points_by_id.get(entry.get("id"), {})
            description = str(point.get("description") or entry.get("id") or "")
            sentence = description
            copy_spans = raw.get("copy_spans") or []
            if isinstance(copy_spans, list):
                for span in copy_spans:
                    if not isinstance(span, Mapping):
                        continue
                    text = surface_texts.get(span.get("path"), "")
                    candidate = _sentence_around(
                        text,
                        int(span.get("start", 0)),
                        int(span.get("end", 0)),
                    )
                    if candidate:
                        sentence = candidate
                        break
            literals = [
                str(citation.get("literal"))
                for citation in raw.get("citations", [])
                if isinstance(citation, Mapping)
                and isinstance(citation.get("literal"), str)
            ]
            attribution_missing = raw.get("attribution_missing") is True
            issues.append(
                {
                    "kind": (
                        "missing_attribution"
                        if attribution_missing
                        else "required_point_missing"
                    ),
                    "id": entry.get("id"),
                    "ids": [entry.get("id")],
                    "required_point_id": entry.get("id"),
                    "required_point_description": description,
                    "sentence": sentence,
                    "path": entry.get("paths", [None])[0] if entry.get("paths") else None,
                    "paths": list(entry.get("paths") or []),
                    "reason": str(raw.get("reason") or entry.get("reason") or ""),
                    "reasons": [str(raw.get("reason") or entry.get("reason") or "")],
                    "cited_passage_literal": literals[0] if literals else "",
                    "cited_passage_literals": _unique(literals),
                    "citations": [
                        {
                            "source_id": citation.get("source_id"),
                            "passage_id": citation.get("passage_id"),
                            "literal": citation.get("literal"),
                        }
                        for citation in raw.get("citations", [])
                        if isinstance(citation, Mapping)
                    ],
                    "attribution_required": point.get("attribution_required") is True,
                    "allowed_fixes": list(ALLOWED_FIXES),
                }
            )
        if include_length:
            issues.extend(
                _length_issues(
                    artifact,
                    target_words=target_words,
                    required_points=effective_points,
                    thesis=thesis,
                )
            )
        return issues

    @staticmethod
    def format_issue(issue: Mapping[str, Any]) -> str:
        lines: list[str] = []
        kind = issue.get("kind")
        if kind in {"length_over", "length_under"}:
            target = issue.get("target_words")
            words = issue.get("word_count")
            thesis = str(issue.get("thesis") or "").strip()
            required = [
                str(item)
                for item in (issue.get("required_points") or [])
                if str(item).strip()
            ]
            if kind == "length_over":
                instruction = (
                    f"Length correction: the draft is {words} words against a "
                    f"target of {target} words (15% tolerance). "
                    f"Write cut to {target} words: keep the thesis and every "
                    "required point, compress lists into compact references, "
                    "and drop the least decision-relevant detail. Do not add "
                    "new facts."
                )
            else:
                instruction = (
                    f"Length correction: the draft is {words} words against a "
                    f"target of {target} words (15% tolerance). "
                    f"Write to about {target} words: keep the thesis and every "
                    "required point, develop decision-relevant specifics "
                    "already in the reporting, and do not add unsupported "
                    "facts or padding."
                )
            lines.append(instruction)
            if thesis:
                lines.append("Plan thesis: " + thesis)
            if required:
                lines.append("Required points to keep: " + " | ".join(required))
            lines.append(
                f"Reviewer reason: {issue.get('reason') or ''}"
            )
            if issue.get("style_only") is True:
                lines.append(_STYLE_ONLY_INSTRUCTION)
            return "\n".join(lines)
        if kind in {
            "prose_repeated_phrase",
            "prose_publisher_opening",
            "prose_long_paragraph",
            "prose_name_list",
        }:
            lines.append("Style correction: " + str(issue.get("reason") or ""))
            if issue.get("sentence"):
                lines.append("Flagged sentence: " + str(issue["sentence"]))
            lines.append(
                "Allowed fixes: "
                + ", ".join(str(item) for item in (issue.get("allowed_fixes") or []))
            )
            if issue.get("style_only") is True:
                lines.append(_STYLE_ONLY_INSTRUCTION)
            return "\n".join(lines)
        if kind in {"required_point_missing", "missing_attribution"}:
            lines.append(
                "Missing required point: "
                + str(issue.get("required_point_description") or issue.get("id") or "")
            )
            if issue.get("sentence"):
                lines.append("Flagged sentence: " + str(issue["sentence"]))
        else:
            lines.append("Flagged sentence: " + str(issue.get("sentence") or ""))
        lines.append("Reviewer reason: " + str(issue.get("reason") or ""))
        literals = issue.get("cited_passage_literals") or []
        if literals:
            lines.append("Cited passage literal: " + " | ".join(str(item) for item in literals))
        else:
            lines.append("Cited passage literal: (none)")
        lines.append(
            "Allowed fixes: " + ", ".join(str(item) for item in ALLOWED_FIXES)
        )
        if issue.get("style_only") is True:
            lines.append(_STYLE_ONLY_INSTRUCTION)
        return "\n".join(lines)

    def run(
        self,
        *,
        artifact: Artifact,
        sources: Sequence[Source],
        bindings_factory: Callable[[Artifact], quality_report.QualityBindings],
        max_rounds: int,
        write_correction: Callable[
            [Artifact, list[dict[str, Any]]],
            tuple[Artifact, dict[str, Any]] | Artifact,
        ],
        required_points: Sequence[Mapping[str, Any]] | None = None,
        target_words: int | None = None,
        thesis: str = "",
        findings: Sequence[Any] = (),
    ) -> dict[str, Any]:
        rounds_limit = max(0, int(max_rounds))
        effective_points = (
            self.required_points
            if required_points is None
            else claim_review._validate_required_points(
                copy.deepcopy(list(required_points))
            )
        )
        effective_target = self.target_words if target_words is None else target_words
        if effective_target is not None and (
            type(effective_target) is not int or effective_target <= 0
        ):
            raise claim_review.ClaimReviewError(
                "invalid_target_words", "target_words must be a positive integer"
            )
        current = artifact
        rounds: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        pending: dict[str, Any] | None = None
        retry_used = False
        style_round_used = False
        final_report: dict[str, Any] | None = None
        final_validation: dict[str, Any] | None = None
        final_review: Any = None
        final_request: Any = None
        final_issues: list[dict[str, Any]] = []
        final_style: list[dict[str, Any]] = []

        def correction_record_default(count: int) -> dict[str, Any]:
            return {
                "stage": "correction",
                "request_digest": None,
                "response_digest": None,
                "usage": None,
                "finish_reason": None,
                "issue_count": count,
            }

        def correction_failure(exc: Exception, count: int) -> dict[str, Any]:
            record = correction_record_default(count)
            record["error"] = "correction_failed"
            record["error_type"] = type(exc).__name__
            record["error_message"] = str(exc)
            return record

        def apply_correction(
            previous: Artifact, correction_issues: list[dict[str, Any]]
        ) -> tuple[Artifact, dict[str, Any]]:
            corrected = write_correction(previous, correction_issues)
            if isinstance(corrected, tuple):
                return corrected
            return corrected, correction_record_default(len(correction_issues))

        def reviewed_from_best() -> dict[str, Any]:
            selected = best or {}
            return {
                "status": _OUTCOME_REVIEWED,
                "artifact": selected.get("artifact", current),
                "report": selected.get("report"),
                "report_validation": selected.get("report_validation"),
                "rounds": rounds,
                "issues": [],
                "style_warnings": list(selected.get("warnings") or []),
                "review_result": selected.get("review_result"),
                "review_request": selected.get("review_request"),
            }

        def retry_discarded_correction(round_record: dict[str, Any]) -> bool:
            nonlocal current, retry_used
            if best is None or pending is None or retry_used:
                return False
            if round_record["round"] >= rounds_limit:
                return False
            retry_issues = [copy.deepcopy(issue) for issue in pending["issues"]]
            try:
                next_artifact, record = apply_correction(
                    best["artifact"], retry_issues
                )
            except Exception as exc:
                retry_used = True
                round_record["correction"] = correction_failure(
                    exc, len(retry_issues)
                )
                return False
            retry_used = True
            round_record["retry"] = True
            round_record["correction"] = record
            current = next_artifact
            return True

        for round_index in range(rounds_limit + 1):
            evaluated = self.evaluate_round(
                current,
                sources,
                bindings_factory(current),
                required_points=effective_points,
            )
            report = evaluated["report"]
            validation = evaluated["report_validation"]
            review_result = evaluated["review_result"]
            review_request = evaluated["review_request"]
            counts = _verdict_counts(report)
            calls = evaluated["extraction_calls"]
            rev_calls = evaluated["review_calls"]
            extraction_call = calls[0] if len(calls) == 1 else (calls or None)
            review_call = rev_calls[0] if len(rev_calls) == 1 else (rev_calls or None)
            round_record: dict[str, Any] = {
                "round": round_index,
                "status": report.get("status"),
                "verdict_counts": counts,
                "blockers": list(report.get("blockers") or []),
                "extraction": extraction_call,
                "review": review_call,
            }
            final_report, final_validation = report, validation
            final_review, final_request = review_result, review_request

            if (
                report.get("status") == quality_report.STATUS_FAILED
                or validation.get("valid") is not True
            ):
                if best is None:
                    round_record["outcome"] = _OUTCOME_FAILED
                    rounds.append(round_record)
                    return {
                        "status": _OUTCOME_FAILED,
                        "artifact": current,
                        "report": report,
                        "report_validation": validation,
                        "rounds": rounds,
                        "issues": [],
                        "style_warnings": [],
                        "review_result": review_result,
                        "review_request": review_request,
                    }
                round_record["outcome"] = _OUTCOME_DISCARDED
                round_record["discarded_reason"] = "review_failed"
                rounds.append(round_record)
                if retry_discarded_correction(round_record):
                    continue
                return reviewed_from_best()

            fact_issues = self.issues_from_round(
                artifact=current,
                report=report,
                review_result=review_result,
                review_request=review_request,
                required_points=effective_points,
                target_words=effective_target,
                thesis=thesis,
                include_length=False,
            )
            length_issues = _length_issues(
                current,
                target_words=effective_target,
                required_points=effective_points,
                thesis=thesis,
            )
            style_issues = prose_lint_issues(
                current,
                sources=sources,
                findings=findings,
            )
            issues = list(fact_issues) + list(length_issues)
            facts_complete = (
                report.get("status") == quality_report.STATUS_FACTS_COMPLETE
            )
            final_issues = issues
            final_style = style_issues
            round_record["issue_count"] = len(issues)
            round_record["style_warning_count"] = len(style_issues)

            if facts_complete:
                warnings = list(style_issues) + [
                    issue
                    for issue in length_issues
                    if issue.get("kind") == "length_under"
                ]
                triggering = list(style_issues) + [
                    issue
                    for issue in length_issues
                    if issue.get("kind") == "length_over"
                ]
                candidate_key = _best_key(warnings, counts, round_index)
                is_better = best is None or candidate_key < best["key"]
                if is_better:
                    best = {
                        "artifact": current,
                        "report": report,
                        "report_validation": validation,
                        "review_result": review_result,
                        "review_request": review_request,
                        "warnings": warnings,
                        "counts": counts,
                        "key": candidate_key,
                        "round": round_index,
                    }
                if not triggering or not is_better:
                    if not is_better:
                        round_record["outcome"] = _OUTCOME_DISCARDED
                        round_record["discarded_reason"] = "review_regression"
                        rounds.append(round_record)
                        return reviewed_from_best()
                    round_record["outcome"] = _OUTCOME_REVIEWED
                    round_record["style_warnings"] = len(warnings)
                    rounds.append(round_record)
                    return reviewed_from_best()
                if style_round_used or round_index >= rounds_limit:
                    round_record["outcome"] = _OUTCOME_REVIEWED
                    round_record["style_warnings"] = len(warnings)
                    rounds.append(round_record)
                    return reviewed_from_best()
                correction_issues = _style_only_copy(triggering)
                style_round_used = True
                try:
                    next_artifact, correction_record = apply_correction(
                        current, correction_issues
                    )
                except Exception as exc:
                    round_record["outcome"] = _OUTCOME_FAILED
                    round_record["correction"] = correction_failure(
                        exc, len(correction_issues)
                    )
                    rounds.append(round_record)
                    return {
                        "status": _OUTCOME_FAILED,
                        "artifact": current,
                        "report": report,
                        "report_validation": validation,
                        "rounds": rounds,
                        "issues": issues,
                        "style_warnings": style_issues,
                        "review_result": review_result,
                        "review_request": review_request,
                    }
                round_record["outcome"] = _OUTCOME_CORRECTED
                round_record["correction"] = correction_record
                round_record["style_warnings"] = len(warnings)
                rounds.append(round_record)
                pending = {"issues": correction_issues, "from_round": round_index}
                current = next_artifact
                continue

            if best is not None:
                round_record["outcome"] = _OUTCOME_DISCARDED
                round_record["discarded_reason"] = "review_regression"
                rounds.append(round_record)
                if retry_discarded_correction(round_record):
                    continue
                return reviewed_from_best()

            if not issues or round_index >= rounds_limit:
                round_record["outcome"] = _OUTCOME_NEEDS_REPORTING
                rounds.append(round_record)
                return {
                    "status": _OUTCOME_NEEDS_REPORTING,
                    "artifact": current,
                    "report": report,
                    "report_validation": validation,
                    "rounds": rounds,
                    "issues": issues,
                    "style_warnings": style_issues,
                    "review_result": review_result,
                    "review_request": review_request,
                }
            correction_issues = list(issues) + list(style_issues)
            try:
                next_artifact, correction_record = apply_correction(
                    current, correction_issues
                )
            except Exception as exc:
                round_record["outcome"] = _OUTCOME_FAILED
                round_record["correction"] = correction_failure(
                    exc, len(correction_issues)
                )
                rounds.append(round_record)
                return {
                    "status": _OUTCOME_FAILED,
                    "artifact": current,
                    "report": report,
                    "report_validation": validation,
                    "rounds": rounds,
                    "issues": issues,
                    "style_warnings": style_issues,
                    "review_result": review_result,
                    "review_request": review_request,
                }
            round_record["outcome"] = _OUTCOME_CORRECTED
            round_record["correction"] = correction_record
            rounds.append(round_record)
            current = next_artifact

        if best is not None:
            return reviewed_from_best()
        return {
            "status": _OUTCOME_NEEDS_REPORTING,
            "artifact": current,
            "report": final_report,
            "report_validation": final_validation,
            "rounds": rounds,
            "issues": final_issues,
            "style_warnings": final_style,
            "review_result": final_review,
            "review_request": final_request,
        }


__all__ = [
    "ALLOWED_FIXES",
    "ReviewStage",
    "prose_lint_issues",
    "writer_call_record",
]
