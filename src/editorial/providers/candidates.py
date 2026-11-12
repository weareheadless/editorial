"""Candidate feed: what the service could write about without being asked.

Local file today. A CrawlSEO-backed source implements the same method later;
this module deliberately contains no CrawlSEO client.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from ..models import Candidate


class CandidateSource(Protocol):
    name: str

    def candidates(self, tenant: str, limit: int = 20) -> list[Candidate]: ...


class FileCandidateSource:
    name = "file"

    def __init__(self, path: str):
        self.path = Path(path)

    def candidates(self, tenant: str, limit: int = 20) -> list[Candidate]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        rows = data.get("candidates") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            return []
        out = []
        for row in rows:
            if not isinstance(row, dict) or str(row.get("tenant") or "") != tenant:
                continue
            try:
                out.append(Candidate.model_validate(row))
            except ValueError:
                continue
        out.sort(key=lambda candidate: candidate.score, reverse=True)
        return out[:limit]


class NoCandidates:
    name = "none"

    def candidates(self, tenant: str, limit: int = 20) -> list[Candidate]:
        return []


def build_candidate_source(settings) -> CandidateSource:
    if settings.candidate_file:
        return FileCandidateSource(settings.candidate_file)
    return NoCandidates()
