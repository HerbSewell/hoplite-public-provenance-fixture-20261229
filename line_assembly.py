"""Lossless reconstruction of synthetic line-numbered display exports.

This module is deliberately in-memory only. It reconstructs displayed Unicode
text; it cannot establish the bytes, encoding, or newline form of a source file.
"""

from __future__ import annotations

import codecs
import hashlib
import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class ResultStatus(str, Enum):
    COMPLETE = "complete-display-export"
    HOLD = "hold"
    INVALID = "invalid"


@dataclass(frozen=True)
class FileIdentity:
    file_id: str | None
    version_id: str | None
    generation: str | None
    filename: str | None = None

    @property
    def is_known(self) -> bool:
        required = all(
            isinstance(value, str) and bool(value)
            for value in (self.file_id, self.version_id, self.generation)
        )
        return required and (self.filename is None or isinstance(self.filename, str))


@dataclass(frozen=True)
class NumberedRow:
    line_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    identity: FileIdentity | None
    declared_total_lines: int | None
    capture_id: str | None
    first_line: int | None = None
    rendered_lines: tuple[str, ...] | None = None
    numbered_rows: tuple[NumberedRow, ...] | None = None


@dataclass(frozen=True)
class DisplayPolicy:
    encoding: str | None
    newline: str | None
    terminal_newline: bool | None
    blank_line_marker: str | None = None
    blank_marker_policy_declared: bool = False


@dataclass(frozen=True)
class OriginalByteEvidence:
    status: str = "unavailable"
    encoding: str | None = None
    newline: str | None = None
    terminal_newline: bool | None = None
    provider_source_sha256_claim: str | None = None


@dataclass(frozen=True)
class DisplayDigestExpectation:
    algorithm: str
    hexdigest: str


@dataclass(frozen=True)
class LineProvenance:
    line_number: int
    capture_id: str
    occurrence: int
    text: str
    rendered_text: str


@dataclass(frozen=True)
class CaptureEvidence:
    capture_id: str | None
    occurrence: int
    identity: FileIdentity | None
    declared_total_lines: int | None
    line_numbers: tuple[int, ...]


@dataclass(frozen=True)
class AssemblyResult:
    status: ResultStatus
    identity: FileIdentity | None
    declared_total_lines: int | None
    covered_indices: tuple[int, ...]
    gap_indices: tuple[int, ...]
    conflict_indices: tuple[int, ...]
    provenance: tuple[LineProvenance, ...]
    captures: tuple[CaptureEvidence, ...]
    reasons: tuple[str, ...]
    normalized_text: str | None
    normalized_sha256: str | None
    normalization: str
    terminal_newline_policy: bool | None
    provider_source_sha256_claim: str | None
    provider_source_sha256_status: str
    original_byte_evidence: OriginalByteEvidence
    display_digest_expectation: DisplayDigestExpectation | None
    display_digest_status: str


_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_NEWLINES = {"LF", "CRLF", "CR"}
_BYTE_STATUSES = {"unavailable", "provider-claimed", "available-not-supplied"}
_NORMALIZATION = "unicode-preserving; display line separators mapped to LF; UTF-8; no Unicode normalization"


def assemble(
    identity: FileIdentity | None,
    total_lines: int | None,
    chunks: Iterable[Chunk],
    display_policy: DisplayPolicy,
    original_byte_evidence: OriginalByteEvidence = OriginalByteEvidence(),
    display_digest_expectation: DisplayDigestExpectation | None = None,
) -> AssemblyResult:
    """Assemble line rows without selecting among conflicts or guessing metadata."""
    invalid: list[str] = []
    holds: list[str] = []
    if identity is not None and not isinstance(identity, FileIdentity):
        invalid.append("expected file identity has the wrong type")
        identity = None
    if identity is None or not identity.is_known:
        holds.append("expected file identity is unknown")
    if isinstance(total_lines, bool) or (total_lines is not None and not isinstance(total_lines, int)):
        invalid.append("declared total line count must be an integer, not bool")
    elif total_lines is None:
        holds.append("declared total line count is unknown")
    elif total_lines < 0:
        invalid.append("declared total line count cannot be negative")

    if not isinstance(display_policy, DisplayPolicy):
        invalid.append("display policy has the wrong type")
        display_policy = DisplayPolicy(None, None, None)
    if not isinstance(display_policy.newline, str) or display_policy.newline not in _NEWLINES:
        holds.append("display newline convention is unknown")
    try:
        if not display_policy.encoding:
            raise LookupError("unknown encoding")
        codecs.lookup(display_policy.encoding)
    except (LookupError, TypeError):
        holds.append("display encoding is unknown or unsupported")
    if display_policy.terminal_newline is None:
        holds.append("display terminal-newline policy is unknown")
    elif not isinstance(display_policy.terminal_newline, bool):
        invalid.append("display terminal-newline policy must be bool or None")
    if display_policy.blank_marker_policy_declared and not display_policy.blank_line_marker:
        invalid.append("declared blank-marker policy requires a nonempty marker")
    if not isinstance(display_policy.blank_marker_policy_declared, bool):
        invalid.append("blank-marker policy declaration must be bool")
    if display_policy.blank_line_marker == "":
        invalid.append("blank-line marker cannot be empty")
    if display_policy.blank_line_marker is not None and not isinstance(display_policy.blank_line_marker, str):
        invalid.append("blank-line marker must be a string or None")

    evidence = original_byte_evidence
    if not isinstance(evidence, OriginalByteEvidence):
        invalid.append("original byte evidence has the wrong type")
        evidence = OriginalByteEvidence()
    elif not isinstance(evidence.status, str) or evidence.status not in _BYTE_STATUSES:
        invalid.append("original byte evidence status is not recognized")
    elif evidence.terminal_newline is not None and not isinstance(evidence.terminal_newline, bool):
        invalid.append("original terminal-newline evidence must be bool or None")

    if display_digest_expectation is not None and not isinstance(display_digest_expectation, DisplayDigestExpectation):
        invalid.append("display digest expectation has the wrong type")
        display_digest_expectation = None
    if display_digest_expectation is not None:
        if (
            not isinstance(display_digest_expectation.algorithm, str)
            or display_digest_expectation.algorithm.lower() != "sha256"
            or not isinstance(display_digest_expectation.hexdigest, str)
            or not _SHA256.fullmatch(display_digest_expectation.hexdigest)
        ):
            invalid.append("display digest expectation must be a 64-digit SHA-256")

    try:
        chunk_list = tuple(chunks)
    except TypeError:
        chunk_list = ()
        invalid.append("chunks must be iterable")

    row_values: dict[int, list[tuple[str, str, int]]] = {}
    provenance: list[LineProvenance] = []
    captures: list[CaptureEvidence] = []
    capture_payloads: dict[str, tuple[object, ...]] = {}
    capture_occurrences: dict[str, int] = {}
    seen_identity_keys: set[tuple[object, ...]] = set()

    for chunk in chunk_list:
        if not isinstance(chunk, Chunk):
            invalid.append("chunk has the wrong type")
            continue
        capture_id = chunk.capture_id
        if not isinstance(capture_id, str) or not capture_id:
            holds.append("chunk capture identity is missing")
            capture_key = None
            occurrence = len(captures) + 1
        else:
            capture_key = capture_id
            occurrence = capture_occurrences.get(capture_key, 0) + 1
            capture_occurrences[capture_key] = occurrence

        chunk_identity = chunk.identity
        if chunk_identity is not None and not isinstance(chunk_identity, FileIdentity):
            invalid.append("chunk file identity has the wrong type")
            chunk_identity = None
        if chunk_identity is None or not chunk_identity.is_known:
            holds.append("chunk file identity is unknown")
        else:
            seen_identity_keys.add((chunk_identity.file_id, chunk_identity.version_id,
                                    chunk_identity.generation, chunk_identity.filename))
            if identity is not None and identity.is_known and chunk_identity != identity:
                holds.append("chunk identity differs from the expected exact file/version/generation")

        chunk_total = chunk.declared_total_lines
        if isinstance(chunk_total, bool) or (chunk_total is not None and not isinstance(chunk_total, int)):
            invalid.append("chunk total line count must be an integer, not bool")
        elif chunk_total is None:
            holds.append("chunk total line count is unknown")
        elif chunk_total < 0:
            invalid.append("chunk total line count cannot be negative")
        elif total_lines is not None and isinstance(total_lines, int) and not isinstance(total_lines, bool) and chunk_total != total_lines:
            invalid.append("chunk total line count disagrees with the declared file total")

        if (chunk.rendered_lines is None) == (chunk.numbered_rows is None):
            invalid.append("chunk must provide exactly one of rendered_lines or numbered_rows")
            rows: list[tuple[int, str]] = []
        elif chunk.rendered_lines is not None:
            if not isinstance(chunk.rendered_lines, tuple):
                invalid.append("rendered_lines must be a tuple of exact line strings")
                rows = []
            else:
                if isinstance(chunk.first_line, bool) or not isinstance(chunk.first_line, int):
                    invalid.append("implicit rows require an integer first_line, not bool")
                    rows = []
                else:
                    rows = [(chunk.first_line + offset, value)
                            for offset, value in enumerate(chunk.rendered_lines)]
        else:
            if not isinstance(chunk.numbered_rows, tuple):
                invalid.append("numbered_rows must be a tuple")
                rows = []
            else:
                rows = []
                for row in chunk.numbered_rows:
                    if not isinstance(row, NumberedRow):
                        invalid.append("numbered row has the wrong type")
                        continue
                    rows.append((row.line_number, row.text))
                if chunk.first_line is not None:
                    if isinstance(chunk.first_line, bool) or not isinstance(chunk.first_line, int):
                        invalid.append("first_line must be an integer, not bool")
                    elif rows and rows[0][0] != chunk.first_line:
                        invalid.append("first_line disagrees with the first explicit numbered row")

        line_numbers: list[int] = []
        normalized_rows: list[tuple[int, str, str]] = []
        for line_number, text in rows:
            if isinstance(line_number, bool) or not isinstance(line_number, int):
                invalid.append("row line number must be an integer, not bool")
                continue
            if total_lines is not None and isinstance(total_lines, int) and not isinstance(total_lines, bool):
                if line_number < 1 or line_number > total_lines:
                    invalid.append("row line number is out of range")
                    continue
            if not isinstance(text, str):
                invalid.append("row text must be a string")
                continue
            if "\n" in text or "\r" in text:
                invalid.append("row text must not contain line separators")
                continue
            if display_policy.blank_line_marker and text == display_policy.blank_line_marker:
                if not display_policy.blank_marker_policy_declared:
                    holds.append("blank-line marker is ambiguous without declared adapter policy")
                    normalized = text
                else:
                    normalized = ""
            else:
                normalized = text
            try:
                normalized.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                invalid.append("row contains a malformed Unicode surrogate")
                continue
            line_numbers.append(line_number)
            normalized_rows.append((line_number, normalized, text))

        if not normalized_rows:
            if total_lines == 0 and not rows:
                pass
            else:
                invalid.append("chunk contains no line rows")

        payload = (
            chunk_identity, chunk_total, chunk.first_line,
            chunk.rendered_lines, chunk.numbered_rows,
        )
        if capture_key is not None:
            previous = capture_payloads.get(capture_key)
            if previous is not None and previous != payload:
                holds.append("duplicate capture identity has conflicting payload")
            else:
                capture_payloads[capture_key] = payload
        captures.append(CaptureEvidence(capture_id, occurrence, chunk_identity,
                                        chunk_total, tuple(line_numbers)))
        for line_number, text, rendered_text in normalized_rows:
            provenance.append(LineProvenance(line_number, capture_id or "", occurrence, text, rendered_text))
            row_values.setdefault(line_number, []).append((text, capture_id or "", occurrence))

    if len(seen_identity_keys) > 1:
        holds.append("chunks contain mixed exact identities, versions, or generations")

    if total_lines == 0 and row_values:
        invalid.append("zero-line file contradicts nonempty row input")
    if total_lines == 0 and display_policy.terminal_newline is True:
        invalid.append("zero-line file cannot declare a terminal newline")

    covered = tuple(sorted(row_values))
    gaps = tuple(index for index in range(1, total_lines + 1)
                 if index not in row_values) if isinstance(total_lines, int) and not isinstance(total_lines, bool) and total_lines >= 0 else ()
    conflicts = tuple(sorted(index for index, entries in row_values.items()
                             if len({entry[0] for entry in entries}) > 1))
    if conflicts:
        holds.append("overlapping rows contain conflicting displayed text")
    if gaps:
        holds.append("displayed line coverage is incomplete")

    reasons = tuple(dict.fromkeys(invalid + holds))
    normalized_text: str | None = None
    normalized_sha256: str | None = None
    display_digest_status = "not-supplied"

    if invalid:
        status = ResultStatus.INVALID
    elif holds:
        status = ResultStatus.HOLD
    else:
        status = ResultStatus.COMPLETE
        ordered = [row_values[index][0][0] for index in range(1, total_lines + 1)]
        normalized_text = "\n".join(ordered)
        if display_policy.terminal_newline:
            normalized_text += "\n"
        normalized_sha256 = hashlib.sha256(normalized_text.encode("utf-8", errors="strict")).hexdigest()
        if display_digest_expectation is not None:
            display_digest_status = (
                "verified" if normalized_sha256 == display_digest_expectation.hexdigest.lower()
                else "mismatch"
            )

    return AssemblyResult(
        status=status,
        identity=identity,
        declared_total_lines=total_lines,
        covered_indices=covered,
        gap_indices=gaps,
        conflict_indices=conflicts,
        provenance=tuple(provenance),
        captures=tuple(captures),
        reasons=reasons,
        normalized_text=normalized_text,
        normalized_sha256=normalized_sha256,
        normalization=_NORMALIZATION,
        terminal_newline_policy=display_policy.terminal_newline,
        provider_source_sha256_claim=evidence.provider_source_sha256_claim,
        provider_source_sha256_status="unverified" if evidence.provider_source_sha256_claim is not None else "not-supplied",
        original_byte_evidence=evidence,
        display_digest_expectation=display_digest_expectation,
        display_digest_status=display_digest_status,
    )
