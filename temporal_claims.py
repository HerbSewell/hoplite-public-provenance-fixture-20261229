"""Compare source-backed temporal claims without deciding eligibility."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum
import re
from typing import Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class ClaimKind(str, Enum):
    EXPIRY = "expiry"
    RESET = "reset"
    RENEWAL = "renewal"


class BoundaryPolicy(str, Enum):
    EXCLUSIVE = "exclusive"
    INCLUSIVE = "inclusive"
    INCLUSIVE_DATE = "inclusive_date"


class State(str, Enum):
    BEFORE = "before"
    AT = "at"
    AFTER = "after"
    UNKNOWN = "unknown"
    INVALID = "invalid"
    HOLD_CONFLICT = "hold-conflict"


@dataclass(frozen=True)
class Claim:
    kind: ClaimKind | str
    raw_value: str
    source_id: str
    capture_id: str
    revision_id: str
    observed_at: datetime
    boundary_policy: BoundaryPolicy | str | None
    zone: str | None = None
    fold: int | None = None
    supersedes: str | None = None


@dataclass(frozen=True)
class Comparison:
    state: State
    kind: ClaimKind
    canonical_utc: datetime | None
    boundary_policy: BoundaryPolicy | None
    reason: str
    provenance: tuple[Claim, ...]
    considered: tuple[Claim, ...]


@dataclass(frozen=True)
class _Resolved:
    claim: Claim
    instant: datetime | None
    policy: BoundaryPolicy | None
    state: State | None = None
    reason: str = ""


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?$"
)
_ZONE_RE = re.compile(r"^[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)*$")


def _utc(value: datetime) -> datetime | None:
    """Return a physical instant, guarding invalid tzinfo and range overflow."""
    try:
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc)
    except (AttributeError, OverflowError, TypeError, ValueError):
        return None


def _stable(value: object) -> str:
    if isinstance(value, Enum):
        return f"{type(value).__name__}:{value.value}"
    if isinstance(value, datetime):
        try:
            return f"datetime:{value.isoformat()}|fold={value.fold}|tz={value.tzname()}"
        except (OverflowError, ValueError):
            return f"datetime:{type(value.tzinfo).__name__}|fold={value.fold}"
    return f"{type(value).__name__}:{value!s}"


def _provenance_key(claim: Claim) -> tuple[str, ...]:
    return tuple(_stable(getattr(claim, field)) for field in (
        "kind", "source_id", "capture_id", "revision_id", "raw_value",
        "boundary_policy", "zone", "fold", "supersedes", "observed_at",
    ))


def _localize(wall: datetime, zone: ZoneInfo, fold: int | None) -> datetime | None:
    candidates: dict[int, datetime] = {}
    try:
        for candidate_fold in (0, 1):
            candidate = wall.replace(tzinfo=zone, fold=candidate_fold)
            utc = _utc(candidate)
            if utc is not None and utc.astimezone(zone).replace(tzinfo=None) == wall:
                candidates[candidate_fold] = utc
    except (OverflowError, ValueError):
        return None
    distinct = set(candidates.values())
    if not distinct:
        return None
    if len(distinct) > 1:
        return candidates.get(fold) if fold in (0, 1) else None
    return next(iter(distinct))


def _resolve(claim: Claim) -> _Resolved:
    try:
        policy = BoundaryPolicy(claim.boundary_policy)
    except (ValueError, TypeError):
        return _Resolved(claim, None, None, State.UNKNOWN, "missing or unrecognized boundary policy")

    if not all(isinstance(value, str) and value.strip() for value in
               (claim.source_id, claim.capture_id, claim.revision_id)):
        return _Resolved(claim, None, policy, State.INVALID, "source, capture, and revision identities are required")
    if not isinstance(claim.raw_value, str) or not claim.raw_value.strip():
        return _Resolved(claim, None, policy, State.INVALID, "raw temporal value is required")
    if _utc(claim.observed_at) is None:
        return _Resolved(claim, None, policy, State.INVALID, "observation time must be aware and convertible to UTC")
    if claim.fold is not None and (type(claim.fold) is not int or claim.fold not in (0, 1)):
        return _Resolved(claim, None, policy, State.INVALID, "fold must be 0 or 1")

    raw = claim.raw_value.strip()
    is_date = bool(_DATE_RE.fullmatch(raw))
    if not is_date and not _TIMESTAMP_RE.fullmatch(raw):
        return _Resolved(claim, None, policy, State.INVALID, "value must be extended YYYY-MM-DD or an extended ISO timestamp")
    try:
        parsed_date = date.fromisoformat(raw) if is_date else None
        parsed_dt = None if is_date else datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, OverflowError):
        return _Resolved(claim, None, policy, State.INVALID, "malformed calendar date or timestamp")

    if claim.zone is not None:
        if not isinstance(claim.zone, str) or not _ZONE_RE.fullmatch(claim.zone):
            return _Resolved(claim, None, policy, State.INVALID, "malformed IANA zone name")
        try:
            zone = ZoneInfo(claim.zone)
        except (ZoneInfoNotFoundError, ValueError):
            return _Resolved(claim, None, policy, State.UNKNOWN, "IANA zone database entry is unavailable")
    else:
        zone = None

    if is_date:
        if policy is not BoundaryPolicy.INCLUSIVE_DATE:
            return _Resolved(claim, None, policy, State.UNKNOWN, "date-only evidence needs inclusive_date policy")
        if zone is None:
            return _Resolved(claim, None, policy, State.UNKNOWN, "date-only evidence needs an explicit IANA zone")
        if claim.fold is not None:
            return _Resolved(claim, None, policy, State.INVALID, "fold is not valid for date-only evidence")
        try:
            wall = datetime.combine(parsed_date + timedelta(days=1), time.min)
        except (OverflowError, ValueError):
            return _Resolved(claim, None, policy, State.UNKNOWN, "next local midnight is outside supported calendar range")
        instant = _localize(wall, zone, None)
        if instant is None:
            return _Resolved(claim, None, policy, State.UNKNOWN, "next local midnight is ambiguous, nonexistent, or out of range")
        return _Resolved(claim, instant, BoundaryPolicy.EXCLUSIVE)

    assert parsed_dt is not None
    if policy is BoundaryPolicy.INCLUSIVE_DATE:
        return _Resolved(claim, None, policy, State.INVALID, "inclusive_date policy applies only to date-only evidence")
    if parsed_dt.tzinfo is not None and parsed_dt.utcoffset() is not None:
        if zone is not None:
            return _Resolved(claim, None, policy, State.INVALID, "fixed offset and IANA zone cannot both interpret a timestamp")
        if claim.fold is not None:
            return _Resolved(claim, None, policy, State.INVALID, "fold applies only to local wall times")
        instant = _utc(parsed_dt)
        if instant is None:
            return _Resolved(claim, None, policy, State.INVALID, "timestamp cannot be represented in UTC")
        return _Resolved(claim, instant, policy)

    if zone is None:
        return _Resolved(claim, None, policy, State.UNKNOWN, "local wall time needs an explicit IANA zone")
    instant = _localize(parsed_dt.replace(tzinfo=None), zone, claim.fold)
    if instant is None:
        reason = "ambiguous local time needs an explicit fold" if claim.fold is None else "local time does not exist in this zone or is out of range"
        return _Resolved(claim, None, policy, State.UNKNOWN, reason)
    return _Resolved(claim, instant, policy)


def compare_claims(
    claims: Iterable[Claim],
    *,
    kind: ClaimKind | str,
    as_of: datetime,
    freshness_threshold: timedelta,
) -> Comparison:
    """Compare one kind only; evidence at the freshness threshold remains fresh."""
    try:
        selected_kind = ClaimKind(kind)
    except (ValueError, TypeError):
        selected_kind = ClaimKind.EXPIRY
        return Comparison(State.INVALID, selected_kind, None, None, "unrecognized requested claim kind", (), ())

    try:
        rows = tuple(claims)
    except TypeError:
        return Comparison(State.INVALID, selected_kind, None, None, "claims must be iterable", (), ())
    if any(not isinstance(c, Claim) for c in rows):
        provenance = tuple(sorted((c for c in rows if isinstance(c, Claim)), key=_provenance_key))
        return Comparison(State.INVALID, selected_kind, None, None, "every evidence row must be a Claim", provenance, ())
    provenance = tuple(sorted(rows, key=_provenance_key))
    considered = tuple(c for c in provenance if c.kind == selected_kind)

    def result(state: State, reason: str, instant: datetime | None = None,
               policy: BoundaryPolicy | None = None) -> Comparison:
        return Comparison(state, selected_kind, instant, policy, reason, provenance, considered)

    as_of_utc = _utc(as_of)
    if as_of_utc is None:
        return result(State.INVALID, "as_of must be aware and convertible to UTC")
    if not isinstance(freshness_threshold, timedelta) or freshness_threshold < timedelta(0):
        return result(State.INVALID, "freshness threshold must be a nonnegative timedelta")
    if not considered:
        return result(State.UNKNOWN, "no evidence for the requested claim kind")

    resolved = [_resolve(c) for c in considered]
    invalid = next((r for r in resolved if r.state is State.INVALID), None)
    if invalid:
        return result(State.INVALID, invalid.reason)

    by_source: dict[str, dict[str, Claim]] = {}
    for claim in considered:
        revisions = by_source.setdefault(claim.source_id, {})
        prior = revisions.get(claim.revision_id)
        if prior is not None and prior != claim:
            return result(State.INVALID, "revision identity is reused for different evidence")
        revisions[claim.revision_id] = claim

    superseded: set[tuple[str, str]] = set()
    for source_id in sorted(by_source):
        revisions = by_source[source_id]
        for revision_id in sorted(revisions):
            claim = revisions[revision_id]
            if claim.supersedes is None:
                continue
            prior = revisions.get(claim.supersedes)
            if prior is None or prior.revision_id == claim.revision_id:
                return result(State.INVALID, "supersedes must identify an earlier revision from the same source")
            claim_observed = _utc(claim.observed_at)
            prior_observed = _utc(prior.observed_at)
            if claim_observed is None or prior_observed is None or claim_observed <= prior_observed:
                return result(State.INVALID, "superseding evidence must be observed at a later physical instant")
            superseded.add((source_id, prior.revision_id))
    active = [r for r in resolved if (r.claim.source_id, r.claim.revision_id) not in superseded]

    unknown = next((r for r in active if r.state is State.UNKNOWN), None)
    if unknown:
        return result(State.UNKNOWN, unknown.reason)
    future = next((r for r in active if _utc(r.claim.observed_at) > as_of_utc), None)
    if future:
        return result(State.HOLD_CONFLICT, "source observation is later than as_of")
    stale = next((r for r in active if as_of_utc - _utc(r.claim.observed_at) > freshness_threshold), None)
    if stale:
        return result(State.UNKNOWN, "evidence is stale; threshold boundary is inclusive")

    instants = {r.instant for r in active}
    if len(instants) != 1:
        return result(State.HOLD_CONFLICT, "active source evidence disagrees; no source was selected")
    instant = next(iter(instants))
    if instant is None:
        return result(State.UNKNOWN, "temporal boundary could not be resolved")
    policies = {r.policy for r in active}
    if len(policies) != 1:
        return result(State.HOLD_CONFLICT, "active source evidence has incompatible boundary policies")
    policy = next(iter(policies))
    state = State.BEFORE if as_of_utc < instant else State.AFTER if as_of_utc > instant else State.AT
    return result(state, "temporal position only; not an eligibility decision", instant, policy)
