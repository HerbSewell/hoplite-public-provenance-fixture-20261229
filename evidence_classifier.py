"""Conservative grouping for synthetic evidence observations.

This module performs local string parsing only; it never fetches a URL. URL
equivalence, exact observation identity, and digest clustering are separate
views, and every returned partition retains its original Observation objects.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Iterable
from urllib.parse import unquote_plus, urlsplit


_TRACKING_KEYS = frozenset({"utm_source"})
_OPAQUE_KEYS = frozenset(
    {
        "sig",
        "signature",
        "oauth_signature",
        "x-amz-signature",
        "x-goog-signature",
        "token",
        "access_token",
        "api_key",
    }
)
_BAD_PERCENT = re.compile(r"%(?![0-9a-fA-F]{2})")


@dataclass(frozen=True)
class Observation:
    url: str
    source_id: str
    capture_id: str
    revision_hash: str
    locator: str
    claim: str
    publisher: str | None
    observed_at: str


@dataclass(frozen=True)
class Partition:
    key: tuple[str, ...]
    observations: tuple[Observation, ...]


@dataclass(frozen=True)
class Classification:
    candidate_urls: tuple[Partition, ...]
    exact_observations: tuple[Partition, ...]
    content_clusters: tuple[Partition, ...]


def _query_key_value(component: str) -> tuple[str, str]:
    key, separator, value = component.partition("=")
    return unquote_plus(key), unquote_plus(value if separator else "")


def _canonical_query(query: str) -> str:
    if not query:
        return ""

    components = query.split("&")
    decoded = [_query_key_value(component) for component in components]
    keys = [key for key, _ in decoded]

    # Signed/opaque queries and repeated keys are order- and byte-sensitive.
    if any(key.lower() in _OPAQUE_KEYS or key.lower().startswith("x-amz-") for key in keys):
        return query
    if len(set(keys)) != len(keys):
        return query

    kept = [
        (component, key, value)
        for component, (key, value) in zip(components, decoded)
        if key.lower() not in _TRACKING_KEYS
    ]
    kept.sort(key=lambda item: (item[1], item[2], item[0]))
    return "&".join(component for component, _, _ in kept)


def candidate_url_key(url: str) -> str:
    """Return a conservative document URL key; fragments are page anchors.

    Only scheme/host case, default ports, an empty path, safe singleton query
    ordering, and explicitly allowlisted tracking fields are normalized.
    Fragment and original URL values remain available on each observation.
    """
    if not isinstance(url, str) or not url or url != url.strip():
        raise ValueError("URL must be a non-empty, whitespace-free string")
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url):
        raise ValueError("URL contains whitespace or a control character")
    if _BAD_PERCENT.search(url):
        raise ValueError("URL contains a malformed percent escape")

    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        host = parts.hostname
        port = parts.port
    except ValueError as error:
        raise ValueError("malformed URL") from error

    if scheme not in {"http", "https"} or not parts.netloc or not host:
        raise ValueError("only absolute HTTP(S) URLs with a host are accepted")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URLs containing user information are not accepted")

    host = host.lower()
    if ":" in host:
        host = f"[{host}]"
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    authority = host if port is None or default_port else f"{host}:{port}"
    path = parts.path or "/"
    query = _canonical_query(parts.query)
    return f"{scheme}://{authority}{path}" + (f"?{query}" if query else "")


def _stable_observation(observation: Observation) -> str:
    return json.dumps(
        {
            "url": observation.url,
            "source_id": observation.source_id,
            "capture_id": observation.capture_id,
            "revision_hash": observation.revision_hash,
            "locator": observation.locator,
            "claim": observation.claim,
            "publisher": observation.publisher,
            "observed_at": observation.observed_at,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _partitions(items: Iterable[tuple[tuple[str, ...], Observation]]) -> tuple[Partition, ...]:
    groups: dict[tuple[str, ...], list[Observation]] = {}
    for key, observation in items:
        groups.setdefault(key, []).append(observation)
    return tuple(
        Partition(key, tuple(sorted(group, key=_stable_observation)))
        for key, group in sorted(groups.items())
    )


def classify(observations: Iterable[Observation]) -> Classification:
    """Build stable candidate-URL, exact-observation, and digest partitions."""
    rows = tuple(observations)
    urls: list[tuple[tuple[str, ...], Observation]] = []
    exact: list[tuple[tuple[str, ...], Observation]] = []
    content: list[tuple[tuple[str, ...], Observation]] = []

    for observation in rows:
        document_url = candidate_url_key(observation.url)
        parts = urlsplit(observation.url)
        exact_url = document_url + (f"#{parts.fragment}" if "#" in observation.url else "")
        urls.append(((document_url,), observation))
        exact.append(
            (
                (
                    exact_url,
                    observation.source_id,
                    observation.capture_id,
                    observation.revision_hash,
                    observation.locator,
                    observation.claim,
                    json.dumps(observation.publisher, ensure_ascii=False, separators=(",", ":")),
                    observation.observed_at,
                ),
                observation,
            )
        )
        content.append(((observation.revision_hash,), observation))

    return Classification(
        candidate_urls=_partitions(urls),
        exact_observations=_partitions(exact),
        content_clusters=_partitions(content),
    )


def stable_partition_id(partition: Partition) -> str:
    """Return a stable opaque label for display; it is not an authenticity claim."""
    payload = json.dumps(partition.key, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
