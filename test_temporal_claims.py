import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from temporal_claims import BoundaryPolicy, Claim, ClaimKind, State, compare_claims


UTC = timezone.utc
NOW = datetime(2030, 1, 1, 12, tzinfo=UTC)
FRESH = timedelta(hours=2)


def claim(raw, *, kind=ClaimKind.EXPIRY, source="claims.example.test", revision="r1",
          observed=NOW - timedelta(minutes=10), zone=None, policy="exclusive", fold=None,
          supersedes=None, capture=None):
    return Claim(kind, raw, source, capture or f"capture-{revision}@example.test", revision,
                 observed, policy, zone, fold, supersedes)


class TemporalClaimsTests(unittest.TestCase):
    def compare(self, claims, *, kind=ClaimKind.EXPIRY, as_of=NOW):
        return compare_claims(claims, kind=kind, as_of=as_of, freshness_threshold=FRESH)

    def test_aware_time_before_deadline(self):
        self.assertEqual(self.compare([claim("2030-01-01T15:00:00+00:00")]).state, State.BEFORE)

    def test_equality_exclusive(self):
        result = self.compare([claim("2030-01-01T12:00:00+00:00", policy="exclusive")])
        self.assertEqual(result.state, State.AT)
        self.assertEqual(result.boundary_policy, BoundaryPolicy.EXCLUSIVE)

    def test_equality_inclusive(self):
        result = self.compare([claim("2030-01-01T12:00:00+00:00", policy="inclusive")])
        self.assertEqual(result.state, State.AT)
        self.assertEqual(result.boundary_policy, BoundaryPolicy.INCLUSIVE)

    def test_offset_equivalent_instants(self):
        claims = [claim("2030-01-01T12:00:00+00:00", source="a.example.test"),
                  claim("2030-01-01T07:00:00-05:00", source="b.example.test")]
        self.assertEqual(self.compare(claims).state, State.AT)

    def test_date_only_without_zone_and_policy_is_unknown(self):
        self.assertEqual(self.compare([claim("2030-01-01", policy=None)]).state, State.UNKNOWN)

    def test_inclusive_date_resolves_next_local_midnight_exclusive(self):
        result = self.compare([claim("2030-01-01", zone="UTC", policy="inclusive_date")])
        self.assertEqual(result.canonical_utc, datetime(2030, 1, 2, tzinfo=UTC))
        self.assertEqual(result.boundary_policy, BoundaryPolicy.EXCLUSIVE)
        self.assertEqual(result.state, State.BEFORE)

    def test_ambiguous_fall_back_without_fold_is_held_unknown(self):
        result = self.compare([claim("2024-11-03T01:30:00", zone="America/New_York")])
        self.assertEqual(result.state, State.UNKNOWN)

    def test_explicit_folds_resolve_to_distinct_instants(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry unavailable")
        first = self.compare([claim("2024-11-03T01:30:00", zone="America/New_York", fold=0)])
        second = self.compare([claim("2024-11-03T01:30:00", zone="America/New_York", fold=1)])
        self.assertEqual(first.canonical_utc, datetime(2024, 11, 3, 5, 30, tzinfo=UTC))
        self.assertEqual(second.canonical_utc, datetime(2024, 11, 3, 6, 30, tzinfo=UTC))

    def test_nonexistent_spring_forward_time_is_held_unknown(self):
        result = self.compare([claim("2024-03-10T02:30:00", zone="America/New_York")])
        self.assertEqual(result.state, State.UNKNOWN)

    def test_leap_day_and_invalid_calendar_date(self):
        valid = self.compare([claim("2024-02-29T00:00:00+00:00")])
        invalid = self.compare([claim("2025-02-29T00:00:00+00:00")])
        self.assertEqual(valid.state, State.AFTER)
        self.assertEqual(invalid.state, State.INVALID)

    def test_expiry_reset_and_renewal_are_not_interchangeable(self):
        rows = [claim("2030-01-02T00:00:00+00:00", kind="expiry"),
                claim("2030-01-03T00:00:00+00:00", kind="reset", source="reset.example.test"),
                claim("2030-01-04T00:00:00+00:00", kind="renewal", source="renewal.example.test")]
        self.assertEqual(self.compare(rows, kind="expiry").state, State.BEFORE)
        self.assertEqual(self.compare(rows, kind="reset").state, State.BEFORE)
        self.assertEqual(self.compare(rows, kind="renewal").state, State.BEFORE)
        self.assertEqual(len(self.compare(rows, kind="expiry").provenance), 3)

    def test_unknown_reset_does_not_create_or_replace_expiry_deadline(self):
        rows = [claim("2030-01-02T00:00:00+00:00", kind="expiry"),
                claim("2030-01-03", kind="reset", source="reset.example.test", policy=None)]
        reset = self.compare(rows, kind="reset")
        self.assertEqual(reset.state, State.UNKNOWN)
        self.assertIsNone(reset.canonical_utc)
        self.assertEqual(self.compare(rows, kind="expiry").state, State.BEFORE)

    def test_explicit_later_same_source_supersession_retains_old_provenance(self):
        older = claim("2030-01-02T00:00:00+00:00", revision="r1")
        newer = claim("2030-01-03T00:00:00+00:00", revision="r2", supersedes="r1",
                      observed=NOW - timedelta(minutes=5))
        result = self.compare([older, newer])
        self.assertEqual(result.state, State.BEFORE)
        self.assertEqual(result.canonical_utc, datetime(2030, 1, 3, tzinfo=UTC))
        self.assertEqual({c.revision_id for c in result.provenance}, {"r1", "r2"})

    def test_contradictory_unrelated_sources_hold(self):
        rows = [claim("2030-01-02T00:00:00+00:00", source="a.example.test"),
                claim("2030-01-03T00:00:00+00:00", source="b.example.test")]
        self.assertEqual(self.compare(rows).state, State.HOLD_CONFLICT)

    def test_observation_after_as_of_is_held(self):
        row = claim("2030-01-02T00:00:00+00:00", observed=NOW + timedelta(seconds=1))
        self.assertEqual(self.compare([row]).state, State.HOLD_CONFLICT)

    def test_freshness_threshold_boundary_is_fresh_and_past_is_stale(self):
        exact = claim("2030-01-02T00:00:00+00:00", observed=NOW - FRESH)
        stale = claim("2030-01-02T00:00:00+00:00", observed=NOW - FRESH - timedelta(microseconds=1))
        self.assertEqual(self.compare([exact]).state, State.BEFORE)
        stale_result = self.compare([stale])
        self.assertEqual(stale_result.state, State.UNKNOWN)
        self.assertIn("inclusive", stale_result.reason)

    def test_malformed_zone_naive_as_of_missing_source_and_zone_mismatch_are_typed(self):
        malformed_zone = self.compare([claim("2030-01-01T12:00:00", zone="../bad")])
        naive_as_of = self.compare([claim("2030-01-01T12:00:00+00:00")], as_of=datetime(2030, 1, 1))
        missing_source = self.compare([claim("2030-01-01T12:00:00+00:00", source="")])
        mismatch = self.compare([claim("2030-01-01T12:00:00+00:00", zone="UTC")])
        self.assertEqual(malformed_zone.state, State.INVALID)
        self.assertEqual(naive_as_of.state, State.INVALID)
        self.assertEqual(missing_source.state, State.INVALID)
        self.assertEqual(mismatch.state, State.INVALID)

    def test_order_reversal_and_repeated_rows_are_stable_with_raw_provenance(self):
        first = claim("2030-01-02T00:00:00+00:00", source="a.example.test")
        second = claim("2030-01-02T00:00:00+00:00", source="b.example.test")
        forward = self.compare([first, second, first])
        reverse = self.compare([first, second, first][::-1])
        self.assertEqual(forward.state, reverse.state)
        self.assertEqual(forward.canonical_utc, reverse.canonical_utc)
        self.assertEqual(forward.provenance, reverse.provenance)
        self.assertEqual(forward.provenance.count(first), 2)

    def test_unavailable_zone_database_is_unknown(self):
        result = self.compare([claim("2030-01-01T12:00:00", zone="Mars/Olympus_Mons")])
        self.assertEqual(result.state, State.UNKNOWN)

    def test_fold_zero_observation_after_fold_zero_as_of_is_future_physically(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry America/New_York unavailable")
        zone = ZoneInfo("America/New_York")
        as_of = datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=0)
        observed = datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=1)
        result = self.compare([claim("2025-11-03T00:00:00+00:00", observed=observed)], as_of=as_of)
        self.assertEqual(result.state, State.HOLD_CONFLICT)

    def test_fold_aware_staleness_uses_elapsed_time_and_exact_one_hour_is_fresh(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry America/New_York unavailable")
        zone = ZoneInfo("America/New_York")
        observed = datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=0)
        as_of = datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=1)
        row = claim("2025-11-03T00:00:00+00:00", observed=observed)
        fresh = compare_claims([row], kind="expiry", as_of=as_of, freshness_threshold=timedelta(hours=1))
        stale = compare_claims([row], kind="expiry", as_of=as_of, freshness_threshold=timedelta(minutes=30))
        self.assertEqual(fresh.state, State.BEFORE)
        self.assertEqual(stale.state, State.UNKNOWN)

    def test_fold_supersession_uses_physical_order_and_future_revision_holds(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry America/New_York unavailable")
        zone = ZoneInfo("America/New_York")
        first = claim("2025-11-04T00:00:00+00:00", revision="r1",
                      observed=datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=0))
        later = claim("2025-11-05T00:00:00+00:00", revision="r2", supersedes="r1",
                      observed=datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=1))
        as_of = datetime(2025, 11, 2, 1, 20, tzinfo=zone, fold=1)
        accepted = self.compare([first, later], as_of=as_of)
        self.assertEqual(accepted.state, State.BEFORE)
        self.assertEqual(accepted.canonical_utc, datetime(2025, 11, 5, tzinfo=UTC))
        future = self.compare([first, later], as_of=datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=0))
        self.assertEqual(future.state, State.HOLD_CONFLICT)

    def test_backward_fold_supersession_is_invalid(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry America/New_York unavailable")
        zone = ZoneInfo("America/New_York")
        first = claim("2025-11-04T00:00:00+00:00", revision="r1",
                      observed=datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=1))
        earlier = claim("2025-11-05T00:00:00+00:00", revision="r2", supersedes="r1",
                        observed=datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=0))
        self.assertEqual(self.compare([first, earlier]).state, State.INVALID)

    def test_mixed_zone_observation_age_and_supersession_are_physical(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry America/New_York unavailable")
        zone = ZoneInfo("America/New_York")
        first = claim("2025-11-04T00:00:00+00:00", revision="r1",
                      observed=datetime(2025, 11, 2, 5, 15, tzinfo=UTC))
        later = claim("2025-11-05T00:00:00+00:00", revision="r2", supersedes="r1",
                      observed=datetime(2025, 11, 2, 1, 15, tzinfo=zone, fold=1))
        as_of = datetime(2025, 11, 2, 6, 45, tzinfo=UTC)
        exact = compare_claims([first, later], kind="expiry", as_of=as_of,
                               freshness_threshold=timedelta(minutes=30))
        stale = compare_claims([first, later], kind="expiry", as_of=as_of,
                               freshness_threshold=timedelta(minutes=15))
        self.assertEqual(exact.state, State.BEFORE)
        self.assertEqual(stale.state, State.UNKNOWN)

    def test_compact_and_week_dates_are_rejected_not_treated_as_midnight(self):
        for raw in ("20310615", "2031-W24-7"):
            with self.subTest(raw=raw):
                self.assertEqual(self.compare([claim(raw)]).state, State.INVALID)

    def test_timestamp_with_date_only_policy_is_invalid(self):
        result = self.compare([claim("2030-01-01T12:00:00+00:00", policy="inclusive_date")])
        self.assertEqual(result.state, State.INVALID)

    def test_new_york_inclusive_date_uses_next_local_midnight(self):
        if not self.zone_available("America/New_York"):
            self.skipTest("zoneinfo database entry America/New_York unavailable")
        result = self.compare([claim("2025-11-02", zone="America/New_York", policy="inclusive_date")])
        self.assertEqual(result.canonical_utc, datetime(2025, 11, 3, 5, tzinfo=UTC))
        self.assertEqual(result.boundary_policy, BoundaryPolicy.EXCLUSIVE)

    def test_maximum_inclusive_date_and_extreme_offset_overflow_are_typed(self):
        if not self.zone_available("UTC"):
            self.skipTest("zoneinfo database entry UTC unavailable")
        max_date = self.compare([claim("9999-12-31", zone="UTC", policy="inclusive_date")])
        boundary_overflow = self.compare([claim("0001-01-01T00:00:00+14:00")])
        as_of_overflow = self.compare([claim("0001-01-02T00:00:00+00:00")],
                                      as_of=datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=14))))
        self.assertEqual(max_date.state, State.UNKNOWN)
        self.assertIsNone(max_date.canonical_utc)
        self.assertEqual(boundary_overflow.state, State.INVALID)
        self.assertEqual(as_of_overflow.state, State.INVALID)

    def test_same_identity_conflicting_policy_is_reversal_stable(self):
        exclusive = claim("2030-01-02T00:00:00+00:00", policy="exclusive")
        inclusive = claim("2030-01-02T00:00:00+00:00", policy="inclusive")
        forward = self.compare([exclusive, inclusive])
        reverse = self.compare([inclusive, exclusive])
        self.assertEqual(forward.state, State.INVALID)
        self.assertEqual(forward.reason, reverse.reason)
        self.assertEqual(forward.provenance, reverse.provenance)

    def test_conflicting_raw_multiplicity_is_retained_in_provenance(self):
        first = claim("2030-01-02T00:00:00+00:00", source="a.example.test")
        second = claim("2030-01-03T00:00:00+00:00", source="b.example.test")
        rows = [first, second, first]
        result = self.compare(rows)
        self.assertEqual(result.state, State.HOLD_CONFLICT)
        self.assertEqual(result.provenance.count(first), 2)
        self.assertEqual(result.provenance.count(second), 1)

    @staticmethod
    def zone_available(name):
        try:
            ZoneInfo(name)
            return True
        except ZoneInfoNotFoundError:
            return False


if __name__ == "__main__":
    unittest.main()
