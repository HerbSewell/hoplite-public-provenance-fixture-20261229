import unittest

from evidence_classifier import Observation, candidate_url_key, classify


def obs(
    url="https://example.test/report",
    *,
    source="source-a",
    capture="capture-a",
    digest="sha256:fixture-a",
    locator="page 1",
    claim="A fictional claim.",
    publisher="Fable Press",
    at="2026-01-02T03:04:05Z",
):
    return Observation(url, source, capture, digest, locator, claim, publisher, at)


class EvidenceClassifierTests(unittest.TestCase):
    def test_host_case_and_implicit_https_port_share_exact_observation(self):
        first = obs("https://EXAMPLE.TEST:443/report")
        second = obs("https://example.test/report")
        result = classify([first, second])
        self.assertEqual(len(result.candidate_urls), 1)
        self.assertEqual(len(result.exact_observations), 1)
        self.assertEqual(len(result.exact_observations[0].observations), 2)
        self.assertEqual({row.url for row in result.exact_observations[0].observations}, {first.url, second.url})

    def test_allowlisted_tracking_and_reordered_singletons_normalize(self):
        first = obs("https://example.test/report?utm_source=sample&b=2&a=1")
        second = obs("https://example.test/report?a=1&b=2")
        result = classify([first, second])
        self.assertEqual(len(result.exact_observations), 1)
        self.assertEqual(len(result.exact_observations[0].observations), 2)
        self.assertIn(first, result.exact_observations[0].observations)

    def test_same_url_different_source_digest_is_distinct_observation(self):
        result = classify([obs(), obs(digest="sha256:fixture-b")])
        self.assertEqual(len(result.candidate_urls), 1)
        self.assertEqual(len(result.exact_observations), 2)
        self.assertEqual(len(result.content_clusters), 2)

    def test_same_artifact_at_different_fragment_anchors_is_distinct(self):
        first = obs("https://example.test/report#section-a", locator="#section-a")
        second = obs("https://example.test/report#section-b", locator="#section-b")
        result = classify([first, second])
        self.assertEqual(len(result.candidate_urls), 1)
        self.assertEqual(len(result.exact_observations), 2)
        self.assertEqual(len(result.content_clusters), 1)

    def test_different_and_unknown_publishers_remain_distinct(self):
        result = classify([obs(), obs(publisher="Imaginary Ledger"), obs(publisher=None)])
        self.assertEqual(len(result.exact_observations), 3)
        self.assertEqual(len(result.candidate_urls), 1)

    def test_equal_digest_at_different_urls_clusters_without_merging_provenance(self):
        first = obs("https://example.test/one", source="source-one", capture="capture-one")
        second = obs("https://example.test/two", source="source-two", capture="capture-two")
        result = classify([first, second])
        self.assertEqual(len(result.candidate_urls), 2)
        self.assertEqual(len(result.exact_observations), 2)
        self.assertEqual(len(result.content_clusters), 1)
        self.assertEqual({row.source_id for row in result.content_clusters[0].observations}, {"source-one", "source-two"})

    def test_repeated_query_value_order_is_preserved(self):
        first = obs("https://example.test/report?tag=red&tag=blue")
        second = obs("https://example.test/report?tag=blue&tag=red")
        self.assertNotEqual(candidate_url_key(first.url), candidate_url_key(second.url))
        self.assertEqual(len(classify([first, second]).candidate_urls), 2)

    def test_opaque_special_query_is_retained_byte_for_byte(self):
        query = "utm_source=sample&X-Amz-Signature=ABcd%2F12&b=2&a=1"
        url = f"https://example.test/report?{query}"
        self.assertEqual(candidate_url_key(url), f"https://example.test/report?{query}")

    def test_malformed_and_non_http_urls_rejected_locally(self):
        for url in ("https://example.test:99999/report", "https://example.test/%XX", "https:///report", "file://example.test/report", "https://user@example.test/report"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                classify([obs(url)])

    def test_unknown_semantic_query_keys_are_retained(self):
        first = obs("https://example.test/report?topic=one&mode=full")
        second = obs("https://example.test/report?mode=full&topic=one")
        self.assertEqual(candidate_url_key(first.url), candidate_url_key(second.url))
        self.assertIn("mode=full", candidate_url_key(first.url))
        self.assertIn("topic=one", candidate_url_key(first.url))

    def test_conflicting_dated_claims_remain_separate_revisions(self):
        first = obs(claim="A fictional claim was 12.", at="2026-01-02T03:04:05Z")
        second = obs(digest="sha256:fixture-b", claim="A fictional claim was 14.", at="2026-02-03T04:05:06Z")
        result = classify([first, second])
        self.assertEqual(len(result.candidate_urls), 1)
        self.assertEqual(len(result.exact_observations), 2)
        self.assertEqual({row.claim for partition in result.exact_observations for row in partition.observations}, {first.claim, second.claim})

    def test_reordering_is_stable_and_provenance_counts_are_preserved(self):
        rows = [
            obs("https://EXAMPLE.test/report?b=2&a=1", source="source-z", capture="capture-z"),
            obs("https://example.test/report?a=1&b=2", source="source-a", capture="capture-a"),
            obs("https://example.test/other", source="source-c", capture="capture-c"),
        ]
        forward = classify(rows)
        reverse = classify(reversed(rows))
        self.assertEqual(forward, reverse)
        self.assertEqual(sum(len(part.observations) for part in forward.candidate_urls), len(rows))
        self.assertEqual(sum(len(part.observations) for part in forward.exact_observations), len(rows))
        self.assertEqual(sum(len(part.observations) for part in forward.content_clusters), len(rows))
        self.assertEqual({row.source_id for part in forward.exact_observations for row in part.observations}, {row.source_id for row in rows})

    def test_missing_digests_are_unresolved_singletons(self):
        rows = [obs(digest=""), obs(digest=None), obs(digest="   ")]
        result = classify(rows)
        self.assertEqual(result.content_clusters, ())
        self.assertEqual(len(result.unresolved_content), 3)
        self.assertCountEqual(result.unresolved_content, rows)

    def test_missing_source_never_merges_exact_observations(self):
        rows = [obs(source=""), obs(source=None), obs(source="  ")]
        result = classify(rows)
        self.assertEqual(len(result.exact_observations), 3)
        self.assertEqual(sum(len(part.observations) for part in result.exact_observations), 3)

    def test_missing_capture_never_merges_exact_observations(self):
        rows = [obs(capture=""), obs(capture=None), obs(capture="  ")]
        result = classify(rows)
        self.assertEqual(len(result.exact_observations), 3)
        self.assertEqual(sum(len(part.observations) for part in result.exact_observations), 3)

    def test_separate_captures_remain_distinct_but_known_digest_clusters(self):
        first = obs(capture="capture-one")
        second = obs(capture="capture-two")
        result = classify([first, second])
        self.assertEqual(len(result.exact_observations), 2)
        self.assertEqual(len(result.content_clusters), 1)
        self.assertCountEqual(result.content_clusters[0].observations, [first, second])

    def test_uppercase_and_mixed_case_tracking_keys_are_retained(self):
        for key in ("UTM_SOURCE", "Utm_Source"):
            url = f"https://example.test/report?{key}=sample&b=2&a=1"
            self.assertIn(f"{key}=sample", candidate_url_key(url))

    def test_empty_query_delimiter_is_distinct_with_and_without_fragment(self):
        self.assertNotEqual(candidate_url_key("https://example.test/report?"), candidate_url_key("https://example.test/report"))
        self.assertNotEqual(candidate_url_key("https://example.test/report?#part"), candidate_url_key("https://example.test/report#part"))

    def test_repeated_case_variant_query_fields_keep_raw_order(self):
        first = "https://example.test/report?UTM_SOURCE=one&UTM_SOURCE=two"
        second = "https://example.test/report?UTM_SOURCE=two&UTM_SOURCE=one"
        self.assertNotEqual(candidate_url_key(first), candidate_url_key(second))

    def test_reserved_percent_encoded_path_distinctions_remain(self):
        self.assertNotEqual(candidate_url_key("https://example.test/a%2Fb"), candidate_url_key("https://example.test/a/b"))

    def test_unresolved_rows_and_all_partitions_are_stable_with_multiplicity(self):
        rows = [obs(source=None, digest=None), obs(source=None, digest=None), obs(source="known", digest="sha256:known")]
        first = classify(rows)
        second = classify(reversed(rows))
        self.assertEqual(first, second)
        self.assertEqual(len(first.unresolved_content), 2)
        self.assertEqual(len(first.exact_observations), 3)
        self.assertEqual(sum(len(part.observations) for part in first.candidate_urls), len(rows))
        self.assertEqual(sum(len(part.observations) for part in first.exact_observations), len(rows))
        self.assertEqual(sum(len(part.observations) for part in first.content_clusters) + len(first.unresolved_content), len(rows))


if __name__ == "__main__":
    unittest.main()
