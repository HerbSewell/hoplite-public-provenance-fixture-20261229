import hashlib
import unittest

from line_assembly import (
    Chunk,
    DisplayDigestExpectation,
    DisplayPolicy,
    FileIdentity,
    NumberedRow,
    OriginalByteEvidence,
    ResultStatus,
    assemble,
)


ID = FileIdentity("fiction-file-17", "fiction-version-4", "fiction-generation-2", "sample.py")
POLICY = DisplayPolicy("utf-8", "LF", False)


def implicit(capture, first, *lines, identity=ID, total=3):
    return Chunk(identity, total, capture, first_line=first, rendered_lines=tuple(lines))


def run(chunks, *, identity=ID, total=3, policy=POLICY, evidence=OriginalByteEvidence(), digest=None):
    return assemble(identity, total, chunks, policy, evidence, digest)


class LineAssemblyTests(unittest.TestCase):
    def test_full_numbered_text_preserves_indentation_trailing_and_blank_whitespace(self):
        rows = tuple(NumberedRow(i + 1, value) for i, value in enumerate(("  indented", "tail  ", "", " \t")))
        result = run([Chunk(ID, 4, "fiction-capture-1", numbered_rows=rows)], total=4,
                     policy=DisplayPolicy("utf-8", "CRLF", True))
        self.assertEqual(result.status, ResultStatus.COMPLETE)
        self.assertEqual(result.normalized_text, "  indented\ntail  \n\n \t\n")
        self.assertEqual(result.covered_indices, (1, 2, 3, 4))
        self.assertEqual(result.normalized_sha256, hashlib.sha256(result.normalized_text.encode()).hexdigest())

    def test_out_of_order_and_exact_overlap(self):
        result = run([implicit("fiction-capture-b", 2, "two", "three"),
                      implicit("fiction-capture-a", 1, "one", "two")])
        self.assertEqual(result.status, ResultStatus.COMPLETE)
        self.assertEqual(result.normalized_text, "one\ntwo\nthree")
        self.assertEqual(result.covered_indices, (1, 2, 3))
        self.assertEqual(len([p for p in result.provenance if p.line_number == 2]), 2)

    def test_duplicate_identical_chunk_deduplicates_content_preserves_occurrences(self):
        chunk = implicit("fiction-capture-repeat", 1, "one", "two", "three")
        result = run([chunk, chunk])
        self.assertEqual(result.status, ResultStatus.COMPLETE)
        self.assertEqual(result.covered_indices, (1, 2, 3))
        self.assertEqual([c.occurrence for c in result.captures], [1, 2])
        self.assertEqual(len(result.provenance), 6)

    def test_conflicting_overlap_is_held_without_chosen_text_or_hash(self):
        result = run([implicit("fiction-capture-a", 1, "one", "claimed"),
                      implicit("fiction-capture-b", 2, "different", "three")])
        self.assertEqual(result.status, ResultStatus.HOLD)
        self.assertEqual(result.conflict_indices, (2,))
        self.assertIsNone(result.normalized_text)
        self.assertIsNone(result.normalized_sha256)
        self.assertEqual({p.text for p in result.provenance if p.line_number == 2}, {"claimed", "different"})

    def test_missing_first_middle_and_last_report_exact_gaps(self):
        for chunks, expected in [
            ([implicit("fiction-capture-x", 2, "two", "three")], (1,)),
            ([implicit("fiction-capture-x", 1, "one"), implicit("fiction-capture-y", 3, "three")], (2,)),
            ([implicit("fiction-capture-x", 1, "one", "two")], (3,)),
        ]:
            with self.subTest(expected=expected):
                result = run(chunks)
                self.assertEqual(result.status, ResultStatus.HOLD)
                self.assertEqual(result.gap_indices, expected)
                self.assertIsNone(result.normalized_text)

    def test_same_filename_different_exact_identity_is_held(self):
        other = FileIdentity("fiction-file-99", "fiction-version-4", "fiction-generation-2", "sample.py")
        result = run([implicit("fiction-capture-a", 1, "one", identity=ID),
                      implicit("fiction-capture-b", 2, "two", "three", identity=other)])
        self.assertEqual(result.status, ResultStatus.HOLD)
        self.assertIsNone(result.normalized_sha256)

    def test_mixed_versions_generation_and_unknown_identity_are_held(self):
        for other in (FileIdentity(ID.file_id, "fiction-version-new", ID.generation, ID.filename),
                      FileIdentity(ID.file_id, ID.version_id, "fiction-generation-new", ID.filename),
                      FileIdentity(None, ID.version_id, ID.generation, ID.filename)):
            with self.subTest(other=other):
                result = run([implicit("fiction-capture-a", 1, "one", identity=ID),
                              implicit("fiction-capture-b", 2, "two", "three", identity=other)])
                self.assertEqual(result.status, ResultStatus.HOLD)

    def test_inconsistent_total_bad_start_disagreement_and_bad_rows_are_invalid(self):
        cases = [
            [implicit("fiction-capture-a", 1, "one", "two", "three"),
             Chunk(ID, 4, "fiction-capture-b", first_line=1, rendered_lines=("one",))],
            [Chunk(ID, 3, "fiction-capture-a", first_line=True, rendered_lines=("one",))],
            [Chunk(ID, 3, "fiction-capture-a", first_line=1,
                   numbered_rows=(NumberedRow(2, "one"),))],
            [Chunk(ID, 3, "fiction-capture-a", numbered_rows=(NumberedRow(True, "one"),))],
            [Chunk(ID, 3, "fiction-capture-a", numbered_rows=(NumberedRow(4, "four"),))],
        ]
        for chunks in cases:
            with self.subTest(chunks=chunks):
                self.assertEqual(run(chunks).status, ResultStatus.INVALID)

    def test_blank_marker_requires_declared_policy_and_never_strips_whitespace(self):
        chunk = implicit("fiction-capture-a", 1, "⟪BLANK⟫", "  ", "tail ")
        held = run([chunk], policy=DisplayPolicy("utf-8", "LF", False, "⟪BLANK⟫", False))
        self.assertEqual(held.status, ResultStatus.HOLD)
        complete = run([chunk], policy=DisplayPolicy("utf-8", "LF", False, "⟪BLANK⟫", True))
        self.assertEqual(complete.status, ResultStatus.COMPLETE)
        self.assertEqual(complete.normalized_text, "\n  \ntail ")
        self.assertEqual(complete.provenance[0].rendered_text, "⟪BLANK⟫")
        self.assertEqual(complete.provenance[0].text, "")
        self.assertEqual(run([implicit("fiction-capture-a", 1, " ", "\t", "x")]).normalized_text,
                         " \n\t\nx")

    def test_unknown_original_metadata_stays_separate_from_display_policy(self):
        evidence = OriginalByteEvidence("unavailable", None, None, None)
        result = run([implicit("fiction-capture-a", 1, "one", "two", "three")], evidence=evidence)
        self.assertEqual(result.status, ResultStatus.COMPLETE)
        self.assertEqual(result.normalization, "unicode-preserving; display line separators mapped to LF; UTF-8; no Unicode normalization")
        self.assertEqual(result.original_byte_evidence, evidence)
        self.assertIsNone(result.original_byte_evidence.encoding)
        self.assertIsNone(result.original_byte_evidence.newline)
        self.assertIsNone(result.original_byte_evidence.terminal_newline)
        self.assertIsNotNone(result.normalized_sha256)
        known = OriginalByteEvidence("provider-claimed", "unknown-original-codec", "CRLF", True)
        with_metadata = run([implicit("fiction-capture-a", 1, "one", "two", "three")], evidence=known)
        self.assertEqual(with_metadata.original_byte_evidence, known)
        self.assertEqual(with_metadata.normalization, result.normalization)
        held = run([implicit("fiction-capture-a", 1, "one", "two", "three")],
                   policy=DisplayPolicy("utf-8", "LF", None), evidence=evidence)
        self.assertEqual(held.status, ResultStatus.HOLD)
        self.assertIsNone(held.normalized_sha256)

    def test_explicit_terminal_newline_hash_is_exact(self):
        text = "one\ntwo\nthree\n"
        result = run([implicit("fiction-capture-a", 1, "one", "two", "three")],
                     policy=DisplayPolicy("utf-8", "LF", True),
                     digest=DisplayDigestExpectation("sha256", hashlib.sha256(text.encode()).hexdigest()))
        self.assertEqual(result.status, ResultStatus.COMPLETE)
        self.assertEqual(result.normalized_text, text)
        self.assertEqual(result.display_digest_status, "verified")

    def test_unicode_combining_nbsp_and_non_ascii_are_preserved_malformed_surrogate_invalid(self):
        text = "e\u0301 雪"
        result = run([implicit("fiction-capture-a", 1, text, "two", "three")])
        self.assertEqual(result.status, ResultStatus.COMPLETE)
        self.assertEqual(result.normalized_text.split("\n")[0], text)
        malformed = run([implicit("fiction-capture-a", 1, "\ud800", "two", "three")])
        self.assertEqual(malformed.status, ResultStatus.INVALID)
        ambiguous = run([implicit("fiction-capture-a", 1, "one", "two", "three")],
                        policy=DisplayPolicy(None, "LF", False))
        self.assertEqual(ambiguous.status, ResultStatus.HOLD)

    def test_claimed_source_hash_is_never_verified_but_display_expectation_is_distinct(self):
        text = "one\ntwo\nthree"
        display_hash = hashlib.sha256(text.encode()).hexdigest()
        result = run([implicit("fiction-capture-a", 1, "one", "two", "three")],
                     evidence=OriginalByteEvidence(provider_source_sha256_claim="a" * 64),
                     digest=DisplayDigestExpectation("sha256", display_hash))
        self.assertEqual(result.provider_source_sha256_status, "unverified")
        self.assertEqual(result.provider_source_sha256_claim, "a" * 64)
        self.assertEqual(result.display_digest_status, "verified")
        self.assertEqual(result.display_digest_expectation.hexdigest, display_hash)

    def test_duplicate_capture_conflicting_payload_and_missing_capture_are_held(self):
        conflicting_id = run([implicit("fiction-capture-a", 1, "one", "two", "three"),
                              implicit("fiction-capture-a", 1, "one", "changed", "three")])
        self.assertEqual(conflicting_id.status, ResultStatus.HOLD)
        missing_id = run([implicit(None, 1, "one", "two", "three")])
        self.assertEqual(missing_id.status, ResultStatus.HOLD)

    def test_zero_line_file_and_nonempty_contradiction(self):
        identity = FileIdentity("fiction-empty", "fiction-version-1", "fiction-generation-1", "empty.txt")
        empty = run([], identity=identity, total=0, policy=DisplayPolicy("utf-8", "LF", False))
        self.assertEqual(empty.status, ResultStatus.COMPLETE)
        self.assertEqual(empty.normalized_text, "")
        self.assertEqual(empty.covered_indices, ())
        contradiction = run([Chunk(identity, 0, "fiction-capture-empty", first_line=1,
                                   rendered_lines=("not-empty",))], identity=identity, total=0)
        self.assertEqual(contradiction.status, ResultStatus.INVALID)

    def test_repeated_input_is_stable_and_digest_mismatch_is_not_verified(self):
        chunks = [implicit("fiction-capture-stable", 1, "one", "two", "three")]
        digest = DisplayDigestExpectation("sha256", "0" * 64)
        first, second = run(chunks, digest=digest), run(chunks, digest=digest)
        self.assertEqual(first, second)
        self.assertEqual(first.display_digest_status, "mismatch")

    def test_boolean_total_and_unknown_capture_identity_classifications(self):
        self.assertEqual(run([], total=True).status, ResultStatus.INVALID)
        unknown = Chunk(None, 3, "fiction-capture-a", first_line=1, rendered_lines=("one", "two", "three"))
        self.assertEqual(run([unknown]).status, ResultStatus.HOLD)


if __name__ == "__main__":
    unittest.main()
