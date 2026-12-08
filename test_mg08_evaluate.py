"""MG08: offline extended-conversation evaluation contract tests."""
import tempfile
import unittest
from pathlib import Path

from mg05_chat import Continuity
from mg08_evaluate import PROBES, assess, run, seed_world, selected_sources


class MG08Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run(scale=1)

    def case(self, name, hops):
        return next(r for r in self.report["runs"][str(hops)]
                    if r["case"] == name)

    def test_full_corpus_and_not_a_user_database(self):
        self.assertEqual(self.report["sessions"], 60)
        self.assertEqual(self.report["user_turns"], 600)
        self.assertEqual(self.report["assistant_turns"], 600)
        self.assertGreater(self.report["memory_records"], 400)
        self.assertGreater(self.report["sqlite_bytes"], 0)

    def test_assoc_gain_and_known_noise(self):
        self.assertEqual([self.case("thanksgiving-chain", h)["required_found"]
                          for h in (0, 1, 2)], [1, 2, 3])
        self.assertGreater(self.case("thanksgiving-chain", 2)["known_noise"], 0)

    def test_transcript_question_recovered_not_accepted_as_fact(self):
        for h in (0, 1, 2):
            self.assertEqual(self.case("oslo-question", h)["required_found"], 1)
        with Continuity(":memory:") as chat:
            refs = seed_world(chat)
            self.assertEqual(refs["oslo_question"][0], "transcript")
            packet = chat.evidence("What did I say about Oslo?")
            self.assertIn("unqualified=true", packet)
            self.assertIn(refs["oslo_question"], selected_sources(packet))

    def test_correction_and_strict_date(self):
        for h in (0, 1, 2):
            self.assertEqual(self.case("workshop-correction", h)["required_found"], 1)
            self.assertEqual(self.case("workshop-correction", h)["known_noise"], 0)
            self.assertEqual(self.case("strict-dinner", h)["required_found"], 1)
            self.assertEqual(self.case("strict-dinner", h)["known_noise"], 0)

    def test_assistant_only_and_unknown_topics_abstain(self):
        for h in (0, 1, 2):
            for name in ("assistant-only", "unknown-topic", "future-dinner"):
                self.assertTrue(self.case(name, h)["empty_ok"])

    def test_known_lexical_limit_documented_not_hidden(self):
        self.assertEqual(self.case("recital-alias", 2)["required_found"], 0)
        self.assertEqual(self.case("recital-alias", 2)["missing"], ("recital",))

    def test_prompt_and_evidence_are_bounded(self):
        for h in (0, 1, 2):
            for record in self.report["runs"][str(h)]:
                self.assertLessEqual(record["evidence_chars"], 1800)
                self.assertGreater(record["prompt_chars"], record["evidence_chars"])

    def test_disk_reopen_preserves_transcript_and_source_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.sqlite3"
            with Continuity(db) as chat:
                refs = seed_world(chat)
            with Continuity(db) as chat:
                oslo = next(p for p in PROBES if p.name == "oslo-question")
                data = assess(chat, refs, oslo, hops=1)
                self.assertEqual(data["required_found"], 1)
                n_user = chat.db.execute("SELECT count(*) FROM conversation_turns WHERE role='user'").fetchone()[0]
                self.assertEqual(n_user, 600)

    def test_scale_validation(self):
        with Continuity(":memory:") as chat:
            with self.assertRaises(ValueError):
                seed_world(chat, scale=0)


if __name__ == "__main__":
    unittest.main()
