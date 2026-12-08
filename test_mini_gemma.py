"""Standard-library tests for Mini Gemma. Run: python -m unittest -v test_mini_gemma"""
import tempfile
import unittest
from pathlib import Path
from mini_gemma import MiniGemma


class MiniGemmaTests(unittest.TestCase):
    def test_store_reopen_and_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.sqlite3"
            with MiniGemma(path) as m:
                record = m.remember("John took the train to Duluth.", session="s1")
            with MiniGemma(path) as m:
                found = m.recall("What did John do?")
                self.assertEqual([f.id for f in found], [record])
                self.assertEqual(found[0].text, "John took the train to Duluth.")
                self.assertEqual(found[0].session, "s1")

    def test_tags_act_as_light_associations(self):
        with MiniGemma(":memory:") as m:
            m.remember("Turkey and mashed potatoes were served.", tags=["Thanksgiving"])
            self.assertIn("Turkey", m.evidence("Thanksgiving"))

    def test_strict_event_date(self):
        with MiniGemma(":memory:") as m:
            m.remember("Pizza for dinner", valid_on="2026-12-06")
            m.remember("Pasta for dinner", valid_on="2026-12-07")
            actual = m.evidence("dinner", on_date="2026-12-07")
            self.assertIn("Pasta", actual)
            self.assertNotIn("Pizza", actual)
            self.assertEqual(m.recall("dinner", on_date="2026-12-08"), [])

    def test_correction_keeps_history_but_hides_old_answer(self):
        with MiniGemma(":memory:") as m:
            old = m.remember("Meeting is on Monday", tags=["meeting"])
            new = m.remember("Meeting is on Tuesday", tags=["meeting"], supersedes=old)
            self.assertEqual([hit.id for hit in m.recall("meeting")], [new])
            self.assertEqual(m.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)

    def test_hints_support_pronouns(self):
        with MiniGemma(":memory:") as m:
            m.remember("John is taking piano lessons")
            self.assertEqual(m.recall("What is he doing?"), [])
            self.assertEqual(len(m.recall("What is he doing?", hints=["John"])), 1)

    def test_evidence_cap(self):
        with MiniGemma(":memory:") as m:
            for i in range(10):
                m.remember("topic " + str(i) + " detail " + "z" * 150)
            self.assertLessEqual(len(m.evidence("topic", max_chars=430)), 430)

if __name__ == "__main__":
    unittest.main()
