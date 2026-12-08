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

    def test_mg02_adjacent_recall_needs_no_tags(self):
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving was at Matt's house.", session="nov26")
            meal = m.remember("We ate turkey, stuffing, and potatoes.", session="nov26")
            hits = m.recall("What dishes did we have at Thanksgiving?")
            self.assertEqual([h.id for h in hits], [anchor, meal])
            self.assertIsNone(hits[0].neighbor_of)
            self.assertEqual(hits[1].neighbor_of, anchor)
            self.assertIn("neighbor_of=memory", m.evidence("Thanksgiving"))

    def test_mg02_can_disable_context(self):
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving at Matt's.", session="nov26")
            m.remember("Turkey and stuffing were served.", session="nov26")
            self.assertEqual([h.id for h in m.recall("Thanksgiving", include_neighbors=False)], [anchor])

    def test_mg02_no_cross_session_or_blank_session(self):
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving at Matt's.", session="nov26")
            m.remember("Unrelated details.", session="dec07")
            self.assertEqual([h.id for h in m.recall("Thanksgiving")], [anchor])
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving at Matt's.")
            m.remember("Unrelated details.")
            self.assertEqual([h.id for h in m.recall("Thanksgiving")], [anchor])

    def test_mg02_one_hop_only(self):
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving was at Matt's.", session="nov26")
            neighbor = m.remember("Turkey and pie were served.", session="nov26")
            m.remember("The cars needed gas.", session="nov26")
            self.assertEqual([h.id for h in m.recall("Thanksgiving")], [anchor, neighbor])

    def test_mg02_temporal_filter_applies_to_context(self):
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving in November.", session="s", valid_on="2026-11-26")
            m.remember("Dinner next week is pizza.", session="s", valid_on="2026-12-07")
            self.assertEqual([h.id for h in m.recall("Thanksgiving", on_date="2026-11-26")], [anchor])
            self.assertEqual([h.id for h in m.recall("Thanksgiving")], [anchor])

    def test_mg02_correction_is_not_resurrected_as_context(self):
        with MiniGemma(":memory:") as m:
            anchor = m.remember("Thanksgiving was at Matt's.", session="s")
            old = m.remember("We ate pizza.", session="s")
            revised = m.remember("We ate turkey.", session="s", supersedes=old)
            hits = m.recall("Thanksgiving")
            self.assertEqual([h.id for h in hits], [anchor, revised])
            self.assertNotIn(old, [h.id for h in hits])

    def test_mg02_direct_matches_come_first(self):
        with MiniGemma(":memory:") as m:
            a = m.remember("Thanksgiving at Matt's.", session="s")
            b = m.remember("Turkey and potatoes were served.", session="s")
            c = m.remember("Thanksgiving was lovely.", session="t")
            hits = m.recall("Thanksgiving")
            self.assertEqual({h.id for h in hits[:2]}, {a, c})
            self.assertEqual(hits[2].id, b)
            self.assertEqual(hits[2].neighbor_of, a)

if __name__ == "__main__":
    unittest.main()
