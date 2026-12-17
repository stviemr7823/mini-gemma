"""MG05 contract tests: source-first continuity and conservative LM handoff."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mg05_chat import (Continuity, completion, likely_observation,
                       request_as_statement, trivial_greeting)


class MG05Tests(unittest.TestCase):
    def test_request_worded_as_statement_stays_in_transcript_and_old_noise_backfills(self):
        self.assertTrue(request_as_statement("I was wondering if you could tell me about my day."))
        self.assertFalse(likely_observation("Let's see what we remember about Thanksgiving dinner."))
        with Continuity(":memory:") as chat:
            chat.record_turn("current", "user", "I was wondering if Matt is home.")
            self.assertEqual(chat.db.execute("SELECT count(*) FROM memories").fetchone()[0], 0)
            self.assertEqual(len(chat.recent("current")), 1)
            for n in range(8):
                chat.note("old", f"I was wondering if Matt knew item {n}.")
            useful = chat.note("old", "Matt is my brother and lives in Saint Michael; "
                               "we discussed his home in our family history.")
            first_six = chat.memory.recall("Matt", limit=6, include_neighbors=False,
                                           association_hops=0)
            self.assertNotIn(useful, [m.id for m in first_six])
            _, evidence = chat.prompt("Matt", session="new", association_hops=0)
            self.assertIn("Saint Michael", evidence)
            self.assertNotIn("I was wondering if Matt", evidence)

    def test_automatic_index_only_user_statements(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("s1", "user", "Matt is my brother.")
            chat.record_turn("s1", "assistant", "Matt owns a violin.")
            chat.record_turn("s1", "user", "What does Matt own?")
            assert [m.text for m in chat.memory.recall("Matt", association_hops=0)] == ["Matt is my brother."]
            self.assertEqual(len(chat.recent("s1")), 3)

    def test_short_term_history_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "world.sqlite3"
            with Continuity(db) as chat:
                chat.record_turn("s1", "user", "I compose classical music.")
                chat.record_turn("s1", "assistant", "Understood.")
                chat.record_turn("s2", "user", "What do I compose?")
            with Continuity(db) as chat:
                messages, evidence = chat.prompt("What do I compose?", session="s2", association_hops=0)
                self.assertIn("classical music", evidence)
                self.assertEqual([m["role"] for m in messages], ["system", "user", "user"])
                self.assertIn("What do I compose?", messages[-1]["content"])
                self.assertEqual(len(chat.recent("s1")), 2)

    def test_never_index_assistant_answers_or_questions(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("s", "assistant", "Thanksgiving dinner was in Duluth.")
            chat.record_turn("s", "user", "Was Thanksgiving dinner in Duluth?")
            self.assertEqual(chat.memory.recall("Duluth"), [])
            self.assertEqual(len(chat.recent("s")), 2)

    def test_manual_date_and_no_false_temporal_reuse(self):
        with Continuity(":memory:") as chat:
            chat.note("day1", "Dinner tonight is pizza.", valid_on="2026-12-06")
            chat.note("day2", "Dinner tonight is pasta.", valid_on="2026-12-07")
            _, evidence = chat.prompt("Dinner tonight?", session="day2", on_date="2026-12-07")
            self.assertIn("pasta", evidence)
            self.assertNotIn("pizza", evidence)

    def test_association_is_labeled_not_promoted_to_fact(self):
        with Continuity(":memory:") as chat:
            chat.note("s1", "We held Thanksgiving at my brother's house.")
            chat.note("s2", "My brother owns a violin.")
            chat.note("s3", "The violin was repaired in Duluth.")
            messages, evidence = chat.prompt("Where was Thanksgiving?", session="s4", association_hops=2)
            self.assertIn("association_path=", evidence)
            self.assertIn("Do not treat an association path as proof", messages[0]["content"])

    def test_salutation_with_vocative_is_not_long_term_memory(self):
        self.assertTrue(trivial_greeting("Hello, mini-gemma"))
        self.assertTrue(trivial_greeting("Hi there!"))
        self.assertFalse(likely_observation("Hello, mini-gemma"))
        self.assertTrue(likely_observation("Hello, I moved to Boston."))
        with Continuity(":memory:") as chat:
            chat.record_turn("s1", "user", "Hello, mini-gemma")
            chat.record_turn("s1", "user", "Matt is my brother")
            chat.record_turn("s1", "user", "Matt lives in Saint Michael")
            _, evidence = chat.prompt("Where does my brother live?", session="s2")
            self.assertIn("Matt is my brother", evidence)
            self.assertIn("Matt lives in Saint Michael", evidence)
            self.assertNotIn("Hello, mini-gemma", evidence)
            self.assertEqual(len(chat.recent("s1")), 3)
            self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)

    def test_earlier_stored_salutations_are_omitted_from_prompt(self):
        with Continuity(":memory:") as chat:
            chat.note("s1", "Hello, mini-gemma")  # Simulate prior MG05 behavior.
            chat.note("s1", "Matt is my brother")
            chat.note("s1", "Matt lives in Saint Michael")
            _, evidence = chat.prompt("Where does my brother live?", session="s2")
            self.assertNotIn("Hello, mini-gemma", evidence)
            self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 3)
            self.assertNotIn("Hello, mini-gemma", chat.evidence("Matt"))

    def test_acks_and_questions_not_stored(self):
        self.assertFalse(likely_observation("OK"))
        self.assertFalse(likely_observation("Where was dinner?"))
        self.assertFalse(likely_observation("Where was dinner"))
        self.assertTrue(likely_observation("We had dinner in Saint Michael."))

    def test_http_remote_rejected_before_network(self):
        with self.assertRaises(ValueError):
            completion([{"role": "user", "content": "hello"}],
                       url="http://example.com/v1/chat/completions", model="x")

    def test_lm_completion_request_shape(self):
        class StubResponse:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                pass
            def read(self):
                return b'{"choices":[{"message":{"content":"Hello"}}]}'
        with patch("mg05_chat.urlopen", return_value=StubResponse()) as mocked:
            answer = completion([{"role": "user", "content": "hi"}],
                                url="http://127.0.0.1:8080/v1/chat/completions", model="local")
            self.assertEqual(answer, "Hello")
            sent = mocked.call_args.args[0]
            self.assertEqual(__import__("json").loads(sent.data)["model"], "local")


if __name__ == "__main__":
    unittest.main()

