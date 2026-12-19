"""MG07: raw transcript remains durable; its search index is rebuildable."""
import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mg05_chat import Continuity, main, mixed_observation


class MG07Tests(unittest.TestCase):
    def test_mixed_turn_complements_admitted_memory_without_becoming_fact(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("old", "user", "I work Tuesday through Thursday; can you remind me?")
            chat.record_turn("old", "user", "My workplace is the library.")
            self.assertEqual(mixed_observation("I work Tuesday through Thursday; can you remind me?"),
                             "I work Tuesday through Thursday")
            self.assertEqual(chat.db.execute("SELECT count(*) FROM memories").fetchone()[0], 1)
            evidence = chat.evidence("What is my work schedule at the library?", exclude_session="new")
            self.assertIn("My workplace is the library.", evidence)
            self.assertIn("I work Tuesday through Thursday; can you remind me?", evidence)
            self.assertIn("candidate_clause=", evidence)
            self.assertIn("unqualified=true", evidence)
            self.assertIn("My workplace is the library.", chat.transcript_evidence("library"))

    def test_plain_questions_do_not_crowd_ordinary_evidence(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("old", "user", "I work Tuesday through Thursday; can you remind me?")
            for n in range(12):
                chat.record_turn(f"q{n}", "user", f"Do I work Tuesday or Friday, question {n}?")
            evidence = chat.evidence("What is my work schedule?", exclude_session="new")
            self.assertIn("Tuesday through Thursday", evidence)
            self.assertNotIn("or Friday", evidence)
            self.assertLessEqual(len(evidence), 1800)

    def test_unadmitted_question_can_be_recovered_without_becoming_fact(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("old", "user", "Did I say I might move to Oslo?")
            self.assertEqual(chat.db.execute("SELECT count(*) FROM memories").fetchone()[0], 0)
            messages, evidence = chat.prompt("What did I say about Oslo?", session="new")
            self.assertIn("Did I say I might move to Oslo?", evidence)
            self.assertIn("unqualified=true", evidence)
            self.assertIn("not established facts", messages[0]["content"])
            self.assertEqual(chat.db.execute("SELECT count(*) FROM memories").fetchone()[0], 0)

    def test_assistant_reply_is_not_retrieved_as_user_evidence(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("old", "assistant", "You are definitely moving to Oslo.")
            self.assertEqual(chat.transcript_evidence("Oslo"), "")
            self.assertEqual(chat.evidence("Oslo"), "")

    def test_memory_index_has_precedence(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("old", "user", "Did I say I might move to Oslo?")
            chat.record_turn("old2", "user", "I moved to Oslo in June.")
            evidence = chat.evidence("Oslo")
            self.assertIn("I moved to Oslo in June.", evidence)
            self.assertNotIn("unqualified=true", evidence)
            self.assertNotIn("Did I say", evidence)

    def test_strict_date_query_does_not_use_undated_transcript(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("prior", "user", "Will dinner be pizza tonight?")
            self.assertEqual(chat.evidence("dinner", on_date="2026-12-07"), "")

    def test_new_fts_index_backfills_prior_transcripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "world.sqlite3"
            # Simulate a pre-MG07 world containing the original durable transcript.
            with sqlite3.connect(path) as db:
                db.execute("""CREATE TABLE conversation_turns (
                    id INTEGER PRIMARY KEY, session TEXT NOT NULL,
                    role TEXT NOT NULL, text TEXT NOT NULL,
                    observed_at TEXT NOT NULL)""")
                db.execute("INSERT INTO conversation_turns(session,role,text,observed_at) VALUES (?,?,?,?)",
                           ("old", "user", "Did I ever mention the blue bicycle?", "2026-12-06T10:00:00-06:00"))
                db.execute("INSERT INTO conversation_turns(session,role,text,observed_at) VALUES (?,?,?,?)",
                           ("old", "assistant", "The bicycle was stolen.", "2026-12-06T10:01:00-06:00"))
            with Continuity(path) as chat:
                self.assertIn("blue bicycle", chat.transcript_evidence("bicycle"))
                self.assertNotIn("stolen", chat.transcript_evidence("bicycle"))

    def test_manual_rebuild_recovers_search_index_without_mutating_source(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("s", "user", "Was the picnic in Saint Cloud?")
            chat.record_turn("s", "assistant", "I do not know.")
            chat.db.execute("DELETE FROM transcript_fts")
            chat.db.commit()
            self.assertEqual(chat.transcript_evidence("picnic"), "")
            chat.rebuild_transcript_index()
            self.assertIn("picnic", chat.transcript_evidence("picnic"))
            self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0], 2)
            self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)

    def test_archive_excludes_recent_session_and_caps_evidence(self):
        with Continuity(":memory:") as chat:
            chat.record_turn("current", "user", "Did I consider Oslo?")
            chat.record_turn("prior", "user", "Did I consider Oslo in June?")
            chat.record_turn("prior", "user", "Did I consider Oslo in July?")
            _, ev = chat.prompt("What did I say about Oslo?", session="current")
            self.assertNotIn("session='current'", ev)
            self.assertIn("session='prior'", ev)
            self.assertLessEqual(len(chat.transcript_evidence("Oslo", max_chars=120)), 120)

    def test_history_command_is_readonly_even_in_live_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "world.sqlite3"
            with Continuity(db) as chat:
                chat.record_turn("old", "user", "Did we discuss a clarinet?")
            output = io.StringIO()
            args = ["mg05_chat.py", "--db", str(db), "--live", "--model", "local",
                    "--api-url", "http://127.0.0.1:8080/v1/chat/completions"]
            with (patch("sys.argv", args),
                  patch("builtins.input", side_effect=["/history clarinet", "/quit"]),
                  patch("mg05_chat.completion", side_effect=AssertionError("unexpected call")),
                  redirect_stdout(output)):
                main()
            self.assertIn("Did we discuss a clarinet?", output.getvalue())
            with Continuity(db) as chat:
                self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0], 1)
                self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()

