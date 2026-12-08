"""MG06: prompt inspection is exact, read-only, and never calls a model."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mg05_chat import Continuity, main


class MG06PromptTests(unittest.TestCase):
    def test_live_inspection_is_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "world.sqlite3"
            with Continuity(db) as chat:
                chat.note("s1", "Matt is my brother.")
                chat.note("s1", "Matt lives in Saint Michael.")
            output = io.StringIO()
            args = ["mg05_chat.py", "--db", str(db), "--session", "trial",
                    "--live", "--api-url", "http://127.0.0.1:8080/v1/chat/completions",
                    "--model", "local"]
            with (patch("sys.argv", args),
                  patch("builtins.input", side_effect=["/prompt Where does my brother live?", "/quit"]),
                  patch("mg05_chat.completion", side_effect=AssertionError("unexpected model call")),
                  redirect_stdout(output)):
                main()
            payload = output.getvalue().split("LM INPUT (inspection only; no API call):\n", 1)[1]
            messages = json.loads(payload.strip())
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            self.assertIn("Matt is my brother.", messages[0]["content"])
            self.assertIn("Matt lives in Saint Michael.", messages[0]["content"])
            self.assertEqual(messages[-1]["content"], "Where does my brother live?")
            with Continuity(db) as chat:
                self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)
                self.assertEqual(chat.db.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0], 0)

    def test_inspection_preserves_recent_context_order(self):
        with Continuity(":memory:") as chat:
            chat.note("prior", "Matt is my brother.")
            chat.record_turn("trial", "user", "Hello, mini-gemma")
            chat.record_turn("trial", "assistant", "Hello there.")
            messages, evidence = chat.prompt("Where does my brother live?", session="trial")
            self.assertIn("Matt is my brother.", evidence)
            self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
            self.assertEqual(messages[-1]["content"], "Where does my brother live?")


if __name__ == "__main__":
    unittest.main()
