"""Mini Gemma: source-first conversational memory with bounded evidence.

Python standard library only. Requires SQLite compiled with FTS5 (the usual build).
No language model is used by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
import re
import sqlite3
from typing import Iterable

# Question grammar, not a comprehensive language model.
_STOP = frozenset("""
    a an and are as at be been by can could did do does for from had has have
    how i in is it me my of on or our should that the their them there these
    they this those to was we were what when where which who why will with
    would you your about tell told say said know remember please today tomorrow
    yesterday now currently already something anything
""".split())
_WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    observed_at: str
    session: str
    valid_on: str | None
    tags: tuple[str, ...]
    neighbor_of: int | None = None  # Weak session adjacency, not a semantic claim.


class MiniGemma:
    def __init__(self, database: str | Path = "mini_gemma.sqlite3") -> None:
        self.db = sqlite3.connect(str(database))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY,
                observed_at TEXT NOT NULL,
                session TEXT NOT NULL DEFAULT '',
                valid_on TEXT,
                text TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                supersedes INTEGER REFERENCES memories(id)
            );
            CREATE INDEX IF NOT EXISTS ix_supersedes ON memories(supersedes);
            CREATE INDEX IF NOT EXISTS ix_session ON memories(session, id);
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                USING fts5(text, tags, tokenize='porter unicode61');
        """)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> MiniGemma:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _date(value: date | str | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, date):
            return value.isoformat()
        return date.fromisoformat(value).isoformat()

    @staticmethod
    def _terms(text: str) -> list[str]:
        # Quoting terms later makes FTS queries safe even for arbitrary input.
        return list(dict.fromkeys(
            word.casefold() for word in _WORDS.findall(text)
            if len(word) > 1 and word.casefold() not in _STOP
        ))[:12]

    @staticmethod
    def _memory(row: sqlite3.Row, neighbor_of: int | None = None) -> Memory:
        return Memory(
            id=row["id"], text=row["text"], observed_at=row["observed_at"],
            session=row["session"], valid_on=row["valid_on"],
            tags=tuple(x for x in row["tags"].split(" | ") if x),
            neighbor_of=neighbor_of,
        )

    def remember(
        self, text: str, *, session: str = "", tags: Iterable[str] = (),
        valid_on: date | str | None = None, supersedes: int | None = None,
        observed_at: str | None = None,
    ) -> int:
        """Append an original observation; optionally correct an older record."""
        if not text.strip():
            raise ValueError("Cannot store empty evidence")
        when = observed_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        tag_text = " | ".join(dict.fromkeys(
            t.strip().casefold() for t in tags if t.strip()
        ))
        with self.db:
            cur = self.db.execute(
                "INSERT INTO memories(observed_at,session,valid_on,text,tags,supersedes) "
                "VALUES(?,?,?,?,?,?)",
                (when, session, self._date(valid_on), text.strip(), tag_text, supersedes),
            )
            record_id = int(cur.lastrowid)
            self.db.execute(
                "INSERT INTO memory_fts(rowid,text,tags) VALUES(?,?,?)",
                (record_id, text.strip(), tag_text),
            )
        return record_id

    def recall(
        self, question: str, *, limit: int = 8,
        on_date: date | str | None = None,
        hints: Iterable[str] = (), include_neighbors: bool = True,
    ) -> list[Memory]:
        """Search all unsuperseded source observations. No LM or recency cutoff.

        on_date is an EXPLICIT strict filter on the event/plan date. Do not
        infer it from the timestamp of the conversation.
        hints can be referents supplied by a caller (e.g. 'John' for 'he').
        include_neighbors adds at most one adjacent record on each side of
        a direct hit, within the same NONEMPTY session. These are weak
        contextual candidates, not independent keyword matches.
        """
        terms = self._terms(" ".join([*hints, question]))
        if not terms or limit <= 0:
            return []
        match = " OR ".join('"' + word.replace('"', '""') + '"' for word in terms)
        day = self._date(on_date)
        rows = self.db.execute("""
            SELECT m.*, bm25(memory_fts, 1.0, 3.0) AS relevance
            FROM memory_fts
            JOIN memories AS m ON m.id = memory_fts.rowid
            WHERE memory_fts MATCH ?
              AND (? IS NULL OR m.valid_on = ?)
              AND NOT EXISTS (
                  SELECT 1 FROM memories newer WHERE newer.supersedes = m.id
              )
            ORDER BY relevance ASC, m.id DESC
            LIMIT ?
        """, (match, day, day, limit)).fetchall()
        direct = [self._memory(r) for r in rows]
        if not include_neighbors or len(direct) >= limit:
            return direct

        # Context is derived at query time; no inferred facts or graph edges
        # are stored. Direct evidence always takes priority over neighbors.
        found = list(direct)
        seen = {m.id for m in direct}
        for anchor in direct:
            if not anchor.session:
                continue  # Never connect unrelated records with blank sessions.
            for op, order in (("<", "DESC"), (">", "ASC")):
                row = self.db.execute(f"""
                    SELECT m.* FROM memories AS m
                    WHERE m.session = ? AND m.id {op} ?
                      AND (? IS NULL OR m.valid_on = ?)
                      AND NOT EXISTS (
                          SELECT 1 FROM memories AS newer
                          WHERE newer.supersedes = m.id
                      )
                    ORDER BY m.id {order} LIMIT 1
                """, (anchor.session, anchor.id, day, day)).fetchone()
                if row is None or row["id"] in seen:
                    continue
                # Never associate two contradictory explicit event dates.
                if (anchor.valid_on and row["valid_on"]
                        and anchor.valid_on != row["valid_on"]):
                    continue
                seen.add(row["id"])
                found.append(self._memory(row, neighbor_of=anchor.id))
                if len(found) >= limit:
                    return found
        return found

    def recent(self, session: str, *, limit: int = 3) -> list[Memory]:
        """Small conversational window, never substituted for historical search."""
        if limit <= 0:
            return []
        rows = self.db.execute("""
            SELECT * FROM memories AS m
            WHERE session = ? AND NOT EXISTS (
                SELECT 1 FROM memories newer WHERE newer.supersedes = m.id
            )
            ORDER BY id DESC LIMIT ?
        """, (session, limit)).fetchall()
        return [self._memory(r) for r in reversed(rows)]

    def evidence(
        self, question: str, *, max_chars: int = 2200, limit: int = 8,
        on_date: date | str | None = None, hints: Iterable[str] = (),
        include_neighbors: bool = True,
    ) -> str:
        """Compact, attributed evidence packet for an optional LM.

        max_chars is a character cap, NOT a guaranteed tokenizer-specific cap.
        """
        if max_chars < 80:
            raise ValueError("Evidence allowance must be at least 80 characters")
        result: list[str] = []
        used = 0
        for m in self.recall(
            question, limit=limit, on_date=on_date, hints=hints,
            include_neighbors=include_neighbors,
        ):
            header = f"[memory {m.id}; session={m.session!r}; observed={m.observed_at}"
            if m.valid_on:
                header += f"; valid_on={m.valid_on}"
            if m.neighbor_of is not None:
                header += f"; neighbor_of=memory {m.neighbor_of}"
            header += "]\n"
            chunk = header + m.text + "\n"
            separator = 1 if result else 0
            remaining = max_chars - used - separator
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                if result:
                    continue  # preserve whole quotations where possible
                chunk = (chunk[:remaining - 1] + "…") if remaining > 1 else ""
            result.append(chunk)
            used += len(chunk) + separator
            if used >= max_chars:
                break
        return "\n".join(result)


if __name__ == "__main__":
    # A miniature demonstration; uses an in-memory SQLite database.
    with MiniGemma(":memory:") as gemma:
        gemma.remember("Thanksgiving was at Matt's house in Saint Michael.",
                       session="nov26")
        gemma.remember("We ate turkey, stuffing, and mashed potatoes.",
                       session="nov26")
        gemma.remember("Dinner tonight is pasta.", tags=["dinner"],
                       valid_on="2026-12-07", session="dec07")
        for question in ("What did we eat at Thanksgiving?", "Where was Thanksgiving?"):
            print("\nQUESTION:", question)
            print(gemma.evidence(question))
        print("\nTODAY'S DINNER:")
        print(gemma.evidence("What is dinner?", on_date="2026-12-07"))
