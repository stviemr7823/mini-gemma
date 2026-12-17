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
from typing import Callable, Iterable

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
    association_path: tuple[int, ...] = ()  # IDs from direct hit to this record.
    association_terms: tuple[str, ...] = ()  # Shared lexical cue for each hop.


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
    def _bridge_terms(text: str) -> list[str]:
        """Only moderately specific literal words; no semantic assertions.

        A single possessive (brother's) shares the term 'brother'.
        This is intentionally not a comprehensive stemmer or entity parser.
        """
        words = (w.casefold().removesuffix("'s") for w in _WORDS.findall(text))
        return list(dict.fromkeys(
            w for w in words if len(w) >= 4 and w not in _STOP
        ))[:16]

    @staticmethod
    def _memory(
        row: sqlite3.Row, neighbor_of: int | None = None,
        association_path: tuple[int, ...] = (),
        association_terms: tuple[str, ...] = (),
    ) -> Memory:
        return Memory(
            id=row["id"], text=row["text"], observed_at=row["observed_at"],
            session=row["session"], valid_on=row["valid_on"],
            tags=tuple(x for x in row["tags"].split(" | ") if x),
            neighbor_of=neighbor_of,
            association_path=association_path,
            association_terms=association_terms,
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
        association_hops: int = 2,
    ) -> list[Memory]:
        """Search all unsuperseded source observations. No LM or recency cutoff.

        on_date is an EXPLICIT strict filter on the event/plan date. Do not
        infer it from the timestamp of the conversation.
        hints can be referents supplied by a caller (e.g. 'John' for 'he').
        include_neighbors adds at most one adjacent record on each side of
        a direct hit, within the same NONEMPTY session. These are weak
        contextual candidates, not independent keyword matches.
        association_hops permits 0, 1 or 2 lexical links across named
        sessions. Linked records are CANDIDATES, not verified inferences.
        """
        if association_hops not in (0, 1, 2):
            raise ValueError("association_hops must be 0, 1, or 2")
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
        # Keep direct matches first, then local context, then weaker
        # cross-session lexical connections. Everything is source material.
        found = list(direct)
        seen = {m.id for m in direct}
        if include_neighbors and len(found) < limit:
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
                    if (anchor.valid_on and row["valid_on"]
                            and anchor.valid_on != row["valid_on"]):
                        continue
                    seen.add(row["id"])
                    found.append(self._memory(row, neighbor_of=anchor.id))
                    if len(found) >= limit:
                        return found

        if not association_hops or len(found) >= limit:
            return found

        # Bounded breadth-first association, computed on demand. We do not
        # store speculative links or recursively expand contextual neighbors.
        # Per anchor, inspect at most 24 indexed candidates and follow at
        # most 3. Both records must have nonempty, distinct session IDs.
        frontier = [(m, (m.id,), (), m.valid_on) for m in direct if m.session]
        for _ in range(association_hops):
            upcoming = []
            for anchor, path, via, root_date in frontier:
                cues = self._bridge_terms(anchor.text)
                if not cues:
                    continue
                match_cues = " OR ".join('"' + c + '"' for c in cues)
                candidates = self.db.execute("""
                    SELECT m.* FROM memory_fts
                    JOIN memories AS m ON m.id = memory_fts.rowid
                    WHERE memory_fts MATCH ?
                      AND m.session <> '' AND m.session <> ?
                      AND (? IS NULL OR m.valid_on = ?)
                      AND NOT EXISTS (
                          SELECT 1 FROM memories AS newer
                          WHERE newer.supersedes = m.id
                      )
                    ORDER BY bm25(memory_fts) ASC, m.id DESC
                    LIMIT 24
                """, (match_cues, anchor.session, day, day)).fetchall()
                followed = 0
                for row in candidates:
                    if row["id"] in seen or row["id"] in path:
                        continue
                    if (anchor.valid_on and row["valid_on"]
                            and anchor.valid_on != row["valid_on"]):
                        continue
                    if (root_date and row["valid_on"]
                            and root_date != row["valid_on"]):
                        continue
                    # Verify literal overlap rather than trusting the
                    # FTS stemmer to establish a relationship.
                    candidate_cues = set(self._bridge_terms(row["text"]))
                    shared = next((c for c in cues if c in candidate_cues), None)
                    if shared is None:
                        continue
                    new_path = (*path, row["id"])
                    new_via = (*via, shared)
                    linked = self._memory(
                        row, association_path=new_path,
                        association_terms=new_via,
                    )
                    seen.add(row["id"])
                    found.append(linked)
                    upcoming.append((linked, new_path, new_via, root_date))
                    followed += 1
                    if len(found) >= limit:
                        return found
                    if followed >= 3:
                        break
            frontier = upcoming
            if not frontier:
                break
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
        include_neighbors: bool = True, association_hops: int = 2,
        accept: Callable[[Memory], bool] | None = None,
    ) -> str:
        """Compact, attributed evidence packet for an optional LM.

        max_chars is a character cap, NOT a guaranteed tokenizer-specific cap.
        accept optionally omits candidate records from the displayed packet;
        it does not change the retrieval algorithm.
        """
        if max_chars < 80:
            raise ValueError("Evidence allowance must be at least 80 characters")
        result: list[str] = []
        used = 0
        # Admission filters can reject a candidate. Search a little further
        # while keeping the delivered source count and character cap fixed.
        for m in self.recall(
            question, limit=limit * 2 if accept is not None else limit,
            on_date=on_date, hints=hints,
            include_neighbors=include_neighbors,
            association_hops=association_hops,
        ):
            if accept is not None and not accept(m):
                continue
            if len(result) >= limit:
                break
            header = f"[memory {m.id}; session={m.session!r}; observed={m.observed_at}"
            if m.valid_on:
                header += f"; valid_on={m.valid_on}"
            if m.neighbor_of is not None:
                header += f"; neighbor_of=memory {m.neighbor_of}"
            if m.association_path:
                path = ">".join(map(str, m.association_path))
                terms = ">".join(m.association_terms)
                header += f"; association_path={path}; shared_terms={terms}"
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

    # A separate 3-session example: no tags or LM-assisted links.
    with MiniGemma(":memory:") as gemma:
        gemma.remember("Matt lives in Saint Michael.", session="s1")
        gemma.remember("We had Thanksgiving at my brother's house.", session="s2")
        gemma.remember("Matt is my brother.", session="s3")
        print("\nCROSS-SESSION ASSOCIATIONS:")
        print(gemma.evidence("Where did we have Thanksgiving?", include_neighbors=False))

