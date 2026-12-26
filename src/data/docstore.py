"""SQLite document storage."""

import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path

from src.retrieval.base import Document


def join_title_text(title: str | None, text: str | None, separator: str = "\n\n") -> str:
    title, text = (title or "").strip(), (text or "").strip()
    return separator.join(part for part in (title, text) if part)


class DocStore:
    def __init__(self, path: str | Path, *, check_same_thread: bool = True):
        self.connection = sqlite3.connect(path, check_same_thread=check_same_thread)
        self.connection.execute("CREATE TABLE IF NOT EXISTS docs (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL, full_text TEXT NOT NULL)")
        self.connection.commit()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self) -> None:
        self.connection.close()

    def insert_many(self, docs: Iterable[Document]) -> None:
        with self.connection:
            self.connection.executemany(
                "INSERT INTO docs VALUES (?, ?, ?, ?) ON CONFLICT(doc_id) DO UPDATE SET title=excluded.title, text=excluded.text, full_text=excluded.full_text",
                ((d.doc_id, d.title, d.text, d.full_text) for d in docs),
            )

    def get(self, doc_id: str) -> Document | None:
        row = self.connection.execute("SELECT doc_id, title, text, full_text FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
        return Document(*row) if row else None

    def get_many(self, doc_ids: list[str]) -> dict[str, Document]:
        found = {}
        # 999 is supported even by older SQLite builds.
        for start in range(0, len(doc_ids), 999):
            chunk = doc_ids[start:start + 999]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(f"SELECT doc_id, title, text, full_text FROM docs WHERE doc_id IN ({placeholders})", chunk)
            found.update((row[0], Document(*row)) for row in rows)
        return found

    def get_ordered(self, doc_ids: list[str]) -> list[Document]:
        found = self.get_many(doc_ids)
        return [found[doc_id] for doc_id in doc_ids if doc_id in found]

    def iter_all(self) -> Iterator[Document]:
        for row in self.connection.execute("SELECT doc_id, title, text, full_text FROM docs ORDER BY doc_id"):
            yield Document(*row)

    def all_doc_ids(self) -> list[str]:
        return [row[0] for row in self.connection.execute("SELECT doc_id FROM docs ORDER BY doc_id")]

    def count(self) -> int:
        return self.connection.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
