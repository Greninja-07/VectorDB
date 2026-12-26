"""A single-writer document catalog and a persistent VectorDB collection."""
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
from threading import Lock
import time

from .documents import extract, passages
from .model import REVISION, encode

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT.parent / "build-demo/document_index"
CAPACITY = 10_000


class Store:
    def __init__(self, directory, model):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index"
        self.pending = self.root / "pending-write"
        self.model = model
        self.lock = Lock()
        self.lease = (self.root / "writer.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            has_index = self.index.exists() or (self.root / "rebuild").exists()
            if has_index and not (self.root / "catalog.sqlite3").exists():
                raise RuntimeError("Choose a dedicated directory for the document catalog")
            with closing(self.connect()) as db, db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS documents (
                        id INTEGER PRIMARY KEY, name TEXT NOT NULL, digest TEXT UNIQUE NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS pages (
                        document INTEGER REFERENCES documents, page INTEGER, text TEXT NOT NULL,
                        PRIMARY KEY(document, page)
                    );
                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY, document INTEGER, page INTEGER,
                        start INTEGER, end INTEGER, vector BLOB NOT NULL,
                        FOREIGN KEY(document, page) REFERENCES pages
                    );
                """)
                db.execute("CREATE TABLE IF NOT EXISTS model (revision TEXT PRIMARY KEY)")
                existing = db.execute("SELECT revision FROM model").fetchone()
                if existing and existing[0] != REVISION:
                    raise RuntimeError("Catalog uses a different embedding model")
                db.execute("INSERT OR IGNORE INTO model VALUES (?)", (REVISION,))
                self.recover(db)
        except Exception:
            self.close()
            raise

    def close(self):
        self.lease.close()

    def connect(self):
        db = sqlite3.connect(self.root / "catalog.sqlite3")
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def engine(self, *args, data=b"", index=None):
        result = subprocess.run([ENGINE, index or self.index, *map(str, args)],
                                input=data, capture_output=True, check=True)
        return json.loads(result.stdout)

    def recover(self, db):
        # SQLite is authoritative. An interrupted write may leave the graph ahead.
        count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if self.index.exists() and not self.pending.exists():
            try:
                if self.engine("count") == count:
                    return
            except subprocess.CalledProcessError:
                pass
        staging = self.root / "rebuild"
        if staging.exists():
            shutil.rmtree(staging)
        self.engine("create", index=staging)
        rows = db.execute("SELECT id, vector FROM chunks ORDER BY id")
        offset = 0
        while batch := rows.fetchmany(256):
            if any(row["id"] != offset + i for i, row in enumerate(batch)):
                raise RuntimeError("Non-contiguous chunk IDs")
            self.engine("append", offset, len(batch), index=staging,
                        data=b"".join(row["vector"] for row in batch))
            offset += len(batch)
        if self.index.exists():
            shutil.rmtree(self.index)
        staging.rename(self.index)
        self.pending.unlink(missing_ok=True)

    def stats(self):
        with self.lock, closing(self.connect()) as db:
            docs = db.execute("""
                SELECT d.id, name, count(*) AS chunks, max(c.page) AS pages FROM documents d
                JOIN chunks c ON c.document = d.id GROUP BY d.id ORDER BY d.id DESC
            """).fetchall()
            size = sum(path.stat().st_size for path in (self.index / "chunks").iterdir())
            return {"documents": [dict(doc) for doc in docs],
                    "chunks": sum(doc["chunks"] for doc in docs), "dimension": 384,
                    "capacity": CAPACITY, "index_bytes": size}

    def ingest(self, files):
        reports = []
        with self.lock, closing(self.connect()) as db:
            count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
            pending = []
            try:
                with db:
                    for name, data in files:
                        digest = hashlib.sha256(data).hexdigest()
                        if db.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone():
                            reports.append({"name": name, "status": "duplicate"})
                            continue
                        try:
                            pages = extract(name, data)
                            parts = list(passages(pages, self.model.tokenizer))
                            if not parts:
                                raise ValueError("No indexable text")
                            if count + len(pending) + len(parts) > CAPACITY:
                                raise ValueError("Index capacity exceeded")
                        except ValueError as exc:
                            reports.append({"name": name, "status": "error", "reason": str(exc)})
                            continue
                        doc = db.execute("INSERT INTO documents(name, digest) VALUES (?, ?)",
                                         (name, digest)).lastrowid
                        db.executemany("INSERT INTO pages VALUES (?, ?, ?)",
                                       ((doc, i, text) for i, text in enumerate(pages, 1)))
                        pending.extend((doc, *part) for part in parts)
                        reports.append({"name": name, "status": "indexed", "chunks": len(parts)})
                    if pending:
                        vectors = encode(self.model, [part[-1] for part in pending])
                        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                                       ((count + i, *part[:-1], vectors[i].tobytes())
                                        for i, part in enumerate(pending)))
                        # A partial graph mutation may leave the old count intact.
                        self.pending.touch()
                        saved = self.engine("append", count, len(pending), data=vectors.tobytes())
                        if saved != count + len(pending):
                            raise RuntimeError("Incorrect engine count")
            except Exception:
                self.recover(db)
                raise
            self.pending.unlink(missing_ok=True)
        return reports

    def search(self, query, k):
        with self.lock, closing(self.connect()) as db:
            started = time.perf_counter()
            vector = encode(self.model, [query])
            result = self.engine("search", k, data=vector.tobytes())
            hits = []
            for chunk, distance in result.pop("matches"):
                row = db.execute("""
                    SELECT name, c.document, c.page, start, end, substr(text, start+1, end-start) AS excerpt,
                           c.id - (SELECT min(id) FROM chunks WHERE document=c.document) + 1 AS passage
                    FROM chunks c JOIN documents d ON d.id = c.document
                    JOIN pages p ON p.document = c.document AND p.page = c.page WHERE c.id=?
                """, (chunk,)).fetchone()
                hits.append({**dict(row), "chunk": chunk, "similarity": 1 - distance / 2})
            return {**result, "hits": hits, "total_ms": (time.perf_counter() - started) * 1000}

    def page(self, document, page):
        with self.lock, closing(self.connect()) as db:
            row = db.execute("SELECT text FROM pages WHERE document=? AND page=?",
                             (document, page)).fetchone()
            return row["text"] if row else None
