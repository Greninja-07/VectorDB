from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import numpy as np
import pytest

from demo.app import create_app
from demo.documents import passages
from demo.model import encode, load_model
from demo.store import Store

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_passages_preserve_offsets_and_overlap(model):
    text = " ".join(f"word {i}" for i in range(600))
    parts = list(passages(["", text], model.tokenizer))
    assert len(parts) > 2
    assert parts[0][1] == 0 and parts[-1][2] == len(text)
    for page, start, end, excerpt in parts:
        assert page == 2
        assert text[start:end] == excerpt
        assert len(model.tokenizer.tokenize(excerpt)) <= 200
    assert all(a[2] > b[1] for a, b in zip(parts, parts[1:]))


def test_document_search_and_restart(tmp_path, model):
    query = {"query": "How can I bring back a deleted table?", "k": 3}
    with TestClient(create_app(tmp_path, model)) as client:
        assert client.get("/api/stats").json()["chunks"] == 0
        assert client.post("/api/search", json=query).json()["hits"] == []
        files = [(p.name, p.read_bytes()) for p in sorted(SAMPLES.iterdir()) if not p.name.startswith(".")]
        response = client.post("/api/import", files=[("files", f) for f in files])
        assert response.status_code == 200
        assert all(f["status"] == "indexed" for f in response.json()["files"])
        samples = client.post("/api/samples").json()["files"]
        assert len(samples) == len(files)
        assert all(f["status"] == "duplicate" for f in samples)
        stats = client.get("/api/stats").json()
        assert len(stats["documents"]) == len(files)
        assert stats["chunks"] > len(files)
        result = client.post("/api/search", json=query).json()
        assert result["hits"][0]["name"] == "database-backups.txt"
        assert result["hits"][0]["passage"] == 2
        assert "missing table" in result["hits"][0]["excerpt"]
        assert "Nightly snapshots" not in result["hits"][0]["excerpt"]
        assert 0 <= result["retrieval_ms"] <= result["total_ms"]
        assert result["comparisons"] > 0
        # Independently check the engine ranking and scores on this small collection.
        with sqlite3.connect(tmp_path / "catalog.sqlite3") as db:
            rows = np.array([np.frombuffer(r[0], dtype="<f4")
                             for r in db.execute("SELECT vector FROM chunks ORDER BY id")])
        assert np.allclose(np.linalg.norm(rows, axis=1), 1.0)
        scores = rows @ encode(model, [query["query"]])[0]
        assert [h["chunk"] for h in result["hits"]] == list(np.argsort(-scores)[:3])
        for hit in result["hits"]:
            assert hit["similarity"] == pytest.approx(scores[hit["chunk"]], abs=1e-5)
        pdf = client.post("/api/search", json={"query": "When should we page an engineer?"}).json()["hits"][0]
        assert pdf["name"] == "observability.pdf" and pdf["page"] == 2
        source = client.get(f"/api/documents/{pdf['document']}/pages/2").json()["text"]
        assert source[pdf["start"]:pdf["end"]] == pdf["excerpt"]

    graph = tmp_path / "index/chunks/graph.hnsw"
    inode = graph.stat().st_ino
    with TestClient(create_app(tmp_path, model)) as client:
        assert client.get("/api/stats").json() == stats
        assert client.post("/api/search", json=query).json()["hits"] == result["hits"]
        assert graph.stat().st_ino == inode
        with pytest.raises(BlockingIOError):
            Store(tmp_path, model)

    graph.unlink()
    with TestClient(create_app(tmp_path, model)) as client:
        assert client.post("/api/search", json=query).json()["hits"] == result["hits"]


def test_invalid_files_and_queries(tmp_path, model):
    with TestClient(create_app(tmp_path, model)) as client:
        files = [("blank.md", b"  "), ("broken.txt", b"\xff"), ("broken.pdf", b"bad"),
                 ("image.png", b"bad"), ("../valid.txt", b"Valid text")]
        result = client.post("/api/import", files=[("files", f) for f in files]).json()["files"]
        assert [r["status"] for r in result] == ["error"] * 4 + ["indexed"]
        assert result[-1]["name"] == "valid.txt"
        assert client.get("/api/stats").json()["chunks"] == 1
        assert client.post("/api/search", json={"query": "  "}).status_code == 422
        assert client.post("/api/search", json={"query": "example", "k": 0}).status_code == 422
        assert client.get("/api/documents/42/pages/1").status_code == 404


def test_rollback_after_engine_write(tmp_path, model, monkeypatch):
    store = Store(tmp_path, model)
    try:
        store.ingest([("first.txt", b"Original document")])
        engine = store.engine

        def fail_after_append(*args, **kwargs):
            result = engine(*args, **kwargs)
            if args[0] == "append" and "index" not in kwargs:
                raise RuntimeError("Interrupted after sync")
            return result

        monkeypatch.setattr(store, "engine", fail_after_append)
        with pytest.raises(RuntimeError, match="Interrupted"):
            store.ingest([("second.txt", b"Uncommitted document")])
        assert engine("count") == 1
        assert store.search("Original document", 3)["hits"][0]["name"] == "first.txt"
    finally:
        store.close()


def test_recover_incomplete_graph_with_unchanged_count(tmp_path, model):
    with TestClient(create_app(tmp_path, model)) as client:
        client.post("/api/samples")
        expected = client.post("/api/search", json={"query": "slow requests"}).json()["hits"]
    graph = tmp_path / "index/chunks/graph.hnsw"
    original = graph.stat().st_ino
    (tmp_path / "pending-write").touch()
    with TestClient(create_app(tmp_path, model)) as client:
        assert graph.stat().st_ino != original
        assert not (tmp_path / "pending-write").exists()
        assert client.post("/api/search", json={"query": "slow requests"}).json()["hits"] == expected


def test_refuses_unrelated_index_directory(tmp_path, model):
    (tmp_path / "index").mkdir()
    unrelated = tmp_path / "index/notes.txt"
    unrelated.write_text("keep")
    with pytest.raises(RuntimeError, match="dedicated"):
        Store(tmp_path, model)
    assert unrelated.read_text() == "keep"
