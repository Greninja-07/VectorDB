# Folio · Semantic document search with VectorDB

Folio searches local documents by meaning. Ask **“How can I bring back a deleted table?”** and the example library returns the recovery procedure from `database-backups.txt`. Select **View in context** to see the passage highlighted in the original extracted text.

![Search results, library, retrieval timing and index statistics](screenshots/search.png)

[PDF passage in context](screenshots/context.png) · [Mobile search](screenshots/mobile.png) · [Synthetic recall investigation](../docs/synthetic-recall.md)

## Run locally

Use Linux or WSL on x86-64 with AVX2 and FMA, GCC 11 or newer, CMake 3.15+, and Python 3.10 or 3.11 with `venv`. On Ubuntu, install `build-essential`, `cmake`, and `python3-venv` if needed. Run from the **repository root**. The demo builds its own executable from the existing VectorDB sources and needs no GoogleTest checkout.

```bash
cmake -S demo -B build-demo -DCMAKE_BUILD_TYPE=Release
cmake --build build-demo --parallel 4

python3 -m venv .venv-folio
source .venv-folio/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python -m pip install -r demo/requirements.txt
python -m demo.model
python -m uvicorn demo.app:app --host 127.0.0.1 --port 8015
```

The setup step downloads the pinned [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) tokenizer and safetensors weights. Use the same account and model cache when starting the server. After setup, inference runs locally on the CPU, and the browser uses local HTML, CSS and JavaScript. On WSL, a virtual environment on the Linux filesystem installs faster than one on a mounted Windows drive.

Open [Folio](http://127.0.0.1:8015/) and select **Load sample documents**. The seven engineering notes produce 18 passages in a fresh library. Try **Why are requests slow?** to see a PDF match. Use **Import files** to add your own documents. Stop with Ctrl+C and restart using the same Uvicorn command to reopen the library.

## Import and search

- Choose up to 20 files per upload. UTF-8 text, Markdown and PDFs with selectable text are supported. The limits are 8 MiB and 500,000 extracted characters per file, with up to 200 PDF pages. Scans need OCR before import. Encrypted PDFs are rejected.
- Each batch reports indexed, duplicate and rejected files. Identical bytes are deduplicated by SHA-256. Different versions of a file can coexist. The library holds up to 10,000 passages.
- Short notes split at paragraph breaks. Long pages use windows of up to 200 tokenizer tokens with 32 tokens of overlap. The importer retains page numbers and character offsets. The reader displays extracted text, including Markdown syntax, and highlights the matching passage.
- Queries return the five highest-ranked passages by default. The API accepts 1–20 results. Similarity is a cosine score, and a low score can still appear when the library contains few relevant passages.

The [interactive API](http://127.0.0.1:8015/docs) exposes the same operations. For example, with the server running in another terminal:

```bash
curl -fsS -X POST http://127.0.0.1:8015/api/samples
curl -fsS -F 'files=@demo/samples/incident-response.md' \
  -F 'files=@demo/samples/observability.pdf' http://127.0.0.1:8015/api/import
curl -fsS -H 'Content-Type: application/json' \
  -d '{"query":"How can I bring back a deleted table?","k":3}' \
  http://127.0.0.1:8015/api/search
curl -fsS http://127.0.0.1:8015/api/stats
```

## How it works

[FastAPI](app.py) loads one [sentence-transformer](model.py) at startup. Both queries and passages are normalized to unit length. For unit vectors, squared L2 equals `2 - 2 × cosine_similarity`. The [C++ bridge](index.cpp) calls the real VectorDB collection API with dense float32 batches and returns IDs and distances from HNSW. The [store](store.py) converts each distance to `1 - distance / 2` and joins the ID to its source passage.

- **Retrieval** measures the C++ `Collection::search` call with `ef_search=64`. **Total** covers embedding, launching the bridge, opening the collection, search and source lookup. It excludes browser and network time.
- **Index size** counts the two VectorDB files, including reserved vector capacity. It excludes the model cache and catalog.
- **Persistence** uses `demo/store/` by default. The graph and vector files are under `index/chunks/`. SQLite stores names, extracted pages, offsets, and a recovery copy of each embedding. It only looks up IDs returned by VectorDB. A normal restart reopens the graph. A missing index, count mismatch, or interrupted write triggers a rebuild from committed embeddings.
- **Deployment** is single-process and local. The application serializes imports and reads and takes an exclusive writer lock. Use a dedicated directory via `VECTORDB_DEMO_DIR` for a separate library. Keep the server on loopback and use trusted documents. The demo has no authentication.

## Verify

With the model cached and the bridge built, run the integration tests in the same environment. They use temporary directories and the real CPU model and C++ executable.

```bash
python -m pip install -r demo/requirements-test.txt
python -m pytest -q demo/tests
```

The tests cover malformed batches, document extraction, token overlap, normalized cosine scores against a direct calculation, source references, duplicates, persistence, writer exclusion, and interrupted-write recovery. The screenshots were captured in Edge against the running app at 1440 × 960 and 390 × 844.
