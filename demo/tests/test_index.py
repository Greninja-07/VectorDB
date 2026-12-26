import json
from pathlib import Path
import subprocess

import numpy as np

INDEX = Path(__file__).resolve().parents[2] / "build-demo/document_index"


def test_bulk_search_and_restart(tmp_path):
    def run(*args, data=b"", success=True):
        result = subprocess.run([INDEX, tmp_path, *args], input=data, capture_output=True)
        assert (result.returncode == 0) == success, result.stderr
        return result.stdout

    rows = np.eye(3, 384, dtype=np.float32)
    assert run("create") == b"0\n"
    run("append", "0", "3", data=rows[:2].tobytes(), success=False)
    run("append", "0", "2", data=rows[:2].tobytes() + b"x", success=False)
    bad = rows.copy()
    bad[-1, 0] = np.nan
    run("append", "0", "3", data=bad.tobytes(), success=False)
    assert run("count") == b"0\n"
    assert run("append", "0", "3", data=rows.tobytes()) == b"3\n"
    run("append", "0", "1", data=rows[0].tobytes(), success=False)
    assert run("count") == b"3\n"
    result = json.loads(run("search", "2", data=rows[1].tobytes()))
    assert result["matches"] == [[1, 0], [0, 2]]
    assert result["retrieval_ms"] >= 0
    assert result["comparisons"] >= 3
    assert (tmp_path / "chunks/graph.hnsw").is_file()
    assert (tmp_path / "chunks/vectors.vdb").is_file()
