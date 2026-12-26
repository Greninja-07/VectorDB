"""Load a fixed CPU model once. Only the explicit setup step uses the network."""
import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    try:
        return SentenceTransformer(MODEL, revision=REVISION, device="cpu",
                                   local_files_only=True, trust_remote_code=False)
    except OSError as error:
        raise RuntimeError("Run python -m demo.model to cache MiniLM first") from error


def encode(model, texts):
    rows = model.encode(texts, batch_size=32, normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)
    rows = np.asarray(rows, dtype="<f4", order="C")
    if rows.shape != (len(texts), 384) or not np.isfinite(rows).all():
        raise ValueError("Invalid embedding shape or coordinates")
    if not np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-5):
        raise ValueError("Expected unit embeddings")
    return rows


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION,
                      allow_patterns=["*.json", "vocab.txt", "model.safetensors"])
    load_model()
