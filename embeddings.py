import numpy as np
import faiss
import pickle
import os
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings(texts):
    model = SentenceTransformer(EMBEDDING_MODEL)
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

def build_faiss_index(embeddings):
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype("float32"))
    return index

def save_index(index, meta, pdf_path):
    base = os.path.splitext(pdf_path)[0]
    faiss.write_index(index, base + ".faiss")
    with open(base + ".meta.pkl", "wb") as f:
        pickle.dump(meta, f)

def load_index(pdf_path):
    base = os.path.splitext(pdf_path)[0]
    index_path, meta_path = base + ".faiss", base + ".meta.pkl"
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta
