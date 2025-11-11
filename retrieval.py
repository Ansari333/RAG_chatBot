from sklearn.preprocessing import normalize
from embeddings import get_embeddings

def retrieve_chunks(query, index, meta, top_k=4):
    q_emb = get_embeddings([query])[0].reshape(1, -1)
    q_emb = normalize(q_emb, axis=1)
    D, I = index.search(q_emb.astype("float32"), top_k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < len(meta["chunks"]):
            chunk = meta["chunks"][idx]
            results.append((float(dist), chunk, chunk["text"]))
    return results
