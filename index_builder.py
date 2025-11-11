from extractor import extract_text_from_pdf, chunk_text
from embeddings import get_embeddings, build_faiss_index, save_index

def build_index_for_pdf(pdf_path, force=False):
    import os
    base = os.path.splitext(pdf_path)[0]
    if not force and os.path.exists(base + ".faiss"):
        print("✅ Index already exists. Use --force to rebuild.")
        return

    print("📘 Extracting text...")
    pages = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(pages)
    texts = [c["text"] for c in chunks]

    print(f"🧩 Total chunks: {len(chunks)}")
    embeddings = get_embeddings(texts)
    index = build_faiss_index(embeddings)
    meta = {"pdf_path": pdf_path, "chunks": chunks}

    save_index(index, meta, pdf_path)
    print("✅ Index built and saved.")
