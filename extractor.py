import pdfplumber

def extract_text_from_pdf(pdf_path):
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append((i, text))
    return pages

def chunk_text(pages, chunk_size=800, overlap=150):
    chunks = []
    for page_num, text in pages:
        text = text.strip()
        if not text:
            continue
        start = 0
        chunk_id = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page_num, "chunk_id": chunk_id})
            chunk_id += 1
            start = end - overlap if end < len(text) else end
    return chunks
