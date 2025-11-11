from retrieval import retrieve_chunks
from gemini_api import call_gemini_api

def generate_answer(question, retrieved):
    context = "\n\n".join([txt for _, _, txt in retrieved])
    prompt = (
        f"You are a knowledgeable medical assistant.\n\n"
        f"Use the following context from a medical textbook to answer carefully:\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer clearly, and cite relevant page numbers if mentioned in the context. "
        "If the context doesn’t contain the answer, say 'I don't know'."
    )
    return call_gemini_api(prompt)

def chat_loop(pdf_path):
    from embeddings import load_index
    index, meta = load_index(pdf_path)
    if not index:
        print("❌ No index found. Run with --build-index first.")
        return

    print("\n💬 Ask your medical questions! (type 'exit' to quit)\n")
    while True:
        question = input("🩺 Your question: ").strip()
        if question.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        retrieved = retrieve_chunks(question, index, meta)
        if not retrieved:
            print("No relevant content found.")
            continue

        print("\n🤖 Thinking...\n")
        answer = generate_answer(question, retrieved)

        pages = sorted(set(str(c["page"]) for _, c, _ in retrieved))
        print("🩻 --- ANSWER ---\n")
        print(answer)
        print("\n📄 --- SOURCES ---\nPages:", ", ".join(pages))
