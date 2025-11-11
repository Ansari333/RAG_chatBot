import streamlit as st
import os
from embeddings import load_index
from chatbot import generate_answer
from index_builder import build_index_for_pdf

st.set_page_config(page_title="RAG PDF Chatbot", layout="wide")
st.title("📚 Advanced RAG PDF Chatbot")

# Sidebar for uploads and settings
with st.sidebar:
    st.header("⚙️ Settings")
    uploaded_pdf = st.file_uploader("Upload your PDF", type=["pdf"])
    if uploaded_pdf:
        pdf_path = "user_uploaded.pdf"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.read())
        if st.button("Build Index"):
            build_index_for_pdf(pdf_path, force=True)
            st.success("Index built!")

# Main Chat UI
if os.path.exists("user_uploaded.faiss"):
    if "history" not in st.session_state:
        st.session_state["history"] = []
    st.subheader("💬 Chat")
    with st.form("question_form", clear_on_submit=True):
        user_input = st.text_input("Your question:", "")
        submit = st.form_submit_button("Send")
    if submit and user_input:
        index, meta = load_index(pdf_path)
        from retrieval import retrieve_chunks
        retrieved = retrieve_chunks(user_input, index, meta)
        answer = generate_answer(user_input, retrieved)
        pages = ", ".join(sorted(set(str(c["page"]) for _, c, _ in retrieved)))
        st.session_state.history.append({"q": user_input, "a": answer, "pages": pages})
    # Display chat history
    for h in st.session_state["history"]:
        st.markdown(f"**You:** {h['q']}")
        st.markdown(f"**Bot:** {h['a']}")
        st.caption(f"Sources: Pages {h['pages']}")
else:
    st.info("Upload a PDF and build its index to start chatting!")

