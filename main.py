import argparse
from index_builder import build_index_for_pdf
from chatbot import chat_loop

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--build-index", action="store_true", help="Build FAISS index")
    parser.add_argument("--chat", action="store_true", help="Start chat mode")
    parser.add_argument("--force", action="store_true", help="Force rebuild index")
    args = parser.parse_args()

    if args.build_index:
        build_index_for_pdf(args.pdf, force=args.force)
    elif args.chat:
        chat_loop(args.pdf)
    else:
        print("Use --build-index or --chat")
