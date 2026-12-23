"""Explicit optional setup: download and cache both local AI models."""
def main():
    try:
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    except ImportError:
        raise SystemExit("Install optional packages first: python -m pip install -r requirements-ai.txt")
    print("Downloading/caching MiniLM embeddings...")
    SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("Downloading/caching FLAN-T5-small...")
    AutoTokenizer.from_pretrained("google/flan-t5-small")
    AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    print("Models cached. You can now use them from RAG Knowledge Studio.")

if __name__ == "__main__":
    main()
