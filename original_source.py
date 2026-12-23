import streamlit as st
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# NOTE: optional packages for PDF/image text extraction. We import inside helpers
# so the app still runs if they're not installed; the UI shows instructions.


# ----------------------------------------------------
# 1. Small "knowledge base" (documents)
#    In real life, this could be PDF text, policies, etc.
# ----------------------------------------------------
DOCUMENTS = [
    "    "
]

# ----------------------------------------------------
# 2. Load models (cached so they only load once)
# ----------------------------------------------------

@st.cache_resource(show_spinner=True)
def load_embedding_model():
    """Load and cache the sentence transformer model.

    We keep this separate and cached so the heavy model object isn't passed into other
    cached functions (which can cause UnhashableParamError).
    """
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return model


@st.cache_resource(show_spinner=True)
def load_generator_model():
    """Load and cache the seq2seq generator model and tokenizer."""
    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


@st.cache_resource(show_spinner=True)
def build_faiss_index(docs):
    """Build a FAISS (vector) index for a sequence of documents.

    This function is cached and takes only hashable inputs (e.g., tuples of strings).
    It internally loads the cached embedding model so we don't pass non-hashable model objects
    into a cached function.
    """
    # Ensure docs is a sequence (tuple/list) of strings
    if not docs:
        # Return an empty index (0-dim) to keep downstream code simple
        empty_index = faiss.IndexFlatL2(1)
        empty_embeddings = np.zeros((0, 1), dtype=np.float32)
        return empty_index, empty_embeddings

    embedding_model = load_embedding_model()

    # Compute embeddings for each document (shape: num_docs x dim)
    doc_embeddings = embedding_model.encode(list(docs), convert_to_numpy=True)

    dim = doc_embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(doc_embeddings)

    return index, doc_embeddings


# ----------------------------------------------------
# 3. File extraction helpers (PDF and image)
# ----------------------------------------------------

def extract_text_from_pdf(uploaded_file):
    """Extract text from an uploaded PDF file.

    Tries `pdfplumber` first for better accuracy; falls back to `PyPDF2` if needed.
    Show helpful error messages when required packages are not installed.
    """
    try:
        import pdfplumber
    except Exception:
        # Fallback to PyPDF2
        try:
            import PyPDF2
        except Exception:
            st.error("To extract text from PDFs please install `pdfplumber` or `PyPDF2`.")
            return ""
        # Use PyPDF2
        uploaded_file.seek(0)
        reader = PyPDF2.PdfReader(uploaded_file)
        texts = []
        for page in reader.pages:
            texts.append(page.extract_text() or "")
        return "\n".join(texts)

    # Use pdfplumber when available
    uploaded_file.seek(0)
    with pdfplumber.open(uploaded_file) as pdf:
        texts = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(texts)


def extract_text_from_image(uploaded_file):
    """Extract text from an uploaded image using OCR (pytesseract).

    Note: pytesseract requires the Tesseract binary installed on your system.
    """
    try:
        from PIL import Image
    except Exception:
        st.error("Please install Pillow to open images: `pip install pillow`.")
        return ""

    try:
        import pytesseract
    except Exception:
        st.error("Please install pytesseract for OCR: `pip install pytesseract`. Also install Tesseract on your system.")
        return ""

    uploaded_file.seek(0)
    image = Image.open(uploaded_file).convert("RGB")
    text = pytesseract.image_to_string(image)
    return text


# ----------------------------------------------------
# 4. Helper functions for RAG (same as before)
# ----------------------------------------------------

def retrieve_top_k(query, k, embedding_model, index, docs):
    """Given a question (query), return top-k most similar documents."""
    if index.ntotal == 0:
        return [], []

    q_vec = embedding_model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_vec, k)
    retrieved_docs = [docs[i] for i in I[0]]
    distances = D[0]
    return retrieved_docs, distances


def build_prompt(query, retrieved_docs):
    """Build a simple prompt for the generator using retrieved context."""
    context_text = "\n".join(f"- {d}" for d in retrieved_docs)
    prompt = (
        "You are an assistant that answers using ONLY the information in the context.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n"
        "Answer in a short paragraph:"
    )
    return prompt


def generate_answer(prompt, tokenizer, model, max_new_tokens=128):
    """Generate an answer using the seq2seq model."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=4,
        early_stopping=True,
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer


# ----------------------------------------------------
# 5. Streamlit UI (file upload + RAG)
# ----------------------------------------------------
st.set_page_config(page_title="RAG #2", layout="wide")

st.title("Retrieval Augmented Generation Web App with PDF or Image Uploads")

st.markdown(
    """
This is a **minimal RAG web app** with optional PDF/image upload support.

How it works (short):
1) Upload PDF or image files containing documents.
2) We extract text from those files and append to the knowledge base.
3) We build/rebuild a FAISS index over all documents (cached when possible).
4) Ask a question and get retrieval + generation using the indexed context.
"""
)

# Sidebar controls for uploads and options
st.sidebar.header("Upload documents (PDF / images)")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more files to add to the knowledge base",
    type=["pdf", "png", "jpg", "jpeg", "tiff"],
    accept_multiple_files=True,
)

add_to_kb = st.sidebar.checkbox("Append uploaded files to default knowledge base", value=True)

with st.sidebar.expander("Notes / Troubleshooting"):
    st.write("- For PDFs, `pdfplumber` or `PyPDF2` is used. For images, `pytesseract` + `Pillow`.")
    st.write("- If OCR is required, install Tesseract on your system and `pytesseract` in Python.")

# Prepare documents list for indexing
documents_for_index = list(DOCUMENTS) if add_to_kb else []

# Process uploaded files (if any)
if uploaded_files:
    st.sidebar.write(f"{len(uploaded_files)} file(s) uploaded — extracting text...")
    for f in uploaded_files:
        fname = f.name
        if fname.lower().endswith(".pdf"):
            text = extract_text_from_pdf(f)
        else:
            text = extract_text_from_image(f)

        excerpt = (text[:1000] + "...") if len(text) > 1000 else text
        if text.strip():
            documents_for_index.append(text)
            st.sidebar.markdown(f"**{fname}**: extracted {len(text)} characters")
            with st.expander(f"Preview: {fname}"):
                st.write(excerpt)
        else:
            st.sidebar.warning(f"No text extracted from {fname}. Check file or install required packages.")

# Show active knowledge base summary
with st.expander("📚 Active knowledge base"):
    for i, doc in enumerate(documents_for_index, start=1):
        st.markdown(f"**Doc {i}:** {doc[:200]}{'...' if len(doc) > 200 else ''}")

# Build (or reuse cached) FAISS index. To ensure caching works, pass a hashable object (tuple)
index_input = tuple(documents_for_index)
faiss_index, doc_embeddings = build_faiss_index(index_input)

# Load models (hidden from UI)
embedding_model = load_embedding_model()
tokenizer, gen_model = load_generator_model()

# User input
st.subheader("❓ Ask a question based on the knowledge base")

default_question = "Provide the main content from the documents provided."
question = st.text_input("Your question:", value=default_question)

top_k = st.slider("Number of documents to retrieve (k)", 1, min(5, max(1, len(documents_for_index))), min(3, max(1, len(documents_for_index))))

if st.button("🔍 Run RAG"):
    if not question.strip():
        st.warning("Please type a question.")
    else:
        # Step 1: RETRIEVE
        retrieved_docs, distances = retrieve_top_k(
            question,
            k=top_k,
            embedding_model=embedding_model,
            index=faiss_index,
            docs=documents_for_index,
        )

        # Step 2: BUILD PROMPT
        prompt = build_prompt(question, retrieved_docs)

        # Step 3: GENERATE ANSWER
        answer = generate_answer(prompt, tokenizer, gen_model)

        # Show results
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📥 Retrieved documents")
            if not retrieved_docs:
                st.info("No documents were indexed or retrieved.")
            for i, (doc, dist) in enumerate(zip(retrieved_docs, distances), start=1):
                st.markdown(f"**Top {i} (distance={dist:.3f})**")
                st.write(doc)
                st.markdown("---")

        with col2:
            st.subheader("🧠 Generated answer")
            st.write(answer)

        st.markdown("---")
        st.caption(
            "This demo extracts text from uploaded PDFs/images (if provided), indexes them with sentence embeddings and FAISS, "
            "and then uses a small T5 generator over the retrieved context."
        )
else:
    st.info("Enter a question and click **Run RAG** to see the retrieval + generation process.")