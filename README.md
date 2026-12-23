# RAG Knowledge Studio

A standalone professional Streamlit web application rebuilt from `rag_app1.py`. The original upload is preserved as `original_source.py` for reference; start the improved app with `app.py` or `run.py`.

## Features

- Manage multiple PDF, TXT, Markdown, CSV, XLSX, and optional image OCR sources.
- Preserve document identifiers, filenames, PDF pages, chunk offsets, and citations.
- Configure chunk length, overlap, stop words, retrieval count, relevance threshold, and diversity.
- Run keyword retrieval immediately, with no API key or model download after installation.
- Enable optional MiniLM embeddings for semantic or hybrid reciprocal-rank retrieval.
- Use FAISS inner-product search for normalized vectors when installed, or normalized NumPy search.
- Ask questions with literal source excerpts; optionally generate with a local FLAN-T5 model.
- Protect the model's context budget without dropping the question; fall back to evidence when generation lacks valid citation IDs or the model is unavailable.
- Inspect ranking scores and retrieved context, keep session chat history, and export evidence/chat.

## Quick start

Use **Python 3.12 (64-bit)**. Python 3.12.16 was tested. Internet is needed for the initial Python dependency installation.

**Windows:** extract the whole folder, install Python 3.12 from [python.org](https://www.python.org/downloads/), then double-click `Start_Windows.bat`. It creates a virtual environment and installs missing base packages. Keep the console open while using the app.

**macOS / Linux:** open Terminal in this folder and run:

```bash
bash start_macos_linux.sh
```

**Manual setup (all systems):**

```bash
python -m venv .venv
```

Activate `.venv` with `.venv\Scripts\activate` on Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python run.py
```

Open **http://localhost:8503**. Stop with `Ctrl+C`. If the port is occupied:

```bash
python run.py --port 8603
```

You can also use `python -m streamlit run app.py --server.port 8503`. The `run.py` launcher works from any current directory; direct Streamlit commands should be run inside this app folder so its theme configuration is loaded.

## Optional semantic retrieval and local generation

The default **Evidence excerpts (offline)** mode retrieves and quotes documents. It does not generate new prose. For semantic retrieval or generated answers, install the optional profile in the same environment:

```bash
python -m pip install -r requirements-ai.txt
python download_models.py
```

Alternatively, enable model downloads in the app when you build a semantic index or request a local answer. Downloads contact Hugging Face for model files; inference then runs on your host. No external model API receives your documents. Cached models can be reused offline. Models: `sentence-transformers/all-MiniLM-L6-v2` and `google/flan-t5-small`.

MiniLM is designed for short, primarily English passages. Use around 800 characters per chunk to reduce truncation risk; exact token length varies by language. FLAN-T5-small has limited answer quality and context length. Citation validation checks identifiers, not factual entailment; always read source evidence. If generation has no valid source citations, or its dependencies/model files are unavailable, the app shows exact excerpts instead.

The AI profile is optional and adds substantial packages and model files. Its real model downloads/inference were not exercised in this environment; the baseline and semantic/hybrid ranking with a deterministic test embedder were verified.

## Optional image OCR

```bash
python -m pip install -r requirements-ocr.txt
```

Install the separate **Tesseract** program and make `tesseract` available on PATH:

- Windows: follow the [Tesseract installation documentation](https://tesseract-ocr.github.io/tessdoc/Installation.html), then reopen your terminal after updating PATH.
- macOS with Homebrew: `brew install tesseract`. Install the language collection if Malay OCR is needed.
- Ubuntu/Debian: `sudo apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-msa`.

Check `tesseract --version` and `tesseract --list-langs`. Select `eng`, `msa`, or `eng+msa` in the app; the corresponding language packs must be installed. Image OCR was not exercised here. Text PDFs are supported by the default installation. Scanned PDFs must be OCR processed before upload. The default Docker image omits optional AI models and Tesseract.

## Knowledge base workflow

1. Try the synthetic demo in **Ask your documents**.
2. In **Knowledge base**, remove demo sources if appropriate and add your files or pasted notes.
3. Build the index. Changing the collection clears the old index and conversation, so source references cannot silently point to an older collection.
4. Inspect **Retrieval lab** and tune relevance thresholds before asking research questions.
5. Export evidence and your conversation before closing the session. Each question is retrieved independently; include the relevant context in follow-ups.

Limits: 15 MB per file; 150 PDF pages; 1,000 knowledge-table rows; 2 million source characters; 4,000 passages; 2,000 characters per question. Image OCR accepts up to 20 megapixels and has a 30-second processing timeout.

## Deployment

A Docker configuration is included:

```bash
docker build -t rag-studio .
docker run --rm -p 8503:8503 rag-studio
```

Or deploy the folder to a Python host / Streamlit Community Cloud with `app.py` as the entry point and Python 3.12. This is a Python/Streamlit app and requires a running server; opening `app.py` as an HTML file will not run it. The app does not include account authentication. Use your host's access controls if the deployed workspace contains private data. The shared three-folder package includes Docker Compose to run all apps together on separate ports.

## Project files

| File / directory | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point |
| `rag_studio/app.py` | Page workflows and interactive controls |
| `rag_studio/engine.py` | Core modeling / retrieval logic |
| `rag_studio/text.py` | Unicode cleaning and fitted text features |
| `rag_studio/io_utils.py` | Bounded inputs and safe exports |
| `rag_studio/ui.py` | Shared visual components, bundled locally |
| `samples/` | Synthetic examples; no real personal records |
| `tests/` | Data, engine and Streamlit interaction checks |
| `.streamlit/config.toml` | App theme and upload limit |
| `requirements.txt` | Exact direct dependency versions used in testing |
| `run.py`, launchers | Local startup helpers |
| `Dockerfile` | Container deployment |

Each app is self-contained and has no dependency on its sibling folders.

## Validation

From this folder:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

**10 tests passed** on the tested Python 3.12 environment, including core behavior and Streamlit AppTest interactions. The shared delivery has 33 passing tests. These do not replace validation on your own data. Windows/macOS launchers and Docker configuration were inspected but not executed on those platforms. Optional RAG AI downloads and OCR are documented separately and were not run.

## Troubleshooting

- **No module named streamlit:** activate the environment and install `requirements.txt` with the same Python executable.
- **Only one class / very few documents:** choose a valid target column or add representative examples.
- **No terms remain:** lower minimum document frequency, remove fewer stop words, or check the text column.
- **Excel data is wrong:** export the desired worksheet as CSV or move it to the first worksheet.
- **PDF has no text:** it is probably scanned; run OCR first.
- **Results disappeared:** applying changed data, rebuilding the knowledge index, resetting the workspace, or ending the server session clears active results. Export them before doing so.

References: [Streamlit](https://docs.streamlit.io/) · [Scikit-learn data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html) · [Text clustering](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) · [Sentence Transformers](https://www.sbert.net/).
