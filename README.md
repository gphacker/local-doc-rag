# local-doc-rag: ask questions about your PDFs, get answers with page citations

A small **retrieval-augmented generation (RAG)** app that runs entirely on your own
computer with [Ollama](https://ollama.com): no cloud API keys, and no documents leave your
machine. Put text PDFs in a folder, index them, and ask questions. Every answer cites
the document and page it came from. When the documents don't contain the answer, it
replies **"Not found in the provided documents."** instead of guessing.

**Demo corpus: the US NIOP toll interoperability specification.** The repo includes a
script that downloads two public IBTTA documents (the NIOP Interface Control Document
and Business Rules Appendix A), plus a 30-question evaluation set built from them.
NIOP defines how toll agencies' hubs exchange tag validation lists (TVL/PVL), toll
transactions (STRAN), corrections (SCORR), reconciliations (SRECON) and
acknowledgements (ACK). It's a long, table-heavy spec, which makes it a realistic
test for retrieval.

Real output from the demo (llama3.2:3b on a laptop CPU, about 50 seconds):

```text
$ export RAG_DOMAIN="the US NIOP toll interoperability specification"
$ docrag ask "What does Posting Disposition P mean in an SRECON record?"
[2][5] According to the NIOP_ICD_v2.0, p.33, 6.7 Data Records/Fields, Posting Disposition P means
"Posted successfully or accepted" and indicates that the transaction was accepted by the Home Agency.
  [2] NIOP_ICD_v2.0 p.33 (6.7 Data Records/Fields)
```

## How it works

```text
            ingest (offline)                          ask (online)
 PDFs ─► text + tables per page ─► section-aware     question ─► embed (same model)
          (pdfplumber)               chunks + overlap             │
                     │                                            ▼
                     ▼                                   Chroma top-k (cosine)
           embed (nomic-embed-text) ─► Chroma          + score threshold
           metadata: doc, page, section                          │
                                                   below threshold? ─► "Not found"
                                                                │
                                                                ▼
                                           prompt = rules + numbered chunks + question
                                                                │
                                                                ▼
                                             llama3.2:3b ─► answer + [n] citations
```

1. **Ingest.** pdfplumber extracts each page's text and its tables (as `a | b | c`
   rows, because the ICD defines its fields in tables). Each page is split into
   800-character chunks with 150 characters of overlap. Chunks never span pages,
   so every citation points to one page, and each chunk is labelled with the
   nearest numbered heading (for example, `3.3 Data Records/Fields`).
2. **Embed and store.** Chunks are embedded with `nomic-embed-text` and stored in
   a local Chroma collection using cosine similarity.
3. **Retrieve.** The question is embedded with the same model. The top 5 chunks
   are fetched and anything below the score threshold is dropped.
4. **Generate.** The model receives only the numbered chunks and is told to answer
   from them alone, cite each statement as `[n]`, or reply exactly with the
   "Not found" sentence.
5. **Cite.** `[n]` references are mapped back to the document, page and section.
   References to chunks that weren't provided are dropped.

There are two ways to refuse: a **score threshold** (nothing relevant was retrieved,
so the LLM isn't called) and a **model refusal** (relevant-looking text was
retrieved, but it doesn't answer the question). The API reports which one fired in
`refusal_reason`.

The pipeline is plain Python (the `ollama` and `chromadb` clients, no LangChain),
so each step can be read and explained.

## How to run it (step by step)

These steps are for Ubuntu/Linux. Everything runs on your own computer, on CPU;
no GPU or paid API key is needed. Plan for about 3 GB of free disk space and
8 GB of RAM.

### Step 1: Install the tools (one time)

Open a terminal and run:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv curl
curl -fsSL https://ollama.com/install.sh | sh
```

`git` downloads the code, `python3` runs it, and **Ollama** runs the AI models
locally. On macOS or Windows, install Ollama from https://ollama.com/download
and Python from https://www.python.org/downloads/ instead.

### Step 2: Download the AI models (one time, about 2.3 GB)

```bash
ollama serve &                  # starts Ollama in the background (skip if it is already running)
ollama pull nomic-embed-text    # turns text into vectors (274 MB)
ollama pull llama3.2:3b         # writes the answers (2 GB)
```

### Step 3: Get the code

```bash
git clone https://github.com/gphacker/local-doc-rag.git
cd local-doc-rag
```

### Step 4: Set up Python (one time)

```bash
python3 -m venv .venv
source .venv/bin/activate              # your prompt now starts with (.venv)
pip install -r requirements.txt -e .
```

In every new terminal, run `cd local-doc-rag` and `source .venv/bin/activate` again
before using the commands below.

### Step 5: Get documents to ask about

```bash
./scripts/download_niop_docs.sh
```

This saves the two public NIOP PDFs from IBTTA into the `data/` folder.
**To use your own documents instead**, copy your PDF files into `data/` (any text
PDFs: specs, policies, manuals, reports) and skip the script.

### Step 6: Build the search index

```bash
docrag ingest
```

This reads the PDFs, splits them into chunks and stores them as vectors in the
`.chroma/` folder. It takes about 2 minutes and prints `Indexed 250 chunks`.
Run it again only if the PDFs change.

### Step 7: Ask questions

```bash
docrag ask "What is correction (SCORR) data used for?"
docrag ask "What does ACK Return Code 01 mean?"
```

Each answer takes several seconds on CPU and lists the pages it came from.

Tell the model what the documents are about. This only changes the wording of
its instructions; retrieval is the same:

```bash
export RAG_DOMAIN="the US NIOP toll interoperability specification"
```

Without it, the default is "the provided documents".

### Step 8 (optional): Use it from the browser

```bash
uvicorn docrag.api:build_default_app --factory --port 8000
```

Open http://localhost:8000/docs, click **POST /ask**, then **Try it out**, type
a question and press **Execute**.

| Endpoint | Purpose |
|---|---|
| `POST /ask` `{"question": "..."}` | Answer with `citations`, `refused`, `refusal_reason`, `retrieved` (raw top-k with scores) and `latency_ms` |
| `POST /ingest` | Rebuild the index from `data/*.pdf`; returns `chunks` and any `skipped` unreadable files |
| `GET /health` | `{"ollama": true, "chunks": 250}` |

Errors return `{"detail": ...}`: 422 for a blank question or one over 500
characters, 409 if you haven't run ingest yet, 503 if Ollama isn't running,
400 if the PDFs are missing.

### Or run the API with Docker

After steps 2, 5 and 6, if you have Docker:

```bash
docker compose up --build
```

The container runs only the API and uses the Ollama already on your computer,
so the models aren't stored twice. This uses Linux host networking; for
macOS/Windows, follow the comment in `docker-compose.yml`.

### If something goes wrong

| Message | Fix |
|---|---|
| `error: Ollama is not reachable at http://localhost:11434` | Start Ollama: `ollama serve &` |
| `error: Index is empty; run ingest first` | Run `docrag ingest` (step 6) |
| `error: No PDFs to ingest` | Put PDFs in `data/` or run `./scripts/download_niop_docs.sh` (step 5) |
| `Ollama error: model ... not found` | Run the `ollama pull` commands (step 2) |
| `ensurepip is not available` when creating `.venv` | `sudo apt install python3-venv` |
| `warning: skipped file.pdf (...)` | That file is corrupt, encrypted or not a PDF; the others were indexed |
| `No text could be extracted ... need OCR` | Your PDFs are scanned images; run them through an OCR tool first |
| `docrag: command not found` | Activate the environment: `source .venv/bin/activate` |

### Settings (optional)

Change behaviour with environment variables, for example
`RAG_TOP_K=8 docrag ask "..."`:
`RAG_DOMAIN` ("the provided documents"), `OLLAMA_URL`, `RAG_CHAT_MODEL`, `RAG_EMBED_MODEL`, `RAG_CHUNK_SIZE` (800),
`RAG_CHUNK_OVERLAP` (150), `RAG_TOP_K` (5), `RAG_MIN_SCORE` (0.45),
`RAG_DATA_DIR` (data), `RAG_DB_DIR` (.chroma), `RAG_COLLECTION` (docs).

## Project layout

```text
docrag/
  config.py      settings from environment variables, validated
  models.py      immutable data types: Page, Chunk, Retrieved, Citation, Answer
  pdf.py         PDF → page text + table rows (pdfplumber)
  chunking.py    page-bounded overlapping chunks with section headings
  llm.py         Ollama client (embeddings + chat) behind a small protocol
  store.py       Chroma vector store, cosine similarity scores
  ingest.py      extract → chunk → embed → store
  retrieve.py    top-k search + score threshold
  generate.py    context-only prompt, [n] citation parsing, "Not found" detection
  pipeline.py    answer_question(): the one entry point used by API, CLI and eval
  api.py         FastAPI app: /ask, /ingest, /health
  cli.py         docrag ingest | ask | eval
  evaluate.py    gold-question metrics, results table, answers CSV
eval/            questions.yaml (gold set); `docrag eval` writes results.md and runs.jsonl here
scripts/         download_niop_docs.sh (public IBTTA PDFs for the demo)
tests/           unit + API tests (fake LLM) and one slow end-to-end test
```

## Evaluation (NIOP demo)

[`eval/questions.yaml`](eval/questions.yaml) has 30 questions: 25 answerable ones,
each with the document and page(s) that hold the answer, and 5 deliberately
unanswerable ones (FASTag class codes, Florida Turnpike rates, and so on).

```bash
docrag eval      # writes eval/results.md and eval/answers.csv
```

| Metric | Meaning |
|---|---|
| hit@k | Share of answerable questions where an expected page is in the top k chunks |
| MRR | Mean reciprocal rank of the first expected page |
| correct refusals | Share of unanswerable questions answered "Not found" |
| false refusals | Share of answerable questions wrongly refused |

Answer **faithfulness** is labelled by hand in `eval/answers.csv` rather than by
an LLM judge, because a 3B model grading its own answers isn't reliable.

### Baseline results (NIOP demo, 30 questions, laptop CPU)

| Setting | hit@5 | MRR | Correct refusals (5 unanswerable) | False refusals (25 answerable) |
|---|---|---|---|---|
| chunk 800 / overlap 150 / top-k 5 / min score 0.45 | **0.84** | 0.537 | **1.00** (5/5) | 0.04 (1/25) |

What this shows:

- **Retrieval works.** For 21 of 25 answerable questions, a page that holds the answer is
  in the top 5 chunks.
- **Refusal works.** All 5 off-topic questions (FASTag codes, Florida Turnpike rates, and so
  on) got "Not found", and only 1 answerable question was wrongly refused. Unanswerable
  questions still score about 0.6 similarity, so the model's refusal does this work, not
  the threshold.
- **Answer wording is the weak spot.** The 3B model sometimes answers with only citation
  markers (`[1]`), or copies the passage headers instead of writing a sentence. Those
  answers come back short or empty. The retrieved chunks are correct in these cases; the
  small model is what falls short. Next steps: clearer passage formatting in the prompt, or a larger
  chat model (`RAG_CHAT_MODEL`).

Full history: [`eval/results.md`](eval/results.md) and [`eval/runs.jsonl`](eval/runs.jsonl).

## Tests

```bash
pytest              # fast tests; Ollama is replaced by a deterministic fake
pytest -m slow      # end-to-end against a real local Ollama and the PDFs
```

## Limitations

- A 3B model on CPU is slow (several seconds per answer) and can phrase things loosely.
- Table extraction from PDFs isn't perfect. Very wide tables can be split across chunks.
- Scanned PDFs (images of pages) have no text to extract, so they're skipped; there's no OCR.
- Password-protected or corrupt PDFs can't be read. They are skipped with a warning, and the other files are still indexed.
- Works best in English; both models are mainly English.

## Demo documents

The demo uses only public documents published by IBTTA. The download script fetches
them; they aren't committed to this repository.

- NIOP Interface Control Document, Version 2.0 (May 2023)
- NIOP Business Rules, Appendix A (Reports), Version 1.0 (May 2023)

See the [IBTTA NIOP page](https://ibtta.org/nationwide-interoperability).
