# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

QuarterLens: a chat app that answers questions about Infosys FY2026 financial reports. A Next.js UI proxies questions to a Python (FastAPI) retrieval service. The service runs hybrid search over a small set of figure chunks, then asks an LLM to answer using only the retrieved excerpts.

## Commands

Windows/PowerShell project. The npm scripts hardcode `.venv\Scripts\python`, so the venv must live at the repo root.

```powershell
npm install
python -m venv .venv                       # financial-retrieval/.python-version is 3.12 (Vercel); 3.11 also works locally
.\.venv\Scripts\python -m pip install -r .\financial-retrieval\requirements-index.txt   # local superset; requirements.txt is the slim runtime set Vercel installs

npm run index          # export-chunks (TS -> chunks.jsonl) then build the Chroma vector index
npm run pipeline       # start the Python service on http://127.0.0.1:8765
npm run dev            # Next.js on http://localhost:3000 (needs the pipeline running)
npm run build          # production build
npm run check-answers  # assertions against the legacy rule-based answerer (lib/answer.ts)
```

There is no test runner or linter configured. `check-answers` is the only automated check, and it does not exercise the Python pipeline. To exercise retrieval, run `financial-retrieval/src/evaluate_retrieval.py` from the repo root. It resolves paths from `Path.cwd()`, unlike the other modules.

Secrets go in a root `.env` (`AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `OPENAI_API_VERSION`, `AZURE_OPENAI_MODEL_NAME`, `LLM_PROVIDER=azure`). `api_server.py` loads it. If `LLM_PROVIDER` isn't `azure`, it falls back to a local Ollama model (`OLLAMA_MODEL`, `OLLAMA_URL`).

`/api/ask` is rate limited per IP (`lib/rate-limit.ts`; `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`, `RATE_LIMIT_GLOBAL_PER_DAY`) and per browser session (`SESSION_QUESTION_LIMIT`, default 2 per 24 h, tracked by the `ql_session` cookie; failed questions are refunded). It uses Upstash Redis when `KV_REST_API_URL`/`KV_REST_API_TOKEN` (or `UPSTASH_REDIS_REST_URL`/`UPSTASH_REDIS_REST_TOKEN`) are set, otherwise per-instance memory.

## Architecture

Request path: `components/ChatWorkspace.tsx` → `POST /api/ask` (`app/api/ask/route.ts`) → `PIPELINE_URL` (default `http://127.0.0.1:8765`) `/ask` → `financial-retrieval/src/api_server.py`.

- `route.ts` is a thin proxy. It returns a 503 telling the user to run `npm run pipeline` if the Python service is unreachable.
- `api_server.py` `answer_question()` takes a global lock, calls `retrieval.retrieve()`, keeps the top 4 chunks (`TOP_K`), builds the prompt context, and calls Azure or Ollama. It then maps the results into the UI's response shape: `headline`, `citations`, `table`, `evidence`. It rewrites the model's `[S1]` citation tags to `[E1]` to match the evidence card IDs.
- `retrieval.py` is the core: BM25 and vector search (`all-MiniLM-L6-v2`) are fused with RRF, then reranked by a cross-encoder. `retrieval_text()` is the single text representation used for BM25, embeddings, and reranking, so changing it requires rebuilding the index. `retrieve()` raises if the chunk IDs on disk differ from the IDs in `embeddings.npz`.
- Query-time models run on ONNX Runtime (`onnx_models.py`, files in `financial-retrieval/models/`), not PyTorch, and vector search is a numpy dot product over `artifacts/vector_store/embeddings.npz`. This is deliberate: torch + chromadb + sentence-transformers made the Vercel bundle 5.7 GB against a 500 MB limit. Keep `requirements.txt` free of those packages. They live in `requirements-index.txt`, which is for building the index and the debugging CLIs. Those CLIs and `build_vector_index.py` still use Chroma and sentence-transformers.
- The BM25 index is rebuilt from `chunks.jsonl` on every query. Only the vectors are persisted.

### The corpus is authored in TypeScript

The indexed chunks are generated from hand-curated data in `lib/corpus.ts`, not parsed from PDFs at runtime.

1. `scripts/export-chunks.ts` serializes `CHUNKS` to `financial-retrieval/artifacts/chunks/infosys/chunks.jsonl`.
2. `build_vector_index.py` embeds those chunks into `financial-retrieval/artifacts/vector_store/chroma` and also writes `artifacts/vector_store/embeddings.npz`, which is what the live service reads.

To change the data, edit `lib/corpus.ts` and run `npm run index`. Editing `chunks.jsonl` directly would be overwritten.

### Legacy and side code (not on the live request path)

- `lib/answer.ts` is a regex-based answerer over `lib/corpus.ts`. It's used only by `scripts/check-answers.ts`. The UI no longer calls it.
- `normalize.py`, `chunk_records.py`, and `validate.py` belong to an earlier Docling-JSON-to-chunks pipeline. Its raw inputs (`financial-retrieval/data/raw/`) are gitignored, and `ingest.py` is empty.
- `chat_app.py` is a Streamlit UI. `hybrid_search.py`, `retrieve_bm25.py`, and `search_vectors.py` are CLI debugging tools.

## Deployment

`vercel.json` defines two Vercel Services: the Next.js `app` and the Python FastAPI `financial-retrieval` service (entrypoint `src.api_server:app`). The `PIPELINE_URL` env var is injected into the app through a service binding. The chunk files, `embeddings.npz`, and the ONNX model files (`financial-retrieval/models/`, about 175 MB) are committed to git so the deployed Python service can read them without downloading anything. Rebuild and commit them after corpus changes. A Next.js-only host cannot answer questions.
