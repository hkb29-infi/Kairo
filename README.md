# Kairo

Kairo answers questions from your own documents and names the files it used. It
runs on one computer with no accounts, and can use Gemini to write the answers.

- **Ingestion:** 1,000-character chunks with 150 characters of overlap, split at
  paragraph, then sentence, then word boundaries. Only changed text is
  re-embedded.
- **Storage:** persistent ChromaDB, as a local folder, a shared server or Chroma
  Cloud.
- **Retrieval:** similarity, MMR, or hybrid (vectors plus BM25 keywords).
- **Answers:** quoted from the documents, or written by Gemini from versioned
  prompts.
- **A/B testing:** stable user assignment, feedback and a results summary.
- **Evaluation:** a 20,958-document corpus with 2,000 labelled questions, and a
  benchmark that needs no API key.

## Measured results

1,000 held-out questions against 20,959 documents (24,640 chunks) on a 4-CPU
Linux machine, returning 10 results per query. Hit@3 is how often the document a
question was written about is in the top three results. Times cover embedding the
question and searching, not writing the answer.

| Embeddings | Retrieval | Hit@1 | Hit@3 | MRR@10 | p50 | p95 |
| --- | --- | --- | --- | --- | --- | --- |
| Word matching (`hash`) | Similarity | 30.5% | 41.2% | 0.366 | 4 ms | 5 ms |
| Word matching (`hash`) | MMR | 30.5% | 40.3% | 0.362 | 5 ms | 6 ms |
| Word matching (`hash`) | Hybrid | 39.7% | 57.9% | 0.518 | 11 ms | 20 ms |
| Semantic (`minilm`) | Similarity | 59.7% | 77.6% | 0.697 | 31 ms | 42 ms |
| Semantic (`minilm`) | MMR | 59.7% | 74.4% | 0.675 | 35 ms | 46 ms |
| Semantic (`minilm`) | **Hybrid** | **70.3%** | **85.9%** | **0.792** | 39 ms | 50 ms |

With semantic embeddings, hybrid search finds the right document in the top three
11% more often than similarity search (95% interval: 8% to 14%). MMR does 4% worse
(2% to 6%): it favours varied results, and each question here has one right
document. These numbers measure retrieval, not the quality of generated answers.
Full reports are in `evaluation/benchmark-*.json`.

## Run locally

From the repository root, copy the local configuration template and install
the local/test dependencies:

```powershell
Copy-Item .env.example .env
python -m pip install -r requirements-dev.txt
```

The example config selects local mode and a development-only API key. Keep
the server bound to `127.0.0.1`; do not reuse that key or expose this
development setup to a network.

Put `.txt` documents under `data/` and index them:

```powershell
python ingest.py
```

Re-running this embeds only new or changed chunks and deletes outdated chunks of
edited files. Add `--prune` to also delete chunks of files you removed. Restart
running servers afterwards, because hybrid search loads its keyword index once.

`KAIRO_EMBEDDINGS` selects the embedding model. Each has its own collection, so
run `python ingest.py` again after changing it.

| Value | What it does |
| --- | --- |
| `minilm` | Semantic search with all-MiniLM-L6-v2 on your CPU. Downloads 80 MB once. Set in `.env.example`. |
| `hash` | Matches words and spelling only. No download. Used when nothing is set. |
| `gemini` | Gemini embeddings. Needs `GOOGLE_API_KEY` and `requirements-gemini.txt`. |

Start the browser demo, which calls the same real local RAG service as the API:

```powershell
python -m uvicorn demo:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) and try asking
“Who is Bernard?” against the checked-in sample. Or use the CLI:

```powershell
python main.py
```

### Gemini answers over local documents

Without Gemini, Kairo quotes the most relevant sentences instead of writing an
answer. To generate answers, you need only a Google API key:

```powershell
python -m pip install -r requirements-gemini.txt
```

Then set `KAIRO_ANSWERER=gemini` and `GOOGLE_API_KEY` in `.env`. Set
`GEMINI_MODEL` to choose the model. Since December 1, 2026, requests for
`gemini-2.5-flash` are reported to be served by `gemini-3.5-flash-lite`. Check
Google's [deprecations page](https://ai.google.dev/gemini-api/docs/deprecations)
before you name the model that produced a result.

The HTTP API requires `KAIRO_API_KEY` and the development config provides a
local-only example value. The browser page receives this key to make localhost
requests, so use the included demo only on loopback. Configure TLS, real
credentials, and deployment-level security before any network exposure.

## Optional Gemini and Chroma Cloud mode

Install the additional cloud and RAGAS dependencies:

```powershell
python -m pip install -r requirements-cloud.txt
```

This mode stores vectors in Chroma Cloud. Set `KAIRO_MODE=cloud` in `.env` and configure:

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY` | Gemini generation and embedding API key |
| `CHROMADB_API_KEY` | ChromaDB Cloud API key |
| `TENANT_ID` | ChromaDB Cloud tenant |
| `DATABASE_ID` | ChromaDB Cloud database |
| `KAIRO_API_KEY` | Bearer key required by the HTTP API |
| `GEMINI_MODEL` | Optional generation model (default `gemini-2.5-flash`) |
| `GEMINI_JUDGE_MODEL` | Optional RAGAS judge model (default `gemini-2.5-flash`) |

Re-run `python ingest.py` after selecting cloud mode to index your documents
into the cloud collection. Start the API directly with:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The API's `POST /query` accepts a JSON body such as:

```json
{
  "question": "What does the handbook say about leave?",
  "retrieval_mode": "mmr",
  "k": 3
}
```

Include an `Authorization: Bearer <KAIRO_API_KEY>` header. `retrieval_mode` is
`mmr` (default), `similarity` or `hybrid`, and `prompt_version` is `v1` (default)
or `v2`, which cites numbered passages. The response includes the answer, the
retrieved contexts and their source files, retrieval time, and end-to-end time.

## A/B testing

Set `KAIRO_EXPERIMENT=experiment.json` and send a `user_id` with each query, but
no `retrieval_mode` or `prompt_version`. Each user is assigned to one variant and
keeps it. The checked-in experiment compares MMR with hybrid search; edit the
file to compare prompts instead, which only matters with Gemini answers.

| Request | Purpose |
| --- | --- |
| `POST /query` with `user_id` | Answers with the user's variant and returns a `request_id` |
| `POST /feedback` with `request_id`, `helpful` | Records whether the answer helped |
| `GET /experiments/summary` | Compares helpful rate and latency per variant |

The summary gives a p-value once each variant has 30 users who left a rating.
Decide how many users you need before you start, because checking repeatedly and
stopping at the first low p-value gives false positives. The log stores a hash
of the user id and no question text.

## Run several servers

Docker Compose starts three API replicas behind nginx, all using one Chroma
server. Set `KAIRO_API_KEY` in `.env`, then:

```powershell
docker compose run --rm api python ingest.py
docker compose up --build
```

The API is at `http://127.0.0.1:8000`, and the `X-Served-By` response header
shows which replica answered. Start more with `docker compose up --scale api=5`.
This runs on one machine: Chroma is a single instance, and the A/B log is a
SQLite file on a shared volume. Going beyond one machine needs Chroma Cloud or a
Chroma cluster, and a networked database for the log.

## Retrieval benchmark

```powershell
python corpus.py      # downloads 20,958 documents and the labelled questions
python ingest.py      # about 10 minutes with minilm on 4 CPU cores
python benchmark.py --output evaluation/benchmark-minilm.json
```

The corpus is [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/)
(CC BY-SA 4.0): passages from 490 Wikipedia articles, 740 characters on average,
with questions written by people. Use `--questions evaluation/squad_tune.jsonl`
while changing settings, so the test set stays unseen.

## RAGAS evaluation (needs a Google API key)

Create a hand-reviewed JSONL dataset with at least 50 real questions and
reference answers based on your corpus. Each non-empty line has this form:

```json
{"question":"What is the documented leave approval process?","reference":"The answer verified against the source documents."}
```

The questions written by `corpus.py` also work. Install
`requirements-cloud.txt`, set `KAIRO_ANSWERER=gemini` and `GOOGLE_API_KEY`, then
run:

```powershell
python evaluate_rag.py --dataset evaluation/squad_test.jsonl --max-samples 100
```

The harness compares similarity with MMR on the same questions and uses Gemini
as a RAGAS judge for context precision, faithfulness, and answer relevancy. It
reports the composite (the arithmetic mean of those three metrics), relative
change, per-example scores, dataset hash, and mean/p50/p95 latency. Evaluation
calls Gemini and may incur API costs. This comparison has not been run yet, so
there is no measured answer-quality improvement to report.

## Tests

```powershell
python -m pytest -q
```
