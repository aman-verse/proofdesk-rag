# ProofDesk · Evidence review for AI vendors

A buyer asks how long your AI product keeps application logs. The platform handbook says 30 days. An operations addendum says 90. Which answer goes into the questionnaire?

**ProofDesk holds the answer and shows both clauses.** A reviewer can approve supported drafts and export the remaining questions as unresolved. Runs locally on CPU without an API key.

![A review of conflicting application log retention policies](preview.png)

## Who needs this?

Sales engineers and security leads at small AI vendors have to explain training data use, hosting, access controls and retention to buyers. The [Cloud Security Alliance AI-CAIQ](https://cloudsecurityalliance.org/artifacts/ai-consensus-assessments-initiative-questionnaire-ai-caiq) is one example of a structured AI assessment. [Vanta describes the questionnaire workflow](https://www.vanta.com/collection/trust/security-questionnaires) and already offers automation in this space.

The product hypothesis is that a small team handling sensitive policies would value a local review queue with transparent failure cases. To validate it, compare manual and assisted review time on the same questionnaire with independent reviewers. Track unsupported approvals and missed conflicts alongside time saved. There are no customer or time-savings claims here. All sample documents and questions are fictional.

## Run on Python 3.12

On Windows, run **run.bat** from a terminal. For manual setup, use the following commands. Activate the virtual environment with `source .venv/bin/activate` on macOS or Linux.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download.py
python -m uvicorn app:app --host 127.0.0.1 --port 8147
```

Open [the workspace](http://127.0.0.1:8147) or [FastAPI docs](http://127.0.0.1:8147/docs). The first setup downloads about 120 MB of model files from Hugging Face and verifies their SHA-256 digests. See the model cards for [MiniLM](https://huggingface.co/Xenova/all-MiniLM-L6-v2) and [FLAN-T5 Small](https://huggingface.co/Xenova/flan-t5-small). Inference runs locally.

## Give a 90-second demo

1. Open the training question. Compare the response with its source and expand **Inspect retrieval**. Approve the response.
2. Open **Conflict**. Identify both log retention periods. Explain why top-1 retrieval could hide the disagreement.
3. Open **Gap**. The only ISO certificate is in an expired file. Export CSV and check that only the approved answer is populated.
4. Click **New review**. Upload trusted text PDFs, UTF-8 TXT or Markdown files, add optional expiry dates, and paste questions or import [the one-column CSV](sample/questions.csv). One question per physical line. A new review or refresh clears previous approvals.

## Reuse an evidence library

Open **New review**, upload trusted documents, give the library a name and run the review. On the next review, choose that name under **Evidence source**. Enter a different question without re-uploading the files. Leave the name blank for a one-time upload.

The default is SQLite plus embedded Qdrant. The first saved review embeds the documents once. After a restart, [library.py](library.py) loads passages from SQL, rebuilds BM25 terms and queries the stored Qdrant vectors with each new question. Expiry is inclusive through the selected date and checked on every review. Expired documents are excluded from both search paths. Snapshots are immutable. Save revisions under a new name and use **Delete library** to remove old snapshots.

**Storage and privacy.** The default `.proofdesk/` directory is ignored by Git. OneDrive or another sync client may still copy it. For sensitive data, set `PROOFDESK_DATA` to a private, unsynced directory before starting the server. A named library retains extracted text, filenames, expiry dates, passage metadata and embeddings. Questions, approvals and original files are excluded from the library. Deleting a library does not erase an already displayed review, downloaded CSV or backup.

### PostgreSQL and Qdrant server options

To use PostgreSQL, point `PROOFDESK_DATABASE_URL` at an existing database with permission to create tables. To use a standalone Qdrant server, set `QDRANT_URL` and optionally `QDRANT_API_KEY`. Either backend can be switched independently. For example, in PowerShell with an existing local PostgreSQL database and credentials supplied through the PostgreSQL password file, run

```powershell
$env:PROOFDESK_DATABASE_URL = "postgresql://proofdesk@127.0.0.1:5432/proofdesk"
$env:QDRANT_URL = "http://127.0.0.1:6333"
python -m uvicorn app:app --host 127.0.0.1 --port 8147
```

Omit the Qdrant URL for embedded mode. Check **New review** for the active backend. Keep one worker and a matching catalog/vector store pair. Changing storage settings does not migrate data. Back up both stores together. SQL publishes a snapshot after its vectors are written. These are separate stores without a distributed transaction, so crashes can leave orphaned collections.

To exercise the PostgreSQL integration on Python 3.12, install the optional test dependency with `python -m pip install pgserver==0.1.4`, set `$env:TEST_POSTGRES = "1"` and run `python -m pytest test_library.py -q`. The API tests use temporary PostgreSQL instances and embedded Qdrant. The remaining storage tests use temporary SQLite databases. The restart test checks that only the query is embedded when a library is reopened.

## How it works

```mermaid
flowchart LR
  A[Policies] --> B[Exclude expired files]
  B --> C[Page and paragraph chunks]
  C --> D[BM25]
  C --> E[MiniLM cosine]
  D --> F[Rank fusion and reranking]
  E --> F
  F --> G{Evidence checks}
  G -->|Weak match| H[Gap]
  G -->|Competing clauses| I[Conflict]
  G -->|Candidate| J[FLAN-T5]
  J --> K[Sentence check or source fallback]
  K --> L[Reviewer approval]
  L --> M[CSV]
```

- [app.py](app.py) exposes review, library listing and deletion endpoints. Saving requires a name and the `X-ProofDesk: save` request header. This guards against accidental form submissions and provides no authentication. The demo caches only the fictional index. Multipart handling may use temporary files.
- [rag.py](rag.py) keeps page boundaries, splits paragraphs into windows of 120 words with 20 words of overlap and records the page, passage ordinal and document hash prefix. The § number is the passage position on that page.
- [inference.py](inference.py) uses ONNX Runtime, masked mean pooling and L2 normalization. Exact vector search fits the 500-passage limit. BM25 uses word frequencies and length normalization.
- Reciprocal rank fusion sums 1/(60 + rank) for positive hits in each top ten. Final score is 0.65 × cosine + 0.25 × query term coverage + 3 × RRF. This heuristic is not calibrated confidence.
- A similarity floor, named term checks and overlap thresholds can withhold answers. The top five passages are checked against the leader for similar wording with different durations or negation. FLAN-T5 receives the leading passage. A generated sentence must match a full source sentence exactly, otherwise the passage is quoted. A matching sentence can still be irrelevant or omit a qualification.
- [static/app.js](static/app.js) shows evidence, tracks approvals in browser memory and exports CSV with formula escaping. Approvals are UI state, not a signed audit trail.

## Reproduce the experiment

```sh
python -m pytest -q
python benchmark.py
```

Development results on **14 active passages, 16 evidence-bearing questions and 8 unsupported questions**. Recall averages the fraction of labeled passages returned per question. MRR averages reciprocal first relevant rank, with zero for misses. Both use only the 16 questions with evidence.

| Retrieval method | MRR@5 | Recall@3 |
|---|---:|---:|
| BM25 | 0.781 | 0.812 |
| MiniLM | 1.000 | 1.000 |
| Reciprocal rank fusion | 0.958 | 1.000 |
| Fusion + heuristic reranking | 0.958 | 1.000 |

Dense retrieval won on first relevant rank. The extra scoring complexity did not improve this corpus. The hybrid path is useful for inspecting how lexical matches change ranking. Compare on a larger set of unseen policies with exact control identifiers before choosing a production default.

The routing check matched **20/24** expected draft, conflict or gap labels. Four paraphrases were incorrectly withheld. The benchmark prints each error. These questions informed threshold and guard changes, so this is a development score. It measures routing separately from generation and does not establish answer accuracy. See the [interview guide](INTERVIEW.md).

## Boundaries

For one local reviewer using trusted files. Keep the server on loopback. No authentication, tenant isolation, persistent history, OCR, table reconstruction or formal compliance verification. Up to eight documents, 5 MB and 60 pages each, 500 total passages and 25 questions per request. Scanned or blank PDF pages are rejected. File expiry relies on reviewer input. The sample legacy file is explicitly excluded. English capitalization and conflict rules can miss contradictions or flag valid differences in scope. Treat all drafts as unverified until checked against the original policies.
