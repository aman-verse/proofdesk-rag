# Explaining ProofDesk in a placement interview

## Opening pitch

“I built a local assistant for teams responding to AI vendor assessments. It retrieves policy passages, detects some conflicting clauses, and produces a cited draft only when the evidence passes checks. I measured retrieval separately from the decision to answer. The most interesting failure was finding the right passage and still refusing to use it.”

## Questions to practice

**Why use retrieval?** Policies change. Keeping them outside model weights lets a reviewer replace expired documents and inspect the exact source used for each answer.

**Why hybrid search?** BM25 rewards rare terms and identifiers. Dense vectors can find paraphrases. Their scores have different scales, so rank fusion uses positions. A rare lexical match can still promote the wrong passage. Show the dense-only result honestly.

**Why use overlap?** A qualification may begin at the end of one window and finish in the next. Overlap helps keep both together at the cost of duplication. Page boundaries simplify attribution but can split a cross-page rule.

**Why rerank?** The first retrieval stage emphasizes finding candidates. The heuristic combines semantic similarity, coverage and fused rank. It is not a learned cross-encoder. Try a cross-encoder only after building a larger evaluation set and measuring additional latency.

**Can the model hallucinate?** Yes. The decoder can generate unsupported text. The exact sentence check prevents new wording from reaching the reviewer. Even a copied sentence can be about the wrong product, time period or customer tier.

**Why does retrieval success differ from answer success?** Run the benchmark and examine “Where are client files located?” The correct passage ranks highly but misses an evidence threshold. Lowering that threshold can also increase unsupported drafts.

**What survives a restart?** Each named snapshot has a SQL catalog entry and its own Qdrant collection. The SQL entry supplies the passages for lexical search and the eligible point IDs for vector search. The restart test checks that only the new question is embedded. Expiration is evaluated again when reopening a library.

**How would you scale it?** The current implementation asks Qdrant for all eligible scores to preserve the small-corpus ranking formula. At larger sizes, retrieve separate top-k candidate sets, measure recall loss against exact search, batch ingestion in workers and enforce tenant permissions before retrieval. Measure p95 latency, reviewer correction rate and unsupported approvals on held-out vendors.

## Résumé bullet

Built a local FastAPI RAG application for AI vendor questionnaires using BM25, MiniLM, reciprocal rank fusion and FLAN-T5. Implemented page citations, conflict checks and reviewer-approved CSV export, and compared four retrieval methods on a 24-question synthetic development set.
