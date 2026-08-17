# Canonical Project Structure — `local_rag_lab/`
*(Read this once, then use it as a map. Every practical lab in every module below
tells you exactly which file(s) it creates or edits, but this file is the single
source of truth for where everything lives and why it's organized that way. Your
course's own practicals (`P0-P14`) established this convention — modules 15-26 extend
it consistently, using the same naming pattern, even though there's no source
practical lesson for them.)*

## Why this structure, and why it matters enough to document separately

Your course's practicals build **one continuously-growing project**, not 26 disposable
scripts. `P0` creates the skeleton; `P1` adds the first working pipeline inside it;
`P4` adds hybrid retrieval *alongside* what `P1` built, not instead of it; `P9` adds
multi-hop retrieval that *calls into* the retriever `P4`-`P7` built. If you don't keep
this structure consistent, by Module 10 you'll have five different half-finished RAG
pipelines in five different folders and no idea which one is "the real one." This file
exists so that never happens.

**The convention, stated once:**
- One feature = one file in `src/`, named after the noun it implements
  (`chunker.py`, not `chunk_stuff.py` or `module5.py`).
- Every feature file `X.py` gets a matching `tests/test_X.py` — a script you actually
  run to confirm that piece works *in isolation*, before wiring it into the full
  pipeline. This is why your course's practicals almost never have you debug the
  whole system at once — you debug one file at a time, against its own test.
- Files meant for you to run and *read the output of* (not real automated tests) are
  named `inspect_X.py` — e.g. `inspect_reranking.py` prints before/after rankings so
  you can eyeball whether reranking is doing something sensible. These are learning
  tools, not CI tests.
- Configuration lives in exactly one place, `src/config.py`, and grows across the
  whole course — never hard-code a limit, model name, or threshold anywhere else.

## The full tree, annotated by which module introduces each file

```
local_rag_lab/
│
├── models/                          # (Module 1) local model cache if you export any
├── data/
│   ├── knowledge.txt                # (Module 1) tiny hand-written test corpus
│   ├── python.txt                   # (Module 3) slightly larger test corpus
│   └── rag.db                       # (Module 3+) SQLite metadata store, if used
│
├── embeddings/                      # (Module 2) cached embedding arrays, optional
│
├── vector_db/
│   └── chroma/                      # (Module 3) persistent Chroma collection
│
├── src/
│   ├── config.py                    # (Module 1) THE resource governor — grows every module
│   ├── test_llm.py                  # (Module 1) first Python→Ollama connection check
│   ├── chunker.py                   # (Module 1→5) chunking strategies, upgraded over time
│   ├── embedder.py                  # (Module 1→2) embedding wrapper
│   ├── vector_store.py              # (Module 1→3) in-memory, then Chroma-backed
│   ├── rag.py                       # (Module 1) the first end-to-end pipeline script
│   ├── ingest.py                    # (Module 3→4) writes the vector DB
│   ├── query.py                     # (Module 3) reads the vector DB
│   ├── keyword_search.py            # (Module 6) BM25 index
│   ├── hybrid_retriever.py          # (Module 6→9) fusion, then +metadata/temporal filters
│   ├── hybrid_rag.py                # (Module 6) wires hybrid_retriever into generation
│   ├── reranker.py                  # (Module 7) cross-encoder reranking
│   ├── query_transformer.py         # (Module 8) rewrite / expand / route
│   ├── query_decomposer.py          # (Module 8→9) compound-question decomposition
│   ├── evidence_aggregator.py       # (Module 9) multi-part evidence + coverage checks
│   ├── context_assembler.py         # (Module 10) dedup / MMR / conflict / packing
│   ├── claim_verifier.py            # (Module 11) claim extraction + NLI verification
│   ├── iterative_retriever.py       # (Module 12) bounded multi-hop loop
│   ├── entity_extractor.py          # (Module 13) LLM-based graph extraction
│   ├── evidence_graph.py            # (Module 13) bounded in-memory graph
│   ├── graph_retriever.py           # (Module 13) target-aware traversal
│   ├── decision_engine.py           # (Module 14/23) routes a request to a pipeline tier
│   ├── eval_framework.py            # (Module 15) Recall@K / MRR / faithfulness scoring
│   ├── llm_judge.py                 # (Module 15) position-bias-aware pairwise judge
│   ├── trace.py                     # (Module 16) structured per-request execution trace
│   ├── failure_classifier.py        # (Module 16) root-cause classifier over a trace
│   ├── authz.py                     # (Module 17) RBAC/ABAC policy engine
│   ├── secure_cache.py              # (Module 17/19) tenant-scoped cache key + store
│   ├── tool_validator.py            # (Module 17) independent tool-call validation
│   ├── versioned_store.py           # (Module 18) VersionedDocument + content hashing
│   ├── index_registry.py            # (Module 18) blue/green index build & switch
│   ├── tombstones.py                # (Module 18) soft-delete index wrapper
│   ├── perf_timing.py               # (Module 19) per-stage latency instrumentation
│   ├── budget.py                    # (Module 19/23) request-level latency/token/cost budgets
│   ├── circuit_breaker.py           # (Module 20) CLOSED/OPEN/HALF_OPEN breaker
│   ├── resumable_ingest.py          # (Module 20) checkpointed, idempotent batch ingestion
│   ├── conflict_detector.py         # (Module 21) claim-level conflict classification
│   ├── trust_scoring.py             # (Module 21) authority/reliability/evidence aggregation
│   ├── temporal_router.py           # (Module 22) query temporal-intent classification
│   ├── bitemporal_store.py          # (Module 22) valid-time vs system-time document model
│   ├── knowledge_cache.py           # (Module 22) dependency-aware cache invalidation
│   ├── provenance.py                # (Module 24) AnswerProvenance / ClaimProvenance records
│   ├── governance_gate.py           # (Module 24) pre-indexing quality/approval gate
│   ├── late_interaction.py          # (Module 25) MaxSim token-level scoring
│   ├── coverage_reranker.py         # (Module 25) coverage-aware, contradiction-aware reranking
│   └── architecture_decision.py     # (Module 26) the complexity-ladder decision tree
│
└── tests/
    ├── test_chunker.py              # (Module 1, extended Module 5)
    ├── test_hybrid.py               # (Module 6)
    ├── test_reranker.py             # (Module 7)
    ├── test_query_transformer.py    # (Module 8)
    ├── test_query_decomposer.py     # (Module 8/9)
    ├── test_evidence_aggregator.py  # (Module 9)
    ├── test_iterative_retriever.py  # (Module 12)
    ├── test_evidence_graph.py       # (Module 13)
    ├── test_graph_retriever.py      # (Module 13)
    ├── inspect_query.py             # (Module 8) run-and-read query rewrite output
    ├── inspect_reranking.py         # (Module 7) run-and-read before/after ranking
    ├── inspect_decomposition.py     # (Module 9) run-and-read sub-question breakdown
    ├── inspect_evidence.py          # (Module 9) run-and-read evidence coverage report
    ├── inspect_hops.py              # (Module 12) run-and-read multi-hop trace
    ├── inspect_graph_retrieval.py   # (Module 13) run-and-read graph path found
    └── inspect_graph_iterations.py  # (Module 13) run-and-read stateful graph loop
```

## How to read a practical lab from here on

Every code block in every module below now opens with a comment header of the form:
```python
# FILE: src/whatever.py
# STATUS: new file | edits existing file from Module N
```
Follow that instruction literally — create the file at that exact path relative to
`local_rag_lab/`. When a lab says "run it," it means `python src/whatever.py` (or
`python tests/test_whatever.py`) from the `local_rag_lab/` root with your virtual
environment active.

## `src/config.py`'s full growth across the course, for reference

Rather than repeating the whole file in every module, here's where each block of
`config.py` was introduced — check back here if a later module references a constant
you don't recognize:
```python
# --- Module 1 ---
MODEL_FAST = "llama3.2:3b"
MODEL_SMART = "qwen2.5:7b"
MAX_CONTEXT_TOKENS = 2048
TOP_K = 2
CHUNK_SIZE = 500

# --- Module 5 ---
CHUNK_OVERLAP_RATIO = 0.15

# --- Module 3/7 ---
CANDIDATE_TOP_K = 5
RERANK_TOP_K = 2
RRF_K = 60

# --- Module 12/13 ---
MAX_HOPS = 3
MIN_NEXT_QUERY_LENGTH = 8
MAX_GRAPH_ENTITIES = 50
MAX_GRAPH_EDGES = 100
MAX_GRAPH_HOPS = 2

# --- Module 10 ---
NEAR_DUPLICATE_THRESHOLD = 0.92
MMR_LAMBDA = 0.7

# --- Module 11 ---
GENERATION_MAX_TOKENS = 300
VERIFICATION_MODEL = MODEL_FAST

# --- Module 19/23 ---
CONCURRENCY = 1
RETRIEVAL_BUDGET = {"max_calls": 4, "max_documents": 100, "max_tokens": 12_000}
```
