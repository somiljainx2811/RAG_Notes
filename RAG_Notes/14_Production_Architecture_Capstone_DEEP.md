# Deep Module 14 — Production Architecture Blueprint & Capstone Project

## 1. Why a synthesis module matters

Across thirteen modules you've built dozens of individually-working pieces:
embeddings, HNSW search, ingestion pipelines, four chunking strategies, hybrid
retrieval, cross-encoder reranking, query transformation, parent-child retrieval,
context assembly, claim verification, iterative multi-hop retrieval, and bounded graph
traversal. **Each piece works in isolation. The actual skill this course is teaching
is knowing how they fit together, and knowing which ones a given problem actually
needs.** That's what this module is for.

## 2. The complete architecture, traced end to end, with the module responsible for each box

```
                         DOCUMENT SOURCES
                    PDF / DOCX / HTML / DB / API
                              │
                              ▼
                  Deep Module 4 — INGESTION
        Connectors → Extraction → Structure detection →
                Cleaning → Idempotent hashing
                              │
                              ▼
                  Deep Module 5 — CHUNKING
     Structure-aware / recursive + contextual headers
          (parent-child data model established)
                              │
                              ▼
                  Deep Module 2 — EMBEDDING
              Bi-encoder, normalized vectors
                              │
                              ▼
        Deep Module 3 — VECTOR STORAGE + ANN INDEX
          Chroma / HNSW, metadata attached
                              │
                              │
     USER QUERY ──────────────┤
              │               │
              ▼               │
     Deep Module 8 — QUERY    │
     TRANSFORMATION           │
     rewrite / decompose /    │
     route / HyDE             │
              │               │
              └───────┬───────┘
                       ▼
      Deep Module 6 — HYBRID RETRIEVAL
      Dense + BM25 → Reciprocal Rank Fusion
                       │
                       ▼
  (compound/relational question?) ──yes──► Deep Modules 12/13
       │no                                  MULTI-HOP / GRAPH-GUIDED
       ▼                                    RETRIEVAL (iterative, bounded)
  Deep Module 7 — RERANKING                          │
  Cross-encoder, candidate → top-K                    │
       │                                              │
       └───────────────────┬──────────────────────────┘
                            ▼
              Deep Module 9 — ADVANCED PATTERNS
      Parent-child expansion, metadata/temporal
             filtering, evidence aggregation
                            │
                            ▼
              Deep Module 10 — CONTEXT ENGINEERING
     Authorization filter → dedup → MMR diversity →
     compression → conflict detection → ordering →
              token-budget packing
                            │
                            ▼
                      LLM GENERATION
                            │
                            ▼
            Deep Module 11 — GROUNDED GENERATION
      Answerability check → claim extraction →
    evidence mapping → NLI verification → repair →
             abstention/caveats → citations
                            │
                            ▼
                  FINAL ANSWER + CITATIONS
```

Notice what this diagram actually is: it's Module 1's original three-stage sketch
(`Ingestion → Retrieval → Generation`) with every box now expanded into the real
mechanism that implements it. If a wrong answer shows up anywhere in this system, this
diagram is your first debugging tool — walk it top to bottom.

## 3. The resource governor, fully grown — a config file that IS the architecture

Deep Module 1 introduced `config.py` with four values. By now, a real system's
resource governor looks like this — **every module you built added a knob here, and
every knob encodes a real tradeoff you now understand the reasoning behind**. (This
is the same file `00_PROJECT_STRUCTURE.md` tracks growth-by-growth; if any constant
below looks unfamiliar, that file tells you exactly which module introduced it and
why.)

```python
# --- Models (Module 0/1) ---
MODEL_FAST = "llama3.2:3b"          # plumbing, extraction, hop-planning
MODEL_SMART = "qwen2.5:7b"          # final generation, verification

# --- Chunking (Deep Module 5) ---
CHUNK_SIZE = 500
CHUNK_OVERLAP_RATIO = 0.15

# --- Vector search (Deep Module 3) ---
HNSW_EF_SEARCH = 50                 # live recall/latency tuning knob
HNSW_M = 16

# --- Retrieval (Deep Modules 3, 6, 7) ---
CANDIDATE_TOP_K = 5                 # per retrieval method, before fusion
RERANK_TOP_K = 2                    # after cross-encoder reranking
RRF_K = 60

# --- Query decomposition / evidence (Deep Module 9) ---
MAX_SUBQUERIES = 3
GLOBAL_EVIDENCE_TOP_K = 6

# --- Multi-hop / Graph (Deep Modules 12, 13) ---
MAX_HOPS = 2                        # start small; raise deliberately once trusted
MIN_NEXT_QUERY_LENGTH = 8
MAX_GRAPH_ENTITIES = 50
MAX_GRAPH_EDGES = 100
MAX_GRAPH_HOPS = 2
MAX_GRAPH_EVIDENCE = 4

# --- Context (Deep Module 10) ---
CONTEXT_MAX_TOKENS = 1200
NEAR_DUPLICATE_THRESHOLD = 0.92
MMR_LAMBDA = 0.7                    # relevance vs diversity balance

# --- Generation / Verification (Deep Module 11) ---
GENERATION_MAX_TOKENS = 300
VERIFICATION_MODEL = MODEL_FAST     # cross-model verification, not self-verification
MAX_REPAIR_ATTEMPTS = 2

# --- Concurrency ---
CONCURRENCY = 1
```

**Why this file matters more than it looks.** Every one of these values, if you
changed it in isolation, would ripple through the system in a way you can now
predict: raise `HNSW_EF_SEARCH` → better recall, worse latency (Deep Module 3, §21-22).
Lower `CHUNK_SIZE` → better precision, more chunks, more storage (Deep Module 5,
§29). Raise `MAX_HOPS` without `seen_queries` tracking → runaway loop risk (Deep
Module 12, §13-14). This file *is* the architecture, legible in one screen — production
teams treat changes to it as a reviewed engineering decision, not a casual tweak,
because every value encodes a tradeoff between quality, latency, and cost that someone
deliberately chose.

## 4. The debugging discipline, fully assembled

When an answer is wrong, walk the chain — now with the specific module and specific
failure-taxonomy entry to check at each step:

```
Was the data correct?               → Deep Module 4 (ingestion quality gates)
Was it chunked correctly?           → Deep Module 5 (fragmentation/dilution)
Was it embedded correctly?          → Deep Module 2 (model version consistency)
Was the query understood?           → Deep Module 8 (retrieval drift)
Was the right evidence retrieved?   → Deep Module 6/7 (candidate recall ceiling)
                                       or Deep Module 12/13 (multi-hop/graph) if compound
Was context assembled well?         → Deep Module 10 (Failures 3: context dropped)
Did the LLM reason/generate well?   → Deep Module 11 (Failures 4-5: interpretation/generation)
```

This directly extends Module 1's original 7-item failure taxonomy and Deep Module
10's 5-stage refinement of it. By this point in the course you have, for the first
time, a debugging process that can actually *localize* a failure to one specific
stage — rather than the beginner's instinct to "tweak the prompt" regardless of where
the problem actually originated.

## 5. The three architectural tiers — matching complexity to the actual problem

One of the most important lessons from Deep Module 13 (§25-27) deserves restating as
its own principle, because it governs the whole system, not just the agentic parts:

```
TIER 1 — Static pipeline
  Dense/hybrid retrieval + reranker + LLM
  Use when: the workflow is fully known in advance (FAQ, simple lookup)

TIER 2 — Planned multi-step
  Query decomposition + iterative multi-hop + evidence aggregation
  Use when: the question is compound but the retrieval pattern is predictable

TIER 3 — Agentic
  Dynamic tool selection + planning + verification + provenance graphs
  Use when: the workflow is genuinely uncertain and can't be predetermined
```

A query classifier (Deep Module 8's adaptive retrieval, Deep Module 13's cascaded
architecture) routes each incoming question to the *cheapest tier capable of
answering it correctly* — not to the most sophisticated tier available. This single
routing decision is often the highest-leverage architectural choice in a real system,
because most real-world query traffic is Tier 1, and paying Tier 3 costs for it would
be a very expensive mistake.

## 6. Security, threaded through every layer — a cross-cutting summary

Security in this architecture isn't one box — it's a property that has to hold at
every stage, and by this point you've seen the same principle restated in a new
context in nearly every module:

```
Ingestion (Deep Module 4)   → ACL metadata attached at write time, never inferred later
Retrieval (Deep Module 7)   → authorization filters BEFORE candidates are generated
Context (Deep Module 10)    → retrieved content treated as DATA, never INSTRUCTIONS
Generation (Deep Module 11) → citations verified, not just present
Agentic (Deep Module 13)    → tool access gated by the same authorization as documents
```

**The single sentence that ties all five together:** never rely on vector similarity,
prompt wording, or the LLM's own judgment as your only security boundary — security
has to be enforced by code, at the specific stage where the sensitive content or
action first becomes possible, not hoped for at a later stage.

## 7. What "production-ready" actually means, now that you can define it precisely

Before this course, "production-ready RAG" might have sounded like "it works when I
test it." You can now define it much more rigorously, in the exact terms this course
has built:

- **Correctness** — grounded answers, verified claims, correct abstention (Deep
  Module 11)
- **Recall** — the right evidence reliably makes it into the candidate set (Deep
  Modules 6-7)
- **Latency** — measured at p50 *and* p99, not just average (Deep Module 3, §35)
- **Cost** — model tier, candidate count, and hop count all deliberately bounded
  (every module's resource governor entries)
- **Security** — authorization enforced architecturally at every stage (§6 above)
- **Observability** — every stage logs enough to reconstruct why a specific answer
  happened (Deep Module 10, §30; Deep Module 13, §33)
- **Freshness** — version/temporal metadata resolves conflicting or outdated evidence
  correctly (Deep Module 9, §13-15; Deep Module 11, §28)

A system that's strong on some of these and weak on others isn't "partially
production-ready" — it has a specific, nameable gap, and you now have the vocabulary
to say exactly which one.

## 8. Where this course continues (a fuller map than the revision notes gave)

You now have the complete **Level 0 + Level 1 + start of Level 2** of your original
100-lesson curriculum. Your uploaded course continues into territory this batch didn't
cover — worth knowing what's actually there so you can prioritize:

- **Evaluation & Observability** (`L22–L24, L27, L31–L32, L37–L38, L44...`) — this
  would formalize the evaluation matrices and metrics (Recall@K, MRR, NDCG,
  faithfulness) that appeared throughout Deep Modules 6, 7, and 11 into a proper,
  systematic evaluation *practice* — automated regression testing for RAG quality,
  not just one-off manual checks.
- **Security & Governance** (`L28, L42, L49, L61, L65–L70...`) — takes the
  "authorization must gate every stage" principle that's been restated in nearly every
  module here and builds the actual production implementation: multi-tenancy
  infrastructure, prompt-injection defense in depth, compliance and audit
  requirements, data lineage tracking.
- **Performance Engineering** (`L30, L33–L36, L46...`) — caching (exact match,
  semantic cache, retrieval cache, prompt/prefix caching), concurrency control,
  distributed execution, and the reliability/fault-tolerance patterns that a
  single-process local lab setup never has to face.
- **Enterprise Architecture** (`L50–L52, L63–L64...`) — full reference architectures
  and decision frameworks for combining everything in Deep Module 14's diagram at
  real organizational scale.
- **Agentic RAG, deepened** (`L81–L84...`) — Deep Module 13 introduced agentic
  retrieval and tool routing; this track goes further into agent memory across
  sessions and genuine multi-agent coordination.
- **Knowledge Fabric / Graph research track** (`L90–L100`) — extends Deep Module 13's
  bounded evidence graphs into GNNs, richer temporal knowledge graphs, and
  uncertainty-aware retrieval.
- **Your practicals `P15–P80`** go extremely deep on one specific, hard sub-problem:
  temporal reasoning, evidence reliability, and belief revision (Allen interval
  algebra, contradiction repair, confidence calibration) — a rigorous, self-contained
  track that directly extends the temporal/version-aware retrieval ideas from Deep
  Module 9, worth its own dedicated deep-notes batch when you're ready for it.

## 9. Capstone Project — Build Your Own End-to-End RAG System

This is the practical that ties everything in Deep Modules 1–13 together. **Don't
skip it** — it's the single best way to discover which module you actually internalized
versus merely read, because every shortcut you're tempted to take here maps directly
back to a specific warning from a specific module.

**Requirements, with the module each one is testing:**

**1. Corpus (Deep Module 4).** Pick a real, personal corpus (your own notes, a hobby
project's docs, a small set of PDFs you actually care about) — 10–50 documents is
plenty. Build a canonical document model and an idempotent ingestion pipeline that
skips re-processing unchanged files.

**2. Chunking (Deep Module 5).** Implement structure-aware chunking with contextual
headers, not just fixed-size splitting. Build a small gold evaluation set (8-10
questions with known-relevant chunk substrings) and actually measure Recall@K for at
least two chunking strategies before picking one.

**3. Embedding + storage (Deep Modules 2-3).** Persistent Chroma store, normalized
embeddings, metadata attached at ingestion time. Measure your own Recall@K against a
brute-force baseline, and your own p50/p99 latency, on your real corpus.

**4. Hybrid retrieval + reranking (Deep Modules 6-7).** BM25 + dense + RRF fusion,
then cross-encoder reranking. Prove hybrid beats either method alone on at least one
exact-match query and one paraphrase query in your test set.

**5. Query transformation (Deep Module 8).** At minimum, a rule-based router
distinguishing "no retrieval needed" from "needs RAG," plus query decomposition for
compound questions, with a safe fallback for malformed LLM output.

**6. At least one advanced retrieval pattern (Deep Module 9).** Parent-child expansion
is the highest-value one to build first — prove it improves answer quality on a
question where the retrieved child chunk alone is ambiguous.

**7. Real context assembly (Deep Module 10).** Deduplication, MMR diversity, conflict
detection for contradictory evidence, token-budget packing. Include an
injection-resistance test with a deliberately malicious test document in your corpus.

**8. Grounded generation (Deep Module 11).** Claim extraction, evidence mapping,
cross-model verification (not self-verification), and abstention for out-of-corpus
questions. Build the structured answer object (`answer`, `claims`, `citations`,
`fully_grounded`) — not just free text.

**9. Multi-hop or graph retrieval (Deep Modules 12-13).** For at least one class of
question in your corpus that's genuinely compound or relational, build either the
bounded iterative multi-hop retriever or a small bounded evidence graph — whichever
fits your data better. Include the stopping-criteria discipline (hard `MAX_HOPS`,
`seen_queries` tracking) — don't skip this even in a personal project, since it's the
exact discipline that separates a working demo from a system that could run away on a
bad query.

**10. End-to-end evaluation.** Write a 10–15 question gold evaluation set and report,
for your finished system: how many questions were answered correctly, how many
correctly abstained, and — critically — whether any answered *confidently and wrong*
(the one outcome the whole architecture exists to prevent). Build the evaluation
matrix from Deep Module 11 §36: for each failed query, diagnose which specific stage
was responsible.

**What "done" looks like, concretely:** you can ask your system a question outside
your corpus and watch it abstain instead of inventing an answer (Module 1's original
anti-RAG test, now backed by Deep Module 11's real claim verification instead of just
a prompt instruction) — and you can ask a genuinely compound question and watch it
correctly chain evidence across two documents instead of confidently guessing from
one, with the full path traceable through provenance (Deep Module 13 §32) if something
goes wrong.

## 10. A final reflection — what actually changed

At the very start of Deep Module 1, RAG looked like: `Documents → Embedding → Vector
DB → LLM`. Four boxes. If you've worked through all fourteen modules and built the
capstone, you now understand that those four boxes were each hiding an entire
discipline: information extraction and idempotency (ingestion), the
precision/coherence tradeoff and a half-dozen competing strategies (chunking),
approximate algorithms trading recall for latency at scale (vector search), two
genuinely different retrieval paradigms and how to fuse them (hybrid retrieval),
speed-vs-precision tradeoffs across two model architectures (reranking), the gap
between what a user types and what a corpus actually says (query transformation),
the difference between "relevant" and "sufficient" (advanced retrieval patterns), a
constrained optimization problem with security implications (context engineering), a
taxonomy of ways language models can be confidently wrong and the multi-layer defense
against each one (grounded generation), controlled loops over uncertain search spaces
(multi-hop retrieval), and explicit relational structure as an alternative to pure
similarity (graph RAG).

**The deeper lesson, restated one final time because it's worth carrying forward past
this course:** RAG is not a technique you apply. It's a systems engineering discipline
with its own failure modes, its own tradeoffs, and its own debugging methodology —
and now you have all three.

---

## Final checkpoint — the whole deep-notes set
- [ ] Can draw the complete production RAG architecture from Deep Module 1 through Deep Module 13, unaided, including which specific module implements each box
- [ ] Can explain every value in the resource-governor config and the specific tradeoff each one encodes
- [ ] Has a working, personally-built end-to-end RAG system passing your own gold evaluation set
- [ ] Can debug a wrong answer by walking the failure-taxonomy chain to the specific responsible module, not just "the LLM got it wrong"
- [ ] Can explain the three architectural tiers (static / planned multi-step / agentic) and correctly classify a new query into the cheapest tier that could handle it
- [ ] Can state the one-sentence security principle that recurs across ingestion, retrieval, context, generation, and agentic tool use
- [ ] Knows what's still ahead in the full 100-lesson course, and can prioritize what to learn next based on your own project's actual needs
