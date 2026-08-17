# Deep Module 7 — Reranking: Cross-Encoders & Multi-Stage Retrieval

## 1. Now the reranker

Suppose retrieval (Deep Module 6) produces the top 50 candidates. We want to identify:
**which candidates are actually most relevant to this exact query?** This is where a
**cross-encoder** comes in.

## 2. Bi-encoder vs cross-encoder, precisely

**Bi-encoder** (what dense retrieval used in Modules 2-3 and Deep Module 6):
```
Query    → Encoder → Query Vector
Document → Encoder → Document Vector
Query Vector ↔ Document Vector    (compared after the fact)
```
Advantages: fast, scalable, documents can be pre-embedded once and reused for every
future query. But the query and document aren't deeply *interacting* during encoding —
each is compressed into a fixed vector independently, before any comparison happens.

**Cross-encoder**, instead:
```
Query + Document → Transformer → Relevance Score
```
The model sees both **together**, as one joint input. This allows much richer
interaction — the model's attention layers can directly compare specific words in the
query against specific words in the document.

## 3. Why cross-encoders are more accurate — a worked example

Query: *"Can enterprise customers get a refund after 60 days?"* Document: *"Enterprise
customers may request refunds within 90 days."* A cross-encoder can directly inspect
the relationship between `enterprise`, `customers`, `refund`, `60 days`, `90 days` all
at once, in context, and reason: "the question asks about the 60-day mark; the
document states a 90-day window; therefore yes, this document supports an affirmative
answer, since 60 < 90." A simple bi-encoder embedding similarity score cannot
explicitly compare all those interactions this way — it only has two independent,
pre-compressed vectors to compare after the fact, with no mechanism to reason about
the specific numeric relationship between 60 and 90.

## 4. The computational problem cross-encoders create

Cross-encoding every document against the query would be prohibitively expensive.
Suppose 10 million documents and one query `Q` — you'd need to run `Q + D1`, `Q + D2`,
`Q + D3`, ... all the way through `Q + D10M`, through the full transformer model, **for
every single query**. That's far too expensive to ever run in production.

So the solution, which is exactly the multi-stage architecture from Deep Module 6:
```
10M documents → ANN/BM25 → 100 candidates → Cross-encoder → 10 final documents
```
You never run the cross-encoder against your whole corpus — only against the small
candidate set the cheap stage already narrowed down. **This is the key architecture**
of the entire retrieval funnel, and it's the reason bi-encoders and cross-encoders
exist as two separate, complementary tools rather than one being simply "better" than
the other.

## 5. Multi-stage retrieval, formalized into three stages

**Stage 1 — Candidate generation.** Optimize for **high recall**. Use dense ANN, BM25,
hybrid retrieval (Deep Module 6).

**Stage 2 — Reranking.** Optimize for **high precision**. Use a cross-encoder.

**Stage 3 — Context selection.** Optimize for LLM usefulness, token budget, diversity,
coverage. Use deduplication, diversification, metadata, context optimization (this is
Module 10's territory in full).

## 6. Recall vs precision — the two metrics that govern this whole module

**Recall** — of all relevant documents, how many did we retrieve?
```
Recall = relevant_retrieved / all_relevant
```
**Precision** — of the documents we retrieved, how many were relevant?
```
Precision = relevant_retrieved / retrieved
```

## 7. Why candidate generation should favor recall

Suppose there are 10 relevant chunks in your corpus for a given query. If ANN only
retrieves 5 of them, **the reranker cannot recover the missing 5** — they were never
in the candidate pool to begin with, so no amount of clever reranking can surface them.
This is a fundamental principle worth memorizing verbatim: **reranking cannot rank
documents that retrieval never found.** Therefore Stage 1 should deliberately prioritize
recall — cast a wide net, even at the cost of including some irrelevant candidates,
because those can be filtered out later; missing candidates cannot be added back later.

## 8. Reranking prioritizes precision

Suppose Stage 1 retrieves 100 candidates, including 20 relevant and 80 irrelevant. The
reranker's job is to push the relevant ones upward — `Relevant, Relevant, Relevant,
Relevant, ...` at the top — so that the *final*, much smaller context sent to the LLM
contains the best evidence, not a random assortment from the wider candidate pool.

## 9. Retrieval recall creates an upper bound — a critical mathematical intuition

Suppose `Recall@100 = 85%` at the candidate-generation stage — meaning the candidate
generator only captures 85% of all truly relevant evidence within its top-100. Even if
the reranker is **perfect** at ordering whatever it receives, the maximum achievable
*downstream* recall is still `≈ 85%` for that candidate stage — reranking simply cannot
push past what candidate generation already missed. **Improving reranking cannot solve
poor candidate generation.** If your system's overall recall is disappointing, check
Stage 1 first — a perfect reranker bolted onto a weak candidate generator is still a
weak system overall.

## 10. Evaluation metrics, worked through one at a time

**Recall@K, worked example.** Ground truth relevant set: `{A, B, C, D}`. Retrieved
top-5: `A, X, B, Y, Z`. Relevant retrieved: `{A, B}`. Therefore
`Recall@5 = 2/4 = 50%`.

**Hit Rate.** A simpler binary metric: did we retrieve *at least one* relevant
document? Relevant: `{A}`. Retrieved: `X, Y, A, Z, W`. Hit = 1 (yes). If across 100
queries, 92 contain at least one relevant result, `Hit Rate = 92%`.

**MRR (Mean Reciprocal Rank).** Suppose Query 1's relevant result lands at rank 1:
score `1/1 = 1`. Query 2's relevant result lands at rank 4: score `1/4 = 0.25`.
Query 3's relevant result lands at rank 2: score `1/2 = 0.5`. Then:
`MRR = (1 + 0.25 + 0.5) / 3 = 0.5833`. **MRR strongly rewards getting a relevant
result near the top** — a relevant result buried at rank 20 contributes almost nothing
(`1/20 = 0.05`), even though it technically counts toward recall.

**NDCG (Normalized Discounted Cumulative Gain).** Especially useful when relevance
isn't binary — e.g. `0 = irrelevant, 1 = somewhat relevant, 2 = relevant,
3 = highly relevant`. Then *ranking order* matters even among results that are all
technically "relevant." Suppose Ranking A returns relevance scores in order
`3, 2, 1, 0` and Ranking B returns the *same set* of documents but ordered
`0, 1, 2, 3`. Both contain identical documents, but **A is much better** because the
highly-relevant document (score 3) appears first, where the user/LLM sees it
immediately, rather than last. NDCG captures this ordering sensitivity that plain
Recall@K or Hit Rate cannot.

## 11. Retrieval evaluation needs a real dataset — don't tune on intuition

Create ground truth: query paired with known relevant chunks.
```python
evaluation_data = [
    {"query": "What is the enterprise refund period?",
     "relevant_chunks": ["chunk_184", "chunk_192"]},
    {"query": "How do I reset my password?",
     "relevant_chunks": ["chunk_812"]},
]
```
Now you can objectively compare systems instead of guessing from a handful of manual
spot-checks.

## 12. A full retrieval benchmark, worked through

Suppose we compare System A (Dense only), System B (BM25 only), System C
(Dense+BM25), System D (Dense+BM25+reranker):

| System | Recall@10 | MRR | NDCG |
|---|---|---|---|
| Dense | 89% | 0.72 | 0.75 |
| BM25 | 81% | 0.66 | 0.68 |
| Hybrid | 94% | 0.78 | 0.82 |
| Hybrid + Reranker | 94% | 0.89 | 0.92 |

**Notice something important:** going from Dense/BM25 alone to Hybrid primarily
improves **candidate recall** (89%/81% → 94%). Then adding the **Reranker** doesn't
change recall at all (94% stays 94%) — but substantially improves ranking quality
(MRR 0.78 → 0.89, NDCG 0.82 → 0.92). This is the concrete numeric proof of §5's
division of labor: candidate generation's job is recall, reranking's job is precision
— they genuinely optimize different, complementary things.

## 13. Why reranking can improve without improving recall — worked example

Suppose relevant documents are `{A, B, C}`. Stage 1 (candidate generation) returns:
`X, A, Y, C, Z, B` — recall is already 100% (all three relevant documents made it into
the candidate set), but the *ranking* is poor (relevant documents are scattered among
irrelevant ones, at positions 2, 4, and 6). After the reranker: `A, B, C, X, Y, Z` —
recall stays at 100% (nothing new was found or lost), but MRR and NDCG both improve
dramatically, because the relevant documents now sit at the very top where they'll
actually be included in the final, budget-limited context sent to the LLM. **This
distinction — recall stays flat while ranking quality jumps — is essential** to
correctly interpreting your own evaluation results: if you see this pattern, it
confirms your reranker is doing its job correctly, even though the "headline" recall
number didn't move.

## 14. Diversity matters — a problem reranking alone doesn't solve

Suppose the top-10 results after reranking are:
```
chunk 1 → Refund Policy
chunk 2 → Refund Policy
chunk 3 → Refund Policy
chunk 4 → Refund Policy
...
```
They may all contain nearly identical information — the reranker correctly identified
them as highly relevant, but didn't consider that they're redundant *with each other*.
The LLM doesn't benefit from ten near-copies of the same evidence; it would benefit far
more from `Policy, Exception, Enterprise Terms, Procedure, Example` — five genuinely
different facets of the answer. This introduces **retrieval diversity** as a distinct
concern from relevance.

## 15. MMR (Maximal Marginal Relevance)

Instead of selecting only the highest-relevance documents, MMR balances **relevance +
diversity**. A simplified objective:
```
MMR(d) = λ · Sim(d, Q) − (1 − λ) · max_{d′∈S} Sim(d, d′)
```
Meaning: **select documents that are relevant to the query but not redundant with
documents already selected** — the second term explicitly penalizes similarity to
anything already chosen, so as the selected set `S` grows, MMR increasingly favors
genuinely *new* information over more confirmation of what's already included.

**Why diversity helps RAG, worked example.** Question: *"What are the refund rules
and exceptions?"* We want `Document 1 → standard policy`, `Document 2 → enterprise
exception`, `Document 3 → international exception`, `Document 4 → refund process` —
rather than `Document 1, Document 1 duplicate, Document 1 duplicate, Document 1
duplicate`. This directly improves context *coverage* — the LLM actually has all the
facets of the answer available, instead of one facet repeated four times while the
others are entirely missing. (Module 10 builds this into the full context assembly
pipeline.)

## 16. Retrieval isn't just ranking — the full list of problems it solves

A production retrieval system is actually solving several problems simultaneously:
```
1. Candidate generation
2. Relevance ranking
3. Access control
4. Diversity
5. Deduplication
6. Freshness
7. Metadata constraints
8. Context-budget optimization
```
**Retrieval is a system, not a single search operation.**

## 17. Freshness

Suppose you have `Policy v1 — 2024`, `Policy v2 — 2025`, `Policy v3 — 2026`, all
semantically similar (they're different versions of the same policy). Embedding search
may return v1 because it happens to be semantically strong for the query — but you
probably want the 2026 version. This is where metadata and ranking signals become
important, beyond pure semantic similarity. A potential combined ranking:
```
FinalScore = α·SemanticScore + β·FreshnessScore + γ·AuthorityScore
```
The exact formula and weights depend heavily on the application — a legal-compliance
system might weight freshness very heavily; a historical-archive system might not
weight it at all.

## 18. Authority

Imagine two documents both discussing refunds: Document A is the *official company
policy*; Document B is a *random internal discussion thread*. Semantic similarity to a
query might be nearly identical for both — but the official policy should probably
rank higher, because it's the authoritative source. Retrieval can incorporate source
authority, document type, and trust level as ranking signals — particularly important
in enterprise RAG, where informal discussion documents and formal policy documents
often coexist in the same corpus and can be semantically indistinguishable to an
embedding model that has no notion of "official" vs. "casual."

## 19. Access control — security folded into the ranking pipeline

Suppose `Document A → public`, `Document B → HR only`, `Document C → executive only`,
and the current user is a normal employee. The system **must not** retrieve B or C —
this means security constraints must become part of the retrieval architecture itself,
not an afterthought bolted on at the very end.

```
User
 │
 ▼
Authentication
 │
 ▼
Authorization Context
 │
 ▼
Query
 │
 ▼
Retriever
 │
 ├── Dense search
 ├── Sparse search
 └── ACL constraints
 │
 ▼
Candidates
 │
 ▼
Reranker
 │
 ▼
Authorized context
 │
 ▼
LLM
```

**The critical failure mode.** User asks *"What is the CEO compensation?"* Vector
search finds `Executive Compensation Confidential.pdf`. If authorization filtering
happens after retrieval but before generation, you *may* avoid leaking it in the final
answer — but there are still architectural risks: **logging, caching, metrics,
reranking, and debug traces** could each independently expose the sensitive content
even if the final LLM-facing context correctly excludes it (e.g. a debug log that
prints "top-10 candidates before filtering" for troubleshooting purposes). **Security
must exist across the whole retrieval pipeline**, not just at the final gate — this
directly echoes and reinforces Module 4's warning that vector similarity alone must
never be relied on for access control.

## 20. Retrieval caching, and why it's harder than it looks

Queries repeat — suppose 1,000 users ask *"How do I reset my password?"* You don't
necessarily want to run the entire retrieval pipeline 1,000 times for the same
question. You can cache `query → retrieval results`. **But caching introduces
problems**: if documents change, the old cached result may remain stale and get served
anyway. Cache invalidation must therefore consider document version, embedding
version, index version, tenant, and authorization context — a cache key that ignores
any of these can serve a stale or (worse) unauthorized cached result to the wrong
user. This is a genuinely important production issue, not a minor implementation
detail.

## 21. The complete retrieval architecture

```
                         USER
                           │
                           ▼
                    Authentication
                           │
                           ▼
                   Authorization Context
                           │
                           ▼
                         Query
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
          Dense Retrieval        Sparse Retrieval
                │                     │
                ▼                     ▼
             Top-K D              Top-K S
                │                     │
                └──────────┬──────────┘
                           ▼
                     RRF / Fusion
                           │
                           ▼
                    Candidate Pool
                           │
                           ▼
                    Cross-Encoder
                      Reranker
                           │
                           ▼
                  Diversity / MMR
                           │
                           ▼
                 Freshness / Authority
                           │
                           ▼
                  Final Top-K Chunks
                           │
                           ▼
                    Context Builder
                           │
                           ▼
                         LLM
```

## 22. A practical Python architecture — interfaces, not just implementations

```python
class DenseRetriever:
    def search(self, query, k):
        pass

class SparseRetriever:
    def search(self, query, k):
        pass

class Fusion:
    def combine(self, dense_results, sparse_results):
        pass

class Reranker:
    def rerank(self, query, documents):
        pass

def retrieve(query):
    dense = dense_retriever.search(query, k=100)
    sparse = sparse_retriever.search(query, k=100)
    candidates = fusion.combine(dense, sparse)
    ranked = reranker.rerank(query, candidates[:100])
    return ranked[:10]
```
This separation is extremely useful: **you should be able to replace Embedding Model A
with Embedding Model B without rewriting the Reranker, Context Builder, or LLM.**
Similarly, BM25 could later be replaced by another sparse retriever entirely
transparently. This is good architecture — each component has a narrow, well-defined
interface, and swapping an implementation behind that interface shouldn't ripple
through the rest of the system.

## 23. Latency budgets — reasoning like a systems engineer

Suppose your target is `P95 retrieval latency < 100 ms`. You might allocate:
```
Query embedding     15 ms
Dense search        10 ms
BM25                 5 ms
Fusion               1 ms
Reranker            50 ms
Metadata             5 ms
---------------------------
Total                86 ms
```
Now you have only 14 ms of budget remaining. **This is why you can't simply keep
adding models or stages** — every improvement (a bigger reranker, an extra query
variant, a second-pass verification call) has a real systems cost measured against a
finite budget, not a free quality upgrade.

## 24. Quality vs latency vs cost — the fundamental triangle, again

```
               Quality
                 /\
                /  \
               /    \
              /      \
             /________\
        Cost          Latency
```
Cheap/fast: BM25, semantic/dense ANN alone. High quality: hybrid + reranker. Very high
quality but expensive: multi-query + hybrid + large reranker + LLM-based retrieval
reasoning. **The goal is not "use everything."** The goal is: **use the smallest
architecture that meets your actual quality requirements** — every additional stage
you add should be justified by a measured quality gain against your own evaluation
set, weighed against its latency/cost, not added reflexively because a more
sophisticated system sounds better.

## 25. One of the most important principles in this entire course, restated one more time

`Candidate Recall → sets the ceiling` on everything downstream. Dense retrieval
`Recall@100 = 92%` means Reranker `Precision@10` can be excellent — but if the truly
relevant document wasn't among the 100 candidates, **the reranker cannot find it, no
matter how good it is.** This principle appears again and again across search systems,
and it's worth having fully internalized before moving further into this course: when
debugging a wrong RAG answer, always check whether the correct evidence made it into
the candidate pool *before* investigating whether the reranker or the LLM mishandled
it.

## 26. What we've learned — the complete retrieval stack

```
                 RETRIEVAL

          ┌─────────────────────┐
          │ Candidate Generation│
          └──────────┬──────────┘
                     │
          ┌──────────┴──────────┐
          ↓                     ↓
       Dense                  Sparse
       ANN                    BM25
          │                     │
          └──────────┬──────────┘
                     ↓
                   Fusion
                     ↓
                Candidate Pool
                     ↓
                Cross-Encoder
                  Reranker
                     ↓
              Diversity / MMR
                     ↓
              Final Evidence
```
And the concept vocabulary you should now be fluent in: TF-IDF, BM25, dense retrieval,
sparse retrieval, hybrid retrieval, Reciprocal Rank Fusion, bi-encoders,
cross-encoders, candidate generation, reranking, Recall, Precision, MRR, NDCG, Hit
Rate, MMR, freshness, authority, retrieval security, retrieval caching, latency
budgets.

---

## Practical Lab 7 — Adding a Cross-Encoder Reranker to Your Hybrid Pipeline
**MODEL:** `qwen2.5:7b` for final generation

**1. Three distinct local ML roles now exist in your stack — keep them straight:**
```
Embedding model  → all-MiniLM-L6-v2          (bi-encoder, fast, retrieval)
Reranker         → cross-encoder/ms-marco-MiniLM-L-6-v2   (precision, small candidate sets)
Generator        → Qwen2.5 7B                (answers from retrieved context)
```

### 7.1 — `src/reranker.py` (new file)

```python
# FILE: src/reranker.py
# STATUS: new file
```
```python
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, documents, top_k=2):
        pairs = [[query, document] for document in documents]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
```
```bash
pip install sentence-transformers   # already installed since Module 2; CrossEncoder
                                     # lives in the same package as SentenceTransformer
```

### 7.2 — `tests/test_reranker.py` (new file — test it standalone before wiring it in)

```python
# FILE: tests/test_reranker.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from reranker import Reranker

reranker = Reranker()
query = "Can enterprise customers get a refund after 60 days?"
documents = [
    "Python uses indentation to define blocks.",
    "Enterprise customers may request refunds within 90 days.",
    "HTTP 429 indicates too many requests.",
    "Standard customers may request refunds within 30 days.",
]
for rank, (doc, score) in enumerate(reranker.rerank(query, documents, top_k=2), start=1):
    print(f"{rank}. ({score:.4f}) {doc}")
# Expect the 90-day enterprise sentence at rank 1, and notice the reranker correctly
# distinguishes it from the superficially similar 30-day standard-customer sentence.
```
Run: `python tests/test_reranker.py`. **Why test this file in complete isolation
before touching `hybrid_retriever.py` at all?** Because if something goes wrong once
the reranker is wired into the full funnel, you want to already know for certain that
`Reranker` itself works correctly — narrowing "what's broken" down to the *wiring*,
not the component, exactly the debugging discipline Module 16 formalizes.

### 7.3 — `src/hybrid_retriever.py` (edits the file from Module 6 — insert reranking into the funnel)

```python
# FILE: src/hybrid_retriever.py
# STATUS: edits the class from Module 6 — add a reranking step between fusion and
# the final top-k slice
```
```python
from reranker import Reranker

class HybridRetriever:
    def __init__(self, vector_store, keyword_index, chunk_records, reranker=None):
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.chunk_records = chunk_records
        self.by_id = {r["id"]: r for r in chunk_records}
        self.reranker = reranker or Reranker()

    def retrieve(self, query, candidate_k=10, final_k=2):
        vector_results = self.vector_store.search(query, top_k=candidate_k)
        keyword_results = self.keyword_index.search(query, top_k=candidate_k)
        fused = reciprocal_rank_fusion([vector_results, keyword_results])
        candidate_ids = [cid for cid, _ in fused[:candidate_k]]

        candidate_docs = [self.by_id[cid]["document"] for cid in candidate_ids]
        reranked = self.reranker.rerank(query, candidate_docs, top_k=final_k)

        doc_to_id = {self.by_id[cid]["document"]: cid for cid in candidate_ids}
        return [{"document": doc, "metadata": self.by_id[doc_to_id[doc]]["metadata"], "score": float(score)}
                for doc, score in reranked]
```
**Important resource distinction, worth restating in code, not just prose:**
`candidate_k=10` (what fusion searches) is deliberately larger than `final_k=2` (what
the reranker ultimately returns and what the LLM ever sees) — the reranker's whole
job is narrowing that gap intelligently, not searching more broadly itself.

### 7.4 — `tests/test_hybrid.py` (edits the file from Module 6 — confirm retrieval quality before ever calling Qwen)

```python
# FILE: tests/test_hybrid.py
# STATUS: edits the file from Module 6 — add reranked-output assertions
```
Run `python tests/test_hybrid.py` again after the Module 7.3 edit and manually
confirm the printed top-2 results look at least as good as (ideally better than)
Module 6's fusion-only output — this is a deliberate manual checkpoint *before*
spending any LLM calls on questions whose retrieval you haven't verified yet.

### 7.5 — `src/inspect_reranking.py` (new file — one of the most valuable debugging tools in the whole course)

```python
# FILE: src/inspect_reranking.py
# STATUS: new file. This is an INSPECT file, not a TEST file (see
# 00_PROJECT_STRUCTURE.md) — you run it and read its output, you don't assert
# against it, because "does this ranking look sensible" is a judgment call, not a
# pass/fail check.
```
The goal is to print the entire funnel, stage by stage, for one interactively-typed
question:
```
QUERY
  ↓
VECTOR CANDIDATES
  ↓
KEYWORD CANDIDATES
  ↓
FUSED CANDIDATES
  ↓
RERANKED CANDIDATES
```
```python
from hybrid_retriever import HybridRetriever
# ... construct retriever exactly as in Module 6 ...

query = input("Question: ")

vector_results = retriever.vector_store.search(query, top_k=5)
keyword_results = retriever.keyword_index.search(query, top_k=5)
fused = reciprocal_rank_fusion([vector_results, keyword_results])

print("\nVECTOR RESULTS")
for result in vector_results:
    print(result["index"], result["score"])

print("\nKEYWORD RESULTS")
for result in keyword_results:
    print(result["index"], result["score"])

print("\nFUSED RESULTS")
for index, score in fused[:6]:
    print(index, score, retriever.by_id[index]["document"])

candidate_docs = [retriever.by_id[cid]["document"] for cid, _ in fused[:6]]
reranked = retriever.reranker.rerank(query, candidate_docs, top_k=2)

print("\nRERANKED")
for document, score in reranked:
    print("\nScore:", score)
    print(document)
```
Run: `python src/inspect_reranking.py`, type a question, and watch a document move
up or down between the FUSED and RERANKED sections. **Why is this "one of the most
valuable debugging tools" rather than just a nice-to-have?** Because it's the only
place in your whole project where you can see, in one screen, every stage's opinion
about the same candidate set — exactly the visibility Deep Module 6 §13 argued
prevents you from treating retrieval as one opaque operation. Keep this file around
and reach for it first, before `inspect_query.py` or anything else, any time an
answer looks wrong and you're not sure whether retrieval or generation is at fault.

**7.6. Reproduce Deep Module 7 §13's "recall stays flat, ranking improves" finding on
your own data.** Using the gold evaluation set from Module 6's `test_hybrid.py`,
compute Recall@K *and* MRR for (a) hybrid retrieval alone and (b) hybrid + reranking.
You should observe Recall@K staying roughly the same (or improving only slightly)
while MRR improves substantially — the direct, numeric confirmation of the theory in
your own system, not just the textbook example.

**7.7. Recall-ceiling demonstration (§9, §25).** Deliberately ask a question whose
correct answer chunk you know is *not* in your top-5 hybrid candidates (e.g. remove it
from your test corpus's likely candidate set, or pick a deliberately obscure phrasing).
Confirm the reranker is powerless to surface it — a hands-on demonstration that
reranking cannot rank what retrieval never found.

**7.8. MMR diversity experiment (optional but illuminating).** On a query where your
corpus contains several near-duplicate chunks (e.g. the same policy fact repeated
across multiple document versions), compare plain top-K reranked output against a
simple MMR-style reselection (pick the top result, then iteratively pick the next
result that maximizes `relevance − max_similarity_to_already_selected`). Confirm MMR
produces a more topically diverse top-5 than pure relevance ranking alone.

**7.9. Latency budget exercise.** Time each stage of your pipeline separately — query
embedding, vector search, keyword search, fusion, reranking — and build your own
version of the latency budget table (reuse `src/perf_timing.py`'s pattern, though
that file isn't formally introduced until Module 19). Identify which single stage
dominates your total latency (for most local setups, it will be the reranker or the
LLM call, not the retrieval math itself) — this tells you exactly where to optimize
first if you ever need to hit a stricter latency target.

### 7.10 — `src/hybrid_rag.py` (edits the file from Module 6 — swap in the reranked retriever)

```python
# FILE: src/hybrid_rag.py
# STATUS: edits the file from Module 6 — no change to answer()'s body needed, since
# retriever.retrieve() already returns the reranked top-k; only the retriever
# construction line changes to pass a Reranker instance
```
Run `python src/hybrid_rag.py`, then re-run Module 1's anti-RAG test one more time,
confirming grounding still holds with the improved retriever and reranker in place.

**7.11. Test the "unknown" case one more time.** Ask a question with no relevant
evidence anywhere in your corpus and confirm the reranker doesn't manufacture false
confidence — a low top reranker score on every candidate is itself a useful signal
(a preview of Deep Module 11's answerability check), even before you build any formal
verification around it.

---

## Checkpoint
- [ ] Can explain bi-encoder vs cross-encoder precisely, including why cross-encoders can't be pre-computed
- [ ] Can describe the full retrieval funnel end-to-end: candidate generation → fusion → reranking → context, and which stage optimizes for which metric
- [ ] Can compute Recall@K, MRR, and explain NDCG's purpose from memory, with worked examples
- [ ] Understands why reranking can substantially improve MRR/NDCG while leaving recall completely unchanged
- [ ] Can explain why candidate recall sets a hard ceiling reranking cannot exceed
- [ ] Understands why security/access-control must be integrated into the retrieval architecture, not applied only at the final output
- [ ] Has a working reranker measurably improving ranking quality (not just relevance-in-isolation) on real evaluation data

## Common mistakes
- Running a cross-encoder over the whole corpus instead of a pre-narrowed candidate set (far too slow)
- Confusing "reranking improves ordering" with "reranking improves recall" — it does the former, not the latter
- Skipping the standalone reranker test and debugging a whole pipeline when only one component is broken
- Treating diversity (MMR) as automatically handled by reranking — it isn't; relevance and diversity are two separate objectives
- Adding more retrieval/reranking sophistication without checking it against a measured latency budget
- Logging or caching pre-authorization-filtered candidates, accidentally creating a security leak even when the final answer is correctly filtered
