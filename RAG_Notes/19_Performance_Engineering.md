# Module 19 — RAG Performance Engineering & Scalability
*(Source: L30. The question shifts from "can we build RAG?" to "can we serve RAG
reliably at massive scale?")*

## 1. The scale problem

A prototype answering `Query → Embedding → Vector search → Reranking → LLM → Answer`
in 5-10 seconds is fine for experimentation. A production system might need `P95
latency < 2 seconds`, millions of queries/day, millions-to-billions of chunks, high
availability, and predictable cost. **This is a performance engineering problem, not
just an ML problem** — the same distinction Deep Module 3 first raised about vector
search, now applied to the entire system.

## 2. The RAG latency equation

```
T_total = T_auth + T_query + T_embed + T_retrieve + T_rerank + T_context + T_LLM + T_postprocess
```
For agentic RAG (Deep Module 13): `T_total = Σᵢ (T_retrieve,i + T_reason,i +
T_tool,i)` summed across every hop — **this is exactly why agentic RAG can become
dramatically slower** than static RAG: every additional hop adds its own full set of
latency terms.

## 3. Not all latency is equal — optimize the dominant component first

```
Authentication       20 ms
Query processing     30 ms
Embedding            60 ms
Retrieval            40 ms
Reranking           150 ms
LLM               1,500 ms
Total             1,800 ms
```
Optimizing retrieval from 40ms → 10ms saves 30ms. Optimizing LLM generation from
1,500ms → 1,000ms saves 500ms — **over 16x more impact for a comparable engineering
effort.** This is basic performance engineering, but it's routinely ignored: engineers
often optimize the component they understand best (frequently retrieval) rather than
the component that's actually dominating the latency budget.

## 4. Latency budgets

```
Auth                   50 ms
Query processing       50 ms
Embedding             100 ms
Retrieval             100 ms
Reranking             200 ms
Context construction   50 ms
LLM                  1300 ms
Output                 50 ms
----------------------------
Total                 1900 ms   (target: P95 < 2s)
```
Every subsystem gets an explicit budget. **Without budgets, performance optimization
becomes guesswork** — this directly extends Deep Module 3 §35 and Module 15 §20's
latency-breakdown discussion into a proactive design tool, not just a diagnostic one.

## 5. Tail latency — why P95/P99 matter more than average, restated with production causes

99 queries at 500ms + 1 query at 10 seconds → average 595ms, which *looks* reasonable
while hiding a genuinely terrible experience for that one user. Tail latency in RAG
specifically comes from: a slow vector shard, a slow embedding request, an LLM queue,
network congestion, database contention, reranker overload, a cache miss, or an agent
retry. **One slow component delays the entire request.** Architecture principle:
optimize not only average latency, but tail latency specifically — this often requires
different techniques (timeouts, hedged requests, load shedding) than average-case
optimization does.

## 6. Parallelism — the single highest-leverage latency fix

Sequential: `Vector → Keyword → Graph` gives `T = T_v + T_k + T_g`. Parallel (running
them concurrently): `T ≈ max(T_v, T_k, T_g)` — a dramatic reduction, since total
latency is bounded by the *slowest* branch instead of the *sum* of all branches.
Production hybrid retrieval should be architected as parallel branches feeding into
fusion, not sequential searches:
```
                    Query
            ┌─────────┼─────────┐
            ▼         ▼         ▼
         Vector     BM25      Graph
            └─────────┼─────────┘
                      ▼
                  Fusion → Reranking
```
```python
results = await asyncio.gather(
    vector_search(query), keyword_search(query), graph_search(query)
)
```
**The architectural principle, not the specific code: independent work should happen
concurrently.**

## 7. Connection pooling and batching

Opening a fresh connection per request (`request → open DB connection → query →
close`) is expensive; a **connection pool** maintained across requests is much
cheaper. **Batching** — embedding `[chunk1, chunk2, chunk3]` together instead of one
at a time — improves throughput, GPU utilization, network efficiency, and cost, but
**larger batches increase per-request latency** (a request has to wait for the batch
to fill). **Dynamic batching** bounds this tradeoff explicitly: `max_batch_size = 32,
max_wait_ms = 5` — wait briefly to accumulate a batch, but never so long that latency
suffers unacceptably.

## 8. The caching hierarchy — one of the strongest performance tools

```
Request → Response Cache (miss) → Retrieval Cache (miss) → Embedding Cache (miss) →
Embedding Model
```
Each layer eliminates more expensive downstream work on a hit.

**Embedding cache** — `"How do I reset my password?"` appearing repeatedly shouldn't
re-embed every time: `query → hash → embedding cache`.

**Query/retrieval cache** — cache `query_hash → top-k document IDs`. **Danger:**
cached retrieval results can become stale relative to knowledge updates (directly
connecting to Module 18's freshness discussion) — cache invalidation must account for
document changes, not just TTL expiry.

**Semantic cache** — exact-match caching misses near-duplicate queries like *"What is
the refund policy?"* vs. *"What is your refund policy?"* A semantic cache compares
query embeddings and reuses a cached answer above a similarity threshold. **This
introduces a real correctness risk**: User A asks *"What is my account balance?"* and
User B asks the identical-looking question — a naive shared semantic cache could
return User A's cached (personal!) answer to User B. **Caches must respect
authorization and tenant boundaries — security must survive optimization.**

**Secure cache keys**, directly addressing this danger:
```
CacheKey = Hash(tenant_id, authorization_scope, query, knowledge_version,
                 model_version, prompt_version)
```
This prevents both stale-cache bugs (via `knowledge_version`) and cross-user leakage
(via `tenant_id` and `authorization_scope`) in one mechanism.

**LLM response cache** — cache `context + prompt → answer` directly, saving
substantial generation cost. Safest when the underlying knowledge version is stable;
if context changes, the cached answer can become stale, so this cache layer needs the
same version-aware key discipline as the retrieval cache.

## 9. ANN search, sharding, and replication — extending Deep Module 3 to distributed scale

Deep Module 3 covered HNSW/IVF/PQ for a single index. At true production scale, you
also need **sharding**: `Query → [Shard 1, Shard 2, Shard 3] → Merge`. **More shards
increase capacity and parallelism, but also increase network overhead, coordination,
and merge complexity** — more machines do not automatically mean lower latency.

**Scatter-gather**, the standard distributed search pattern: `Query → each shard
returns its own top-20 → global merge → final top-20`. **Each shard needs enough
candidates in its own local top-K**, or the global merge will produce a poor ranking —
if a shard only returns its top-5 but the true global top-20 needed 12 results from
that shard, the merge is starved of candidates it needed.

**Replication** solves availability (and sometimes read throughput), distinct from
sharding's capacity role: `Shard 1 → Replica A, Replica B` — if A fails, B continues
serving. **Read scaling**: since retrieval is typically read-heavy (`1 write, many
reads`), a load balancer can distribute query traffic across replicas.

**Write vs. read optimization** — ingestion (high write throughput) and querying (high
read throughput, low latency) are genuinely different workloads; separating them into
an **Ingestion Cluster + Query Cluster** is another strong reason to decouple
pipelines, directly echoing Module 18's event-driven ingestion architecture.

**Hot shards** — if 90% of queries target one topic (e.g. product documentation) while
the rest of the corpus is rarely accessed, that shard becomes overloaded, creating
localized tail latency. Fixes: better partitioning, targeted replication, query
routing, and caching specifically for the hot shard.

## 10. Hierarchical and coarse-to-fine retrieval — reducing search space before it's searched

Instead of searching 1 billion chunks directly: `Query → Domain classifier →
Engineering → Relevant documents → Relevant chunks` — narrowing the search space
*before* the expensive similarity computation runs. **Query routing** applies the same
idea at the index level: *"What is our HR leave policy?"* routes to an HR index;
*"What is product X?"* routes to a product index, dramatically reducing the effective
search space per query.

**Coarse-to-fine retrieval, the canonical production pattern**: `Cheap candidate
retrieval → Top 100 → Expensive reranker → Top 10 → LLM` — never run the expensive
stage (cross-encoder reranking) over everything. This is Deep Module 7's funnel
architecture, now framed explicitly as a *cost control* mechanism, not just a
precision one: a cross-encoder run against a raw top-1000 instead of a properly
narrowed top-100 is needlessly expensive for no additional quality benefit if
candidate recall is already satisfied at top-100.

## 11. Adaptive computation — spend compute where it's needed, not uniformly

**Adaptive top-K** — *"What is the capital of France?"* might need `k=3`; *"Compare
the 2022 and 2025 pricing changes across enterprise plans"* might need `k=20`.
**Dynamic retrieval depth can improve both quality and efficiency simultaneously** —
directly extending Deep Module 13 §27's cost-aware query-complexity routing, now
applied specifically to the retrieval depth parameter.

**Early exit** — if the top documents come back with extremely high confidence, the
system can stop rather than always running the full retrieve-100/rerank-100 pipeline
regardless of how clear-cut the query is.

## 12. Context compression as a performance lever, not just a quality one

20 documents × 1,000 tokens = 20,000 tokens sent to the LLM — latency ↑, cost ↑, noise
↑ (Module 16 §15's context overload, restated with a cost lens). Extracting relevant
passages down to 5,000 tokens improves *both* performance and (per Deep Module 10)
quality simultaneously. **Token budget and cost, made explicit:**
```
Cost ∝ InputTokens + OutputTokens
```
`Retrieval → context compression → smaller prompt → lower cost` — this is one of the
most effective RAG optimizations available, because it improves latency, cost, *and*
quality together rather than trading one for another.

**Small-to-large / parent-child retrieval, restated with a performance framing**:
retrieve a small, precise chunk, then expand to its parent section only when needed —
giving high retrieval precision *and* rich final context, without ever having to embed
or search huge chunks directly (which would be both slower to index and less precise
to search).

## 13. Prefetching and speculative retrieval

If query planning predicts a likely next operation (e.g. after retrieving a document,
you'll likely need its metadata), **prefetch** it in parallel rather than waiting to
discover you need it. In agentic systems, **speculative retrieval** goes further:
given *"Compare products A and B,"* immediately retrieve A's specs, B's specs,
pricing, and availability *in parallel* rather than sequentially across multiple
agent hops. This reduces sequential agent latency — but **increases retrieval cost**
(you're fetching things that might not end up being needed), the same latency-vs-cost
tradeoff that recurs throughout this module.

## 14. Agentic RAG performance — the multiplicative cost of loops

Recall the loop: `Query → Retrieve → Reason → Retrieve → Reason → Retrieve → Answer`.
If each loop iteration costs 1.5 seconds, 5 loops ≈ 7.5 seconds, before any additional
overhead. **This is exactly why Deep Module 12's hard stopping criteria (MAX_HOPS,
no-new-information detection) aren't just a correctness safeguard — they're a
performance requirement.** Production agentic RAG needs: loop limits, parallel
retrieval within each hop where possible, caching, query planning, early stopping, and
explicit budget control:
```
max retrieval calls = 4
max retrieved documents = 100
max reranking calls = 2
max agent steps = 5
max tokens = 12,000
```
This bounded computational budget is what makes agentic RAG viable in production
rather than an unpredictable latency/cost liability.

## 15. Cost modeling at scale

```
C = C_embedding + C_retrieval + C_reranking + C_LLM + C_network
C_daily = Q_daily × C_query
```
Worked example: 10,000,000 queries/day × $0.002/query = **$20,000/day**. Small
per-query costs compound into enormous budget lines at real scale — directly extending
Module 15 §21's cost observability into proactive capacity/budget planning.

**Cost per successful answer — a sharper metric than raw cost.**
```
CostPerSuccessfulAnswer = TotalCost / CorrectAnswers
```
If an optimization reduces cost by 20% but also reduces answer quality by 10%, **that
may not actually be a good optimization** — a cheaper system that answers fewer
questions correctly can have a *worse* cost-per-successful-answer than a more
expensive, more accurate one. **Optimize cost per useful outcome, not raw
infrastructure cost.**

## 16. The quality-latency-cost triangle

```
             Quality
                ▲
               / \
              /   \
            Cost ─ Latency
```
More retrieval → quality↑, latency↑, cost↑. A larger LLM → quality↑, latency↑, cost↑.
Aggressive caching → latency↓, cost↓, but freshness may↓. **The goal is not to
maximize one metric — it's to find the right operating point** for your specific
application's actual requirements, exactly as Module 15 §22's quality-cost frontier
established for evaluation, now generalized across all three axes together.

## 17. Capacity planning

Peak QPS = 5,000; one retrieval node supports 500 QPS → `5,000 / 500 = 10` nodes
minimum. Production needs headroom: `10 + 30% headroom ≈ 13 nodes`. Capacity planning
must consider peak traffic, failure scenarios (losing a node shouldn't take the system
below capacity), autoscaling delay (scaling up isn't instantaneous), maintenance
windows, and traffic bursts — not just average-case load.

**Autoscaling, independently per component.** RAG systems have genuinely different
scaling needs per stage: embedding workers, retrieval workers, reranking workers, LLM
gateway, and ingestion workers can all scale independently. A traffic spike that
increases retrieval CPU load should scale retrieval workers specifically, while
embedding workers remain unchanged — **independent scaling is a major benefit of the
decoupled, event-driven architecture** Module 18 established.

## 18. Load leveling, admission control, and graceful degradation

**Queue-based load leveling**: `Users → API → Queue → Workers` — the queue absorbs
traffic bursts rather than letting them directly overwhelm downstream systems.
Especially useful for ingestion, batch embedding, and async agent jobs; **for
interactive retrieval, excessive queueing directly hurts latency**, so this pattern
needs to be applied selectively, not uniformly.

**Admission control** — under overload, instead of letting every request degrade
slowly (`5,000 requests → everything becomes slow`), reject or defer low-priority
requests to protect critical traffic. **Priority queues** formalize this: `Priority
1: production incident`, `Priority 2: customer request`, `Priority 3: analytics
query` — a priority-aware system protects the most important workloads specifically
during overload, rather than treating all requests equally when capacity is
constrained.

**Rate limiting** protects the embedding API, vector DB, LLM provider, and retrieval
API from excessive traffic — applied per-user, per-tenant, per-API-key, per-service,
or globally. **This is both a performance and a security mechanism** (directly
connecting to Module 17's tool-permission and least-privilege discussion).

**Load shedding — graceful degradation under extreme load.** Normal:
`Hybrid retrieval + reranker + large LLM`. Under overload: `Vector retrieval only +
smaller model` — a deliberately degraded but still-functional response, rather than
the system failing entirely. This connects directly to §19 below.

## 19. Smaller models for cheap sub-tasks — the resource governor at production scale

You don't need your most expensive model for every task. Use a small, fast model for
intent classification, query rewriting, routing, and risk classification; reserve the
large model for complex reasoning and final answer generation:
```
Query → Small Model → Route → simple → small LLM
                            └→ complex → large LLM
```
This is exactly the `MODEL_FAST` / `MODEL_SMART` discipline established all the way
back in Module 1's Lab 0, now revealed as a genuine, load-bearing production cost
optimization — not just a convenient local-development habit.

**Query complexity routing, worked through with concrete examples**: *"What is our
office address?"* (simple) → fast pipeline. *"What is our parental leave policy?"*
(medium) → standard RAG. *"Compare parental leave policies across regions and explain
the differences"* (complex) → multi-hop/agentic RAG. This is **adaptive RAG applied
at the whole-system level** — directly extending Deep Module 13's cascaded-architecture
principle (§26-27) with the concrete performance-engineering justification for why it
matters at scale.

## 20. GPU vs. CPU allocation

Not every RAG component needs a GPU. Metadata filtering, BM25, orchestration,
networking, and simple vector operations typically run efficiently on CPU. GPU
acceleration matters most for embedding generation at high throughput, cross-encoder
reranking at scale, and LLM inference — allocating GPU resources only where they
actually provide leverage (rather than provisioning GPU uniformly across the whole
pipeline) is itself a meaningful cost optimization.

---

## Practical Lab 19 — Measuring and Optimizing Your Pipeline's Performance
**MODEL:** your Module 14 capstone pipeline, instrumented for timing

### 19.1 — `src/perf_timing.py` (new file)

```python
# FILE: src/perf_timing.py
# STATUS: new file. Structurally similar to src/trace.py from Module 16, but
# measures DURATION per stage instead of RECORDING each stage's output — two
# different debugging questions ("what happened" vs. "how long did it take"),
# kept in two different files on purpose.
```
```python
import time

def timed_rag_query(query, retriever, transformer, assembler, verifier):
    timings = {}

    t0 = time.perf_counter()
    normalized = transformer.transform(query)
    timings["rewrite"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    dense = retriever.vector_store.search(normalized, top_k=10)
    timings["dense"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sparse = retriever.keyword_index.search(normalized, top_k=10)
    timings["sparse"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    candidates = retriever.retrieve(normalized, candidate_k=10, final_k=8)
    timings["fuse_and_rerank"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    assembled = assembler.assemble(query, candidates)
    timings["assemble_context"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = verifier.grounded_answer(query, [c["document"] for c in candidates],
                                       assembled["conflict_note"])
    timings["generate_and_verify"] = time.perf_counter() - t0

    return result, timings
```
Run this across 20-30 test queries and identify your **dominant component** — per §3,
this tells you exactly where optimization effort will actually pay off, rather than
guessing. For most local setups this will be `generate_and_verify` (it makes at
least three LLM calls: draft, claim extraction, verification), which is itself a
useful finding — it tells you Module 11's verification thoroughness has a real,
measurable latency cost worth knowing about.

### 19.2 — `tests/test_parallel_retrieval.py` (new file — parallel vs. sequential, measured directly)

```python
# FILE: tests/test_parallel_retrieval.py
# STATUS: new file
```
```python
import sys, asyncio, time
sys.path.insert(0, "../src")

async def sequential_retrieve(query, retriever):
    t0 = time.perf_counter()
    dense = retriever.vector_store.search(query, top_k=10)
    sparse = retriever.keyword_index.search(query, top_k=10)
    return time.perf_counter() - t0

async def parallel_retrieve(query, retriever):
    t0 = time.perf_counter()
    dense, sparse = await asyncio.gather(
        asyncio.to_thread(retriever.vector_store.search, query, top_k=10),
        asyncio.to_thread(retriever.keyword_index.search, query, top_k=10),
    )
    return time.perf_counter() - t0
```
Compare the two directly on your own setup and confirm parallel retrieval approaches
`max(T_dense, T_sparse)` rather than `T_dense + T_sparse`. **This is a measurement
script, not a permanent pipeline change** — don't rewrite `hybrid_retriever.py` to
use `asyncio` unless the measured gain is actually worth the added complexity on
your hardware; that decision itself is the point of this exercise.

### 19.3 — `src/secure_cache.py` (new file)

```python
# FILE: src/secure_cache.py
# STATUS: new file
```
```python
import hashlib
import numpy as np

def cosine(a, b):
    return float(np.dot(a, b))

def cache_key(tenant_id, auth_scope, query, knowledge_version, model_version):
    raw = f"{tenant_id}|{auth_scope}|{query}|{knowledge_version}|{model_version}"
    return hashlib.sha256(raw.encode()).hexdigest()

class SecureSemanticCache:
    def __init__(self, similarity_threshold=0.95):
        self.entries = []   # [(query_embedding, tenant_id, answer)]
        self.threshold = similarity_threshold

    def get(self, query_emb, tenant_id):
        for emb, cached_tenant, answer in self.entries:
            if cached_tenant != tenant_id:
                continue                                   # never cross tenant boundaries
            if cosine(query_emb, emb) >= self.threshold:
                return answer
        return None

    def set(self, query_emb, tenant_id, answer):
        self.entries.append((query_emb, tenant_id, answer))
```
### 19.4 — `tests/test_secure_cache.py` (new file — the most important test in this module)

```python
# FILE: tests/test_secure_cache.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from secure_cache import SecureSemanticCache
from embedder import embed_texts

def test_cache_never_leaks_across_tenants():
    cache = SecureSemanticCache()
    query_emb = embed_texts(["What is my account balance?"])[0]
    cache.set(query_emb, tenant_id="tenant_A", answer="Tenant A's private balance: $5,000")

    # Tenant B asks the identical question
    result = cache.get(query_emb, tenant_id="tenant_B")
    assert result is None, "cache leaked tenant A's cached answer to tenant B"

if __name__ == "__main__":
    test_cache_never_leaks_across_tenants()
    print("Secure cache tenant-isolation test passed.")
```
**Test the danger case from §8 directly** — this is the most important test in this
lab: simulate User A and User B with different `tenant_id`s asking the identical
question, and confirm the cache never leaks A's cached answer to B.

### 19.5 — `src/budget.py` (new file — request-level budgets, generalizing Module 12's `MAX_HOPS`)

```python
# FILE: src/budget.py
# STATUS: new file
```
```python
def approx_tokens(text: str) -> int:
    return len(text) // 4

class RetrievalBudget:
    def __init__(self, max_calls=4, max_documents=100, max_tokens=12_000):
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls_used = 0
        self.tokens_used = 0

    def can_continue(self):
        return self.calls_used < self.max_calls and self.tokens_used < self.max_tokens

    def record(self, documents):
        self.calls_used += 1
        self.tokens_used += sum(approx_tokens(d["document"]) for d in documents)
```
**Wire this into `src/iterative_retriever.py` (Module 12)** as an additional
stopping condition alongside `MAX_HOPS` and `seen_queries` — add a
`RetrievalBudget` instance to `IterativeRetriever.__init__` and check
`self.budget.can_continue()` in the loop condition. Now your multi-hop retriever has
**three independent stopping mechanisms**: hop count, query repetition, and resource
budget — each catching a different way a loop could misbehave.

**19.6. Load-shedding simulation (§18).** Implement two pipeline configurations in
`src/hybrid_rag.py` — `full_pipeline` (hybrid + reranker + `qwen2.5:7b`) and
`degraded_pipeline` (dense-only + `llama3.2:3b`) — and a simple load monitor
function that switches between them based on a simulated concurrent-request count,
confirming the system remains responsive (if lower quality) under simulated overload
rather than failing outright.

**19.7. Cost-per-successful-answer measurement (§15), tying this module back to
Module 15's evaluation framework.** Run `src/run_regression_suite.py` through both
the full and degraded pipelines, and compute cost-per-successful-answer for each
(using your local setup's compute time as a cost proxy). Confirm whether the
"cheaper" degraded pipeline is actually cheaper per *correct* answer, or whether its
quality drop makes it worse by this metric — directly testing §15's warning.

---

## Checkpoint
- [ ] Can write the RAG latency equation and explain why agentic RAG's version is a summation across hops
- [ ] Can explain why optimizing the dominant latency component matters more than optimizing an easy one
- [ ] Can explain why P95/P99 latency matters more than average, with a concrete worked example
- [ ] Understands why parallel retrieval reduces latency to roughly the max of branches rather than their sum
- [ ] Can design a secure, version-aware cache key and explain the cross-tenant leakage risk it prevents
- [ ] Can explain coarse-to-fine retrieval as both a quality and a cost-control pattern
- [ ] Understands cost-per-successful-answer and why raw cost reduction isn't always a good optimization
- [ ] Has instrumented a real pipeline, identified its dominant latency component, and implemented at least one targeted optimization with measured before/after numbers

## Common mistakes
- Optimizing retrieval latency when the LLM call is the actual dominant cost
- Building a semantic cache without tenant/authorization scoping in the cache key
- Running an expensive reranker over a raw, unnarrowed candidate set instead of a coarse-to-fine funnel
- Treating average latency as sufficient without tracking P95/P99
- Reducing infrastructure cost without checking whether it also reduced cost-per-successful-answer
- Building agentic RAG without hard retrieval/token/step budgets, leading to unpredictable latency and cost in production
