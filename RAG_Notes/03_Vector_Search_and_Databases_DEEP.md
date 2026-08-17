# Deep Module 3 — Vector Search & Vector Databases (ANN, HNSW, IVF, PQ)

## 1. The problem we actually need to solve

Suppose our document pipeline has produced 10,000,000 document chunks, each with an
embedding:
```
chunk_001 → [0.12, -0.43, 0.77, ...]
chunk_002 → [0.31,  0.18, 0.21, ...]
...
chunk_10M → [...]
```
The user asks *"How long do I have to return a product?"* We convert the query into
`Q = [0.17, -0.41, 0.71, ...]`. Now we need: `Q → find the K most similar vectors →
return their document chunks`. This is a **nearest-neighbor search** problem.

## 2. Nearest neighbor, visualized

Imagine a 2D space:
```
                    ↑
                    │
       ● A          │
                    │
                    │       ● B
             ★ Q   │
                    │
                    │                ● C
                    └────────────────────→
```
`Q` is the query. We want the closest points — maybe `Q→A = 0.8`, `Q→B = 1.4`,
`Q→C = 3.2`, so `A` is nearest, `B` second, `C` third. In real RAG systems we're
operating in hundreds or thousands of dimensions, but the concept is identical.

## 3. The simplest solution: brute-force search

With `N = 1,000,000` vectors, the simplest algorithm is:
```
for every vector:
    calculate similarity(query, vector)
sort results
return top K
```
This is called **exact nearest-neighbor search**.

## 4. Why brute force is actually useful — don't dismiss it

It has one major advantage: **it is exact**. If you calculate similarity against every
vector, you've considered every candidate, so `Recall = theoretically 100%` (assuming
correct similarity computation). This makes brute force genuinely useful for: small
datasets, evaluation, benchmarking, validating ANN indexes, and measuring retrieval
recall. In fact, when building a production retrieval system, an exact-search
implementation should serve as your **ground truth baseline** — you'll use it in
Module 3's practical lab specifically to measure how much recall your approximate
index is sacrificing.

## 5. Why brute force becomes expensive — the actual arithmetic

Let `N` = number of vectors, `D` = embedding dimensions. A similarity computation
requires roughly `O(N·D)` work per query. If `N = 10,000,000` and `D = 768`, that's
approximately `10,000,000 × 768 ≈ 7.68 × 10⁹` coordinate-level operations — **for one
query**. Now imagine 1,000 queries/second. The system becomes a serious compute and
memory-bandwidth problem, not just a "slow but workable" one.

## 6. The fundamental tradeoff this creates

We want: high recall + low latency + low memory + high throughput — simultaneously.
But these goals fight each other:
```
Exact Search    → very high recall → high computation
Approximate Search → much less computation → potentially lower recall
```
This tension is the entire reason **Approximate Nearest Neighbor (ANN)** algorithms
exist.

## 7. Exact vs approximate search

**Exact NN:** `Query → ALL vectors → calculate similarities → true top-K`.

**Approximate NN:** `Query → smart index → promising candidates → similarity
calculation → approximate top-K`.

The word "approximate" is important and easy to misread. It does **not** mean "the
system returns random results." It means: we deliberately avoid examining everything,
in exchange for speed and scalability, accepting a controlled, measurable amount of
recall loss.

## 8. The key metric: Recall@K, worked through concretely

Suppose exact search says the true top-5 is `A, B, C, D, E`. Our ANN system returns
`A, B, C, X, Y`. We retrieved 3 of the true 5, so:
```
Recall@5 = 3 / 5 = 0.6 = 60%
```
This gives us a way to evaluate approximate search quantitatively. In production RAG
this becomes essential — you don't just ask "is the vector database fast?" You ask
**"how much retrieval quality are we sacrificing to achieve that speed?"** — and you
answer it with a number, not a feeling.

## 9. The first major ANN idea: don't search everywhere

Imagine a huge city and you want the closest restaurant. You could inspect every
restaurant in the whole country, or you could narrow down progressively:
```
India → Madhya Pradesh → Gwalior → Nearby area → Restaurants
```
That's the essential intuition behind most ANN indexes: instead of searching
everything, construct a structure that helps you navigate toward promising candidates
quickly, without visiting the rest.

## 10. HNSW — Hierarchical Navigable Small World

One of the most important ANN algorithms in RAG. Break the name apart:
**Hierarchical**, **Navigable**, **Small World**. The basic idea is to construct a
graph over vectors.

## 11. First, an ordinary graph (forget embeddings for a moment)

```
A ─── B ─── C
│     │     │
D ─── E ─── F
      │
      G
```
Each node connects to other nodes — you can navigate `A → B → E → F`. Now imagine each
node is an embedding: `Node = vector`, `Edge = connection to another vector`.

## 12. Why would a graph help?

Suppose the query is near node Q. Instead of comparing Q with every one of 10 million
nodes one by one, you navigate through the graph:
```
Query → Node A → Node C → Node H → Relevant region → Top candidates
```
The graph acts as a navigation structure, not an exhaustive comparison list.

## 13. But a normal graph isn't enough

With a million vectors, if every node connects only to its immediate neighbors,
navigating from one side of the space to the other could be slow — you'd have to hop
through many intermediate nodes. We want both:
```
Local connections (fine-grained navigation):    A ─ B ─ C ─ D
Long-range connections (fast jumps across space): A ─────────────── D
```
This creates the intuition behind a **small-world graph**.

## 14. The small-world intuition

Think of a social network: `You → Alice → Bob → Charlie → someone in another city`.
You can often reach someone very far away in only a few hops. That's the general
intuition of a small-world network: **most nodes can be reached through relatively few
hops.** HNSW exploits exactly this kind of graph structure for approximate
nearest-neighbor search.

## 15. The "hierarchical" part — the layers

Instead of one graph, think of multiple stacked layers:
```
Layer 2:        A ──────────────── G
                     \          /
                      \        /
Layer 1:     A ── C ── E ── G ── I
              \  / \  / \  / \  /
               B    D    F    H

Layer 0:  A─B─C─D─E─F─G─H─I─J─K─L...
```
Higher layers are sparse; lower layers are dense.
```
Top layer    → fast long-distance navigation
Middle layers → progressive refinement
Bottom layer  → detailed local search
```

## 16. Querying HNSW, step by step

```
Q → Start at upper layer → Find a better nearby node → Move to lower layer →
Refine the search region → Bottom-layer search → Top-K
```
This is dramatically different from "compare Q against every vector."

## 17. A conceptual walkthrough

Imagine the query represents *"refund policy"*, and the vector space contains:
```
                   refund
                      ●
                    /   \
                   /     \
              ● returns  ● reimbursement
             /
            ● shipping

                           ● salary
                           ● payroll
                           ● hiring
```
The query might start at a relatively distant entry point, and HNSW navigates toward
increasingly similar regions: `Start → general business documents → customer documents
→ returns → refund → reimbursement`. The real mechanics are more sophisticated, but
this is the correct intuition to hold onto.

## 18–21. The three major HNSW parameters, one at a time

**`M`** — controls approximately how many graph connections a node maintains
(`M = graph connectivity`). Higher `M` → more edges → more memory → potentially better
search quality → potentially higher construction cost. Lower `M` → fewer edges → less
memory → potentially lower recall. This is a tradeoff, **not** a rule that "higher is
always better" — past a point, extra edges cost memory without meaningfully improving
recall.

**`efConstruction`** — controls how much effort is spent while *building* the index.
Higher `efConstruction` → more effort during indexing → potentially better graph → more
construction time. This affects index-build time, not query-time search budget.

**`efSearch`** — the important *query-time* parameter (`efSearch = how much search
effort to spend`). Higher `efSearch` → more candidates explored → better recall →
higher latency. Lower `efSearch` → fewer candidates → lower latency → potentially lower
recall. This is your **production tuning knob** — the one you adjust live, per
deployment, without rebuilding the index.

## 22. The fundamental HNSW tradeoff triangle

```
             Recall
               /\
              /  \
             /    \
            /      \
           /________\
     Latency        Memory
```
You cannot simply maximize everything without cost. Higher recall → more search →
higher latency. More graph connections → more memory. This is systems engineering, not
pure machine learning.

## 23. Why memory matters enormously — the real math

Suppose 100 million vectors, each with 1,536 dimensions, stored as FP32 (4 bytes per
dimension). Raw vector memory:
```
100,000,000 × 1,536 × 4 = 614,400,000,000 bytes ≈ 614.4 GB
```
And that's *before* accounting for graph edges, metadata, IDs, indexes, database
overhead, replication, caching, OS memory, and allocator overhead. **Vector databases
are not simply "a database containing arrays." They are serious memory-intensive
systems.**

## 24. Precision changes memory

Using FP16 (2 bytes/dimension) instead: `100,000,000 × 1,536 × 2 ≈ 307.2 GB` — half the
raw vector storage. But precision can affect retrieval quality. So again:
```
Memory ↕ Precision ↕ Quality ↕ Cost
```
— four things pulling against each other, none free to improve without affecting the
others.

## 25. Quantization — going further still

Instead of storing every coordinate at full precision, quantize it:
```
FP32 → FP16 → INT8 → compressed representation
```
The goal: less memory + faster computation, while maintaining acceptable retrieval
quality. This leads into **Product Quantization**, **Scalar Quantization**, and
**Binary Quantization** — covered further below (§27–28).

## 26. Vector index vs vector database — an important distinction

These are not the same thing. A **vector index** is the data structure/algorithm used
to search vectors efficiently — examples: HNSW, IVF, PQ. A **vector database/search
system** is the larger infrastructure that may provide: vector storage + indexing +
metadata + filtering + CRUD + persistence + replication + APIs + scaling.
```
Vector Database
      │
      ├── Storage
      ├── Metadata
      ├── Filtering
      ├── Persistence
      └── Vector Index
              └── HNSW (or IVF, or PQ...)
```
`HNSW ≠ Vector Database` — this distinction matters a great deal when comparing actual
products (Chroma, Pinecone, Qdrant, Weaviate, Milvus), since they can share the same
underlying index algorithm while differing enormously in the surrounding
infrastructure.

## 27. IVF (Inverted File Index)

1. **Cluster** the whole vector space into `n_clusters` groups (e.g. via k-means) —
   each cluster gets a centroid.
2. At query time, compare the query only against the centroids, pick the `n_probe`
   closest clusters, and search **only inside those clusters**.
```
All vectors → k-means → clusters (each has a centroid)
Query → compare to centroids → pick top n_probe clusters → search only within them
```
**Tradeoff:** more clusters searched (`n_probe`) → better recall, more work. IVF is
usually faster to build than HNSW but needs a representative sample to train the
clustering, and can degrade if the data distribution shifts significantly after
training (e.g. a corpus that grows a whole new topic area the original clustering
never saw).

## 28. Product Quantization (PQ) and why IVF+PQ is the billion-scale combo

PQ splits each vector into sub-vectors and quantizes (approximates) each sub-vector to
one of a small set of "codebook" prototypes, shrinking storage dramatically — a
768-dim float32 vector at ~3KB might compress to well under 100 bytes — at some
precision cost. **IVF + PQ** is the classic combination for billion-scale retrieval:
cluster to narrow the search space, then quantize to keep memory bounded. This is also
the foundation of approaches like **DiskANN**, which lets you search indexes far
larger than RAM by keeping compressed vectors on fast SSD storage.

**HNSW vs IVF, side by side:**

| | HNSW | IVF (+PQ) |
|---|---|---|
| Query speed | Very fast | Fast |
| Memory | Higher (graph edges) | Lower, especially with PQ |
| Build time | Slower | Faster |
| Best for | Millions of vectors, RAM available | Billions of vectors, memory-constrained |

## 29. What happens when data changes? (production complexity beyond search itself)

Suppose you have 10 million documents and one changes. You need:
```
Document updated → Re-parse → Re-chunk → Re-embed → Update index
```
What if 10,000 documents change every minute? Now you're dealing with: incremental
indexing, batch indexing, asynchronous workers, queues, consistency, index rebuilds,
backpressure, and versioning. **RAG quickly becomes a distributed data system**, not
just a search problem — this is the seed of the full course's later architecture
modules.

HNSW graphs specifically are awkward to delete from — removing a node can disconnect
its neighbors — so most systems "tombstone" deleted vectors (mark as deleted, exclude
from results, but leave them physically in the graph) and periodically
rebuild/compact rather than deleting live nodes one at a time.

## 30. Retrieval is not the same as relevance — a critical concept

Suppose the vector database returns the top 10 vectors. That does **not** guarantee
those are the best 10 chunks for the LLM. Why? Because embedding similarity is only
*one* signal. You may also need: metadata + keyword relevance + business rules +
recency + permissions + reranking. Therefore a production retrieval pipeline often
looks like:
```
Query → Candidate Retrieval → 100 candidates → Filtering → Reranking → 10 best chunks → LLM
```
This is a significant conceptual jump from beginner RAG, and it's exactly what Modules
6, 7, and 9 build out in full.

## 31. Metadata filtering — the pre-filter vs post-filter problem

Metadata filtering ("only chunks where `department = legal`") creates a genuinely hard
engineering problem: **pre-filter vs post-filter**.
- **Pre-filtering** (restrict the candidate set before ANN search runs) can break the
  graph-traversal assumptions HNSW relies on and hurt recall specifically when the
  filter is very selective — the graph was built assuming a broad, evenly-distributed
  candidate space, and a narrow filter can strand the search in a poorly-connected
  region.
- **Post-filtering** (search first, then discard filtered-out results) risks returning
  fewer than `top_k` usable results if too many of the top hits get filtered away —
  you might ask for 5 results and end up with 1 after filtering.

Production vector databases implement hybrid strategies for this (e.g. over-fetching
candidates before filtering, or filter-aware graph traversal) — there's no universally
"correct" answer, only tradeoffs to make deliberately.

## 32. A production retrieval architecture (where we're heading)

```
                         USER
                           │
                           ▼
                        Query
                           │
                           ▼
                 Query Understanding
                           │
              ┌────────────┴────────────┐
              │                         │
              ▼                         ▼
        Dense Retrieval           Sparse Retrieval
              │                         │
              └────────────┬────────────┘
                           ▼
                     Candidate Set
                           │
                           ▼
                  Metadata Filtering
                           │
                           ▼
                      Reranking
                           │
                           ▼
                    Top-K Context
                           │
                           ▼
                         LLM
```
We'll build every piece of this across Modules 6, 7, 9, and 10.

## 33. The surprising lesson: RAG is not "embeddings + HNSW"

At this point you might think: *"So RAG is basically embeddings + HNSW."* No — we've
only solved one part of retrieval. A realistic RAG system has at least these layers:
```
                 RAG
                  │
        ┌─────────┴─────────┐
        │                   │
   Knowledge           Retrieval
   Pipeline              Pipeline
        │                   │
   Parsing               Dense
   Chunking              Sparse
   Embedding             Hybrid
   Indexing              Filtering
        │                 Reranking
        │                   │
        └─────────┬─────────┘
                  │
               Context
                  │
                  ▼
                 LLM
```
And around the entire thing: security, observability, evaluation, caching, cost,
reliability, scaling — most of which the rest of your full 100-lesson course covers.

## 34. What happens if we increase `efSearch`? (reasoning like an engineer)

Suppose `efSearch = 20`, and you increase it to `efSearch = 100`. Likely result:
candidates explored ↑, recall ↑, latency ↑, CPU work ↑. Increase again to
`efSearch = 500`: recall ↑ (but less), latency ↑↑, CPU ↑↑ — **eventually, increasing it
further provides very little additional recall.** This is a diminishing-returns
tradeoff. A production engineer benchmarks `efSearch` vs `Recall@K` vs p50 latency vs
p95 latency vs p99 latency vs CPU — not just average latency (see next section for why
that last part matters so much).

## 35. Why p99 latency matters more than the average

Imagine 1,000 requests: 999 take 30ms, 1 takes 5 seconds. The *average* latency might
still look reasonable (a bit over 35ms). But real users experience that tail — someone
actually waited 5 seconds. Production systems therefore track:
```
p50 = median      p95 = 95th percentile      p99 = 99th percentile
```
This is where RAG starts intersecting directly with performance engineering — a single
average number can hide the exact experience that makes users think your system is
broken.

## 36. Mini exercise (work through this before the practical lab)

You have: 50 million document chunks, embedding dimension = 1536, FP32 vectors. You
need: 500 queries/sec, p99 latency < 200ms, high retrieval recall.

1. Would brute-force search be a good default? Why? *(No — the arithmetic in §5 makes
   this concrete: at this scale and query rate, brute force would blow well past your
   latency budget.)*
2. Would HNSW help? Why? *(Yes — it trades a controlled, measurable amount of recall
   for the speed needed to hit your latency target at this scale.)*
3. What happens if you increase `efSearch`? *(Recall up, latency up — tune against
   your actual p99 budget, not intuition.)*
4. What happens to memory if you change FP32 → FP16? *(Roughly halves raw vector
   storage — compute the actual GB for 50M × 1536 dims yourself, both ways.)*
5. What happens if you increase `M`? *(More memory, richer graph, potentially better
   recall, slower index build — apply the tradeoff from §18–22.)*
6. Would maximizing vector-search recall necessarily maximize final RAG answer
   quality? **No** — and understanding *why not* is exactly what Modules 7, 9, 10, and
   11 exist to teach: recall gets the right chunk into your candidate set; nothing
   about vector search alone guarantees it survives ranking, context assembly, and
   faithful generation intact.

---

## Practical Lab 3 — A Real Persistent Vector Store with Chroma, Benchmarked
**MODEL:** none needed for this lab (pure retrieval) · builds directly on Module 1's
`SimpleVectorStore`

**1. Install & restructure:**
```bash
pip install chromadb
pip freeze | grep -i chromadb >> requirements.txt
```
Your `local_rag_lab/` now looks like this (compare against
`00_PROJECT_STRUCTURE.md` if anything looks unfamiliar):
```
local_rag_lab/
├── data/knowledge.txt
├── vector_db/
│   └── chroma/                  # created automatically the first time ingest.py runs
└── src/
    ├── config.py
    ├── chunker.py                # edited in step 2 below
    ├── embedder.py
    ├── vector_store.py            # from Module 1 — kept, not deleted; see note below
    ├── ingest.py                  # new file, step 4
    └── query.py                   # new file, step 5
```
**Why keep `vector_store.py` around when Chroma replaces what it does?** Because
`SimpleVectorStore` is still the fastest way to unit-test retrieval *logic* (fusion
math in Module 6, MMR in Module 10) without needing Chroma running — a real vector
database is for production-shaped storage; a 20-line NumPy class is for testing an
algorithm in isolation. Deleting it now would mean rebuilding it later.

**2. A slightly smarter, paragraph-aware chunker** — this **edits** the existing file
from Module 1, it does not create a new one:
```python
# FILE: src/chunker.py
# STATUS: edits the file from Module 1 (replace chunk_text's body)
```
```python
def chunk_text(text, chunk_size=500):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            chunks.append(paragraph)
            continue
        for start in range(0, len(paragraph), chunk_size):
            chunk = paragraph[start:start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
    return chunks
```
Run `python tests/test_chunker.py` (from Module 1) right after this edit — this is
exactly the habit that test file was built for: confirming the edit didn't break the
size/emptiness guarantees the earlier tests check, before you build anything new on
top of it.

**3. Metadata enters the system.** Every stored chunk now carries provenance:
```python
{"source": "knowledge.txt", "chunk_id": 4, "position": 4}
```
This is the seed of citations, filtering, versioning, and audit trails you'll build out
fully in Modules 4, 9, and 10 — start storing it now even though you won't fully use
it yet.

**4. Ingestion**

```python
# FILE: src/ingest.py
# STATUS: new file
```
```python
import chromadb
from sentence_transformers import SentenceTransformer
from chunker import chunk_text

DATA_FILE = "data/knowledge.txt"
DB_PATH = "vector_db/chroma"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection("knowledge")
model = SentenceTransformer(EMBEDDING_MODEL)

with open(DATA_FILE, "r", encoding="utf-8") as f:
    text = f.read()

chunks = chunk_text(text, 500)
embeddings = model.encode(chunks, normalize_embeddings=True).tolist()
ids = [f"chunk-{i}" for i in range(len(chunks))]
metadatas = [{"source": DATA_FILE, "chunk_id": i, "position": i} for i in range(len(chunks))]

collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
print(f"Ingested {len(chunks)} chunks into {DB_PATH}")
```
Run it: `python src/ingest.py` — this creates `vector_db/chroma/` on disk (which is
why that path is in your `.gitignore` from Module 1: it's a rebuildable artifact of
this script plus `data/knowledge.txt`, never something to track directly).

**5. Query side**

```python
# FILE: src/query.py
# STATUS: new file. Deliberately separate from ingest.py — see the explanation below
```
```python
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="vector_db/chroma")
collection = client.get_collection("knowledge")
model = SentenceTransformer("all-MiniLM-L6-v2")

def search(query, top_k=2, source_filter=None):
    q_emb = model.encode(query, normalize_embeddings=True).tolist()
    kwargs = {"query_embeddings": [q_emb], "n_results": top_k}
    if source_filter:
        kwargs["where"] = {"source": source_filter}
    results = collection.query(**kwargs)
    return list(zip(results["documents"][0], results["metadatas"][0], results["distances"][0]))

if __name__ == "__main__":
    for doc, meta, dist in search("What is chunking?"):
        print(f"\n[{meta}] (distance={dist:.4f})\n{doc}")
```
Run it: `python src/query.py`. **Why split `ingest.py` and `query.py` into two files
instead of one script that does both?** This is worth understanding precisely, not
just following: in a real deployment, ingestion is typically a scheduled batch job
(nightly, or triggered by a document change — Module 18's event-driven pipeline) while
querying is a live, latency-sensitive API endpoint serving user requests. They have
completely different operational profiles — different failure modes, different
scaling needs, different who-gets-paged-when-it-breaks. Keeping them as separate files
now means that when Module 18 turns `ingest.py`'s logic into a real background worker,
`query.py` doesn't need to change at all.

**6. Confirm persistence** — the whole point of using a real vector DB instead of
Module 1's in-memory list. Run `ingest.py` once. Then, in a **fresh Python process**
(close your terminal, reopen it, or just run `query.py` as a completely separate
invocation), run `query.py` — it should return correct results with **no re-embedding
step**, proving the index survived the process restart.

### 3.7 — `src/benchmark_hnsw.py` (new file — turning three ad-hoc experiments into one reusable tool)

```python
# FILE: src/benchmark_hnsw.py
# STATUS: new file. Consolidates the recall, HNSW-parameter, and latency experiments
# below into one script you can re-run against ANY future corpus or config change —
# not just this lesson's tiny knowledge.txt.
```
**Why does this deserve its own file instead of three throwaway snippets you type
once and discard?** Because you will want to re-run exactly this benchmark every time
you change something that could affect retrieval quality or speed — a new chunking
strategy (Module 5), a different embedding model (Deep Module 2 §22's migration
warning), a new `hnsw:search_ef` value in production. A benchmark you can only run
once, by hand, from your terminal history, is a benchmark you won't actually re-run.
```python
import time
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

def brute_force_top_k(query_emb, all_embs, k=5):
    scores = all_embs @ query_emb
    return set(np.argsort(scores)[::-1][:k].tolist())

def recall_at_k(approx_ids, exact_ids):
    return len(set(approx_ids) & exact_ids) / len(exact_ids)

def benchmark_recall(collection, model, test_queries, k=5):
    """Direct hands-on version of §8's Recall@K formula, against a real Chroma index."""
    all_data = collection.get(include=["embeddings"])
    all_embs = np.array(all_data["embeddings"])
    all_ids = all_data["ids"]

    for q in test_queries:
        q_emb = np.array(model.encode(q, normalize_embeddings=True))
        exact = brute_force_top_k(q_emb, all_embs, k=k)

        start = time.perf_counter()
        approx_result = collection.query(query_embeddings=[q_emb.tolist()], n_results=k)
        latency_ms = (time.perf_counter() - start) * 1000
        approx_ids = {all_ids.index(i) for i in approx_result["ids"][0]}

        print(f"{q!r}: recall@{k}={recall_at_k(approx_ids, exact):.2f}, latency={latency_ms:.2f}ms")

def benchmark_hnsw_params(client, chunks, embeddings, ids, metadatas, ef_values=(10, 200)):
    """Builds a fresh collection per ef value so results are directly comparable —
    reusing one collection across configs would contaminate the comparison."""
    for ef in ef_values:
        name = f"knowledge_ef{ef}"
        collection = client.get_or_create_collection(name, metadata={"hnsw:search_ef": ef})
        collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        print(f"\n--- hnsw:search_ef = {ef} ---")
        yield collection   # caller runs benchmark_recall() against each yielded collection

def benchmark_latency_percentiles(collection, query_emb, n_runs=200):
    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        collection.query(query_embeddings=[query_emb.tolist()], n_results=5)
        latencies.append((time.perf_counter() - start) * 1000)
    latencies.sort()
    p50 = latencies[len(latencies)//2]
    p95 = latencies[int(len(latencies)*0.95)]
    p99 = latencies[int(len(latencies)*0.99)]
    print(f"p50={p50:.2f}ms  p95={p95:.2f}ms  p99={p99:.2f}ms")
    return p50, p95, p99

if __name__ == "__main__":
    client = chromadb.PersistentClient(path="vector_db/chroma_benchmark")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    test_queries = ["What is chunking?", "How does retrieval work?", "What is an embedding?"]

    from chunker import chunk_text
    with open("data/knowledge.txt", encoding="utf-8") as f:
        chunks = chunk_text(f.read(), 500)
    embeddings = model.encode(chunks, normalize_embeddings=True).tolist()
    ids = [f"c-{i}" for i in range(len(chunks))]
    metadatas = [{"chunk_id": i} for i in range(len(chunks))]

    for collection in benchmark_hnsw_params(client, chunks, embeddings, ids, metadatas):
        benchmark_recall(collection, model, test_queries)
        q_emb = model.encode(test_queries[0], normalize_embeddings=True)
        benchmark_latency_percentiles(collection, q_emb)
```
Run it: `python src/benchmark_hnsw.py`. On a small corpus you'll likely see recall at
or near 1.0 for both `ef` values (small indexes rarely need much approximation to be
exact) — the experiment becomes genuinely informative once your corpus grows into the
tens of thousands of chunks. **This is the single most important experiment in this
module** — do not skip running it, even though the results on a toy corpus will look
unremarkable; the point is having the tool ready for when your corpus isn't toy-sized
anymore.

---

## Checkpoint
- [ ] Can explain why exact nearest-neighbor search doesn't scale past millions of vectors, with the actual O(N·D) arithmetic
- [ ] Can describe HNSW's layered-graph search in your own words, including why both local and long-range edges matter
- [ ] Can name all three HNSW parameters (M, efConstruction, efSearch) and which one is the live production tuning knob
- [ ] Can describe IVF's cluster-then-search approach and its main tradeoff vs HNSW
- [ ] Knows what Product Quantization trades away and why it enables billion-scale search
- [ ] Understands pre-filter vs post-filter metadata filtering and why it's a genuinely hard problem, not a solved one
- [ ] Can explain why p99 latency matters more than average latency, with a concrete example
- [ ] Has measured actual Recall@K and latency for at least two different `efSearch` settings on real data

## Common mistakes
- Tuning `efSearch`/`n_probe` once and never revisiting it as the corpus grows
- Treating metadata filtering as "free" — very selective pre-filters can silently wreck HNSW recall
- Forgetting that deletes in ANN indexes are usually soft (tombstoned), not instant
- Benchmarking recall without also reporting latency (or vice versa) — they're one metric, not two independent ones
- Optimizing for average latency and being surprised when p99 users complain
