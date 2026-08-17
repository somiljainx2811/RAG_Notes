# Module 27 — Vector Search Internals: ANN, HNSW, IVF, PQ, DiskANN & Billion-Scale Retrieval
*(Source: L53. Module 3 treated the vector database as a black box:
`embed → store → search`. This module opens that box. Every retrieval call in
every module since Module 3 has been resting on an approximate algorithm whose
parameters silently trade recall for latency — and tuning those parameters
correctly is often worth more to end-to-end quality than any reranking or
query-rewriting technique built later in this course.)*

## 1. Exact nearest neighbor search, and why it's expensive

Exact search compares the query vector against every stored vector and
returns the true top-K by distance. For `N` vectors of dimension `D`, one
query costs `O(N·D)` — for a modest corpus of 1 million 1,536-dimensional
vectors, that's roughly `1,000,000 × 1,536 ≈ 1.5 billion` floating-point
operations *per query*. At meaningful QPS this becomes intractable well
before N reaches the range production systems actually operate at (tens of
millions to billions of vectors). **Approximate Nearest Neighbor (ANN)**
search exists to break this linear scan, trading a small, controllable amount
of recall for a large, predictable amount of speed.

### ANN changes the question
Exact search asks *"what is the true top-K?"* ANN asks *"what is very likely
to be close to the true top-K, computed much faster?"* This reframing is not
a compromise forced by weak hardware — it's the correct question for
retrieval, because Module 7's reranker already exists specifically to recover
precision from an imperfect candidate set (§9 makes this connection
explicit). **Approximation is a tradeoff, not a bug**: a 98% recall@100 index
that answers in 5ms is very often the right choice over a 100% recall index
that answers in 400ms, because the reranker downstream can recover most of
the lost precision far more cheaply than exact search can buy it back.

## 2. Distance functions — the arithmetic underneath every similarity score

Every module since Module 2 has used "similarity" as an abstraction; this is
what's actually being computed.

**Euclidean distance**: `d(q, x) = √(Σ(qᵢ − xᵢ)²)` — literal straight-line
distance between two points in vector space.

**Squared Euclidean distance**: `d²(q, x) = Σ(qᵢ − xᵢ)²` — the square root is
monotonic, so for *ranking* purposes (not absolute distance values), skipping
the square root gives identical rankings at lower compute cost. Most
production ANN systems rank by squared distance internally for exactly this
reason.

**Cosine similarity**: `cos(q, x) = (q · x) / (‖q‖ · ‖x‖)` — measures the
angle between vectors, ignoring magnitude. This is why embedding
normalization matters: if all stored vectors are pre-normalized to unit
length (`‖x‖ = 1`), cosine similarity collapses to a plain dot product,
removing a division from the hot path of every single comparison.

**Inner product**: `q · x = Σ(qᵢ · xᵢ)` — the cheapest of the three to
compute, and identical to cosine similarity when vectors are unit-normalized.
**Why normalization matters, concretely**: without it, a large-magnitude
vector can win an inner-product search purely by being "bigger," regardless
of directional similarity to the query — a normalization bug is one of the
most common silent quality regressions in a vector search system, because it
degrades results smoothly rather than failing loudly.

## 3. ANN algorithm families, and the optimization problem they all solve

```
ANN Families
     │
 ┌───┼──────────┬──────────────┐
 ▼              ▼              ▼
Graph-based   Cluster-based   Quantization-based
(HNSW)        (IVF)           (PQ, Scalar Quant.)
```
Every ANN algorithm is solving the same underlying optimization problem:
`maximize Recall, subject to Latency ≤ L, Memory ≤ M` — the three axes trade
against each other, and no algorithm escapes the trade, it only chooses a
different point on the surface (or, as with IVF+PQ in §6, combines two
algorithms to move along more than one axis at once).

## 4. HNSW — Hierarchical Navigable Small World graphs

The basic idea: build a graph where nearby vectors are connected, then
instead of comparing the query against everything, *navigate* through the
graph toward it.

### Greedy search, and why a single graph isn't enough
Starting from some entry node, at each step compute distance from the query
to the current node's neighbors and move to whichever neighbor is closer —
`A → B → F → G`, converging toward a good region without ever touching most
of the graph. But **pure greedy search on a single graph can get trapped in a
local optimum** — a region that looks good relative to its immediate
neighbors but isn't globally the closest to the query. HNSW solves this with
**multiple layers**:
```
Layer 2 (sparse):   A ─────────── G
                      \           /
Layer 1 (denser):     A─B─C─D─E─F─G─H
Layer 0 (densest):    A─B─C─D─E─F─G─H─I─J─K─L─M─N
```
Higher layers are sparse, allowing large jumps across the vector space
cheaply; lower layers are dense, allowing fine local refinement. Search
begins at the top, sparse layer and descends: `Layer 2 (large jumps) → Layer
1 (finer navigation) → Layer 0 (local search) → Top-K`. This is directly
analogous to navigating `country → city → street → building` — each level
narrows the search radius using a cheaper, coarser structure before handing
off to a finer one, which is precisely the coarse-to-fine pattern this
entire module keeps re-deriving at every level of the stack (§6, §9).

### HNSW's three critical parameters
```python
# FILE: src/vector_index_config.py
# STATUS: new file (Module 27) — extends config.py's existing constants

HNSW_M = 16                 # graph connections per node
HNSW_EF_CONSTRUCTION = 200  # build-time search effort
HNSW_EF_SEARCH = 50         # query-time search effort (the main runtime tuning knob)
```
**`M`** controls roughly how many graph edges each node maintains. Larger M →
more edges → better connectivity → higher recall, but also more memory and
slower construction. Smaller M → less memory, faster construction, but
potentially lower recall from sparser connectivity.

**`efConstruction`** controls how much effort is spent finding good neighbors
*while building* the index. Higher → a better-connected graph → higher recall
ceiling, but slower indexing — this is a one-time build-time cost, not a
per-query cost, so it's usually worth spending generously.

**`efSearch`** controls search breadth *at query time* — how many candidate
nodes are explored while descending through the layers. Higher efSearch →
more nodes explored → higher recall → higher latency, and unlike `M` and
`efConstruction`, **this is the parameter you can change per query without
rebuilding anything**, which makes it the single most useful runtime tuning
knob in the whole system.

### Adaptive efSearch — tying this back to Module 23's decision engine
```
Easy query:               efSearch = 50
Hard query:                efSearch = 300
Extremely difficult query: efSearch = 1000
```
This creates a genuine quality/cost adaptive retrieval system, and it should
be driven by exactly the same query-complexity signal
`decision_engine.py` (Module 23) already computes for model-tier and
retrieval-strategy routing — a query classified `HIGH` complexity should get
a higher `efSearch` on top of a larger reranking candidate budget (Module
25's `rerank_k`), not just a bigger model.

```python
# FILE: src/adaptive_ann.py
# STATUS: new file (Module 27)

class AdaptiveANNRouter:
    """Maps the same Complexity signal decision_engine.py (Module 23) already
    computes onto an efSearch value, so query-time ANN cost scales with query
    difficulty rather than using one global efSearch for every request."""

    _EF_SEARCH_BY_COMPLEXITY = {
        "low": 50,
        "medium": 150,
        "high": 400,
    }

    def ef_search_for(self, complexity: str) -> int:
        return self._EF_SEARCH_BY_COMPLEXITY.get(complexity, 150)
```

```python
# FILE: src/test_adaptive_ann.py
# STATUS: new file (Module 27)

from adaptive_ann import AdaptiveANNRouter


def main():
    router = AdaptiveANNRouter()
    assert router.ef_search_for("low") == 50
    assert router.ef_search_for("high") == 400
    assert router.ef_search_for("unknown") == 150   # sane default, never zero
    print("Adaptive ANN router test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_adaptive_ann.py
```

## 5. HNSW's memory cost, and why compression becomes unavoidable

HNSW stores the full-precision vector for every node plus the graph edges
themselves — for a large corpus, vector storage alone dominates. A rough
back-of-envelope: 1 billion vectors × 1,536 dimensions × 4 bytes (float32) ≈
**6.144 TB** just for the raw vectors, before graph edges are even counted.
This single number is why compression stops being optional at scale and
becomes a structural requirement of the index design.

## 6. Compression: scalar quantization and product quantization

**Scalar quantization** reduces each dimension's precision individually
(float32 → int8, for example) — simple, fast, and a straightforward
precision/memory tradeoff, but it doesn't exploit any structure across
dimensions.

**Product Quantization (PQ)** is more sophisticated. Split a `D`-dimensional
vector into subspaces — for `D = 128`, split into 8 sub-vectors of 16
dimensions each. Each subspace gets its own codebook of, say, 256 centroids,
learned from the data. Instead of storing the raw floats for each subspace,
store the *index of the nearest codebook centroid* — an 8-bit integer per
subspace. A 128-dimensional float32 vector (`128 × 4 = 512 bytes`) compresses
to roughly **8 bytes** plus shared codebook overhead — a compression ratio
on the order of 64x. **Why PQ works**: vectors contain redundancy, and full
floating-point precision on every dimension is rarely necessary to preserve
enough information for the vector to end up in the correct neighborhood.

**Distance using PQ** doesn't require reconstructing the original vector —
distance between a query and a PQ-encoded vector can be approximated using
*precomputed* distances between the query's own sub-vectors and each
subspace's codebook centroids, looked up rather than recomputed per
candidate. This is what makes PQ-compressed search fast, not just
memory-efficient — the compression and the speedup come from the same
mechanism.

## 7. IVF — Inverted File Index

A structurally different approach: divide the vector space into clusters,
assign every vector to its nearest cluster centroid, and at query time search
only the clusters nearest the query.
```
                 Vector Space
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
     Cluster A     Cluster B     Cluster C
        │             │             │
      10K vec       12K vec       8K vec
```
For 1 billion vectors split across 100,000 clusters (~10,000 vectors per
cluster), searching the 10 nearest clusters means comparing against roughly
`10 × 10,000 = 100,000` candidates instead of 1,000,000,000 — a massive
reduction, at the cost of potentially missing a relevant vector that happens
to sit near a cluster boundary and was assigned to a cluster the query didn't
probe.

### nlist and nprobe — IVF's own tuning knobs, directly analogous to HNSW's M and efSearch
**`nlist`** is the number of clusters — higher nlist means smaller clusters
and fewer candidates per cluster (potentially faster search), but more
coarse-grained cluster-centroid comparisons to find the right clusters in the
first place. **`nprobe`** is how many clusters are searched at query time —
low nprobe (e.g. 1) is fast but risks poor recall when the true nearest
neighbor sits in an unprobed cluster; high nprobe (e.g. 100) searches more
clusters for higher recall at higher latency. This `nprobe ↑ → recall ↑ →
latency ↑` relationship is structurally identical to HNSW's `efSearch`
relationship — **every ANN family exposes essentially the same recall/latency
knob, just implemented differently.**

### IVF + PQ combined, and coarse-to-fine as a general pattern
```
Query → Find nearest IVF clusters → Search compressed PQ vectors within them
       → Retrieve candidates → Optional exact reranking
```
This combination is extremely memory-efficient — IVF narrows the search
space structurally, PQ compresses what's searched within it. This reveals a
general pattern that recurs at every level of a production retrieval stack:
`Stage 1: cheap approximation → Stage 2: more accurate approximation →
Stage 3: exact scoring → Top-K`. It is the same funnel principle Module 7
and Module 25 already established for the retrieval → rerank pipeline —
**vector search internals are just one more instance of the funnel, one
layer further down the stack than Module 7 was looking.**

## 8. Candidate generation vs. final ranking — closing the loop to Modules 7 and 25

This distinction is crucial and easy to get backwards: **ANN doesn't need to
produce the perfect final ranking. It needs to produce a good candidate
set.** A realistic production shape:
```
1 billion vectors → ANN → 500 candidates → exact similarity → 100 candidates
                                                              → cross-encoder rerank (Module 7)
                                                              → 10 → LLM
```
Each stage performs a different job at a different cost, and none of them is
individually responsible for getting the final answer exactly right — that's
an emergent property of the whole funnel, and it's exactly why an ANN index
tuned for `recall@500 = 0.99` rather than `recall@10 = 0.99` is usually the
right target: the reranker downstream is what narrows 500 down to 10
correctly, not the ANN stage.

## 9. Memory hierarchy — why vector search is often bandwidth-bound, not compute-bound

A common misconception: *"vector search is mostly arithmetic."* In practice
the bottleneck is frequently *moving data*, not computing distances:
```
CPU registers → L1 cache → L2 cache → L3 cache → RAM → NVMe SSD → Object storage
```
Modern CPUs can perform billions of floating-point operations per second, but
if vectors are scattered non-contiguously in memory, cache misses dominate
runtime — the CPU spends most of its cycles waiting for data to arrive from
a slower memory tier, not computing on data it already has. **This is why
index memory layout matters enormously**: an index whose vectors are stored
contiguously in the order the graph traversal actually visits them can
substantially outperform an equivalent index with the same algorithm and
parameters but a poor physical layout.

### SIMD and GPU retrieval
**SIMD** (Single Instruction, Multiple Data) lets one CPU instruction operate
on multiple values simultaneously — instead of four separate multiplications
`a1*b1, a2*b2, a3*b3, a4*b4`, one vectorized instruction computes all four at
once, directly accelerating dot products, distance calculations, and
quantized-vector operations. **GPUs** offer a different kind of parallelism —
massive throughput on large batches — and are excellent specifically when
large query batches, high throughput, and large candidate sets are involved.
**CPU vs. GPU is workload-dependent, not a universal winner**: CPUs favor low
latency, flexibility, and branch-heavy graph traversal (HNSW's navigation
logic is inherently branchy) on smaller workloads; GPUs favor massive
parallelism and dense arithmetic on large batches. A single query is usually
better served by a CPU; 10,000 queries batched together can make GPU
vectorized computation dramatically more efficient — the same batching
principle Module 19 applied to LLM inference, now applied one layer down to
the retrieval stage itself.

## 10. Sharding, distributed top-K, and replication

At billion- or trillion-vector scale, a single machine's RAM and compute are
insufficient regardless of algorithm choice — the vector collection has to be
partitioned:
```
                 Query
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
     Shard 1    Shard 2    Shard 3
        │          │          │
      Top-K      Top-K      Top-K
        │          │          │
        └──────────┼──────────┘
                   ▼
                Merge → Global Top-K
```
Each shard independently returns its own local top-K, and a merge step
selects the global top-K from the union. **The problem with local top-K**:
if `local_k` is set too small, a shard can discard a candidate that would
have ranked in the true global top-K — for example, if Shard 2 genuinely
holds several of the best global matches (`0.999, 0.998, ...`) but its
`local_k` is too small to surface all of them, they're lost before the merge
step ever sees them. `local_k` must therefore be tuned larger than the final
global K, with the exact margin depending on how skewed the score
distribution is expected to be across shards.

**Replication** — maintaining multiple copies of each shard — trades memory
and index-maintenance overhead for availability, higher read throughput,
failure tolerance, and load distribution, the same reliability-vs-cost
tradeoff Module 20 made for every other component in the stack, now applied
specifically to the vector index.

## 11. Index construction, online updates, and the freshness problem — connecting to Module 22

Building an ANN index is itself expensive; for billions of vectors,
construction can take hours. But real systems constantly receive new
documents, updates, and deletes, which raises hard questions this course has
already built machinery for at the knowledge layer (Module 22) but that also
has to be solved at the *index* layer specifically: how quickly are new
vectors searchable, how are deleted vectors actually removed from a graph
structure that other nodes still reference, how is fragmentation from
repeated inserts/deletes handled, and when is compaction performed?

### Freshness vs. index stability, and the delta index pattern
If a document arrives at 10:00 but the index only refreshes every 10 minutes,
it may not be searchable until 10:10 — acceptable for some applications,
unacceptable for a `freshness SLO < 1 second` requirement (directly
Module 22's `FreshnessLag` metric, now at the index-construction layer
instead of the knowledge-lifecycle layer). One solution is a **delta index
architecture**:
```
Main Index (large, stable, rebuilt periodically)
        +
Recent Delta Index (small, rebuilt frequently, holds recent inserts)
```
Query both and merge results — the delta index absorbs new vectors
immediately without requiring a full, expensive rebuild of the main index,
and gets periodically folded into the main index during a scheduled
compaction. **Deletes are hard** in a graph-based index specifically because
removing a node can disconnect other nodes that relied on it for
navigability — most systems handle this with a tombstone-and-compact
strategy structurally identical to `tombstones.py` (Module 18): mark the
vector deleted and filter it from results immediately, then physically remove
it from the graph during the next compaction pass rather than attempting a
live structural edit.

```python
# FILE: src/delta_index.py
# STATUS: new file (Module 27)

class DeltaIndexRouter:
    """Queries a small, frequently-rebuilt delta index alongside the large,
    infrequently-rebuilt main index, merging results — the ANN-layer
    equivalent of tombstones.py's soft-delete filtering (Module 18) applied
    to inserts instead of deletes."""

    def __init__(self, main_index, delta_index, tombstones: set[str]):
        self.main_index = main_index
        self.delta_index = delta_index
        self.tombstones = tombstones   # shared with tombstones.py (Module 18)

    def search(self, query_vector, k: int) -> list[dict]:
        main_results = self.main_index.search(query_vector, k=k * 2)
        delta_results = self.delta_index.search(query_vector, k=k)

        merged = [r for r in (main_results + delta_results) if r["id"] not in self.tombstones]
        merged.sort(key=lambda r: r["distance"])
        return merged[:k]
```

## 12. DiskANN — designing for SSD instead of RAM

HNSW's memory cost (§5) becomes prohibitive at sufficient scale — not every
deployment can keep a multi-terabyte graph fully in RAM. **DiskANN** designs
graph-based ANN search explicitly around SSD storage, keeping only a
carefully selected portion of the index — hot graph structures, cached
vectors, routing information — in RAM, with the bulk of the vector store and
graph/index data resident on NVMe SSD:
```
RAM
 ├── hot graph structures
 ├── cached vectors
 └── routing information

SSD
 ├── large vector store
 └── graph/index data
```
This works because modern NVMe SSDs offer large sequential and random I/O
capability far beyond older spinning-disk assumptions — combined with careful
caching and graph layout optimization, DiskANN makes billion-scale retrieval
possible without keeping everything in RAM, trading some latency for a
dramatic reduction in the RAM footprint §5's 6.144 TB estimate would
otherwise require.

## 13. Recall monitoring and ANN benchmarking

Because ANN is approximate by design, **recall must be actively monitored in
production, not assumed from the parameters chosen at build time** — index
behavior can drift from its benchmarked recall as data distribution shifts
(Module 22's data drift, one layer down). A practical benchmarking approach
holds out a set of queries with known true nearest neighbors (computed via
exact search on a manageable sample) and periodically measures `recall@K` for
the live index against that held-out set — the same regression-suite
discipline `eval_framework.py` (Module 15) applies to end-to-end answer
quality, applied specifically to the ANN layer.

## 14. Hybrid ANN and query-difficulty-aware retrieval

**Query difficulty** varies: some queries have one obvious nearest neighbor
that any reasonable `efSearch` will find; others sit in a dense, ambiguous
region of vector space where recall is genuinely harder to achieve. A
**hybrid ANN** strategy detects difficulty (e.g. from the score gap between
the 1st and 10th nearest neighbor found at a cheap, low `efSearch` — a small
gap suggests an ambiguous region worth more search effort) and escalates
`efSearch`/`nprobe` specifically for difficult queries, rather than applying
one static value to every request. This is the ANN-layer version of exactly
the adaptive-budget principle §4 and Module 25 both already established:
**spend compute where the evidence says it's needed, not uniformly.**

## 15. Billion- and trillion-scale architecture, and the network bottleneck

At billion-scale, the complete retrieval pipeline layers everything this
module has covered: `Query → Shard routing → {IVF cluster selection + PQ
compression per shard} → HNSW navigation within selected clusters → Local
top-K → Distributed merge → Global top-K → Exact rerank on survivors →
Cross-encoder (Module 7) → LLM`. At trillion-scale, a new bottleneck emerges
that none of the above addresses: **the network itself**, moving distributed
top-K results between shards and the merge coordinator, which motivates
**hierarchical retrieval** — routing a query to a small number of
likely-relevant shards *before* fanning out broadly, rather than querying
every shard for every request. Vector search at this scale is best understood
as **a hierarchical system layered on a hierarchical system**: HNSW's
layers, IVF's clusters, and shard routing are the same coarse-to-fine
principle applied recursively at three different scales.

## 16. The core optimization principle, restated

Every technique in this module — HNSW's layers, IVF's clusters, PQ's
compression, DiskANN's memory tiering, sharding's distributed top-K — is a
different implementation of the same idea: **discard the least-promising
candidates as cheaply as possible, as early as possible, so that expensive
exact computation only ever runs on a small, high-quality survivor set.**
This is the same principle Module 25 §11 named "information bottlenecks" one
layer up the stack (candidate generation → reranking → context assembly) —
Module 27 is that same principle applied recursively, one more level down,
inside the ANN index itself. **The next bottleneck**, once vector search
itself is well-tuned, is almost always the reranking and generation stages
this course already built in Modules 7, 11, and 25 — which is exactly why
tuning `efSearch`/`nprobe` correctly is often the *cheapest* lever available
for improving end-to-end RAG quality, and the one most systems tune last
instead of first.
