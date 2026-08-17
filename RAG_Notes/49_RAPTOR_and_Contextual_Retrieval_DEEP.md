# Module 49 — RAPTOR & Contextual Retrieval: Hierarchical Trees and Anthropic's Chunk-Contextualization Method
*(This module goes beyond the source course's own lessons, covering current
industry techniques circa 2024-2025. Two of the most cited advances in
recent RAG literature address the same root problem — a chunk, viewed in
isolation, loses information the whole document would have given it — with
two structurally different fixes. This module builds both precisely,
including the specific numbers and tradeoffs each publishes.)*

## 1. The shared problem both techniques solve

Module 5 established chunking as splitting a document into retrievable
units, and flagged the tension between chunk size and coherence. Both
techniques in this module attack the same underlying failure from opposite
directions: **RAPTOR** builds *upward* from chunks — clustering and
summarizing them into a hierarchy so a query can match at whatever level of
abstraction it actually needs. **Contextual Retrieval** enriches chunks
*before* they're even embedded, so each one carries enough of its source
document's context to be self-sufficient at the leaf level. Neither
replaces the other; a mature indexing pipeline often uses both together.

## 2. RAPTOR — the problem with flat retrieval over long documents

Standard flat retrieval (Module 3-6) treats every chunk as an independent,
equally-granular unit. This works for queries with a specific, localized
answer (*"what is the refund window?"*) and works badly for genuinely
thematic queries (*"what is this 200-page report's overall argument about
market risk?"*) — no single chunk contains a summary-level answer, and
retrieving the top-K individual chunks gives the model a pile of
specifics with no synthesis. **This is exactly Module 9's multi-hop problem
but for summarization instead of fact-chaining**: the answer requires
information distributed across the whole document at a level of
abstraction no single chunk was written at.

## 3. RAPTOR's construction — recursive clustering and summarization

```
Level 0 (leaves):     original chunks
Level 1:               clusters of similar chunks, each summarized by an LLM
Level 2:                clusters of Level-1 summaries, each summarized again
Level 3 (root):          a single summary of the whole document
```
The tree is built bottom-up, once, at indexing time: embed all leaf chunks
(Module 2), cluster them (typically via a soft-clustering method like
Gaussian Mixture Models rather than hard k-means, since a chunk can
legitimately belong partially to more than one topic cluster), have an LLM
summarize each cluster into a new node, then **recurse** — cluster the
summaries themselves, summarize those clusters, and repeat until the tree
collapses to a single root summary or further clustering stops producing
meaningfully distinct groups.

```python
# FILE: src/raptor_tree_builder.py
# STATUS: new file (Module 49)

from dataclasses import dataclass, field


@dataclass
class RaptorNode:
    node_id: str
    text: str
    embedding: list[float]
    level: int                          # 0 = leaf chunk, increasing toward the root
    children: list[str] = field(default_factory=list)   # node_ids one level below


class RaptorTreeBuilder:
    """Builds the tree bottom-up at INDEX time, not query time — this is a
    one-time (or periodic, per Module 22's re-indexing discipline) cost,
    amortized across every future query against the document, unlike
    Module 12's IterativeRetriever which re-does its work per query."""

    def __init__(self, embedder, clusterer, summarizer, max_levels: int = 4):
        self.embedder = embedder
        self.clusterer = clusterer      # e.g. a soft GMM clustering implementation
        self.summarizer = summarizer    # an LLM call, summarizing a cluster's member texts
        self.max_levels = max_levels

    def build(self, leaf_chunks: list[str]) -> dict[str, RaptorNode]:
        nodes: dict[str, RaptorNode] = {}
        current_level_ids = []

        for i, chunk in enumerate(leaf_chunks):
            node_id = f"L0_{i}"
            nodes[node_id] = RaptorNode(node_id, chunk, self.embedder.embed(chunk), level=0)
            current_level_ids.append(node_id)

        level = 1
        while len(current_level_ids) > 1 and level < self.max_levels:
            embeddings = [nodes[nid].embedding for nid in current_level_ids]
            clusters = self.clusterer.cluster(embeddings)   # list[list[int]] — indices into current_level_ids

            if len(clusters) >= len(current_level_ids):
                break   # clustering stopped reducing the node count — the tree has bottomed out

            next_level_ids = []
            for cluster_idx, member_indices in enumerate(clusters):
                member_ids = [current_level_ids[i] for i in member_indices]
                member_texts = [nodes[mid].text for mid in member_ids]
                summary = self.summarizer.summarize(member_texts)
                node_id = f"L{level}_{cluster_idx}"
                nodes[node_id] = RaptorNode(
                    node_id, summary, self.embedder.embed(summary), level=level, children=member_ids)
                next_level_ids.append(node_id)

            current_level_ids = next_level_ids
            level += 1

        return nodes
```

## 4. RAPTOR's retrieval strategies — collapsed tree vs. tree traversal

Two distinct ways to query the finished tree, with a real, published
finding about which one wins in practice:

**Tree traversal**: start at the root, and at each level, select the
top-scoring child clusters, descending until reaching leaf chunks —
mirroring HNSW's layered navigation (Module 27 §4) conceptually, coarse
matching first, fine matching last.

**Collapsed tree** (RAPTOR's own published finding favors this): flatten
*every node at every level* — leaves and all intermediate summaries —
into one searchable pool, and retrieve the top-K by similarity across the
whole flattened set regardless of level. **This performs better in
practice than strict top-down traversal**, because a genuinely thematic
query might match best against a Level-2 summary while a genuinely specific
query matches best against a Level-0 leaf, and forcing top-down traversal
means a query that should match a summary node can get trapped following
whichever branch scored marginally higher at Level-1, even if a different
branch's Level-0 leaf would have been the true best match.

```python
# FILE: src/raptor_retriever.py
# STATUS: new file (Module 49)

class RaptorRetriever:
    """Implements the COLLAPSED TREE strategy: every node, at every level,
    is a candidate — retrieval doesn't care whether the best match is a
    granular leaf or an abstractive root-level summary, letting the query
    itself determine the right level of abstraction rather than forcing a
    top-down traversal decision at each level."""

    def __init__(self, nodes: dict, embedder):
        self.nodes = nodes
        self.embedder = embedder

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float, int]]:
        query_vector = self.embedder.embed(query)
        scored = [
            (node.node_id, self._cosine(query_vector, node.embedding), node.level)
            for node in self.nodes.values()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def _cosine(self, a, b) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
```
**The result mixes levels naturally**: a specific factual query's top-K
will be dominated by Level-0 leaves; a thematic query's top-K will pull in
Level-2/Level-3 summary nodes instead — the retrieval mechanism is
identical, only the query determines which level actually wins, which is
exactly the property flat retrieval structurally cannot provide.

```python
# FILE: src/test_raptor_retriever.py
# STATUS: new file (Module 49)

from dataclasses import dataclass
from raptor_retriever import RaptorRetriever


@dataclass
class MockNode:
    node_id: str
    embedding: list
    level: int


class MockEmbedder:
    def embed(self, text):
        # deterministic toy embeddings for the test
        table = {
            "specific query": [1.0, 0.0],
            "thematic query": [0.0, 1.0],
        }
        return table.get(text, [0.5, 0.5])


def main():
    nodes = {
        "leaf_1": MockNode("leaf_1", [0.95, 0.05], level=0),   # matches specific query well
        "summary_root": MockNode("summary_root", [0.05, 0.95], level=3),   # matches thematic query well
    }
    retriever = RaptorRetriever(nodes, MockEmbedder())

    specific_results = retriever.search("specific query", top_k=1)
    assert specific_results[0][0] == "leaf_1"
    assert specific_results[0][2] == 0   # a LEAF node won, correctly, for a specific query

    thematic_results = retriever.search("thematic query", top_k=1)
    assert thematic_results[0][0] == "summary_root"
    assert thematic_results[0][2] == 3   # a ROOT-LEVEL summary won, correctly, for a thematic query

    print("RAPTOR retriever test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_raptor_retriever.py
```

## 5. RAPTOR's real costs — and where it fits on Module 26's ladder

Building the tree costs one LLM summarization call per cluster, at every
level, for every document — for a large corpus, this is a genuine,
non-trivial indexing-time expense, though it's paid once (subject to
Module 22's re-indexing triggers on document change) rather than per query.
**RAPTOR is not a universal upgrade over flat chunking** — it specifically
helps when documents are long enough to have real hierarchical thematic
structure and queries genuinely span both specific and thematic types. For
short documents or corpora of narrowly-scoped, already-atomic documents
(a single-page policy, a short FAQ entry), building a tree adds indexing
cost without a corresponding retrieval benefit, since there's no meaningful
hierarchy to build — directly Module 26 §9's cost-of-complexity test:
*"what measurable problem does this component solve?"* For RAPTOR, the
honest answer is "queries that need synthesis across a long, thematically
structured document" — and nothing else.

## 6. Contextual Retrieval — Anthropic's specific method

Module 5 and Module 9 already cover the general principle (prepend document
context to a chunk before embedding). This section builds the *specific*
published technique, which differs from generic prepending in one important
way: **the context is generated per-chunk, by an LLM, situating that exact
chunk within the whole document** — not a fixed document-level header
applied identically to every chunk.

```python
# FILE: src/contextual_retrieval.py
# STATUS: new file (Module 49)

class ContextualChunkEnricher:
    """Anthropic's specific technique: an LLM call PER CHUNK, given the
    whole document and that one chunk, generates 1-2 sentences of context
    situating the chunk within the document -- genuinely different from
    Module 5's static metadata prepending (same header for every chunk),
    because the generated context is chunk-specific and can name exactly
    what makes THIS chunk's content meaningful without the surrounding text."""

    CONTEXTUALIZATION_PROMPT = """<document>
{document}
</document>
Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>
Please give a short, succinct context (1-2 sentences) to situate this chunk
within the overall document, for the purpose of improving search retrieval
of the chunk. Answer only with the succinct context."""

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def enrich(self, document: str, chunk: str) -> str:
        prompt = self.CONTEXTUALIZATION_PROMPT.format(document=document, chunk=chunk)
        context = self.llm_client.generate(prompt)
        # The generated context is PREPENDED, embedded together with the
        # original chunk -- but the ORIGINAL chunk text (not the enriched
        # version) is what's shown to the user or cited, per Module 9
        # section 10's retrieval-text-vs-display-text distinction.
        return f"{context.strip()}\n\n{chunk}"
```
**Worked example**: an isolated chunk reading *"The company's revenue grew
by 3% over the previous quarter"* is retrieval-ambiguous — which company,
which quarter? The generated context might read: *"This chunk is from an
SEC filing about ACME Corp's Q2 2023 performance; the previous quarter was
Q1 2023."* Embedded together, the chunk is now self-sufficient in a way the
original text alone never was.

### The published cost/benefit tradeoff, stated honestly
Anthropic's own reporting on this technique found combining contextual
embeddings with contextual BM25 reduced retrieval failure rate by roughly
49%, and adding reranking on top pushed the combined reduction toward 67%.
**These numbers came with a real cost**: generating context for every
chunk means one LLM call per chunk at indexing time — for a large corpus,
this is substantially more expensive than plain chunking, though prompt
caching (Module 47 §8) — caching the whole document as a stable prefix
while only the per-chunk portion of the prompt varies — sharply reduces
this cost in practice, since the expensive part (processing the whole
document) is shared across every chunk's contextualization call rather than
repeated in full each time.

```python
# FILE: src/contextual_retrieval_cost.py
# STATUS: new file (Module 49)

class ContextualRetrievalCostEstimator:
    """Extends QueryCostEstimator (Module 45) to INDEXING-time cost, and
    models the prompt-caching discount (Module 47 section 8) that makes
    per-chunk contextualization economically viable at scale -- without
    caching, the same document gets reprocessed in full for every chunk."""

    def __init__(self, doc_processing_cost_per_1k_tokens: float, chunk_cost_per_1k_tokens: float,
                 cached_document_discount: float = 0.9):
        self.doc_processing_cost = doc_processing_cost_per_1k_tokens
        self.chunk_cost = chunk_cost_per_1k_tokens
        self.cached_document_discount = cached_document_discount

    def estimate_document_indexing_cost(self, document_tokens: int, num_chunks: int,
                                         avg_chunk_tokens: int, use_prompt_caching: bool) -> float:
        if use_prompt_caching:
            # Document is processed at FULL cost once, then reused at a
            # steep discount for every subsequent chunk's contextualization call.
            first_call_doc_cost = (document_tokens / 1000) * self.doc_processing_cost
            cached_doc_cost_per_call = first_call_doc_cost * (1 - self.cached_document_discount)
            total_doc_cost = first_call_doc_cost + cached_doc_cost_per_call * (num_chunks - 1)
        else:
            # Without caching, the FULL document is reprocessed for every single chunk.
            total_doc_cost = (document_tokens / 1000) * self.doc_processing_cost * num_chunks

        total_chunk_cost = (avg_chunk_tokens / 1000) * self.chunk_cost * num_chunks
        return total_doc_cost + total_chunk_cost
```

```python
# FILE: src/test_contextual_retrieval_cost.py
# STATUS: new file (Module 49)

from contextual_retrieval_cost import ContextualRetrievalCostEstimator


def main():
    estimator = ContextualRetrievalCostEstimator(
        doc_processing_cost_per_1k_tokens=0.003, chunk_cost_per_1k_tokens=0.003)

    # A 20,000-token document split into 40 chunks
    without_caching = estimator.estimate_document_indexing_cost(
        document_tokens=20_000, num_chunks=40, avg_chunk_tokens=300, use_prompt_caching=False)
    with_caching = estimator.estimate_document_indexing_cost(
        document_tokens=20_000, num_chunks=40, avg_chunk_tokens=300, use_prompt_caching=True)

    # Caching should make a dramatic difference at 40 chunks per document --
    # the document body is the dominant cost, and it's reprocessed 39 fewer times.
    assert with_caching < without_caching * 0.2

    print(f"Without caching: ${without_caching:.4f}")
    print(f"With caching:    ${with_caching:.4f}")
    print("Contextual retrieval cost test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_contextual_retrieval_cost.py
```

## 7. Combining RAPTOR and Contextual Retrieval

The two techniques are complementary, not competing, and a strong indexing
pipeline can apply both: contextualize each leaf chunk (§6) *before*
building the RAPTOR tree (§3) — meaning the Level-0 leaves the tree clusters
and summarizes are themselves already context-enriched, and the resulting
Level-1+ summaries inherit that grounding rather than summarizing bare,
context-stripped fragments. This ordering matters: building the tree
*first* and contextualizing afterward would mean the clustering step
(which groups chunks by raw embedding similarity) never benefits from the
contextualization that most improves embedding quality in the first place.

## 8. Where both techniques sit relative to this course's existing machinery

Neither technique replaces anything already built. RAPTOR's collapsed-tree
retrieval slots directly into `hybrid_retriever.py`'s (Module 6) candidate
generation stage — the tree is just a differently-constructed index,
searched the same way flat chunks are. Contextual Retrieval's enriched
chunks flow through the exact same reranking (Modules 7, 25) and
verification (Module 11) machinery unchanged — the enrichment happens
purely at indexing time, invisible to everything downstream except that
retrieval now works better. Both are also directly Module 22-aware: a
document update means both the contextualization (§6) and the tree (§3)
need to be regenerated for the affected document, following the same
content-hashing-triggered incremental re-indexing discipline Module 22 §5
established generally.

## 9. What this module adds, precisely

Nothing in Modules 1–48 is replaced. This module builds the two most
frequently cited pre-retrieval/indexing advances in current RAG practice,
precisely: RAPTOR's recursive clustering-and-summarization tree with its
published finding that collapsed-tree retrieval beats top-down traversal,
and Anthropic's specific per-chunk LLM-generated contextualization with its
published failure-rate reduction and the prompt-caching mechanism that
makes it economically viable at scale — both shown to compose with, not
replace, this course's existing chunking, retrieval, and re-indexing
architecture.
