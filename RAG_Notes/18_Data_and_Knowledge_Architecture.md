# Module 18 — Production RAG Data & Knowledge Architecture
*(Source: L29. This module reframes RAG as a knowledge-lifecycle-management problem,
not just a retrieval problem — the piece every tutorial-scale RAG system skips.)*

## 1. The transition this module makes

So far we've mostly treated the corpus as static: `Documents → Chunk → Embed → Index →
Retrieve`. Real systems aren't like that. Production data is constantly changing: new
documents, updated documents, deleted documents, corrected documents, renamed
documents, changed permissions, changed versions, disconnected sources, duplicates,
conflicts. **Production RAG is not simply a retrieval problem. It is a knowledge
lifecycle management problem.**

## 2. Static RAG vs production RAG

A tutorial system: `PDF → Load → Chunk → Embed → Vector DB → RAG`. Production looks
like:
```
                    DATA SOURCES
       ┌─────────────────┼─────────────────┐
       ▼                 ▼                 ▼
   Databases         Documents           APIs
       └─────────────────┼─────────────────┘
                         ▼
                  INGESTION LAYER → NORMALIZATION → DOCUMENT PARSER →
                  CHUNKING/ENRICHMENT → EMBEDDING PIPELINE →
                  INDEXING/STORAGE → RETRIEVAL SYSTEM → LLM
```
Plus a critical loop that tutorial systems never build: `Source changes → Change
detection → Re-ingestion → Re-indexing → Old representation removed → New
representation becomes active`. **That loop is the knowledge lifecycle**, and it's
where most of this module lives.

## 3. The knowledge lifecycle, in full

```
DISCOVER → INGEST → NORMALIZE → PARSE → ENRICH → CHUNK → EMBED → INDEX →
SERVE → UPDATE → REINDEX → ARCHIVE/DELETE
```
Every stage can fail independently — treat ingestion as a real data pipeline with its
own reliability engineering, not a one-time script.

## 4. Source of truth — the vector database is not it

Where does authoritative knowledge actually live? HR policies → HRIS/document
management system. Product information → product database. Financial information →
financial database. Technical documentation → Git/documentation platform. **The vector
database should generally not become the ultimate source of truth.** Think: `Source of
Truth → Derived RAG Index`, never the reverse.

## 5. The RAG index as a materialized view — a powerful database analogy

Your source data is documents; your RAG index contains chunks, embeddings, metadata,
BM25 index, graph relationships — a *derived representation*, exactly like a database
materialized view derived from base tables. **If the source changes, the derived
representation may need to change too** — and just like a materialized view, it can go
stale if the refresh pipeline breaks.

## 6. Why this matters — the stale-knowledge failure, worked through

A policy says *"Refunds allowed within 30 days."* You index it. The company later
changes the policy to *"Refunds allowed within 60 days."* **But the old chunks remain
in the vector database.** Retrieval can now return "30 days" even though the true
source of truth says "60 days." This is the exact stale-data failure from Module 16
§17, now traced to its systemic cause: a materialized view (the index) that never got
refreshed when its source changed.

## 7. Freshness — defined precisely, and distinguished from recency

```
Freshness = CurrentTime − LastSuccessfulSync
```
Freshness *requirements* differ wildly by domain: a rapidly changing source might need
minutes; stable technical documentation might tolerate days; historical documents may
not need freshness at all. **Freshness is not the same as recency.** A document can be
old but still fully authoritative — a 2018 company policy might be intentionally
retrieved for a historical question. The right question is never "is this document
old?" but **"is this document valid for this query?"** — which requires timestamp,
version, validity interval, and status metadata together, not just an age check.

## 8. Document versioning and temporal retrieval

```python
document = {
    "document_id": "POLICY_17", "version": 4,
    "effective_from": "2026-01-01", "effective_until": None, "status": "active",
}
```
`Policy 17, Version 3` might be effective `2025-01-01 → 2025-12-31`; `Version 4`
effective `2026-01-01 → present`. **Temporal retrieval**: for *"What was the refund
policy in 2024?"*, a naive system retrieves the latest document (wrong); a
time-aware system retrieves the version satisfying `effective_from <= requested_date
AND effective_until >= requested_date` — directly implementing Deep Module 9
§13-14's temporal reasoning discussion as a concrete indexing requirement.

## 9. Document identity — a harder problem than it looks

How do you know `policy.pdf`, `policy_v2.pdf`, `policy_final.pdf`, and
`policy_final_revised.pdf` are actually the same logical document at different
versions? **Filename is not reliable.** You need a stable logical identity independent
of filename: `document_id = HR_REFUND_POLICY, version = 7` → `HR_REFUND_POLICY:v7` as
the real, stable key everything else references.

## 10. Content hashing — avoiding unnecessary reprocessing

```
hash = SHA256(content)
```
If the next ingestion run produces the same hash, **no content actually changed — skip
re-embedding entirely.** If the hash differs, reprocess. This is Deep Module 4 §21's
idempotency mechanism, now framed explicitly as a cost-saving device at production
scale: reprocessing 10 million unchanged documents on every ingestion run would be
enormously wasteful compute for zero benefit.

## 11. Idempotent ingestion and upsert

Running the same ingestion event multiple times should never create duplicate or
inconsistent data — `document_id + version` should uniquely identify the object, so
repeated processing converges to the same final state rather than accumulating
duplicates. This requires **upsert** semantics (`if chunk_id exists: update, else:
insert`) rather than blind insert — critical the moment documents get reprocessed,
which in production happens constantly.

## 12. Incremental indexing — don't re-embed everything on every change

You do not want `10 million documents → any change → re-embed all 10 million` — that's
extremely expensive and slow. Instead: `10 million documents → detect changed
documents (via content hashing) → 10 changed → reprocess only those 10`. This is
**incremental indexing**, and it's what makes production-scale ingestion economically
viable at all.

## 13. Change Data Capture (CDC) and event-driven ingestion

For database-backed sources, changes can be captured via CDC: `Database → Change Log →
INSERT/UPDATE/DELETE → RAG Pipeline`. Example: `Customer table → UPDATE customer_id=123
→ CDC event → re-index relevant knowledge` — dramatically reducing synchronization
latency compared to periodic full re-scans.

A scalable event-driven architecture:
```
Source → Change Event → Event Bus →  Parser → Chunker → Embedding → Indexer
                                   ↘ Metadata
                                   ↘ Audit
```
**Why an event bus?** If every source directly calls the embedding service, you get
tight coupling — a burst of 100,000 document changes could overwhelm a synchronous
pipeline. `Source → Event Bus → Consumers` decouples ingestion stages, letting each
scale independently.

## 14. Backpressure, retries, and dead-letter queues

If incoming changes arrive at 10,000/sec but embedding capacity is only 2,000/sec, the
system needs **backpressure** handling — an event queue buffers the mismatch instead
of collapsing. Production ingestion *will* fail sometimes (parser timeout, embedding
API timeout, vector DB unavailable, network failure, corrupt document, rate limits) —
so retries are necessary, but **naive retries can produce a retry storm** (failure →
retry → failure → retry → retry storm, compounding load on an already-struggling
system). Use exponential backoff + jitter + retry limits + a **dead-letter queue**: a
document that repeatedly fails processing gets moved aside for later inspection
instead of blocking the entire pipeline.

## 15. Partial failure — a genuine design decision, not a bug to eliminate

A document with 100 chunks: 97 embed successfully, 3 fail. What should happen?
**Atomic** — don't publish anything until all 100 succeed (better for high-consistency
requirements). **Partial** — publish the 97 and retry the 3 separately (better for
availability at large corpus scale). **Neither is universally correct** — this is a
real system-design tradeoff you make deliberately based on your consistency
requirements, not a bug to "fix" toward one option or the other.

## 16. Atomic index publishing — blue/green and shadow indexing

Rather than modifying a live index unpredictably: `Build Index V2 → Validate V2 →
Switch alias → Active Index = V2`. This mirrors blue/green deployment: `rag_index_v1`
serves production while `rag_index_v2` is built and validated; a single alias switch
makes v2 active, and — critically — **rollback is just switching the alias back**, a
fast, low-risk recovery path if something goes wrong post-launch.

**Shadow indexing** goes further: run `v2` against real production traffic *without*
exposing its results to users, comparing retrieval quality, latency, cost, and
freshness against the live `v1` before ever switching — directly extending Module
15's shadow-testing concept to the *index* itself, not just the model.

## 17. Deletes are hard — and tombstones are the fix

Updating documents is straightforward; deletion is subtler. Deleting Document A (20
chunks, 20 embeddings) requires removing document metadata, chunks, embeddings, graph
relationships, search index entries, *and* cache entries — miss any one of these and
deleted information can still be retrieved. **Tombstones** solve the distributed
-consistency problem: instead of immediately deleting everywhere at once, mark
`document_id=A, status=deleted`; retrieval immediately excludes tombstoned documents,
while background cleanup physically removes them from vector DB, graph DB, keyword
index, cache, and object storage asynchronously. This gives a **consistent logical
state instantly**, even when physical cleanup across multiple systems takes longer.

## 18. Metadata is first-class data, not an afterthought

```python
chunk_metadata = {
    "document_id": "...", "chunk_id": "...", "version": 7, "tenant_id": "...",
    "department": "finance", "classification": "confidential",
    "created_at": "...", "updated_at": "...",
    "effective_from": "...", "effective_until": "...",
    "source": "sharepoint", "language": "en", "hash": "...", "status": "active",
}
```
This metadata powers filtering, authorization, freshness, versioning, deletion,
debugging, auditing, and temporal retrieval — it is not incidental data attached to
the "real" embedding; in production systems, metadata is often what makes the
difference between a correct and incorrect answer, exactly as much as the vector
itself.

## 19. Chunk identity — and why it breaks when chunk boundaries change

Stable chunk identity: `document_id + version + chunk_index → POLICY_17:v7:chunk_03`.
**But chunk boundaries themselves can change** — version 1 might have 100 chunks,
version 2 (after a chunking strategy change) might have only 80. Chunk index alone is
no longer a stable identity across versions; you need `content hash + document
identity + version` together to track content lineage correctly when the chunking
itself has changed.

## 20. Lineage — the traceable chain from answer to source

`Answer → Claim → Chunk → Document → Source`. Worked example: `Answer: "Refunds are
allowed for 60 days"` traces to `Evidence: chunk_42` → `Document: policy_v7` →
`Source: HR policy repository, last updated 2026-07-30`. This directly extends Deep
Module 10 §20's provenance discussion, now formalized as **data lineage** — extremely
valuable for both trust (users/auditors can verify an answer) and debugging (engineers
can trace exactly where a wrong answer's evidence came from).

## 21. Knowledge graph synchronization — updates are harder for graphs

If you're using Graph RAG (Deep Module 13), updates become more complex. A document
saying *"Alice founded Startup X"* creates the edge `Alice --founded--> Startup X`. If
the document is later corrected to *"Bob founded Startup X,"* **you must update the
graph edge, not just the source text** — otherwise the graph silently contains stale
knowledge even after the underlying document has been corrected, and future graph
traversals will confidently return the wrong founder.

## 22. Derived knowledge and dependency-aware invalidation

Some knowledge is directly extracted (`Document → entity`); some is derived
(`Document A + Document B → relationship`). **Derived knowledge is harder to update**
because changing one source document can invalidate multiple downstream facts that
were built on top of it — this is exactly like dependency management in data systems
(think: a spreadsheet formula that references another cell). Model it as a dependency
graph: `Document A → Entity extraction → Relationship R1 → Graph → Derived fact F1`.
If A changes, `R1 may be invalid → F1 may be invalid` — the invalidation needs to
propagate through the dependency chain, not stop at the immediately-derived fact.

## 23. Re-embedding strategies — three approaches, each with real tradeoffs

**Full re-index** — re-embed everything with the new model. Simple, but expensive at
scale.

**Incremental migration** — old documents keep old embeddings, new/changed documents
get new embeddings. Cheaper, but **creates a compatibility problem**: as Deep Module
2 §22 established, vectors from different embedding models live in incompatible
spaces — mixing them in one index means similarity comparisons across the old/new
boundary are meaningless.

**Dual indexing** — run `Index A (model v1)` and `Index B (model v2)` in parallel
temporarily, evaluate the same queries against both, compare results, then switch.
Safer than either extreme, at the cost of running two indexes simultaneously for a
transition period.

## 24. Embedding model migration, done safely

Don't blindly replace `v1` with `v2` in production. Instead: `v1 index + v2 shadow
index → Evaluate same queries → Compare → Switch` — directly reusing §16's shadow
indexing pattern, specifically applied to the highest-risk kind of migration (a change
that invalidates your entire existing index).

## 25. Chunking changes are also migrations — a commonly missed point

A common misconception: *"only embedding changes require re-indexing."* **Wrong.**
Changing chunk size, overlap, parser, metadata extraction, or document cleaning logic
can *also* require re-indexing. **Your index is a derived artifact of the entire
ingestion pipeline, not merely the embedding model** — this directly extends §5's
materialized-view analogy: any change to any stage that produces the materialized
view can invalidate it, not just the final embedding step.

## 26. Pipeline versioning and reproducibility

Store `parser_version, chunker_version, embedding_model_version,
metadata_schema_version, index_version` per document:
```
document: POLICY_17
pipeline: v4, parser: v2, chunker: v3
embedding: text-embedding-vX
index: 2026-08-01
```
**Why this matters:** if someone asks *"Why did the system answer 30 days last
Tuesday?"*, you should be able to reconstruct the exact query, user permissions,
retrieved documents, document versions, embedding version, prompt version, and model
version that produced that specific answer. **This is reproducibility** — without it,
debugging production RAG (Module 16) becomes extremely difficult, because you can't
be sure the environment that produced a bad answer is the same environment you're
now investigating.

**Prompts and models need versioning too.** A production RAG answer depends on
retrieval + context + prompt + model together. If the prompt changes `v12 → v13`,
answer behavior can change even with identical retrieved context — prompts should be
versioned like code, and a production trace should record `model_id, model_version,
temperature, max_tokens, system_prompt_version` wherever they're relevant to
reproducing a specific answer.

## 27. The complete knowledge lineage chain

```
Source → Source Version → Document → Document Version → Parser Version →
Chunk → Chunk Version → Embedding Model → Index Version → Retrieval →
Prompt Version → LLM Version → Answer
```
This is an extremely powerful mental model to hold onto: **every single link in this
chain is a place where "why did we get this answer?" can be definitively answered**,
turning a mysterious production incident into a traceable, reproducible investigation.

---

## Practical Lab 18 — Building an Idempotent, Versioned Ingestion Pipeline
**MODEL:** none required for this lab — pure data-architecture engineering

### 18.1 — `src/versioned_store.py` (new file)

```python
# FILE: src/versioned_store.py
# STATUS: new file. Extends the idempotency mechanism from Module 4's
# extraction_pipeline.py (content_hash, should_reprocess) with explicit VERSIONING —
# Module 4 could tell you "has this content changed at all," this file adds "which
# numbered version is this, and when is it valid."
```
```python
import hashlib
from dataclasses import dataclass, field

@dataclass
class VersionedDocument:
    document_id: str          # stable logical identity, e.g. "HR_REFUND_POLICY"
    version: int
    content: str
    effective_from: str
    effective_until: str | None = None
    status: str = "active"
    content_hash: str = field(init=False)

    def __post_init__(self):
        self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()

def should_reprocess(new_doc: VersionedDocument, existing_hashes: dict) -> bool:
    return existing_hashes.get(new_doc.document_id) != new_doc.content_hash

def filter_valid_at(documents: list[VersionedDocument], as_of_date: str):
    """Temporal retrieval filter (§8) — the exact validity-window logic."""
    return [d for d in documents
            if d.effective_from <= as_of_date
            and (d.effective_until is None or d.effective_until >= as_of_date)]
```
Test it with your own version of §8's Policy 17 example (Version 3 valid 2025, Version
4 valid 2026) and confirm querying "as of 2025-06-01" returns Version 3, while
querying "as of 2026-06-01" returns Version 4 — reproducing §6's stale-knowledge bug
being correctly *prevented* by this filter.

### 18.2 — `src/tombstones.py` (new file)

```python
# FILE: src/tombstones.py
# STATUS: new file
```
```python
class TombstoneIndex:
    def __init__(self):
        self.tombstoned_ids = set()

    def mark_deleted(self, document_id: str):
        self.tombstoned_ids.add(document_id)

    def filter_active(self, results: list) -> list:
        return [r for r in results if r["metadata"]["document_id"] not in self.tombstoned_ids]
```
**Wire this into `src/hybrid_retriever.py`** — add a `self.tombstones =
TombstoneIndex()` to `HybridRetriever.__init__`, and call
`self.tombstones.filter_active(...)` as the very last step of `retrieve()`, after
reranking. Confirm a tombstoned document is immediately excluded from retrieval
results even before any "physical" cleanup step runs — this is the consistency
guarantee tombstones provide, and it needs to sit in the retrieval path itself, not
as a separate offline check.

### 18.3 — `src/index_registry.py` (new file)

```python
# FILE: src/index_registry.py
# STATUS: new file
```
```python
class IndexRegistry:
    def __init__(self):
        self.indexes = {}
        self.active_alias = None

    def build(self, version_name: str, chunks, embeddings):
        from vector_store import SimpleVectorStore   # Module 1
        self.indexes[version_name] = SimpleVectorStore(embeddings, chunks)

    def validate_and_switch(self, version_name: str, validation_fn):
        if validation_fn(self.indexes[version_name]):
            self.active_alias = version_name
            return True
        return False

    def rollback(self, previous_version: str):
        self.active_alias = previous_version
```
Build two versions of your Module 14 capstone's index (e.g. before/after a chunking
strategy change) and register both under different `version_name`s. Validate the new
one against your gold evaluation set from `src/run_regression_suite.py` (Module 15)
using `validation_fn`, and only switch `active_alias` if it passes — then simulate a
rollback by calling `rollback()` and confirming queries immediately go back to
serving from the old index.

### 18.4 — `src/provenance_lite.py` (new file — a lightweight preview of Module 24's full system)

```python
# FILE: src/provenance_lite.py
# STATUS: new file. A deliberately minimal version of what becomes
# src/provenance.py in Module 24 — introduced here because lineage-tracing needs
# SOMETHING to query even before the full governance module exists.
```
```python
def trace_lineage(answer_record: dict) -> dict:
    citation = answer_record["citations"][0]
    return {
        "answer": answer_record["answer"],
        "citation": citation,
        "chunk_id": citation["chunk_id"],
        "document_id": citation["document_id"],
        "document_version": citation["document_version"],
        "source": citation["source"],
        "last_updated": citation["updated_at"],
    }
```

**18.5. Pipeline version stamping (§26).** Edit `src/ingest.py` (Module 4) to add
`pipeline_version = {"parser": "v2", "chunker": "v3", "embedding_model":
"all-MiniLM-L6-v2"}` to every chunk's metadata at ingestion time, and confirm you
can answer "which pipeline version produced this specific chunk?" for any chunk in
your index — this is the reproducibility test.

**18.6. End-to-end reproducibility test.** Pick a specific answer your Module 14
capstone system produced (using `src/trace.py` from Module 16 to capture it), and
confirm you can reconstruct — purely from stored metadata and the trace, without
re-running anything — the exact document version, chunk, embedding model, and
pipeline version that produced it, using `trace_lineage()` above.

---

## Checkpoint
- [ ] Can explain why the vector database should not be the source of truth, using the materialized-view analogy
- [ ] Can distinguish freshness from recency with a worked example (an old-but-valid document)
- [ ] Can implement temporal retrieval filtering by effective_from/effective_until
- [ ] Understands why content hashing avoids unnecessary reprocessing and cost at scale
- [ ] Can explain tombstones and why they solve a distributed-consistency problem that immediate deletion doesn't
- [ ] Can explain why chunking changes require re-indexing, not just embedding model changes
- [ ] Has a working blue/green index publishing simulation with validation-gated switching
- [ ] Can trace a specific answer back through the full knowledge lineage chain to its exact source version

## Common mistakes
- Treating the vector index as authoritative instead of as a derived, re-buildable view of a real source of truth
- Confusing "old document" with "invalid document" — freshness requirements depend on the query, not just document age
- Re-embedding an entire corpus on every ingestion run instead of using content hashing to detect real changes
- Deleting documents from only one system (e.g. the vector DB) and forgetting cache, graph, and keyword index copies
- Changing chunking strategy or parser logic without treating it as a migration requiring re-indexing
- Being unable to reconstruct which document version, embedding model, and prompt version produced a specific past answer
