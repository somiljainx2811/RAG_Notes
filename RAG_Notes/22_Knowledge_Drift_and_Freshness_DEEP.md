# Module 22 — RAG Data & Knowledge Drift, Freshness Engineering & Continuous Adaptation
*(Source: L40. Module 21 assumed evidence could conflict at a single point in
time. This module asks a different question: what happens to a RAG system that
was correct on the day it was built, as the world keeps changing under it? A
retrieval system doesn't need a bug to become wrong — it only needs time to pass.)*

## 1. Drift is a family of related but distinct problems

```
                    DRIFT
                      │
       ┌──────────────┼──────────────┐
       ↓              ↓              ↓
   Data Drift     Query Drift    Concept Drift
       │              │              │
       ↓              ↓              ↓
   Documents       Users ask      Meaning/
    change          different      reality
                     things         changes
```
Plus, specifically for RAG: **knowledge drift, embedding drift, model drift,
retrieval drift, evaluation drift.** These are related but not identical, and
conflating them leads to the wrong fix — re-embedding won't help query drift,
and retraining a reranker won't help stale knowledge.

- **Data drift**: the corpus's own distribution shifts (Product A 80%→20% of
  the corpus over six months). Retrieval still technically works, but its
  implicit assumptions (chunk size tuned for old document shapes, term
  frequencies BM25's IDF weights were computed against) may no longer be
  optimal.
- **Query drift**: users themselves change what they ask. Historical traffic
  "how do I reset my password?" gives way to "how do I enable passkeys?" — a
  system tuned for the old query distribution degrades on the new one even
  though nothing in the corpus changed.
- **Concept drift**: the relationship between question and correct answer
  changes — "does Plan A support feature X?" had answer "yes" in 2024 and "no"
  in 2026. **Same query + different time = different correct answer.** This is
  the most dangerous drift type for enterprise RAG because nothing *looks*
  broken; the system just confidently returns last year's truth.
- **Knowledge drift** (this module's main focus): specifically about the
  corpus representing outdated facts. Old policy "refund = 30 days" and new
  policy "refund = 14 days" both remain searchable → the retriever surfaces
  the old one → wrong answer. **This is not a model problem — it's a
  knowledge lifecycle problem**, which is why the fix lives in
  `bitemporal_store.py` and `knowledge_cache.py`, not in the LLM or the
  embedder.

## 2. Freshness lag and freshness SLAs

If a source document updates at 10:00 AM but the indexing pipeline processes it
at 10:20 AM, the system is stale for that twenty-minute window:
`FreshnessLag = IndexedTime − SourceUpdateTime`. Turning this into an
engineering requirement rather than a vague promise means defining an SLA per
document class: critical policies `< 5 min`, normal documentation `< 1 hour`,
historical documents `< 24 hours`, expressed as `P95(FreshnessLag) < 5min` —
measurable, alertable, and far more useful than "our index updates
frequently."

Freshness is not binary. A rough default staleness curve (`0–5min → very
fresh`, `5–60min → fresh`, `1–24h → acceptable`, `1–7d → potentially stale`,
`>7d → stale`) is only ever a starting point — **freshness requirements are
domain- and query-dependent**: a two-year-old legal document may be useless, a
ten-year-old historical document may be exactly right.

## 3. Time becomes part of the retrieval score

Traditional retrieval scores `Score(q, d)`. Temporal retrieval scores
`Score(q, d, t)`, where `t` is the time relevant to the query — letting
retrieval weigh semantic relevance alongside validity interval, publication
date, and update date, rather than treating time as metadata to filter on
after the fact.

### Valid time vs. system time — the core database concept this module borrows

**Valid time**: when the information is true in the real world. **System
time**: when your system learned about it. If a policy became effective
January 1 but the index didn't ingest it until January 5, valid time is Jan 1
and system time is Jan 5 — and a mature RAG system needs both, because *"what
did our system know on January 3?"* is a genuinely different question from
*"what policy was actually active on January 3?"* — critical in any regulated
environment where you may be asked to reconstruct exactly what the system told
a user on a given date.

```python
# FILE: src/bitemporal_store.py
# STATUS: new file (Module 22)

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class VersionedDocument:
    """Extends the plain-document model every prior module used with the two
    time axes that make historical and current-state queries both answerable
    from the same store, without ever overwriting a prior version."""
    document_id: str
    version: int
    content: str
    content_hash: str
    source: str
    valid_from: datetime
    valid_to: datetime | None = None      # None = still in effect
    indexed_at: datetime = field(default_factory=datetime.utcnow)  # system time
    superseded_at: datetime | None = None

    def is_valid_at(self, query_time: datetime) -> bool:
        """Valid-time check: was this version true in the real world at
        query_time? Independent of when the system learned about it."""
        if query_time < self.valid_from:
            return False
        if self.valid_to is not None and query_time >= self.valid_to:
            return False
        return True

    def was_known_at(self, system_time: datetime) -> bool:
        """System-time check: did OUR SYSTEM know about this version yet at
        system_time? This is the query a regulator asks: 'what could the
        system have told a user on this date?' — a materially different
        question from is_valid_at, and one a single-timestamp document model
        cannot answer at all."""
        return self.indexed_at <= system_time


class BitemporalStore:
    """Never overwrites — every update to a document_id appends a new
    VersionedDocument and marks the prior one superseded_at. This is the same
    'never silently mutate history' discipline Module 21 §8 applied to
    conflict detection, now applied to the documents themselves."""

    def __init__(self):
        self._versions: dict[str, list[VersionedDocument]] = {}

    def add_version(self, doc: VersionedDocument) -> None:
        history = self._versions.setdefault(doc.document_id, [])
        for prior in history:
            if prior.valid_to is None:
                prior.valid_to = doc.valid_from
                prior.superseded_at = doc.indexed_at
        history.append(doc)

    def current(self, document_id: str, at: datetime | None = None) -> VersionedDocument | None:
        at = at or datetime.utcnow()
        for v in self._versions.get(document_id, []):
            if v.is_valid_at(at):
                return v
        return None

    def as_of_system_time(self, document_id: str, system_time: datetime) -> VersionedDocument | None:
        """What would the system have returned as 'current' if you'd asked it
        at system_time, using only what it knew then? Reconstructs historical
        system behavior for audits — see Module 24's reproducibility tuple."""
        known = [v for v in self._versions.get(document_id, []) if v.was_known_at(system_time)]
        if not known:
            return None
        for v in known:
            if v.is_valid_at(system_time):
                return v
        return known[-1]
```

## 4. Temporal intent detection — freshness must be query-aware

Two documents equally relevant by similarity (0.91, age 2 years vs. 0.90, age
2 days) should not be ranked identically for a current-policy query — but
blindly rewarding newer documents is just as wrong, since a new document isn't
automatically more correct. The fix is the same lesson Module 21 taught about
trust weighting: **don't blend freshness into one global formula; classify the
query's temporal intent first, then apply the right strategy.**

```python
# FILE: src/temporal_router.py
# STATUS: new file (Module 22)

import re
from enum import Enum


class TemporalIntent(Enum):
    CURRENT = "current"                # "what is the current CEO?"
    HISTORICAL = "historical"          # "who was CEO in 2019?"
    TIME_SPECIFIC = "time_specific"    # "policy as of March 2025"
    TIME_INDEPENDENT = "time_independent"  # "what is photosynthesis?"


_HISTORICAL_MARKERS = re.compile(r"\b(in|during|as of|was)\s+\d{4}\b", re.I)
_CURRENT_MARKERS = re.compile(r"\b(current|now|today|latest|currently)\b", re.I)
_DATE_MARKER = re.compile(r"\b(as of|effective)\s+\w+\s+\d{4}\b", re.I)


class TemporalRouter:
    """Classifies a query's temporal intent BEFORE retrieval runs, so
    hybrid_retriever.py (Module 6) and context_assembler.py (Module 10) know
    which freshness strategy to apply — rather than applying one global decay
    curve to every query regardless of whether time is even relevant."""

    def classify(self, query: str) -> TemporalIntent:
        if _DATE_MARKER.search(query):
            return TemporalIntent.TIME_SPECIFIC
        if _HISTORICAL_MARKERS.search(query):
            return TemporalIntent.HISTORICAL
        if _CURRENT_MARKERS.search(query):
            return TemporalIntent.CURRENT
        return TemporalIntent.TIME_INDEPENDENT

    def freshness_weight(self, intent: TemporalIntent) -> float:
        # β in Score = α·Similarity + β·Freshness — only nonzero when time
        # actually matters to the question being asked
        return {
            TemporalIntent.CURRENT: 0.4,
            TemporalIntent.TIME_SPECIFIC: 0.0,   # exact validity filter instead, not decay
            TemporalIntent.HISTORICAL: 0.0,      # same — filter to the right interval
            TemporalIntent.TIME_INDEPENDENT: 0.0,
        }[intent]
```
For `TIME_SPECIFIC` and `HISTORICAL` intents, freshness isn't a ranking weight
at all — it's a hard filter via `BitemporalStore.current(doc_id,
at=parsed_date)`. Only `CURRENT` intent uses a soft decay term, optionally
`Freshness(d) = e^(−λ·age(d))`, with λ tuned per domain (large for
breaking-news corpora, ≈0 for historical-research corpora).

```python
# FILE: src/test_temporal_router.py
# STATUS: new file (Module 22)

from temporal_router import TemporalRouter, TemporalIntent


def main():
    router = TemporalRouter()
    cases = [
        ("Who is the current CEO?", TemporalIntent.CURRENT),
        ("Who was CEO in 2019?", TemporalIntent.HISTORICAL),
        ("What was the policy as of March 2025?", TemporalIntent.TIME_SPECIFIC),
        ("What is photosynthesis?", TemporalIntent.TIME_INDEPENDENT),
    ]
    for query, expected in cases:
        actual = router.classify(query)
        assert actual == expected, f"{query!r}: expected {expected}, got {actual}"
    print("Temporal router test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_router.py
```

## 5. Content hashing and incremental indexing

If a source system re-sends a document every hour whether or not it changed,
re-indexing (re-chunking, re-embedding) unchanged content wastes exactly the
compute budget Module 19 spent an entire module getting under control. The fix
is trivial and load-bearing: hash content before deciding to re-index.
```python
new_hash = hashlib.sha256(document.content.encode()).hexdigest()
if new_hash == bitemporal_store.current(document.document_id).content_hash:
    skip_reindex()   # identical content — no version churn, no wasted embedding calls
```
This one check is what makes incremental indexing viable instead of forcing a
choice between "always full reindex" (safe but expensive) and "trust the
source's change flag" (cheap but occasionally wrong).

### Full reindex vs. incremental reindex — a production system needs both
Incremental reindexing is fast, cheap, and low-disruption; full reindexing is
simple, clean, and sometimes unavoidable. **Full reindexing becomes necessary**
when the embedding model changes, the chunking strategy changes, the metadata
schema changes, the index is corrupted, or tokenization/ranking architecture
changes substantially — in short, whenever the *shape* of the index itself
changes, not just its contents. Old embedding model → Index A, new embedding
model → Index B: **you generally cannot mix vectors from two embedding models
in one index and compare them meaningfully** — cosine similarity between
vectors from different embedding spaces is not a well-defined operation, even
if both are unit-normalized.

## 6. Migration patterns: dual index, blue-green, shadow indexing

**Dual index architecture**: build Index B (new model) from the same
documents while Index A (old model) keeps serving live traffic, then compare
the two and choose a winner before cutting over — nobody experiences downtime
or degraded quality during the migration itself.

**Blue-green indexing**, borrowed directly from blue-green deployment: *Blue*
is the current production index, *Green* is the new one, built and validated
independently. Traffic switches from Blue to Green only once Green is
validated; if something's wrong post-switch, traffic rolls back to Blue
immediately — Blue isn't torn down until Green has proven itself under real
load. This dramatically reduces index-migration risk compared to migrating
in-place.

**Shadow indexing** goes one step further: every user query is run against
*both* the production index and a shadow index, but users only ever see
production results — the shadow index's results are logged and compared
(recall, ranking, latency, coverage, freshness) silently, with zero user-facing
risk, before any traffic switch is even considered.
```
User Query
    │
    ├── Production Index → shown to user
    │
    └── Shadow Index → logged, compared, never shown
```

## 7. Change data capture and event-driven RAG

Instead of periodically asking "what changed?" via a cron job, **Change Data
Capture (CDC)** taps the source database's own change stream directly:
```
Database → CDC Stream (INSERT / UPDATE / DELETE) → RAG Ingestion Pipeline
```
This enables near-real-time synchronization rather than the freshness lag a
periodic poll always has. The full event-driven architecture:
```
Source System → Change Event → Message Bus → Ingestion Worker → Chunking → Embedding → Vector Index
```
Replacing "cron job every 24 hours" with "change → event → update" is the
single biggest lever for shrinking `FreshnessLag` from hours to seconds —
directly satisfying the `P95(FreshnessLag) < 5min` SLA class from §2 in a way
periodic polling structurally cannot.

## 8. The delete problem, tombstones, and ghost knowledge

Updates are easy to reason about — a new version simply supersedes the old
one. **Deletes are harder.** If Document X is removed from the source system
but the deletion event never reaches the RAG index, the source now says
`Document X ❌` while the vector DB still says `Document X ✓` — the system can
retrieve information that should no longer exist at all. This is **ghost
knowledge**, and it's a strictly worse failure than staleness: a stale document
is outdated but real; a ghost document shouldn't exist in any form.

The standard fix is a **tombstone**: `document_id = X, deleted = true,
deleted_at = timestamp`. This tells every downstream system "X was
intentionally deleted," letting retrieval filter it out immediately while the
physical row can be removed later once retention requirements are satisfied —
exactly the mechanism `tombstones.py` (Module 18) already implements at the
retrieval layer; this module supplies the CDC/event pipeline that populates it
promptly rather than on a delayed batch cycle.

### Exactly-once vs. at-least-once, and idempotent indexing
Streaming systems typically deliver events at-most-once, at-least-once, or
exactly-once. True exactly-once semantics are notoriously hard to guarantee in
a distributed system, so most production pipelines use **at-least-once
delivery plus idempotent processing** instead — simpler and safer than
chasing exactly-once. Concretely: if the same update event arrives three
times, the system should end up with one correct final document version, not
three duplicates. This requires stable identifiers (`document_id + version`)
and writes designed to be safely repeatable — re-applying the same event twice
should be a no-op, not a duplicate insert.

## 9. Embedding drift and re-embedding cost

Migrating from Embedding Model A to Embedding Model B leaves old documents
embedded under A and new documents embedded under B — and, as established in
§5, these cannot be meaningfully compared in one index. **Embedding drift** is
this specific failure mode: retrieval quality silently degrading not because
the corpus or queries changed, but because the vector space itself changed
underneath a mixed index. Full re-embedding of the entire corpus is the safe
fix, but it's expensive at scale; **partial re-embedding** (re-embedding only
the most-queried or highest-value documents first, migrating the long tail
opportunistically) is a reasonable middle ground when a full migration can't
happen atomically — but it is only ever a stopgap, and the dual-index /
blue-green pattern from §6 remains the safer long-term strategy for a
complete, clean migration.

## 10. Freshness-aware ranking, precisely

Suppose two documents are equally relevant: Doc A (similarity 0.91, age 2
years) vs. Doc B (similarity 0.90, age 2 days). For a current-policy query, B
may be much better — so ranking can incorporate freshness:
`Score = α·SemanticSimilarity + β·Freshness`. But per §4, `β` should be
`TemporalRouter.freshness_weight(intent)` — nonzero only when the query's
temporal intent actually calls for it, never a fixed global constant applied
uniformly regardless of what's being asked.

## 11. Stale caches and knowledge-aware invalidation

RAG systems commonly cache `Query → Cache → Answer`. But knowledge changes: a
cached answer of "refund = 30 days" becomes wrong the moment the new "refund =
14 days" policy takes effect, and **caching therefore has to be treated as
part of freshness engineering, not a separate optimization concern.**

A cache with a one-hour TTL can serve a stale — now actively wrong — answer for
up to 59 minutes 59 seconds after the source changed. **Event-driven
invalidation, tied to a knowledge dependency graph, is strictly stronger than
TTL alone when correctness matters more than cache hit rate:**
```
Document → Chunk → Embedding → Retrieval → Answer
```
When a document changes, walk forward through this graph — affected chunks →
affected index entries → potentially-affected cached answers — and invalidate
precisely those, rather than either flushing the whole cache or waiting out a
TTL.

```python
# FILE: src/knowledge_cache.py
# STATUS: new file (Module 22)

class KnowledgeCache:
    """Cache entries are tagged with the document_id/version they depend on,
    not just given a TTL. secure_cache.py (Module 19) already scopes cache
    keys by tenant for isolation — this layer adds a second, orthogonal
    invalidation dimension: knowledge dependency, on top of tenant scoping,
    not instead of it."""

    def __init__(self):
        self._entries: dict[str, dict] = {}          # cache_key -> {"answer":..., "depends_on": {doc_id: version}}
        self._dependents: dict[str, set[str]] = {}    # doc_id -> {cache_key, ...}

    def put(self, cache_key: str, answer: str, depends_on: dict[str, int]) -> None:
        self._entries[cache_key] = {"answer": answer, "depends_on": depends_on}
        for doc_id in depends_on:
            self._dependents.setdefault(doc_id, set()).add(cache_key)

    def get(self, cache_key: str) -> str | None:
        entry = self._entries.get(cache_key)
        return entry["answer"] if entry else None

    def invalidate_document(self, document_id: str, new_version: int) -> int:
        """Called when bitemporal_store.add_version() supersedes a prior
        version. Invalidates every cached answer that depended on the OLD
        version — not a blanket flush, so unrelated cached answers survive."""
        affected = self._dependents.pop(document_id, set())
        removed = 0
        for cache_key in affected:
            entry = self._entries.get(cache_key)
            if entry and entry["depends_on"].get(document_id) != new_version:
                del self._entries[cache_key]
                removed += 1
        return removed
```

```python
# FILE: src/test_knowledge_cache.py
# STATUS: new file (Module 22)

from knowledge_cache import KnowledgeCache


def main():
    cache = KnowledgeCache()
    cache.put("q:refund-policy", "Refunds take 30 days.", depends_on={"policy-doc": 4})
    cache.put("q:unrelated", "Office hours are 9-5.", depends_on={"hours-doc": 1})

    assert cache.get("q:refund-policy") == "Refunds take 30 days."

    removed = cache.invalidate_document("policy-doc", new_version=5)
    assert removed == 1
    assert cache.get("q:refund-policy") is None
    assert cache.get("q:unrelated") == "Office hours are 9-5."  # untouched

    print("Knowledge cache test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_knowledge_cache.py
```

## 12. Continuous evaluation — closing the loop back to Module 15

Detecting drift statistically (query distribution monitoring, embedding-space
distance between this week's and last month's retrieved-document centroid,
retrieval-drift as a drop in Recall@K against a fixed gold set over time,
model drift when the generator itself is upgraded and answer characteristics
shift) matters only if it feeds back into the regression suite
`eval_framework.py` and `run_regression_suite.py` (Module 15) already run
after every change — drift detection without a connected evaluation loop just
produces a dashboard nobody acts on. The practical wiring: `Production →
detect drift signal → flag affected document/query cluster → re-run
regression suite scoped to that cluster → alert if faithfulness/Recall@K has
degraded`, closing the same loop Module 16's tracing and Module 20's
reliability monitoring already established for *failures* — drift is simply a
slower-moving failure mode.

## 13. What changed, cumulatively

`temporal_router.py`, `bitemporal_store.py`, and `knowledge_cache.py` don't
replace anything from Modules 1–21 — `hybrid_retriever.py` still does the
actual candidate generation, `reranker.py` still reranks, `claim_verifier.py`
still verifies. What Module 22 adds is a **time axis threaded through the
pipeline that was implicitly assuming a single, permanently-current snapshot
of the world**, plus the migration and deletion-propagation discipline
(dual-index/blue-green/shadow indexing, tombstones, idempotent CDC ingestion)
that keeps that time axis trustworthy as the underlying models and infra
themselves change. Combined with Module 21's conflict handling, the system now
has real answers to two previously-unaskable questions: *"do these two pieces
of evidence actually disagree, or were they just true at different times?"*
and *"is what I'm about to tell this user still true right now?"*
