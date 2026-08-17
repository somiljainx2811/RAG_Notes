# Module 25 — Reranking at Extreme Scale: Late Interaction, ColBERT-Style Scoring & Coverage-Aware Ranking
*(Source: L54. Module 7 built a single cross-encoder reranker; Module 10 taught
context assembly to dedup and diversify with MMR. This module goes back to the
reranking stage itself and asks several upgrades: can token-level scoring beat
both bi-encoders and cross-encoders on cost/quality trade-off, should
"relevant" even be the right objective — or is "covers every part of the
question" the thing that actually matters for RAG specifically — and what does
it take to run any of this reliably at production scale?)*

## 1. Why vector similarity alone isn't enough — the recap that motivates everything below

Module 3's bi-encoder retrieval gets you into the right neighborhood fast, but
similarity and relevance are not the same thing: a document can be
topically similar to a query without actually answering it, and the reverse
also happens — a document phrased very differently from the query can still
be exactly what's needed. The **information retrieval pipeline** exists to
correct for this in stages, not in one shot:
```
Stage 1: Candidate Generation (recall-oriented, cheap, approximate)
Stage 2: Filtering (metadata, permissions, dedup)
Stage 3: Reranking (precision-oriented, expensive, accurate)
```
Reranking as classification reframes the scoring problem cleanly: given
`(query, candidate)`, output a relevance score, conceptually anchored between
`0.0 → irrelevant` and `1.0 → highly relevant`. Three training objectives
exist for this: **pointwise** (score each candidate independently),
**pairwise** (learn which of two candidates should rank higher), and
**listwise** (optimize the ordering of an entire candidate set at once) —
listwise most directly targets what you actually care about (the final
ranking), but is the hardest to train; most production rerankers are pairwise
or pointwise for exactly that tractability reason.

## 2. Bi-encoder vs. cross-encoder — restated precisely

**Bi-encoder** (Module 3's embedder): query and document each collapse to one
vector, compared cheaply (dot product / cosine) at massive scale, but all
token-level nuance is lost in that collapse. **Cross-encoder** (Module 7's
reranker): query and document are concatenated and run jointly through a
transformer, capturing full cross-attention between every query and document
token — much more accurate, because the model can directly attend from each
query token to each document token rather than comparing two independently-
computed summaries, but too expensive to run over more than a few hundred
candidates. The computational problem is exactly this cross-attention cost:
it scales with `query_length × document_length` per pair, and there is no way
to pre-compute it offline the way bi-encoder document vectors can be
pre-computed and indexed once.

## 3. Late interaction — the middle ground

**Late interaction** sits between them, and ColBERT is the canonical example.
Instead of one vector per document, keep **one vector per token**:
```
Document → token embeddings → [d1, d2, d3, ...]
Query    → token embeddings → [q1, q2, q3, ...]
```
Then compare at the token level instead of collapsing first — retaining much
of the cross-encoder's precision at a fraction of its cost, because the
expensive joint-attention pass never has to run per query/document pair; the
document's token embeddings can be pre-computed and stored, and only the
lightweight MaxSim comparison happens at query time.

### MaxSim — the scoring mechanism
```
Score(Q, D) = Σ_{qi ∈ Q}  max_{dj ∈ D}  sim(qi, dj)
```
For each query token, find its single best-matching document token, then sum
those best-matches across all query tokens. This preserves far more
fine-grained information than a bi-encoder's single blended vector: for the
query *"How does PostgreSQL handle deadlock detection?"*, a bi-encoder's one
vector can blur `PostgreSQL`, `deadlock`, and `detection` together into one
averaged representation, while token-level MaxSim keeps each concept
independently matchable against the document's own token embeddings — useful
precisely when precise term-level interactions matter, not just topical
similarity.

```python
# FILE: src/late_interaction.py
# STATUS: new file (Module 25)

import numpy as np


class LateInteractionScorer:
    """Sits between reranker.py's cross-encoder (Module 7, used for the final
    small candidate set) and the bi-encoder embedder (Module 2, used for
    initial ANN retrieval) — a middle stage for the CANDIDATE_TOP_K range
    where a full cross-encoder pass would be too slow but bi-encoder
    similarity is too coarse."""

    def __init__(self, token_embedder):
        self.token_embedder = token_embedder   # produces per-token vectors, not a pooled one

    def score(self, query: str, document: str) -> float:
        q_tokens = self.token_embedder.embed_tokens(query)   # [n_q, dim]
        d_tokens = self.token_embedder.embed_tokens(document)  # [n_d, dim]
        if len(q_tokens) == 0 or len(d_tokens) == 0:
            return 0.0

        q_norm = q_tokens / np.linalg.norm(q_tokens, axis=1, keepdims=True)
        d_norm = d_tokens / np.linalg.norm(d_tokens, axis=1, keepdims=True)
        sims = q_norm @ d_norm.T                 # [n_q, n_d] pairwise cosine sims
        max_per_query_token = sims.max(axis=1)    # MaxSim: best doc token per query token
        return float(max_per_query_token.sum())

    def rank(self, query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, doc)) for i, doc in enumerate(documents)]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
```

```python
# FILE: src/test_late_interaction.py
# STATUS: new file (Module 25)

import numpy as np
from late_interaction import LateInteractionScorer


class MockTokenEmbedder:
    """Deterministic fake: assigns each distinct word a fixed random vector so
    identical words in query and document always score sim=1.0."""
    def __init__(self, dim=8, seed=0):
        self.dim = dim
        self._rng = np.random.default_rng(seed)
        self._vectors = {}

    def embed_tokens(self, text: str) -> np.ndarray:
        words = text.lower().split()
        vecs = []
        for w in words:
            if w not in self._vectors:
                self._vectors[w] = self._rng.normal(size=self.dim)
            vecs.append(self._vectors[w])
        return np.array(vecs) if vecs else np.zeros((0, self.dim))


def main():
    scorer = LateInteractionScorer(MockTokenEmbedder())

    exact_match = scorer.score("postgresql deadlock detection", "postgresql deadlock detection guide")
    unrelated = scorer.score("postgresql deadlock detection", "banana bread recipe instructions")
    assert exact_match > unrelated, "exact term overlap should score higher than no overlap"

    ranked = scorer.rank("deadlock detection", ["deadlock detection guide", "unrelated text"], top_k=2)
    assert ranked[0][0] == 0   # the relevant document should rank first

    print("Late interaction scorer test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_late_interaction.py
```

## 4. The three representations, on one quality/latency spectrum

```
Bi-encoder        Query → vector, Doc → vector          fastest, coarsest
Late interaction   Query → token vectors, Doc → token vectors   middle ground
Cross-encoder      Query+Doc → joint transformer         most expressive, most expensive
```
```
Relevance
    ▲
    │        ● Cross-Encoder
    │      ●  ColBERT / Late Interaction
    │    ●    Bi-Encoder
    └───────────────────► Speed
```
Not every application needs the strongest model at every stage — this is the
same funnel principle Module 7 already established (`Stage 1: candidate
generation → Stage 2: filtering → Stage 3: reranking`), now with a genuine
third option to place *inside* that funnel rather than choosing only between
"cheap bi-encoder" and "expensive cross-encoder" at the reranking stage.

## 5. Reranking candidate budget — a tunable, not a constant

If a cross-encoder reranker processes 100 docs / 20ms but ANN returns 10,000
candidates, reranking all of them is a latency non-starter — `rerank_k`
(already present in `config.py` as `RERANK_TOP_K` since Module 7) is a genuine
trade-off parameter, not an arbitrary default:
```
ANN K      Recall     Rerank Latency
50         0.91       5 ms
100        0.95       10 ms
300        0.98       30 ms
1000       0.99       100 ms
```
If the target is `Recall ≥ 0.97`, 300 is sufficient — going to 1000 buys 0.01
more recall at 3x the latency cost, a bad trade for most applications. **More
candidates isn't automatically better; it's a curve to sit on the right point
of, not a knob to maximize.**

### Dynamic candidate budget — query-dependent, extending Module 23's decision engine
```
easy query   → rerank 50
normal query → rerank 200
hard query   → rerank 500
```
*"What is our PTO policy?"* needs `ANN → 50 → rerank → 10`; *"Compare the 2023
and 2025 international leave policies and explain how eligibility changed for
contractors"* needs `ANN → 500 → hybrid retrieval → multi-stage reranking`.
This is exactly the `complexity` signal `decision_engine.py` (Module 23)
already computes for model-tier routing, reused here to size the reranking
budget — one classification driving two decisions, not two separate
classifiers.

## 6. Why "most relevant" is the wrong objective for RAG specifically

If the top 10 reranked results are ten near-identical chunks from the same
document, that's poor evidence even if every one of them is individually
highly relevant. RAG doesn't need the ten *most similar* passages — it needs
passages that, together, actually let the model answer the question. This is
Module 10's MMR insight (`MMR(d) = λ·Relevance(d) − (1−λ)·Redundancy(d)`)
applied one level earlier, at reranking time rather than only at
context-assembly time.

### Evidence coverage — the stronger objective
For a compound question like *"What caused the outage and what was the
remediation?"*, the required evidence has distinct parts: **what**, **why**,
**fix**. Ten chunks that all describe the *what* and none the *fix* are highly
relevant and badly incomplete. The reranking objective should therefore
target coverage, not just relevance:
```
Score(d) = Relevance(d) + CoverageGain(d) − Redundancy(d)
```
where `CoverageGain(d)` rewards a candidate for addressing a sub-question no
already-selected candidate has addressed yet — directly reusing the
sub-question structure Module 9's `evidence_aggregator.py` already computes
for decomposed queries, now feeding reranking rather than only feeding the
sufficiency check.

```python
# FILE: src/coverage_reranker.py
# STATUS: new file (Module 25)

class CoverageReranker:
    """Wraps LateInteractionScorer or reranker.py's cross-encoder (Module 7)
    scores with a coverage/redundancy adjustment. Consumes the sub-question
    list evidence_aggregator.py (Module 9) already produces for decomposed
    queries — this reranker doesn't invent coverage requirements, it enforces
    ones already identified upstream."""

    def __init__(self, base_scorer, near_duplicate_threshold: float = 0.92):
        self.base_scorer = base_scorer                       # e.g. LateInteractionScorer
        self.near_duplicate_threshold = near_duplicate_threshold  # matches Module 10's constant

    def rerank(self, query: str, sub_questions: list[str], candidates: list[str], top_k: int) -> list[int]:
        selected: list[int] = []
        selected_texts: list[str] = []
        covered = set()

        remaining = list(range(len(candidates)))
        while remaining and len(selected) < top_k:
            best_idx, best_score = None, float("-inf")

            for idx in remaining:
                relevance = self.base_scorer.score(query, candidates[idx])
                coverage_gain = self._coverage_gain(candidates[idx], sub_questions, covered)
                redundancy = self._max_similarity_to(candidates[idx], selected_texts)
                score = relevance + coverage_gain - redundancy
                if score > best_score:
                    best_idx, best_score = idx, score

            selected.append(best_idx)
            selected_texts.append(candidates[best_idx])
            covered |= self._addressed_sub_questions(candidates[best_idx], sub_questions)
            remaining.remove(best_idx)

        return selected

    def _coverage_gain(self, candidate: str, sub_questions: list[str], covered: set) -> float:
        newly_addressed = self._addressed_sub_questions(candidate, sub_questions) - covered
        return len(newly_addressed) * 0.15   # tunable weight, not derived — validate against eval_framework.py

    def _addressed_sub_questions(self, candidate: str, sub_questions: list[str]) -> set:
        # delegates to base_scorer for a cheap relevance check per sub-question
        return {sq for sq in sub_questions if self.base_scorer.score(sq, candidate) > 0.5}

    def _max_similarity_to(self, candidate: str, selected_texts: list[str]) -> float:
        if not selected_texts:
            return 0.0
        return max(self.base_scorer.score(candidate, other) for other in selected_texts)
```

```python
# FILE: src/test_coverage_reranker.py
# STATUS: new file (Module 25)

from coverage_reranker import CoverageReranker


class MockScorer:
    """Returns high similarity only for the (query, candidate) pairs wired up
    explicitly, so coverage behavior can be tested deterministically."""
    def __init__(self, table: dict[tuple[str, str], float]):
        self.table = table

    def score(self, a: str, b: str) -> float:
        return self.table.get((a, b), 0.05)


def main():
    query = "outage cause and fix"
    sub_qs = ["what caused the outage", "what was the fix"]
    candidates = ["root cause was a memory leak", "root cause was a memory leak (duplicate)", "the fix was a rollback"]

    table = {
        (query, candidates[0]): 0.8, (query, candidates[1]): 0.8, (query, candidates[2]): 0.6,
        (sub_qs[0], candidates[0]): 0.9, (sub_qs[0], candidates[1]): 0.9,
        (sub_qs[1], candidates[2]): 0.9,
        (candidates[0], candidates[1]): 0.95,   # near-duplicate of each other
    }
    reranker = CoverageReranker(MockScorer(table))
    selected = reranker.rerank(query, sub_qs, candidates, top_k=2)

    # Expect: candidate 0 first (covers "cause"), then candidate 2 (covers "fix"),
    # NOT candidate 1, which is a near-duplicate of candidate 0 and adds no new coverage
    assert selected == [0, 2], f"expected [0, 2], got {selected}"
    print("Coverage reranker test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_coverage_reranker.py
```

## 7. Contradiction-, freshness-, authority-, and security-aware reranking — connecting back to Modules 17, 21, 22, and 24

A naive reranker treats "manager approval required" and "manager approval not
required" as two independently relevant documents and happily selects both.
`CoverageReranker` alone doesn't fix this — coverage rewards addressing a new
sub-question, not resolving disagreement. The fix is to run
`conflict_detector.py` (Module 21) over the candidate set *before* final
selection: when two top candidates structurally conflict, the reranker should
prefer the pair that includes the higher-trust source (Module 21's
`TrustRegistry`) or route to the verification escalation Module 21 already
defined, rather than silently pack both into context and let the LLM guess.

The same "one more term in the same score function" pattern extends to three
more signals this course has already built:
- **Freshness-aware**: `TemporalRouter.freshness_weight()` (Module 22) should
  modulate the relevance term whenever query intent is `CURRENT`.
- **Authority-aware**: a document's governance-configured authority tier
  (Module 24's `GovernanceRecord`) should be able to outrank a higher raw
  similarity score from a lower-authority source — exactly the `D17 vs D22`
  worked example Module 24 §12 walks through.
- **Security-aware**: reranking must never surface a candidate the requesting
  user isn't authorized for, regardless of score — this is Module 17's
  authorization-before-retrieval boundary, restated as a hard filter applied
  *before* scoring, not a penalty applied after.

None of these are separate reranking passes — they're additional terms folded
into the same `Score(d)` this module already generalized to include coverage
and redundancy, exactly like the trust-aware retrieval principle Module 21 §5
established: pipeline stages, not one sprawling formula, but each stage's
formula can and should grow as new signals become available.

## 8. Chunk aggregation — from chunk scores to document-level relevance

Reranking operates on chunks, but sometimes the question is really about a
whole document. If `Chunk A → 0.92`, `Chunk B → 0.90`, `Chunk C → 0.89` all
belong to `Document X`, the system can reasonably infer Document X itself is
highly relevant — but the aggregation function matters:
`Score(Document) = max(score(chunk_i))` rewards a single very strong chunk
(good when one passage fully answers the question); `Score(Document) =
Σ_top-m score(chunk_i)` rewards documents with multiple relevant chunks (good
when the answer is spread across the document). Choosing the wrong one for the
task silently biases which documents "win" — max-aggregation systematically
favors documents with one great passage over documents with several good ones,
which is exactly backwards for compound, coverage-sensitive questions.

**Long-document reranking** runs into cross-encoders' context limits
directly — a cross-encoder can't jointly attend over a 50-page document and a
query in one pass, which is precisely why chunking (Module 5) has to happen
before reranking, not after, and why chunk-to-document aggregation is a
necessary step rather than an optional nicety.

## 9. Production reliability: caching, versioning, and batching

**Reranker caching** needs a cache key that captures everything the score
actually depends on: `hash(query, document_id, document_version,
reranker_version)`. If the document changes, `document_version` must change
too, or the cache silently serves a score computed against stale content —
directly extending `knowledge_cache.py`'s dependency-tagged invalidation
(Module 22) to the reranking stage specifically.

**Reranker versioning** matters for the same reason model versioning matters
in Module 24's reproducibility tuple: when `reranker-v1` becomes
`reranker-v2`, old scores may no longer be comparable to new ones at all.
`model_version` must be part of the cache key — otherwise stale rankings
computed under the old model can silently survive a model upgrade, producing
results that look plausible but were never actually scored by the model
currently in production.

**Distillation for production** trades a small, measured quality loss for a
large latency win: if a large teacher cross-encoder takes 50ms and a smaller
distilled student takes 5ms while retaining most of the teacher's ranking
quality, that's often a bigger production improvement than simply buying more
hardware — the same insight Module 19 applied to model tiering generally, now
specific to the reranking stage.

## 10. Error propagation and recall allocation across the whole funnel

Quality can degrade across every stage of the pipeline independently:
```
ANN recall = 95%  →  Filtering retains 98%  →  Reranker retains 97%
```
Compounded, these losses mean **every stage must preserve sufficient recall
for the next stage** — aggressive filtering at any one point can accidentally
destroy the entire pipeline's effective recall even if every individual
stage looks reasonable in isolation. If the final target is `Recall = 0.95`,
you may need `ANN recall = 0.99`, because later stages introduce additional
loss on top of whatever the first stage already lost — the same reliability-
budgeting logic Module 20 applied to distributed system failure modes, now
applied to recall instead of uptime.

### The funnel must be wide enough
If `ANN → Top 10` and the truly relevant document ranks #11, it's gone before
reranking ever gets a chance to recover it. If `ANN → Top 500`, reranking has
real room to recover it. **Candidate generation should prioritize recall;
reranking should recover precision** — conflating these two responsibilities
(e.g. trying to make the cheap ANN stage itself highly precise) usually
makes both stages worse at their actual job.

## 11. The deep insight — information bottlenecks, and the production checklist

The full architecture, seen end to end, is a sequence of information
bottlenecks:
```
Huge Corpus → Approximate Search → Candidate Set → Ranking → Evidence Selection → Compressed Context → LLM
```
Every bottleneck throws information away — that's not a flaw, it's the point
of having stages at all. **The central design principle of multi-stage
retrieval is that every reduction stage must discard the least valuable
information first**, which is exactly why recall-oriented cheap stages come
before precision-oriented expensive ones, never the reverse.

A serious reranking system should be able to answer every item on this
checklist:
```
□ What is our ANN recall?
□ How many candidates do we rerank?
□ Which reranker (cross-encoder, late interaction, or a cascade of both)?
□ What is P95/P99 latency?
□ Are we batching?
□ Can we distill the model?
□ Do we use hard negatives in training?
□ Do we account for freshness?
□ Do we account for authority?
□ Do we remove redundancy?
□ Do we optimize evidence coverage?
□ Do we detect contradictions?
□ Are caches versioned?
□ What happens when the reranker fails?
□ What is our fallback?
□ What is cost/query?
```
Most of these map directly onto a module already built in this course — this
checklist is, in effect, a review of whether Modules 6, 7, 9, 17, 19, 20, 21,
22, and 24 have actually been wired together at the reranking stage, or only
built in isolation.

## 12. What this module changes about the pipeline

`hybrid_retriever.py` (Module 6) still does candidate generation;
`reranker.py`'s cross-encoder (Module 7) is still available for the final,
smallest candidate set where its cost is affordable. What Module 25 adds is a
**middle rung on the quality/latency ladder** (late interaction, for the
mid-size candidate range a pure cross-encoder can't afford), a **different
objective function** (coverage- and conflict-aware, not pure relevance) for
compound questions where the single most relevant passage per query is
provably the wrong thing to optimize for, and the **production discipline**
(caching, versioning, chunk aggregation, recall budgeting) that keeps either
of those working reliably at scale. None of it replaces what came before —
they're additional tools the decision engine (Module 23) can select based on
query complexity, exactly like model tier and retrieval strategy already are.
