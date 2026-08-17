# Module 20 — RAG Reliability Engineering & Fault-Tolerant Architecture
*(Source: L36. A new dimension: not "is RAG accurate/fast/scalable?" but "what
happens when parts of the system fail?" A production RAG system isn't reliable
because every component works perfectly — it's reliable because it keeps providing
useful, safe behavior even when components fail.)*

## 1. The core mental model shift

A naive RAG system assumes every dependency will always be available:
`User → API → Retriever → Vector DB → Reranker → LLM → Answer`. Production systems
cannot make that assumption. Instead:
```
                         ┌── Vector DB ───────┐
                         │                    │
User → API → Retrieval ──┼── BM25 ───────────┤
                         │                    │
                         └── Cache ───────────┘
                                  ↓
                              Reranker
                                  ↓
                           ┌──────┴──────┐
                           ↓             ↓
                        Primary       Fallback
                         LLM            LLM
                           ↓             ↓
                           └──────┬──────┘
                                  ↓
                            Verification
                                  ↓
                         Safe Response Policy
```
**Now failure is expected**, not exceptional — every stage has a planned response to
its own unavailability.

## 2. Reliability vs. availability — precisely distinguished

**Availability** asks *"is the system accessible?"* (`99.9% availability ≈ 0.1%
downtime`). **Reliability** asks *"does the system continue behaving correctly over
time, including during failures?"* **A system can be available but unreliable**:
`HTTP 200 → "I don't know"` even though the correct answer could have been retrieved —
the server responded, but the *behavior* was wrong. This distinction matters because
teams often monitor only availability and miss reliability failures entirely.

## 3. RAG reliability is multi-dimensional

```
Reliability
├── Availability
├── Correctness
├── Retrieval quality
├── Freshness
├── Safety
├── Latency
├── Consistency
├── Durability
└── Recoverability
```
**Reliability is not simply uptime** — a RAG system that's always up but frequently
serves stale, low-quality, or unsafe answers is unreliable regardless of its uptime
percentage.

## 4. Failure domains

A failure domain is a group of components that can fail together. If `Region A`
contains API, Vector DB, BM25, LLM gateway, and Cache all in one place, a regional
outage takes everything down at once — a large failure domain. A better architecture
distributes components: `Global Router → [Region A: API/DB/LLM, Region B:
API/DB/LLM]` — now a regional failure can be handled by routing around it rather than
losing service entirely.

## 5. Graceful degradation — the central concept of this module

**Graceful degradation** means: when an ideal capability is unavailable, provide the
best safe *reduced* capability rather than failing outright.
```
Normal mode:   Hybrid Retrieval → Cross Encoder → Large LLM → Verification
Degraded mode: BM25 → No reranking → Smaller LLM → Basic confidence checks
Emergency mode: Cached answer OR safe refusal
```
**We don't necessarily return an error — we change the quality/feature level.** This
is directly connected to Module 19 §18's load-shedding discussion, now generalized
from "under heavy load" to "under any dependency failure."

## 6. Worked failure scenarios, one component at a time

**Vector database down.** Normal: `Query → Embedding → Vector DB → Candidates`.
Fallback: `Query → BM25 → Candidates`. Better still: run both in parallel always
(`Vector DB + BM25 → Merge → Rerank`), so BM25 is already warmed up and ready the
moment the vector DB fails, rather than being a cold fallback path activated only on
failure. **This is one reason hybrid retrieval isn't only about relevance quality —
it's also a reliability mechanism.**

**Retrieval fallback chain**: `Primary: Vector + BM25 → Fallback: BM25 → Fallback:
cached retrieval → Fallback: static curated knowledge → Fallback: safe response`.
**Critical warning: fallbacks must not silently reduce factual correctness.** If cached
data is six months old, serving it may be *worse* than saying *"I couldn't retrieve
current information."* **Reliability and correctness must be designed together** — a
fallback that quietly returns wrong information is more dangerous than an honest
failure.

**Reranker overloaded.** As reranker latency climbs (`50ms → 200ms → 500ms → 2s →
timeout`), a bad system fails the whole request. A resilient system: `Reranker timeout
→ Circuit breaker → Use retrieval ranking directly (skip reranking) → Continue`.

**LLM timeout.** `Primary LLM → timeout → Fallback LLM → Answer`, via a gateway that
handles timeout, provider failure, rate limits, overload, model availability, token
budget, and cost policy uniformly. **But fallback is not always safe**: a smaller
fallback model may hallucinate more than the primary. So: `Failure → Fallback model →
Verification → Safe response`; if verification fails too, `Low confidence → Refuse /
qualify` — directly reusing Deep Module 11's verification architecture as the safety
net for a degraded-mode answer, not just a normal-mode one.

## 7. Fail-open vs. fail-closed — one of the most important reliability decisions

**Fail-open**: when a dependency fails, continue anyway. Appropriate for non-safety-
-critical dependencies — e.g. `Analytics service DOWN → still answer the user`.

**Fail-closed**: when a dependency fails, stop the operation. Appropriate for
safety-critical dependencies — e.g. `Authorization service DOWN → deny access`
(directly extending Module 17's authorization-is-a-hard-gate principle: when you
can't verify authorization, the safe default is to deny, never to proceed).

**For RAG specifically, this decision depends on risk**: `Verification service DOWN`
for low-risk internal knowledge might mean "answer with reduced confidence"; for
high-risk domains (medical, legal, financial) it should mean "do not answer
definitively." **The right choice is risk-dependent, not universal** — this directly
extends Module 17 §26's risk-based security posture to reliability policy.

## 8. The reliability policy matrix — make it explicit, not per-engineer

| Component | Failure | Policy |
|---|---|---|
| Vector DB | unavailable | BM25 fallback |
| BM25 | unavailable | vector retrieval |
| Reranker | timeout | skip reranking |
| Embedding service | unavailable | lexical retrieval |
| Primary LLM | unavailable | secondary LLM |
| Verification | unavailable | lower trust / refuse |
| Cache | unavailable | bypass |
| Analytics | unavailable | fail-open |
| Authorization | unavailable | fail-closed |

**This policy should be explicit and documented — don't let every engineer
independently decide what happens during a given failure.** Inconsistent per-engineer
decisions are exactly how a system ends up with silent correctness regressions during
partial outages.

## 9. Circuit breakers

Without protection: `Request 1 → DB → timeout, Request 2 → DB → timeout, ... Request
10,000 → DB → timeout` — you amplify the failure by continuing to hammer an already-
failing dependency. A **circuit breaker** changes this behavior with three states:

**CLOSED** — everything normal, requests flow through, failures are monitored.

**OPEN** — the dependency appears unhealthy; requests go straight to fallback without
even attempting the failing dependency, giving it room to recover instead of
compounding load on it.

**HALF-OPEN** — after a recovery interval, send a small amount of test traffic. If it
succeeds, transition back to CLOSED; if it fails, return to OPEN.

**Why this matters concretely**: with 1,000 concurrent RAG requests and vector DB
latency suddenly spiking, unprotected behavior cascades: `1,000 slow DB calls →
threads waiting → API saturation → timeouts → retries → even more traffic → system
collapse`. **This is a cascading failure**, and circuit breakers exist specifically to
stop it before it compounds.

## 10. Bulkheads — isolating failure domains within a single system

Named after ship compartments that prevent one flooded section from sinking the whole
ship. `API → [Retrieval pool, LLM pool, Analytics pool]` as *separate* resource pools
— if the analytics pool becomes overloaded and exhausted, the LLM pool remains
healthy and continues serving. Without bulkheads (a shared resource pool), analytics
overload can starve everything, including the actually-critical LLM path. **Never
allow one dependency to consume all system resources** — interactive traffic and
background ingestion should not share connection pools, worker pools, CPU, memory,
queues, or concurrency limits.

## 11. Retry storms and retry budgets

Retries seem helpful but can destroy a system. If DB capacity is 100 req/s and every
failing request retries twice, `100 original + 200 retries = 300 req/s` hitting an
already-struggling database — **the DB becomes even more overloaded specifically
because of the retries meant to help it recover.** This is a **retry storm.**

**Retry budgets** cap the amplification: e.g. "maximum retry amplification = 10%" so
only a controlled fraction of requests can consume retries at all. **Exponential
backoff with jitter** (`100ms → 200ms → 400ms → 800ms`, plus randomization) prevents
thousands of requests from retrying in synchronized waves that re-create the exact
overload they were trying to recover from.

**Not everything should be retried.** Potentially retryable: timeouts, temporary
network errors, `503`, `429`. Usually not useful to retry: invalid requests,
authentication failures, malformed queries, permission denials — retrying these just
wastes resources reproducing the same guaranteed failure. And **some operations are
dangerous to retry if they aren't idempotent** (§12).

## 12. Idempotency — restated as a reliability requirement, not just a data-quality one

An operation is idempotent if repeating it produces the same intended result. `PUT
document/123` can be designed idempotent; `POST create-document` may create
duplicates if retried blindly. In ingestion: if a worker crashes *after* insertion but
*before* acknowledging success, the message may be redelivered — without idempotency,
`Document A` gets processed three times and creates three copies.

**Idempotent ingestion, via deterministic IDs**: `chunk_id = hash(document_id +
version + chunk_position)`, then `insert(chunk_id)` becomes `upsert(chunk_id)` — this
directly extends Module 18 §11's idempotency discussion, now framed as the specific
reliability mechanism that makes retries *safe* rather than dangerous.

**Exactly-once vs. at-least-once, precisely.** At-most-once (process 0 or 1 times) →
possible data loss. At-least-once (process 1+ times) → possible duplicates.
Exactly-once sounds ideal but is extremely difficult to achieve across real
distributed systems. **Production systems instead typically implement: at-least-once
delivery + idempotent processing = effectively-once behavior** — this combination is
the practical, achievable target, not true exactly-once semantics.

## 13. Stale data as a reliability problem, not just a freshness problem

RAG has a unique reliability issue: **the system may be fully operational while its
knowledge is stale.** If a source updates at 10:00 AM but the RAG index doesn't
refresh until 6:00 PM, for eight hours `System available = YES, System fresh = NO`.
**Freshness needs its own SLO**: e.g. "99% of source changes must become searchable
within 5 minutes." Reliability, properly understood, therefore includes availability +
latency + freshness + correctness together — this directly extends Module 18's
freshness discussion into formal reliability engineering.

## 14. Index corruption and rebuild capability

Vector indexes can become corrupted (storage corruption, bad deployment, incompatible
index version, incomplete rebuild, failed compaction, memory corruption, incorrect
ingestion, schema mismatch). **Never assume the index is indestructible** — you need
`Primary index → Replica → Snapshot → Rebuild capability`.

**The key insight, extending Module 18 §4's source-of-truth principle**: the vector
database should not be your only copy of knowledge. The authoritative source lives
elsewhere (`Raw documents → Canonical storage → Chunking → Embedding → Index`), so
`Index destroyed → Replay ingestion pipeline → Regenerate embeddings → Rebuild index`
is always possible — an index is a *rebuildable derived artifact*, never a
single-point-of-failure store of irreplaceable knowledge.

## 15. Checkpointing

If ingestion processes 10 million documents and crashes at 7.4 million, restarting
from 0 is terrible. **Checkpointing** (recording `document_id, version,
processing_stage, timestamp, embedding_version, index_version` periodically) lets
processing resume from 7,400,001 instead — essential for any long-running batch
ingestion job at real scale.

## 16. Disaster recovery — RTO, RPO, and recovery strategies

**RTO (Recovery Time Objective)** — how long can we tolerate being unavailable?
`RTO = 15 minutes` means service must recover within 15 minutes.

**RPO (Recovery Point Objective)** — how much data can we afford to lose? `RPO = 5
minutes` means at worst, roughly five minutes of updates may be lost.

`RTO = 10 min, RPO = 1 min` means: recover within 10 minutes, and lose at most
roughly 1 minute of data.

**Disaster recovery strategies, cheaper/slower to more expensive/faster:**
```
Backups → Cold standby → Warm standby → Hot standby → Active-active
```
Cold: nothing running, cheap, slow recovery. Warm: some infrastructure running,
faster. Hot: a replica continuously running, fast recovery. Active-active: both
regions serve traffic simultaneously — complex and expensive, but near-zero recovery
time since there's no "recovery" step at all, just a routing shift.

## 17. Split-brain — a dangerous distributed-systems failure specific to multi-region RAG

If Region A believes it's primary *and* Region B believes it's primary
simultaneously, both may accept writes independently, producing divergent state:
`Index A → version 104, Index B → version 107` with conflicting updates that can't be
cleanly merged. Preventing split-brain requires leader election, quorum, fencing,
consensus, or generation/version checks — standard distributed-systems techniques now
applied specifically to keeping a RAG index consistent across regions.

**Consistency during failover.** If primary index is at version 100 and replica is at
version 98, should you fail over immediately? Maybe — but users may then receive
older information. **Failover policy must weigh availability vs. freshness vs.
correctness explicitly** — there is no universal answer, only a deliberate tradeoff
made in advance of the incident, not improvised during it.

## 18. Safe degradation levels — a formalized version of §5

```
Level 0 — Full:      Hybrid retrieval + reranking + primary LLM + verification
Level 1 — Reduced:   Hybrid retrieval + reranking + fallback LLM
Level 2 — Degraded:  BM25 + fallback LLM
Level 3 — Emergency: Cached / curated information only
Level 4 — Safe failure: "I can't reliably answer this right now."
```
**This is far better than an undefined failure behavior** — every degradation level
is a designed, tested state, not an accident of whatever happens to survive when
components fail in combination.

## 19. The reliability state machine

```
             HEALTHY
                │
          dependency issue
                ↓
            DEGRADED
                │
        severe dependency issue
                ↓
            EMERGENCY
                │
        no safe evidence
                ↓
           SAFE FAILURE

Recovery: SAFE FAILURE → dependency recovered → EMERGENCY → DEGRADED → HEALTHY
```
Formalizing reliability as an explicit state machine (rather than an implicit,
ad-hoc set of if-statements scattered through the codebase) makes the system's
behavior during incidents predictable, testable, and debuggable.

## 20. SLI, SLO, and SLA — precisely distinguished

**SLI (Service Level Indicator)** — what you *measure*: p95 latency, retrieval
recall, answer success rate, freshness, availability.

**SLO (Service Level Objective)** — the *target* you want: `p95 RAG latency < 2
seconds`.

**SLA (Service Level Agreement)** — a *contractual* commitment, often with
consequences if breached: `99.9% availability`.

`SLI → measurement, SLO → engineering target, SLA → contractual promise`. These three
terms get conflated constantly in casual conversation, but they're genuinely
different tools serving different purposes — an SLI with no SLO is just a number
nobody's accountable to; an SLA without well-chosen underlying SLIs is a contractual
promise nobody can actually verify.

## 21. Error budgets

If `SLO = 99.9% availability`, that implicitly permits `0.1%` unavailability — this
is your **error budget**: a quantified, spendable allowance for imperfection. Teams
can use the error budget deliberately (e.g. to justify a riskier deployment or an
experimental feature) as long as they stay within it, and must slow down and focus on
reliability work when the budget is nearly exhausted. This reframes reliability from
"never fail" (impossible) to "fail within an agreed, monitored budget" (achievable and
measurable).

---

## Practical Lab 20 — Building Fault-Tolerant Retrieval with Circuit Breakers and Fallbacks
**MODEL:** `qwen2.5:7b` primary, `llama3.2:3b` as a genuine fallback model, not just a
plumbing-check model this time

### 20.1 — `src/circuit_breaker.py` (new file)

```python
# FILE: src/circuit_breaker.py
# STATUS: new file. A generic wrapper — nothing in this file knows about
# retrieval, LLMs, or RAG at all. That's deliberate: a circuit breaker is a
# general reliability primitive, reusable anywhere in the pipeline that calls an
# unreliable dependency, not something specific to vector search.
```
```python
import time

class CircuitBreaker:
    def __init__(self, failure_threshold=3, recovery_timeout=10):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.state = "CLOSED"
        self.opened_at = None

    def call(self, fn, fallback_fn, *args, **kwargs):
        if self.state == "OPEN":
            if time.time() - self.opened_at > self.recovery_timeout:
                self.state = "HALF_OPEN"
            else:
                return fallback_fn(*args, **kwargs)
        try:
            result = fn(*args, **kwargs)
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
            self.failure_count = 0
            return result
        except Exception:
            self.failure_count += 1
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                self.opened_at = time.time()
            return fallback_fn(*args, **kwargs)
```

### 20.2 — `src/hybrid_retriever.py` (edits the file — a protected retrieval path)

```python
# FILE: src/hybrid_retriever.py
# STATUS: edits the class from Modules 6-9/17 — add a circuit-breaker-protected
# entry point that falls back to keyword-only search
```
```python
from circuit_breaker import CircuitBreaker

class HybridRetriever:
    # ... existing methods unchanged ...

    def __init__(self, *args, **kwargs):
        # ... existing init ...
        self.vector_breaker = CircuitBreaker()

    def protected_retrieve(self, query, top_k=5):
        def vector_call(q):
            return self.vector_store.search(q, top_k=top_k)
        def bm25_fallback(q):
            return self.keyword_index.search(q, top_k=top_k)
        return self.vector_breaker.call(vector_call, bm25_fallback, query)
```
Test it by deliberately breaking your vector search function (raise an exception) and
confirming: (a) the first few calls attempt vector search and fail, (b) after
`failure_threshold` failures the breaker opens and falls straight to BM25 without
attempting vector search, (c) after `recovery_timeout`, it tests vector search again.

### 20.3 — `src/claim_verifier.py` (edits the file — a verified LLM fallback)

```python
# FILE: src/claim_verifier.py
# STATUS: edits the class from Module 11 — add a fallback-aware generation method
```
```python
class ClaimVerifier:
    # ... existing methods unchanged ...

    def generate_with_fallback(self, question, context_chunks, conflict_note=None,
                                 fallback_model="llama3.2:3b"):
        try:
            return self.grounded_answer(question, context_chunks, conflict_note), "primary"
        except Exception:
            fallback_verifier = ClaimVerifier(generation_model=fallback_model)
            result = fallback_verifier.grounded_answer(question, context_chunks, conflict_note)
            if not result["fully_grounded"]:
                return ({"answer": "I'm currently unable to reliably answer this. Please try again shortly.",
                          "fully_grounded": False, "claims": [], "caveats": ["fallback verification failed"]},
                        "safe_failure")
            return result, "fallback_verified"
```
**Why does a *fallback* model still get run through the full verification
pipeline?** Because §6's warning is specific and easy to forget under pressure: a
smaller fallback model may hallucinate *more* than the primary, not less — the
worst possible failure mode is your reliability mechanism silently trading "no
answer" for "a worse, unverified answer." Fallback and verification are two
independent safety nets; neither substitutes for the other.

### 20.4 — `src/resumable_ingest.py` (new file)

```python
# FILE: src/resumable_ingest.py
# STATUS: new file. Wraps src/ingest.py (Module 4) rather than replacing it —
# ingest_file() from Module 4 already does the per-document work correctly; this
# file adds checkpointing AROUND that existing loop.
```
```python
import json
import os

CHECKPOINT_FILE = "data/ingestion_checkpoint.json"

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        return json.load(open(CHECKPOINT_FILE))
    return {"last_processed_index": -1}

def save_checkpoint(index):
    json.dump({"last_processed_index": index}, open(CHECKPOINT_FILE, "w"))

def resumable_ingest(file_paths, ingest_file_fn, existing_hashes):
    checkpoint = load_checkpoint()
    start = checkpoint["last_processed_index"] + 1
    for i in range(start, len(file_paths)):
        ingest_file_fn(file_paths[i], existing_hashes)   # Module 4's function, unchanged
        save_checkpoint(i)
```
**Why `data/ingestion_checkpoint.json` and not somewhere in `src/`?** Because it's
runtime *state*, not code or configuration — the same reasoning that put
`vector_db/` and `embeddings/` in `.gitignore` back in Module 1: this file's
contents are meaningful only in the context of one specific ingestion run, and
committing it to version control alongside your actual code would be
category-confusion.

Test it by deliberately interrupting ingestion partway (e.g. `raise
KeyboardInterrupt` after N documents) and confirming a re-run resumes from the
checkpoint rather than reprocessing everything, and — since `ingest_file_fn` already
uses `should_reprocess()` and `collection.upsert()` from Module 4 — that
reprocessing the same document twice never creates duplicate chunks.

### 20.5 — `src/reliability_policy.py` (new file — the policy matrix, made executable)

```python
# FILE: src/reliability_policy.py
# STATUS: new file
```
```python
import os

RELIABILITY_POLICY = {
    "vector_db": "fallback:bm25",
    "reranker": "skip",
    "primary_llm": "fallback:llama3.2:3b",
    "verification": "fail_closed" if os.environ.get("RISK_LEVEL") == "high" else "reduced_confidence",
    "authorization": "fail_closed",
    "analytics": "fail_open",
}

def select_degradation_level(vector_db_healthy, reranker_healthy,
                               primary_llm_healthy, verification_healthy):
    if vector_db_healthy and reranker_healthy and primary_llm_healthy and verification_healthy:
        return 0   # Full
    if primary_llm_healthy and verification_healthy:
        return 1   # Reduced
    if verification_healthy:
        return 2   # Degraded
    return 4       # Safe failure — never answer definitively without verification
```

### 20.6 — `tests/test_circuit_breaker.py` (new file)

```python
# FILE: tests/test_circuit_breaker.py
# STATUS: new file
```
```python
import sys, time
sys.path.insert(0, "../src")
from circuit_breaker import CircuitBreaker

def test_opens_after_threshold_failures():
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=100)
    def always_fails(): raise RuntimeError("simulated failure")
    def fallback(): return "fallback result"

    breaker.call(always_fails, fallback)
    breaker.call(always_fails, fallback)
    assert breaker.state == "OPEN", "breaker should open after reaching the failure threshold"

def test_half_open_recovers_on_success():
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=0)
    breaker.call(lambda: (_ for _ in ()).throw(RuntimeError()), lambda: "fallback")
    assert breaker.state == "OPEN"
    time.sleep(0.01)
    breaker.call(lambda: "success", lambda: "fallback")
    assert breaker.state == "CLOSED", "a successful half-open call should close the breaker"

if __name__ == "__main__":
    test_opens_after_threshold_failures()
    test_half_open_recovers_on_success()
    print("All circuit breaker tests passed.")
```

**20.7. End-to-end chaos test.** Simulate each dependency failing one at a time
(vector DB, reranker, primary LLM, verification) by temporarily monkey-patching the
relevant method to raise an exception, and confirm your system: never crashes
outright, degrades to the correct level per `select_degradation_level()`, and —
critically — never silently returns an unverified answer as if it were fully
verified.

---

## Checkpoint
- [ ] Can distinguish reliability from availability with the "HTTP 200 → I don't know" example
- [ ] Can explain graceful degradation and design a 3-level degraded-mode plan for a real pipeline
- [ ] Can explain fail-open vs fail-closed and correctly classify at least 4 different dependencies
- [ ] Can implement a circuit breaker with all three states and explain why it prevents cascading failure
- [ ] Can explain bulkheads and why shared resource pools are dangerous
- [ ] Can explain why retries need budgets and backoff+jitter, with the retry-storm arithmetic
- [ ] Can distinguish RTO from RPO with a worked example
- [ ] Has a working circuit-breaker-protected retriever and a checkpointed, idempotent ingestion pipeline

## Common mistakes
- Treating "the server responded" as proof the system is working correctly
- Letting every engineer independently decide failure behavior instead of maintaining an explicit policy matrix
- Retrying failures without backoff/jitter/budget, creating a retry storm that worsens the original outage
- Falling back to a smaller/weaker model without re-verifying its output, silently degrading answer quality
- Treating the vector index as irreplaceable instead of as a rebuildable derived artifact of a real source of truth
- Failing open on a safety-critical dependency (like authorization) instead of failing closed
