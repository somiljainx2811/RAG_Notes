# Module 23 — Enterprise RAG Architecture & Production System Design
*(Source: L50. Every module from 1–22 built one capability at a time —
retrieval, reranking, verification, conflict handling, freshness. This module
asks the assembly question: how do all of those pieces fit into one platform
that serves many tenants, many query types, and many risk levels, without
every query paying for every capability? The answer is a **decision engine**,
and this module builds it.)*

## 1. The complete online path, assembled from everything built so far

```
USERS
  │
  ▼
API Gateway  →  Identity & Security (Module 17)  →  Query Router
                                                         │
                          ┌──────────────────────────────┼──────────────────────────────┐
                          ▼                              ▼                              ▼
                        Cache                       Query Plan                       Agent
                    (Module 19/22)                 (Module 8/9)                    (multi-step)
                          │                              ▼                              │
                          │                        Retrieval                            │
                          │                    ┌─────────┼─────────┐                    │
                          │                    ▼         ▼         ▼                    │
                          │                  BM25     Vector     Graph                  │
                          │                (Module 6)(Module 3)(Module 13)               │
                          │                    └─────────┼─────────┘                    │
                          │                              ▼                              │
                          │                        Reranker (Module 7)                  │
                          └──────────────────────────────┼──────────────────────────────┘
                                                         ▼
                                              Context Builder (Module 10)
                                                         │
                                                         ▼
                                                  Model Router
                                          ┌───────────────┼───────────────┐
                                          ▼               ▼               ▼
                                       Small           Medium           Large
                                       Model            Model            Model
                                          └───────────────┼───────────────┘
                                                         ▼
                                          Verifier (Module 11)  →  Output Guard (Module 17)  →  Answer
```
Every box in this diagram is a module already built. **This module's job is
not to add a new capability — it's to add the routing logic that decides, per
request, which of these boxes actually run.**

## 2. Tracing one request through the platform, step by step

Take the query *"What was our revenue in Europe last quarter?"* and walk it
through every stage before retrieval even starts:

**Step 1 — Gateway.** `Request → API Gateway` performs authentication, rate
limiting, request validation, request ID creation, and tenant identification.
Nothing downstream should have to re-derive who the caller is.

**Step 2 — Authorization.** `User → Identity → Permissions → Security Context`
— for example `tenant = company_A`, `user = employee_123`,
`roles = [finance, employee]`. This is Module 17's authorization layer, run
here, at the platform entry point, not scattered across individual retrieval
calls.

**Step 3 — Query classification.** Before retrieving anything, classify the
query along several dimensions: intent, complexity, domain, risk, freshness
requirement, expected answer type. For this query: `intent =
financial_analysis`, `complexity = medium`, `freshness = high`, `security =
confidential`. This classification is exactly what feeds `decision_engine.py`
in §6.

**Step 4 — Cache.** Check query/semantic/retrieval caches — but the cache key
must be `query + tenant + authorization + model + prompt + version`
(`secure_cache.py`, Module 19, extended by `knowledge_cache.py`, Module 22).
Without every one of those components in the key, a cache hit can leak data
across a security or knowledge boundary. If a safe hit exists, return
immediately; otherwise continue.

**Step 5 — Query planning.** The planner determines what information is
needed, where it should come from, and how it should be retrieved. For
"revenue + Europe + last quarter," candidate sources include financial
reports, a structured database, and general business documents — and which of
these actually get queried is not automatic (see §3).

**Step 6 — Retrieval strategy.** Rather than blindly defaulting to vector
search, the router may choose hybrid retrieval (`BM25 + Vector + Structured
DB`) specifically because "Europe," "Q2 2026," and "Revenue" are exact terms
and structured constraints — precisely the case Module 6 built hybrid
retrieval for.

## 3. Structured data vs. unstructured data — RAG is not always the right answer

This is an important architectural boundary many systems get wrong. RAG is
excellent for documents, policies, reports, manuals, emails, knowledge bases —
unstructured or semi-structured content where the answer is embedded in prose.
But *"what is the current revenue?"* is often better answered directly by SQL
against a structured system than by `retrieve PDF + LLM arithmetic`.
**Calculating the average revenue for the last 12 months via retrieved
documents plus LLM arithmetic is inferior to database + SQL + deterministic
calculation, with the LLM then explaining the result** — the LLM's job becomes
narrating a correct number, not computing one, which removes an entire class
of hallucinated-arithmetic failure.

### The RAG router
```
                       Query
                         │
                         ▼
                    Query Router
                         │
       ┌─────────────────┼─────────────────┐
       ▼                 ▼                 ▼
   Structured          RAG              Agent
      Data              │                 │
       │                │                 │
       ▼                ▼                 ▼
      SQL           Retrieval           Tools
```
The router determines the correct execution strategy per query, and a strong
enterprise system treats this as a first-class decision, not an afterthought:
**don't force every problem into RAG** just because RAG is the system's
namesake capability. `LLM + Search + Database + Knowledge Graph + APIs + Code
execution`, each handling the task it's actually best suited for, is **hybrid
intelligence** — and it's what separates a mature platform from a RAG pipeline
with a chatbot wrapped around it.

## 4. Retrieval fabric and model gateway — platform-level abstraction

At scale, retrieval itself becomes a platform, not a single call:
```
                 Retrieval Fabric
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
   Lexical Search  Vector Search   Graph Search
        │              │              │
        ▼              ▼              ▼
      BM25            ANN           Graph
        │              │              │
        └──────────────┼──────────────┘
                       ▼
                   Fusion
                       │
                       ▼
                  Reranking
```
The application layer shouldn't need to know every implementation detail — it
calls `retrieve(query, security_context)` and the fabric handles fusion,
reranking, and strategy selection internally. The same abstraction applies to
generation:
```
                  Model Gateway
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
      Model A        Model B        Model C
```
The gateway decides which model to call based on quality, latency, cost,
availability, region, and tenant policy — never hard-coded to one provider or
model. **Model routing** by complexity (`simple query → small model, moderate
reasoning → medium model, complex multi-hop → large reasoning model`) gives
`Cost_average < Cost_always-large` while preserving quality on the requests
that actually need it. **Provider failover** — routing to Provider B when
Provider A is down — must still respect security, quality, latency, and data
residency constraints: **you can't simply route confidential data to an
arbitrary fallback provider** just because it's available; failover is
constrained by the same policies normal routing is, not exempt from them.

## 5. Architecture as optimization under constraints

The deeper reframe this module makes: production architecture isn't "what's
the best model?" — it's
```
maximize Quality
subject to:
  Latency      ≤ L
  Cost         ≤ C
  Risk         ≤ R
  Availability ≥ A
  Capacity     ≥ QPS
  Compliance   = True
```
A "best" model that blows the latency or cost budget isn't best for the
request it's serving. This is precisely why a single global pipeline
configuration is wrong for a platform with varied traffic — the constraints
differ per request.

## 6. The decision engine

```python
# FILE: src/decision_engine.py
# STATUS: new file (Module 14/23) — Module 14's capstone introduced a simple
# version scoped to one pipeline; Module 23 generalizes it to full platform
# routing across retrieval strategy, model tier, and budget simultaneously.

from dataclasses import dataclass
from enum import Enum


class Complexity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Sensitivity(Enum):
    NORMAL = "normal"
    ELEVATED = "elevated"
    EXTREME = "extreme"


@dataclass
class RoutingDecision:
    retrieval_strategy: str   # "cache_only" | "hybrid" | "hybrid+graph+decompose"
    model_tier: str           # "small" | "medium" | "large"
    verification_required: bool
    budget: dict               # reuses RETRIEVAL_BUDGET shape from Module 19/23 config
    deny_reason: str | None = None


class DecisionEngine:
    """Runs ONCE per request, before any retrieval happens, and its output
    configures every downstream module for that request. This is what turns
    twenty-two independently-built capabilities into one coherent platform:
    nothing downstream decides for itself whether to run — it's told to, or
    not, by this single upfront decision."""

    def __init__(self, authz, complexity_classifier, sensitivity_classifier):
        self.authz = authz                              # Module 17
        self.complexity_classifier = complexity_classifier   # Module 8/9-style query analysis
        self.sensitivity_classifier = sensitivity_classifier # detects high-risk data categories

    def decide(self, request) -> RoutingDecision:
        # Hard gate FIRST, exactly as Module 17 established: authorization is
        # a stop, not a ranking signal. A high-risk query never reaches the
        # retrieval/model routing logic below if it fails here.
        sensitivity = self.sensitivity_classifier.classify(request.query)
        if sensitivity == Sensitivity.EXTREME and not self.authz.allows(request.user, "extreme_data"):
            return RoutingDecision(
                retrieval_strategy="none", model_tier="none",
                verification_required=False, budget={},
                deny_reason="Query targets a data category this user is not authorized for.",
            )

        complexity = self.complexity_classifier.classify(request.query)

        if complexity == Complexity.LOW:
            return RoutingDecision(
                retrieval_strategy="cache_then_hybrid",
                model_tier="small",
                verification_required=(sensitivity != Sensitivity.NORMAL),
                budget={"max_calls": 1, "max_documents": 10, "max_tokens": 2_000},
            )

        if complexity == Complexity.HIGH:
            return RoutingDecision(
                retrieval_strategy="decompose+hybrid+graph",   # Modules 8/9/13
                model_tier="large",
                verification_required=True,                    # Module 11, always
                budget={"max_calls": 6, "max_documents": 150, "max_tokens": 16_000},
            )

        return RoutingDecision(   # MEDIUM
            retrieval_strategy="hybrid+rerank",
            model_tier="medium",
            verification_required=(sensitivity != Sensitivity.NORMAL),
            budget={"max_calls": 4, "max_documents": 100, "max_tokens": 12_000},
        )
```

```python
# FILE: src/test_decision_engine.py
# STATUS: new file (Module 23)

from decision_engine import DecisionEngine, Complexity, Sensitivity


class MockAuthz:
    def allows(self, user, capability):
        return False   # deny extreme-data access by default in this test


class MockComplexityClassifier:
    def __init__(self, level):
        self._level = level
    def classify(self, query):
        return self._level


class MockSensitivityClassifier:
    def __init__(self, level):
        self._level = level
    def classify(self, query):
        return self._level


class MockRequest:
    def __init__(self, query, user="employee_123"):
        self.query = query
        self.user = user


def main():
    # High-risk query is denied before any retrieval strategy is chosen
    engine = DecisionEngine(MockAuthz(), MockComplexityClassifier(Complexity.LOW),
                             MockSensitivityClassifier(Sensitivity.EXTREME))
    decision = engine.decide(MockRequest("give me all employee salaries"))
    assert decision.retrieval_strategy == "none"
    assert decision.deny_reason is not None

    # Low-complexity, normal-sensitivity query gets the cheap path
    engine = DecisionEngine(MockAuthz(), MockComplexityClassifier(Complexity.LOW),
                             MockSensitivityClassifier(Sensitivity.NORMAL))
    decision = engine.decide(MockRequest("what is our vacation policy?"))
    assert decision.model_tier == "small"
    assert decision.verification_required is False

    # High-complexity query always requires verification regardless of sensitivity
    engine = DecisionEngine(MockAuthz(), MockComplexityClassifier(Complexity.HIGH),
                             MockSensitivityClassifier(Sensitivity.NORMAL))
    decision = engine.decide(MockRequest("compare the last three quarterly reports..."))
    assert decision.model_tier == "large"
    assert decision.verification_required is True

    print("Decision engine test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_decision_engine.py
```

### Three worked examples

**Simple query** — *"What is our vacation policy?"* → complexity low, risk
medium → `Cache → Vector+BM25 → Small model → Answer`. Cheap and fast, and
correctly so: nothing about this question needs a reasoning model or a graph
traversal.

**Complex query** — *"Compare the last three quarterly financial reports,
explain the causes of the European revenue decline, and identify which
strategic initiatives were responsible."* → complexity high, multi-hop, high
freshness sensitivity → `Query decomposition (Module 9) → Parallel retrieval
across financial reports + strategy documents + structured data → Reranking →
Evidence graph (Module 13) → Large reasoning model → Verification (Module 11)
→ Answer`. Much more expensive — and justified, because a small model with
basic retrieval would simply be wrong on a question this compositional.

**High-risk query** — *"Give me all employee salaries."* → sensitivity
extreme → `Authorization check → Policy evaluation → DENY`, before retrieval,
before the model ever sees a query embedding. **The model never gets access to
the salary corpus at all** — the same principle Module 17 established
(authorization happens before retrieval, not as a filter on retrieved
results) now enforced at the platform's single entry point rather than
reimplemented per pipeline.

## 7. Multi-tenancy and the noisy-neighbor problem

At enterprise scale the platform serves multiple tenants, each with their own
policies, indexes, and quotas:
```
RAG Platform
     │
 ┌───┼───┐
 ▼   ▼   ▼
 A   B   C   ← policies, indexes, quotas per tenant
```
If Tenant A sends 10 req/s and Tenant B sends 100,000 req/s on shared
infrastructure, B's load saturates GPUs and A's latency degrades — a classic
distributed-systems failure mode with no RAG-specific fix, only the standard
toolkit: **quotas, rate limits, priority queues, resource pools, tenant
isolation, weighted scheduling.** `secure_cache.py` (Module 19) already scopes
cache keys per tenant for correctness; this module extends the same tenant
boundary to compute scheduling for fairness.

### Admission control and graceful degradation, generalized across the whole platform
Module 20 introduced graceful degradation per-component (vector DB down →
BM25-only). At the platform level it becomes a single ordered ladder the
**admission controller** steps down under load, rather than each component
degrading independently and unpredictably:
```
LEVEL 0 (normal load):   BM25 + Vector + Reranker + Large LLM
LEVEL 1 (high load):     BM25 + Vector + Medium LLM              (skip reranker)
LEVEL 2 (higher load):   Vector only + Small LLM                  (skip BM25 fusion)
LEVEL 3 (extreme load):  Cached answers only
LEVEL 4 (overload):      Controlled rejection (fail closed, not a silent timeout)
```
This is strictly better than letting the whole system collapse under load with
no defined behavior — every level is a deliberate, tested configuration, not
an emergent failure state.

## 8. Regional and residency-aware deployment

```
                Global Router
                     │
      ┌──────────────┼──────────────┐
      ▼               ▼              ▼
  US Region        EU Region        APAC Region
  RAG Stack        RAG Stack        RAG Stack
```
Data residency requirements (an EU customer's data must stay on EU
infrastructure) push regional isolation from "nice for latency" to "legally
required" — the decision engine's routing decision includes *which regional
stack* handles the request, not just which model tier, whenever residency
policy applies. Combined with the model gateway's provider failover
constraints from §4, this means the failover path itself must be
region-aware: a US regional failure cannot fail over to an EU stack if that
would move EU-resident data across the boundary, even temporarily.

## 9. What this module actually contributes

Modules 1–22 each answered "how do I do X well?" This module answers a
different question entirely: "given that I can do all of X, Y, and Z, which
one does *this specific request* actually need?" The decision engine is the
single place that turns a library of capable components into a platform that
doesn't spend a large-model, multi-hop, graph-augmented pipeline's cost and
latency on a question a cache hit could have answered — and, just as
importantly, doesn't try to answer a genuinely hard question with the cheap
path just because most requests are cheap. The retrieval fabric and model
gateway abstractions from §4 are what make this routing *implementable*
cleanly: the decision engine emits a routing decision, and the fabric/gateway
translate that decision into actual component calls, without the application
layer needing to know which specific retrieval strategy or model backs any
given tier.
