# Module 26 — RAG Architecture Tradeoffs, Design Patterns & the Architecture Decision Framework
*(Source: L63. This is the closing module — not because there's new retrieval
theory left to cover, but because the most common real-world RAG failure isn't
"we don't know Graph RAG" or "we haven't heard of agents." It's "we added every
capability from Modules 1–25 to every query," which is slower, more expensive,
and harder to debug than the simple pipeline that would have answered 80% of
real traffic just fine. This module is the tool for deciding what to actually
turn on.)*

## 1. The central principle

Everything in this module compresses to one sentence: **architecture is a
function of requirements, not a function of what's technically impressive.**
Every level on the complexity ladder in §4 is a real capability this course
built; every one of them has a real cost. The skill this module teaches isn't
knowing that Graph RAG or agents exist — it's knowing, for a specific system
with specific requirements, which of those tools earns its cost and which
doesn't.

## 2. Start with requirements, not technology

The most common architectural mistake is technology-first thinking: *"we
should use Graph RAG,"* *"we need agents,"* *"let's use a vector database."*
None of these are answers to a question anyone asked yet. Start instead with:
**what problem are we solving?**, then: what information is needed, how fresh
must it be, how accurate must answers be, how much latency is acceptable, how
much can each query cost, what security boundaries exist, what happens when
evidence is missing. **Only then select architecture** — every module from 1
to 25 is a tool in a toolbox, not a checklist to complete.

### The requirement matrix
```
Dimension        Example
Quality           95% correct
Grounding         ≥99%
Latency           p95 < 2 sec
Cost              <$0.03/query
Freshness         <5 minutes
Availability      99.99%
Security          tenant isolation
Scale             100K QPS
Explainability    citations required
```
Architecture follows from these constraints — this is the same optimization-
under-constraints framing Module 23 introduced for per-request routing, now
applied once, upfront, to choose the *platform's* baseline architecture
rather than a single request's path through it.

## 3. The RAG complexity ladder

```
Level 0  LLM only (no RAG)
Level 1  Basic RAG
Level 2  Hybrid RAG
Level 3  Reranked RAG
Level 4  Advanced RAG
Level 5  Multi-hop RAG
Level 6  Graph / structured RAG
Level 7  Agentic RAG
Level 8  Verified Agentic RAG
```
**Do not jump to Level 8 automatically.** Every level below is a real module
already built in this course, and every level adds real cost — this ladder is
the map of exactly what Modules 1–21 built, in the order their marginal value
typically justifies their marginal cost.

**Level 0 — no RAG.** If the model already knows what's needed and freshness
is low, no private knowledge is involved, and citations aren't required,
`User → LLM → Answer` is genuinely sufficient. Adding retrieval here is pure
overhead.

**Level 1 — basic RAG** (Modules 1–3). `User → Embedding → Vector Search →
Top-K → LLM → Answer`. Good for FAQs, documentation, simple internal
knowledge search — most of what people mean when they say "RAG" at all.

**Level 2 — hybrid RAG** (Module 6). Adds BM25 alongside vector search, fused
before generation. Essential once queries contain product IDs, error codes,
names, SKUs, legal phrases, or technical identifiers — exact-match terms a
purely semantic retriever systematically underweights.

**Level 3 — reranked RAG** (Module 7). `Hybrid Retrieval → Top 50 → Reranker
→ Top 5 → LLM`. Often a substantial quality jump because retriever and
reranker optimize for genuinely different things: the retriever is tuned for
recall (don't miss the right document among thousands), the reranker for
precision (pick the best few from a small candidate set) — one component per
job, not one component doing both badly.

**Level 4 — advanced RAG** (Modules 8–11). Adds query rewriting, metadata
filtering, adaptive top-k, context compression, citation tracking,
verification, caching: `Query Understanding → Hybrid Retrieval → Reranking →
Context Compression → Generation → Verification → Answer`. **This is often
the sweet spot for enterprise systems** — most production RAG platforms that
work well stop here for the majority of their traffic, reserving levels 5+
for a minority of genuinely harder queries (see §7, adaptive architecture).

**Level 5 — multi-hop RAG** (Module 12). Use when the answer genuinely
requires sequential evidence — *"who founded the company that acquired X?"*
requires `X → who acquired X? → Company Y → who founded Y? → Founder Z`, a
dependency chain a single retrieval pass cannot resolve. **Do not use
multi-hop because it's sophisticated — use it because the information
dependency actually requires it**; applying it to single-hop questions only
adds latency and cost for no quality gain.

**Level 6 — graph RAG** (Module 13). Useful when relationships, not just
content, are what the question is about — *"which suppliers are connected to
companies acquired by X?"* is a relationship-traversal question a vector
index answers poorly regardless of how good the embeddings are. **Vector
search asks "what content is semantically similar?"; graph search asks "what
entities are connected through these relationships?"** — genuinely different
questions, and many strong systems run both (`Vector Search + Graph Search →
merged Evidence → Rerank → LLM`) rather than choosing one.

**Level 7 — agentic RAG.** Useful when the system itself must decide what to
search, where, whether to search again, which tool to use, and when enough
evidence exists — i.e. when the retrieval *path* is genuinely dynamic, not
predetermined. **Avoid agents when `query → retrieval → answer` is already
sufficient** — a deterministic pipeline is faster, cheaper, more predictable,
and dramatically easier to evaluate than an agentic one, and "modern systems
use agents" is not a reason (see §9).

**Level 8 — verified agentic RAG** (synthesizing Modules 11, 13, 21). For
genuinely high-risk tasks: `Planner → Retriever → Reasoner → Evidence Graph →
Verifier → Citation Validator → Confidence → Answer/Abstain`. Powerful but
expensive — justified only when the cost of being wrong is high enough to
justify the additional complexity, latency, and failure surface.

## 4. The architectural decision tree

A practical, repeatable decision process — more useful than memorizing
architecture names:
```
Do you need external knowledge?
  NO  → LLM only (Level 0)
  YES → Is exact matching important?
          NO  → Vector (Level 1)
          YES → Hybrid (Level 2)
                  → Is ranking weak?
                       NO  → (stop here)
                       YES → Reranker (Level 3)
                               → Is multi-step reasoning needed?
                                    NO  → (stop here)
                                    YES → Multi-hop (Level 5)
                                            → Are relationships central?
                                                 NO  → (stop here)
                                                 YES → Graph (Level 6)
                                                         → Is tool/path selection dynamic?
                                                              NO  → (stop here)
                                                              YES → Agent (Level 7)
```
Each "stop here" is a legitimate, complete architecture for the requirement
that got you there — the tree has no forced path to the bottom.

## 5. Architecture as a function of query complexity, per request

```
Architecture = f(QueryComplexity)
```
*"What is the vacation policy?"* is simple; *"Compare the 2024 and 2026
policies and explain what changed"* is more complex; *"Which employees
affected by policy X are also subject to regulation Y?"* is potentially
multi-hop and graph-shaped. **Not every query needs the same pipeline** —
this is precisely `decision_engine.py`'s (Module 23) job, and this module
supplies the taxonomy that engine routes between.

## 6. Reference architectures by deployment shape

Different production contexts push toward different reference shapes — none
of these are new capabilities beyond Levels 0–8, they're specific
*combinations* of the ladder chosen for a specific deployment constraint.

**Multi-tenant enterprise RAG.** For SaaS systems serving many tenants, each
tenant needs its own documents, index, and permissions boundary. The critical
ordering: `Identity → Authorization Filter → Retrieval → Allowed Evidence`,
never `Retrieve everything → Filter later` — the security boundary must exist
*before* retrieval results reach the model, exactly as Module 17 and Module
23 §7 both established. "Retrieve everything, filter later" is not a smaller
version of the correct architecture; it's a different, leakier architecture.

**Real-time RAG.** When freshness requirements are extreme, the architecture
becomes event-driven: `Source → CDC / Event Stream → Ingestion → Index Update
→ Available for Retrieval` — Module 22's change-data-capture pipeline, now
named as the reference shape for inventory systems, financial data,
operational dashboards, and support tickets specifically.

**Federated RAG.** When knowledge genuinely cannot be centralized — data
residency, organizational boundaries, or corpora too large or too siloed to
merge — a federated router decides *where* to search rather than searching
one unified index: `Query → Federated Router → {Region A, Region B, Region C}
→ Results → Fusion`. This is Module 23 §8's regional deployment model, now
generalized beyond geography to any organizational split that prevents
centralization.

**Multimodal RAG.** When the corpus contains text, images, tables, PDFs,
diagrams, audio, and video together, a single embedding pipeline can't
represent all of it — each modality needs its own embedding path, merged only
at retrieval time: `Documents → {Text, Images, Tables} → {Text embeddings,
Image embeddings, Structured representations} → Multimodal RAG`. **The
retrieval representation must preserve modality** — collapsing an image and a
paragraph into the same embedding space usually loses more than it gains.

**Regulated RAG.** In high-governance environments, every step needs
traceability, versioning, auditability, and explainability layered on:
`User → Identity → Authorization → Retrieval → Evidence → Verification →
Citation → Policy Check → Answer → Audit`. This is Modules 17, 11, 21, and 24
composed end to end, with nothing skipped — a regulated deployment is not a
special architecture so much as it is the *complete* architecture with none
of the optional stages treated as optional.

### Architecture by use case, and a selection matrix
```
Use Case                          Recommended Starting Point
Simple FAQ                        Basic RAG
Enterprise search                 Hybrid + reranking
Technical docs                    Hybrid + reranking
Policy Q&A                        Hybrid + verification
Complex research                  Multi-hop
Relationship-heavy knowledge      Graph + vector
Tool-based investigation          Agentic RAG
High-risk decisions               Verified RAG
Real-time operational data        Event-driven RAG
Multi-region enterprise           Federated RAG
Images/tables                     Multimodal RAG
```
These are starting points, not rigid rules — a real system often needs more
than one row simultaneously (e.g. a regulated, multi-tenant, real-time
system). Comparing options quantitatively rather than by name also helps:
```
Architecture        Quality      Latency       Cost          Complexity
Basic RAG            Medium       Low           Low           Low
Hybrid RAG            High       Low-Medium    Low-Medium     Medium
Reranked RAG          High        Medium        Medium        Medium
Multi-hop           Very High*     High          High          High
Graph RAG           Very High*   Medium-High   Medium-High     High
Agentic RAG         Very High*     High          High        Very High
Verified Agentic     Highest*    Very High     Very High     Very High
```
*(\*on tasks that actually benefit from those capabilities — the same caveat
§3 attaches to every level above Level 4.)*

## 7. Adaptive architecture — dynamic model routing, retrieval depth, and verification

Instead of every query paying for maximum complexity:
```
Query Classifier
  → Simple → Basic RAG (Level 1-2)
  → Medium → Reranked RAG (Level 3-4)
  → Hard   → Agentic Multi-hop (Level 5-8)
```
The same adaptivity applies independently along three axes, not just pipeline
choice:
- **Model routing**: simple query → small model, complex query → large model.
  If 80% of traffic is simple and can run on the small model without quality
  loss, cost and latency both drop substantially platform-wide.
- **Retrieval depth**: `K = f(QueryDifficulty)` — easy query → top 5,
  moderate → top 10, hard → top 30. Retrieving 50 documents for every query
  wastes the reranking budget Module 25 spent an entire module optimizing.
- **Verification depth**: low-risk + high-confidence → lightweight single
  verifier pass; high-risk (financial, legal) → full claim extraction +
  citation validation + cross-source verification (Module 21's conflict
  handling included). Verification cost should scale with the cost of being
  wrong, not apply uniformly to every answer.

## 8. Parallel execution and the critical path

For a strictly sequential chain `A → B → C → D`, total latency is
`L = L_A + L_B + L_C + L_D`. But if `B`, `C`, and `D` don't actually depend on
each other — only on `A`'s output — running them in parallel gives
approximately `L = L_A + max(L_B, L_C, L_D)` instead. This is not a minor
optimization: BM25 and vector search (Module 6) don't depend on each other's
output, so they should run concurrently, not sequentially, before fusion; the
same applies to independent sub-question retrieval in Module 9's
decomposition. **Architecture is genuinely a directed execution graph** —
`nodes = components, edges = dependencies` — and the right question isn't
just "which components do we need?" but "which of them can run in parallel,
and what is the critical path once they can't?" This is a far more useful
mental model than thinking only in terms of linear pipeline stages, because it
directly identifies where latency optimization effort actually pays off: the
critical path, not every component equally.

## 9. The cost of complexity, and the test for whether a component belongs

Every component adds latency, compute, new failure modes, observability
requirements, configuration surface, maintenance burden, and evaluation
burden:
```
C_total = C_compute + C_latency + C_operations + C_failure + C_maintenance
```
**Every component must justify its existence against this cost, not just its
theoretical quality upside.** The practical test: *"what measurable problem
does this component solve?"*
- Reranker → *"top-K retrieval has poor precision"* — good, concrete,
  testable.
- Graph → *"relationship reasoning is weak"* — good.
- Agent → *"retrieval path is genuinely dynamic"* — good.
- *"We added it because modern RAG systems use agents"* — **bad.** This is
  not a reason, and it's the single most common way real systems end up at
  Level 7-8 complexity serving Level 1-2 traffic.

```python
# FILE: src/architecture_decision.py
# STATUS: new file (Module 26) — the capstone: given a requirement matrix and
# a query, returns the LOWEST complexity level that satisfies every
# requirement, rather than the highest level available.

from dataclasses import dataclass
from enum import IntEnum


class ComplexityLevel(IntEnum):
    NO_RAG = 0
    BASIC = 1
    HYBRID = 2
    RERANKED = 3
    ADVANCED = 4
    MULTI_HOP = 5
    GRAPH = 6
    AGENTIC = 7
    VERIFIED_AGENTIC = 8


@dataclass
class Requirements:
    needs_external_knowledge: bool
    exact_match_terms_present: bool     # IDs, codes, SKUs, legal phrases
    initial_ranking_weak: bool          # top-K precision insufficient on its own
    requires_sequential_reasoning: bool  # multi-hop dependency chain
    relationships_are_central: bool     # graph-shaped question
    retrieval_path_is_dynamic: bool     # agent needed to choose what/where/whether to search
    risk_of_being_wrong: str            # "low" | "medium" | "high"


class ArchitectureDecisionEngine:
    """Deliberately conservative: walks the decision tree from §4 and stops at
    the first level that satisfies the stated requirements, rather than
    defaulting to the most capable pipeline available. This is the opposite
    failure mode from decision_engine.py's per-request routing (Module 23) —
    that engine picks the right pipeline per query at RUNTIME; this one picks
    the right MAXIMUM architecture for a system at DESIGN TIME, so runtime
    routing never has more complexity available than the requirements justify."""

    def recommend(self, req: Requirements) -> tuple[ComplexityLevel, list[str]]:
        reasons = []

        if not req.needs_external_knowledge:
            return ComplexityLevel.NO_RAG, ["Model's own knowledge suffices; no retrieval needed."]

        level = ComplexityLevel.BASIC
        reasons.append("External knowledge needed → at least basic vector retrieval.")

        if req.exact_match_terms_present:
            level = ComplexityLevel.HYBRID
            reasons.append("Exact-match terms present (IDs/codes/names) → add BM25 fusion.")

        if req.initial_ranking_weak:
            level = ComplexityLevel.RERANKED
            reasons.append("Top-K precision insufficient → add reranking stage.")

        if req.requires_sequential_reasoning:
            level = ComplexityLevel.MULTI_HOP
            reasons.append("Answer requires a dependency chain across documents → multi-hop retrieval.")

        if req.relationships_are_central:
            level = ComplexityLevel.GRAPH
            reasons.append("Question is about entity relationships, not just content similarity → graph retrieval.")

        if req.retrieval_path_is_dynamic:
            level = ComplexityLevel.AGENTIC
            reasons.append("What/where/whether to search can't be predetermined → agentic control loop.")

        if req.risk_of_being_wrong == "high" and level >= ComplexityLevel.AGENTIC:
            level = ComplexityLevel.VERIFIED_AGENTIC
            reasons.append("High cost of error at agentic complexity → add full verification layer.")

        return level, reasons
```

```python
# FILE: src/test_architecture_decision.py
# STATUS: new file (Module 26)

from architecture_decision import ArchitectureDecisionEngine, Requirements, ComplexityLevel


def main():
    engine = ArchitectureDecisionEngine()

    # Simple FAQ: no exact-match terms, no reasoning chain -> stops at BASIC
    simple = Requirements(True, False, False, False, False, False, "low")
    level, _ = engine.recommend(simple)
    assert level == ComplexityLevel.BASIC

    # Policy Q&A with product codes and weak initial ranking -> stops at RERANKED
    policy = Requirements(True, True, True, False, False, False, "medium")
    level, _ = engine.recommend(policy)
    assert level == ComplexityLevel.RERANKED

    # High-risk, dynamic-path investigation -> escalates all the way to VERIFIED_AGENTIC
    investigation = Requirements(True, True, True, True, True, True, "high")
    level, _ = engine.recommend(investigation)
    assert level == ComplexityLevel.VERIFIED_AGENTIC

    # The engine must never recommend MORE complexity than requirements justify:
    # dynamic retrieval path but LOW risk should reach AGENTIC, not VERIFIED_AGENTIC
    dynamic_low_risk = Requirements(True, True, True, False, False, True, "low")
    level, _ = engine.recommend(dynamic_low_risk)
    assert level == ComplexityLevel.AGENTIC

    print("Architecture decision engine test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_architecture_decision.py
```

## 10. Reliability-aware architecture and explicit failure modes

Every external dependency can fail: embedding API, vector DB, BM25, graph DB,
reranker, LLM, verifier, cache. Reliable architecture therefore designs a
fallback chain explicitly, rather than letting failure behavior emerge
accidentally: `Primary → Fallback → Degraded mode → Abstain`. For example:
`Vector DB unavailable → BM25 fallback → lower confidence → conservative
answer`. A robust RAG system doesn't have only `SUCCESS` and `FAILURE` — it
has levels: `Full quality → Reduced retrieval → Reduced model → Cached answer
→ Search-only response → Abstention`, exactly Module 23 §7's admission-control
ladder, restated here as a *design requirement* rather than an operational
afterthought.

For every component, ask explicitly: *what happens if it fails?* Reranker
failure → fall back to unranked retrieval order. Graph failure → fall back to
vector + lexical retrieval. Verifier failure → don't produce a high-risk
answer at all, rather than silently skip verification. **Failure behavior
must be designed, not improvised** — a component without a stated failure
mode doesn't have "no failure mode," it has an *undefined* one, which is
worse.

## 11. Observability must follow architecture

Every component should expose latency, errors, inputs, outputs, scores,
versions, and cost — not as an afterthought bolted onto a finished system, but
because the architecture diagram and the observability schema should be the
same diagram. A representative trace:
```
request_id=abc123
query_router:   12ms
vector_search:  31ms
bm25:           18ms
fusion:          2ms
reranker:      104ms
generation:    730ms
verification:  210ms
```
With this, optimization becomes targeted rather than guesswork — exactly
Module 16's tracing and Module 19's performance work, now framed as a
structural requirement of the architecture itself rather than an add-on: **if
a component exists in the architecture diagram, it must exist in the trace.**

## 12. Architecture versioning

Treat architecture itself as a versioned artifact — `RAG-v1`, `RAG-v2`,
`RAG-v3` — recording retriever, embedding model, reranker, generator, prompt,
verification policy, and index version at each. This is Module 24's
reproducibility tuple applied one level up: not just "what execution produced
this answer" but "what architecture version was running in production when it
did," which matters when comparing quality across versions or rolling back a
regression.

## 13. Failure-driven and bottleneck-driven architecture evolution

Architecture shouldn't only be decided upfront — it should evolve from
observed failure and observed bottlenecks, closing the loop back to Module
16's debugging and Module 20's reliability work: when `failure_classifier.py`
(Module 16) repeatedly attributes wrong answers to a specific stage (say,
retrieval recall), that's the signal to move up the ladder at that specific
stage (add hybrid fusion, or a reranker) — not a signal to add unrelated
complexity elsewhere. Likewise, `perf_timing.py` (Module 19) showing the
reranking stage as the dominant latency contributor is a signal to tune
`rerank_k` (Module 25) or move to late interaction, not to add an agent loop
that would only make the bottleneck worse. **Complexity should be added at
the specific stage the evidence points to, never uniformly across the whole
pipeline.**

## 14. The architecture decision framework — ten questions, asked in order

Distilling everything above into a single practical checklist for any new
system:
```
1. What knowledge is required?
2. What retrieval behavior is required?
3. How complex is reasoning?
4. How wrong can we afford to be?
5. How fresh must information be?
6. What latency is acceptable?
7. What is the cost budget?
8. What security boundary exists?
9. What failure behavior is acceptable?
10. What must be observable?
```
Every one of these maps directly onto a requirement-matrix dimension from §2
and a corresponding module already built: (1)-(3) determine ladder level via
§4's decision tree; (4) determines verification depth (Module 11, Module 21);
(5) determines freshness architecture (Module 22); (6)-(7) determine
model/retrieval routing (Module 23, Module 25); (8) determines the
authorization boundary (Module 17); (9) determines the fallback chain (§10);
(10) determines the tracing schema (§11).

## 15. Minimum viable architecture and the evolution path

A new system should rarely start at the architecture it will eventually need
— it should start at the **minimum viable RAG architecture** that satisfies
today's actual requirement matrix (often Level 1 or 2), and evolve upward
along the ladder only as failure-driven and bottleneck-driven evidence (§13)
actually demands it. This is not a compromise — it's the same principle
Module 15's evaluation framework and Module 20's reliability monitoring
already assume: you can't know which capability to add next until you can
measure where the current architecture is actually falling short, and
starting maximally complex forecloses that measurement by making every
failure mode simultaneously present and hard to isolate.

## 16. Closing the 26-module arc

Modules 1–3 built retrieval. Modules 4–9 made retrieval good — hybrid,
reranked, query-aware, multi-hop-capable. Modules 10–13 made evidence
trustworthy within a single request — assembled, verified, graph-structured.
Modules 14–20 made the whole thing survive production — evaluated, debugged,
secured, versioned, performant, fault-tolerant. Modules 21–22 made it honest
about disagreement and time. Modules 23–24 made it a coherent, accountable
platform rather than a pile of capable components. Module 25 sharpened the
reranking stage itself. And this module is the discipline that ties all of it
together: **every one of those capabilities is a tool to reach for when its
specific, measurable problem shows up in your evidence — not a checklist to
complete because a course covered it.** The best RAG architecture for a given
system is very often not the most sophisticated one available; it's the
cheapest one that actually satisfies the requirement matrix in §2 — and
knowing how to tell the difference is the actual skill this entire curriculum
was building toward.
