# Module 45 — RAG Economics & FinOps: Unit Economics, Cost Modeling & Build-vs-Buy
*(This module goes beyond the source course's own lessons. Module 23 §5
stated cost as one constraint among several in an optimization problem; Module
26 §9 named cost as one term in a complexity-cost function. Neither built the
actual cost model. This module does: where every dollar in a RAG system
actually goes, how to model it before you've spent it, why the "average
cost per query" number nearly everyone reports is misleading, and how to
decide, with real numbers rather than intuition, whether to build a
capability or buy it.)*

## 1. Why "cost per query" alone is a misleading metric

A dashboard showing `$0.008/query average` hides more than it reveals. Two
systems can report the identical average while having completely different
risk profiles: one spends `$0.008` on every query uniformly; another spends
`$0.001` on 95% of (simple) queries and `$0.15` on the remaining 5% (complex,
multi-hop, verified). **The second system is usually the economically
correct one** — it's exactly Module 23 §6's decision engine and Module 26
§7's adaptive architecture, expressed in dollars rather than latency — but a
single averaged number cannot distinguish it from a poorly-tiered system
that overspends uniformly. **Cost has to be modeled per query-complexity
tier, not as one blended average**, or the metric actively hides the
optimization opportunity Modules 23 and 26 already built the architecture
for.

## 2. Where the money actually goes — a complete cost taxonomy

```
Total Cost per Query
      │
      ├── Embedding cost         (query embedding, per request)
      ├── Retrieval cost          (vector search compute, index hosting)
      ├── Reranking cost           (cross-encoder / late-interaction inference)
      ├── Generation cost            (input tokens + output tokens, dominant for most systems)
      ├── Verification cost           (Module 11's claim verifier — a second model call)
      ├── Storage cost                 (vector index, document store, cache, amortized)
      └── Orchestration overhead        (agent loop iterations, Module 28 — multiplies everything above)
```
For a typical Module 4-level RAG system (no verification, no agent loop),
**generation is usually the dominant cost** — input tokens (the assembled
context from Module 10) plus output tokens, at whatever the model
provider's per-token rate is. But this changes sharply once Module 11's
verification and Module 28's agentic loops enter the picture: **each
additional model call in the pipeline is a cost multiplier, not an
additive line item** — a verified, multi-hop, agentic pipeline can easily
cost 10–50x a basic retrieve-then-generate pipeline for the same underlying
question, which is exactly why Module 23's decision engine and Module 26's
complexity ladder exist: not every query should pay this multiplier.

```python
# FILE: src/cost_model.py
# STATUS: new file (Module 45)

from dataclasses import dataclass, field


@dataclass
class TokenPricing:
    input_cost_per_1k: float
    output_cost_per_1k: float


@dataclass
class PipelineCostBreakdown:
    embedding_cost: float = 0.0
    retrieval_cost: float = 0.0
    reranking_cost: float = 0.0
    generation_cost: float = 0.0
    verification_cost: float = 0.0
    orchestration_multiplier: int = 1   # number of agent loop iterations, Module 28

    def total(self) -> float:
        base = (self.embedding_cost + self.retrieval_cost + self.reranking_cost
                + self.generation_cost + self.verification_cost)
        return base * self.orchestration_multiplier


class QueryCostEstimator:
    """Estimates cost PER PIPELINE STAGE, not one blended figure — this is
    what makes the resulting breakdown actionable: a team can see exactly
    which stage to optimize, rather than staring at one number with no
    indication of where it came from."""

    def __init__(self, generation_pricing: TokenPricing, verification_pricing: TokenPricing,
                 vector_search_cost_per_query: float, rerank_cost_per_candidate: float,
                 embedding_cost_per_query: float):
        self.generation_pricing = generation_pricing
        self.verification_pricing = verification_pricing
        self.vector_search_cost_per_query = vector_search_cost_per_query
        self.rerank_cost_per_candidate = rerank_cost_per_candidate
        self.embedding_cost_per_query = embedding_cost_per_query

    def estimate(self, context_tokens: int, output_tokens: int, rerank_candidates: int,
                 verification_tokens: int = 0, orchestration_iterations: int = 1) -> PipelineCostBreakdown:
        generation_cost = (
            (context_tokens / 1000) * self.generation_pricing.input_cost_per_1k
            + (output_tokens / 1000) * self.generation_pricing.output_cost_per_1k
        )
        verification_cost = (
            (verification_tokens / 1000) * self.verification_pricing.input_cost_per_1k
            if verification_tokens else 0.0
        )
        return PipelineCostBreakdown(
            embedding_cost=self.embedding_cost_per_query,
            retrieval_cost=self.vector_search_cost_per_query,
            reranking_cost=rerank_candidates * self.rerank_cost_per_candidate,
            generation_cost=generation_cost,
            verification_cost=verification_cost,
            orchestration_multiplier=orchestration_iterations,
        )
```

```python
# FILE: src/test_cost_model.py
# STATUS: new file (Module 45)

from cost_model import QueryCostEstimator, TokenPricing


def main():
    estimator = QueryCostEstimator(
        generation_pricing=TokenPricing(input_cost_per_1k=0.003, output_cost_per_1k=0.015),
        verification_pricing=TokenPricing(input_cost_per_1k=0.0005, output_cost_per_1k=0.0015),
        vector_search_cost_per_query=0.0001,
        rerank_cost_per_candidate=0.00002,
        embedding_cost_per_query=0.00001,
    )

    # A simple query: small context, short answer, no verification, single pass
    simple = estimator.estimate(context_tokens=1500, output_tokens=150, rerank_candidates=20)

    # A complex, verified, multi-hop query: large context, longer answer,
    # verification pass, and 3 agentic iterations (Module 28)
    complex_query = estimator.estimate(
        context_tokens=8000, output_tokens=500, rerank_candidates=200,
        verification_tokens=3000, orchestration_iterations=3,
    )

    assert complex_query.total() > simple.total() * 10   # the multiplier effect, made concrete
    print(f"Simple query: ${simple.total():.5f}")
    print(f"Complex query: ${complex_query.total():.5f}")
    print(f"Ratio: {complex_query.total() / simple.total():.1f}x")
    print("Cost model test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_cost_model.py
```

## 3. Blended cost across a real traffic distribution

The number that actually matters for budgeting isn't any single query's
cost — it's the **traffic-weighted blend** across the real distribution of
query complexity Module 23's classifier produces:

```python
# FILE: src/blended_cost_projector.py
# STATUS: new file (Module 45)

from dataclasses import dataclass


@dataclass
class TrafficTier:
    name: str
    share_of_traffic: float   # fraction of total queries, must sum to 1.0 across tiers
    cost_per_query: float


class BlendedCostProjector:
    """Projects total monthly cost from a traffic-weighted mix of tiers —
    this is the concrete financial instance of decision_engine.py's
    (Module 23) routing decision: the SAME routing logic that determines
    latency and quality per tier also determines the actual cost curve,
    and this class makes that curve visible before a single dollar is spent."""

    def project_blended_cost_per_query(self, tiers: list[TrafficTier]) -> float:
        total_share = sum(t.share_of_traffic for t in tiers)
        if abs(total_share - 1.0) > 1e-6:
            raise ValueError(f"traffic shares must sum to 1.0, got {total_share}")
        return sum(t.share_of_traffic * t.cost_per_query for t in tiers)

    def project_monthly_cost(self, tiers: list[TrafficTier], monthly_query_volume: int) -> dict:
        blended = self.project_blended_cost_per_query(tiers)
        by_tier = {
            t.name: t.share_of_traffic * monthly_query_volume * t.cost_per_query
            for t in tiers
        }
        return {
            "blended_cost_per_query": blended,
            "total_monthly_cost": blended * monthly_query_volume,
            "cost_by_tier": by_tier,
        }
```

```python
# FILE: src/test_blended_cost_projector.py
# STATUS: new file (Module 45)

from blended_cost_projector import BlendedCostProjector, TrafficTier


def main():
    projector = BlendedCostProjector()

    # A realistic distribution: most traffic is simple, a small tail is complex
    tiers = [
        TrafficTier("simple", share_of_traffic=0.80, cost_per_query=0.001),
        TrafficTier("medium", share_of_traffic=0.15, cost_per_query=0.01),
        TrafficTier("complex", share_of_traffic=0.05, cost_per_query=0.15),
    ]

    projection = projector.project_monthly_cost(tiers, monthly_query_volume=1_000_000)

    # Even though "complex" is only 5% of traffic, it should dominate total spend --
    # this is exactly the insight a single blended average hides.
    assert projection["cost_by_tier"]["complex"] > projection["cost_by_tier"]["simple"]

    print(f"Blended cost/query: ${projection['blended_cost_per_query']:.5f}")
    for tier, cost in projection["cost_by_tier"].items():
        print(f"  {tier}: ${cost:,.2f}/month")
    print("Blended cost projector test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_blended_cost_projector.py
```
**The finding this test proves is usually the single most important insight
in a RAG cost review**: a small tail of complex, agentic, verified queries
frequently accounts for the majority of total spend even at a small
percentage of traffic — meaning cost optimization effort is almost always
better spent making Module 26's complexity-ladder routing *more accurate*
(fewer queries misclassified as needing the expensive path) than
squeezing marginal savings out of the already-cheap simple-query path.

## 4. The caching leverage point — and why cache hit rate is a financial metric

Module 19 and Module 22 built caching for latency and freshness reasons.
**It is also, often, the single highest-leverage cost lever available**: a
cache hit costs approximately nothing compared to a full pipeline execution
— for FAQ-shaped traffic with high query repetition, a well-tuned semantic
cache (Module 19's `secure_cache.py`, Module 22's `knowledge_cache.py`) can
cut blended cost substantially, because it removes the majority of
repeated, simple queries from the cost equation entirely rather than merely
routing them to a cheaper tier.

```python
# FILE: src/cache_roi_calculator.py
# STATUS: new file (Module 45)

class CacheROICalculator:
    """Quantifies caching's financial return — turning knowledge_cache.py's
    (Module 22) hit/miss behavior into a dollar figure, so the team tuning
    cache TTLs and invalidation rules (Module 22 sections 5-6) can see the
    actual cost impact of a given hit rate, not just a latency number."""

    def net_savings(self, monthly_query_volume: int, cache_hit_rate: float,
                     avg_uncached_cost: float, cache_infrastructure_cost_per_month: float) -> dict:
        cache_hits = monthly_query_volume * cache_hit_rate
        cache_misses = monthly_query_volume * (1 - cache_hit_rate)

        cost_without_cache = monthly_query_volume * avg_uncached_cost
        cost_with_cache = (cache_misses * avg_uncached_cost) + cache_infrastructure_cost_per_month

        return {
            "cost_without_cache": cost_without_cache,
            "cost_with_cache": cost_with_cache,
            "net_savings": cost_without_cache - cost_with_cache,
            "cache_hits": cache_hits,
        }
```
**The threshold this reveals concretely**: below a certain hit rate, cache
infrastructure cost can exceed its savings — making the cache a net cost,
not a net benefit. This is exactly why Module 22's freshness-vs-cache
tradeoff (aggressive invalidation for correctness vs. longer TTLs for hit
rate) is a genuine economic decision, not just a correctness one — a
knowledge domain that changes so often the cache rarely gets a chance to
serve a hit before invalidation may not be worth caching at all.

## 5. Build vs. buy — a structured framework, not a preference

Nearly every component this course has built has a commercial alternative:
managed vector databases instead of Module 3's self-hosted index, hosted
reranking APIs instead of Module 7's self-hosted cross-encoder, managed
evaluation platforms instead of Module 15's `eval_framework.py`. **The
decision should never default to either extreme** — "build everything for
control" and "buy everything to move fast" are both failure modes when
applied uniformly across a system whose components have genuinely different
strategic weight.

```python
# FILE: src/build_vs_buy_framework.py
# STATUS: new file (Module 45)

from dataclasses import dataclass
from enum import Enum


class Recommendation(Enum):
    BUY = "buy"
    BUILD = "build"
    HYBRID = "hybrid"   # buy the commodity layer, build the differentiating layer on top


@dataclass
class ComponentAssessment:
    component_name: str
    is_core_differentiator: bool       # does this component define the product's competitive edge?
    switching_cost_if_wrong: str        # "low" | "medium" | "high"
    commercial_maturity: str             # "immature" | "adequate" | "mature"
    total_cost_of_ownership_build: float  # engineering time, amortized, monthly
    total_cost_of_ownership_buy: float     # vendor cost, monthly


class BuildVsBuyFramework:
    """The core principle: BUY commodity infrastructure regardless of cost
    difference, because engineering time spent re-implementing a solved
    problem is a strategic loss even when it's technically cheaper on paper.
    BUILD (or heavily customize) whatever component is the actual source of
    the system's competitive advantage — reranking tuned on YOUR click data,
    a retrieval strategy tuned on YOUR query distribution, verification
    logic tuned on YOUR risk profile — because those are exactly the
    components no vendor can differentiate FOR you."""

    def recommend(self, assessment: ComponentAssessment) -> tuple[Recommendation, str]:
        if assessment.is_core_differentiator:
            if assessment.commercial_maturity == "mature":
                return (Recommendation.HYBRID,
                        "Core differentiator, but mature commercial options exist — "
                        "buy the commodity base layer, build custom logic on top of it.")
            return (Recommendation.BUILD,
                    "Core differentiator with no adequate commercial substitute — build and own it.")

        if assessment.commercial_maturity == "immature":
            return (Recommendation.BUILD,
                    "Non-differentiating, but no mature vendor option exists yet — build a minimal version.")

        if assessment.switching_cost_if_wrong == "high":
            return (Recommendation.HYBRID,
                    "Non-differentiating and mature market, but high lock-in risk — "
                    "buy with an abstraction layer that preserves an exit path.")

        return Recommendation.BUY, "Non-differentiating, mature market, low switching risk — buy outright."
```

```python
# FILE: src/test_build_vs_buy_framework.py
# STATUS: new file (Module 45)

from build_vs_buy_framework import BuildVsBuyFramework, ComponentAssessment, Recommendation


def main():
    framework = BuildVsBuyFramework()

    # Vector database: commodity infrastructure, mature market, not a
    # differentiator for most companies -> BUY.
    vector_db = ComponentAssessment("vector_database", is_core_differentiator=False,
                                     switching_cost_if_wrong="medium", commercial_maturity="mature",
                                     total_cost_of_ownership_build=15000, total_cost_of_ownership_buy=4000)
    rec, reason = framework.recommend(vector_db)
    assert rec == Recommendation.BUY

    # Domain-specific reranking tuned on proprietary click/relevance data:
    # this IS the differentiator -> BUILD, even though it costs more upfront.
    custom_reranker = ComponentAssessment("domain_reranker", is_core_differentiator=True,
                                           switching_cost_if_wrong="high", commercial_maturity="adequate",
                                           total_cost_of_ownership_build=40000, total_cost_of_ownership_buy=10000)
    rec, reason = framework.recommend(custom_reranker)
    assert rec == Recommendation.BUILD

    print("Build vs buy framework test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_build_vs_buy_framework.py
```
**Note what this framework deliberately does not do**: it doesn't compare
`total_cost_of_ownership_build` against `total_cost_of_ownership_buy` as the
primary decision input. Raw cost comparison is a trap here — a
differentiating component is worth building even at a higher direct cost,
because its value isn't measured in engineering-hours saved, it's measured
in competitive advantage the commercial alternative structurally cannot
provide (since, by definition, competitors have access to the same
commercial product).

## 6. Cost as a first-class constraint in the architecture decision — closing the loop to Modules 23 and 26

This module's cost model isn't a separate concern from architecture — it's
the concrete number Module 26 §1's requirement matrix left as a placeholder
(`Cost: <$0.03/query`) and Module 23 §5's optimization problem left
symbolic (`Cost ≤ C`). With `QueryCostEstimator` and
`BlendedCostProjector` in hand, that constraint becomes checkable *before*
a system design is committed to, not discovered after the first production
invoice: run the projected traffic distribution through the cost model for
each candidate architecture level on Module 26's complexity ladder, and the
requirement matrix's cost constraint becomes a genuine filter on which
architecture levels are even eligible — exactly the same role Module 32
§10's deployment gate plays for quality, now applied to the budget axis.

## 7. What this module adds, precisely

Nothing in Modules 1–44 is replaced. Every module that mentioned cost as a
constraint — Module 19's performance budgets, Module 23's optimization
problem, Module 25's candidate-budget tradeoffs, Module 26's requirement
matrix — was gesturing at the model this module actually builds: a
per-stage cost breakdown that shows where money goes rather than one
average that hides it, a traffic-weighted blended projection that reveals
which query tier actually dominates spend, a cache ROI calculation that
turns Module 22's freshness-vs-hit-rate tradeoff into a dollar figure, and a
build-vs-buy framework whose central principle — buy commodity
infrastructure regardless of raw cost comparison, build only genuine
competitive differentiators — keeps engineering effort pointed at the parts
of the system that actually matter to the business, rather than
re-implementing solved problems or outsourcing the parts that define the
product's edge.
