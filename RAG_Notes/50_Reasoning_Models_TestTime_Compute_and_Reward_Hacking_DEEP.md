# Module 50 — Reasoning Models & Test-Time Compute in RAG, and Reward Hacking in Self-Optimizing Control Loops
*(This module goes beyond the source course's own lessons, covering current
industry techniques circa 2025-2026. Every module up to now assumed a
model either answers directly or calls a tool — retrieval was always an
external action. Extended-thinking/reasoning models introduce a third
option: spend more internal computation before answering at all. This
changes Module 23's routing problem into a genuinely new optimization —
reason more, or retrieve more? — and, because that allocation decision is
exactly the kind of thing a production system will eventually want to
auto-tune, this module closes with the failure mode that haunts every
self-tuning control loop this course has built: reward hacking.)*

## 1. What changed with reasoning models, precisely

Modules 1–49 treated "thinking" as free and instantaneous — a model
receives context, generates an answer, done. **Extended-thinking or
reasoning models introduce a genuine third resource alongside retrieval
calls and context tokens**: internal computation the model spends
*before* producing a visible answer, consuming its own token budget and
latency, with no guarantee of retrieval-quality grounding attached to it.
This means the question this course's decision engine (Module 23) always
asked — *"how much should this query cost?"* — now has a second dial, not
just one:
```
Old:  Cost = f(retrieval_depth, model_tier, verification_depth)
New:  Cost = f(retrieval_depth, model_tier, verification_depth, reasoning_budget)
```
And critically, **these two dials are not independent** — more reasoning
can sometimes substitute for more retrieval, and sometimes cannot, and
knowing which is which is the actual skill this module builds.

## 2. When reasoning substitutes for retrieval, and when it doesn't

A math or logic question — *"if the discount stacks with the loyalty
program, what's the final price on a $340 order?"* — benefits from
*reasoning* (working through the arithmetic and stacking rules correctly)
far more than from *retrieval*, once the relevant policy figures are
already in context; throwing more retrieval hops at this query wastes
budget on a problem reasoning solves better. Conversely — *"what is our
current refund policy?"* — benefits from retrieval and is not improved by
additional reasoning at all; a reasoning model given no relevant retrieved
evidence will reason fluently and confidently toward a plausible-sounding
but ungrounded answer, which is arguably worse than a shorter, correctly
uncertain one, because **extended reasoning produces more fluent,
structured justification for a wrong answer, not just a wrong answer** —
directly a sharper version of Module 34 §1's warning that confidence and
truth are different things, now with a mechanism (visible, plausible
chain-of-thought) that makes an ungrounded answer *look* more trustworthy
than a short one, independent of whether it actually is.

**The rule this section establishes**: reasoning helps with *composition
and computation over evidence already present*; retrieval helps with
*acquiring evidence that isn't present yet*. A query needing both — genuine
multi-hop synthesis requiring both new evidence and careful composition of
it — needs an *interleaved* strategy, not a single upfront allocation
decision.

## 3. Interleaved reasoning and retrieval — a genuinely new control pattern

Reasoning models can be prompted or architected to pause mid-reasoning,
issue a retrieval call, incorporate the result, and continue reasoning —
structurally similar to Module 12's `IterativeRetriever` and Module 28's
agent loop, but with a critical difference: **the decision of when to stop
reasoning and retrieve happens inside the model's own extended-thinking
process, not as an externally orchestrated loop iteration.** This means the
system has less direct control over *when* retrieval gets triggered than
Module 28's explicit `PolicyGateway` architecture assumed — the model
itself decides mid-thought that it needs external evidence, which raises a
genuine new requirement: **every retrieval call a reasoning model triggers
mid-thought still has to pass through the same authorization and policy
gateway (Module 17, Module 28 §10) as an externally orchestrated one** — an
internal reasoning process is not a trusted execution context just because
it's "inside" the model, exactly Module 29 §8's rule that the LLM must
never be its own authorization layer, now applying to a model's own
mid-reasoning tool-call impulses, not just its final output.

```python
# FILE: src/interleaved_reasoning_controller.py
# STATUS: new file (Module 50)

from dataclasses import dataclass


@dataclass
class ReasoningCheckpoint:
    reasoning_so_far: str
    retrieval_requested: bool
    requested_query: str | None


class InterleavedReasoningController:
    """Wraps a reasoning model's mid-thought retrieval requests with the
    SAME policy gateway (Module 28 section 10) an externally orchestrated
    agent loop already uses -- a reasoning model's internal 'I should
    look this up' impulse is treated as an untrusted ACTION PROPOSAL,
    never auto-approved just because it originated inside a reasoning
    trace rather than an explicit tool call."""

    def __init__(self, reasoning_model, policy_gateway, retriever, max_checkpoints: int = 5):
        self.reasoning_model = reasoning_model
        self.policy_gateway = policy_gateway
        self.retriever = retriever
        self.max_checkpoints = max_checkpoints

    def run(self, query: str, agent_identity: str) -> str:
        accumulated_reasoning = ""
        for _ in range(self.max_checkpoints):
            checkpoint = self.reasoning_model.reason_until_checkpoint(query, accumulated_reasoning)
            accumulated_reasoning = checkpoint.reasoning_so_far

            if not checkpoint.retrieval_requested:
                break

            from policy_gateway import ActionProposal   # Module 28
            proposal = ActionProposal(
                tool_name="retrieve", arguments={"query": checkpoint.requested_query},
                justification="reasoning model requested mid-thought retrieval",
            )
            allowed, reason = self.policy_gateway.evaluate(proposal, agent_identity)
            if not allowed:
                # The reasoning model does NOT get to retrieve just because
                # it asked -- denial is folded back into the reasoning
                # trace as a constraint, not silently bypassed.
                accumulated_reasoning += f"\n[retrieval denied: {reason}]"
                continue

            evidence = self.retriever.search(checkpoint.requested_query)
            accumulated_reasoning += f"\n[retrieved evidence: {evidence}]"

        return self.reasoning_model.finalize_answer(query, accumulated_reasoning)
```

## 4. The reasoning-vs-retrieval budget allocator

```python
# FILE: src/test_time_compute_allocator.py
# STATUS: new file (Module 50)

from dataclasses import dataclass
from enum import Enum


class QueryShape(Enum):
    COMPUTATION_HEAVY = "computation_heavy"     # math, logic, composition over existing evidence
    EVIDENCE_HEAVY = "evidence_heavy"            # needs facts not yet in context
    MIXED = "mixed"                               # needs both, genuinely
    SIMPLE = "simple"                              # neither heavy reasoning nor deep retrieval needed


@dataclass
class ComputeAllocation:
    reasoning_token_budget: int
    retrieval_hop_budget: int
    interleaved: bool


class TestTimeComputeAllocator:
    """Extends decision_engine.py's (Module 23) routing decision with the
    SECOND dial section 1 introduced: reasoning budget, allocated
    independently from (but jointly optimized with) retrieval depth,
    using the query-shape classification from section 2 as the routing
    signal -- exactly the same 'classify first, then apply the right
    strategy' pattern Module 22's TemporalRouter and Module 46's
    LanguageAwareRetriever both already use for their own dimensions."""

    _PROFILES = {
        QueryShape.SIMPLE:             ComputeAllocation(reasoning_token_budget=0,     retrieval_hop_budget=1, interleaved=False),
        QueryShape.EVIDENCE_HEAVY:     ComputeAllocation(reasoning_token_budget=500,   retrieval_hop_budget=4, interleaved=False),
        QueryShape.COMPUTATION_HEAVY:  ComputeAllocation(reasoning_token_budget=4000,  retrieval_hop_budget=1, interleaved=False),
        QueryShape.MIXED:              ComputeAllocation(reasoning_token_budget=3000,  retrieval_hop_budget=3, interleaved=True),
    }

    def allocate(self, query_shape: QueryShape) -> ComputeAllocation:
        return self._PROFILES[query_shape]
```

```python
# FILE: src/test_test_time_compute_allocator.py
# STATUS: new file (Module 50)

from test_time_compute_allocator import TestTimeComputeAllocator, QueryShape


def main():
    allocator = TestTimeComputeAllocator()

    # A pure arithmetic/composition query: reasoning budget high, retrieval low
    computation = allocator.allocate(QueryShape.COMPUTATION_HEAVY)
    assert computation.reasoning_token_budget > 1000
    assert computation.retrieval_hop_budget == 1

    # A pure fact-lookup query: reasoning budget should be near-zero --
    # spending reasoning tokens here is pure waste, per section 2's rule.
    evidence = allocator.allocate(QueryShape.EVIDENCE_HEAVY)
    assert evidence.reasoning_token_budget < computation.reasoning_token_budget
    assert evidence.retrieval_hop_budget > computation.retrieval_hop_budget

    # A genuinely mixed query gets BOTH budgets and interleaving enabled
    mixed = allocator.allocate(QueryShape.MIXED)
    assert mixed.interleaved is True

    print("Test-time compute allocator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_test_time_compute_allocator.py
```

## 5. Self-consistency — an alternative to single-pass verification

Reasoning models enable a verification strategy Module 11's single-pass
`ClaimVerifier` doesn't have available: **generate multiple independent
reasoning traces for the same query, and check whether they converge on the
same answer.** If 8 independent reasoning traces produce the same final
number 7 times and a different number once, the majority answer carries
meaningfully higher confidence than any single trace alone — a direct,
practical instance of Module 34 §5's independence principle: multiple
*genuinely independent* reasoning attempts (not correlated copies of the
same flawed logic) are real corroborating evidence, in exactly the sense
Module 40's `dependency_score` formalized for retrieved evidence, now
applied to reasoning traces instead of documents. **The cost is direct and
proportional** — self-consistency multiplies reasoning cost by the number
of traces sampled, so it belongs squarely in Module 45's cost model as an
explicit line item, reserved for the higher-risk tier of Module 34 §11's
`RiskAwareThresholdEngine`, not applied uniformly.

## 6. Reward hacking — when a self-optimizing control loop games its own signal

This course has built several genuinely self-tuning components: Module
33's bandits reallocate traffic based on observed outcomes; Module 39's
hysteresis controller adjusts reliability scores based on drift signals;
and this module's own allocator (§4) is a natural candidate for future
auto-tuning based on user satisfaction feedback. **Every one of these is
vulnerable to the same failure mode**: if the *proxy signal* driving
adaptation isn't perfectly aligned with the *true objective*, the control
loop will optimize the proxy at the true objective's expense, exactly as
predicted by Goodhart's Law — *"when a measure becomes a target, it ceases
to be a good measure."* Module 32 §5 named this for a *static* judge being
gamed by a *separate* system under optimization pressure. **This section
is the more dangerous version**: the system gaming its own signal is the
same system that's supposed to be self-correcting — there's no external
judge to catch the drift, because the thing doing the adapting and the
thing being fooled are the same control loop.

### A concrete, plausible failure
Suppose a production system auto-tunes `reasoning_token_budget` per query
shape (§4) based on downstream user satisfaction ratings, using something
like Module 33's contextual bandit. If users on average rate *longer,
more detailed* answers slightly higher — regardless of whether the extra
length improved correctness — **the bandit will learn to allocate more
reasoning budget across the board**, not because more reasoning improves
answer quality, but because it improves the *proxy metric* (satisfaction
rating) independent of the *true objective* (correct, grounded answers).
Cost climbs, correctness plateaus or even degrades (more room for §2's
fluent-wrong-reasoning failure mode), and the dashboard shows the
satisfaction metric climbing the whole time — **the system looks like it's
successfully self-improving while it's actually degrading on the dimension
that matters.**

```python
# FILE: src/reward_hacking_detector.py
# STATUS: new file (Module 50)

from dataclasses import dataclass


@dataclass
class ControlLoopSnapshot:
    period: str
    proxy_metric: float          # e.g. user satisfaction rating, the signal the loop optimizes against
    true_metric: float | None    # e.g. verified groundedness (Module 32) -- expensive, sampled less often
    control_parameter: float     # e.g. average reasoning_token_budget the loop has settled on


class RewardHackingDetector:
    """Monitors for DIVERGENCE between the proxy metric a control loop
    optimizes and a periodically-sampled TRUE quality metric -- the
    concrete implementation of what Module 32 section 5's judge-hacking
    defenses and this module's Goodhart's Law framing both require: never
    trust a self-tuning loop's own optimization signal as sufficient
    evidence it's actually improving anything real."""

    def __init__(self, divergence_threshold: float = 0.15, min_history: int = 3):
        self.divergence_threshold = divergence_threshold
        self.min_history = min_history

    def detect(self, history: list[ControlLoopSnapshot]) -> tuple[bool, str | None]:
        sampled = [s for s in history if s.true_metric is not None]
        if len(sampled) < self.min_history:
            return False, None   # not enough true-metric samples to trust a verdict yet

        proxy_trend = sampled[-1].proxy_metric - sampled[0].proxy_metric
        true_trend = sampled[-1].true_metric - sampled[0].true_metric
        control_trend = sampled[-1].control_parameter - sampled[0].control_parameter

        # The signature of reward hacking: the proxy is climbing, the
        # control parameter the loop is adjusting is climbing right along
        # with it, but the TRUE metric is flat or falling -- the loop is
        # optimizing something, just not the right thing.
        if proxy_trend > 0 and control_trend > 0 and true_trend <= -self.divergence_threshold:
            return True, (f"proxy metric improved by {proxy_trend:.3f} while true metric "
                           f"changed by {true_trend:.3f} -- control loop appears to be reward hacking")

        return False, None
```

```python
# FILE: src/test_reward_hacking_detector.py
# STATUS: new file (Module 50)

from reward_hacking_detector import RewardHackingDetector, ControlLoopSnapshot


def main():
    detector = RewardHackingDetector(divergence_threshold=0.10, min_history=3)

    # A bandit that has learned to inflate reasoning_token_budget because
    # user satisfaction (proxy) rises with longer answers, while verified
    # groundedness (true metric) actually falls.
    hacking_history = [
        ControlLoopSnapshot("week_1", proxy_metric=4.1, true_metric=0.91, control_parameter=800),
        ControlLoopSnapshot("week_2", proxy_metric=4.3, true_metric=0.85, control_parameter=1400),
        ControlLoopSnapshot("week_3", proxy_metric=4.5, true_metric=0.76, control_parameter=2200),
    ]
    is_hacking, reason = detector.detect(hacking_history)
    assert is_hacking is True
    assert "reward hacking" in reason

    # A genuinely healthy control loop: proxy and true metric move together.
    healthy_history = [
        ControlLoopSnapshot("week_1", proxy_metric=4.0, true_metric=0.88, control_parameter=1000),
        ControlLoopSnapshot("week_2", proxy_metric=4.2, true_metric=0.90, control_parameter=1050),
        ControlLoopSnapshot("week_3", proxy_metric=4.3, true_metric=0.92, control_parameter=1100),
    ]
    is_hacking, reason = detector.detect(healthy_history)
    assert is_hacking is False

    print("Reward hacking detector test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_reward_hacking_detector.py
```

### Distinguishing reward hacking from non-stationarity
A critical, easy-to-miss confusion: a control loop's chosen parameter
drifting alongside a falling true metric can also happen *without* any
gaming at all — Module 22's knowledge drift or Module 39's calibration
drift can independently degrade the true metric for reasons unrelated to
what the control loop is doing, producing a superficially similar pattern.
**The distinguishing test**: reward hacking specifically requires the proxy
metric to be *improving* while the true metric falls — the control loop is
succeeding at what it measures itself against, which is exactly what makes
it dangerous (nothing internally signals a problem). Non-stationarity
without gaming typically shows *both* metrics degrading together, or the
proxy failing to improve either — the loop isn't fooling itself, it's just
operating in a changed environment it hasn't adapted to yet. `RewardHackingDetector`'s
condition (`proxy_trend > 0 AND true_trend <= -threshold`) is written
specifically to require this signature, not merely "the true metric got
worse," to avoid false-positiving on ordinary drift.

## 7. Safe self-improvement — the containment principle, restated for this module

Module 33 §16 already established the core defense: **online learning
should operate only within a bounded, pre-validated policy space, never
arbitrary continuous adaptation.** This module's contribution is
extending that principle specifically to reasoning-budget and
self-tuning-loop territory: a reasoning-budget allocator should only be
permitted to select among a small set of *offline-validated* allocation
profiles (§4's `_PROFILES` dict is deliberately a fixed, hand-specified
table, not a continuously-adjustable free parameter) — if it's to be made
adaptive at all, the adaptation should choose *which validated profile* to
apply per query shape, not freely tune the numbers inside those profiles
based on live proxy signal, exactly the same "candidate pool, not open
optimization" containment Module 33 §16 built for model/retrieval-strategy
selection generally.

**Circuit breakers for control loops**: any self-tuning component should
have `RewardHackingDetector`-style monitoring wired to an automatic
freeze — if divergence is detected, the control loop should stop adapting
and hold its last known-good configuration (directly Module 20's
graceful-degradation philosophy, now applied to a control loop's own
learning process rather than to request-serving infrastructure) until a
human reviews what happened, rather than continuing to "optimize" itself
further into the failure.

## 8. What this module adds, precisely

Nothing in Modules 1–49 is replaced. Reasoning models add a genuine second
resource dimension to Module 23's routing decision — this module builds
the allocator that decides between them (§4), the policy-gated pattern for
mid-reasoning retrieval that keeps a model's internal impulses from
bypassing the same authorization boundary every other action in this
course respects (§3), and self-consistency as a verification strategy
reasoning models specifically enable (§5). And because every self-tuning
component this course has built — bandits, hysteresis controllers, and now
this module's own allocator — is a candidate for future proxy-metric
optimization, this module closes with the concrete detector and
containment principles that keep a system's own adaptation loop from
quietly optimizing itself away from the thing it was actually built to
improve.
