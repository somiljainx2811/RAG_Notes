# Module 33 — RAG Causal Inference & Advanced Experimentation: A/B Testing, Sequential Analysis & Adaptive Traffic Allocation
*(Source: L88. Module 15's regression suite answers "did this change hurt
quality on our benchmark?" This module answers a genuinely different, harder
question: "did this change actually *cause* the improvement we observed in
production, or did something else change at the same time?" It builds the
statistical machinery — randomization, sequential testing, variance
reduction, bandits, causal graphs — that separates a real effect from a
coincidence, and the control-plane architecture that makes running these
experiments safely at scale possible.)*

## 1. Correlation is not causation — the problem this whole module solves

Suppose accuracy was 89% before a new RAG version deployed and 93% after. It
is tempting to conclude *"new RAG version → +4% accuracy."* **This
conclusion is not justified.** Other things changed at the same time: new
traffic, new documents, a different query distribution, possibly a different
model provider. `Observed improvement ≠ Causal improvement` — and every
technique in this module exists to close that gap.

## 2. The counterfactual problem

Causal inference asks a deeper question than "did the metric change": *what
would have happened to the same request if it had received the other
system?* For a request `x`: `Y(1) = outcome if candidate receives x`,
`Y(0) = outcome if baseline receives x`. **We can only ever observe one of
these for any single request** — the same request cannot simultaneously be
answered by both live systems in the ordinary case. The missing outcome is
the **counterfactual**, and it's fundamentally unobservable for any
individual request; every method in this module is a different strategy for
estimating it in aggregate anyway.

## 3. Randomization solves the core problem

The cleanest solution: randomly assign incoming requests to baseline or
candidate.
```
Incoming Request → Randomizer → {Baseline (A), Candidate (B)}
```
If assignment is genuinely random and the sample is sufficiently large, user
characteristics, query characteristics, and traffic patterns should be
approximately balanced across the two groups — so the difference in observed
outcomes becomes a credible estimate of the treatment effect, without
needing to observe the impossible counterfactual for any individual request.
This is why randomized A/B testing, not simply comparing before/after
metrics, is the default gold standard whenever it's available.

## 4. A/B testing basics — absolute vs. relative improvement

Given `A: 9,100/10,000 correct = 91.0%` and `B: 9,400/10,000 correct =
94.0%`: `Absolute improvement = 94.0% − 91.0% = +3 percentage points`;
`Relative improvement = (94 − 91) / 91 ≈ 3.30%`. **These communicate
genuinely different things and both should be reported** — a
+3-point absolute gain sounds substantial; on a metric already near 91%, a
+3.3% relative gain is a meaningful chunk of the remaining error, which is
often the more useful framing for comparing improvements across metrics with
different baselines.

But a raw percentage difference alone still doesn't answer the questions
that actually matter: **is +3 statistically significant? how large is the
uncertainty? is the improvement practically meaningful? did any important
slice regress?** — the rest of this module builds the machinery to answer
each of those.

## 5. Experiment unit — what exactly gets randomized

A critical design decision, easy to get wrong: possible units include
request, session, user, tenant, conversation, document, or region.
**Request-level randomization** may be fine for stateless tasks, but for
conversational or memory-bearing systems, **user- or session-level
randomization is safer** — otherwise a single conversation can experience
`Turn 1 → A, Turn 2 → B, Turn 3 → A`, which can contaminate behavior in ways
that make the comparison meaningless.

### Experiment interference — a genuinely new problem introduced by Module 31's memory
This becomes especially important once agents have persistent memory
(Module 31). If a user assigned to variant A causes system A to write
memory, and that same user is later routed to variant B, **B now receives
memory that A produced** — the treatment has contaminated the outcome
through a channel outside the metric being measured:
```
A treatment → memory mutation → B outcome
```
**Stateful RAG systems require experiment-aware state isolation** — a
variant-specific memory namespace, not a single shared memory store crossed
by multiple simultaneous experiments:
```
user_123 → experiment_842 → variant_B → memory_namespace_B
```
This prevents cross-treatment contamination, and it's a direct extension of
Module 31 §5's tenant-scoped memory security, now scoped by experiment
variant as an additional dimension.

### Stable assignment
A common implementation is deterministic hashing:
`bucket = hash(experiment_id + user_id) % 100`, with e.g. `0–49 → A,
50–99 → B`. The same user consistently receives the same treatment across
their entire session and across repeat visits, which is what makes
per-user or per-session randomization actually work in practice rather than
just in theory.

```python
# FILE: src/experiment_assignment.py
# STATUS: new file (Module 33)

import hashlib


class ExperimentAssignmentService:
    """Deterministic, stable bucketing — the same user always lands in the
    same variant for a given experiment, and different experiments running
    concurrently produce independent, uncorrelated bucketing for the same
    user (via the experiment_id in the hash input)."""

    def __init__(self, variants: dict[str, tuple[int, int]]):
        # variants: {"A": (0, 49), "B": (50, 99)} — inclusive bucket ranges
        self.variants = variants

    def assign(self, experiment_id: str, user_id: str) -> str:
        key = f"{experiment_id}:{user_id}".encode()
        bucket = int(hashlib.sha256(key).hexdigest(), 16) % 100
        for variant, (low, high) in self.variants.items():
            if low <= bucket <= high:
                return variant
        raise ValueError(f"bucket {bucket} not covered by any variant range")
```

```python
# FILE: src/test_experiment_assignment.py
# STATUS: new file (Module 33)

from experiment_assignment import ExperimentAssignmentService


def main():
    service = ExperimentAssignmentService({"A": (0, 49), "B": (50, 99)})

    # Stability: the same (experiment, user) pair always gets the same variant
    first = service.assign("exp_842", "user_123")
    second = service.assign("exp_842", "user_123")
    assert first == second

    # Independence: the same user in a DIFFERENT experiment isn't forced to
    # the same variant just because it matched in the first experiment
    other_experiment = service.assign("exp_991", "user_123")
    # (not asserted equal or unequal — just confirming it doesn't error and is deterministic)
    assert service.assign("exp_991", "user_123") == other_experiment

    print("Experiment assignment test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_experiment_assignment.py
```

## 6. Traffic allocation and guardrail metrics

Experiments should begin conservatively — `99% A / 1% B`, then `95%/5%`,
`90%/10%`, and eventually `50%/50%` if the candidate remains healthy — far
safer than immediately sending half of production traffic to an unvalidated
system. An experiment should **never optimize one metric in isolation**: a
candidate showing `accuracy +5%` alongside a silent regression in safety,
latency, or cost is not a win. **Guardrail metrics** — safety violation
rate, p95 latency, cost per query, abstention rate — must be monitored
alongside the primary metric, and a regression on any guardrail should be
able to halt the experiment regardless of how good the primary metric looks
(§13's kill switch is the mechanical enforcement of this).

## 7. Sequential testing — why naive peeking is dangerous

Traditional statistical tests assume a fixed sample size decided in
advance. Production experimentation naturally involves continuous incoming
traffic, and engineers repeatedly ask *"is it significant yet?"* If a
result is checked repeatedly and the experiment is stopped the *first* time
it crosses a conventional significance threshold, **the true false-positive
rate is inflated well above the nominal one** — with enough repeated
checks, a result that's actually pure noise will eventually cross a p<0.05
threshold just by chance, and stopping right there mistakes noise for a real
effect.
```
Hour 1 → not significant
Hour 2 → not significant
Hour 3 → significant     ← stopping here is the trap
Hour 4 → not significant
Hour 5 → significant
```
**Sequential testing methods are designed specifically for repeated
monitoring** — they define in advance *when, how often, and under what
statistical rule* results may be inspected, so that continuous monitoring
doesn't inflate the false-positive rate the way naive peeking does.
```
Traffic → Continuous Metrics → Sequential Statistical Test
                                     │
                          ┌──────────┼──────────┐
                          ▼          ▼          ▼
                       Continue   Promote   Stop/Rollback
```
This fits naturally into progressive delivery — an experiment doesn't need
to wait for a fixed sample size before making a defensible go/no-go call.

## 8. Bayesian experimentation, and frequentist vs. Bayesian

A Bayesian approach reframes the question: *given the observed data, what is
the probability that the candidate is actually better than the baseline?*
`P(candidate > baseline | data) = 0.97`, and decision rules can be phrased
directly in those terms — `Promote if P(improvement > threshold) > 0.99`,
`Rollback if P(regression > threshold) > 0.95` — often more intuitive for
operational decision-making than a p-value, because it directly answers the
question a decision-maker is actually asking.

Neither approach is universally superior. **Frequentist** methods emphasize
p-values, confidence intervals, and hypothesis tests; **Bayesian** methods
emphasize posterior distributions, probability of improvement, and expected
utility. A mature experimentation platform supports both, choosing based on
what the specific decision needs — a regulatory or scientific-publication
context often expects frequentist framing; an internal, fast-moving release
decision often benefits from the more directly actionable Bayesian framing.

## 9. Variance reduction — getting a significant result with less traffic

Production metrics are noisy, and RAG traffic is often highly heterogeneous
— *"what is the company name?"* and *"compare three historical policies,
identify contradictions, and determine which one governs today"* have
radically different inherent difficulty, and that difficulty variance
inflates the noise in any aggregate outcome metric, making real treatment
effects harder to detect.

**CUPED-style variance reduction** uses pre-treatment covariates — a user's
historical satisfaction, historical query complexity, historical usage — to
explain away some of that predictable variation before comparing groups:
```
Raw Outcome → Remove predictable variation → Adjusted Outcome
            → Smaller variance → Detect smaller effects
```
This can significantly reduce the traffic (and therefore the time) needed to
reach a statistically confident conclusion. **Query difficulty as a
covariate** is especially useful for RAG specifically: `query_length,
number_of_hops, retrieval_entropy, number_of_relevant_chunks, domain,
language, risk_level, historical_difficulty` are all reasonable candidates —
adjusting for them before comparing treatment and control isolates the
system's actual effect from the effect of simply having gotten an easier or
harder batch of queries in one arm by chance.

## 10. Heterogeneous treatment effects — the average can hide the real story

A candidate rarely improves every user or query type equally. An overall
`+2%` might decompose as `simple queries: +0.1%`, `complex queries: +8%`,
`multilingual: +10%`, `numeric: −3%` — **the average hides the important
story entirely**, and shipping based on the aggregate alone would both
under-credit a strong win on complex queries and silently ship a regression
on numeric ones.
```
                 Treatment Effect
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
    Simple          Complex       Multilingual
     +0.2%             +8%            +10%
```
This motivates computing not just `ATE` (Average Treatment Effect) but
`ATE(language), ATE(domain), ATE(query_type), ATE(risk_level),
ATE(complexity)` — the same slice-based diagnostic discipline `perf_timing`
(Module 19) and `failure_classifier` (Module 16) already apply to latency and
failures, now applied to causal treatment effect.

### Conditional deployment — experiments producing policies, not just winners
If a new retriever shows `+8% on complex queries` and `−1% on simple
queries`, the answer isn't "deploy everywhere" or "don't deploy" — it's
**conditional deployment**:
```python
if query_complexity > threshold:
    use_candidate_retriever()
else:
    use_baseline_retriever()
```
This is policy-based model routing, directly extending `decision_engine.py`
(Module 23) — and it means a well-designed experimentation program produces
*routing policies*, not merely a single global winner, extracting far more
value from an experiment than a binary ship/don't-ship decision would.

## 11. Multi-armed bandits — adaptive allocation instead of fixed 50/50

A/B testing typically holds allocation roughly fixed during the experiment.
**Bandits adapt allocation based on observed outcomes as the experiment
runs**: traffic starts `A: 33%, B: 33%, C: 33%`; if B performs better, it
shifts to `A: 20%, B: 60%, C: 20%`, and eventually `A: 10%, B: 80%, C: 10%`
— the system learns *while* serving live traffic, rather than waiting for a
fixed-duration experiment to conclude before reallocating anything.

**Why bandits are attractive for RAG**: experiments can be expensive, and if
candidate B is clearly superior partway through, continuing to waste half of
all traffic on the weaker arm A is wasteful — bandits reduce this **regret**
by shifting traffic toward promising variants as evidence accumulates. This
trades some statistical simplicity for adaptive optimization: the classic
**exploration vs. exploitation** tradeoff — explore uncertain candidates to
learn more, or exploit the currently-best candidate to maximize immediate
outcomes.

**Bandits are not always appropriate.** For high-risk RAG — financial
decisions, medical information, security workflows, authorization —
aggressive exploration of an unproven variant on live traffic may be
unacceptable regardless of potential upside; offline evaluation, shadow
testing (Module 22 §6), and a small controlled canary are preferable when
the cost of a bad outcome is high. **Risk determines experimentation
freedom** — this is the same risk-gated-approval principle Module 28 §5 and
Module 29 §10 established for agent tool access, now applied to how
aggressively an experimentation platform is allowed to explore.

**Contextual bandits** condition treatment selection on context — query
type, language, tenant, domain, risk — so the policy itself becomes
adaptive: `English + simple → model A`, `Japanese + complex → model C`,
`financial + high-risk → model B + verifier`. This moves experimentation
toward the same adaptive routing §10 introduced via conditional deployment,
but learned continuously rather than derived from a single completed
experiment's post-hoc analysis.

```python
# FILE: src/epsilon_greedy_bandit.py
# STATUS: new file (Module 33) — a minimal, transparent bandit; production
# systems typically use Thompson Sampling or UCB, but epsilon-greedy makes
# the explore/exploit tradeoff maximally explicit for learning purposes

import random


class EpsilonGreedyBandit:
    """Explores a random arm with probability epsilon, otherwise exploits
    the currently best-performing arm. Deliberately NOT used for high-risk
    domains per the risk-gating principle above — appropriate only for
    low-stakes traffic where continuous live exploration is acceptable."""

    def __init__(self, arms: list[str], epsilon: float = 0.1, seed: int = 0):
        self.arms = arms
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.counts = {arm: 0 for arm in arms}
        self.total_reward = {arm: 0.0 for arm in arms}

    def select_arm(self) -> str:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.arms)   # explore
        return max(self.arms, key=self._mean_reward)   # exploit

    def _mean_reward(self, arm: str) -> float:
        if self.counts[arm] == 0:
            return 0.0
        return self.total_reward[arm] / self.counts[arm]

    def update(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        self.total_reward[arm] += reward
```

```python
# FILE: src/test_epsilon_greedy_bandit.py
# STATUS: new file (Module 33)

from epsilon_greedy_bandit import EpsilonGreedyBandit


def main():
    bandit = EpsilonGreedyBandit(arms=["A", "B", "C"], epsilon=0.1, seed=1)

    # Simulate: B has a much higher true reward than A and C
    true_rewards = {"A": 0.5, "B": 0.9, "C": 0.5}
    for _ in range(500):
        arm = bandit.select_arm()
        # deterministic reward for reproducibility, standing in for a noisy real signal
        bandit.update(arm, true_rewards[arm])

    # After enough rounds, B should have received the most allocation
    assert bandit.counts["B"] > bandit.counts["A"]
    assert bandit.counts["B"] > bandit.counts["C"]
    print(f"Allocation after 500 rounds: {bandit.counts}")
    print("Epsilon-greedy bandit test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_epsilon_greedy_bandit.py
```

### The danger of adaptive allocation
Adaptive experiments create real statistical complexity: if traffic
allocation itself changes based on observed performance, then variant
assignment is no longer independent of outcomes, and **naive statistical
analysis (treating the data as if it came from fixed 50/50 randomization)
becomes invalid.** The experimentation engine must know the assignment
policy, the full allocation history, and the adaptation rules, and must use
estimators designed for adaptive data — this is not a minor technical
footnote, it's the difference between a defensible causal estimate and a
biased one that happens to look like ordinary A/B test output.

## 12. Factorial experimentation and interaction effects

When testing multiple changes simultaneously — a new retriever *and* a new
prompt — a **factorial design** tests all combinations rather than one
change at a time:
```
                 Retriever A    Retriever B
Prompt A            cell 1          cell 2
Prompt B            cell 3          cell 4
```
This reveals **interaction effects**: perhaps Retriever B only helps when
paired with Prompt B, and actually hurts with Prompt A — a result a
sequential "test the retriever, then separately test the prompt" approach
would never surface, because neither individual experiment holds the other
variable fixed at the *specific* value where the interaction matters. An
**experiment registry**, tracking which experiments are running
concurrently and on what traffic, needs to understand these interactions —
running two experiments that touch overlapping components without
accounting for potential interaction can invalidate both results
simultaneously.

## 13. Causal graphs, confounding, and observational methods

Beyond simple A/B comparison, a **causal graph** makes the full causal
structure explicit:
```
Embedding Model → Retrieval Quality → Evidence Quality → Answer Quality → User Satisfaction
Query Complexity → Retrieval Quality → Answer Quality
User Type → Query Complexity → Outcome
```
This diagram helps identify **confounders** (a variable influencing both
treatment assignment and outcome), **mediators** (a variable through which
treatment affects outcome), and **colliders** (a variable jointly influenced
by two others, which can introduce spurious correlation if incorrectly
conditioned on) — none of which are visible from a simple correlation table.

**Confounding, worked**: if a candidate system happens to be deployed mostly
to advanced users while baseline serves general users, and advanced users
naturally produce harder queries, then `system version` is correlated with
`user type`, and `user type → query difficulty → outcome` confounds any
simple comparison between the two systems — the observed difference could be
entirely explained by who used which system, not by which system is
actually better. **Randomization (§3) prevents most confounding by
construction** — this is the deepest reason randomized experiments are
preferred whenever they're available.

### When randomization isn't possible — observational methods
Sometimes historical deployment data exists without any randomized
assignment. Observational causal methods — **propensity scores, inverse
probability weighting, matching, doubly robust estimators** — attempt to
estimate a causal effect from this data, but they require materially
stronger, unverifiable assumptions than a randomized experiment does. **When
possible, randomize** — observational methods are a fallback, not a
preferred substitute.

**Difference-in-differences**: if only one region received a new RAG system,
compare the *change* in each region rather than the raw post-deployment
levels: `(RegionA_after − RegionA_before) − (RegionB_after − RegionB_before)`
— using Region B as a control for whatever else changed over time
(seasonality, external events) that would have affected both regions
regardless of the deployment.

**Interrupted time series**: analyze a single system's metric trajectory
before and after a system-wide change to estimate whether the intervention
shifted the *level* or the *trend* — useful specifically when individual
randomization is impossible because the change is inherently global (e.g. a
platform-wide model upgrade with no control group available at all).

**Synthetic controls**: for a region- or tenant-level change, construct a
weighted combination of untreated regions/tenants that closely approximates
the treated one's *pre-intervention* trajectory, then compare post-change
divergence between the real treated unit and this synthetic control — an
advanced technique for exactly the case where no natural control group
exists.

## 14. Causal evaluation of RAG components, mediation analysis, and causal debugging

Causal methods let you ask genuinely component-level questions rather than
only system-level ones: *does Retriever B improve final answer quality? does
reranking improve groundedness after controlling for retrieval recall? does
verification reduce hallucination without excessive abstention? does
persistent memory improve task success? does planning improve multi-hop
success enough to justify the added latency?* These are causal questions
about specific components, not just benchmark comparisons of whole
pipelines.

**Mediation analysis** decomposes *why* a component improves the system:
```
New Retriever → Better Evidence → Better Answer
```
Perhaps the retriever improves retrieval recall by +5%, which causes
groundedness to improve by +3%, which causes answer correctness to improve
by +2% — this chain explains *why* a component helps, not just *that* it
helps, which is far more actionable for deciding where to invest further
improvement effort.

**Causal debugging** turns this into a diagnostic technique. Instead of
"answer quality decreased," walk the causal chain explicitly: *did retrieval
change? did evidence quality change? did generation behavior change? did
verification behavior change?*
```
Root Cause → Intermediate Mechanism → Observed Failure
```
This is a materially more actionable framing than Module 16's failure
classification alone — it doesn't just attribute a failure to a stage, it
traces the causal mechanism connecting a specific upstream change to a
specific downstream symptom.

## 15. The online experimentation control plane

Putting the statistical machinery into a production system requires its own
control plane, structurally analogous to Module 23's platform control plane:
```
                    EXPERIMENT CONTROL PLANE
                              │
              ┌───────────────┼────────────────┐
              ▼               ▼                ▼
        Experiment      Assignment         Metrics
        Registry          Service           Stream
              │               │                │
              └───────────────┼────────────────┘
                              ▼
                       Statistical Engine
                              │
                  ┌───────────┼───────────┐
                  ▼           ▼           ▼
              Sequential    Bayesian    Causal
               Testing      Analysis    Analysis
                  │           │           │
                  └───────────┼───────────┘
                              ▼
                        Decision Engine
                              │
                    ┌─────────┴─────────┐
                    ▼                   ▼
                 Promote             Rollback
```
The **Assignment Service** must guarantee stable assignment, correct
bucketing, experiment isolation, tenant isolation, region constraints,
privacy, and auditability — `user_123, experiment_842 → bucket 73 →
treatment B` must be exactly reproducible. **Assignment audit** answers
*who was assigned, which variant, when, why, and under what experiment
version* — essential for debugging production behavior after the fact,
directly Module 24's reproducibility discipline applied to experiment
assignment specifically.

### Kill switches and automatic safety stops
Every online experiment needs a **kill switch** — if a candidate suddenly
produces security violations, massive latency, unexpected cost, or
incorrect answers, the experiment must be stoppable immediately. This can
and should be **automated**: `IF safety_violation_rate > threshold THEN
traffic_to_candidate = 0%` is strictly stronger than waiting for an engineer
to notice and intervene manually. **Sequential guardrails** monitor
continuously: `Candidate traffic → Safety metric → Sequential monitor →
{normal: continue, warning: reduce traffic, critical: rollback}` —
experimentation and reliability become tightly coupled, rather than
experimentation running as a separate concern from Module 20's reliability
monitoring.

### Adaptive canarying and multi-metric decisioning
Rather than a fixed `1% → 5% → 10% → 25% → 50%` progression, canary rollout
can be conditioned on evidence: strong positive evidence advances the
rollout faster, weak evidence holds at the current level, negative evidence
triggers rollback — an evidence-driven release controller rather than a
fixed timeline. And the promotion decision itself must weigh multiple
metrics jointly:
```
Decision = f(quality, safety, latency, cost, confidence, risk)
```
not `if quality > baseline: promote` — a candidate improving quality while
worsening latency and cost is not an unambiguous win, and the decision
engine needs to make that tradeoff explicit rather than defaulting to
promotion on a single improving metric.

## 16. Online learning must be constrained

A fully adaptive RAG system could, in principle, continuously modify its own
retrieval policy, routing, prompts, and model selection based on online
outcomes. **Unrestricted adaptation risks feedback loops, reward hacking
(Module 32 §5, now at the system-configuration level instead of the
answer-content level), population drift, and unstable behavior.** The fix:
online learning should operate only within a **bounded policy space** of
pre-approved candidate configurations, never arbitrary continuous change.

```
Candidate Pool: {RAG_A, RAG_B, RAG_C, RAG_D}
Production → Policy → Select validated candidate (never invent a new one online)
```
Every candidate in the pool must first pass **offline evaluation**, then
**shadow evaluation** (Module 22 §6), then **online experimentation** —
only validated candidates ever enter adaptive optimization. This closes the
loop back to Module 26 §10's reliability-aware architecture principle: an
online optimizer choosing among a small set of pre-validated, bounded
options is safe in a way an online optimizer with an unbounded configuration
space fundamentally is not.

## 17. The complete experimental lifecycle

```
Idea → Candidate Generation → Static Validation → Offline Evaluation
     → Regression Testing (Module 15) → Safety Testing (Module 29)
     → Shadow (Module 22 §6) → A/B Experiment → Sequential Analysis
     → Causal Estimate → Guardrail Check → Canary → Adaptive Promotion
     → Production → Failure Mining (Module 16) → New Candidate
```
This is the complete scientific-engineering loop, and every stage in it maps
to a component already built somewhere in this course — this module's
contribution is the statistical rigor (§7-§14) and the control-plane
architecture (§15-§16) that make the `A/B Experiment → Sequential Analysis
→ Causal Estimate` middle section trustworthy rather than a source of false
confidence.

## 18. The deeper lesson

This course started, in effect, with the question *"what is the best RAG
system?"* That question is incomplete. **The real production question is:
how do we reliably discover which system is better, under which conditions,
for which users, at what cost, and with what causal evidence?** Answering
that — not just building a better retriever or a better prompt — is what
requires an actual experimentation architecture: randomization to make
comparisons credible, sequential and Bayesian methods to make monitoring
honest, variance reduction and heterogeneous-effect analysis to make the
comparison sensitive to what actually matters, causal graphs to separate
real effects from confounding, and a control plane with kill switches and
bounded candidate pools to make running all of this safe on real production
traffic.
