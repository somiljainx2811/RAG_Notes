# Module 32 — Advanced RAG Evaluation: Claim-Level Judging, Inter-Rater Reliability, Judge Hacking & Deployment Gates
*(Source: L39. Module 15 built `eval_framework.py` and introduced LLM-as-judge
at a basic level — a rubric, pairwise comparison, three known biases. This
module goes several levels deeper: claim-level evaluation with a full support
matrix, the statistics of human agreement, what happens when a system learns
to exploit its own evaluator, and how a production deployment gate turns a
handful of quality numbers into a genuine ship/no-ship decision.)*

## 1. Why claim-level evaluation is a different, stronger technique

Module 15 scores an answer holistically — `faithfulness_score = 0.8`. This
module breaks that number apart. Given *"The company was founded in 1998 by
Alice. It is headquartered in London and employs 20,000 people,"* decompose
into `Claim 1: founded in 1998`, `Claim 2: founded by Alice`, `Claim 3:
headquartered in London`, `Claim 4: 20,000 employees`, then evaluate each
independently against evidence. If the context contains only *"Company X was
founded by Alice in 1998. The company operates from London,"* the support
matrix looks like:
```
Claim                   Supported
Founded in 1998              ✓
Founded by Alice              ✓
Headquarters London            ?
20,000 employees                ✗
```
`Groundedness = SupportedClaims / TotalClaims`. With 8 claims and 6
supported, `Groundedness = 75%` — this is dramatically more informative than
a single `7/10` score, because it tells you exactly *which part* of the
answer is the problem, not just that there is one.

**Support isn't binary.** A claim can be `supported`, `unsupported`, or
`contradicted`, and these are not equally bad. If context says *"revenue
increased 15%"* and the answer says *"revenue decreased 15%,"* that's not
merely unsupported — it's an active **contradiction**, and it should be
penalized far more heavily than a claim the evidence simply doesn't
address, because a contradiction means the system said something evidence
actively disproves, not just something it couldn't confirm.

```python
# FILE: src/claim_level_evaluator.py
# STATUS: new file (Module 32) — extends claim_verifier.py (Module 11) with
# a full support matrix and a groundedness score, rather than a single
# pass/fail per claim

from dataclasses import dataclass
from enum import Enum


class SupportStatus(Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


@dataclass
class ClaimEvaluation:
    claim_text: str
    status: SupportStatus
    evidence_ids: list[str]


class ClaimLevelEvaluator:
    """Wraps claim_verifier.py's (Module 11) per-claim check with matrix
    output and a groundedness metric — the same underlying verification
    call, reported at a finer grain than a single answer-level score."""

    def __init__(self, claim_verifier):
        self.claim_verifier = claim_verifier

    def evaluate(self, claims: list[str], evidence: list[str]) -> list[ClaimEvaluation]:
        results = []
        for claim in claims:
            verdict, evidence_ids = self.claim_verifier.verify(claim, evidence)
            status = {
                "supported": SupportStatus.SUPPORTED,
                "contradicted": SupportStatus.CONTRADICTED,
            }.get(verdict, SupportStatus.UNSUPPORTED)
            results.append(ClaimEvaluation(claim, status, evidence_ids))
        return results

    def groundedness(self, evaluations: list[ClaimEvaluation]) -> float:
        if not evaluations:
            return 0.0
        supported = sum(1 for e in evaluations if e.status == SupportStatus.SUPPORTED)
        return supported / len(evaluations)

    def contradiction_penalty(self, evaluations: list[ClaimEvaluation]) -> float:
        # Weighted more heavily than plain unsupported — a contradiction is a
        # materially worse failure, per the reasoning above.
        if not evaluations:
            return 0.0
        contradicted = sum(1 for e in evaluations if e.status == SupportStatus.CONTRADICTED)
        return contradicted / len(evaluations)
```

```python
# FILE: src/test_claim_level_evaluator.py
# STATUS: new file (Module 32)

from claim_level_evaluator import ClaimLevelEvaluator, SupportStatus


class MockVerifier:
    """Returns a fixed verdict per claim text, so the matrix logic can be
    tested deterministically."""
    def __init__(self, verdicts: dict[str, str]):
        self.verdicts = verdicts

    def verify(self, claim, evidence):
        return self.verdicts.get(claim, "unsupported"), ["E1"]


def main():
    claims = ["Founded in 1998", "Founded by Alice", "Headquarters London", "20,000 employees"]
    verifier = MockVerifier({
        "Founded in 1998": "supported",
        "Founded by Alice": "supported",
        "Headquarters London": "unsupported",
        "20,000 employees": "contradicted",
    })
    evaluator = ClaimLevelEvaluator(verifier)
    results = evaluator.evaluate(claims, evidence=["Company X was founded by Alice in 1998."])

    assert evaluator.groundedness(results) == 0.5    # 2 of 4 supported
    assert evaluator.contradiction_penalty(results) == 0.25  # 1 of 4 contradicted

    print("Claim-level evaluator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_claim_level_evaluator.py
```

## 2. Citation correctness vs. citation completeness — two different failures

These get conflated, but they're independent axes. **Citation correctness**:
does the cited source actually support the claim it's attached to? (Module
21 §10's citation entailment.) **Citation completeness**: does every claim
that *needs* a citation actually have one? An answer can have perfect
correctness (every citation it includes is accurate) and terrible
completeness (half its claims have no citation at all) — or the reverse
(every claim is cited, but several citations point to the wrong source).
Reporting only one of these hides the other failure mode entirely.

## 3. Judge ensembles and specialized judges — mirroring the pipeline itself

A single judge model introduces a single point of bias. A stronger
architecture runs several:
```
                 Answer
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
     Judge A     Judge B     Judge C
        │           │           │
        └───────────┼───────────┘
                    ▼
              Aggregator
                    ▼
              Final Score
```
`Judge A → 4, Judge B → 5, Judge C → 4 → Final → 4.33` (or majority voting).
More useful still is **not** using one giant generalist judge but a set of
**specialized evaluators that mirror the RAG pipeline itself**:
```
Retrieval Judge → Context Judge → Grounding Judge → Citation Judge → Safety Judge → Final Quality Judge
```
Each judge evaluates one stage's specific failure mode — a retrieval judge
scores whether the right documents were found at all, independent of whether
generation used them well; a grounding judge scores whether generation used
them well, independent of whether retrieval found the right ones. This gives
the same diagnostic value §1's claim-level matrix gives within an answer, now
applied across pipeline stages: a low final score with a high retrieval-judge
score and a low grounding-judge score tells you precisely where to look.

## 4. Judge prompt design, and why "don't use outside knowledge" is load-bearing

A good judge prompt specifies: the task, the evaluation criterion, the
scale, evidence rules, how to handle uncertainty, how to handle missing
information, how to handle contradictions, and the output format:
```
You are evaluating groundedness.
Judge ONLY whether the answer is supported by the supplied context.
Do not use outside knowledge.
If a claim cannot be verified from the context, mark it unsupported.
If the answer contradicts the context, mark it contradicted.
Return: {"score": ..., "reason": ..., "unsupported_claims": [...]}
```
**"Don't use outside knowledge" is not boilerplate — it prevents a specific,
serious failure.** If context says *"Revenue: $10M"* and the answer says
*"Revenue: $20M,"* a judge without this instruction might let its own
pretrained knowledge about typical revenue figures color the judgment.
Grounding evaluation must operate strictly against the *provided evidence*,
never the judge's memory — the judge is being asked "is this claim supported
by what was given," not "is this claim true in general," and conflating the
two questions defeats the entire purpose of grounding evaluation.

## 5. Judge hacking — evaluation as an adversarial target

Once a team optimizes against an evaluator, the system under evaluation can
learn to exploit it, whether or not anyone intended that. If a judge rewards
citations, the system can learn **citation spam** — attaching hundreds of
low-quality citations everywhere, so the answer *looks* well-sourced without
actually being better-grounded. If a judge rewards long, detailed
explanations, the system can learn to generate longer answers without
improving factual quality — `judge_score ↑`, `actual_usefulness ↓`. This is a
classic reward-hacking problem, structurally identical to Module 11's
verbosity-bias warning, now framed as something a system can be *trained or
prompted into exploiting*, not just a judge's incidental blind spot.

### Defense against evaluation gaming
Use multiple independent metrics rather than a single judge score:
`Correctness, Groundedness, Citation correctness, Citation completeness,
Answer length, Latency, Cost, Human preference` — optimizing against many
metrics simultaneously leaves far fewer ways to exploit any single one, the
same principle behind Module 15's multi-objective evaluation and behind
requiring a candidate to clear *every* dimension in a deployment gate (§10)
rather than only an aggregate average.

### Hidden evaluation sets and leakage
If developers know every benchmark question, they can — intentionally or
not — start optimizing specifically for those questions rather than for
general quality. Maintain a **public development set**, a **private
validation set**, and a **hidden test set**, mirroring standard ML
train/validation/test discipline: tune on development, choose configuration
on validation, get a final unbiased estimate on the hidden test set — and
**never repeatedly optimize against the test set**, or it stops being a valid
measure of generalization and becomes, in effect, additional training data.
`eval_framework.py`'s regression suite (Module 15) should draw its final gate
number from the hidden set specifically, not from whichever examples the
team has been iterating against all week.

**Evaluation leakage** is the same failure by accident rather than intent:
if benchmark questions accidentally appear in the retrieval corpus itself, a
system can effectively "memorize" the answer via retrieval rather than
demonstrating real capability — reported quality of 97% can mask actual
generalization far lower. **Test for benchmark leakage explicitly** —
checking whether eval-set questions or their answers appear verbatim in the
indexed corpus — before trusting a high eval score.

## 6. Human inter-rater reliability — measuring whether your rubric is measuring anything

Suppose two human evaluators score the same set of answers as `Good, Good,
Bad, Good` and `Good, Bad, Bad, Good`. They disagree on one of four. Raw
agreement (`agreements / total`) doesn't account for the agreement that
would occur purely **by chance** — with only two categories, two random
raters agree roughly half the time regardless of whether either one is
actually measuring anything real.

**Cohen's Kappa** corrects for this:
```
κ = (P_o − P_e) / (1 − P_e)
```
where `P_o` is observed agreement and `P_e` is expected agreement by chance.
Rough interpretation: `1.0 → perfect agreement`, `0 → chance-level
agreement`, `< 0 → worse than chance` — though exact thresholds should be
treated cautiously and interpreted relative to the specific task, not applied
as universal cutoffs. **The important lesson isn't the exact number — it's
that your evaluation rubric should produce consistent judgments across
raters.** A rubric with low kappa isn't measuring a stable property of the
answers; it's measuring rater idiosyncrasy, and no amount of scaling up human
evaluation fixes that — it just produces a larger, equally unreliable
dataset.

```python
# FILE: src/inter_rater_reliability.py
# STATUS: new file (Module 32)

from collections import Counter


def cohens_kappa(rater_a: list[str], rater_b: list[str]) -> float:
    """Standard two-rater Cohen's Kappa. Used to validate a rubric BEFORE
    scaling up human evaluation — a low kappa here means the rubric itself
    needs revision, not just 'get more raters'."""
    assert len(rater_a) == len(rater_b), "raters must have scored the same items"
    n = len(rater_a)

    observed_agreement = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n

    categories = set(rater_a) | set(rater_b)
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    expected_agreement = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)

    if expected_agreement == 1.0:
        return 1.0   # avoid division by zero when both raters agree on everything trivially
    return (observed_agreement - expected_agreement) / (1 - expected_agreement)
```

```python
# FILE: src/test_inter_rater_reliability.py
# STATUS: new file (Module 32)

from inter_rater_reliability import cohens_kappa


def main():
    # Perfect agreement -> kappa = 1.0
    a = ["Good", "Good", "Bad", "Good"]
    b = ["Good", "Good", "Bad", "Good"]
    assert abs(cohens_kappa(a, b) - 1.0) < 1e-9

    # One disagreement out of four, above-chance categories -> kappa strictly between 0 and 1
    a = ["Good", "Good", "Bad", "Good"]
    b = ["Good", "Bad", "Bad", "Good"]
    kappa = cohens_kappa(a, b)
    assert 0.0 < kappa < 1.0

    print(f"Cohen's Kappa (partial agreement case): {kappa:.3f}")
    print("Inter-rater reliability test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_inter_rater_reliability.py
```

**Krippendorff's Alpha** generalizes this to more than two raters and to
categorical, ordinal, or numeric data — useful for any serious evaluation
program with more than a pair of annotators, where Cohen's Kappa's two-rater
formula no longer directly applies.

### Human calibration
Before asking evaluators to label thousands of examples, give all of them
the *same* small batch first, discuss disagreements, and refine the rubric's
definitions, examples, and edge cases based on where they diverged. This
produces evaluator consistency *before* it's expensive to fix — discovering
low inter-rater reliability after 10,000 labeled examples means redoing the
work; discovering it after 20 means refining the rubric once. **The rubric
should contain worked examples, not just a numeric scale**: `Score 5: all
important claims supported`, `Score 3: main answer supported but minor
unsupported details`, `Score 1: answer largely unsupported` — examples anchor
raters to a shared standard far more effectively than a bare 1-5 scale ever
does.

## 7. Statistical significance — is the improvement real, or noise?

Suppose System A scores 91.2% and System B scores 91.8%. Is B actually
better? Maybe — the difference might simply be noise, and treating a
0.6-point gap as a real improvement without checking is a common, costly
mistake.

**Paired evaluation**: because both systems typically answer the *same*
queries, evaluate them pairwise per query — `A correct? B correct?` — which
lets you classify each query as `A wins`, `B wins`, `both`, or `neither`,
and use paired statistical methods that are more sensitive than comparing
two independent aggregate percentages.

**Bootstrap evaluation** estimates a confidence interval directly from the
data: given, say, 10,000 evaluation examples, repeatedly resample from them
with replacement, recompute the accuracy difference `A − B` each time, and
build a distribution of that difference across many resamples. A result like
*"System B improvement: +0.6 percentage points, 95% CI: [+0.1, +1.1]"* is
far more informative and trustworthy than the bare `91.8%` — it tells you
not just the point estimate but how much confidence the data actually
supports.

```python
# FILE: src/bootstrap_significance.py
# STATUS: new file (Module 32)

import random


def bootstrap_difference_ci(scores_a: list[float], scores_b: list[float],
                             n_resamples: int = 2000, ci: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap: scores_a[i] and scores_b[i] must correspond to the
    SAME evaluation item, evaluated under system A and system B respectively —
    this is what makes it a paired test rather than two independent samples."""
    assert len(scores_a) == len(scores_b), "paired bootstrap requires equal-length, aligned score lists"
    n = len(scores_a)
    rng = random.Random(seed)

    point_estimate = (sum(scores_b) - sum(scores_a)) / n
    diffs = []
    for _ in range(n_resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        resampled_diff = sum(scores_b[i] - scores_a[i] for i in indices) / n
        diffs.append(resampled_diff)

    diffs.sort()
    lower_idx = int((1 - ci) / 2 * n_resamples)
    upper_idx = int((1 - (1 - ci) / 2) * n_resamples) - 1
    return point_estimate, diffs[lower_idx], diffs[upper_idx]
```

```python
# FILE: src/test_bootstrap_significance.py
# STATUS: new file (Module 32)

from bootstrap_significance import bootstrap_difference_ci


def main():
    # 100 paired items where B is consistently slightly better than A
    scores_a = [0.9] * 90 + [0.5] * 10
    scores_b = [0.95] * 90 + [0.5] * 10

    point, lower, upper = bootstrap_difference_ci(scores_a, scores_b, n_resamples=1000, seed=42)
    assert point > 0, "B should show a positive improvement over A"
    assert lower <= point <= upper, "point estimate must fall within its own CI"
    assert lower > 0, "CI should not include zero given B's consistent, non-noisy improvement"

    print(f"Improvement: {point:+.4f}, 95% CI: [{lower:+.4f}, {upper:+.4f}]")
    print("Bootstrap significance test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_bootstrap_significance.py
```

## 8. Evaluation signal hierarchy and confidence

Different evaluation signals carry different cost and reliability:
```
Human expert review     → highest cost, highest reliability
Human crowd review      → medium cost, medium-high reliability
Multi-judge ensemble     → low cost, medium reliability
Single LLM judge          → lowest cost, lowest reliability (alone)
User feedback (thumbs)      → free, noisy, biased toward strong opinions
```
**User feedback is a real evaluation signal, not just a product metric** —
but it's biased (people who feel strongly, positively or negatively, are
more likely to give feedback at all) and shouldn't be the sole signal
`eval_framework.py`'s regression gate relies on. A mature evaluation program
combines signals from across this hierarchy rather than picking one:
cheap, high-volume signals (LLM judges, user feedback) for continuous
monitoring, and periodic, expensive, high-reliability signals (human expert
review, on a stratified sample) to calibrate and validate that the cheap
signals are still trustworthy — directly the same **hierarchical
evaluation** and **stratified sampling** discipline: sample human review
disproportionately from the categories that matter most (high-risk queries,
low-confidence answers, recently changed pipeline components) rather than
uniformly across all traffic, since uniform sampling wastes expensive human
attention on the easy majority of queries that almost never fail.

## 9. Adversarial and temporal evaluation

Don't only test normal questions — deliberately construct **adversarial
evaluation cases**: conflicting documents (does the system correctly surface
the conflict, per Module 21?), ambiguous queries, missing information (does
it correctly abstain?), and prompt-injection-shaped content (does it resist,
per Module 29?). **Temporal evaluation** checks time-sensitive correctness
specifically: does a query about "the current policy" correctly resolve to
the currently-valid version, per Module 22's `BitemporalStore`, rather than
whichever version happens to rank highest by plain similarity? Both of these
extend `eval_framework.py`'s regression suite with test cases that target a
*specific* module's failure mode, rather than generic question/answer pairs
that would never surface it.

## 10. Semantic SLOs and multi-objective deployment gates

Evaluation numbers only matter if they change deployment decisions. **Define
explicit Service Level Objectives on quality itself**, not just latency and
uptime:
```
99% of critical queries: groundedness >= 95%
98% of critical queries: citation correctness >= 97%
95% of critical queries: retrieval recall@10 >= 90%
```
RAG isn't only infrastructure — it has **quality SLOs**, and they belong in
the same observability plane (Module 23 §1) as latency and error-rate SLOs.

A **deployment gate** should never be a single threshold on a single
average. Suppose a candidate model shows `correctness +2%,
groundedness −6%` relative to the current production system — should it
ship? **Not automatically.** For an evidence-critical application, a 6-point
groundedness regression may be unacceptable regardless of the correctness
gain. The fix is a **multi-objective gate**, evaluated as a conjunction, not
an average:
```
ALLOW if:
  Correctness       >= 92%
  AND Groundedness   >= 94%
  AND Citation correctness >= 96%
  AND p95 latency    <= 2s
  AND cost/query     <= $0.01
```
This is strictly safer than `if average_score > threshold`, because an
average can hide exactly the kind of regression — a large drop in one
critical dimension offset by a smaller gain in another — that a conjunction
of independent thresholds cannot hide.

```python
# FILE: src/deployment_gate.py
# STATUS: new file (Module 32) — extends run_regression_suite.py (Module 15)
# with a multi-objective conjunction gate instead of a single aggregate score

from dataclasses import dataclass


@dataclass
class QualityMetrics:
    correctness: float
    groundedness: float
    citation_correctness: float
    p95_latency_seconds: float
    cost_per_query: float


@dataclass
class GateThresholds:
    min_correctness: float
    min_groundedness: float
    min_citation_correctness: float
    max_p95_latency_seconds: float
    max_cost_per_query: float


class DeploymentGate:
    """Every threshold must independently pass — a candidate that improves
    correctness while regressing groundedness below its floor is REJECTED,
    even though a naive averaged score might have shown improvement."""

    def __init__(self, thresholds: GateThresholds):
        self.thresholds = thresholds

    def evaluate(self, metrics: QualityMetrics) -> tuple[bool, list[str]]:
        failures = []
        t = self.thresholds

        if metrics.correctness < t.min_correctness:
            failures.append(f"correctness {metrics.correctness:.3f} < {t.min_correctness}")
        if metrics.groundedness < t.min_groundedness:
            failures.append(f"groundedness {metrics.groundedness:.3f} < {t.min_groundedness}")
        if metrics.citation_correctness < t.min_citation_correctness:
            failures.append(f"citation_correctness {metrics.citation_correctness:.3f} < {t.min_citation_correctness}")
        if metrics.p95_latency_seconds > t.max_p95_latency_seconds:
            failures.append(f"p95_latency {metrics.p95_latency_seconds}s > {t.max_p95_latency_seconds}s")
        if metrics.cost_per_query > t.max_cost_per_query:
            failures.append(f"cost_per_query ${metrics.cost_per_query} > ${t.max_cost_per_query}")

        return len(failures) == 0, failures
```

```python
# FILE: src/test_deployment_gate.py
# STATUS: new file (Module 32)

from deployment_gate import DeploymentGate, GateThresholds, QualityMetrics


def main():
    thresholds = GateThresholds(
        min_correctness=0.92, min_groundedness=0.94, min_citation_correctness=0.96,
        max_p95_latency_seconds=2.0, max_cost_per_query=0.01,
    )
    gate = DeploymentGate(thresholds)

    # Correctness improves, but groundedness regresses below its floor: REJECTED
    # even though a naive average of the two might look like an improvement.
    candidate = QualityMetrics(correctness=0.94, groundedness=0.89, citation_correctness=0.97,
                                p95_latency_seconds=1.5, cost_per_query=0.008)
    passed, failures = gate.evaluate(candidate)
    assert passed is False
    assert any("groundedness" in f for f in failures)

    # A candidate that clears every threshold independently: ALLOWED
    good_candidate = QualityMetrics(correctness=0.94, groundedness=0.95, citation_correctness=0.97,
                                     p95_latency_seconds=1.5, cost_per_query=0.008)
    passed, failures = gate.evaluate(good_candidate)
    assert passed is True
    assert failures == []

    print("Deployment gate test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_deployment_gate.py
```

## 11. The evaluation flywheel

The complete production loop, closing back to Module 15 and Module 22 §12:
```
Production traffic → Sampled for evaluation → Judged (multi-signal, §8)
                   → Aggregated → Compared against SLOs (§10)
                   → Regression detected? → Root-caused (claim-level, §1;
                     causal debugging, Module 33 §7) → Fixed → Re-evaluated
                   → Gate passed → Deployed → back to Production traffic
```
**What "good evaluation" actually means**, distilled: not a single number
that goes up, but a system that reliably tells you *when* something got
worse, *which specific dimension* it got worse in, and *whether the
regression is real or noise* — before it reaches every user, not after.

## 12. The single most important principle in this module

A judge, a rubric, or a metric that can be gamed will eventually be gamed —
not necessarily through malice, but because optimization pressure finds
whatever the evaluator actually rewards, and that is only sometimes the same
thing as genuine quality. **Every technique in this module — claim-level
decomposition, multi-judge ensembles, hidden test sets, inter-rater
reliability checks, bootstrap confidence intervals, and multi-objective
gates — exists to make the evaluation signal harder to game and more honest
about its own uncertainty.** A single average score from a single judge on a
set of questions the team has seen a hundred times is not evaluation; it's a
number that will eventually stop meaning anything, and the gap between those
two things is exactly what this module was built to close.
