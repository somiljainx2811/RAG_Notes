# Module 34 — Uncertainty, Probabilistic Knowledge & Confidence-Aware RAG
*(Source: L99. Every module up to now has, at some point, attached a
"confidence" number to a claim, a source, or an answer — Module 21's trust
scores, Module 30's entity-resolution confidence, Module 32's groundedness
score. This module is where that gets put on rigorous footing: what a
confidence number actually means, why evidence is not truth, why absence of
evidence is not evidence of absence, how uncertainty propagates through a
chain of reasoning, and how a system decides — formally, not by vibes — when
it knows enough to answer and when it should retrieve more, ask a human, or
abstain.)*

## 1. The problem with binary truth

A conventional knowledge graph stores `Customer A → OWNS → Company B` as if
it were simply true. But the underlying evidence might be: a CRM record
saying *"Customer A owns Company B,"* a legal document suggesting
*"ownership appears to have transferred,"* and a registry stating
*"ownership unclear."* The honest representation isn't binary — it's
`OWNS(Customer A, Company B), confidence = 0.71`. **Critically, this does
not mean "the fact is 71% true."** A fact is either true or it isn't; there
is no such thing as partial truth in reality. It means: *given the available
evidence and model, our calibrated belief in this proposition is
approximately 0.71.* Confusing these two readings is the single most common
error in how confidence scores get communicated and used — and it's the
error this entire module exists to prevent.

## 2. Four concepts that must not be collapsed into one

```
Truth       — what is actually true in reality (usually unobservable directly)
Evidence    — what observations support or contradict a claim
Confidence  — how strongly the system believes its conclusion
Probability — a formal representation of uncertainty under a specified model
```
These are related but not interchangeable, and every failure mode in this
module traces back to treating two of them as the same thing. **Evidence is
not truth**: `Source A: "Customer has $2M ARR"` is evidence — it does not
automatically mean `ARR = $2M`. Getting from evidence to belief requires
weighing source authority, freshness, measurement method, version, temporal
validity, corroboration, and contradictions:
```
Evidence → Evaluation → Belief
```
never simply `Evidence = Truth`.

## 3. Confidence-aware facts, and why confidence is multi-dimensional

Extending the temporal fact model from Module 22:
```
Fact {
    subject, predicate, object,
    valid_time, system_time, provenance,
    confidence, uncertainty, evidence_set    # new in this module
}
```
A single confidence number is useful but insufficient — it should usually
decompose:
```
Confidence {
    source_confidence, temporal_confidence, extraction_confidence,
    entity_confidence, semantic_confidence, verification_confidence
}
```
For example: source reliability `0.97`, extraction confidence `0.99`, entity
linking `0.91`, temporal alignment `0.86`, cross-source agreement `0.94` —
the final confidence must be computed carefully from these components
(§9's `ConfidenceAggregator` does exactly this), not simply averaged or
multiplied.

## 4. Source reliability is contextual, not a fixed property

Reliability tiers (audited financial ledger → very high, official contract →
very high, CRM record → high, internal wiki → medium, generated summary →
lower, unverified external webpage → variable) are a starting point, not a
ground truth — **reliability should be learned and calibrated from
historical performance**, extending Module 21's `SourceProfile.reliability`,
which already does exactly this.

**Reliability is contextual, and this is easy to get wrong**: a billing
system may be excellent for `invoice_amount` but poor for
`customer_strategic_intent`; a CRM may be strong for `account_owner` but
weak for `actual_revenue`. Reliability should therefore be modeled as
`Reliability(source, fact_type, context)`, not `Reliability(source)` — a
single flat trust score per source (as Module 21's basic `TrustRegistry`
implements it) is a simplification worth revisiting once a source's
performance is known to vary meaningfully by the *type* of fact being
extracted from it.

## 5. Evidence weighting and the correlated-evidence trap

Given `Source A → supports claim, weight 0.95`, `Source B → supports claim,
weight 0.80`, `Source C → contradicts claim, weight 0.60`, you cannot simply
count votes (`2 vs 1`) — the evidence strengths differ, so the pipeline must
be `Evidence → Reliability weighting → Independence analysis → Conflict
analysis → Belief update`, not a tally.

**Correlated evidence is a major trap.** If Sources A, B, and C all report
`ARR = $5M`, it looks like three independent confirmations — but if B and C
actually copied A, the real evidence is *one* underlying source, not three.
Treating correlated evidence as independent silently inflates confidence far
beyond what the actual evidence supports. The fix is to represent evidence
relationships explicitly in a graph:
```
Source A → supports → Claim X
Source B → copied_from → Source A
```
so `A` and `B` are correctly *not* counted as independent confirmations —
directly extending Module 13's `EvidenceGraph` and Module 21's
`ContradictionGraph` with a `copied_from` / `derived_from` edge type, making
evidence *independence* a first-class, checkable property rather than an
unstated assumption.

```python
# FILE: src/evidence_confidence.py
# STATUS: new file (Module 34)

from dataclasses import dataclass, field


@dataclass
class WeightedEvidence:
    source_id: str
    supports: bool          # True = supports the claim, False = contradicts it
    reliability: float      # Reliability(source, fact_type, context) — Module 21's TrustRegistry
    derived_from: str | None = None   # if set, this source COPIED another — not independent evidence


class CorrelationAwareConfidence:
    """Computes confidence from a weighted evidence SET rather than a raw
    vote count — collapsing correlated (copied) evidence to its independent
    root before aggregating, per the correlated-evidence trap above."""

    def independent_evidence(self, evidence: list[WeightedEvidence]) -> list[WeightedEvidence]:
        seen_roots: set[str] = set()
        independent = []
        for e in evidence:
            root = e.derived_from or e.source_id
            if root in seen_roots:
                continue   # already counted via its root source — skip the copy
            seen_roots.add(root)
            independent.append(e)
        return independent

    def confidence(self, evidence: list[WeightedEvidence]) -> float:
        independent = self.independent_evidence(evidence)
        if not independent:
            return 0.5   # no independent evidence at all: maximum uncertainty, not zero or one

        support_weight = sum(e.reliability for e in independent if e.supports)
        contradict_weight = sum(e.reliability for e in independent if not e.supports)
        total = support_weight + contradict_weight
        if total == 0:
            return 0.5
        return support_weight / total
```

```python
# FILE: src/test_evidence_confidence.py
# STATUS: new file (Module 34)

from evidence_confidence import CorrelationAwareConfidence, WeightedEvidence


def main():
    scorer = CorrelationAwareConfidence()

    # Three sources ALL supporting the claim, but B and C copied A -> should
    # collapse to ONE independent piece of evidence, not three
    correlated = [
        WeightedEvidence("A", supports=True, reliability=0.9),
        WeightedEvidence("B", supports=True, reliability=0.8, derived_from="A"),
        WeightedEvidence("C", supports=True, reliability=0.7, derived_from="A"),
    ]
    independent = scorer.independent_evidence(correlated)
    assert len(independent) == 1
    assert independent[0].source_id == "A"

    # Genuinely independent sources: all three count
    genuinely_independent = [
        WeightedEvidence("A", supports=True, reliability=0.9),
        WeightedEvidence("B", supports=True, reliability=0.8),
        WeightedEvidence("C", supports=False, reliability=0.6),
    ]
    confidence = scorer.confidence(genuinely_independent)
    assert 0.5 < confidence < 1.0   # majority-weighted support, but not certainty given C's contradiction

    print(f"Confidence with genuine disagreement: {confidence:.3f}")
    print("Evidence confidence test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_evidence_confidence.py
```

## 6. Open-world vs. closed-world assumptions

**Closed-world assumption**: if we don't know something, treat it as
`false`. **Open-world assumption**: if we don't know something, treat it as
`unknown`. **Enterprise knowledge systems usually need the open-world
assumption.** `Customer A → HAS_SUBSIDIARY → ?` — the absence of a recorded
subsidiary relationship does not prove Customer A has no subsidiary; it may
simply mean the fact was never captured. This directly extends the
open-world link-prediction framing Module 30 §10 already introduced for
graph completion, now generalized as a system-wide semantic-state principle
rather than a graph-specific one.

### Unknown as a first-class state
Semantic state should therefore include, at minimum, `TRUE, FALSE, UNKNOWN,
CONFLICTED`, and potentially `LIKELY_TRUE, LIKELY_FALSE` — far safer than
forcing every proposition into a binary answer.

### Missingness vs. negative evidence — a critical, frequently violated distinction
If a database contains no record of a compliance certification, that does
**not** necessarily mean the customer isn't certified — it may mean the
certification data simply wasn't captured. **Absence of evidence must not
automatically become evidence of absence.** This is the formal statement of
a mistake this course has warned against informally several times already
(Module 21's abstention principle, Module 24's governance completeness) —
here it gets a name and a required system state (`UNKNOWN`, distinct from
`FALSE`) rather than remaining an implicit judgment call.

## 7. Multi-valued logic — reasoning correctly under partial knowledge

**Three-valued logic** (`TRUE, FALSE, UNKNOWN`) changes how logical
combination works: if `A = TRUE` and `B = UNKNOWN`, then `A AND B =
UNKNOWN`, not `FALSE` — a system using ordinary two-valued boolean logic
under the hood would silently and incorrectly resolve this to `FALSE`. This
matters directly for anything built on `OntologyValidator` (Module 30) or
`ConflictDetector` (Module 21): a compound eligibility check like
`Approved(D) AND Valid(D, t)` must propagate `UNKNOWN` correctly rather than
defaulting either term to `FALSE` when data is simply missing.

**Four-valued logic** (`TRUE, FALSE, BOTH, NEITHER`) extends this for
genuinely conflicting environments: if Source A says *"policy active"* and
Source B says *"policy inactive,"* the system can represent this state as
`BOTH` rather than arbitrarily picking one side — useful specifically for
**contradiction-tolerant reasoning**, where the goal is to preserve the
disagreement for downstream handling (Module 21's conflict resolution)
rather than force a premature resolution at the logic layer.

### Contradiction is not failure
A mature system should not crash or silently pick a side when `A = TRUE` and
`B = FALSE` on the same underlying proposition. The correct response is a
structured investigation:
```
Conflict → Identify sources → Check temporal alignment → Check version
        → Check entity identity → Check scope → Check authority
        → Resolve or preserve conflict
```
**Contradictions become information** — this is Module 21's conflict
detection and resolution pipeline, restated at the logic layer: a
`CONFLICTED` state is a legitimate, useful output of the reasoning system,
not an error condition to be eliminated at all costs.

### Scope can explain apparent contradictions
*"Refunds allowed"* (Policy A) and *"refunds prohibited"* (Policy B) can both
be correct if Policy A applies to US customers and Policy B to EU customers
— verification must examine time, scope, jurisdiction, entity, version, and
conditions **before** declaring a genuine contradiction. This is precisely
Module 21 §9's specificity and jurisdiction reasoning, restated as a
precondition multi-valued logic must check before resolving `A` and `B` to
`BOTH`/`CONFLICTED` rather than recognizing them as compatible, scoped facts.

```python
# FILE: src/three_valued_logic.py
# STATUS: new file (Module 34)

from enum import Enum


class TruthValue(Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"
    CONFLICTED = "conflicted"


def logical_and(a: TruthValue, b: TruthValue) -> TruthValue:
    """Correct three/four-valued AND — UNKNOWN and CONFLICTED must propagate
    rather than silently collapsing to FALSE the way ordinary boolean AND
    would if UNKNOWN were naively coerced to a Python falsy value."""
    if a == TruthValue.FALSE or b == TruthValue.FALSE:
        return TruthValue.FALSE   # FALSE dominates: if either side is definitively false, AND is false
    if a == TruthValue.CONFLICTED or b == TruthValue.CONFLICTED:
        return TruthValue.CONFLICTED
    if a == TruthValue.UNKNOWN or b == TruthValue.UNKNOWN:
        return TruthValue.UNKNOWN
    return TruthValue.TRUE   # both TRUE
```

```python
# FILE: src/test_three_valued_logic.py
# STATUS: new file (Module 34)

from three_valued_logic import TruthValue, logical_and


def main():
    # TRUE AND UNKNOWN = UNKNOWN, never silently FALSE
    result = logical_and(TruthValue.TRUE, TruthValue.UNKNOWN)
    assert result == TruthValue.UNKNOWN

    # FALSE dominates even against UNKNOWN
    result = logical_and(TruthValue.FALSE, TruthValue.UNKNOWN)
    assert result == TruthValue.FALSE

    # Both TRUE -> TRUE
    result = logical_and(TruthValue.TRUE, TruthValue.TRUE)
    assert result == TruthValue.TRUE

    # CONFLICTED propagates unless FALSE overrides it
    result = logical_and(TruthValue.TRUE, TruthValue.CONFLICTED)
    assert result == TruthValue.CONFLICTED

    print("Three-valued logic test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_three_valued_logic.py
```

## 8. Probabilistic knowledge graphs

Extending the graph from a plain edge to a probabilistically annotated one:
```
Traditional:    A ──OWNS──> B
Probabilistic:  A ──OWNS [0.82]──> B
```
carrying evidence, time, source, model, and calibration alongside the
probability: `OWNS(A, B, probability=0.82, valid=2025–present,
evidence=[E1,E2,E7])`. Uncertainty applies to more than simple facts —
entity identity, relationships, attributes, events, document classification,
and even predicted intent or causal relationships each carry their own
uncertainty with different semantics: `entity_match: 0.96`,
`ownership: 0.82`, `churn_prediction: 0.71`, `document_classification:
0.99`. These are not the same kind of number and shouldn't be compared or
combined naively — an entity-match confidence and a churn-prediction
confidence answer fundamentally different questions.

**Entity resolution uncertainty, concretely**: *"John A. Smith"* and *"John
Smith"* might be the same person, and the entity linker might produce
`P(same_entity) = 0.91` — directly Module 30 §6's resolution confidence,
now formalized. **The system should not silently convert this into
`same_entity = TRUE`** unless the confidence threshold and downstream risk
actually justify it — which is exactly §11's risk-dependent threshold
principle.

## 9. Bayesian updating and its limits

A formal approach to combining prior belief with new evidence: start with a
**prior belief** `P(H)`, observe **evidence** `E`, compute the **posterior**
`P(H | E)`. The key conceptual shift: *evidence changes belief incrementally,
rather than simply labeling a claim true or false.* Worked example: prior
`P(fraud) = 0.02`; an anomaly detector produces strong evidence; posterior
`P(fraud | evidence) = 0.35`. **The system should not say "fraud
detected."** It should say *"the evidence raises the estimated probability
substantially, but does not establish fraud"* — the correct, honest
communication of a posterior that moved a lot but is still well below
certainty.

**Bayesian reasoning has real assumptions that can fail**: bad priors, bad
likelihood estimates, and correlated evidence (§5's trap, recurring here at
the inference level) can all produce misleading posteriors — **probabilistic
reasoning must itself be verified**, not treated as automatically rigorous
just because it's expressed in probability notation.

### Dempster-Shafer-style evidence, and fuzzy vs. probabilistic uncertainty
Sometimes precise probabilities can't be assigned at all — instead: `support
for H: 0.7`, `support for not-H: 0.1`, `uncommitted: 0.2`, where the
remaining `0.2` explicitly represents *unresolved* uncertainty rather than
being forced into either side. This is useful specifically when evidence is
genuinely incomplete rather than merely probabilistically noisy.

Distinct from all of this: **fuzzy membership** answers *"how strongly does
this entity belong to a category?"* (`EnterpriseCustomer membership =
0.73`), which is a different question from **probability**'s *"how likely is
this proposition?"* (`P(customer churns) = 0.73`). These numbers can look
identical and mean entirely different things — a knowledge fabric must
preserve the distinction in its data model, not collapse both into one
generic "score" field.

### Aleatoric vs. epistemic uncertainty — and why the response differs
**Aleatoric uncertainty** is inherent randomness (*"demand tomorrow is
uncertain"*) — no amount of additional data eliminates it, because the
underlying process is genuinely stochastic. **Epistemic uncertainty** is
lack of knowledge (*"we don't have the latest demand data"*) — this one
*can* be reduced by retrieving more evidence. **This distinction should
directly drive system behavior**: for epistemic uncertainty, retrieve more
(§13's active retrieval loop); for aleatoric uncertainty, more retrieval
won't help, and the honest answer communicates the irreducible uncertainty
rather than chasing evidence that doesn't exist.

## 10. Uncertainty decomposition — one score is not enough

An answer's total uncertainty should typically decompose:
```
Total uncertainty
      │
      ├── data uncertainty
      ├── retrieval uncertainty
      ├── semantic uncertainty
      ├── model uncertainty
      ├── temporal uncertainty
      └── evidence uncertainty
```
This is far more actionable than a single confidence score, because
different uncertainty *sources* call for different fixes.

**Retrieval uncertainty**: the system may not know whether it retrieved the
correct evidence at all — *"which contract governs this customer?"* with
candidate contracts A, B, and C and ambiguous entity linking means high
retrieval uncertainty, and the system should recognize this *before*
generation, not discover it only when the generated answer turns out wrong.

**Semantic uncertainty**: natural language is ambiguous. *"What was the
revenue from Europe?"* — does "Europe" mean customer location, billing
entity, sales territory, or shipping destination? A semantic parser can
produce `Interpretation A: 0.55, Interpretation B: 0.30, Interpretation C:
0.15` rather than silently defaulting to the highest-probability reading —
letting a downstream step decide whether the ambiguity is material enough to
ask the user, extending exactly this principle to query understanding.

**Intent uncertainty**: *"show me failed payments"* could mean payment
transactions, customer accounts, failure events, or failure reasons — the
planner should resolve intent explicitly before execution whenever ambiguity
would materially change the result, rather than silently picking the most
likely interpretation and hoping it's right.

## 11. Risk-dependent thresholds — the central operational principle

*"What's our team's lunch preference?"* and *"should this customer receive a
regulatory exemption?"* both produce an answer with some confidence score —
but the confidence threshold required to *act* on that answer should be
radically different:
```
Risk level → Required evidence → Required confidence → Verification depth → Decision policy
```
```python
# FILE: src/risk_aware_threshold.py
# STATUS: new file (Module 34)

from dataclasses import dataclass
from enum import Enum


class RiskClass(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class DecisionPolicy:
    min_confidence: float
    verification: str      # description of required verification depth


class RiskAwareThresholdEngine:
    """Confidence thresholds are NOT fixed constants — they're a function of
    what the decision is FOR. This is the formal generalization of Module
    21 section 14's calibration principle: a confidence number only means
    something in the context of the risk it's being used to justify."""

    _POLICIES = {
        RiskClass.LOW:      DecisionPolicy(min_confidence=0.60, verification="none — direct answer"),
        RiskClass.MEDIUM:   DecisionPolicy(min_confidence=0.80, verification="standard single-pass verification"),
        RiskClass.HIGH:     DecisionPolicy(min_confidence=0.95, verification="multi-source cross-verification"),
        RiskClass.CRITICAL: DecisionPolicy(min_confidence=0.99, verification="independent verification + human review"),
    }

    def decide(self, confidence: float, risk: RiskClass) -> tuple[str, DecisionPolicy]:
        policy = self._POLICIES[risk]
        if confidence >= policy.min_confidence:
            return "AUTOMATE", policy
        return "ESCALATE_OR_ABSTAIN", policy
```

```python
# FILE: src/test_risk_aware_threshold.py
# STATUS: new file (Module 34)

from risk_aware_threshold import RiskAwareThresholdEngine, RiskClass


def main():
    engine = RiskAwareThresholdEngine()

    # Same confidence (0.85), different risk classes -> different decisions.
    # This is the whole point: confidence alone never determines the action.
    decision_low, _ = engine.decide(confidence=0.85, risk=RiskClass.LOW)
    assert decision_low == "AUTOMATE"

    decision_high, _ = engine.decide(confidence=0.85, risk=RiskClass.HIGH)
    assert decision_high == "ESCALATE_OR_ABSTAIN"   # 0.85 < 0.95 required for HIGH risk

    decision_critical, _ = engine.decide(confidence=0.995, risk=RiskClass.CRITICAL)
    assert decision_critical == "AUTOMATE"   # clears even the 0.99 CRITICAL bar

    print("Risk-aware threshold test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_risk_aware_threshold.py
```

### Human-in-the-loop bands
A concrete policy, calibrated per domain:
```
confidence > 0.98      → automate
0.85 – 0.98             → automate with qualification (state the uncertainty)
0.60 – 0.85              → additional retrieval
< 0.60                    → human review / abstain
```
The specific thresholds must be empirically calibrated per domain — these
are illustrative, not universal constants.

## 12. Confidence-aware retrieval, and counter-evidence retrieval

Traditional retrieval ranks by relevance alone. **Confidence-aware
retrieval** ranks by `relevance + authority + freshness + temporal_match +
evidence_strength` — directly the composite score Module 21 §5 and Module
29 §13 both build toward, now formalized with confidence as an explicit
term.

**Retrieval should sometimes deliberately prefer uncertainty over comfort.**
For a query like *"is the customer definitely compliant?"* the system should
not retrieve only evidence supporting compliance — it should intentionally
retrieve supporting evidence, contradictory evidence, *and* missing-evidence
indicators together. This is **counter-evidence retrieval**:
```
Claim → Retrieve support + Retrieve contradiction
```
*Claim: "customer is compliant." Support: certification document.
Counter-evidence: expired certification. Result: CONFLICT.* This dramatically
improves reliability compared to retrieval that only ever looks for
confirming evidence — it's the retrieval-time implementation of Module 21's
contradiction-aware verification (§10 there), now framed as a deliberate
retrieval *strategy* rather than only a post-hoc verification check.

## 13. Active retrieval — uncertainty driving the loop, not ending it

```
Traditional RAG:          retrieve → answer
Confidence-aware RAG:     retrieve → estimate uncertainty → identify missing
                           evidence → retrieve targeted evidence → update
                           belief → verify → answer
```
Retrieval becomes adaptive, driven explicitly by *where* the uncertainty is,
not just whether more retrieval hops remain in a budget (Module 12's
`IterativeRetriever` stopping condition). A production **confidence loop**:
```
Initial answer confidence → below threshold?
                                 │ YES
                                 ▼
                        Find uncertainty source
                                 ▼
                     Retrieve additional evidence
                                 ▼
                        Recompute confidence
                                 ▼
                        threshold satisfied?
                                 │ NO
                                 ▼
                             ABSTAIN
```
This creates a **principled stopping condition** — not "stop after N hops"
(Module 12's original mechanism) but "stop once confidence clears the
risk-appropriate threshold, or abstain if it never does within budget,"
which is a materially stronger guarantee.

### Value of information — choosing what to retrieve next
A sophisticated planner asks: *what additional information would reduce
uncertainty the most, relative to its cost?* Given an unknown ("which
contract version applies?") and candidate actions (retrieve CRM, retrieve
legal repository, query contract API, ask the user), the planner estimates
expected uncertainty reduction against cost, latency, and risk for each, and
chooses the best next action — directly Module 28 §14's "planning as
information acquisition," now with a formal objective (expected uncertainty
reduction per unit cost) rather than an informal heuristic.

## 14. Confidence calibration, and why LLM-stated confidence is not reliable

A confidence score is only useful if **calibrated**: if a model says
`confidence = 0.9` across 1,000 predictions, roughly 900 of them should
actually be correct. If only 600 are correct, `confidence = 0.9` is
misleading — actively worse than no confidence score at all, because it
creates false trust. A **reliability diagram** bins predictions by stated
confidence and checks actual accuracy per bin:
```
Predicted confidence    Actual accuracy
0.5                          0.49
0.6                          0.58
0.7                          0.69
0.8                          0.79
0.9                          0.91
```
This particular table indicates good calibration — this table (and the
monitoring behind it) is exactly Module 21 §14's calibration curve, now
given the formal name and the standard toolkit: **Brier score, Expected
Calibration Error, log loss, calibration slope, calibration intercept** —
different metrics capturing different aspects of calibration quality, worth
monitoring continuously in production rather than checked once at launch.

**A model saying "I am 95% confident" does not automatically mean 95%
probability of correctness — LLM-stated confidence is frequently poorly
calibrated.** Confidence should instead be *derived* from independently
checkable signals:
```
Evidence sufficiency + Source authority + Temporal validity
+ Cross-source agreement + Entailment + Numeric validation
+ Citation correctness
→ Calibrated confidence
```
This is a materially more trustworthy construction than asking the model to
self-report a number, because every input to it is independently
verifiable — none of it depends on the generating model's own, potentially
miscalibrated, sense of certainty.

```python
# FILE: src/calibration_monitor.py
# STATUS: new file (Module 34)

from collections import defaultdict


class CalibrationMonitor:
    """Tracks (predicted_confidence, was_correct) pairs over production
    traffic and reports a reliability diagram — the ongoing production
    counterpart to a one-time calibration check at launch."""

    def __init__(self, bin_width: float = 0.1):
        self.bin_width = bin_width
        self._bins: dict[float, list[bool]] = defaultdict(list)

    def record(self, predicted_confidence: float, was_correct: bool) -> None:
        bin_key = round(predicted_confidence / self.bin_width) * self.bin_width
        self._bins[bin_key].append(was_correct)

    def reliability_diagram(self) -> dict[float, float]:
        return {
            bin_key: sum(outcomes) / len(outcomes)
            for bin_key, outcomes in sorted(self._bins.items())
            if outcomes
        }

    def expected_calibration_error(self) -> float:
        total = sum(len(outcomes) for outcomes in self._bins.values())
        if total == 0:
            return 0.0
        error = 0.0
        for bin_key, outcomes in self._bins.items():
            actual = sum(outcomes) / len(outcomes)
            weight = len(outcomes) / total
            error += weight * abs(bin_key - actual)
        return error
```

```python
# FILE: src/test_calibration_monitor.py
# STATUS: new file (Module 34)

from calibration_monitor import CalibrationMonitor


def main():
    monitor = CalibrationMonitor(bin_width=0.1)

    # Well-calibrated: ~90% of confidence-0.9 predictions are actually correct
    for _ in range(90):
        monitor.record(0.9, was_correct=True)
    for _ in range(10):
        monitor.record(0.9, was_correct=False)

    diagram = monitor.reliability_diagram()
    assert abs(diagram[0.9] - 0.9) < 0.01

    ece = monitor.expected_calibration_error()
    assert ece < 0.02   # near-zero calibration error for this well-calibrated bin

    print(f"Reliability diagram: {diagram}")
    print(f"Expected Calibration Error: {ece:.4f}")
    print("Calibration monitor test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_calibration_monitor.py
```

## 15. Claim-level confidence and evidence-weighted answer compilation

Instead of one answer-level number (`answer confidence = 0.83`), compile
confidence per claim: `Claim 1: 0.97`, `Claim 2: 0.88`, `Claim 3: 0.54` —
directly extending Module 32 §1's claim-level support matrix with a
continuous confidence score instead of a discrete
supported/unsupported/contradicted label. The answer compiler can then act
differently per claim: high-confidence claims are stated directly,
medium-confidence claims are explicitly qualified, low-confidence claims are
omitted or flagged for further investigation.

**Evidence-weighted answer compilation, worked**: given `Claim A: 0.98`,
`Claim B: 0.91`, `Claim C: 0.52`, the final answer should read something
like *"A is established. B is strongly supported. C remains uncertain
because the available evidence conflicts"* — **not** one polished, uniformly
confident-sounding paragraph that quietly hides which parts are solid and
which are shaky. This is a direct, concrete instruction for how Module 21's
"never hide a conflict" principle and Module 11's faithfulness discipline
should actually render in generated text.

**Uncertainty-aware citations** extend this one step further: a citation can
carry its own evidence strength — `Claim: "Customer ARR = $2.4M", Evidence:
finance ledger, Confidence: 0.98` reads very differently from `Claim:
"Customer plans to expand internationally", Evidence: sales note,
Confidence: 0.61` — and the answer should communicate that difference rather
than presenting both with the same unqualified citation marker.

## 16. Uncertainty propagation — why you can't just multiply

If `A` has confidence 0.9, `B` has confidence 0.8, and a conclusion requires
`A AND B`, the resulting confidence is **not** simply `0.9`, and a naive
independence assumption (`0.9 × 0.8 = 0.72`) can be wrong too — because, per
§5, independence may not hold. **Dependency-aware propagation** is required:
if `A` and `B` are derived from the same underlying source, `P(A)` and
`P(B)` are correlated, and naive multiplication over- or under-states the
joint confidence depending on the direction of the correlation. This is
another reason provenance and evidence graphs (§5, and Module 24's
provenance model) are essential — without tracking *where* each claim's
evidence actually came from, the system has no way to know whether two
claims' confidences may be safely combined multiplicatively or need a
correlation-aware adjustment instead.

**Probabilistic provenance** makes uncertainty itself traceable:
```
Source A → Claim X → Inference Y → Answer Z
```
Being able to trace `Z → Y → X → A` and identify exactly where uncertainty
entered the chain is what lets a system explain *why* an answer is only
70% confident, not merely *that* it is — extending Module 24's provenance
graph with uncertainty as a tracked property at every hop, not just origin
and lineage.

## 17. Abstention as a feature, not a failure

Everything in this module converges on one operational conclusion:
**abstention is a legitimate, necessary output**, not something to be
engineered away. A system that always produces a confident-sounding answer
regardless of its actual epistemic state is not more capable than one that
sometimes says *"I don't have sufficient evidence to answer this reliably"*
— it's simply hiding its uncertainty from the user instead of surfacing it,
which is strictly worse for anyone actually depending on the answer. The
risk-dependent threshold engine (§11), the confidence loop (§13), and
claim-level compilation (§15) are all, ultimately, machinery for making that
abstention decision — and the decision to state it, qualify it, or withhold
it — as principled and evidence-grounded as possible, rather than left to
whatever confidence the generating model happens to project.

## 18. What this module changes about everything built before it

Nothing in Modules 1–33 is replaced. Module 21's `TrustRegistry`, Module
30's entity-resolution confidence, and Module 32's claim-level groundedness
were all already informal instances of the machinery this module formalizes.
What changes is the discipline: **every confidence number flowing through
this system now has a stated meaning** (a calibrated belief under a specific
evidence model, never "truth"), **a stated source** (derived from
verification signals, never raw LLM self-report), **a stated decomposition**
(which of data, retrieval, semantic, model, temporal, or evidence
uncertainty it comes from), and **a stated consequence** (a risk-appropriate
threshold that determines whether to automate, qualify, retrieve more, or
abstain). A RAG system that reaches this module has stopped treating
"confidence" as a cosmetic number attached to an answer, and started
treating it as the thing that actually governs what the system is willing
to say.
