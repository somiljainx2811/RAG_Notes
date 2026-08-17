# Module 41 — Claim Dependency Graphs, Confidence Propagation & Interval-Level Evidence Attribution
*(Source: P75, P78 — the course's own `rag_lab/` practicals, closing the
temporal/belief/calibration arc Modules 37–40 opened. Module 34 §16 stated
the principle informally: "you can't just multiply confidences, because
claims may be correlated." This module builds the actual propagation
algorithm — with a specific, justified choice of aggregation function — and
then goes one level finer than any prior module: not just *whether* a piece
of evidence supports a claim, but *which specific sub-interval* of the
claim's timespan it actually covers.)*

## 1. The problem: confidence doesn't compose by simple multiplication

Module 34 flagged this but didn't resolve it: if claim `C3` depends on `C1`
(confidence 0.90) and `C2` (confidence 0.70), what confidence should `C3`
itself carry? Naive independent multiplication (`0.9 × 0.7 = 0.63`) assumes
independence that provenance-tracked claims often don't have (Module 40's
`dependency_score` exists precisely because that assumption frequently
fails). The question this module answers concretely: **given a claim's own
local confidence and its parents' propagated confidence, what is the
correct combination rule — and why?**

## 2. The claim dependency graph

```python
# FILE: src/claim_dependency_graph.py
# STATUS: new file (Module 41) — matches rag_lab/'s own
# src/claim_dependency_graph.py

class ClaimDependencyGraph:
    """A DAG of claims: each claim has a LOCAL confidence (how strong is the
    direct evidence for THIS claim alone) and a set of PARENT claims it
    depends on (claims that must also hold for this one to be meaningful).
    This is a formalization of the claim hierarchy Module 28 section 7's
    hypothesis management and Module 32 section 1's claim-level evaluation
    both used informally."""

    def __init__(self):
        self.claims: dict[str, dict] = {}
        self.dependencies: dict[str, list[str]] = {}

    def add_claim(self, claim_id: str, local_confidence: float) -> None:
        if not 0.0 <= local_confidence <= 1.0:
            raise ValueError("local_confidence must be between 0.0 and 1.0")
        self.claims[claim_id] = {"local_confidence": local_confidence}

    def add_dependency(self, claim_id: str, depends_on: str) -> None:
        if claim_id not in self.claims or depends_on not in self.claims:
            raise ValueError("Both claims must be added before creating a dependency.")
        self.dependencies.setdefault(claim_id, []).append(depends_on)

    def parents(self, claim_id: str) -> list[str]:
        return list(self.dependencies.get(claim_id, []))

    def children(self, claim_id: str) -> list[str]:
        return [cid for cid, parents in self.dependencies.items() if claim_id in parents]

    def roots(self) -> list[str]:
        return [cid for cid in self.claims if cid not in self.dependencies]
```

## 3. Confidence propagation — and why the minimum, not the product, of parents

```python
# FILE: src/claim_confidence_propagation.py
# STATUS: new file (Module 41) — matches rag_lab/'s own
# src/claim_confidence_propagation.py

class ClaimConfidencePropagation:
    """Propagates confidence top-down through a dependency DAG via
    memoized recursion, with explicit CYCLE DETECTION during traversal
    (the 'visiting' set below) -- structurally the same white/gray/black
    pattern Module 40's cycle detector uses, applied here to computation
    order rather than structural validation."""

    def __init__(self, dependency_discount: float = 1.0):
        if not 0.0 < dependency_discount <= 1.0:
            raise ValueError("dependency_discount must be > 0 and <= 1")
        self.dependency_discount = float(dependency_discount)

    def propagate(self, claims: dict, dependencies: dict) -> dict[str, float]:
        propagated: dict[str, float] = {}
        visiting: set[str] = set()

        def calculate(claim_id: str) -> float:
            if claim_id in propagated:
                return propagated[claim_id]
            if claim_id in visiting:
                raise ValueError("Cycle detected in claim dependencies")

            visiting.add(claim_id)
            local_confidence = float(claims[claim_id]["local_confidence"])
            parents = dependencies.get(claim_id, [])

            if not parents:
                result = local_confidence
            else:
                parent_confidences = [calculate(parent) for parent in parents]
                # THE KEY DESIGN CHOICE: minimum, not product, not average.
                dependency_confidence = min(parent_confidences)
                result = local_confidence * dependency_confidence * self.dependency_discount

            visiting.remove(claim_id)
            propagated[claim_id] = result
            return result

        for claim_id in claims:
            calculate(claim_id)
        return propagated
```

**Why the minimum, worked through concretely.** Suppose `C1 = 0.90`,
`C2 = 0.70`, and `C3` depends on *both* `C1` and `C2` — meaning `C3` is only
meaningful if both of its prerequisites actually hold. `min(0.90, 0.70) =
0.70`: **the downstream claim is constrained by its weakest required
dependency, because a chain of reasoning is only as strong as its weakest
link — a claim cannot be more confident than the least-confident thing it
depends on.** If `C3`'s own local confidence is 0.90, the propagated result
is `0.90 × 0.70 × discount = 0.63`. This is deliberately conservative: it
will never overstate confidence in a derived claim, which is exactly the
right bias per Module 34 §17's abstention principle — an under-confident
system prompts extra verification it didn't strictly need; an
over-confident one ships a wrong answer with unjustified authority.

**Why not the product of all parents, or the average?** A product
(`0.90 × 0.70 = 0.63` for two parents, but scaling down further with each
additional dependency regardless of how strong they all are) would punish a
claim for having *many* strong dependencies just as much as for having one
weak one — structurally wrong, since ten independently strong prerequisites
shouldn't erode confidence the way one weak one should. An average
(`(0.90+0.70)/2 = 0.80`) would let a strong dependency mask a weak one
entirely — exactly the failure the minimum is designed to prevent. **The
`dependency_discount` factor is separate and orthogonal**: it applies a flat
penalty for the *act of depending on something at all* — modeling the
generic risk that any derivation step introduces, distinct from how strong
the specific parents happen to be.

```python
# FILE: src/test_claim_confidence_propagation.py
# STATUS: new file (Module 41)

from claim_confidence_propagation import ClaimConfidencePropagation


def main():
    claims = {
        "claim_a": {"local_confidence": 0.90},
        "claim_b": {"local_confidence": 0.70},
        "claim_c": {"local_confidence": 0.90},
    }
    dependencies = {"claim_c": ["claim_a", "claim_b"]}

    propagator = ClaimConfidencePropagation(dependency_discount=1.0)
    result = propagator.propagate(claims, dependencies)

    assert abs(result["claim_a"] - 0.90) < 1e-9   # root claim: unaffected by propagation
    assert abs(result["claim_b"] - 0.70) < 1e-9
    # claim_c: 0.90 (local) * min(0.90, 0.70) * 1.0 = 0.63
    assert abs(result["claim_c"] - 0.63) < 1e-9

    # A cyclic dependency must raise, not silently compute a wrong answer or infinite-loop
    cyclic_claims = {"x": {"local_confidence": 0.9}, "y": {"local_confidence": 0.8}}
    cyclic_deps = {"x": ["y"], "y": ["x"]}
    try:
        propagator.propagate(cyclic_claims, cyclic_deps)
        assert False, "expected a ValueError for a cyclic dependency graph"
    except ValueError:
        pass

    print(f"Propagated claim_c confidence: {result['claim_c']:.3f}")
    print("Claim confidence propagation test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_claim_confidence_propagation.py
```

## 4. Explainable provenance — walking the "why" chain

Computing a propagated confidence is only half the value; the other half is
being able to explain it to a human.

```python
# FILE: src/claim_provenance.py
# STATUS: new file (Module 41) — matches rag_lab/'s own src/claim_provenance.py

class ClaimProvenance:
    """Recursively walks the dependency chain, pairing each ancestor claim
    with its own supporting evidence -- a concrete, human-readable
    implementation of exactly what Module 24 section 12 described as
    'explainable retrieval' and Module 40 section 4 built for the
    persistent graph, here specialized for CLAIMS with local evidence
    attached at every step."""

    def __init__(self):
        self.evidence_links: dict[str, list[str]] = {}

    def add_evidence(self, claim_id: str, evidence_id: str) -> None:
        links = self.evidence_links.setdefault(claim_id, [])
        if evidence_id not in links:
            links.append(evidence_id)

    def get_evidence(self, claim_id: str) -> list[str]:
        return list(self.evidence_links.get(claim_id, []))

    def explain(self, claim_id: str, dependencies: dict) -> list[dict]:
        visited: set[str] = set()

        def walk(current: str) -> list[dict]:
            if current in visited:
                return []   # cycle guard -- structurally the same defense as propagate()'s visiting set
            visited.add(current)
            result = [{"claim_id": current, "evidence": self.get_evidence(current)}]
            for parent in dependencies.get(current, []):
                result.extend(walk(parent))
            return result

        return walk(claim_id)
```
Calling `explain("claim_c", dependencies)` returns an ordered trace —
`claim_c`'s own evidence, then `claim_a`'s, then `claim_b`'s — that can be
rendered directly as a citation trail: *"C3 (confidence 0.63) depends on C1
(confidence 0.90, evidence: [E1, E2]) and C2 (confidence 0.70, evidence:
[E3])."* This is the concrete mechanism `AnswerProvenance` (Module 24 §8)
and `ClaimProvenance` (Module 24 §8's dataclass of the same name, one layer
up) should call when a user asks *"why do you believe this?"* — not a
prose-generated explanation the model improvises, but a structural walk of
the actual dependency graph.

## 5. Interval-level evidence attribution — the finer question this module adds

Everything so far treats "does evidence E support claim C" as binary. But a
claim can have a broad validity window while evidence only actually covers
*part* of it: claim `C` says *"the policy applies from 2020 to 2026,"* and
evidence `E1` only documents `2020–2022`, evidence `E2` only documents
`2023–2024`, and `2025–2026` has **no evidence at all**. Module 34's claim-
level confidence and Module 32's groundedness matrix both operate at the
whole-claim level — neither has a mechanism to say *"this claim is well-
supported for part of its stated range and completely unsupported for the
rest."*

```python
# FILE: src/evidence_coverage.py
# STATUS: new file (Module 41) — matches rag_lab/'s own src/evidence_coverage.py

from temporal_interval_algebra import TemporalInterval   # Module 37


class EvidenceCoverage:
    """Computes the ACTUAL temporal overlap between a claim's stated
    validity interval and a piece of evidence's own validity interval --
    directly reusing Module 37's TemporalInterval rather than reimplementing
    interval math, since this is exactly the same algebra applied to
    evidence-to-claim coverage instead of fact-to-fact relations."""

    def intersection(self, claim, evidence) -> TemporalInterval | None:
        claim_interval = TemporalInterval(claim.valid_from, claim.valid_to)
        evidence_interval = TemporalInterval(evidence.valid_from, evidence.valid_to)
        if not claim_interval.overlaps(evidence_interval):
            return None
        start = max(claim_interval.start, evidence_interval.start)
        end = min(claim_interval.end, evidence_interval.end)
        return TemporalInterval(start, end)

    def is_covered(self, claim, evidence) -> bool:
        return self.intersection(claim, evidence) is not None
```

## 6. Temporal segmentation — breaking a claim into its actually-evidenced pieces

```python
# FILE: src/temporal_segmentation.py
# STATUS: new file (Module 41) — matches rag_lab/'s own src/temporal_segmentation.py

class TemporalSegmentation:
    """Collects every boundary point where the evidence situation could
    change within a claim's validity window (the claim's own start/end,
    plus every evidence item's start/end that falls inside it), then slices
    the claim into segments between consecutive boundaries. Each resulting
    segment has a UNIFORM evidence situation throughout -- no evidence item
    starts or ends partway through any single segment."""

    def segment(self, claim, evidence_items: list) -> list[TemporalInterval]:
        claim_interval = TemporalInterval(claim.valid_from, claim.valid_to)
        boundaries = set()

        if claim_interval.start is not None:
            boundaries.add(claim_interval.start)
        if claim_interval.end is not None:
            boundaries.add(claim_interval.end)

        for evidence in evidence_items:
            if evidence.valid_from is not None and claim_interval.contains_date(evidence.valid_from):
                boundaries.add(evidence.valid_from)
            if evidence.valid_to is not None and claim_interval.contains_date(evidence.valid_to):
                boundaries.add(evidence.valid_to)

        ordered = sorted(boundaries)
        return [TemporalInterval(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)]
```

```python
# FILE: src/segment_scoring.py
# STATUS: new file (Module 41)

from evidence_coverage import EvidenceCoverage


class SegmentScoring:
    """Scores each segment independently by which evidence actually covers
    it -- turning ONE claim-level confidence number into a per-segment
    profile: 'well-supported here, unsupported there.' This is the
    fine-grained answer Module 32's claim-level matrix and Module 34's
    claim compilation (section 15) both needed but never had a mechanism
    to compute for claims with a non-trivial validity window."""

    def __init__(self, coverage: EvidenceCoverage):
        self.coverage = coverage

    def score(self, segment, claim, evidence_items: list) -> dict:
        covering_evidence = [e for e in evidence_items if self.coverage.is_covered(
            type(claim)(claim_id=claim.claim_id, local_confidence=claim.local_confidence,
                        valid_from=segment.start, valid_to=segment.end), e)]
        if not covering_evidence:
            return {"segment": segment, "status": "UNSUPPORTED", "confidence": 0.0}
        best = max(e.confidence for e in covering_evidence)
        return {"segment": segment, "status": "SUPPORTED", "confidence": best,
                "evidence_count": len(covering_evidence)}
```

```python
# FILE: src/test_temporal_segmentation.py
# STATUS: new file (Module 41)

from dataclasses import dataclass
from temporal_segmentation import TemporalSegmentation
from evidence_coverage import EvidenceCoverage
from segment_scoring import SegmentScoring


@dataclass
class MockClaim:
    claim_id: str
    local_confidence: float
    valid_from: str
    valid_to: str


@dataclass
class MockEvidence:
    evidence_id: str
    confidence: float
    valid_from: str
    valid_to: str


def main():
    claim = MockClaim("policy_applies", 0.9, "2020-01-01", "2026-01-01")
    evidence = [
        MockEvidence("E1", 0.95, "2020-01-01", "2022-01-01"),
        MockEvidence("E2", 0.80, "2023-01-01", "2024-01-01"),
        # deliberately no evidence for 2024-2026
    ]

    segmenter = TemporalSegmentation()
    segments = segmenter.segment(claim, evidence)

    # Should produce boundaries at 2020, 2022, 2023, 2024, 2026 -> 4 segments
    assert len(segments) == 4

    coverage = EvidenceCoverage()
    scorer = SegmentScoring(coverage)
    results = [scorer.score(seg, claim, evidence) for seg in segments]

    statuses = [r["status"] for r in results]
    # The gap between E1 and E2 (2022-2023), and the tail after E2
    # (2024-2026), must show up as UNSUPPORTED -- not silently inherit the
    # claim's overall 0.9 confidence.
    assert "UNSUPPORTED" in statuses
    assert statuses.count("SUPPORTED") == 2

    print(f"Segment statuses: {statuses}")
    print("Temporal segmentation test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_segmentation.py
```

## 7. What interval-level attribution changes about generated answers

Once a claim has a per-segment evidence profile instead of one number, the
answer compiler (Module 34 §15) can say something categorically more honest
than either a single confidence figure or a blanket qualifier: *"This policy
applied from 2020–2022 (well documented) and 2023–2024 (documented), but we
found no evidence covering 2024–2026 — the policy's status during that
period is unconfirmed."* This is a direct, mechanical upgrade to Module 21
§13's "never hide a conflict" principle, extended from *disagreement*
between sources to *gaps* in temporal coverage — a failure mode that isn't a
conflict at all (nothing contradicts the claim), just silence, which a
purely claim-level confidence score cannot distinguish from full coverage at
slightly lower confidence.

## 8. Connecting this module to the rest of the course

`ClaimConfidencePropagation` gives Module 34 §16's "uncertainty
propagation... requires dependency-aware handling" an actual, justified
algorithm rather than a stated requirement. `ClaimProvenance.explain()` is
the literal implementation Module 24 §12's "explainable retrieval" and
Module 40 §7's connection notes both pointed toward without building.
`EvidenceCoverage` and `TemporalSegmentation` directly reuse Module 37's
`TemporalInterval` — no new interval math was invented for this module,
only a new *application* of the existing algebra to evidence-versus-claim
coverage rather than fact-versus-fact relations. And `SegmentScoring`'s
output is exactly the kind of finer-grained signal Module 32 §1's claim-
level `groundedness` metric should aggregate over, for any claim whose
validity spans a meaningful time range rather than being a single
point-in-time assertion.

## 9. What this module adds, precisely

Nothing in Modules 1–40 is replaced. This module supplies two pieces of
machinery that were referenced but never built: a **justified** (not just
asserted) confidence-propagation rule for dependent claims — minimum of
parents, not product or average, with an explicit rationale for why — and a
temporal-segmentation engine that answers a question no prior module could:
not just "is this claim supported," but "for exactly which portion of its
claimed validity window is it supported, and where, specifically, does the
evidence run out."
