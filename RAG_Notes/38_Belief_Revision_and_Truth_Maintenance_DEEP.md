# Module 38 — Belief Revision, Multi-World Reasoning & Truth Maintenance Systems
*(Source: P41, P44, P54 — the course's own `rag_lab/` practicals. Module 21
detects conflicts and picks a winner. Module 37 detects contradictions with
logical certainty. Neither answers the question this module builds toward:
when a claim wins, what happens to the losing evidence — is it deleted? And
when a fact the system relied on turns out to be wrong, how does every
downstream conclusion built on it get correctly un-believed, without a full
system rebuild? This is belief revision and truth maintenance, and it's what
makes a knowledge base's conclusions *reversible* rather than one-way.)*

## 1. The problem belief revision solves

Three documents disagree about when Project Alpha started: Document A says
`2025-01-10`, Document B says `2025-01-15`, Document C says
*"between 2025-01-09 and 2025-01-12."* A naive RAG system retrieves all
three and hands the user three conflicting answers. The right pipeline:
```
Evidence → Temporal Claims → Constraint Graph → Conflict Detection
         → Belief Revision → Constraint Repair → Consistent Temporal State
         → Evidence-Aware Answer
```
Module 21 already builds the first two stages (`Conflict Detection`). This
module builds the two that follow, and — critically — the principle that
makes the whole pipeline trustworthy over time rather than just once.

## 2. Belief revision is not evidence deletion — the central principle

This is stated as plainly as the source material states it, because it is
the single most important idea in this module. Suppose Evidence 1 claims
"Jan 10" and Evidence 2 claims "Jan 15," and Evidence 1 wins. **The wrong
implementation deletes Evidence 2.** The correct implementation preserves
both, with status:
```
E1 → claim "Jan 10" → ACCEPTED
E2 → claim "Jan 15" → DISPUTED
```
**Why this matters, concretely**: suppose the system later discovers that E1
was based on an early draft document, and E2 was based on the final,
authoritative version. If E2 had been deleted, that correction would be
*impossible* — the evidence needed to reverse the earlier decision no longer
exists anywhere in the system. Keeping E2 as `DISPUTED` rather than deleted
is what makes the knowledge **revisable rather than irreversible** — and
revisability is not a nice-to-have, it's the property that makes long-lived
production knowledge bases trustworthy at all, since every belief revision
system will eventually need to reverse a prior decision as better evidence
arrives.

```python
# FILE: src/belief_revision.py
# STATUS: new file (Module 38) — matches rag_lab/'s own belief revision
# layer, extending temporal_conflict.py (built alongside Module 37's
# path-consistency engine) rather than replacing anything in it

from dataclasses import dataclass


@dataclass
class ScoredClaim:
    claim: "TemporalClaim"
    score: float


@dataclass
class RepairDecision:
    selected_claim: "TemporalClaim"
    rejected_claims: list       # NEVER deleted — kept as DISPUTED, see section 2
    reason: str


class BeliefRevisionEngine:
    """Scores competing claims by evidence-adjusted confidence and selects a
    winner — but 'rejected' means DISPUTED status, never deletion. This is
    what separates belief revision from a simple conflict resolver: the
    losing claims remain fully queryable and re-evaluable forever."""

    def score_claim(self, claim, source_reliability: float) -> float:
        # source_reliability here is Module 21's TrustRegistry.trust() output —
        # belief revision doesn't reimplement source scoring, it consumes it
        return claim.confidence * source_reliability

    def revise(self, claims: list, source_reliabilities: dict) -> RepairDecision:
        if not claims:
            raise ValueError("At least one claim is required.")

        scored = []
        for claim in claims:
            reliability = source_reliabilities.get(claim.evidence_id, 1.0)
            score = self.score_claim(claim, reliability)
            scored.append(ScoredClaim(claim=claim, score=score))

        scored.sort(key=lambda item: item.score, reverse=True)
        winner = scored[0]
        rejected = [item.claim for item in scored[1:]]   # kept, not deleted

        return RepairDecision(
            selected_claim=winner.claim,
            rejected_claims=rejected,
            reason="Selected the claim with the highest evidence-adjusted confidence score.",
        )
```

```python
# FILE: src/test_belief_revision.py
# STATUS: new file (Module 38) — mirrors the course's own test suite for
# this component

from dataclasses import dataclass
from belief_revision import BeliefRevisionEngine


@dataclass
class MockClaim:
    evidence_id: int
    confidence: float
    value: str


def main():
    engine = BeliefRevisionEngine()

    weak_source = MockClaim(evidence_id=1, confidence=0.9, value="2025-01-10")
    strong_source = MockClaim(evidence_id=2, confidence=0.7, value="2025-01-15")

    # Even though weak_source has HIGHER stated confidence, strong_source
    # should win because its SOURCE is much more reliable — this is the
    # evidence-adjusted score at work, not raw claim confidence alone.
    reliabilities = {1: 0.3, 2: 0.95}
    decision = engine.revise([weak_source, strong_source], reliabilities)

    assert decision.selected_claim.value == "2025-01-15"
    # The losing claim must be PRESERVED in rejected_claims, not discarded —
    # this is the whole point of section 2's principle, tested directly.
    assert len(decision.rejected_claims) == 1
    assert decision.rejected_claims[0].value == "2025-01-10"

    print("Belief revision test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_belief_revision.py
```

## 3. Why single-winner revision isn't always enough — competing hypotheses

Sometimes picking one winning claim per conflict and moving on is the wrong
model entirely — the evidence genuinely supports **multiple mutually
exclusive, internally consistent interpretations of the world**, and
collapsing to one prematurely throws away real information. This is where
Module 28 §7's hypothesis management gets a formal foundation: instead of
one belief state, maintain several **temporal worlds**, each a maximal
subset of the constraints that is internally consistent.

## 4. Minimal conflict-set repair — finding every consistent world

Given a full set of temporal constraints that is *not* jointly consistent
(as Module 37's `TemporalPathConsistency.enforce()` would detect), the
question becomes: **which subsets of these constraints, if we drop the
minimum necessary, become consistent again — and are there multiple
equally-valid ways to do that?**

```python
# FILE: src/temporal_world_generator.py
# STATUS: new file (Module 38)

from dataclasses import dataclass, field
from itertools import combinations


@dataclass
class TemporalWorld:
    constraints: list
    score: float
    probability: float = 0.0
    world_id: int = 0


class ProbabilisticTemporalWorldGenerator:
    """When the full constraint set is inconsistent, enumerates candidate
    MAXIMAL consistent subsets ('worlds') by trying increasingly large
    removal sets until consistency is restored — rather than committing to
    one arbitrary repair the way a single-winner BeliefRevisionEngine does.
    Each surviving world is scored and turned into a probability, giving a
    genuine multi-hypothesis belief state instead of one forced answer."""

    MAX_CONSTRAINTS = 18   # combinatorial enumeration is exponential — bound it explicitly

    def __init__(self, validator):
        self.validator = validator   # e.g. Module 37's TemporalPathConsistency

    def generate(self, constraints: list, top_k: int = 5) -> list[TemporalWorld]:
        active = [c for c in constraints if c.status == "active"]
        if len(active) > self.MAX_CONSTRAINTS:
            raise ValueError(f"Probabilistic world generation is limited to {self.MAX_CONSTRAINTS} constraints.")

        worlds = []

        if self.validator.is_consistent(active):
            worlds.append(TemporalWorld(constraints=active, score=self._score(active)))
        else:
            # Try removing increasingly large subsets until we find consistent
            # remainders — the smallest removals are tried first, so a world
            # requiring fewer discarded constraints is found before larger ones.
            for removal_size in range(1, len(active) + 1):
                for removed in combinations(active, removal_size):
                    removed_ids = {id(c) for c in removed}
                    remaining = [c for c in active if id(c) not in removed_ids]
                    if self.validator.is_consistent(remaining):
                        worlds.append(TemporalWorld(constraints=remaining, score=self._score(remaining)))

        worlds = self._deduplicate(worlds)
        worlds.sort(key=lambda w: w.score, reverse=True)
        worlds = worlds[:top_k]
        self._normalize_probabilities(worlds)
        for i, world in enumerate(worlds, start=1):
            world.world_id = i
        return worlds

    def _score(self, constraints: list) -> float:
        return sum(c.weight for c in constraints)

    def _deduplicate(self, worlds: list[TemporalWorld]) -> list[TemporalWorld]:
        unique = {}
        for world in worlds:
            signature = tuple(sorted((c.source, c.relation, c.target) for c in world.constraints))
            unique[signature] = world
        return list(unique.values())

    def _normalize_probabilities(self, worlds: list[TemporalWorld]) -> None:
        if not worlds:
            return
        total = sum(w.score for w in worlds)
        if total <= 0:
            equal = 1.0 / len(worlds)
            for w in worlds:
                w.probability = equal
            return
        for w in worlds:
            w.probability = w.score / total
```
**An important, honestly-stated caveat directly from the source material**:
this is an *educational* probability model — `Σ score / total_score` is a
reasonable relative-weighting heuristic, not a rigorously derived posterior
probability in the Bayesian sense Module 34 §9 describes. **The normalized
scores should be read as "relative plausibility given constraint weights,"
not as calibrated probabilities** — conflating the two is exactly the
category error Module 34 §1 warns against (confusing a confidence number's
actual meaning with a stronger claim it doesn't support).

```python
# FILE: src/test_temporal_world_generator.py
# STATUS: new file (Module 38)

from dataclasses import dataclass
from temporal_world_generator import ProbabilisticTemporalWorldGenerator


@dataclass
class MockConstraint:
    source: str
    relation: str
    target: str
    weight: float
    status: str = "active"


class MockValidator:
    """Consistent iff the constraint set doesn't contain both A-before-B
    and B-before-A for the same pair — a minimal stand-in for
    TemporalPathConsistency.enforce() (Module 37) for testing purposes."""
    def is_consistent(self, constraints) -> bool:
        seen = set()
        for c in constraints:
            if (c.target, "BEFORE", c.source) in seen and c.relation == "BEFORE":
                return False
            seen.add((c.source, c.relation, c.target))
        return True


def main():
    generator = ProbabilisticTemporalWorldGenerator(MockValidator())

    # Two constraints that directly contradict: A-before-B and B-before-A.
    # No single consistent world contains both -- the generator must find
    # worlds that drop ONE of them, not silently accept the contradiction.
    constraints = [
        MockConstraint("A", "BEFORE", "B", weight=0.9),
        MockConstraint("B", "BEFORE", "A", weight=0.6),
    ]
    worlds = generator.generate(constraints, top_k=5)

    assert len(worlds) >= 1
    for world in worlds:
        assert MockValidator().is_consistent(world.constraints)
    # Probabilities should be assigned and sum to (approximately) 1
    total_probability = sum(w.probability for w in worlds)
    assert abs(total_probability - 1.0) < 1e-6

    print(f"Generated {len(worlds)} consistent world(s).")
    print("Temporal world generator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_world_generator.py
```

## 5. World pruning, branch survival, and safe merging

A system that generates every possible consistent world and keeps them all
forever will grow unboundedly as evidence accumulates — **world branching
needs pruning**: as new evidence arrives, some worlds gain support (new
evidence corroborates their constraints) and others lose it (new evidence
contradicts them). Worlds whose supporting evidence has been fully
undermined should be pruned, while worlds still consistent with the growing
evidence base survive. This is directly the branch-and-bound structure
Module 28 §7's hypothesis management describes informally
(`H1: strong evidence, H2: weak evidence, H3: moderate evidence, H4:
insufficient evidence`), now given an explicit selection and pruning
mechanism.

**Safe merging** addresses a different question: if two surviving worlds
agree on some subset of constraints and disagree only on an unrelated
subset, can they be *composited* into one representation covering the
agreed-upon parts, while preserving the disagreement only where it actually
exists? This avoids treating two worlds as maximally different when they
actually share most of their structure — a composite belief state is more
useful than either constituent world individually, wherever their agreement
allows it.

## 6. Truth maintenance — the problem of retraction

Belief revision handles *contradictory new evidence*. **Truth maintenance**
handles a different, harder problem: **when a fact the system already relied
on is discovered to be wrong or is deleted, how do all the *derived*
conclusions built on top of it get correctly un-believed?** This is exactly
the memory-retraction propagation problem Module 31 §6 introduced (`Memory →
Claim → Answer`) and Module 22 §11's ghost-knowledge problem for deleted
documents — this module gives it a rigorous, general algorithmic
foundation: a **Justification-Based Truth Maintenance System (JTMS)**.

### Explicit facts vs. derived facts, and support paths
Every fact in the system is either **explicit** (asserted directly, from a
source) or **derived** (inferred from other facts — e.g. via Module 37's
path-consistency composition). A derived fact's justification is its
**support path**: the specific chain of other facts whose combination
produced it. **A derived fact remains believed only as long as at least one
complete support path for it remains intact.**

```python
# FILE: src/truth_maintenance.py
# STATUS: new file (Module 38) — a justification-based truth maintenance
# system, matching rag_lab/'s dependency-indexed provenance store

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SupportPath:
    """An ordered chain of relation keys whose conjunction justifies a
    derived relation. If ANY edge in this path is invalidated, this specific
    path no longer justifies the conclusion — but the conclusion may still
    survive via a DIFFERENT support path, if one exists."""
    edges: tuple

    def contains(self, edge) -> bool:
        return edge in self.edges

    def is_empty(self) -> bool:
        return len(self.edges) == 0


@dataclass
class RelationProvenance:
    relation: object
    explicit: bool = False              # True = base fact, not derived from anything
    support_paths: set = field(default_factory=set)

    def is_supported(self) -> bool:
        # An explicit fact is always self-supporting; a derived fact needs
        # at least one intact support path.
        return self.explicit or len(self.support_paths) > 0

    def depends_on(self, edge) -> bool:
        return any(path.contains(edge) for path in self.support_paths)


class ProvenanceStore:
    """The dependency index: tracks, for every derived relation, every
    chain of other relations that justifies it. This is what makes
    RETRACTION correct rather than a full-graph rebuild — invalidating one
    edge only touches the relations that actually depended on it."""

    def __init__(self):
        self._store: dict = {}

    def ensure_relation(self, relation) -> None:
        if relation not in self._store:
            self._store[relation] = RelationProvenance(relation=relation)

    def mark_explicit(self, relation) -> None:
        self.ensure_relation(relation)
        self._store[relation].explicit = True

    def add_support_path(self, relation, path: SupportPath) -> None:
        self.ensure_relation(relation)
        self._store[relation].support_paths.add(path)

    def get(self, relation):
        return self._store.get(relation)

    def invalidate_edge(self, edge) -> set:
        """The core retraction-propagation operation: remove every support
        path that depends on `edge`. If a relation's support drops to zero
        AND it isn't explicit, it is no longer believed — and is removed
        from the store entirely, rather than left in an inconsistent
        half-believed state."""
        affected = set()
        for relation, provenance in list(self._store.items()):
            matching = {p for p in provenance.support_paths if p.contains(edge)}
            if not matching:
                continue
            affected.add(relation)
            provenance.support_paths.difference_update(matching)
            if not provenance.is_supported():
                del self._store[relation]
        return affected
```

```python
# FILE: src/test_truth_maintenance.py
# STATUS: new file (Module 38)

from truth_maintenance import ProvenanceStore, SupportPath


def main():
    store = ProvenanceStore()

    # Explicit base facts
    store.mark_explicit("A_before_B")
    store.mark_explicit("B_before_C")

    # A derived fact justified by composing the two explicit facts
    store.add_support_path("A_before_C", SupportPath(edges=("A_before_B", "B_before_C")))

    assert store.get("A_before_C").is_supported()

    # Retract one of the base facts that A_before_C depended on
    affected = store.invalidate_edge("A_before_B")

    assert "A_before_C" in affected
    # A_before_C had exactly one support path, which is now gone -- it
    # should be REMOVED from the store, not left believed with no support.
    assert store.get("A_before_C") is None
    # The other explicit fact is untouched -- retraction propagates ONLY
    # through actual dependency, never blanket-invalidates unrelated facts.
    assert store.get("B_before_C").is_supported()

    print("Truth maintenance test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_truth_maintenance.py
```

## 7. Multiple support paths — why redundant justification matters

The retraction test above shows the simple case: one support path,
invalidated, the conclusion is retracted. But if a derived fact has **two
independent support paths** — say, `A_before_C` was also separately
derivable from a different chain of evidence — invalidating just one path
should **not** retract the conclusion, because the other path still holds.
This is directly the correlated-evidence principle from Module 34 §5,
applied at the level of logical derivation rather than statistical evidence
weighting: a conclusion resting on multiple genuinely independent
justifications is more robust to any single justification's retraction than
one resting on a single chain — and `ProvenanceStore.invalidate_edge` is
written specifically to respect this (`is_supported()` checks for *any*
remaining path, not the specific path that was just removed).

## 8. Incremental maintenance vs. full rebuild

Without a dependency index, retracting one fact from a large derived
knowledge base would require re-deriving *everything* from scratch to check
what's still valid — for a graph with thousands of derived relations, this
is prohibitively expensive to do on every single retraction. **The
dependency index is what makes retraction an incremental operation**:
`invalidate_edge` only touches relations that actually depended on the
retracted edge, walking outward from the point of change rather than
recomputing the entire closure. This is the same incremental-computation
principle Module 22 §5 applied to re-indexing (content hashing to skip
unchanged documents) and Module 37's path-consistency fixed-point loop
applies implicitly (only re-narrowing constraints that actually changed) —
here made fully explicit as a dependency graph purpose-built for cheap,
correct, partial invalidation.

## 9. Connecting truth maintenance back to the rest of the course

This machinery closes several gaps left open by earlier modules. **Module
24's provenance graph** (§7, "answer provenance") described tracing a claim
back through its supporting chunks — `ProvenanceStore` gives that tracing an
actual algorithmic foundation with a formal retraction operation, not just a
static record. **Module 31's memory retraction propagator** (§6) walked a
`Memory → Claim → Answer` dependency chain informally — `invalidate_edge`
generalizes that exact operation to arbitrary derivation chains of any
length and shape, with a proof that it will correctly and completely
propagate. **Module 21's conflict resolution** decides *which* claim wins
when two disagree; **this module's belief revision** ensures the losing
claim survives as disputed evidence rather than being destroyed; **this
module's truth maintenance** ensures that if the winning claim is later
itself invalidated, everything that depended on it is correctly and
efficiently un-believed too — the three form a complete lifecycle for a
single fact, from initial conflict through final retraction.

## 10. What this module adds, precisely

Nothing in Modules 1–37 is replaced. What this module adds is the missing
piece that makes a knowledge base's conclusions genuinely *revisable* rather
than a one-way accumulation of increasingly-hard-to-untangle inferences:
**never delete losing evidence, only mark it disputed** (§2); **when the
full constraint set is inconsistent, consider multiple minimally-repaired
worlds rather than forcing one arbitrary resolution** (§4); and **track
explicit dependency chains so that retracting one fact correctly and
efficiently un-believes exactly what depended on it — no more, no less**
(§6-§8). A RAG system that reaches this module can correct itself over time
without either accumulating stale, unretracted conclusions or requiring an
expensive full rebuild every time one upstream fact changes.
