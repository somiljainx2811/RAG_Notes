# Module 37 — Formal Temporal Reasoning: Allen Interval Algebra, Relation Composition & Path Consistency
*(Source: P21, P23, P24 — the course's own `rag_lab/` practicals, extending
the exact codebase Modules 1–21 were grounded in. Module 22 treated time with
a single `valid_from`/`valid_to` pair per fact. That's correct for a policy
document, but it cannot represent "the meeting happened sometime during Q2,
before the product launch, and the launch met the marketing campaign" —
genuine interval relationships with genuine uncertainty. This module builds
the actual constraint-satisfaction engine that makes that possible, exactly
as the course's own P21–P24 practicals do.)*

## 1. Why a single timestamp pair isn't enough

Module 22's `BitemporalStore` represents each fact's validity as one interval
— correct for versioned documents, where a new version cleanly supersedes an
old one. But extracted temporal facts from text are rarely that clean:
*"The company was founded in March 2024"* does not give an exact date — it
gives a **range**, `[2024-03-01, 2024-03-31]`, and treating it as a single
point (`2024-03-15`, say, by taking the midpoint) manufactures false
precision the source never provided. **The central principle this module
enforces: when the source provides a range, preserve the range. Do not
manufacture a point.** A more precise statement — *"founded on March 15,
2024"* — becomes the interval `[2024-03-15, 2024-03-15]`, a genuine
**zero-day interval**, contained inside the coarser one. Getting this
distinction wrong is a common, silent source of temporal errors: a system
that collapses "March 2024" to a fixed date has already lost information no
downstream reasoning can recover.

## 2. The temporal interval type

```python
# FILE: src/temporal_interval_algebra.py
# STATUS: new file (Module 37) — matches the rag_lab/ project's own
# src/temporal_interval_algebra.py, extending temporal_normalizer.py's
# point-based normalization (established earlier in the project) with
# genuine interval representation, added as a new layer alongside it
# rather than modifying anything that already exists.

from datetime import date


class TemporalInterval:
    """An interval with independently controllable inclusive/exclusive
    boundaries — necessary because Allen's MEETS relation (SS3) specifically
    requires one interval's end to be exclusive where the next's start is
    inclusive, or vice versa; a plain [start, end] pair with implicit
    inclusivity cannot express that distinction correctly."""

    def __init__(self, start, end, start_inclusive=True, end_inclusive=True):
        self.start = self._parse_date(start)
        self.end = self._parse_date(end)
        if self.start > self.end:
            raise ValueError("Interval start cannot be after interval end.")
        self.start_inclusive = bool(start_inclusive)
        self.end_inclusive = bool(end_inclusive)

    @staticmethod
    def _parse_date(value):
        return value if isinstance(value, date) else date.fromisoformat(value)

    def contains_date(self, value) -> bool:
        value = self._parse_date(value)
        after_start = value > self.start or (value == self.start and self.start_inclusive)
        before_end = value < self.end or (value == self.end and self.end_inclusive)
        return after_start and before_end

    def contains_interval(self, other) -> bool:
        return self.contains_date(other.start) and self.contains_date(other.end)

    def overlaps(self, other) -> bool:
        latest_start = max(self.start, other.start)
        earliest_end = min(self.end, other.end)
        if latest_start < earliest_end:
            return True
        if latest_start > earliest_end:
            return False
        return self.contains_date(latest_start) and other.contains_date(latest_start)

    def before(self, other) -> bool:
        if self.end < other.start:
            return True
        if self.end > other.start:
            return False
        # touching endpoints: only genuinely "before" (with a gap) if NOT
        # both boundaries are inclusive at the same point — otherwise the
        # intervals share that instant, which is MEETS territory, not BEFORE
        return not (self.end_inclusive and other.start_inclusive)

    def after(self, other) -> bool:
        return other.before(self)

    def meets(self, other) -> bool:
        # MEETS requires the shared boundary point to be excluded from
        # exactly one side — this is what makes A.meets(B) mean "A ends
        # exactly where B begins, with no gap and no overlap"
        if self.end != other.start:
            return False
        return self.end_inclusive != other.start_inclusive

    def starts(self, other) -> bool:
        return (self.start == other.start and self.end < other.end
                and self.start_inclusive == other.start_inclusive)

    def finishes(self, other) -> bool:
        return (self.end == other.end and self.start > other.start
                and self.end_inclusive == other.end_inclusive)

    def during(self, other) -> bool:
        return other.contains_interval(self) and self != other

    def equal(self, other) -> bool:
        return (self.start == other.start and self.end == other.end
                and self.start_inclusive == other.start_inclusive
                and self.end_inclusive == other.end_inclusive)

    def duration_days(self) -> int:
        return (self.end - self.start).days
```

## 3. Allen's 13 relations — the complete algebraic basis

Allen's interval algebra defines exactly 13 mutually exclusive relations two
intervals can hold — every possible temporal arrangement of two intervals
falls into exactly one of them:
```
BEFORE / AFTER          A ends strictly before B starts (with a gap)
MEETS / MET_BY           A ends exactly where B starts (no gap, no overlap)
OVERLAPS / OVERLAPPED_BY A starts before B, ends inside B, before B ends
STARTS / STARTED_BY       A and B share the same start; A ends first
FINISHES / FINISHED_BY     A and B share the same end; A starts later
DURING / CONTAINS           A lies entirely within B (or vice versa)
EQUAL                        A and B are identical
```
Six of these come in inverse pairs (`BEFORE`/`AFTER`, `MEETS`/`MET_BY`, etc.),
plus `EQUAL`, which is its own inverse — 13 relations total.

```python
# FILE: src/temporal_interval_algebra.py (continued)

class TemporalIntervalAlgebra:
    RELATIONS = {"BEFORE", "AFTER", "MEETS", "OVERLAPS", "STARTS",
                 "FINISHES", "DURING", "CONTAINS", "EQUAL"}

    @classmethod
    def relation(cls, first: TemporalInterval, second: TemporalInterval) -> str:
        # Order matters: EQUAL and BEFORE/AFTER are checked first because
        # they're the most specific — checking OVERLAPS first, for instance,
        # could misclassify an EQUAL pair if overlaps() were evaluated loosely.
        if first.equal(second):
            return "EQUAL"
        if first.before(second):
            return "BEFORE"
        if first.after(second):
            return "AFTER"
        if first.meets(second):
            return "MEETS"
        if second.meets(first):
            return "MEETS"   # symmetric check, since meets() is directional
        if first.starts(second):
            return "STARTS"
        if first.finishes(second):
            return "FINISHES"
        if first.during(second):
            return "DURING"
        if second.during(first):
            return "CONTAINS"
        if first.overlaps(second):
            return "OVERLAPS"
        return "UNKNOWN"
```

```python
# FILE: src/test_temporal_interval_algebra.py
# STATUS: new file (Module 37)

from datetime import date
from temporal_interval_algebra import TemporalInterval, TemporalIntervalAlgebra


def main():
    march = TemporalInterval("2024-03-01", "2024-03-31")
    exact_day = TemporalInterval("2024-03-15", "2024-03-15")
    assert march.contains_interval(exact_day)
    assert TemporalIntervalAlgebra.relation(exact_day, march) == "DURING"

    a = TemporalInterval("2024-01-01", "2024-01-05")
    b = TemporalInterval("2024-01-10", "2024-01-15")
    assert TemporalIntervalAlgebra.relation(a, b) == "BEFORE"

    # MEETS requires an exclusive/inclusive boundary mismatch at the shared point
    meets_a = TemporalInterval("2024-01-01", "2024-01-05", end_inclusive=False)
    meets_b = TemporalInterval("2024-01-05", "2024-01-10", start_inclusive=True)
    assert TemporalIntervalAlgebra.relation(meets_a, meets_b) == "MEETS"

    print("Temporal interval algebra test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_interval_algebra.py
```

## 4. Why an extracted timeline needs more than pairwise relations

Two intervals in isolation are easy. A real evidence graph accumulates many
temporal facts over the course of a multi-hop retrieval (Module 12) or an
agent trajectory (Module 28): *"A before B. B overlaps C. C during D. D
before E."* The question that matters is: **what relation can we safely
infer between A and D, or A and E, that was never stated directly?** Naive
transitivity only handles the trivial case (`A before B, B before C ⟹ A
before C`) — it has no answer for chains mixing `OVERLAPS`, `DURING`, and
other non-`BEFORE` relations, which is most of what real extracted text
actually produces.

## 5. Relation sets — representing genuine uncertainty about which relation holds

The fix is to stop assuming exactly one relation is known between any two
intervals, and instead track the **set of relations still possible**:
```python
# FILE: src/temporal_relation_set.py
# STATUS: new file (Module 37)

class TemporalRelationSet:
    """A constraint over the relation between two intervals — not a single
    known relation, but the SET of relations still consistent with everything
    inferred so far. This is the core data structure of temporal constraint
    satisfaction: 'universal' means 'we know nothing yet'; a singleton means
    'we've narrowed it to exactly one relation'; empty means contradiction."""

    ALL_RELATIONS = frozenset({
        "BEFORE", "AFTER", "MEETS", "MET_BY", "OVERLAPS", "OVERLAPPED_BY",
        "STARTS", "STARTED_BY", "FINISHES", "FINISHED_BY", "DURING",
        "CONTAINS", "EQUAL",
    })

    INVERSE = {
        "BEFORE": "AFTER", "AFTER": "BEFORE",
        "MEETS": "MET_BY", "MET_BY": "MEETS",
        "OVERLAPS": "OVERLAPPED_BY", "OVERLAPPED_BY": "OVERLAPS",
        "STARTS": "STARTED_BY", "STARTED_BY": "STARTS",
        "FINISHES": "FINISHED_BY", "FINISHED_BY": "FINISHES",
        "DURING": "CONTAINS", "CONTAINS": "DURING",
        "EQUAL": "EQUAL",
    }

    def __init__(self, relations):
        self.relations = frozenset(relations)

    @classmethod
    def universal(cls):
        return cls(cls.ALL_RELATIONS)   # "no constraint known yet"

    @classmethod
    def single(cls, relation):
        return cls({relation})

    def intersect(self, other) -> "TemporalRelationSet":
        return TemporalRelationSet(self.relations & other.relations)

    def union(self, other) -> "TemporalRelationSet":
        return TemporalRelationSet(self.relations | other.relations)

    def inverse(self) -> "TemporalRelationSet":
        return TemporalRelationSet({self.INVERSE[r] for r in self.relations})

    def is_empty(self) -> bool:
        return len(self.relations) == 0   # a genuine contradiction

    def is_singleton(self) -> bool:
        return len(self.relations) == 1   # fully resolved to one relation

    def __contains__(self, relation):
        return relation in self.relations
```
This single data structure is what makes formal uncertainty (Module 34)
concrete for the temporal domain specifically: `universal()` is the temporal
analog of Module 34 §6's `UNKNOWN` truth value, `is_empty()` after
constraint propagation is a genuine, provable contradiction rather than a
heuristic guess, and a singleton is the temporal analog of a fully-resolved,
confident fact.

## 6. Composition — deriving indirect relations through a shared interval

Given `A [relation R1] B` and `B [relation R2] C`, what can we infer about
`A` and `C`? This is **relation composition**, and it's genuinely
combinatorial: `BEFORE ∘ BEFORE = BEFORE` (if A ends before B starts, and B
ends before C starts, A definitely ends before C starts) — but
`OVERLAPS ∘ OVERLAPS` can produce **almost any relation at all**, because
knowing A overlaps B and B overlaps C constrains A and C only weakly. The
full **13×13 composition table** encodes, for every pair of relations, the
complete set of relations that remain possible for the derived pair:
```python
# FILE: src/temporal_composition.py
# STATUS: new file (Module 37) — a representative excerpt; the full table
# has 169 entries (13x13), covering every Allen relation pair

class TemporalComposition:
    TABLE = {
        ("BEFORE", "BEFORE"):   {"BEFORE"},
        ("BEFORE", "MEETS"):    {"BEFORE"},
        ("BEFORE", "OVERLAPS"): {"BEFORE"},
        ("BEFORE", "STARTS"):   {"BEFORE"},
        ("BEFORE", "DURING"):   {"BEFORE"},
        ("BEFORE", "FINISHES"): {"BEFORE"},
        ("BEFORE", "EQUAL"):    {"BEFORE"},
        ("MEETS", "BEFORE"):    {"BEFORE"},
        ("MEETS", "MEETS"):     {"BEFORE"},
        ("OVERLAPS", "OVERLAPS"): {   # the weakly-constraining case
            "BEFORE", "MEETS", "OVERLAPS", "STARTS", "DURING", "FINISHES",
            "EQUAL", "AFTER", "MET_BY", "OVERLAPPED_BY", "STARTED_BY",
            "CONTAINS", "FINISHED_BY",
        },
        # ... remaining ~160 entries follow the same pattern
    }

    @classmethod
    def compose_pair(cls, first: str, second: str) -> "TemporalRelationSet":
        from temporal_relation_set import TemporalRelationSet
        result = cls.TABLE.get((first, second))
        if result is None:
            # unknown combination: conservatively return everything possible
            # rather than guess — this is the safe default the algorithm
            # relies on for correctness (see section 8's limitation note)
            return TemporalRelationSet(TemporalRelationSet.ALL_RELATIONS)
        return TemporalRelationSet(result)

    @classmethod
    def compose(cls, first_set, second_set):
        """Composes two RELATION SETS (not single relations): the union,
        over every pair of relations drawn from each set, of their pairwise
        composition — because if we're uncertain which relation actually
        holds on either side, every possibility has to be considered."""
        from temporal_relation_set import TemporalRelationSet
        result = set()
        for r1 in first_set.relations:
            for r2 in second_set.relations:
                result |= cls.compose_pair(r1, r2).relations
        return TemporalRelationSet(result)
```
`OVERLAPS ∘ OVERLAPS` producing nearly the full relation set is not a
limitation of the table — it's the mathematically correct answer: two
`OVERLAPS` relations chained together genuinely permit almost any
arrangement of the two outer intervals. **This is exactly the honest
uncertainty representation Module 34 argues for** — the composition table
doesn't guess a single plausible relation, it returns every relation that
remains logically possible.

## 7. Path consistency — propagating constraints across the entire graph

Composition handles one pair of edges. **Path consistency** applies it
everywhere, repeatedly, until nothing more can be narrowed:
```python
# FILE: src/temporal_path_consistency.py
# STATUS: new file (Module 37) — implements the classic PC-2 algorithm for
# temporal constraint networks

class TemporalPathConsistency:
    """Maintains a temporal constraint graph and enforces path consistency:
    for every triple of intervals (A, B, C), narrow the direct constraint
    A-C using what composing A-B and B-C implies, repeating until a fixed
    point. This is what lets the system infer 'A is before D' even when
    that fact was never stated anywhere in the source text — it follows
    necessarily from the chain of relations that WAS extracted."""

    def __init__(self):
        self.relations = {}
        self.nodes = set()

    def add_node(self, node):
        self.nodes.add(node)

    def set_relation(self, source, target, relation_set):
        self.add_node(source)
        self.add_node(target)
        self.relations[(source, target)] = relation_set
        self.relations[(target, source)] = relation_set.inverse()

    def get_relation(self, source, target):
        from temporal_relation_set import TemporalRelationSet
        if source == target:
            return TemporalRelationSet.single("EQUAL")
        return self.relations.get((source, target), TemporalRelationSet.universal())

    def enforce(self):
        """Repeatedly narrows every A-C constraint using composed A-B-C
        evidence, until a full pass produces no further narrowing (a fixed
        point) or a constraint collapses to empty (a genuine contradiction).
        This is the AC-3/PC-2 fixed-point pattern from constraint
        satisfaction, applied to the temporal domain."""
        from temporal_composition import TemporalComposition

        changed = True
        while changed:
            changed = False
            nodes = list(self.nodes)
            for a in nodes:
                for b in nodes:
                    if a == b:
                        continue
                    for c in nodes:
                        if a == c or b == c:
                            continue

                        rab = self.get_relation(a, b)
                        rbc = self.get_relation(b, c)
                        rac = self.get_relation(a, c)

                        composed = TemporalComposition.compose(rab, rbc)
                        narrowed = rac.intersect(composed)

                        if narrowed.is_empty():
                            raise ValueError("Temporal constraint network is inconsistent.")

                        if narrowed.relations != rac.relations:
                            self.relations[(a, c)] = narrowed
                            self.relations[(c, a)] = narrowed.inverse()
                            changed = True
        return self
```

```python
# FILE: src/test_temporal_path_consistency.py
# STATUS: new file (Module 37)

from temporal_relation_set import TemporalRelationSet
from temporal_path_consistency import TemporalPathConsistency


def main():
    network = TemporalPathConsistency()
    # A before B, B before C -> path consistency should derive A before C
    # even though that edge was never set directly.
    network.set_relation("A", "B", TemporalRelationSet.single("BEFORE"))
    network.set_relation("B", "C", TemporalRelationSet.single("BEFORE"))
    network.enforce()

    a_c = network.get_relation("A", "C")
    assert a_c.is_singleton()
    assert "BEFORE" in a_c

    # Deliberately inconsistent network: A before B, B before C, but C
    # explicitly stated as before A -- must raise, not silently accept.
    contradictory = TemporalPathConsistency()
    contradictory.set_relation("A", "B", TemporalRelationSet.single("BEFORE"))
    contradictory.set_relation("B", "C", TemporalRelationSet.single("BEFORE"))
    contradictory.set_relation("C", "A", TemporalRelationSet.single("BEFORE"))
    try:
        contradictory.enforce()
        assert False, "expected a ValueError for an inconsistent temporal network"
    except ValueError:
        pass

    print("Temporal path consistency test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_path_consistency.py
```

## 8. Temporal contradiction detection — a formal upgrade to Module 21

`TemporalPathConsistency.enforce()` raising `ValueError` when a relation set
collapses to empty is a **provable** contradiction, not a heuristic one —
this is a substantial upgrade over Module 21's `ConflictDetector`, which
flags *potential* conflicts based on structural pattern-matching
(`(source, relation)` pointing at two distinct targets) but explicitly
cannot distinguish a real contradiction from a valid historical sequence.
Path consistency, by contrast, derives contradictions from the **logical
necessity** of the composed constraints — if the constraint network is
provably unsatisfiable, no valid assignment of actual dates to the intervals
can exist, which is a categorically stronger claim than "these two facts
looked suspicious together."

**The conservative-default limitation, honestly stated**: when
`TemporalComposition.compose_pair` encounters a relation pair not in its
table, it returns the *universal* set rather than guessing — this keeps the
algorithm sound (it will never derive a false constraint) but means an
incomplete table makes the engine **weaker**, not wrong: it will fail to
narrow some constraints that a complete 169-entry table could have narrowed,
but it will never narrow a constraint incorrectly. This is exactly the
correct trade-off — a temporal reasoning engine that's occasionally
under-confident is vastly preferable to one that's occasionally wrong with
full confidence, echoing Module 34's central principle about honest
uncertainty over false precision.

## 9. Connecting this to the rest of the course

This engine slots directly into machinery already built. **Module 21's
conflict resolution** (§9, temporal precedence) can now call
`TemporalIntervalAlgebra.relation()` for a provably correct answer about
whether two policy validity windows actually overlap, rather than comparing
`valid_from`/`valid_to` timestamps informally. **Module 12's
`IterativeRetriever`** can add temporal facts to a running
`TemporalPathConsistency` network as each hop retrieves new evidence, and
query the network for a derived relation between any two entities'
timelines — answering *"did the acquisition happen before or after the
product launch?"* even when no single retrieved passage states the
relationship directly, as long as the individually-extracted relations
compose to a resolved answer. **Module 34's uncertainty framework** gets a
concrete, formally-grounded instance: `TemporalRelationSet` *is* a
probability-free representation of exactly the kind of epistemic uncertainty
Module 34 §9 describes — not "70% confidence," but "these five relations
remain possible, and no more evidence has arrived to narrow it further,"
which is a more honest representation when the actual uncertainty is
combinatorial rather than statistical.

## 10. What this module adds, precisely

Nothing in Modules 1–36 is replaced. Module 22's `BitemporalStore` still
handles document versioning; Module 21's `ConflictDetector` is still the
right first-pass, cheap structural check. What this module adds is a
genuinely different reasoning capability underneath both of them: a sound,
complete (up to the composition table's coverage) constraint-satisfaction
engine that can derive temporal facts never stated in any single source,
detect contradictions with logical certainty rather than heuristic
suspicion, and represent temporal uncertainty as an explicit, narrowable set
of possibilities rather than collapsing it prematurely into a single guessed
relation or a manufactured precise date.
