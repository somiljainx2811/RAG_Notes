# Module 52 — Agentic Deep Research Systems: Multi-Agent Investigation & Report Synthesis
*(This module goes beyond the source course's own lessons, covering a
current, now-common product pattern circa 2025-2026. "Deep research"
systems — long-running, multi-agent, web-plus-internal-source
investigations that produce a structured, cited report — are not a new
architectural primitive. They are a specific, high-value composition of
Modules 9, 21, 25, 28, 31, and 41. This module builds that composition
precisely, and focuses on the failure modes that only appear at this
pattern's specific scale: redundant sub-agent work, cross-source trust
blending, and report-level rather than answer-level evaluation.)*

## 1. What makes this a distinct pattern, not just "agentic RAG again"

Module 28 built a single agent with a bounded loop, typically resolving in
seconds. A deep research system is architecturally similar but
operationally different in ways that matter: it runs for **minutes, not
seconds**; it decomposes into **many parallel sub-investigations**, not one
sequential loop; it draws from **both external web sources and internal
governed corpora simultaneously**, each with a different trust profile
(Module 21); and its output is **a structured report with dozens to
hundreds of citations**, not a short answer with a handful. None of this
requires new primitives — but the *scale* changes which of this course's
existing safeguards become load-bearing rather than optional.

## 2. The reference architecture

```
User Question
     │
     ▼
Research Planner  (Module 9's query decomposition, applied at report scale)
     │
     ▼
Sub-Question Set  ──────────────────────────┐
     │                                       │
     ▼                                       ▼
Sub-Agent 1 ──┐  Sub-Agent 2 ──┐  ...  Sub-Agent N ──┐
(bounded loop) │  (bounded loop)│       (bounded loop)│
     │         │       │        │            │        │
     ▼         │       ▼        │            ▼        │
  Findings 1 ◄─┘   Findings 2 ◄─┘        Findings N ◄──┘
     │                 │                      │
     └─────────────────┼──────────────────────┘
                        ▼
              Redundancy & Conflict Resolution
                        │
                        ▼
              Report Synthesis Agent
                        │
                        ▼
              Structured, Cited Report
```
Each sub-agent is, precisely, Module 28's `AgentLoop`, running the standard
`Observe → Reason → Plan → Act → Verify` cycle independently and in
parallel — this is Module 26 §8's critical-path parallelism principle
applied to whole sub-agents rather than individual retrieval calls, since
sub-questions with no dependency on each other's findings have no reason to
run sequentially.

## 3. Research planning — decomposition at report scale

Module 9's query decomposition assumed a handful of sub-questions feeding
one answer. Report-scale decomposition needs an explicit **coverage
target** — a report investigating *"what factors are driving customer
churn in our enterprise segment"* needs sub-questions spanning pricing,
product issues, support quality, competitive pressure, and contract terms,
not just however many sub-questions a single decomposition pass happens to
generate. This directly extends Module 25 §6's coverage-reranking
principle to the *planning* stage rather than only the *retrieval* stage —
the planner's job is to ensure sub-questions collectively cover the space
of plausible causes, not merely to produce *some* decomposition.

```python
# FILE: src/research_planner.py
# STATUS: new file (Module 52)

from dataclasses import dataclass


@dataclass
class SubQuestion:
    text: str
    coverage_dimension: str    # e.g. "pricing", "product", "support", "competitive", "contractual"
    priority: float


class ResearchPlanner:
    """Extends query_decomposer.py (Module 9) with an explicit COVERAGE
    DIMENSION per sub-question, checked against a target dimension set
    BEFORE sub-agents are dispatched -- catching an incomplete
    decomposition (e.g. every sub-question about pricing, none about
    product or support) before wasting budget executing it."""

    def __init__(self, decomposer, required_dimensions: set[str]):
        self.decomposer = decomposer
        self.required_dimensions = required_dimensions

    def plan(self, question: str) -> tuple[list[SubQuestion], set[str]]:
        raw_sub_questions = self.decomposer.decompose(question)
        classified = [
            SubQuestion(text=sq, coverage_dimension=self.decomposer.classify_dimension(sq), priority=1.0)
            for sq in raw_sub_questions
        ]
        covered = {sq.coverage_dimension for sq in classified}
        missing = self.required_dimensions - covered
        return classified, missing
```

## 4. Sub-agent dispatch, budgets, and redundancy detection

Each sub-agent gets its own bounded budget (Module 28 §6) — but a subtler
problem emerges specifically at this scale: **two sub-agents investigating
overlapping sub-questions can independently retrieve and report largely
the same evidence**, wasting budget and, worse, making the final report
look more corroborated than it actually is (exactly Module 40 §4's
correlated-evidence problem, now arising from redundant *agent work*
rather than redundant *documents*).

```python
# FILE: src/research_redundancy_detector.py
# STATUS: new file (Module 52)

class ResearchRedundancyDetector:
    """Checks a new sub-agent's findings against ALREADY-COLLECTED findings
    from other sub-agents before accepting them into the report -- directly
    CoverageReranker's (Module 25 section 6) redundancy penalty, applied to
    whole findings-sets from parallel agents instead of individual
    candidate chunks."""

    def __init__(self, similarity_scorer, redundancy_threshold: float = 0.85):
        self.similarity_scorer = similarity_scorer
        self.redundancy_threshold = redundancy_threshold

    def filter_redundant(self, new_findings: list[str], existing_findings: list[str]) -> list[str]:
        accepted = []
        for finding in new_findings:
            max_similarity = max(
                (self.similarity_scorer.score(finding, existing) for existing in existing_findings),
                default=0.0,
            )
            if max_similarity < self.redundancy_threshold:
                accepted.append(finding)
            # Findings ABOVE the threshold are dropped, not silently
            # duplicated into the report as if they were independent
            # corroboration from a separate investigation.
        return accepted
```

```python
# FILE: src/test_research_redundancy_detector.py
# STATUS: new file (Module 52)

from research_redundancy_detector import ResearchRedundancyDetector


class MockScorer:
    def score(self, a, b):
        # crude token-overlap similarity for testing purposes
        tokens_a, tokens_b = set(a.lower().split()), set(b.lower().split())
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def main():
    detector = ResearchRedundancyDetector(MockScorer(), redundancy_threshold=0.6)

    existing = ["Enterprise pricing increased 12% in Q2, driving churn among cost-sensitive accounts."]
    new_from_another_agent = [
        "Pricing rose 12% in Q2 for enterprise accounts, causing churn in price-sensitive segments.",  # near-duplicate
        "Support ticket resolution time doubled in Q2, correlating with churn in the support dimension.",  # genuinely new
    ]

    accepted = detector.filter_redundant(new_from_another_agent, existing)
    assert len(accepted) == 1
    assert "Support ticket" in accepted[0]

    print("Research redundancy detector test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_research_redundancy_detector.py
```

## 5. Cross-source trust blending — web and internal evidence are not equal

A deep research system routinely draws from public web search *and*
internal governed documents in the same report — this is Module 21's
trust-scoring problem, but now with two source populations that need
*structurally different* default trust profiles: an internal, governed,
`GovernanceGate`-admitted (Module 24 §6) document should generally default
to higher trust than an arbitrary web page, unless the web source is itself
independently authoritative (an official regulatory filing, a primary
source press release). **The report synthesis stage must not blend these
silently** — a claim supported only by an unauthoritative web source should
be visibly distinguishable in the final report from one supported by an
internal governed source, extending Module 21 §13's "never hide a
conflict" principle to "never hide a trust asymmetry" as well.

```python
# FILE: src/cross_source_trust_labeler.py
# STATUS: new file (Module 52)

class CrossSourceTrustLabeler:
    """Labels each finding with its source population's default trust tier
    BEFORE synthesis -- so the report-writing agent can (and must)
    communicate trust asymmetry explicitly, per Module 21 section 13,
    rather than presenting a web-sourced claim and an internally-governed
    claim with visually identical confidence."""

    _DEFAULT_TIERS = {"internal_governed": 0.90, "web_general": 0.45, "web_authoritative": 0.85}

    def label(self, finding_source_type: str) -> float:
        return self._DEFAULT_TIERS.get(finding_source_type, 0.30)   # unknown source types: heavily discounted
```

## 6. Report synthesis and claim-level provenance at scale

With potentially hundreds of findings across dozens of sub-agents, report
synthesis is exactly Module 41's `ClaimDependencyGraph` and
`ClaimProvenance` problem, now populated by many parallel agents instead of
one sequential reasoning chain. Each report section's claims should carry
their own confidence, computed via Module 41 §3's propagation rule (never
higher than its weakest supporting finding) and traceable via
`ClaimProvenance.explain()` back to the specific sub-agent and source that
produced it — at report scale, this traceability is not a nicety, it's what
lets a reader (or an automated evaluator, §7) check any specific claim
without re-reading the entire investigation.

## 7. Evaluating a report is not evaluating an answer

Module 32's claim-level evaluator assumed a single answer with a handful of
claims. A report needs additional dimensions Module 32 didn't need to
address: **coverage** (did the report actually address every dimension
`ResearchPlanner` §3 targeted, or silently drop one the sub-agents
struggled to find evidence for?), **section-level groundedness** (a report
can be well-grounded in three sections and weakly grounded in a fourth —
averaging across sections hides exactly the regression Module 33 §10 and
Module 46 §10 both warned against for their own aggregation contexts), and
**redundancy in the final text** (did §4's redundancy filtering actually
work, or does the assembled report repeat the same finding under two
different section headings?).

```python
# FILE: src/report_evaluator.py
# STATUS: new file (Module 52)

from dataclasses import dataclass


@dataclass
class SectionScore:
    section_name: str
    groundedness: float
    claim_count: int


class ReportEvaluator:
    """Extends claim_level_evaluator.py's (Module 32) per-claim matrix to
    PER-SECTION scoring, and adds a coverage check against the planner's
    required dimensions (section 3) -- catching a report that reads as
    coherent and well-cited overall while silently missing an entire
    dimension of the original question, or being unevenly grounded
    across sections in a way one blended score would hide."""

    def __init__(self, min_section_groundedness: float = 0.85):
        self.min_section_groundedness = min_section_groundedness

    def evaluate(self, section_scores: list[SectionScore], required_dimensions: set[str],
                 covered_dimensions: set[str]) -> tuple[bool, list[str]]:
        failures = []

        missing_dimensions = required_dimensions - covered_dimensions
        if missing_dimensions:
            failures.append(f"report is missing coverage of: {missing_dimensions}")

        weak_sections = [s for s in section_scores if s.groundedness < self.min_section_groundedness]
        for section in weak_sections:
            failures.append(f"section '{section.section_name}' groundedness "
                             f"{section.groundedness:.2f} below {self.min_section_groundedness}")

        return len(failures) == 0, failures
```

```python
# FILE: src/test_report_evaluator.py
# STATUS: new file (Module 52)

from report_evaluator import ReportEvaluator, SectionScore


def main():
    evaluator = ReportEvaluator(min_section_groundedness=0.85)

    sections = [
        SectionScore("Pricing", groundedness=0.95, claim_count=8),
        SectionScore("Product", groundedness=0.92, claim_count=6),
        SectionScore("Support", groundedness=0.60, claim_count=3),   # weakly grounded — should be caught
    ]
    required = {"pricing", "product", "support", "competitive"}
    covered = {"pricing", "product", "support"}   # "competitive" was never actually investigated

    passed, failures = evaluator.evaluate(sections, required, covered)

    assert passed is False
    assert any("competitive" in f for f in failures)   # missing dimension caught
    assert any("Support" in f for f in failures)         # weak section caught, not hidden by strong overall average

    print(f"Failures: {failures}")
    print("Report evaluator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_report_evaluator.py
```

## 8. Cost and time budgets at report scale

A single deep-research invocation can easily involve dozens of sub-agent
loops, each with several retrieval hops and model calls — directly Module
45's cost multiplier principle (§2 there: orchestration iterations multiply
cost, not add to it), now compounded across N parallel sub-agents rather
than one sequential loop. A production deployment needs an explicit
**total investigation budget** (Module 28 §6's budget dict, extended with a
`max_total_sub_agent_cost` ceiling the planner allocates across sub-agents
proportional to §3's priority field) — without it, a broadly-scoped
research question can silently spawn enough parallel sub-agents to make a
single user request unexpectedly expensive, exactly the uncontrolled-cost
failure mode Module 45 §2 and Module 51 §8's sampling-budget both exist to
prevent, now at the whole-report level.

## 9. What this module adds, precisely

Nothing in Modules 1–51 is replaced — this pattern is a composition, not a
new primitive. What this module adds is the specific set of failure modes
that only appear at report scale: research planning needs an explicit
coverage target (§3), parallel sub-agents need redundancy detection to
avoid manufacturing false corroboration (§4), web and internal evidence
need visibly different default trust rather than silent blending (§5),
claim provenance needs to scale to hundreds of findings across many
parallel agents (§6), evaluation needs to check per-section groundedness
and coverage rather than one blended score (§7), and the whole
investigation needs an explicit total-cost ceiling allocated across
sub-agents rather than an unbounded fan-out (§8) — each one a direct,
specific extension of machinery this course already built, applied to the
scale this particular architecture pattern operates at.
