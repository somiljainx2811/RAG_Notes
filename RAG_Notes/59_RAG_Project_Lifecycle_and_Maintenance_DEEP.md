# Module 59 — RAG Project Lifecycle: Planning, the PoC-to-Production Gap & Maintenance Runbooks
*(This module goes beyond the source course's own lessons and closes the
gap named at the start of this arc: everything from Module 1 onward
assumed a project already existed to apply the architecture to. This
module builds the phases around that — discovery and requirements
gathering as an actual stakeholder process, team structure mapped to
Module 26's complexity ladder, the specific and well-documented reason
RAG proofs-of-concept are unusually poor predictors of production
readiness, and the maintenance runbooks that turn Module 20/29/39's
detection machinery into something an on-call engineer actually knows what
to do with at 2am.)*

## 1. The RAG project lifecycle, and why it differs from generic software

```
Discovery → Requirements → PoC → Production Build → Launch → Maintenance
```
This looks like any software project's lifecycle, but one phase transition
is specifically treacherous for RAG in a way it usually isn't for
conventional software: **the PoC-to-production gap is unusually large**,
because a RAG demo can look completely convincing while silently skipping
almost everything Modules 15, 17, 20, 24, 29, and 32 built. A demo answers
five hand-picked questions well; it says nothing about Recall@K on the
full corpus (Module 15), authorization correctness under a real multi-
tenant load (Module 17), behavior under retrieval failure (Module 20),
document governance and audit trail (Module 24), or resistance to
adversarial input (Module 29) — none of which a stakeholder watching a
demo has any way to observe, and all of which are exactly what separates
"this works" from "this is safe to put in front of customers."

## 2. Discovery and requirements — Module 26 §2's matrix as an actual interview process

Module 26 §2 built the requirement matrix (`Quality, Grounding, Latency,
Cost, Freshness, Availability, Security, Scale, Explainability`) as a
technical artifact. In practice, populating it correctly requires
structured discovery with several distinct stakeholder types, because no
single person usually has honest answers to all of it:

```
Business stakeholder    → what decision does this answer inform? what's the
                           cost of a wrong answer? (drives Module 34 section 11's risk tier)
Domain expert            → what does a CORRECT answer actually look like?
                           (populates Module 15's gold evaluation set)
Data/IT owner              → where does the knowledge actually live? how many
                             sources, how governed, how sensitive? (Module 36's
                             discovery pipeline, run as an interview before it's
                             ever run as code)
Security/compliance         → what regulatory framework applies? what's the
                              data residency requirement? (Module 24, Module 29,
                              Module 46's jurisdiction concerns)
End users                    → what's the actual query distribution going to look
                              like? (feeds Module 23's decision engine's traffic
                              assumptions, which a demo's five example queries
                              never represent)
```
**The specific, common failure this section exists to prevent**: a project
scoped entirely by the business stakeholder and a demo, without the
data-owner and security conversations happening until *after* a
proof-of-concept has already set expectations — at which point discovering
the actual corpus is scattered across twelve ungoverned systems (Module 36)
or that the use case is subject to a compliance framework nobody consulted
(Module 24) is a scope-and-timeline shock rather than a planning input.

## 3. Team structure, mapped to Module 26's complexity ladder

```python
# FILE: src/team_structure_planner.py
# STATUS: new file (Module 59)

from dataclasses import dataclass


@dataclass
class TeamRequirement:
    role: str
    required: bool
    reason: str


class TeamStructurePlanner:
    """Maps Module 26's ComplexityLevel directly onto required roles — a
    Level 1-2 system genuinely does not need a dedicated security reviewer
    or a governance owner on day one; a Level 6-8 system cannot ship
    responsibly without both. Scoping team size against the WRONG
    complexity estimate is one of the most common project-planning
    failures this module exists to prevent."""

    def plan(self, complexity_level: int, is_regulated_industry: bool) -> list[TeamRequirement]:
        team = [
            TeamRequirement("Retrieval/ML engineer", True, "Modules 1-9 — core pipeline, always required"),
            TeamRequirement("Backend/platform engineer", True, "Modules 55-58 — deployment, always required"),
        ]

        if complexity_level >= 3:
            team.append(TeamRequirement("Evaluation owner", True,
                                         "Module 15/32 — reranking-level complexity needs a real eval harness, not spot-checks"))
        if complexity_level >= 4:
            team.append(TeamRequirement("Domain expert (part-time)", True,
                                         "Module 15's gold set requires someone who can judge correctness authoritatively"))
        if complexity_level >= 5:
            team.append(TeamRequirement("Agent/orchestration engineer", True,
                                         "Module 28 — multi-hop and agentic complexity needs dedicated ownership"))
        if complexity_level >= 6 or is_regulated_industry:
            team.append(TeamRequirement("Governance/compliance owner", True,
                                         "Module 24 — required regardless of complexity level if regulated"))
            team.append(TeamRequirement("Security reviewer", True,
                                         "Module 29 — required regardless of complexity level if regulated"))
        if complexity_level >= 7:
            team.append(TeamRequirement("Site reliability engineer", True,
                                         "Module 20/58 — agentic systems at scale need dedicated operational ownership"))

        return team
```

```python
# FILE: src/test_team_structure_planner.py
# STATUS: new file (Module 59)

from team_structure_planner import TeamStructurePlanner


def main():
    planner = TeamStructurePlanner()

    # A simple FAQ system: minimal team, no governance/security specialist needed yet
    simple_team = planner.plan(complexity_level=1, is_regulated_industry=False)
    roles = {t.role for t in simple_team}
    assert "Governance/compliance owner" not in roles

    # The SAME complexity level, but in a regulated industry: governance
    # and security become required regardless of technical complexity —
    # this is the case a naive "team size = complexity level" mapping misses.
    regulated_simple_team = planner.plan(complexity_level=1, is_regulated_industry=True)
    regulated_roles = {t.role for t in regulated_simple_team}
    assert "Governance/compliance owner" in regulated_roles
    assert "Security reviewer" in regulated_roles

    print("Team structure planner test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_team_structure_planner.py
```

## 4. Effort estimation — the 80/20 that gets underestimated

The most common, costly planning mistake: estimating timeline for "the
retrieval pipeline" (the exciting 20% — Modules 1-13) and treating
evaluation harness construction, security review, governance metadata
population, and production hardening (the unglamorous 80% — Modules
15-20, 24, 29, 32, 55-58) as a small tail rather than the majority of
actual project effort. **A rough, honestly-labeled-as-approximate
allocation for a mid-complexity (Module 26 Level 3-4) production system**:
retrieval/generation pipeline construction, 25-30%; evaluation harness and
gold-set construction (Module 15), 15-20%; security and governance
integration (Modules 17, 24, 29), 15-20%; deployment infrastructure
(Modules 55-58), 15-20%; and the remainder in iteration after the initial
launch, driven by Module 16's failure analysis. **The specific,
actionable planning consequence**: if a stakeholder-facing timeline only
accounts for the first line item, the project will appear to be running
dramatically behind schedule the moment the other four become visible —
not because the project slipped, but because it was never actually scoped
to include them.

## 5. The PoC-to-production checklist

```python
# FILE: src/production_readiness_checklist.py
# STATUS: new file (Module 59)

from dataclasses import dataclass


@dataclass
class ReadinessItem:
    item: str
    module_reference: str
    complete: bool = False


class ProductionReadinessChecklist:
    """A concrete, gate-style checklist for the PoC-to-production
    transition named in section 1 — each item maps to a specific module
    this course already built, so 'not yet done' has a precise, actionable
    meaning rather than a vague sense of unreadiness."""

    def __init__(self):
        self.items = [
            ReadinessItem("Regression suite with hidden test set", "Module 15, 32"),
            ReadinessItem("Retrieval-time authorization (not post-filtering)", "Module 17"),
            ReadinessItem("Graceful degradation for every external dependency", "Module 20"),
            ReadinessItem("Document governance metadata and approval gate", "Module 24"),
            ReadinessItem("Security regression suite (injection, exfiltration)", "Module 29"),
            ReadinessItem("Multi-objective deployment gate, not a single average score", "Module 32"),
            ReadinessItem("Cost model validated against real traffic projection", "Module 45"),
            ReadinessItem("CI/CD pipeline with automated gate enforcement", "Module 55"),
            ReadinessItem("Secrets in a managed store, not in code or manifests", "Module 55, 56"),
            ReadinessItem("Tracing wired to an observability platform", "Module 58"),
            ReadinessItem("Incident response runbook (section 6, this module)", "Module 59"),
        ]

    def is_production_ready(self) -> tuple[bool, list[str]]:
        incomplete = [item.item for item in self.items if not item.complete]
        return len(incomplete) == 0, incomplete
```
**A demo passing none of these items and a production launch passing all
of them can use the identical retrieval and generation code** — the gap
this checklist closes is not "better AI," it's the operational and
governance discipline this entire course built around that code.

## 6. Incident response runbooks — turning detection into action

Modules 20, 29, and 39 built detection: degradation ladders, security
scanning, drift/calibration monitoring. **Detection without a runbook
means an on-call engineer, paged at 2am by an alert, has to reconstruct
the correct response from first principles under pressure** — exactly
what a runbook exists to prevent.

```markdown
# FILE: runbooks/groundedness-alert.md
# STATUS: new file (Module 59)

## Alert: GroundednessRegression (Module 58's Prometheus rule)

1. CHECK SCOPE — Module 32's per-language/per-segment gates: is this
   regression global, or scoped to one language/tenant/query type?
   Query the observability platform (Module 58) filtered by the last
   deployment's timestamp.

2. CHECK RECENT CHANGES — was there a deployment, prompt change, or
   model version bump in the last 24 hours? (Module 24's reproducibility
   tuple — every deployed change should be traceable to a specific,
   timestamped commit.)

3. IF a recent deployment correlates: ROLL BACK first, investigate
   second. Module 20's principle — restore service, then diagnose — applies
   to quality regressions exactly as it applies to availability incidents.

4. IF no recent deployment correlates: this may be knowledge drift
   (Module 22) or calibration drift (Module 39) rather than a code
   regression. Check Module 39's TemporalDriftDetector output before
   assuming a code-level cause.

5. DOCUMENT the incident: what was the root cause, what was the fix,
   what monitoring gap (if any) allowed it to reach production. Feed this
   back into Module 15's regression suite as a new test case — the
   specific failure that caused THIS incident should never regress silently again.
```
```markdown
# FILE: runbooks/security-incident.md
# STATUS: new file (Module 59)

## Alert: elevated authorization_denied_rate or prompt_injection_score
(Module 29 section 15's detection signals)

1. CONTAIN FIRST — if the signal is unambiguous (a confirmed injection
   attempt succeeded, not just detected and blocked), invoke Module 33
   section 15's kill switch for the affected component BEFORE full
   investigation. Availability of the containment action matters more
   than root-cause speed in the first few minutes.

2. RECONSTRUCT — use Module 24's reproducibility tuple and Module 40's
   persistent provenance graph to answer EXACTLY what was retrieved,
   generated, and returned to which user, for the specific incident window.

3. ASSESS SCOPE — which tenants, documents, or users were potentially
   affected? (Module 29 section 15's audit trail is what makes this
   answerable at all rather than a guess.)

4. PATCH THE SPECIFIC GAP, not just the specific attack instance — Module
   29 section 15's principle: a fix that blocks this exact injection string
   without addressing the underlying gap in the defense-in-depth stack
   (Module 29 section 13) will be bypassed by the next variant.
```

## 7. The maintenance calendar — what needs periodic human review

Not everything this course built runs unattended. A production RAG system
needs a genuine, scheduled maintenance cadence, not purely reactive
firefighting:

```
Weekly:    Review Module 16's failure-classification dashboard for emerging
           patterns not yet caught by an automated alert.
Monthly:   Review Module 33's experiment backlog — which candidates are
           ready to graduate from shadow/canary to full rollout, per
           Module 33 section 15's evidence-driven progression.
Quarterly: Module 24 section 5's document review cycle — are governed
           documents still accurate, or overdue for revalidation?
           Module 15's gold evaluation set refresh — does it still
           reflect real query distribution, or has Module 22's query
           drift made it stale?
Annually:  Module 29's red-teaming exercise (full, not just automated
           regression) and Module 45's cost model reconciliation against
           a full year of actual cloud billing (Module 56 section 6).
```
**Nothing on this calendar is optional in the sense of "nice to have if
there's time"** — each item is the specific, scheduled version of a
failure mode this course spent a full module building detection for.
Skipping the quarterly document review doesn't mean nothing goes wrong; it
means Module 22's knowledge drift accumulates silently until it surfaces
as a user-visible incident instead of a routine review finding.

## 8. What this module adds, precisely

Nothing in Modules 1–58 is replaced. This module builds the human and
organizational process around all of it: discovery as an actual multi-
stakeholder interview process rather than a single demo (§2), team
structure mapped precisely to Module 26's complexity ladder rather than
guessed (§3), honest effort allocation that accounts for the unglamorous
80% of real project work (§4), a concrete gate checklist for the specific,
well-documented PoC-to-production gap (§5), incident runbooks that turn
Modules 20/29/39's detection into a specific sequence of actions rather
than a page an engineer has to improvise from (§6), and a maintenance
calendar that keeps this course's entire drift, calibration, governance,
and security machinery from silently decaying between the moment it's
built and the moment someone remembers to check it (§7).
