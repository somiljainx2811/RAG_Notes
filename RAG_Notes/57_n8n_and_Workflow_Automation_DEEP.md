# Module 57 — n8n & Workflow Automation for RAG Systems
*(This module goes beyond the source course's own lessons. Modules 1–56
built and deployed a RAG system as code, owned by engineers. Real
organizations frequently need that system triggered by and wired into
business processes — a new support ticket, a scheduled report, a Slack
message — owned and modified by people who aren't writing Python. This
module builds where a visual, low-code workflow tool genuinely fits this
architecture, and — just as important — draws the line precisely where it
doesn't, because that line gets crossed often and expensively in practice.)*

## 1. What n8n actually is, and the category it belongs to

n8n is a **visual, node-based workflow automation tool** — an open-source
alternative to Zapier and Make, where a workflow is a graph of connected
nodes (triggers, actions, transformations, conditionals) built and edited
visually rather than in code, and executable either self-hosted or via a
managed cloud offering. **The category this belongs to is glue, not
reasoning** — n8n nodes are typically thin wrappers around an API call, a
data transformation, or a conditional branch; they are not designed to
host Module 21's trust-weighted conflict resolution or Module 38's
justification-based truth maintenance, and attempting to build that logic
as a sprawling node graph is a well-known way to produce something far
harder to reason about and test than the equivalent Python module.

## 2. The correct architectural boundary

```
Business Event → n8n workflow → [HTTP call] → RAG API (Modules 1-53's architecture) → n8n workflow → Business Action
     (trigger)        (glue)                        (the actual reasoning engine)              (glue)          (routing)
```
**n8n's job is everything on the left and right of that arrow — never the
arrow's destination.** A new support ticket, a scheduled cron trigger, an
incoming email, a webhook from a CRM — these are exactly the events n8n is
built to react to, and routing the RAG system's output to Slack, updating
a ticket status, or sending an email are exactly the actions it's built to
take. **The RAG system itself — retrieval, reranking, verification,
conflict resolution, agentic orchestration — stays exactly where Modules
1-53 built it: as versioned, tested, code-reviewed application code,
exposed as an API n8n calls, never reimplemented as a node graph.**

## 3. A concrete workflow — small-loop escalation, wired as n8n

```json
{
  "name": "support-ticket-rag-response",
  "nodes": [
    {
      "name": "New Ticket Trigger",
      "type": "n8n-nodes-base.webhook",
      "parameters": { "path": "new-ticket", "httpMethod": "POST" }
    },
    {
      "name": "Call RAG API",
      "type": "n8n-nodes-base.httpRequest",
      "parameters": {
        "url": "https://internal-rag-api/answer",
        "method": "POST",
        "jsonBody": "={{ { \"question\": $json.ticket_body, \"tenant_id\": $json.tenant_id } }}",
        "authentication": "predefinedCredentialType",
        "nodeCredentialType": "httpHeaderAuth"
      }
    },
    {
      "name": "Confidence Check",
      "type": "n8n-nodes-base.if",
      "parameters": {
        "conditions": {
          "number": [{ "value1": "={{ $json.confidence }}", "operation": "smaller", "value2": 0.85 }]
        }
      }
    },
    {
      "name": "Escalate to Human (Slack)",
      "type": "n8n-nodes-base.slack",
      "parameters": {
        "channel": "#support-escalations",
        "text": "={{ \"Low-confidence ticket needs review: \" + $json.ticket_id }}"
      }
    },
    {
      "name": "Auto-Respond to Ticket",
      "type": "n8n-nodes-base.httpRequest",
      "parameters": {
        "url": "={{ \"https://ticketing-system/api/tickets/\" + $json.ticket_id + \"/respond\" }}",
        "method": "POST",
        "jsonBody": "={{ { \"response\": $json.answer, \"citations\": $json.citations } }}"
      }
    }
  ],
  "connections": {
    "New Ticket Trigger": { "main": [[{ "node": "Call RAG API", "type": "main", "index": 0 }]] },
    "Call RAG API": { "main": [[{ "node": "Confidence Check", "type": "main", "index": 0 }]] },
    "Confidence Check": {
      "main": [
        [{ "node": "Escalate to Human (Slack)", "type": "main", "index": 0 }],
        [{ "node": "Auto-Respond to Ticket", "type": "main", "index": 0 }]
      ]
    }
  }
}
```
**What this workflow correctly does**: it implements Module 34 §11's
risk-aware threshold *routing decision* (escalate below a confidence
floor, auto-respond above it) — but the confidence *number itself* was
computed by the RAG API's own `EvidenceDecisionPolicy` (Module 39 §5),
not by n8n. The workflow only branches on a value it received; it never
computes trust, verifies a claim, or resolves a conflict. **This is exactly
the correct boundary from §2** — the "if" node is doing routing, the RAG
API did the reasoning.

## 4. Where the boundary gets crossed, and why it's expensive when it does

A common, tempting mistake: as a workflow like §3's grows, someone adds a
few more "if" nodes to handle an edge case, then a "function" node with
inline JavaScript to reshape some data, then another branch for a second
edge case — and within a few months, business logic that should live in
Module 21's `ConflictDetector` or Module 34's `RiskAwareThresholdEngine`
has been reimplemented, piecemeal, as an increasingly tangled node graph.
**The specific costs this incurs, concretely**: no unit tests (Module
15's regression suite has no equivalent for a visual workflow graph), no
code review discipline (a node graph diff in a pull request is far less
legible than a Python diff), and no reuse of this course's actual
verification/conflict/trust machinery — the workflow's ad hoc "if"
conditions silently reimplement, and usually under-implement, logic
Modules 21/34/38 already built correctly. **The fix, stated as a rule**:
any conditional logic beyond "route based on a value the RAG API already
computed" is a signal the logic belongs in the API, not the workflow — add
a field to the API's response rather than a node to the workflow.

## 5. Extending Module 54 §7's decision framework to include n8n

```python
# FILE: src/orchestration_layer_decision.py
# STATUS: new file (Module 57)

from dataclasses import dataclass
from enum import Enum


class OrchestrationChoice(Enum):
    N8N_WORKFLOW = "n8n_workflow"
    LANGCHAIN_LANGGRAPH = "langchain_langgraph"       # Module 54
    RAW_ARCHITECTURE = "raw_architecture"               # this course's own Modules 1-53


@dataclass
class OrchestrationInputs:
    is_business_process_glue: bool         # triggers, routing, notifying external systems
    involves_reasoning_over_evidence: bool   # conflict resolution, trust scoring, verification
    owned_by_non_engineers: bool


class OrchestrationLayerDecisionEngine:
    """Extends framework_decision.py's (Module 54 section 7) two-way
    choice into three, adding n8n as a distinct category from BOTH the
    framework and raw-code options — because n8n solves a different
    problem (business-process glue) than either of them (reasoning
    architecture), and the three should compose, not compete."""

    def recommend(self, inputs: OrchestrationInputs) -> tuple[OrchestrationChoice, str]:
        if inputs.involves_reasoning_over_evidence:
            return (OrchestrationChoice.RAW_ARCHITECTURE,
                    "Any logic touching evidence trust, conflict resolution, or verification "
                    "belongs in tested, versioned code (Modules 21, 34, 38) — never a workflow node graph.")

        if inputs.is_business_process_glue and inputs.owned_by_non_engineers:
            return (OrchestrationChoice.N8N_WORKFLOW,
                    "Trigger/route/notify logic, owned by the team closest to the business process — "
                    "n8n's actual strength, and a poor fit for a raw code deployment non-engineers can't maintain.")

        return (OrchestrationChoice.LANGCHAIN_LANGGRAPH,
                "Engineer-owned orchestration with standard retrieval/agent patterns — "
                "use the framework layer (Module 54), reserving raw code for the differentiating logic underneath it.")
```

```python
# FILE: src/test_orchestration_layer_decision.py
# STATUS: new file (Module 57)

from orchestration_layer_decision import OrchestrationLayerDecisionEngine, OrchestrationChoice, OrchestrationInputs


def main():
    engine = OrchestrationLayerDecisionEngine()

    # Confidence-based ticket routing, owned by the support team: n8n is correct.
    glue = OrchestrationInputs(is_business_process_glue=True, involves_reasoning_over_evidence=False,
                                owned_by_non_engineers=True)
    choice, _ = engine.recommend(glue)
    assert choice == OrchestrationChoice.N8N_WORKFLOW

    # Conflict resolution between disagreeing sources: NEVER n8n, regardless
    # of who nominally "owns" the workflow it might be tempting to bolt onto.
    reasoning = OrchestrationInputs(is_business_process_glue=True, involves_reasoning_over_evidence=True,
                                     owned_by_non_engineers=True)
    choice, reason = engine.recommend(reasoning)
    assert choice == OrchestrationChoice.RAW_ARCHITECTURE
    assert "never a workflow node graph" in reason

    print("Orchestration layer decision test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_orchestration_layer_decision.py
```

## 6. Security — why n8n's blast radius is larger than it looks

An n8n instance typically holds **credentials for many connected
systems simultaneously** — Slack, a ticketing system, email, a CRM, and
the internal RAG API all in one place — which makes it a concentrated,
high-value target in exactly the sense Module 29 §1 named for a
"compromised dependency" attacker class. **The specific, actionable
consequence**: every credential n8n holds should follow Module 28 §5's
least-privilege principle individually, not be granted broad admin-level
access "to make workflows easier to build" — a Slack credential scoped to
post in `#support-escalations` only, not a workspace-admin token; a
ticketing-system credential scoped to read/update tickets, never to delete
them or modify user permissions. **Self-hosted vs. cloud-hosted n8n is
itself a Module 45 §5 build-vs-buy decision**: self-hosting keeps
credentials inside the organization's own network boundary (stronger for
regulated data, per Module 24's classification model) at the cost of
operational ownership (patching, availability — Module 20's reliability
discipline now applies to the n8n instance itself); cloud-hosted trades
that operational burden for trusting a third party with a credential store
that, per this section's opening point, is unusually concentrated and
valuable.

## 6. Security — why n8n's blast radius is larger than it looks

An n8n instance typically holds **credentials for many connected
systems simultaneously** — Slack, a ticketing system, email, a CRM, and
the internal RAG API all in one place — which makes it a concentrated,
high-value target in exactly the sense Module 29 §1 named for a
"compromised dependency" attacker class. **The specific, actionable
consequence**: every credential n8n holds should follow Module 28 §5's
least-privilege principle individually, not be granted broad admin-level
access "to make workflows easier to build" — a Slack credential scoped to
post in `#support-escalations` only, not a workspace-admin token; a
ticketing-system credential scoped to read/update tickets, never to delete
them or modify user permissions. **Self-hosted vs. cloud-hosted n8n is
itself a Module 45 §5 build-vs-buy decision**: self-hosting keeps
credentials inside the organization's own network boundary (stronger for
regulated data, per Module 24's classification model) at the cost of
operational ownership (patching, availability — Module 20's reliability
discipline now applies to the n8n instance itself); cloud-hosted trades
that operational burden for trusting a third party with a credential store
that, per this section's opening point, is unusually concentrated and
valuable.

## 7. Reliability patterns for workflows, mapped from Module 20

A workflow calling the RAG API needs the same failure-handling discipline
Module 20 built for any external dependency — n8n provides the mechanism,
but the *policy* (what counts as retryable, how many attempts, what the
fallback is) is exactly Module 20's graceful-degradation ladder, now
expressed as node configuration rather than application code:

```json
{
  "name": "Call RAG API",
  "type": "n8n-nodes-base.httpRequest",
  "parameters": {
    "url": "https://internal-rag-api/answer",
    "options": {
      "retry": { "maxTries": 3, "waitBetweenTries": 2000 },
      "timeout": 15000
    },
    "continueOnFail": true
  }
},
{
  "name": "RAG API Failed — Fallback",
  "type": "n8n-nodes-base.if",
  "parameters": {
    "conditions": { "boolean": [{ "value1": "={{ $json.error !== undefined }}", "value2": true }] }
  }
}
```
**The fallback branch matters for the same reason Module 20's degradation
ladder does**: if the RAG API is genuinely unavailable, the workflow's
correct behavior is not to silently drop the ticket — it should route to
the same human-escalation path §3's low-confidence branch already uses,
treating "the system couldn't answer" and "the system wasn't sure" as two
inputs to the same fallback, rather than two unhandled failure modes with
different, accidental behavior.

## 8. Workflow versioning and testing — mitigating the gap named in section 4

Section 4 named the lack of unit-test-equivalent coverage as a real cost of
node-graph logic. This is mitigated, not eliminated, by two disciplines
worth adopting deliberately: **exporting workflow JSON to source control**
(the workflow definitions shown in §3 and §7 are exactly what gets
committed — treating a workflow export the same way Module 56 treats a
Terraform file, a reviewable, diffable artifact, not a live-edited object
that only exists inside the n8n UI) and **pinned test data** (n8n supports
pinning a fixed sample input to a node during development, letting a
workflow be manually re-run against a known input after a change —
strictly weaker than Module 15's automated regression suite, since it
requires a human to trigger and check it, but meaningfully better than no
verification at all before a workflow change ships). **Neither substitutes
for §4's underlying rule** — this discipline makes glue-layer workflows
safer to change, it does not make node graphs an acceptable place to build
reasoning logic.

## 9. What this module adds, precisely

Nothing in Modules 1–56 is replaced — n8n sits alongside, never inside,
the architecture this course built. What this module adds is a precise
boundary for where a visual, low-code workflow tool genuinely earns its
place (business-process triggers, routing, and notification, especially
when ownership needs to sit with a team that isn't writing Python) and
where crossing that boundary is a specific, recurring, and expensive
mistake (reimplementing evidence reasoning, conflict resolution, or trust
scoring as an increasingly tangled node graph instead of calling into the
tested code that already does it correctly) — plus the security discipline
a credential-concentrated automation layer requires with more force, not
less, than an ordinary application service.
