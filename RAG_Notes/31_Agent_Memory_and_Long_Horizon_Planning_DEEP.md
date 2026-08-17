# Module 31 — Agent Memory Architecture & Long-Horizon Planning Stability
*(Source: L82, L83. Module 28 gave an agent a state object and a bounded loop
for a single request. This module answers what happens when an agent has to
operate across many requests, many sessions, and many hours — where does
everything it learned go, how does it decide what's worth keeping, how does
it avoid oscillating between two plans forever, and how does a multi-step
real-world action get undone when step three of four fails.)*

## 1. Why agents need memory — and why a bigger context window doesn't solve it

A one-shot RAG system is `query → retrieve → answer` — nothing needs to
persist past the response. An agent running for 30 minutes performs
`task → plan → retrieve → analyze → tool call → retrieve → replan → tool call
→ verify → retrieve → answer` — and if it cannot retain what it learned at
step 1 by the time it reaches step 8, it silently repeats the same work.
**Memory provides continuity that a stateless request/response cycle
cannot.**

It's tempting to think a sufficiently large context window solves this —
it doesn't. **Context and memory are different concepts entirely**:
```
Context = instructions + conversation + retrieved evidence + current state
Memory  = information available for future retrieval
Memory → retrieval → Context → LLM
```
Even a huge context window doesn't equal perfect memory, because context
still suffers from attention dilution, lost-in-the-middle degradation, higher
latency, higher cost, and — critically for an agent accumulating evidence
over many steps — **conflicting and stale information that a bigger window
doesn't resolve, only crams in alongside the correct version.** Long context
and memory solve genuinely different problems; conflating them is why
"just use a 1M-token context" is not a substitute for the architecture this
module builds.

## 2. The memory taxonomy

```
Agent Memory
│
├── Working Memory        (current task, temporary)
├── Session Memory         (current conversation)
├── Task Memory             (one execution, for resume/audit)
├── Episodic Memory          (specific past experiences)
├── Semantic Memory           (generalized knowledge)
├── Procedural Memory          (how to perform a task)
└── Organizational Memory       (institution-wide, governed)
```
Each serves a genuinely different purpose, and conflating them (storing
everything in one undifferentiated store) is the single most common agent
memory design mistake.

**Working memory** holds what the agent currently needs — goal, plan,
evidence, hypothesis, next action — and is deliberately temporary, discarded
once the task completes. It should be **structured, not a text blob**:
```python
# FILE: src/agent_state.py
# STATUS: extends AgentState from Module 28 §2 with the fields long-horizon
# execution requires — everything below is additive, nothing is replaced

from dataclasses import dataclass, field


@dataclass
class AgentState:
    goal: str
    constraints: dict
    assumptions: list[str] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    completed_tasks: list[str] = field(default_factory=list)
    active_tasks: list[str] = field(default_factory=list)
    failed_tasks: list[str] = field(default_factory=list)   # §9's negative knowledge
    evidence: list = field(default_factory=list)
    hypotheses: list = field(default_factory=list)
    claims: list = field(default_factory=list)
    tool_results: list = field(default_factory=list)
    memory_refs: list[str] = field(default_factory=list)     # pointers into long-term memory, not copies
    verification_status: dict = field(default_factory=dict)
    budget_remaining: dict = field(default_factory=dict)
    risk: str = "low"
    checkpoint: str | None = None   # §10
```
A structured state like this is far easier to validate, diff, checkpoint, and
recover than "here is everything the agent knows" as free text — every field
maps to a specific downstream consumer (the planner reads `plan` and
`active_tasks`; the verifier reads `claims`; the policy gateway reads `risk`
and `budget_remaining`).

**Session memory** holds information relevant to the current conversation —
*"enterprise customers only, India region, Q2 means Apr–Jun"* clarified
earlier in a session, reusable by later queries in the same session without
re-asking. **Task memory** belongs to one complete execution — its goal,
evidence, actions, and final state — kept specifically for resume, debugging,
audit, recovery, and evaluation after the task ends, distinct from session
memory because a task can span, or outlive, a single conversational session.

**Episodic memory** stores specific past experiences: *"Task 183 investigated
churn; pricing was not the primary cause; support-ticket metadata contained
the strongest signal."* **Semantic memory** stores generalized knowledge
extracted across many episodes: *"enterprise churn analysis should normally
examine pricing, product changes, support incidents, contract renewal
cycles, and competitors."* The distinction is precise: episodic answers *"what
happened in Task 183?"*; semantic answers *"what do we generally know?"* — an
agent that only has episodic memory has to rediscover the general pattern
every time; one that only has semantic memory has no record of the specific
prior investigation that established it.

**Procedural memory** stores *how* to perform a task — closer to workflow
knowledge than to a fact: *"to investigate churn: query customer metrics,
segment by plan, compare periods, retrieve incident history, verify candidate
explanations."* This is what lets a later agent skip re-deriving a good
investigation strategy from scratch.

```
                   MEMORY
                      │
        ┌─────────────┼─────────────┐
        ↓             ↓             ↓
    Working       Long-term      Procedural
        │             │             │
        │      ┌──────┴──────┐      │
        │      ↓             ↓      │
        │   Episodic      Semantic  │
        │
        └───────────→ Context ←─────┘
```

## 3. Not everything should become memory — the write policy

Suppose the agent retrieves *"temporary outage occurred at 14:03."* Should
that automatically become long-term memory? **Not necessarily** — it may be
task-specific, temporary, and low-value. Promoting every observation to
durable memory produces a store that's both bloated and untrustworthy,
because low-value, unverified, or one-off facts drown out the genuinely
durable knowledge worth retrieving later.

```
Observation → Candidate Memory → Importance? → Stable? → Useful later?
            → Authorized? → Store
```
A memory write should answer, concretely: *is this useful later? sufficiently
trustworthy? properly sourced? within retention policy? authorized for
storage? associated with the correct tenant/user?* Only then should it become
durable. **Memory importance** can be scored:
```
Importance = future_usefulness + recurrence + specificity + reliability − staleness_risk
```
High-value memory: company policy, a stable workflow, a verified user
preference. Low-value memory: temporary intermediate reasoning, an
irrelevant search result, a one-off failed query — exactly the kind of thing
§9's negative-knowledge store handles differently (worth remembering
*that it failed*, not worth promoting as a durable fact).

```python
# FILE: src/memory_write_policy.py
# STATUS: new file (Module 31)

from dataclasses import dataclass


@dataclass
class MemoryCandidate:
    content: str
    source: str
    recurrence: int          # how many times similar content has been observed
    specificity: float       # 0-1, how concrete/actionable vs. vague
    reliability: float       # 0-1, source trust (Module 21's TrustRegistry)
    staleness_risk: float    # 0-1, how quickly this is likely to become wrong


class MemoryWritePolicy:
    """Gatekeeps promotion from working memory to durable long-term memory.
    This is governance_gate.py's (Module 24) pre-admission discipline applied
    to memory instead of documents — bad memory should never enter the store
    in the first place, not be filtered out after the fact at retrieval time."""

    def __init__(self, importance_threshold: float = 0.5, authorized_tenants: set[str] | None = None):
        self.importance_threshold = importance_threshold
        self.authorized_tenants = authorized_tenants or set()

    def importance(self, candidate: MemoryCandidate) -> float:
        future_usefulness = 0.3 + 0.2 * min(candidate.recurrence, 3)
        return (
            future_usefulness
            + 0.15 * candidate.recurrence / max(candidate.recurrence, 1)
            + 0.25 * candidate.specificity
            + 0.25 * candidate.reliability
            - 0.3 * candidate.staleness_risk
        )

    def should_promote(self, candidate: MemoryCandidate, tenant: str) -> tuple[bool, str | None]:
        if tenant not in self.authorized_tenants:
            return False, f"tenant '{tenant}' not authorized for durable memory writes"
        score = self.importance(candidate)
        if score < self.importance_threshold:
            return False, f"importance {score:.2f} below threshold {self.importance_threshold}"
        return True, None
```

```python
# FILE: src/test_memory_write_policy.py
# STATUS: new file (Module 31)

from memory_write_policy import MemoryWritePolicy, MemoryCandidate


def main():
    policy = MemoryWritePolicy(importance_threshold=0.5, authorized_tenants={"tenant_a"})

    stable_fact = MemoryCandidate("Refund policy is 14 days.", "official-policy", recurrence=5,
                                   specificity=0.9, reliability=0.95, staleness_risk=0.1)
    ok, reason = policy.should_promote(stable_fact, tenant="tenant_a")
    assert ok is True

    noisy_observation = MemoryCandidate("Temporary outage at 14:03.", "log-scrape", recurrence=1,
                                         specificity=0.2, reliability=0.4, staleness_risk=0.9)
    ok, reason = policy.should_promote(noisy_observation, tenant="tenant_a")
    assert ok is False
    assert "importance" in reason

    ok, reason = policy.should_promote(stable_fact, tenant="tenant_b")   # unauthorized tenant
    assert ok is False
    assert "not authorized" in reason

    print("Memory write policy test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_memory_write_policy.py
```

## 4. Memory retrieval is RAG — with additional requirements

Once memory exists, the agent must decide which memories enter the current
context — and this is, structurally, the exact same problem as document
retrieval:
```
Agent Memory → Embedding → Vector Search → Metadata Filtering → Reranking → Context
```
Long-term agent memory is very often *implemented* using the same RAG
infrastructure this course has built from Module 2 onward. But memory adds
requirements plain document retrieval doesn't have: **identity, time,
provenance, ownership, forgetting, versioning.** A memory retrieval score
should not be similarity alone:
```
MemoryScore = semantic_relevance + recency + importance + task_relevance + trust − staleness
```
**Recency matters more here than in general document retrieval**: if
`Memory A` is a 2023 policy and `Memory B` is a 2026 policy, both may be
semantically relevant to the same query, but recency and version should
strongly influence which one actually gets selected — directly Module 22's
`BitemporalStore` logic, now applied to the agent's own accumulated memories
rather than only to the underlying document corpus. Every durable memory
should carry `created_at, updated_at, valid_from, valid_until,
source_timestamp`, letting the system answer *"was this memory valid when the
event it describes actually occurred?"* — the same valid-time-vs-system-time
distinction Module 22 established, now a property of memories, not just
documents.

```python
# FILE: src/memory_retrieval.py
# STATUS: new file (Module 31)

from dataclasses import dataclass
from datetime import datetime


@dataclass
class MemoryRecord:
    memory_id: str
    content: str
    embedding: list[float]
    valid_from: datetime
    valid_until: datetime | None
    trust: float           # from Module 21's TrustRegistry
    importance: float      # from MemoryWritePolicy at write time
    scope: str              # tenant/user/org scope for the permission filter


class MemoryRetriever:
    """Structurally identical to hybrid_retriever.py (Module 6) plus a
    security/scope filter BEFORE ranking — never after, per Module 17/29's
    authorization-before-retrieval principle, now applied to memory."""

    def __init__(self, records: list[MemoryRecord], embed_fn):
        self.records = records
        self.embed_fn = embed_fn

    def retrieve(self, query: str, requester_scope: str, at: datetime, top_k: int = 5) -> list[MemoryRecord]:
        query_vec = self.embed_fn(query)

        # Scope filter FIRST — a memory outside the requester's scope is never
        # scored or ranked, exactly the retrieval-time authorization boundary
        # Module 17 and Module 29 §5 both established.
        candidates = [r for r in self.records if r.scope == requester_scope]

        # Temporal filter — a memory not valid at query time is excluded, not
        # merely down-weighted (Module 22's hard-filter-vs-soft-weight distinction).
        candidates = [r for r in candidates
                      if r.valid_from <= at and (r.valid_until is None or at < r.valid_until)]

        def score(r: MemoryRecord) -> float:
            relevance = self._cosine(query_vec, r.embedding)
            recency = 1.0 / (1.0 + (at - r.valid_from).days / 365)
            return relevance + 0.2 * recency + 0.2 * r.importance + 0.2 * r.trust

        candidates.sort(key=score, reverse=True)
        return candidates[:top_k]

    def _cosine(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
```

## 5. Memory security and governance — memory is also data governance infrastructure

Memory must be protected against unauthorized access, cross-tenant leakage,
poisoning, prompt injection, data exfiltration, stale information, incorrect
promotion, and improper retention — **memory is simultaneously AI
infrastructure and data governance infrastructure**, and treating it only as
the former is how cross-tenant memory leaks happen. Every durable memory
needs governance metadata directly analogous to Module 24's document
governance record: `memory_id, owner, tenant, scope, source, created_at,
updated_at, valid_from, valid_until, classification, retention_policy,
confidence, provenance, version, status`.

**Memory classification** (`PUBLIC, INTERNAL, CONFIDENTIAL, RESTRICTED`)
must be respected by every retrieval request — a Support Agent authorized for
`INTERNAL` must never receive a `RESTRICTED` memory, enforced the same way
`§4`'s scope filter runs *before* ranking:
```
query → classification filter → authorization → retrieval
```
never `retrieve everything → hide sensitive results later` — the same
security-filtering-before-exposure principle Module 29 §5 established for
documents, now applied identically to memories.

**Memory auditability** treats every memory operation as an event:
`MEMORY_CREATED, MEMORY_READ, MEMORY_UPDATED, MEMORY_PROMOTED,
MEMORY_RETRACTED, MEMORY_DELETED, MEMORY_EXPIRED` — enabling *"who caused
this memory to exist, and who has read it?"* investigations, extending
Module 24's audit-log discipline to the memory layer specifically.

## 6. The memory provenance graph and retraction

For complex systems, provenance becomes a traceable chain:
```
Source Document → Retrieved Evidence → Agent Observation → Claim → Memory → Future Answer
```
letting the system answer *"why does the agent believe this?"* all the way
back to origin — Module 24's `ClaimProvenance` extended one more hop, from
"which chunk supports this claim" to "which memory, itself derived from
which original evidence, supports this claim."

**This chain has a critical consequence: memory retraction must propagate.**
If a source is later discovered to be wrong:
```
Source S1 → Memory M1 → Claim C1
     RETRACTED    ↓          ↓
              RETRACTED   RE-EVALUATE
```
A future agent must not blindly reuse `M1` once it's retracted — and any
`Claim` or `Answer` built on top of it needs to be flagged for
re-evaluation, not silently left standing. This is the memory-layer
generalization of Module 21's conflict handling: a retraction is not merely
"delete a fact," it's "invalidate everything downstream that depended on it,"
structurally identical to `knowledge_cache.py`'s dependency-tagged
invalidation (Module 22), now walking a claim/answer dependency chain instead
of a cache-key dependency chain.

```python
# FILE: src/memory_retraction.py
# STATUS: new file (Module 31)

class MemoryRetractionPropagator:
    """Walks the Memory -> Claim -> Answer provenance graph when a memory is
    retracted, flagging every downstream artifact for re-evaluation rather
    than leaving it silently standing on invalidated support."""

    def __init__(self, provenance_graph: dict[str, list[str]]):
        # provenance_graph: {memory_id: [claim_ids]}, {claim_id: [answer_ids]} merged
        self.provenance_graph = provenance_graph

    def retract(self, memory_id: str) -> dict[str, list[str]]:
        affected_claims = self.provenance_graph.get(memory_id, [])
        affected_answers = []
        for claim_id in affected_claims:
            affected_answers.extend(self.provenance_graph.get(claim_id, []))

        return {
            "retracted_memory": memory_id,
            "claims_to_reevaluate": affected_claims,
            "answers_to_reevaluate": affected_answers,
        }
```

**Memory refresh** applies periodic verification to memories with a defined
shelf life — a company policy memory might carry `refresh_interval = 30
days`; when retrieved past expiry, the system marks it stale, refreshes from
source, re-verifies, and updates, rather than trusting it permanently. This
is meaningfully safer than the alternative (assume anything not explicitly
retracted is still correct), because most staleness is never explicitly
flagged by anyone — it just silently accumulates.

## 7. Event sourcing — memory as a log, not just a store

A powerful alternative design persists the *sequence of events* rather than
only the current state:
```
TaskStarted → PlanCreated → ToolCalled → ToolReturned → EvidenceAdded
            → ClaimVerified → PlanUpdated → TaskCompleted
```
State can then be *reconstructed* from event history at any point —
this is event sourcing, and it gives an agent auditability, replay,
debugging, recovery, and trajectory analysis essentially for free, because
nothing about the agent's history is ever overwritten, only appended to.

### Three storage layers, kept deliberately separate
```
                  AGENT
                    │
        ┌───────────┼───────────┐
        ↓           ↓           ↓
    Event Log   State Store   Memory Store
        │           │           │
     history      current     long-term
                  execution     knowledge
```
`Event Log` (immutable history), `State Store` (current execution state,
derived by replaying/projecting the event log), and `Memory Store`
(long-term knowledge, populated by the write policy in §3) are different
concerns, and keeping them separate makes the whole system dramatically
easier to reason about — a bug in state projection can be fixed and replayed
from the event log without having corrupted the underlying memory store, and
a memory promotion decision can be audited independently of the moment-to-
moment execution state that triggered it.

```python
# FILE: src/event_sourced_agent.py
# STATUS: new file (Module 31)

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class AgentEvent:
    event_type: str        # "TaskStarted" | "ToolCalled" | "EvidenceAdded" | ...
    payload: dict
    timestamp: datetime = field(default_factory=datetime.utcnow)


class EventSourcedAgent:
    """The event log is the single source of truth; AgentState (§2) is a
    PROJECTION of it, never edited directly. Replaying the log from scratch
    must always reproduce the same state — this is what makes recovery and
    debugging tractable for a long-running agent."""

    def __init__(self):
        self.event_log: list[AgentEvent] = []

    def append(self, event: AgentEvent) -> None:
        self.event_log.append(event)

    def project_state(self) -> AgentState:
        state = AgentState(goal="", constraints={})
        for event in self.event_log:
            if event.event_type == "TaskStarted":
                state.goal = event.payload["goal"]
                state.constraints = event.payload.get("constraints", {})
            elif event.event_type == "ToolCalled":
                state.active_tasks.append(event.payload["action"])
            elif event.event_type == "ToolReturned":
                state.tool_results.append(event.payload["result"])
                if event.payload["action"] in state.active_tasks:
                    state.active_tasks.remove(event.payload["action"])
                    state.completed_tasks.append(event.payload["action"])
            elif event.event_type == "EvidenceAdded":
                state.evidence.append(event.payload["evidence"])
            elif event.event_type == "PlanUpdated":
                state.plan = event.payload["plan"]
        return state
```

## 8. Long-horizon execution state and checkpointing

Everything above composes into one operational state object:
```python
# AgentState (from §2) fields, restated as the "operational brain":
# goal, constraints, assumptions, hypotheses, plan, completed_tasks,
# active_tasks, failed_tasks, evidence, claims, tool_results, memory_refs,
# verification, budget, risk, checkpoint
```
Long tasks should **checkpoint** periodically:
```
Step 0 → Checkpoint → Steps 1-10 → Checkpoint → Steps 11-20 → Checkpoint
```
If a failure occurs mid-execution, the agent restarts by loading the latest
checkpoint and resuming — not by starting over from step 0, and not by
blindly continuing from an unknown, possibly-corrupted in-memory state. This
connects directly to §7's event log: a checkpoint is simply a cached
projection of `AgentState` at a known-good event-log position, saved so
recovery doesn't require replaying the entire history from the beginning
every time.

## 9. Rollback, sagas, and action risk — undoing what already happened

Sometimes continuing from a failed state is actively dangerous, not merely
inconvenient — if the agent changed a configuration and got an unexpected
result, the system may need genuine **rollback** or **compensation**, not
just a retry. For multi-step real-world actions:
```
A → B → C → D
```
if `D` fails, the correct response is often not "stop" but
**compensate C → compensate B → compensate A** — undoing each completed step
in reverse order. This is the **Saga pattern** from distributed systems,
applied directly to agent workflows: an agent capable of real-world side
effects (sending emails, modifying records, executing purchases) needs a
defined compensating action for every write action it can take, or a failure
partway through a multi-step task leaves the world in an inconsistent state
nobody accounted for.

### Read vs. write, and action risk tiers
```
Read:  search, retrieve, inspect, calculate      → low risk, freely retryable
Write: send email, modify record, delete data,
       change configuration, purchase             → require stronger controls
```
```
LOW       search document
MEDIUM    generate report
HIGH      modify database
CRITICAL  delete production data
```
Planning must incorporate this classification directly — this is Module 28
§10's `PolicyGateway` risk assessment, restated as a *planning-time*
concern, not only an execution-time gate: a plan that proposes a `CRITICAL`
action should route through authorization and, for the highest tiers, human
approval *before* the plan is even finalized, not discovered as a rejection
only once the agent tries to execute it.

```python
# FILE: src/saga_executor.py
# STATUS: new file (Module 31)

from dataclasses import dataclass
from typing import Callable


@dataclass
class SagaStep:
    name: str
    action: Callable[[], dict]
    compensate: Callable[[dict], None]   # receives the action's own result to undo it
    risk: str   # "low" | "medium" | "high" | "critical"


class SagaExecutor:
    """Executes a sequence of write actions with compensation on failure —
    the multi-step-action counterpart to PolicyGateway (Module 28 §10),
    which governs whether a SINGLE action is allowed to run at all."""

    def __init__(self, policy_gateway):
        self.policy_gateway = policy_gateway

    def run(self, steps: list[SagaStep], agent_identity: str) -> tuple[bool, list[str]]:
        completed: list[tuple[SagaStep, dict]] = []

        for step in steps:
            allowed, reason = self.policy_gateway.evaluate_risk(step.name, step.risk, agent_identity)
            if not allowed:
                self._compensate_all(completed)
                return False, [f"step '{step.name}' rejected: {reason}"]

            try:
                result = step.action()
                completed.append((step, result))
            except Exception as exc:
                self._compensate_all(completed)
                return False, [f"step '{step.name}' failed: {exc}"]

        return True, []

    def _compensate_all(self, completed: list[tuple[SagaStep, dict]]) -> None:
        for step, result in reversed(completed):   # undo in REVERSE order
            step.compensate(result)
```

```python
# FILE: src/test_saga_executor.py
# STATUS: new file (Module 31)

from saga_executor import SagaExecutor, SagaStep


class MockPolicyGateway:
    def evaluate_risk(self, name, risk, identity):
        return True, None   # always allow, for this test


def main():
    compensated = []

    def make_step(name, should_fail=False):
        def action():
            if should_fail:
                raise RuntimeError(f"{name} failed")
            return {"name": name, "done": True}
        def compensate(result):
            compensated.append(result["name"])
        return SagaStep(name, action, compensate, risk="medium")

    executor = SagaExecutor(MockPolicyGateway())

    # All steps succeed: no compensation needed
    ok, errors = executor.run([make_step("A"), make_step("B")], "agent_1")
    assert ok is True
    assert compensated == []

    # Step C fails: A and B (already completed) must be compensated, in reverse order
    compensated.clear()
    ok, errors = executor.run([make_step("A"), make_step("B"), make_step("C", should_fail=True)], "agent_1")
    assert ok is False
    assert compensated == ["B", "A"]   # reverse order

    print("Saga executor test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_saga_executor.py
```

## 10. Planner–executor–verifier architecture

A common, strongly recommended architecture separates planning, execution,
and verification into distinct components rather than one undifferentiated
agent loop:
```
Planner → Plan → Executor → {Tool A, Tool B, Tool C} → Observe → Verifier
                                                                      │
                                                          ┌───────────┴───────────┐
                                                          ▼                       ▼
                                                        Pass                    Fail
                                                          ▼                       ▼
                                                        Next                   Replan
```
This separation improves controllability precisely because each component
has one job: the planner decides *what* to do, the executor *does* it (via
`ToolRouter`, Module 28 §4), and the verifier independently checks *whether
it worked* — reusing `ClaimVerifier` (Module 11) rather than trusting the
executor's own success signal, the same "don't let a component grade its own
work" principle that motivates independent verification everywhere else in
this course.

## 11. Reflection, and why unbounded reflection is a real production failure mode

A production reflection loop:
```
PLAN → ACT → OBSERVE → VERIFY → REFLECT → Is strategy still valid?
                                              ├── YES → CONTINUE
                                              └── NO  → REPLAN
```
**Reflection should trigger a concrete state transition, not merely generate
more prose.** A poorly designed agent can fall into
`Reason → Critique → Reason → Critique → Reason → Critique → ...` —
wasting budget on reflection that never actually changes the plan. The fix is
a hard **reflection budget** and explicit **stopping criteria**: reflection
gets a bounded number of iterations per decision point, and if it hasn't
converged to a concrete action by then, the agent defaults to its
current-best plan rather than reflecting indefinitely — directly extending
Module 28 §6's budget discipline to the reflection sub-loop specifically, not
just the outer agent loop.

## 12. Detecting and breaking planning thrashing

A healthy agent converges: `goal → evidence → decision → action →
verification → completion`. A pathological agent oscillates:
```
Plan A → Plan B → Plan A → Plan B → ...
```
This is **planning thrashing**, and it needs active detection, not just hope
that it won't happen: track plan similarity across replanning events, state
changes per step, repeated actions, repeated queries, and failed hypotheses
being retried. **If the same action repeats a set number of times (e.g. 5),
the system should intervene** — stop, escalate to a human, or force a
strategy change, rather than let the loop continue consuming budget with no
progress.

```python
# FILE: src/thrashing_detector.py
# STATUS: new file (Module 31)

from collections import Counter


class ThrashingDetector:
    """Tracks the agent's own action history to detect oscillation or
    repetition — the planning-layer counterpart to iterative_retriever.py's
    (Module 12) hop-count stopping condition, triggered by PATTERN rather
    than count alone."""

    def __init__(self, repeat_threshold: int = 5, oscillation_window: int = 6):
        self.repeat_threshold = repeat_threshold
        self.oscillation_window = oscillation_window
        self.action_history: list[str] = []

    def record(self, action_signature: str) -> None:
        self.action_history.append(action_signature)

    def is_thrashing(self) -> tuple[bool, str | None]:
        if not self.action_history:
            return False, None

        counts = Counter(self.action_history)
        most_common_action, count = counts.most_common(1)[0]
        if count >= self.repeat_threshold:
            return True, f"action '{most_common_action}' repeated {count} times"

        recent = self.action_history[-self.oscillation_window:]
        if len(recent) == self.oscillation_window and len(set(recent)) <= 2:
            return True, f"oscillating between {set(recent)} over the last {self.oscillation_window} steps"

        return False, None
```

```python
# FILE: src/test_thrashing_detector.py
# STATUS: new file (Module 31)

from thrashing_detector import ThrashingDetector


def main():
    detector = ThrashingDetector(repeat_threshold=5, oscillation_window=6)
    for _ in range(4):
        detector.record("search(pricing)")
    is_thrashing, _ = detector.is_thrashing()
    assert is_thrashing is False   # 4 repeats: not yet at threshold

    detector.record("search(pricing)")   # 5th repeat
    is_thrashing, reason = detector.is_thrashing()
    assert is_thrashing is True
    assert "repeated 5 times" in reason

    oscillator = ThrashingDetector(repeat_threshold=10, oscillation_window=6)
    for action in ["plan_A", "plan_B", "plan_A", "plan_B", "plan_A", "plan_B"]:
        oscillator.record(action)
    is_thrashing, reason = oscillator.is_thrashing()
    assert is_thrashing is True
    assert "oscillating" in reason

    print("Thrashing detector test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_thrashing_detector.py
```

## 13. Tool result memory, tool failure memory, and negative knowledge

**Tool result memory** caches `(query, tool, parameters, result, timestamp)`
so an identical later query can reuse a cached result instead of repeating an
unnecessary call — but mutable tools (anything backed by data that changes)
require a freshness check before reuse, exactly `knowledge_cache.py`'s
(Module 22) dependency-aware invalidation, now applied to tool calls instead
of retrieval answers.

**Tool failure memory** is just as important and easy to overlook: if
`search("customer churn pricing")` returns no results, the agent should
remember that specific failure and try a materially different query next
time (*"enterprise renewal price increase"*) rather than repeating the exact
failed query — this is what §12's thrashing detector is the safety net for,
but failure memory is the proactive fix that prevents needing the safety net
in the first place.

**Negative knowledge** generalizes this: agents should store not just what
they know, but explicitly *what did not work* — *"Dataset X does not contain
cancellation reasons"* — preventing repeated, wasted exploration of a dead
end across an entire trajectory, or even across future tasks if negative
knowledge is promoted to durable memory via §3's write policy.

## 14. Planning as information acquisition

A sophisticated planner is not executing a static checklist — it's
continuously solving: *"what should I do next to reduce uncertainty while
progressing toward the goal?"* This means the planner should weigh:
```
NextAction = f(goal_progress, information_gain, cost, risk)
```
rather than simply working down a predetermined list. This reframes planning
as an active search over *what to learn next*, not just *what to do next* —
and it's the conceptual link between this module's planning material and
Module 28 §7's hypothesis management: a planner reasoning about information
gain will naturally prioritize actions that discriminate between competing
hypotheses over actions that merely confirm the leading one.

## 15. The complete long-horizon architecture

```
GOAL → PLANNER → CURRENT STATE
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
         MEMORY              EVIDENCE
        RETRIEVAL           RETRIEVAL
             │                   │
             └─────────┬─────────┘
                       ▼
                   CONTEXT
                       ▼
                    REASON
                       ▼
               ACTION PROPOSAL
                       ▼
                 POLICY GATE
                       ▼
                     TOOL
                       ▼
                   OBSERVE
                       ▼
                    VERIFY
                       ▼
               UPDATE STATE
                       ▼
                CHECKPOINT
                       ▼
               MEMORY WRITE
                       ▼
                  REPLAN?
                  /      \
                YES       NO
                 ▼         ▼
             CONTINUE    FINAL
```
Every box in this diagram is a component this module (or Module 28) already
built: memory retrieval is §4, the policy gate is Module 28 §10, checkpoint
is §8, memory write is §3, and the replan branch runs through §11-§12's
reflection and thrashing safeguards.

## 16. The single most important principle in this module

The goal is **not** "give the agent the largest possible memory." The goal
is: **give the agent the smallest, most relevant, most trustworthy, properly
authorized context necessary for the current decision.** This single
principle explains every mechanism this module built — memory retrieval
scoring, the write policy's importance threshold, security filtering before
exposure, expiration and refresh, verification before trust, and
retraction propagation. A memory architecture optimized for *completeness*
rather than this principle produces an agent that's slower, more expensive,
more confusable, and — because more low-value memory means more surface area
for something stale or wrong to get picked up — **less trustworthy**, not
more.

## 17. Closing connection — RAG becoming a control system

Put together, Modules 28 and 31 mark a real shift in what "RAG" means for a
long-running agent: it stops being a retrieval step inside a pipeline and
becomes the continuous substrate a control system runs on — goal, plan,
memory, and evidence retrieval all feeding one governed decision loop, with
checkpointing and sagas for recoverability, thrashing detection for
stability, and the policy gateway as the one non-negotiable boundary between
what the agent *proposes* and what actually happens in the world. Nothing
from Modules 1–30 is replaced by this — `hybrid_retriever.py`,
`claim_verifier.py`, `conflict_detector.py`, and `governance_gate.py` are all
still exactly what memory retrieval (§4) and evidence retrieval both call
into — but a long-horizon agent is where all of it finally has to work
together continuously, not just once per request.
