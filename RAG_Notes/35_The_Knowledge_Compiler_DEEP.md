# Module 35 — The Knowledge Compiler: RAG as a Distributed Query Execution Engine
*(Source: L96. Every module in this course has built one stage of a
pipeline — retrieval, reranking, verification, agents. This module reframes
the entire system through a genuinely different lens: RAG as a *compiler*.
Natural language is source code; a query plan is an intermediate
representation; SQL, vector search, graph traversal, and tool calls are
machine instructions. This reframe isn't decorative — it's what makes
optimization, type safety, cost estimation, and fallback planning into
first-class, principled operations instead of ad hoc pipeline logic.)*

## 1. Why the simple pipeline is fundamentally limited

The pipeline this course started with —
`Question → Embedding → Vector Search → Top-K → LLM → Answer` — cannot
express most of what Modules 6-34 actually built. It has no place for
hybrid retrieval strategy selection, graph traversal, structured-data
routing (Module 23 §3), authorization-aware query rewriting (Module 29 §5),
cost-aware model tiering (Module 23 §6), or adaptive re-planning under
uncertainty (Module 34 §13). A **Knowledge Fabric** architecture replaces it
with something closer to a distributed query execution engine:
```
                 Natural Language
                       │
                Intent Compiler
                       │
              Semantic Representation
                       │
              Logical Knowledge Plan
                       │
             Physical Execution Plan
                       │
          ┌────────────┼─────────────┐
          ▼            ▼             ▼
       Vector        Graph          SQL
       Search        Query          Query
          │            │             │
          └────────────┼─────────────┘
                       ▼
                API / Tool Calls
                       ▼
                Agent Execution
                       ▼
                Evidence Fusion
                       ▼
                  Verification
                       ▼
                Answer Compiler
                       ▼
                  Final Answer
```
Every stage in this diagram maps to a component this course has already
built — this module's contribution is the *architecture* that makes all of
them composable, optimizable, and reasoned-about systematically, rather than
wired together ad hoc.

## 2. The compiler analogy, precisely

A traditional compiler transforms `Source Code → Parsing → AST → Semantic
Analysis → Intermediate Representation → Optimization → Machine Code →
Execution`. Knowledge execution transforms `Natural Language → Intent
Parsing → Semantic Representation → Knowledge IR → Plan Optimization →
Physical Knowledge Plan → Distributed Execution → Verified Result`. The
correspondence is exact and useful:
```
Natural Language          ≈  Source Code
Knowledge Plan             ≈  Intermediate Representation
Retrieval/SQL/Graph/Agent   ≈  Machine Instructions
```
This analogy earns its keep because it imports decades of database and
compiler engineering wisdom directly: logical-vs-physical plan separation,
cost-based optimization, type checking, predicate pushdown — none of these
need to be reinvented for RAG; they need to be *adapted*.

## 3. The knowledge compiler pipeline

```
User Request
     │
     ▼
Intent Parser → Semantic Parser → Entity Resolver → Ontology Resolver
     │
     ▼
Query Decomposer → Logical Planner → Optimizer → Physical Planner
     │
     ▼
Policy Planner → Execution Scheduler → Distributed Runtime
     │
     ▼
Evidence Fusion → Verification Engine → Answer Compiler
```
Each box is a distinct component with a distinct responsibility, and — as in
a real compiler — each stage's output is a well-defined structure the next
stage consumes, not free text handed forward hopefully.

## 4. From natural language to intent — the surface form is not the plan

Consider: *"Which enterprise customers are likely to churn because of the
new pricing policy?"* This sentence contains multiple hidden operations that
have to be discovered before anything can execute:
```
Target:            enterprise customers
Question:           churn risk
Cause:               new pricing policy
Time:                 current / future
Required evidence:     customer contracts, pricing changes, usage,
                        historical churn, customer communications
Potential computation:  risk scoring
```
**The natural-language request is not the execution plan — it is merely the
surface representation of intent.** A structured intent representation is a
first useful step:
```json
{
  "intent": "identify_churn_risk",
  "population": "enterprise_customers",
  "cause": "new_pricing_policy",
  "time_scope": "current",
  "output": ["customers", "risk_score", "evidence"]
}
```
but this is still shallow — it names the pieces without specifying the
semantics each piece requires, which is what semantic parsing does next.

## 5. Semantic parsing — entities, relations, constraints, and predicates

The compiler identifies entities, relations, constraints, operations,
temporal scope, quantifiers, aggregation, and causality within the request.
*"enterprise customers"* → `Entity: Customer`, `Constraint: segment =
Enterprise`. *"new pricing policy"* → `Entity: PricingPolicy`, `Temporal:
latest version`. *"likely to churn"* → `Predicate: churn_probability >
threshold`. The natural-language request becomes a semantic query — a
structured object every downstream stage can reason about, rather than a
string every downstream stage would otherwise have to re-interpret from
scratch.

### Entity linking and ontology resolution — connecting to Module 30
*"Apple customers affected by the agreement"* — which Apple? Apple Inc.,
Apple Records, Apple Retail, an Apple subsidiary, or a specific Apple
account? Entity linking (Module 30 §5-§6) maps language to canonical
enterprise entities: `"Apple" → candidate entities → contextual scoring →
canonical entity → customer:48291`. This matters because **downstream
execution depends on exact identity** — a wrong entity link doesn't produce
an obviously wrong answer, it produces a confidently wrong one about the
wrong company entirely.

Entity linking tells us *what* entity this is; **ontology resolution**
(Module 30 §3-§4) tells us *what it means within the enterprise's semantic
model*. If the user says *"customer,"* the enterprise ontology might
distinguish `Prospect, SMB Customer, Enterprise Customer, Strategic Account,
Former Customer` — the compiler must resolve which of these the request
actually refers to. Similarly, *"revenue"* could mean `Gross Revenue, Net
Revenue, Recognized Revenue, ARR, MRR, Bookings, Contract Value` — genuinely
different numbers that a naive system would silently conflate. **Ontology
resolution prevents semantic ambiguity from leaking into execution**, where
it would otherwise surface only as a subtly wrong final number nobody
noticed was computed against the wrong definition.

## 6. Query decomposition

Complex requests should almost never execute as one giant, undifferentiated
operation. *"Find customers affected by the pricing change, determine their
contract exposure, check support complaints, estimate churn risk, and
calculate expected revenue loss"* decomposes into a dependency graph of
sub-operations — directly Module 9's query decomposition, now formalized as
a compiler stage with typed inputs and outputs (§11) rather than an
LLM-generated list of sub-questions.

## 7. Logical plans vs. physical plans — the single most important distinction in this module

**The logical plan describes what must happen, not how:**
```
FILTER   Customer.segment = Enterprise
JOIN     Customer, PricingImpact
JOIN     Customer, Contract
FILTER   Contract.status = Active
ENRICH   SupportSignals
ENRICH   UsageSignals
SCORE    ChurnModel
AGGREGATE ExpectedRevenueLoss
```
Notice this specifies nothing about *which* database, API, vector index,
model, region, or agent performs each step — that belongs entirely to the
**physical plan**:
```
Logical:                          Physical:
Find enterprise customers    →    PostgreSQL shard 17
Find affected customers      →    Graph traversal
Join contracts                →    Vector search index EU-West
Retrieve support signals       →    CRM API
Calculate churn risk            →    Cross-encoder reranker + Churn model v4
Estimate revenue                 →    Spark aggregation
```
**The same logical query can have many valid physical implementations** —
this single separation is what makes cost-based optimization (§10),
adaptive execution (§12), and fallback planning (§14) all possible, because
each of them operates on the space of physical plans *for a fixed logical
plan*, never having to re-derive what the request actually means.

```python
# FILE: src/logical_plan.py
# STATUS: new file (Module 35)

from dataclasses import dataclass, field


@dataclass
class LogicalOp:
    """One node in a logical plan. Deliberately says nothing about WHICH
    system executes it — that's the physical planner's job (§8)."""
    op_type: str          # "FILTER" | "JOIN" | "ENRICH" | "SCORE" | "AGGREGATE"
    target: str
    condition: str | None = None
    inputs: list[str] = field(default_factory=list)


@dataclass
class LogicalPlan:
    ops: list[LogicalOp]

    def describe(self) -> str:
        return " -> ".join(f"{op.op_type}({op.target})" for op in self.ops)
```

## 8. Source selection and source authority

The fabric may span PostgreSQL, Snowflake, BigQuery, Neo4j, OpenSearch, a
vector DB, object storage, CRM/ERP APIs, internal services, agent tools, and
external search. The compiler must decide **which source is authoritative
for each operation**: `Customer identity → CRM`, `Contract status →
Contract database`, `Policy definition → Governance repository`, `Support
complaints → Ticket system`, `Usage → Analytics warehouse`, `Unstructured
customer communications → Vector retrieval`. **Source selection is
therefore a semantic operation**, not a technical convenience — choosing the
wrong source for a given fact type produces a plausible-looking answer
grounded in the wrong data.

### When sources disagree
If CRM says `Customer status = Active`, the data warehouse says `Customer
status = Churned`, and the support system says `Account closed`, **the
execution engine must not arbitrarily pick one.** The semantic model should
encode explicit authority, version, freshness, precedence, and conflict
rules, directly extending Module 21's `TrustRegistry` and Module 24's
authority hierarchy to the *compiler* layer:
```
Customer lifecycle:      CRM > Warehouse
Historical analytics:    Warehouse > CRM
Operational closure:     Billing > CRM
```
**This is where governance becomes part of execution** — not a separate
policy check bolted onto the side of the query engine, but a rule the
physical planner consults when choosing which source resolves a given
operation.

## 9. Retrieval, graph, and tool planning as one optimization problem

**Retrieval planning**: given a need for evidence about *"why did customers
complain about the pricing change?"*, the planner chooses among dense,
sparse, hybrid, metadata-filtered, graph-expanded, temporal, semantic,
entity, or multi-hop retrieval (Modules 3, 6, 12) — for example, `known
customer ID → metadata filter → customer-specific documents → hybrid
retrieval → reranking`, dramatically cheaper than an undifferentiated global
vector search over millions of candidates.

**Graph planning**: if the knowledge graph contains `Customer →
HAS_CONTRACT → Contract → USES_PLAN → PricingPlan → AFFECTED_BY →
PricingChange`, graph traversal (Module 13, Module 30) may be dramatically
cheaper than document retrieval for the same fact — **graph execution
answers structural questions; vector retrieval answers semantic questions;
SQL answers relational/analytical questions; the execution engine combines
all three**, choosing per sub-operation rather than committing the whole
request to one retrieval paradigm.

**Tool planning**: sometimes the needed information doesn't exist in
storage at all — *"what's the current exchange-rate impact?"* needs an FX
API; *"is this account currently suspended?"* needs an account service.
This is Module 28's `ToolRouter`, now invoked as a first-class planning
decision alongside retrieval and graph strategy. The planner distinguishes
three fundamentally different operation kinds: `READ, COMPUTE, ACT` — and
this distinction matters enormously downstream, because `ACT` operations are
exactly the ones requiring Module 28 §10's `PolicyGateway` and Module 31
§9's saga/compensation machinery, while `READ` and `COMPUTE` typically don't.

## 10. Authorization planning and policy-aware query rewriting

**Authorization happens before execution, not after retrieval** — this
module's version of the principle Module 17 and Module 29 §5 both already
established. Given a request requiring customer contracts, employee
compensation, and legal documents, the planner evaluates identity, tenant,
role, purpose, data category, operation, jurisdiction, and policy, then
produces one of: `AUTHORIZED, DENIED, MASKED, AGGREGATED, REDACTED` — a
richer output space than a binary allow/deny, because a request can be
partially satisfiable even when fully denying it would be unnecessarily
restrictive.

**Policy-aware query rewriting** is the powerful idea here:
**authorization can transform the query rather than simply blocking it.**
```
Original:            SELECT employee_name, salary FROM compensation

Policy-aware:         SELECT department, AVG(salary)
                       FROM compensation GROUP BY department
```
The user doesn't merely receive `DENIED` — the system can produce a
policy-compliant *equivalent* query that answers a permissible version of
the same underlying question. This is directly analogous to view-based
security and query rewriting in traditional database systems, now applied
to a natural-language-driven knowledge fabric.

```python
# FILE: src/policy_aware_rewriter.py
# STATUS: new file (Module 35)

from dataclasses import dataclass


@dataclass
class QuerySpec:
    fields: list[str]
    source: str
    group_by: list[str] | None = None
    aggregate: dict[str, str] | None = None   # {field: "AVG" | "SUM" | ...}


class PolicyAwareRewriter:
    """Given a denied field-level request, attempts an AGGREGATED rewrite
    instead of a flat denial — the query-planning-layer instance of Module 29
    section 8's 'never let the LLM be the authorization layer': this rewrite
    logic is deterministic policy code, not a model decision."""

    def __init__(self, restricted_fields: dict[str, str]):
        # restricted_fields: {"salary": "department"} — field -> safe group_by substitute
        self.restricted_fields = restricted_fields

    def rewrite(self, spec: QuerySpec, authorized: bool) -> tuple[str, QuerySpec | None]:
        if authorized:
            return "AUTHORIZED", spec

        restricted = [f for f in spec.fields if f in self.restricted_fields]
        if not restricted:
            return "DENIED", None

        safe_group_by = list({self.restricted_fields[f] for f in restricted})
        rewritten = QuerySpec(
            fields=[f for f in spec.fields if f not in restricted],
            source=spec.source,
            group_by=safe_group_by,
            aggregate={f: "AVG" for f in restricted},
        )
        return "AGGREGATED", rewritten
```

```python
# FILE: src/test_policy_aware_rewriter.py
# STATUS: new file (Module 35)

from policy_aware_rewriter import PolicyAwareRewriter, QuerySpec


def main():
    rewriter = PolicyAwareRewriter(restricted_fields={"salary": "department"})

    original = QuerySpec(fields=["employee_name", "salary"], source="compensation")

    # Authorized caller: query passes through unchanged
    status, result = rewriter.rewrite(original, authorized=True)
    assert status == "AUTHORIZED"
    assert result.fields == ["employee_name", "salary"]

    # Unauthorized caller: NOT a flat denial — gets an aggregated, policy-safe rewrite
    status, result = rewriter.rewrite(original, authorized=False)
    assert status == "AGGREGATED"
    assert "salary" not in result.fields
    assert result.group_by == ["department"]
    assert result.aggregate == {"salary": "AVG"}

    print("Policy-aware rewriter test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_policy_aware_rewriter.py
```

## 11. Cost estimation and latency-aware physical planning

Once the logical plan is fixed, the optimizer asks: **what will each
candidate physical plan actually cost?** — database compute, vector search,
LLM tokens, agent calls, API calls, network transfer, GPU inference, memory,
latency, concurrency, and financial cost all factor in:
```
Plan A:  SQL (5ms) + Vector (80ms) + LLM (700ms)         ≈ 785ms
Plan B:  Graph (30ms) + SQL (20ms) + Small model (100ms)  ≈ 150ms
```
**The logical result is equivalent. The physical plan is not.** This is
exactly the same cost-based query optimization every mature SQL database
performs, now applied to a plan whose operators include vector search and
LLM inference alongside traditional data operations.

**Latency estimation must account for dependency structure**, directly
Module 26 §8's critical-path principle, now formalized as a planning-stage
computation rather than an after-the-fact observation: for a sequential
chain `A → B → C → D`, `L = L_A + L_B + L_C + L_D`; if `B`, `C`, `D` only
depend on `A`, `L ≈ L_A + max(L_B, L_C, L_D)`. The knowledge execution DAG
```
             Customer Set
            /     |      \
           ▼      ▼       ▼
      Contracts  Usage  Support
           \      |       /
            \     |      /
             ▼    ▼     ▼
                Scoring
                   ▼
                Revenue
```
lets `Contracts`, `Usage`, and `Support` execute concurrently before feeding
into `Scoring` — this is, in effect, a distributed dataflow engine, and the
physical planner's job is to discover this parallelism from the logical
plan's data dependencies, not have it hand-specified.

## 12. Adaptive execution — when the plan's assumptions turn out wrong

Static planning is not enough. If the planner expected `Customer population
= 50,000` but execution discovers `Customer population = 12,000,000`, the
original plan may now be badly suboptimal — a strategy fine for 50K rows can
be catastrophic at 12M. The runtime should adapt:
```
Initial Plan → Execute → Observe cardinality → Re-estimate → Re-optimize → Continue
```
This is directly analogous to adaptive query execution in modern
distributed databases, and it's the compiler-architecture generalization of
Module 23's per-request adaptive routing and Module 28's agent replanning —
here triggered specifically by observed execution statistics diverging from
the planner's cost-model assumptions, rather than by evidence contradicting
a hypothesis.

## 13. Evidence as a first-class runtime object

This is one of the most important ideas in the whole module. The engine
should never merely return `value = $4.7M`. It should return:
```
Result:        $4.7M
Evidence:       Contract records, Pricing policy v8, Customer usage records,
                Churn model output
Provenance:     source IDs
Freshness:      timestamps
Confidence:     0.93
Verification:   passed
```
`Result ≠ just a value` — instead, `Result = Value + Evidence + Provenance +
Confidence + Verification State`, carried through *every* stage of
execution, not attached only at the final answer-compilation step. This is
exactly Module 24's `AnswerProvenance` and Module 34's confidence-aware
facts, now specified as the runtime data type every operator in the
execution DAG must produce and consume — evidence isn't metadata bolted onto
the answer, it's the actual type flowing through the graph.

```python
# FILE: src/typed_execution.py
# STATUS: new file (Module 35)

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvidenceEnvelope:
    """The runtime type every operator in the execution DAG produces and
    consumes. Wrapping every value in this envelope is what keeps evidence,
    provenance, and confidence flowing THROUGH the plan rather than being
    reconstructed only at the final answer-compilation step."""
    value: Any
    evidence: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)
    confidence: float = 1.0
    verified: bool = False


class TypedOperator:
    """Base class for a typed knowledge operation (VectorRetrieve, SQLQuery,
    GraphTraverse, ...). Declares input/output types so the planner can
    detect a type mismatch BEFORE execution — see check_compatible below."""
    input_type: str
    output_type: str

    def run(self, envelope: EvidenceEnvelope) -> EvidenceEnvelope:
        raise NotImplementedError


def check_compatible(producer: TypedOperator, consumer: TypedOperator) -> tuple[bool, str | None]:
    """Semantic type checking for a plan edge — the compiler-architecture
    equivalent of ontology_validator.py's (Module 30) domain/range check,
    now applied to DATA TYPES flowing between plan operators instead of
    entity types in a graph edge."""
    if producer.output_type != consumer.input_type:
        return False, (f"type mismatch: '{producer.__class__.__name__}' produces "
                        f"'{producer.output_type}' but '{consumer.__class__.__name__}' "
                        f"expects '{consumer.input_type}'")
    return True, None
```

```python
# FILE: src/test_typed_execution.py
# STATUS: new file (Module 35)

from typed_execution import TypedOperator, check_compatible


class VectorRetrieve(TypedOperator):
    input_type = "Query"
    output_type = "EvidenceSet"


class SQLQuery(TypedOperator):
    input_type = "StructuredQuery"
    output_type = "Relation"


class LLMInfer(TypedOperator):
    input_type = "EvidenceSet"
    output_type = "Hypothesis"


def main():
    retrieve = VectorRetrieve()
    infer = LLMInfer()
    sql = SQLQuery()

    # Compatible chain: VectorRetrieve's EvidenceSet output feeds LLMInfer's
    # EvidenceSet input correctly.
    ok, reason = check_compatible(retrieve, infer)
    assert ok is True

    # Incompatible chain: SQLQuery produces a Relation, but LLMInfer expects
    # an EvidenceSet -- caught at PLAN TIME, before any execution happens.
    ok, reason = check_compatible(sql, infer)
    assert ok is False
    assert "type mismatch" in reason

    print("Typed execution test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_typed_execution.py
```

## 14. Evidence fusion, verification as a mandatory operator, and graceful fallback

**Evidence fusion**: different systems produce different evidence about the
same entity — `SQL: revenue = $2.4M`, `Graph: uses enterprise plan`,
`Vector: complained about price increase`, `CRM: renewal probability = 62%`
— and the engine fuses these into one composite record while **preserving
provenance for each individual fact**, exactly Module 24's provenance
discipline, now applied at the moment of fusion rather than only at final
citation time.

**Verification must be a mandatory plan stage, not an afterthought.** Don't:
`Execute → Answer → maybe verify`. Instead: `Execute → Verify → Accept /
Retry / Replan / Abstain` — verification becomes a required operator in
every plan, structurally guaranteed to run, exactly as Module 11's
`ClaimVerifier` and Module 28's planner-executor-verifier separation already
established, now made a non-optional node in the compiled plan graph rather
than a step a pipeline implementation might forget to call.

**Execution failure is not always system failure.** If the vector DB is
unavailable, a naive system fails outright. A knowledge execution engine
instead asks: *can another source satisfy the same semantic requirement?*
```
Vector DB (unavailable) → Hybrid search → BM25 → Graph expansion → Document retrieval
```
This is where Module 20's fault-tolerant architecture connects directly to
the compiler: **the plan itself contains a primary operator, a fallback
operator, and explicit fallback conditions** — fallback isn't external
infrastructure wrapped around the query engine, it's a property encoded
directly in the compiled plan.

## 15. Plan fragments and reuse

At enterprise scale, plans should be modular rather than monolithic:
`CustomerIdentificationPlan`, `ContractExposurePlan`, `SupportSignalPlan`,
`ChurnScoringPlan`, `RevenueAggregationPlan` — composed as
`CustomerIdentification → ContractExposure → SupportSignal → ChurnScoring →
RevenueAggregation`. This enables reuse across different natural-language
requests that happen to share a sub-computation, the same modularity
principle Module 26 §15 applied to whole-system architecture evolution, now
applied one level down to reusable plan components.

## 16. The Knowledge Intermediate Representation and type safety

Analogous to an AST in a traditional compiler, a **Knowledge Intermediate
Representation (KIR)** gives every operator a declared type: `EntityScan,
Filter, Join, GraphTraverse, VectorRetrieve, SQLQuery, APIInvoke,
AgentInvoke, Aggregate, Transform, Infer, Verify, Cite`. Each has a
signature: `VectorRetrieve: Query → EvidenceSet`, `SQLQuery: StructuredQuery
→ Relation`, `GraphTraverse: Entity + Path → EntitySet`, `LLMInfer:
EvidenceSet → Hypothesis`, `Verifier: Claim + Evidence →
VerificationResult`. This lets the compiler reason about compatibility
*before execution*, exactly as §13's `check_compatible` demonstrates: an
operation expecting `Customer[]` that receives `Document[]` should be caught
at plan-validation time, not discovered only when execution produces
nonsensical output.

### Semantic type checking goes beyond structural types
Ordinary type checking catches `int + string`. Knowledge execution needs to
catch `USD + EUR` (unless a currency conversion operator exists in the
chain), and `Revenue recognized in FY2025` being silently compared against
`Bookings in calendar 2025` — genuinely different metrics that structural
typing alone won't distinguish. The compiler therefore needs a genuine
**semantic type system**, tracking entity type, metric type, unit, currency,
time period, granularity, jurisdiction, confidence, and provenance as part
of every value's type — not just its shape.

## 17. Agent planning vs. query planning, and execution contracts

Once tool and agent operators (§9) enter the plan, agent planning (Module 28)
and query planning become two views of the same underlying execution graph:
**agents become execution operators** within the plan, subject to the same
cost estimation, type checking, and fallback machinery as a SQL query or a
vector search — not a separate, ungoverned subsystem bolted onto the side of
the compiler.

Every plan node should declare an explicit **execution contract**: input
schema, output schema, authorization requirement, timeout, retry policy,
cost budget, evidence requirement, verification requirement, and fallback.
For example:
```
VectorRetrieve
  Input:          Query
  Output:         EvidenceSet
  Timeout:        200ms
  Retry:          2
  Fallback:       BM25
  Evidence:       required
  Authorization:  tenant-scoped
```
**This is how the system becomes production-grade** — every operator's
failure modes, budget, and fallback behavior are specified declaratively as
part of the plan itself, directly unifying Module 20's reliability
architecture, Module 23's budget system, and Module 28's `PolicyGateway`
into one contract format every operator in the compiled plan must satisfy.

## 18. What this module changes about everything built before it

Nothing in Modules 1–34 is replaced by this reframe — `hybrid_retriever.py`,
`claim_verifier.py`, `decision_engine.py`, `ToolRouter`, and every other
component this course has built become **typed operators in a compiled
execution DAG**, not standalone pipeline stages wired together informally.
What the compiler architecture adds is the thing a collection of good
components doesn't automatically get for free: a **logical/physical
planning separation** that makes optimization principled, a **type system**
that catches mismatches before execution instead of after, **evidence as a
first-class runtime type** that survives fusion across heterogeneous
sources, and **execution contracts** that make fallback, budget, and
authorization declarative properties of the plan rather than scattered
implementation details. A RAG system that reaches this architecture has
stopped being a pipeline with a lot of good pieces, and become a genuine
query engine for enterprise knowledge — which is the frame the rest of this
course's remaining, still-untapped lessons (self-describing schemas,
distributed execution at scale, the continuous-trust closing architecture)
build on directly.
