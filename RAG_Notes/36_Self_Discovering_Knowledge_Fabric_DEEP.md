# Module 36 — Self-Discovering Knowledge Fabric: Schema, Entity, Relationship & Capability Intelligence
*(Source: L97. Module 30 built ontology validation and entity resolution
assuming a schema already exists and entity types are already known. Module
35's compiler assumed source authority rules are already configured. This
module asks the question that precedes both: when a brand-new, completely
unknown data source shows up — a database nobody documented, an API nobody
described — how does the system figure out what it even *is*, well enough to
trust it in production execution? This is semantic discovery, and it's a
genuinely harder problem than schema discovery.)*

## 1. The problem, concretely

Imagine an enterprise adds `CustomerRiskDB`, containing columns `cust_id,
acct_no, risk_lvl, last_eval, prod_code, arr_usd`. The Knowledge Fabric must
determine: is `cust_id` a Customer entity? Is `acct_no` an Account entity?
Is `risk_lvl` a risk classification, and against what scale? Is `last_eval`
an evaluation timestamp? Is `prod_code` a Product reference? Is `arr_usd`
Annual Recurring Revenue? And, critically, it must answer a much harder
question than any of these: **can I trust these interpretations enough to
use this source in production execution?** That is semantic discovery, not
mere schema discovery.

## 2. Schema discovery vs. schema intelligence

**Traditional schema discovery** asks: what tables exist? what columns
exist? what types do they have? what keys exist? **Knowledge Fabric schema
intelligence** asks a strictly larger question: what does this data *mean*?
Which enterprise concepts does it represent? Which entities does it
describe? Which relationships does it imply? How authoritative is it? How
fresh is it? Who owns it? Who can access it? What operations can be
performed on it? What policies apply?
```
Schema Discovery  →  Structure
Schema Intelligence →  Structure + Semantics + Relationships + Authority
                        + Quality + Governance + Capabilities
```
Every component this module builds exists to close the gap between these
two — structure alone tells you almost nothing about whether a source is
safe or correct to use.

## 3. The self-discovery pipeline

```
NEW KNOWLEDGE SOURCE
        │
Source Discovery → Connectivity Test → Schema Discovery → Data Profiling
        │
Semantic Profiling → Entity Detection → Ontology Mapping → Relationship Discovery
        │
Capability Discovery → Quality Assessment → Authority Assessment
        │
Governance Classification → Mapping Validation → Operator Generation
        │
Knowledge Registry → Production → Continuous Drift Detection
```
This becomes the **discovery plane** of the Knowledge Fabric — a permanent,
running subsystem, not a one-time onboarding script, because sources and
their semantics both keep changing (§13).

## 4. Source discovery and fingerprinting

A source first has to be *known to exist* — surfaced through a service
registry, cloud/data catalog, API gateway, database metadata, object
storage, event bus, git repository, infrastructure metadata, or manual
registration. Each gets a stable **source identity**: `source_id =
crm-prod-eu, type = PostgreSQL, location = EU, owner = Sales Operations,
environment = Production`. This identity should remain stable even as
implementation details change underneath it.

A **source fingerprint** tracks the properties that let the system detect
change over time: `Source ID, Type, Version, Region, Owner, Schema hash, API
specification hash, Data volume, Update frequency, Last observed`. If
`old_schema_hash != new_schema_hash`, **schema drift is detected** —
directly extending Module 22's data-drift monitoring to the schema layer
itself, catching structural change before it silently breaks every query
plan (Module 35) built against the old shape.

## 5. Connectivity is not trust

A dangerous mistake: `Can connect? → Yes → Register source.` **Connection
only establishes that the source is reachable — it establishes nothing about
correctness, authority, security, privacy, or semantic validity.**
`Connectivity ≠ Trust`. Trust must be established separately, through every
subsequent stage of this pipeline (§9-§12 for semantics, §14-§15 for
quality and authority) — a source that responds to a ping is not thereby
qualified to answer a production query.

## 6. Schema extraction across source classes

Different source classes require genuinely different extraction logic. For
**SQL**: `Database → Tables → Columns → Types → Indexes → Constraints →
Foreign keys → Statistics`. For **APIs**: `OpenAPI/GraphQL → Endpoints →
Request schemas → Response schemas → Authentication → Rate limits`. For
**documents**: `Repository → Files → Formats → Metadata → Content structures
→ Embedded entities`. For **event streams**: `Topic → Message schema → Event
types → Partitioning → Ordering → Retention`. **The discovery engine must
understand each of these source classes on its own terms** — a schema
extractor built only for SQL will silently fail to characterize an event
stream's ordering and retention semantics, which matter enormously for
whether that stream is safe to treat as a reliable evidence source at all.

## 7. Schema is only the beginning — data profiling and value pattern detection

Suppose discovery finds columns `customer_id, status, value, date`. **The
schema doesn't tell us whether `value` means revenue, ARR, contract value,
invoice amount, or market value.** This requires **data profiling** —
examining samples and statistics per field: null percentage, cardinality,
distribution, min, max, average, distinct values, pattern, frequency,
temporal behavior. For `arr_usd`: `null_rate: 0.2%, distinct: 1.2M, min: 0,
max: 45M, currency: USD, distribution: heavy-tail` — these characteristics
are semantic *clues*, not proof.

**Value pattern detection** goes further: `cust_id` values like
`CUS-10291, CUS-48321, CUS-92831` suggest a likely identifier in the
customer domain; `country_code` values like `US, DE, IN, JP` suggest a
country field; `created_at` values matching ISO-8601 suggest a timestamp.
**These are statistical signals, not proof** — a critical qualifier this
entire module keeps returning to, because it's exactly what §11's guardrail
exists to enforce structurally rather than leave as an unstated caveat.

## 8. Semantic profiling — combining evidence into candidate mappings

The system combines column name, description, sample values, statistics,
relationships, source metadata, owner metadata, documentation, and the
existing ontology to produce **ranked candidate mappings**, not a single
answer:
```
cust_id  →  Customer.id     0.97
            Account.id      0.41
            User.id         0.29

arr_usd  →  Customer.ARR       0.94
            Contract.Value     0.31
            Revenue            0.22
```
**The system should preserve the candidate distribution** — not collapse
immediately to the top-scoring mapping — because a downstream validation
step (§11) or a human reviewer may need to see and adjudicate the runner-up
candidates, especially when the top score isn't decisively higher than the
second.

## 9. Never treat semantic inference as fact

This is one of the most important rules in the entire module, and it
generalizes a principle Module 30 §8 already established for graph edges to
the *source-onboarding* stage specifically. **Bad architecture**: `LLM says
arr_usd = ARR → production mapping`, directly and immediately. **Better**:
```
Candidate interpretation → Evidence collection → Validation → Confidence
                          → Human/system approval → Production mapping
```
**Inference ≠ Truth.** A semantic mapping inferred from column names,
statistics, and an LLM's judgment is a hypothesis with a confidence score,
exactly like Module 30's inferred graph edges — it must clear an explicit
validation gate before it's allowed to drive production query execution
(Module 35), never promoted silently just because a model or a heuristic
proposed it with high stated confidence.

```python
# FILE: src/schema_mapping_validator.py
# STATUS: new file (Module 36)

from dataclasses import dataclass
from enum import Enum


class MappingStatus(Enum):
    CANDIDATE = "candidate"     # proposed, not yet used in production
    VALIDATED = "validated"     # cleared evidence + approval gate
    REJECTED = "rejected"


@dataclass
class CandidateMapping:
    source_field: str
    target_concept: str
    confidence: float
    evidence: list[str]


class SchemaMappingValidator:
    """Enforces 'inference is not fact': a candidate mapping, however high
    its confidence score, cannot become a PRODUCTION mapping until it passes
    an explicit evidence threshold AND an approval step — mirroring
    governance_gate.py's (Module 24) pre-admission discipline, applied here
    to semantic mappings instead of whole documents."""

    def __init__(self, min_confidence: float = 0.85, min_evidence_items: int = 2):
        self.min_confidence = min_confidence
        self.min_evidence_items = min_evidence_items

    def evaluate(self, candidate: CandidateMapping, approved_by: str | None) -> MappingStatus:
        if candidate.confidence < self.min_confidence:
            return MappingStatus.CANDIDATE   # not confident enough yet — stays a candidate
        if len(candidate.evidence) < self.min_evidence_items:
            return MappingStatus.CANDIDATE   # confident, but under-evidenced — still not enough
        if approved_by is None:
            return MappingStatus.CANDIDATE   # confident AND evidenced, but still needs approval
        return MappingStatus.VALIDATED
```

```python
# FILE: src/test_schema_mapping_validator.py
# STATUS: new file (Module 36)

from schema_mapping_validator import SchemaMappingValidator, CandidateMapping, MappingStatus


def main():
    validator = SchemaMappingValidator(min_confidence=0.85, min_evidence_items=2)

    weak = CandidateMapping("arr_usd", "Customer.ARR", confidence=0.60,
                             evidence=["column name similarity"])
    assert validator.evaluate(weak, approved_by=None) == MappingStatus.CANDIDATE

    strong_unapproved = CandidateMapping("arr_usd", "Customer.ARR", confidence=0.94,
                                          evidence=["column name similarity", "value range matches ARR distribution"])
    assert validator.evaluate(strong_unapproved, approved_by=None) == MappingStatus.CANDIDATE

    strong_approved = CandidateMapping("arr_usd", "Customer.ARR", confidence=0.94,
                                        evidence=["column name similarity", "value range matches ARR distribution"])
    assert validator.evaluate(strong_approved, approved_by="data_steward_1") == MappingStatus.VALIDATED

    print("Schema mapping validator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_schema_mapping_validator.py
```

## 10. Ontology mapping and the semantic transformation graph

Given an enterprise ontology `Customer { CustomerID, Segment,
LifecycleStatus, AnnualRecurringRevenue }` and a new source with `cust_id,
segment_cd, status, arr_usd`, the mapper proposes `cust_id →
Customer.CustomerID`, `segment_cd → Customer.Segment`, `status →
Customer.LifecycleStatus`, `arr_usd → Customer.AnnualRecurringRevenue` —
directly feeding `OntologyValidator` (Module 30 §4) with the mapping it
needs to validate future extracted triples against.

**Mapping is not always one-to-one.** Sometimes several source fields
combine into one semantic concept (`first_name + last_name → Customer.Name`)
or require a transformation (`currency + amount → NormalizedRevenue`,
requiring currency conversion). This motivates an explicit **semantic
transformation graph**:
```
Source Field → Normalization → Type Conversion → Unit Conversion
             → Ontology Entity → Canonical Property
```
e.g. `arr_usd → USD normalization → AnnualRecurringRevenue`, or `status_code
→ codebook lookup → CustomerLifecycleStatus`. **This transformation graph
becomes part of the execution engine** — directly a set of typed operators
in Module 35's Knowledge Intermediate Representation, not a one-time
onboarding artifact that gets discarded once mapping is "done."

### Codebook discovery
Many enterprise systems use opaque codes: `status = 1, status = 2, status =
7`. The fabric must determine `1 → Active, 2 → Suspended, 7 → Churned` from
documentation, lookup tables, API metadata, frequency patterns, existing
mappings, or owner confirmation — following the same
`candidate → evidence → validation` discipline as every other inference in
this module, never accepted on pattern-matching alone.

## 11. Entity detection, entity resolution, and the identity graph

**Entity detection** asks which real-world entities exist in a source at
all — Customer, Employee, Product, Contract, Invoice, Account, Device,
Location, Transaction, Policy — using identifiers, keys, names,
relationships, patterns, documentation, and the existing ontology as
evidence.

**Entity resolution across systems** is a distinct, harder problem: if CRM
has `customer_id = 48291`, Billing has `account_id = A91827`, and Support
has `organization_id = ORG-2938`, **are these the same organization?** This
is Module 30's entity resolution pipeline, now applied specifically at
*source-onboarding* time, to determine how a brand-new source's identifiers
relate to entities the fabric already knows about.

The result is maintained as an **identity graph**:
```
Canonical Customer
       │
       ├── CRM ID
       ├── Billing ID
       ├── Support ID
       ├── Data Warehouse ID
       └── Marketing ID
```
**This becomes one of the most valuable structures in the entire Knowledge
Fabric** — it's what lets Module 35's compiler join evidence across
heterogeneous sources correctly, resolving "the customer" as a single entity
regardless of which system's ID a given piece of evidence happens to carry.

## 12. Relationship discovery, and why explicit/inferred/semantic must never be conflated

If tables show `customer_id → contract_id` and `contract_id → product_id`,
the system can infer `Customer → HAS_CONTRACT → Contract → USES_PRODUCT →
Product`. But **inferred relationships must carry confidence and evidence,
never be treated identically to explicit ones**:

- **Explicit**: a database foreign key (`contract.customer_id REFERENCES
  customer.id`) — high confidence, structurally guaranteed.
- **Inferred**: observed co-occurrence (`customer_id appears in both
  systems`) — a potential relationship, not a guaranteed one.
- **Semantic**: the ontology states `Customer HAS Contract` — conceptually
  valid, but not evidence that *this specific* pair of records is actually
  related.

**These three should never be conflated.** Every discovered edge needs
explicit metadata: `Relationship: Customer → Contract, Type: HAS_CONTRACT,
Confidence: 0.98, Evidence: foreign key, Verified: yes` for the explicit
case, versus `Confidence: 0.71, Evidence: entity-resolution model, Verified:
pending` for an inferred one. **This prevents hallucinated graph
structure** — directly the same epistemic-status discipline Module 28 §8
applies to agent reasoning and Module 30 §8 applies to graph edges, now
applied at the moment a relationship is first discovered from raw source
data, before it ever becomes part of the production graph at all.

## 13. Capability discovery — a source is not merely data

A source may provide operations, not just queryable content. A CRM API may
support `get_customer, search_customer, update_customer, get_contract`; a
database may support `SELECT, JOIN, AGGREGATE`; a vector store may support
`semantic_search, metadata_filter, hybrid_search`. The fabric builds a
**capability registry** per source:
```
Source: CustomerDB
Capabilities:
  Entity lookup       ✓
  Filtering           ✓
  Aggregation         ✓
  Joins               ✓
  Full-text search    ✗
  Vector search        ✗
  Writes               ✓
  Transactions          ✓
```
**This becomes direct input to Module 35's physical planner** — when a query
arrives, the compiler consults the capability registry to determine what
operation can actually satisfy a given logical plan node against a given
source, rather than assuming every source can do everything.

### Read vs. write capabilities — a distinction that must never be inferred
A source might support `READ, WRITE, DELETE, TRANSACTION, BATCH, STREAM`.
**The Knowledge Fabric should never infer `API exists → write is allowed.`**
Capabilities must explicitly encode `supported operation + authorization +
policy` together — directly the same discipline Module 28 §5's tool
contracts and Module 29 §10's tool permission model already established for
agent tools, now applied at the moment a data source itself is first
registered, closing off an entire class of "the API technically supports
DELETE, so the agent assumed it was allowed to use it" failures before they
can occur.

```python
# FILE: src/capability_registry.py
# STATUS: new file (Module 36)

from dataclasses import dataclass, field


@dataclass
class Capability:
    operation: str          # "READ" | "WRITE" | "DELETE" | "TRANSACTION" | ...
    authorized: bool        # explicit — NEVER inferred from operation existing
    policy_ref: str | None = None


@dataclass
class CapabilityProfile:
    source_id: str
    capabilities: dict[str, Capability] = field(default_factory=dict)

    def supports(self, operation: str) -> bool:
        cap = self.capabilities.get(operation)
        # Existence of the capability entry is NOT sufficient — authorization
        # must be explicitly true, closing off the "API supports it, so it
        # must be allowed" inference this section warns against.
        return cap is not None and cap.authorized
```

```python
# FILE: src/test_capability_registry.py
# STATUS: new file (Module 36)

from capability_registry import CapabilityProfile, Capability


def main():
    profile = CapabilityProfile(
        source_id="CustomerDB",
        capabilities={
            "READ": Capability("READ", authorized=True),
            "WRITE": Capability("WRITE", authorized=False, policy_ref="write-requires-elevated-role"),
        },
    )

    assert profile.supports("READ") is True
    # WRITE technically exists as an API capability, but is NOT authorized —
    # the registry must not treat existence as authorization.
    assert profile.supports("WRITE") is False
    # An operation never registered at all is also unsupported, not an error.
    assert profile.supports("DELETE") is False

    print("Capability registry test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_capability_registry.py
```

## 14. Quality profiling — and why quality is contextual, not global

The fabric evaluates completeness, accuracy, consistency, timeliness,
uniqueness, and validity: `CustomerDB → Completeness: 98.4%, Uniqueness:
99.9%, Freshness: 3 seconds, Validity: 99.2%`. **But a source can be
excellent for one purpose and terrible for another** — CRM may be
authoritative for customer lifecycle but poor for financial revenue, while
the Finance Warehouse is authoritative for revenue but not lifecycle status.
**Source quality should therefore be modeled as `Source × Domain × Metric ×
Purpose`, never a single global score** — directly the same
contextual-reliability principle Module 34 §4 established for source
reliability in general, now specifically for the *quality profile* computed
at source-onboarding time.

## 15. Authority discovery — building the authority graph automatically

The system needs to know which source wins when sources disagree — not as a
manually hand-configured rule set (as Module 21's `TrustRegistry` and
Module 24's authority hierarchy assumed a human would configure), but
*discovered* from evidence about each source's track record, ownership, and
domain:
```
                    Customer Status
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
           CRM        Warehouse      Support
           0.98          0.62          0.51

                    Revenue
                       │
             ┌─────────┼─────────┐
             ▼         ▼         ▼
         Finance     CRM       Warehouse
          0.99       0.71         0.93
```
**Authority can depend on metric, time, region, business process, version,
and purpose** — this authority graph is exactly what Module 35 §8's source
selection consults at query-compilation time, and this module is where it
gets populated in the first place, automatically, as new sources are
discovered.

## 16. Governance classification and privacy-aware discovery

Every newly discovered field should be classified as it's discovered:
`customer_id → Internal identifier`, `revenue → Financial data`, `salary →
Highly sensitive`, `medical_status → Restricted`, `email → Personal data` —
then policy metadata is attached: classification, owner, retention,
jurisdiction, access policy, purpose restrictions. **This means discovery
automatically feeds governance** — a newly onboarded source is never left
unclassified while waiting for a separate governance review to catch up,
directly extending Module 24's governance metadata model to populate
automatically from the discovery pipeline rather than requiring a human to
manually classify every field.

**Privacy-aware discovery is a hard requirement, not a nice-to-have.** If a
source contains `customer_ssn`, the discovery system must not simply expose
it to the semantic layer for anyone to query:
```
Discovery → Sensitive-data detection → Classification → Policy → Restricted registration
```
**The system may know a field exists without allowing raw value
retrieval** — metadata visibility without unrestricted data visibility.
**PII detection** combines column names, regex, statistical patterns, known
identifiers, ML classifiers, ontology, and context — fields like `ssn,
passport_no, email, phone, dob` should generate high-confidence sensitivity
classifications automatically — but, following §9's rule, **that
classification itself must be verified, not trusted blindly just because a
detector flagged it with high confidence.**

## 17. Semantic drift — when the schema doesn't change but the meaning does

Six months after onboarding, `arr_usd` might silently change meaning from
*Annual Recurring Revenue* to *Projected Annual Revenue* — **the schema
hasn't changed; the semantics have.** This is the single hardest drift type
to detect, because §4's schema-hash fingerprinting is structurally blind to
it — the column name, type, and even its statistical distribution can
remain nearly identical while the underlying business meaning shifts
entirely.

Detecting semantic drift requires monitoring beyond structure: sudden shifts
in a field's relationship to other fields it previously correlated with,
changes in how downstream query results compare against independent
ground-truth checks, or explicit signals from source owners about upstream
business-process changes. **This is why the discovery pipeline in §3 ends
with `Continuous Drift Detection`, not a one-time onboarding step** — a
source validated once at registration time can silently become
mis-mapped later, and only ongoing monitoring, not a single approval gate,
catches that.

## 18. What this module changes about everything built before it

Nothing in Modules 1–35 is replaced. `OntologyValidator` (Module 30),
`TrustRegistry` (Module 21), the governance metadata model (Module 24), and
the compiler's source-selection logic (Module 35 §8) all assumed their
inputs — a validated ontology, configured trust tiers, classified fields, an
authority graph — already existed. **This module is where all of those
inputs get produced automatically, for a source nobody has manually
configured yet**, following the same discipline throughout: every inference
is a scored candidate, not a fact; every capability is explicitly
authorized, never inferred from mere existence; every quality and authority
judgment is scoped to a specific domain and purpose, never global; and every
discovered structure — schema, semantics, entities, relationships,
capabilities — remains under continuous drift detection rather than treated
as permanently settled once discovery completes. A Knowledge Fabric that
reaches this module can absorb a genuinely new, previously unknown data
source and determine, with evidence and appropriate caution rather than
blind trust, exactly how much to rely on it.
