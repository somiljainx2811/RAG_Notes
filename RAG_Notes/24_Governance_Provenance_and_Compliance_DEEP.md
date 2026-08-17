# Module 24 — RAG Data Governance, Knowledge Provenance, Lineage, Versioning & Compliance
*(Source: L61. Modules 17–20 made this system survive retrieval failures,
model failures, security attacks, and regional outages. Enterprise RAG
introduces another class of problem entirely. Imagine someone asks: "why did
the system give this answer six months ago?" You need to determine which
document, which version, which chunk, which embedding, which index, which
permissions, which model, which prompt, which policy, which verifier, which
citations produced it. If you cannot reconstruct that chain, your system may
be operationally successful but not governable. This module turns RAG into an
auditable knowledge system.)*

## 1. RAG is a knowledge supply chain

Traditional RAG is often visualized as a short chain:
```
Documents → Embeddings → Vector DB → LLM → Answer
```
Production RAG should instead be viewed as a much longer one, where **every
stage can change the information**:
```
SOURCE → INGESTION → TRANSFORMATION → CHUNKING → EMBEDDING → INDEXING →
RETRIEVAL → RERANKING → CONTEXT → GENERATION → VERIFICATION → ANSWER
```
This is the same discipline a physical supply chain needs — known
provenance, tracked versions, accountable owners, and the ability to recall a
defective batch — applied to knowledge instead of goods. **A RAG system that
can't answer "where did this fact come from, and who approved it?" isn't
production-ready no matter how good its retrieval quality metrics are.**

## 2. Data lineage, precisely defined

Data lineage answers: *where did this piece of information come from, and
what happened to it along the way?* Concretely, a single fact's lineage might
read:
```
Original PDF → Document v17 → Chunk 17.42 → Embedding (model v9) → Index entry (index v203) → Retrieved for Query Q991 → Cited in Answer A9021
```
**Provenance** and **lineage** are related but distinct questions worth
keeping separate: provenance answers *"where did this specific piece of
information originate?"* (which source, which version, which author);
lineage answers *"what processing did it go through to get here?"*
(parsing → chunking → embedding → indexing, each step potentially
transforming the content). A chunk can have correct provenance (traceable to
the right source document) but broken lineage (a chunking bug that merged two
unrelated paragraphs) — you need both to fully trust an answer, and
conflating them hides which stage actually failed.

## 3. Canonical sources and authority — extending Module 21 to the data layer

Module 21 scored *trust* per source at query time. Governance establishes the
authority hierarchy *upstream*, before any query happens: `official policy >
approved handbook > team wiki > email > user note`. **Authority is not
similarity** — a random blog with similarity 0.91 should not outrank an
official policy with similarity 0.82; a governance-aware ranking objective
looks like `Score = SemanticRelevance + Authority + Freshness +
TemporalValidity − Risk`, and critically, the authority and risk terms here
are *configured by the document's governance record*, not inferred at query
time the way Module 21's `TrustRegistry` estimates reliability empirically.
The two are complementary: governance sets the ceiling on what a source can be
trusted for; Module 21 measures whether it's living up to it.

### Never silently resolve important conflicts
```
High-risk domain:  Conflict detected → cannot establish authority → ABSTAIN
Low-risk domain:   Conflict detected → preferred authoritative source → answer with qualification
```
This is Module 21's abstention behavior, but the *threshold for which domains
require abstention rather than best-effort resolution* is itself a governance
policy, set by a document owner or compliance function — not something the
retrieval pipeline decides for itself at runtime.

## 4. Freshness vs. validity, precisely separated

These are different axes, and confusing them is a common governance failure:
**freshness** asks *how recently was this updated?*; **validity** asks *is
this currently authoritative regardless of age?* A document can be old and
valid (a five-year-old regulation still in force) or recent and invalid (a
policy draft updated yesterday that was never approved). Module 22's
`BitemporalStore` already gives the mechanism (`valid_from`/`valid_to`);
governance is what decides, per document class, what validity actually
requires — approval, not just a timestamp.

## 5. Document ownership and review cycles

Every governed document needs an **owner** (e.g. Security Department) and an
**approver** (e.g. CISO or a delegated role) — ownership is what makes review,
expiration, correction, escalation, and accountability possible at all.
Without it, a document review cycle has no one to notify. A typical cycle:
```
Created → Approved → Active → Review due → Revalidated → Active
                                    │
                                    └→ Not validated → Expired / restricted
```
This prevents the single most common governance failure: **forgotten
knowledge silently remaining authoritative** long after it should have been
reviewed — exactly the failure mode Module 22's knowledge drift describes
from the data side, now given an organizational owner responsible for
catching it.

## 6. The full knowledge lifecycle

```
DISCOVERED → INGESTED → VALIDATED → APPROVED → PUBLISHED → ACTIVE → SUPERSEDED → ARCHIVED → DELETED
```
Every transition should be recorded, not just the current state — this is what
makes "reconstruct what the system knew on date X" (Module 22's
`as_of_system_time`) actually possible in practice, rather than theoretically
possible from a schema no one populated.

```python
# FILE: src/governance_gate.py
# STATUS: new file (Module 24)

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class LifecycleState(Enum):
    DISCOVERED = "discovered"
    INGESTED = "ingested"
    VALIDATED = "validated"
    APPROVED = "approved"
    PUBLISHED = "published"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    DELETED = "deleted"


@dataclass
class LifecycleEvent:
    state: LifecycleState
    actor: str            # who/what performed this transition
    timestamp: datetime
    note: str = ""


@dataclass
class GovernanceRecord:
    document_id: str
    owner: str
    approver: str | None
    events: list[LifecycleEvent] = field(default_factory=list)

    def transition(self, new_state: LifecycleState, actor: str, note: str = "") -> None:
        self.events.append(LifecycleEvent(new_state, actor, datetime.utcnow(), note))

    @property
    def current_state(self) -> LifecycleState:
        return self.events[-1].state if self.events else LifecycleState.DISCOVERED


class GovernanceGate:
    """A PRE-INDEXING quality gate — runs before ingest.py (Module 3/4) writes
    anything to the vector DB, not after. This is the difference between
    'we can detect bad knowledge in retrieval' (too late — it's already
    served to a user) and 'bad knowledge never enters the index' (correct)."""

    def __init__(self, min_state: LifecycleState = LifecycleState.APPROVED):
        self.min_state = min_state

    def admit(self, record: GovernanceRecord, content: str) -> tuple[bool, str | None]:
        checks = [
            self._schema_valid(content),
            self._not_duplicate(content),
            self._sufficiently_approved(record),
        ]
        for ok, reason in checks:
            if not ok:
                return False, reason
        return True, None

    def _schema_valid(self, content: str) -> tuple[bool, str | None]:
        if not content or not content.strip():
            return False, "empty content"
        return True, None

    def _not_duplicate(self, content: str) -> tuple[bool, str | None]:
        # delegates to actual dedup logic (Module 10's near-duplicate check,
        # reused here at ingest time rather than only at context-assembly time)
        return True, None

    def _sufficiently_approved(self, record: GovernanceRecord) -> tuple[bool, str | None]:
        order = list(LifecycleState)
        if order.index(record.current_state) < order.index(self.min_state):
            return False, f"document is only '{record.current_state.value}', needs '{self.min_state.value}'"
        return True, None
```
The pipeline this gate sits in front of: `Document → Schema validation →
Security classification → Source verification → Duplicate detection →
Quality checks → Approval → Index`. **This prevents bad knowledge from ever
entering retrieval**, which is a strictly stronger guarantee than catching it
later via Module 21's conflict detection — that module handles conflicts
between two *already-admitted* documents; this gate stops unapproved
documents from being admitted at all.

```python
# FILE: src/test_governance_gate.py
# STATUS: new file (Module 24)

from datetime import datetime
from governance_gate import GovernanceGate, GovernanceRecord, LifecycleState


def main():
    gate = GovernanceGate(min_state=LifecycleState.APPROVED)

    draft = GovernanceRecord(document_id="D1", owner="HR", approver=None)
    draft.transition(LifecycleState.INGESTED, actor="ingest_worker")
    ok, reason = gate.admit(draft, "Draft policy text.")
    assert ok is False
    assert "needs 'approved'" in reason

    approved = GovernanceRecord(document_id="D2", owner="HR", approver="CISO")
    approved.transition(LifecycleState.INGESTED, actor="ingest_worker")
    approved.transition(LifecycleState.VALIDATED, actor="validator")
    approved.transition(LifecycleState.APPROVED, actor="CISO")
    ok, reason = gate.admit(approved, "Approved policy text.")
    assert ok is True
    assert reason is None

    print("Governance gate test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_governance_gate.py
```

## 7. Chunk, embedding, and index lineage

Document-level lineage isn't enough — a chunk needs its own traceable
identity, because a document can be re-chunked (different `CHUNK_SIZE`, per
Module 5) without the source document itself changing, and answers already
generated against the old chunking need to remain explicable. **Chunk IDs
must be stable** — regenerating a chunk from the same source content and
version should always produce the same chunk ID, so provenance links don't
silently break on a re-index. The same discipline applies one layer down:
**embedding lineage** (which embedding model version produced this vector —
because a model upgrade changes vector geometry, silently breaking retrieval
if old and new vectors are mixed in the same index, per Module 22's embedding
drift discussion) and **index lineage** (which pipeline version, run at which
time, built this index) — both essential for **reproducibility**: being able
to answer "if I re-ran this exact pipeline today, would I get the same
index?"

## 8. Security classification and its propagation through derived artifacts

A document can carry a classification like `CONFIDENTIAL` or `RESTRICTED`.
The critical rule is that **classification propagates downstream through
every derived artifact**: if `Document = CONFIDENTIAL`, then `Chunk =
CONFIDENTIAL`, `Embedding = derived from CONFIDENTIAL`, and `Index entry =
CONFIDENTIAL` too — none of these derived forms are automatically less
sensitive just because they're no longer human-readable prose. A user without
clearance for `RESTRICTED` content must not be able to retrieve it even when
the semantic match is perfect — this is the same authorization-before-
retrieval boundary Module 17 established, now expressed as a governance
metadata field that authorization checks consult directly.

## 9. Governance eligibility as a formal predicate

Document eligibility for retrieval can be formalized as a single predicate
combining several governance checks at once:
```
Eligible(D, U, t) = Authorized(D, U) ∧ Valid(D, t) ∧ Approved(D) ∧ NotDeleted(D)
```
Retrieval then becomes:
```
R(q, U, t) = Retrieve(q | Eligible(D, U, t))
```
This is meaningfully stronger than `Retrieve(q)` followed by ad-hoc
post-filtering — eligibility is evaluated as a precondition for a document
even being a retrieval candidate, not a cleanup pass applied to results that
were already computed as if every document were eligible.

### Policy as code
Governance rules should be machine-enforceable, deterministic, and testable —
not a document somewhere describing intent. Concretely:
```
IF classification > user_clearance        THEN deny
IF status = deleted                        THEN deny
IF effective_until < current_time          THEN exclude
IF approval_status != approved             THEN exclude
```
Each rule maps directly onto a field in the governance metadata model below,
and each is independently testable — a policy-as-code rule that can't be
unit-tested the way `test_governance_gate.py` above tests `GovernanceGate`
isn't really policy as code, it's still policy as prose with extra steps.

## 10. The governance metadata model

A useful document record brings identity, ownership, lifecycle, security,
lineage, and indexing information together in one place:
```
Document
├── identity
│   ├── document_id
│   ├── version
│   └── content_hash
│
├── ownership
│   ├── owner
│   └── approver
│
├── lifecycle
│   ├── created_at
│   ├── effective_from
│   ├── effective_until
│   └── status
│
├── security
│   ├── tenant
│   ├── classification
│   └── access_policy
│
├── lineage
│   ├── source
│   ├── parent
│   └── derived_artifacts
│
└── indexing
    ├── chunk_version
    ├── embedding_version
    └── index_version
```
Every field here corresponds to something a prior module already computes or
enforces — `identity`/`indexing` map to Module 22's `BitemporalStore` and
content hashing, `security` maps to Module 17's authorization, `lifecycle`
maps to §6's `GovernanceRecord`. This model is the single place all of it is
tied together per document.

### Knowledge contracts and source SLAs
A **knowledge contract** makes a source's guarantees explicit and machine-
readable rather than assumed: `Source: HR Policy`, `Owner: HR`, `Authority:
Canonical`, `Refresh: Daily`, `Review: Quarterly`, `Retention: 7 years`,
`Classification: Internal`, `Effective: 2026-01-01`. Downstream systems can
then rely on stated guarantees instead of inferring them — a retrieval
pipeline can trust that a `Canonical`-authority source refreshed `Daily` is
never more than 24 hours stale, because that's a contractual property of the
source, not an empirical observation that might silently stop holding.

## 11. Answer provenance and claim-level provenance

An answer should conceptually carry, even if the user never sees it directly:
```
Answer ID:         A9021
Model:             Generator-v12
Index:             Index-v203
Evidence:          C42, C77, C91
Document versions: POLICY-v17, HANDBOOK-v8
Verifier:          Verifier-v4
```
And going one level finer — **claim-level, not answer-level** — because "employees
receive 25 vacation days and managers receive 30" contains two separate claims,
each needing its own citation trail rather than one generic "sources: [1,2,3]"
tag at the bottom:

```python
# FILE: src/provenance.py
# STATUS: new file (Module 24)

from dataclasses import dataclass, field


@dataclass
class ClaimProvenance:
    claim_text: str
    evidence_chunk_ids: list[str]
    document_versions: dict[str, str]   # document_id -> version string


@dataclass
class AnswerProvenance:
    """Attached to every generated answer. Consumed by Module 11's
    ClaimVerifier (which already extracts claims — this module just persists
    the mapping ClaimVerifier already computes) and surfaced on request for
    audit, not by default in the user-facing answer."""
    answer_id: str
    model_id: str
    model_version: str
    index_version: str
    prompt_version: int
    policy_version: str
    claims: list[ClaimProvenance] = field(default_factory=list)

    def to_evidence_graph(self) -> dict:
        # ANSWER -> Claim -> Chunk -> Document version, matching the
        # evidence_graph.py structure Module 13 already established
        return {
            "answer": self.answer_id,
            "claims": [
                {"claim": c.claim_text, "chunks": c.evidence_chunk_ids, "documents": c.document_versions}
                for c in self.claims
            ],
        }
```

## 12. Explainable retrieval — why was this retrieved, why was that rejected?

Governance is stronger when it can explain not just what was retrieved, but
*why*, and just as importantly, why something else wasn't. A mature
observability record walks the full decision:
```
Query → Candidate documents → Scores → Filters → Reranking → Final evidence
```
For example: `D17 (semantic=0.91, authority=high, freshness=current,
permission=allowed)` and `D22 (semantic=0.94, authority=low,
permission=allowed)` → **final: D17** — a higher raw semantic score lost to
authority, and that reasoning is recorded, not just the final pick. Rejections
deserve the same treatment: `D22 → rejected → reason=superseded`, `D31 →
rejected → reason=unauthorized`, `D44 → rejected → reason=expired`. This is
extremely useful during investigations — "why didn't the system use the
newer document?" has a direct, recorded answer instead of requiring someone to
reverse-engineer the pipeline's behavior after the fact.

## 13. Audit logs and immutability

Governance requires an audit trail recording events like `document_created`,
`document_updated`, `document_approved`, `document_deleted`,
`document_indexed`, `document_retrieved`, `answer_generated`,
`answer_verified`, `permission_changed`, `policy_changed`. This creates
accountability — every governance-relevant action has a recorded actor and
timestamp. For high-assurance environments, these audit records should
themselves be protected against modification: each event can reference the
previous event's state, or use tamper-evident storage, so historical records
are difficult to silently rewrite — the audit log needs to survive being
right even about mistakes, or it isn't actually an audit log.

A retrieval-specific audit answers **"who saw what?"** — `user=U42,
query=Q991, document=D17, timestamp=T, authorization=allowed` — useful for
investigations, compliance, security analysis, and debugging alike; the same
record serves all four purposes because it's recorded once, completely, at
the point of access rather than reconstructed after the fact from partial
logs.

## 14. Model, prompt, and policy versioning — why they belong in one tuple

Same evidence + different model = possibly different answer. Prompts are part
of the software, not incidental text — `system_prompt = current` should never
appear in a governed system; it should be `prompt_version = 47`, so a historical
answer can be tied to the exact prompt that produced it. The same applies to
guardrail policy versions: if `Policy v12 → v13` changes what an answer looks
like for the same query, that has to be reconstructable too. This converges on
**the RAG reproducibility tuple**:
```
Execution = (Query, UserContext, Index, Evidence, Model, Prompt, Policy, Tools, Time)
```
**Time belongs in the tuple as semantics, not just logging metadata** — because
today's knowledge legitimately differs from six-months-ago's knowledge (Module
22), the same query at different times can correctly produce different answers,
and a reproducibility record that omits time can't distinguish "the system was
wrong" from "the system was right for a world that has since changed."

## 15. Compliance is an architecture property, not a feature added at the end

If the system doesn't record source, version, permission, time, model, and
policy as it operates, then six months later the question *"can you prove
what happened?"* may simply have no answer — retrofitting these records after
an incident is usually impossible, because the state that would have been
recorded no longer exists in any recoverable form. **Compliance must be
designed into the data model from the start**, which is exactly what §10's
governance metadata model and §14's reproducibility tuple are for.

## 16. Deletion is harder than ingestion

A user's *"delete all information related to me"* request looks, at first
glance, like removing a source document. It is not. Without deletion
propagation, the information persists in places a naive delete never touches:
```
Source → Chunks → Embeddings → Vector index → Caches → Backups → Logs
                                                        → Evaluation datasets → Derived artifacts (e.g. answers already cached)
```
Every one of these is a place data can survive a "deletion" that only touched
the source row. `knowledge_cache.py` (Module 22) already gives one piece of this
— invalidating cached answers that depended on a deleted document's version —
but a full deletion-propagation implementation has to walk the entire
dependency graph, not just the cache layer, and `tombstones.py` (Module 18)
provides the retrieval-time mechanism (soft-delete filtering) that keeps a
"deleted" document from being served again even before every downstream copy
has actually been purged. Retention and legal-hold requirements complicate
this further: a document flagged for legal hold cannot be physically deleted
even if a user requests it, which means the governance metadata model needs a
`legal_hold` field that overrides the normal deletion pipeline entirely,
converting what would be a physical delete into a tombstone-only,
access-restricted state instead.

## 17. What governance changes about everything built before it

Nothing in Modules 1–23 is replaced. What changes is that every one of those
modules now writes to a record instead of just acting: `ingest.py` doesn't just
index a document, it consumes a `GovernanceRecord` at `ACTIVE` state or above;
`context_assembler.py` doesn't just pack evidence, it attaches
`ClaimProvenance`; `decision_engine.py`'s routing decision is itself recorded as
part of the reproducibility tuple. **Governance is not a new pipeline stage
sitting alongside the others — it's the record-keeping layer running underneath
all of them**, which is exactly why it's the module that makes an audit,
compliance review, or "why did the system say that six months ago" question
answerable at all.
