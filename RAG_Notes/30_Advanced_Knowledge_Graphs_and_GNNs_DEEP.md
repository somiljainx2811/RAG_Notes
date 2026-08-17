# Module 30 — Advanced Knowledge Representation: Ontologies, Entity Resolution at Scale & Graph Neural Networks for RAG
*(Source: L91, L92. Module 13 built a working evidence graph with simple
`(source, relation, target)` triples and BFS traversal. This module goes much
deeper on the two hardest problems that make graphs work at real scale: how
do you decide two mentions refer to the same real-world entity when the
corpus contains millions of them, and how do you let the graph itself
generalize and reason beyond exactly what was written down. It closes with
graph neural networks — a genuinely different computational approach to
graph reasoning than the symbolic traversal Module 13 used.)*

## 1. The knowledge representation problem

Module 13's evidence graph was pragmatic: extract triples, add edges, do BFS.
That works for the shape of question Module 13 was solving, but it silently
assumes entities are already correctly identified and relationships already
mean something precise. Neither assumption holds at real scale: *"Microsoft"*
appearing in one document and *"MSFT"* in another are not obviously the same
node without work, and an edge labeled `acquired` means something different
from one labeled `invested_in` — conflating them corrupts every downstream
graph query. **Knowledge representation is the discipline of making a graph's
entities and relationships actually mean what a query assumes they mean.**

## 2. Semantic schemas — the vocabulary of the knowledge system

A semantic schema defines what the system believes the world contains.
Example entity types: `Organization, Person, Product, Department, Policy,
Contract, Customer, Project, Location, Event, Claim, Document`. Example
relationship types: `works_for, owns, manages, acquired, depends_on, governs,
located_in, created, supersedes, supports, contradicts`. This schema is not
decoration — it's the vocabulary every extraction, query, and validation step
in the system has to agree on, and disagreement about it (one pipeline stage
using `founded_by`, another using `founder_of` for the same relationship) is
a common, silent source of graph fragmentation.

## 3. Ontology vs. taxonomy — a distinction worth being precise about

A **taxonomy** primarily defines `is-a` relationships — pure classification:
```
Vehicle
 ├── Car
 ├── Truck
 └── Motorcycle
```
An **ontology** goes further, adding semantic relationships, cardinality, and
constraints on top of classification:
```
Organization
   │
   ├── Company
   ├── GovernmentAgency
   └── NonProfit

Company
   └── acquired → Company
```
`Taxonomy = classification`; `Ontology = classification + semantics +
relationships + constraints`. **Why this matters to RAG specifically**:
without an ontology, a compositional question like *"which organizations own
products that depend on vulnerable libraries?"* requires the system to infer
the entire reasoning chain from text every time. With an ontology defining
`Organization → owns → Product → depends_on → Library → vulnerable_to →
Vulnerability`, the reasoning path is explicit and traversable structurally —
**the graph can answer a question without every relationship in the chain
appearing together in any single document**, which is one of the biggest
advantages structured RAG has over pure text retrieval, and precisely the
capability Module 13's basic evidence graph gestured at without formalizing.

### Ontology-driven retrieval, worked
Query: *"Which organizations are affected by vulnerability CVE-X?"* Rather
than searching for text mentioning both the CVE and an organization together,
graph reasoning walks backward through the ontology's defined relationships:
```
CVE-X ← vulnerable_to ← Library ← depends_on ← Product ← owned_by ← Organization
```
Every arrow here is a relationship the ontology has explicitly typed and
constrained (§4) — the query doesn't need semantic guessing at each hop, it
needs correctly-typed graph traversal, which is a fundamentally more reliable
operation than repeated retrieval-and-inference.

## 4. Schema design — entities, relationships, and constraints

A production schema should answer: what entities exist, what relationships
exist, what properties exist, what constraints apply, what is temporal, what
is versioned, what requires provenance, what requires confidence. Concretely:
```
Entity {
    id, type, canonical_name, aliases, properties,
    valid_from, valid_until,     # Module 22's bitemporal fields, at the entity level
    source, confidence
}

Relationship {
    id, subject, predicate, object, properties,
    valid_from, valid_until, source, confidence
}
```
**Relationships should not be arbitrary strings** — `acquired` has different
semantics from `invested_in` and from `partnered_with`, and the ontology
should specify what each actually means, preventing semantic drift as
different extraction runs or different authors populate the graph over time.

### Cardinality, domain, and range as validation, not just documentation
**Cardinality** constrains how many of a relationship can hold at once:
`Employee → works_for → Organization` is typically many-employees-to-one-
organization at a given point in time; `Organization → has_CEO → Person` is
typically one-active-CEO-to-one-organization (though historical versions
produce many over time, per Module 22's `BitemporalStore`). **Domain and
range** constrain what types a relationship can connect:
`works_for: domain = Person, range = Organization` — if extraction produces
`Database → works_for → Invoice`, a graph validator should flag it as
suspicious immediately, rather than silently adding a nonsensical edge that
degrades every future traversal touching it. **These constraints turn schema
design into a form of active knowledge validation**, not passive
documentation — every extracted triple can be checked against domain/range
before being admitted, the same pre-admission discipline Module 24's
`GovernanceGate` applies to whole documents, now applied at the level of
individual graph edges.

```python
# FILE: src/ontology_validator.py
# STATUS: new file (Module 30)

from dataclasses import dataclass


@dataclass
class RelationshipSchema:
    predicate: str
    domain: str    # required entity type of the subject
    range: str      # required entity type of the object


class OntologyValidator:
    """Checks extracted triples against domain/range constraints BEFORE they
    become graph edges — the same pre-admission principle governance_gate.py
    (Module 24) applies to documents, applied here to individual edges."""

    def __init__(self, schemas: list[RelationshipSchema]):
        self._schemas = {s.predicate: s for s in schemas}

    def validate(self, subject_type: str, predicate: str, object_type: str) -> tuple[bool, str | None]:
        schema = self._schemas.get(predicate)
        if schema is None:
            return False, f"unknown predicate '{predicate}' — not defined in ontology"
        if subject_type != schema.domain:
            return False, f"'{predicate}' requires subject type '{schema.domain}', got '{subject_type}'"
        if object_type != schema.range:
            return False, f"'{predicate}' requires object type '{schema.range}', got '{object_type}'"
        return True, None
```

```python
# FILE: src/test_ontology_validator.py
# STATUS: new file (Module 30)

from ontology_validator import OntologyValidator, RelationshipSchema


def main():
    validator = OntologyValidator([
        RelationshipSchema("works_for", domain="Person", range="Organization"),
        RelationshipSchema("acquired", domain="Organization", range="Organization"),
    ])

    ok, _ = validator.validate("Person", "works_for", "Organization")
    assert ok is True

    ok, reason = validator.validate("Database", "works_for", "Invoice")
    assert ok is False
    assert "subject type" in reason

    ok, reason = validator.validate("Person", "acquired", "Organization")
    assert ok is False   # Person can't acquire an Organization under this ontology — only Organization can
    assert "subject type" in reason

    print("Ontology validator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_ontology_validator.py
```

## 5. Entity extraction, linking, and resolution — three distinct problems

These three terms get conflated often, and conflating them is a source of
real bugs.

**Entity extraction**: identifying that a span of text refers to *some*
entity — for *"Satya Nadella is the CEO of Microsoft,"* extracting
`Person: Satya Nadella`, `Organization: Microsoft`, and a `CEO_OF`
relationship. This is Module 13's `EntityExtractor`, unchanged.

**Entity linking**: given an extracted mention, deciding *which specific
canonical entity* it refers to among ambiguous candidates. *"Microsoft"*
alone is ambiguous between `Microsoft Corporation`, `Microsoft Research`,
`Microsoft Theater`, and `Microsoft Store` — context has to disambiguate.

**Entity resolution**: deciding whether *two different mentions* — possibly
using entirely different surface forms — refer to the same real-world
entity. `"Microsoft Corp.", "Microsoft Corporation", "MSFT", "Microsoft"`
should all resolve to the same canonical `ENTITY_123`, while `"Microsoft
Theater"` should resolve elsewhere entirely. **Extraction finds entities;
linking picks among known candidates; resolution decides what counts as "the
same" in the first place** — three genuinely different problems, usually
solved by three different stages of one pipeline.

## 6. The entity resolution pipeline, stage by stage

```
Mention → Normalization → Candidate Generation → Blocking
        → Contextual Matching → Global Consistency → Canonical Entity
```
Each stage exists to reduce the search space before the next, more expensive
stage runs — the same coarse-to-fine funnel principle Module 25 and Module 27
both already established, now applied to entity matching instead of document
retrieval.

**Normalization**: `"IBM Corp.", "IBM Corporation", "International Business
Machines"` need to become comparable representations via case folding,
punctuation normalization, abbreviation expansion, unicode normalization, and
token normalization. **Normalization alone is never enough** — it collapses
superficial variation but can't tell `"Microsoft"` (the company) from
`"Microsoft Theater"` (the venue).

**Candidate generation**: with potentially a billion known entities, a
mention cannot be compared against all of them. A candidate generator narrows
to 10-100 plausible candidates using exact lookup, prefix indexing, phonetic
matching, BM25, embeddings, known aliases, or domain metadata — this is
structurally identical to ANN's role in Module 27's retrieval funnel: cheap,
approximate, recall-oriented narrowing before expensive precise comparison.

**Blocking**: a classic scalability technique — instead of comparing every
mention against every other mention (`O(N²)`), group entities into blocks by
a coarse shared attribute (same country, same industry, similar name prefix,
same identifier prefix) and only compare within a block. This reduces
computational complexity dramatically at the cost of potentially missing a
match whose shared attributes happen to differ across the blocking key —
exactly the recall/cost tradeoff every technique in Module 27 also makes.

**Entity matching score**: a matching model combines name similarity, alias
similarity, embedding similarity, description similarity, location,
industry, identifier, relationships, source, and context:
`MatchScore(A, B) = f(name, context, metadata, graph_neighborhood, source)`.

### Graph context and collective entity resolution
This is the technique that makes entity resolution genuinely graph-aware
rather than purely string-matching: if *"Apple"* appears in a document
alongside `iPhone`, `iOS`, `Tim Cook`, and `NASDAQ`, the **surrounding graph
context** strongly suggests `Apple Inc.` rather than `Apple Records` — even
if the string "Apple" alone is fully ambiguous. Taking this further,
**collective entity resolution** resolves several ambiguous mentions in the
same document jointly rather than independently: if a document mentions
`Apple, Tim Cook, iPhone, Cupertino` together, correctly resolving any one of
these (say, recognizing `Tim Cook` unambiguously) provides strong evidence
for correctly resolving the others — the entities reinforce each other's
resolution, rather than each being disambiguated in isolation with no
knowledge of what else is in the same document.

### Resolution confidence, never treated as absolute
Entity linking should never be stored as a bare, unqualified fact — store
confidence and alternatives alongside the resolution:
```
Mention:     "Apple"
Resolved:    Apple Inc.
Confidence:  0.97
Alternative: Apple Records (0.02)
```
This lets downstream systems account for uncertainty rather than treating a
97%-confidence resolution identically to a 100%-confidence one — a query that
depends on this specific entity link being correct can weight or discount its
answer accordingly, the same confidence-calibration discipline Module 21 §14
applies to answer-level confidence, now applied at the level of individual
graph nodes.

## 7. Entity merge, split, and graph correction — the graph changes too

Entity resolution isn't a one-time decision. **Entity merge**: two entities
`ENTITY_A` and `ENTITY_B`, previously believed distinct, are later discovered
to be the same real-world entity and must be merged — every edge pointing to
either now needs to point to a single canonical node, and the merge itself
needs to be recorded as an event, not silently applied, so any answer
previously generated using the pre-merge graph state remains explicable
(directly Module 24's reproducibility discipline, now applied to graph
mutations). **Entity split** is the reverse and arguably harder case: an
entity previously treated as one node is discovered to actually represent
two distinct real-world entities that were incorrectly merged — every edge
has to be reassigned to the correct post-split node, which usually requires
re-examining the source evidence for each edge, not just the entity records
themselves.

**Provenance of graph mutations**: every merge, split, or correction should
be logged with who/what performed it, when, and why — `graph_correction_log`
entries structurally identical to Module 24's `LifecycleEvent` audit
records, just scoped to graph structure instead of document lifecycle. A
graph that can silently merge or split entities with no mutation history is
not meaningfully more auditable than a graph with no structure at all.

## 8. Model-generated knowledge, and explicit vs. inferred relationships

Not every edge in a mature knowledge graph comes directly from extracted
text. **Explicit relationships** are directly stated (*"Microsoft acquired
Activision"* → an explicit `acquired` edge). **Inferred relationships** are
derived — via rule-based inference (*"if A acquired B, and B owns C, then A
indirectly controls C"*) or via LLM-assisted graph reasoning, where a model
proposes a plausible relationship the text never states outright. **Inferred
edges must be tagged as inferred, distinctly from explicit ones** — treating
a model's inference with the same confidence as a directly-extracted fact is
exactly the epistemic-status collapse Module 28 §8 warned against for
agentic reasoning, now recurring at the graph-construction layer: an inferred
`controls` edge should carry a confidence and a derivation trail (which
rule, or which model call, produced it), never masquerade as an extracted
fact.

## 9. Graph neural networks — a different computational approach to graph reasoning

Everything above concerns *constructing* a correct, well-typed graph. This
section concerns *reasoning over* it computationally, beyond the symbolic BFS
traversal Module 13 used.

### Why ordinary text embeddings are insufficient for graph structure
A text embedding of *"Apple acquired Beats"* captures the sentence's meaning,
but not the graph's structural context — how many other companies Apple has
acquired, what industry cluster Beats sits in, how central either node is to
the broader graph. **Structural similarity** — two nodes being "close" in
graph topology even if their text descriptions are dissimilar — is a genuinely
different signal from text embedding similarity, and a system relying purely
on Module 2's text embeddings for graph-shaped questions is leaving this
signal on the table entirely.

### Knowledge graph embeddings and their limits
A simple approach (TransE): learn vector representations such that
`vector(A) + vector(relationship) ≈ vector(B)` — e.g.
`vector(Apple) + vector(acquired) ≈ vector(Beats)`. Elegant, but limited:
real enterprise relationships are often far more complex than a single
translation vector can capture, and **one embedding space is not enough**
when relationship types matter as much as entity identity — `Alice manages
Bob` and `Alice knows Bob` involve the same two entities but mean
substantially different things, so the model has to represent `manages`,
`knows`, `reports_to`, and `collaborates_with` as genuinely distinct
relationship representations, not variations on one generic "connected to"
signal.

### Graph Neural Networks — learning from neighborhoods, not isolated triples
GNNs take a structurally different approach: instead of learning from
isolated `(A, relation, B)` triples independently, they learn a node's
representation from its **neighborhood**:
```
Node → Neighbors → Aggregate neighbor information → Update representation
```
**One-hop message passing**: for node `C` connected to `B, A, D, E`, a GNN
layer aggregates information from all of `C`'s direct neighbors to produce an
updated representation of `C`. **Two-hop message passing**: stacking a
second layer lets `C`'s representation indirectly incorporate information
from neighbors-of-neighbors — nodes two hops away — directly useful for
multi-hop reasoning, the same capability Module 12's `IterativeRetriever`
achieves through explicit sequential retrieval, now achieved through a single
learned aggregation instead of an explicit multi-step search loop. The
general message-passing update:
```
h_v^(k+1) = UPDATE(h_v^k, AGGREGATE({h_u^k : u ∈ N(v)}))
```
where `h_v` is node `v`'s representation, `N(v)` its neighbors, and `k` the
layer index — the model learns *how* neighborhood information should
influence each node, rather than that relationship being hand-specified.

### Architecture variants, and why they matter for enterprise graphs
**Graph Convolutional Networks (GCN)** aggregate and normalize contributions
from connected nodes — a solid baseline. **GraphSAGE**'s key advantage is
learning an aggregation function that *generalizes to previously unseen
nodes* — critical for a dynamic enterprise graph where new entities (a newly
onboarded customer, a newly signed contract) appear constantly: rather than
retraining the whole model for every new node, GraphSAGE samples the new
node's neighborhood and applies the already-learned aggregator to generate
its embedding immediately. **Graph Attention Networks (GAT)** address the
fact that not all neighbors matter equally — for a `Customer` node connected
via `owns → Product`, `located_in → City`, `follows → News`, and
`mentioned_in → Document`, a GAT learns per-edge attention weights so the
relationships that actually matter for a given task contribute more strongly
than incidental ones, rather than treating every neighbor as equally
informative.

**Relationship-aware (Relational) GNNs** and **heterogeneous graphs**: an
enterprise knowledge graph is rarely homogeneous — it mixes `Person, Company,
Product, Document, Policy, Event, Claim, Model, Tool` node types connected by
semantically distinct edge types (`owns, works_for, depends_on, manages,
located_in, contradicts, supports`). A model that treats every edge type
identically loses exactly the semantic distinction §4 spent an entire section
establishing at the ontology level — relational GNNs make message passing
depend on relationship type, so a `contradicts` edge and a `supports` edge
influence a node's representation differently, matching the ontology's own
distinction rather than flattening it away.

## 10. Link prediction and knowledge graph completion

**Link prediction** asks: given the current graph, what relationship is
likely to exist between two nodes that aren't yet explicitly connected? This
is framed as a scoring function — for candidate triple `(A, relation, B)`,
produce a plausibility score using the entity and relationship embeddings
learned above, trained on positive examples (known true triples) against
negative examples (corrupted triples, e.g. swapping the object for a random
other entity). **Open-world link prediction** acknowledges that a missing
edge doesn't necessarily mean "false" — it may simply mean "not yet
extracted," which is the standard assumption for real knowledge graphs
(as opposed to a closed-world assumption where anything not stated is treated
as false). **Knowledge graph completion** applies link prediction at scale to
proactively suggest likely-missing edges for human or automated review —
directly useful for surfacing candidate relationships the extraction pipeline
missed, which then flow through the same inferred-edge-tagging discipline
§8 established, never silently promoted to explicit fact status without
verification.

## 11. What this module adds on top of Module 13

Module 13 built a working graph RAG pipeline: extract triples, build a graph,
do bounded BFS, aggregate evidence. This module doesn't replace any of that —
it makes the graph *trustworthy at scale* (ontology validation, entity
resolution, mutation provenance) and adds a genuinely different reasoning
mode on top of it (GNN-based structural learning, link prediction) that
symbolic traversal alone can't provide: **finding a path Module 13's
`GraphTargetRetriever` could follow requires that path to already exist as
explicit edges; a GNN can surface a plausible but never-explicitly-stated
connection, which is a different and complementary capability** — as long as
it's clearly tagged as inferred, scored with confidence, and never confused
with an explicitly extracted fact.
