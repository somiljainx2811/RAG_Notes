# Deep Module 9 — Advanced Retrieval Patterns

## 1. Where we start, and the problem that remains

We now have a sophisticated query pipeline: `User Query → Query Transformation →
Dense + Sparse Retrieval → Fusion → Reranking → Context Compression → LLM`. But we
still have a fundamental problem: **a chunk can be individually relevant while being
insufficient to answer the question.**

Example: *"What happens to employees hired before 2020 after the 2025 policy
change?"* The retriever may find the exact paragraph describing the 2025 change — but
the answer may require `2025 policy + 2020 eligibility rule + employee classification
+ exception clause` together. No single chunk contains everything. So this module
changes our objective: **we are no longer just retrieving relevant chunks. We are
retrieving enough connected evidence to answer the question correctly.**

## 2. The chunk-level retrieval problem, worked through in full

Imagine a document:
```
Employee Benefits Policy
│
├── Section 1: Eligibility
├── Section 2: Vacation
├── Section 3: Parental Leave
├── Section 4: Exceptions
├── Section 5: Employees hired before 2020
└── Section 6: Policy transition
```
During ingestion, we split it: `Chunk 1 → Eligibility`, `Chunk 2 → Vacation`,
`Chunk 3 → Parental Leave`, `Chunk 4 → Exceptions`, `Chunk 5 → Pre-2020 employees`,
`Chunk 6 → Transition rules`. Now a user asks: *"Does the 2025 parental leave change
apply to employees hired before 2020?"* The relevant evidence may be `Chunk 3 + Chunk
5 + Chunk 6` together. Retrieving only Chunk 3 isn't enough. This creates the
distinction: **Relevance ≠ Sufficiency** — a document can be relevant without
containing enough information to actually answer the question.

## 3. Relevance vs evidence sufficiency — one of the most important concepts in advanced RAG

Query: *"Does policy X apply to employees hired before 2020?"* Retrieved: `D1: "Policy
X changes parental leave from 12 to 16 weeks."` D1 is **Relevant = YES, Sufficient =
NO** — because we still don't know whether pre-2020 employees are included. We need
`D2: "Employees hired before January 2020 remain under the previous parental leave
policy."` Now `D1 + D2` together provides sufficient evidence. Therefore advanced
retrieval asks a genuinely different question than basic retrieval: **what collection
of evidence is sufficient to answer the question** — not just "what's the single most
similar chunk?"

## 4. Parent-child retrieval

Instead of treating chunks as isolated objects, maintain their relationship to the
larger document:
```
Parent Document
│
├── Child Chunk 1
├── Child Chunk 2
├── Child Chunk 3
├── Child Chunk 4
└── Child Chunk 5
```
We embed the children (for precise matching) but retain the parent relationship (for
context).

**Why this works.** Parent: `Employee Benefits Policy — 20 pages`. Children: `Chunk A
— Parental leave eligibility`, `Chunk B — Parental leave duration`, `Chunk C —
Exceptions`, `Chunk D — Transitional rules`. The child chunk gives precise retrieval;
the parent gives context: `Query → Search child chunks → Find Chunk B → Retrieve
parent/neighboring chunks → Expanded context`. This combines precision + context —
recall Module 5's introduction of this pattern; here we build the full production data
model.

## 5. Small-to-big retrieval

Another name for this general strategy: retrieve a small piece first, then expand to
larger context.
```
Query → Small chunk retrieval → Relevant child → Parent/surrounding context →
Reranking → LLM
```
This is often better than embedding huge documents directly.

## 6. Why not just use large chunks everywhere?

You might ask: why not make every chunk huge, avoiding the parent-child complexity
entirely? Because large chunks create several distinct problems, each worth naming:

**Problem 1 — Embedding dilution.** A 3,000-token chunk may contain 10 unrelated
concepts; the embedding becomes a mixture (recall Module 2's pooling discussion —
averaging many unrelated token representations produces a blurry, compromise vector).

**Problem 2 — Retrieval precision.** A large chunk can be semantically similar
overall but only contain a small relevant section — the match is real but imprecise.

**Problem 3 — Reranking cost.** Longer input means cross-encoder computation
increases (Deep Module 7's cross-encoder processes the full joint query+document
sequence — longer documents cost more per candidate scored).

**Problem 4 — LLM context waste.** You send 2,000 irrelevant tokens alongside 100
useful tokens, burning context budget you'll need later (Module 10's territory).

Small-to-big retrieval solves much of this by decoupling the *retrieval* granularity
from the *generation* granularity.

## 7. A practical parent-child data model

During ingestion:
```python
document = {
    "id": "doc_123",
    "title": "Employee Benefits Policy",
    "children": [
        {"id": "chunk_1", "text": "...", "parent_id": "doc_123"},
        {"id": "chunk_2", "text": "...", "parent_id": "doc_123"},
    ],
}
```
The vector index stores `chunk_id`, `embedding`, `parent_id`, `metadata`. When
retrieval finds `chunk_2`, we can look up `parent_id = doc_123` and reconstruct
additional context around it.

## 8. Sentence-window retrieval

Instead of storing a whole chunk as the retrieval unit, retrieve a specific
**sentence**, then include surrounding sentences. Suppose Sentence 42 says
*"Employees hired before January 2020 are exempt."* The retriever finds Sentence 42,
but we return Sentences 38 through 45 — a window around it. Architecture:
```
Document → Sentences → Embedding per sentence → Retrieve relevant sentence →
Expand window → Context
```

**Why sentence windows help.** Consider Sentence 42: *"However, this does not apply to
employees hired before 2020."* Without context, "this" is genuinely ambiguous —
*what* doesn't apply? Nearby sentences say: Sentence 40, *"The 2025 policy increases
parental leave"*; Sentence 41, *"The new rule applies to all employees"*; Sentence 42,
*"However, this does not apply to employees hired before 2020."* Now the LLM can
understand what "this" refers to — a major improvement over isolated sentence
retrieval, which is precise but loses exactly the kind of pronoun/reference resolution
that makes prose coherent.

## 9. Contextual retrieval

A chunk often loses important information when separated from its document. Original:
*"Employees are exempt from this requirement."* — what employees? for what
requirement? which policy? where? A contextual retrieval system enriches the chunk
with `Document: Employee Benefits Policy`, `Section: Parental Leave`, `Context: This
section describes the parental leave eligibility requirements for employees hired
before January 2020` prepended before the actual chunk text. The embedding now has far
more context to work with (this directly builds on Module 5's contextual chunking
discussion — here it's formalized as its own retrieval-time technique).

## 10. Retrieval text vs display text — an important architectural distinction

The contextualized text used for *retrieval* doesn't have to be the exact text shown
to the LLM. We can maintain `retrieval_text` and `display_text` separately:
```python
chunk = {
    "retrieval_text": """
    Document: Employee Benefits Policy
    Section: Parental Leave
    This section covers eligibility...
    Employees hired before 2020...
    """,
    "display_text": """
    Employees hired before 2020 are exempt.
    """,
}
```
This gives you better retrieval (the enriched text matches queries more precisely)
plus cleaner context (the LLM sees the actual clean fact, not a bulky repeated header
on every single retrieved chunk — echoing Module 5's warning about over-contextualizing).

## 11. Metadata filtering

Suppose 10 million documents with metadata: `tenant_id`, `department`, `country`,
`year`, `document_type`, `language`, `security_level`, `product`, `version`. A query
*"What was the German pricing policy in 2024?"* can be transformed into `Semantic:
"pricing policy"` plus `Filters: country = Germany, year = 2024`. This is much better
than relying entirely on embeddings to somehow encode both the semantic content and
the exact structured constraints.

**Semantic search vs structured filtering — two genuinely different questions.**
Semantic retrieval asks *"which documents mean something similar?"* Metadata filtering
asks *"which documents satisfy these exact constraints?"* Together — semantic
similarity + structured constraints — can be extremely powerful, each handling the
part it's actually good at.

## 12. Filtering before vs after retrieval, and the security exception

We can filter **before** retrieval (`Query → Metadata filter → Vector search`) — this
is generally efficient, and *critical* for authorization. Or **after** retrieval
(`Query → Vector search → Metadata filter`) — useful when the metadata constraint is
uncertain or soft. **But there's a critical distinction: security/authorization
filters should be enforced before results can enter the candidate set. You should
never retrieve unauthorized documents and hope the reranker removes them** — this
directly reinforces the security principle from Modules 4 and 7: authorization is a
gate on the candidate set, not a hopeful downstream cleanup step.

## 13. Metadata-aware ranking — soft signals, not just hard filters

Metadata doesn't always have to be a hard filter — it can also be a **ranking
feature**. Suppose `D1: semantic score = 0.88, year = 2020` and `D2: semantic score =
0.85, year = 2025`. If the user asks for "current policy," we might boost D2 despite
its slightly lower semantic score:
```
final_score = semantic_score + metadata_boost + freshness_boost
```
This makes it a genuine ranking *system*, not pure vector similarity — echoing Module
4's hard-filter-vs-soft-signal distinction, now applied at the ranking-score level
rather than as a binary include/exclude decision.

## 14. Freshness and temporal retrieval

Suppose you have policies from 2021 through 2026. A query *"What is the current
policy?"* should **not** necessarily retrieve the semantically closest old document —
you need `semantic relevance + document validity + version + effective date` together.

**A document can be relevant but historically wrong.** Suppose `Policy A: Effective
2022–2024`, `Policy B: Effective 2025–present`. Query *"What is the current parental
leave policy?"* wants B. But query *"What was the parental leave policy in 2023?"*
wants A. **Retrieval must sometimes understand time as part of relevance itself**, not
as an afterthought filter applied to an otherwise time-blind ranking.

**Temporal metadata**, useful fields: `created_at`, `updated_at`, `effective_from`,
`effective_until`, `version`, `supersedes`, `status`. Example:
```json
{
  "document_id": "policy_2025",
  "version": "5.0",
  "effective_from": "2025-01-01",
  "effective_until": null,
  "status": "active"
}
```
Now the retriever can reason about document validity explicitly, rather than treating
every version of a policy as equally "current."

## 15. Version-aware retrieval

Imagine `Document v1, v2, v3, v4`. If a user asks *"What changed between v3 and v4?"*,
retrieving only v4 is insufficient — you need `v3 + v4` together to compare them. This
is another concrete example of evidence sufficiency (§3): the *comparison itself* is
the answer, and a comparison inherently needs both operands present, not just the
"most relevant" single document.

## 16. Multi-hop retrieval — returning to the earlier problem in more depth

Suppose *"Which product uses the encryption algorithm mentioned in the security
report?"* This may need: Hop 1, find the security report. Hop 2, identify the
encryption algorithm it mentions. Hop 3, find products using that algorithm. Then
answer. **Each hop generates new information that helps construct the next query** —
this is the defining characteristic of multi-hop retrieval, and it's what
distinguishes it fundamentally from simply retrieving more candidates in one pass.

## 17. Iterative retrieval, and how it differs from multi-query

```
Initial Query → Retrieve → Extract entities/facts → Generate next query →
Retrieve → Extract more facts → Repeat → Synthesize
```
This differs from multi-query retrieval in a specific, important way. **Multi-query:**
`Q → Q1, Q2, Q3` — all variants generated *up front*, independently, from the original
query alone. **Iterative retrieval:** `Q → Evidence 1 → Q2 (based on Evidence 1) →
Evidence 2 → Q3 (based on Evidence 2)` — **the second query depends on the first
retrieval result**, which the multi-query variants never do. This is the conceptual
seed of Module 12's full iterative multi-hop retriever.

## 18. Evidence chaining

Consider: *"Who owns company X's subsidiary Y?"* Retrieval finds `D1: "Company X
acquired Y."` Extract: `X owns Y`. Now query *"Who owns company X?"* — retrieve `D2:
"Company Z acquired X."` Then chain: `Z → X → Y`. We've constructed an **evidence
chain** — a sequence of facts linked by the entities they share, where each hop's
retrieval was informed by what the previous hop discovered.

## 19. Evidence graphs and knowledge graphs — a first look

We can represent an evidence chain as a small graph:
```
Z
│
│ owns
▼
X
│
│ owns
▼
Y
```
This leads naturally to **graph-based retrieval**. A **knowledge graph** represents
entities and relationships explicitly — instead of only storing text embeddings, store
`(subject, relation, object)` triples: `(Tesla, CEO, Elon Musk)`, `(Tesla, founded,
2003)`. Module 13 builds the full production version of this.

**Vector RAG vs Graph RAG.** Vector RAG is good for semantic similarity, unstructured
text, natural-language descriptions. Graph retrieval is good for relationships,
entities, multi-hop reasoning, structured facts. **They can be combined:**
```
                         Query
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
       Vector Retrieval             Graph Retrieval
             │                           │
             ▼                           ▼
      Semantic Evidence            Relationship Evidence
             │                           │
             └─────────────┬─────────────┘
                           ▼
                         Fusion
                           │
                           ▼
                       Reranking
                           │
                           ▼
                           LLM
```
This is especially useful for complex enterprise knowledge bases where relationships
between entities matter as much as the raw text content.

## 20. Entity-centric retrieval

Suppose query: *"What products are affected by Apple's acquisition of X?"* We can
extract `Entity 1 = Apple`, `Entity 2 = X`, `Relation = acquisition`, then search
*around those entities* specifically rather than treating the whole question as one
undifferentiated semantic blob. This can outperform pure embedding search for
relationship-heavy questions, where the entities and their connections carry most of
the meaning.

## 21. Document-level vs chunk-level retrieval

`Chunk-level: Query → Chunk`. `Document-level: Query → Document → Relevant chunks`.
Sometimes the *document itself* is the correct retrieval unit — for example, a legal
contract may contain definitions, clauses, exceptions, appendices, and **retrieving
one isolated chunk can destroy the meaning of a contractual reference** (a clause that
says "as defined in Section 2" is meaningless without Section 2 also being present).
This is a real architectural decision, not just a chunk-size tuning question.

## 22. Hierarchical retrieval

We can create multiple retrieval levels: `Corpus → Document → Section → Subsection →
Chunk → Sentence`. Retrieval can operate hierarchically: `Query → Relevant documents →
Relevant sections → Relevant chunks → Relevant sentences`.

**Worked example.** Suppose 10,000 documents. First retrieve the top 20 documents,
then the top 5 sections per document, then the top 3 chunks per section, then the top
10 sentences. This creates progressively more precise retrieval:
```
1,000,000 chunks → 20,000 sections → 2,000 documents → 100 sections →
30 chunks → 10 sentences
```
This can improve efficiency, context coherence, and retrieval precision — but it
introduces real pipeline complexity, and (per §46 below) more stages means more places
for things to go wrong and more latency to budget for.

## 23. Context assembly — a preview connecting forward to Module 10

Once retrieval is finished, another challenge begins: **how do we arrange the
retrieved evidence before sending it to the LLM?** Given `Chunk A, B, C, D, E`, we
shouldn't necessarily concatenate them randomly — we may want to preserve document
structure (`Document A: Section 1, Section 2`, then `Document B: Section 4`) rather
than an arbitrary jumble.

## 24. Context packing as an optimization problem

Imagine an LLM context budget of 8,000 tokens. Retrieved evidence: `Chunk A = 2,000,
B = 1,500, C = 1,200, D = 1,100, E = 900, F = 800` — total 7,500, fits fine. But adding
`Chunk G = 1,000` exceeds the budget. We need a **context packing strategy**:
```
maximize Σ relevance_i
subject to Σ tokens_i ≤ budget
```
But there's another constraint: **redundancy** — two chunks may contain nearly
identical information, so the true objective becomes:
```
maximize: relevance + coverage + diversity
subject to: token budget
```

## 25. MMR, and evidence coverage, worked through concretely

**MMR (recap, now with a worked selection example).** Suppose `D1 = highly relevant`,
`D2 = almost identical to D1`, `D3 = slightly less relevant but provides new
information`. MMR may choose `D1, D3` rather than `D1, D2` — even though D2 has a
higher raw relevance score than D3, D2 adds almost nothing beyond what D1 already
provides.

**Why diversity matters, worked example.** Suppose top results are `D1: definition,
D2: same definition, D3: same definition, D4: exception, D5: example`. Pure similarity
ranking might produce `D1, D2, D3, D4, D5` in order — but with only 3 context slots
available, naive top-K selection gives you `D1, D2, D3` (three near-identical
definitions, wasted budget). A diversity-aware selector chooses `D1, D4, D5` instead —
`definition + exception + example`, much better evidence coverage for the same token
budget.

**Evidence coverage, formalized.** Suppose the question requires `A = eligibility,
B = date, C = exception, D = benefit amount`. Candidate chunks cover: `D1 → A,B`,
`D2 → A`, `D3 → C`, `D4 → D`. Selecting `D1 + D2` covers only `{A, B}`. Selecting
`D1 + D3 + D4` covers `{A, B, C, D}` — the full set. **The second selection is much
better even if D2 has a slightly higher similarity score** — pure relevance-ranking
selection can miss this because it never explicitly reasons about *coverage* of the
question's distinct facets, only about each candidate's individual score.

## 26. Retrieval diversity — measured across multiple axes

Diversity can be measured across documents, sections, sources, authors, dates,
entities, topics. If all top results come from one document repeated five times, you
may want additional sources. **But diversity shouldn't become "choose unrelated
documents"** — the objective is relevance + *complementary* evidence, not relevance
traded away entirely for variety's sake.

**Redundancy elimination pipeline:**
```
Retrieved documents → Similarity clustering → Remove near-duplicates →
MMR/diversity selection → Final context
```

## 27. Lost-in-the-Middle

Suppose you give the LLM `Document 1` through `Document 10` in the context. **The
model may not use information in the middle as effectively as information near the
beginning or end** — this phenomenon is often called "Lost in the Middle." Therefore
context *ordering* matters, not just context *selection*.

**Context ordering strategies.** A naive strategy sorts purely by relevance:
`D1, D2, D3, ..., D8`. A more deliberate strategy places highly relevant evidence at
both the beginning *and* the end:
```
high relevance
      ↓
supporting evidence
      ↓
additional evidence
      ↓
high relevance
```
**The exact optimal ordering depends on the model and workload — benchmark rather than
assume**, and re-check after any model upgrade (this echoes Module 3's warning about
p99 latency: don't trust a general claim about model behavior without measuring it on
your own actual system).

## 28. The full context assembly architecture

```
Retrieved Candidates
        │
        ▼
   Deduplication
        │
        ▼
   Diversity Selection
        │
        ▼
 Evidence Coverage
        │
        ▼
   Context Packing
        │
        ▼
  Context Ordering
        │
        ▼
      LLM
```
This is exactly what Module 10 builds out into full, runnable code.

## 29. The complete advanced retrieval architecture

```
                              USER
                                │
                                ▼
                              QUERY
                                │
                                ▼
                    Identity / Authorization
                                │
                                ▼
                      Intent + Complexity
                                │
                                ▼
                     Query Transformation
                                │
                 ┌──────────────┼──────────────┐
                 ▼              ▼              ▼
              Rewrite       Multi-Query    Decompose
                 │              │              │
                 └──────────────┼──────────────┘
                                ▼
                     Metadata / Time Filters
                                │
                                ▼
                    Dense + Sparse Retrieval
                                │
                                ▼
                             Fusion
                                │
                                ▼
                        Candidate Retrieval
                                │
                                ▼
                           Reranking
                                │
                                ▼
                       Parent/Neighbor Expansion
                                │
                                ▼
                        Multi-Hop Retrieval
                                │
                                ▼
                         Evidence Assembly
                                │
                     ┌──────────┼──────────┐
                     ▼          ▼          ▼
                  Dedup       MMR       Coverage
                     │          │          │
                     └──────────┼──────────┘
                                ▼
                         Context Packing
                                │
                                ▼
                         Context Ordering
                                │
                                ▼
                               LLM
                                │
                                ▼
                         Verification
                                │
                                ▼
                             Answer
```

## 30. What if we add everything?

An important architectural question: what if we use query rewriting + multi-query +
HyDE + decomposition + dense + sparse + graph + reranking + parent expansion + MMR +
compression + LLM reasoning, all at once? **Would the system automatically become
better? No.** It may become more expensive, slower, harder to debug, more fragile, and
more difficult to evaluate. **This is one of the most important lessons in ML
systems: complexity is not the same thing as quality.**

## 31. Architecture should be evidence-driven

Start with a baseline. Measure. Then add reranking. Measure. Then hybrid retrieval.
Measure. Then parent-child. Measure. Then multi-query. Measure. Build an experiment
matrix:

| Architecture | Recall | NDCG | Answer Accuracy | p95 | Cost |
|---|---|---|---|---|---|
| Dense | 88% | .61 | 72% | 150ms | Low |
| Dense + reranker | 88% | .79 | 80% | 280ms | Medium |
| Hybrid + reranker | 94% | .84 | 85% | 330ms | Medium |
| Hybrid + parent | 95% | .87 | 89% | 370ms | Medium |
| + Multi-query | 97% | .89 | 91% | 650ms | High |

Now you can make an actual engineering decision, weighing the real quality gain at
each step against its real cost — instead of adding techniques because they sound
sophisticated.

## 32. A deeper mental model — four problems, not one

Think of retrieval as solving four genuinely different problems, not "RAG = vector
search":
```
1. FIND     → Candidate generation
2. CHOOSE   → Reranking
3. CONNECT  → Evidence linking
4. PACK     → Context construction
```

**The four layers, with their techniques:**

**Layer 1 — Candidate Generation.** Goal: don't miss relevant information. Techniques:
dense, sparse, hybrid, multi-query, metadata.

**Layer 2 — Ranking.** Goal: put the best evidence first. Techniques: cross-encoder,
LLM reranker, learning-to-rank, freshness, authority.

**Layer 3 — Evidence Construction.** Goal: connect enough information to answer.
Techniques: parent-child, neighbor expansion, multi-hop, graph retrieval, temporal
retrieval.

**Layer 4 — Context Optimization.** Goal: fit the best evidence into the LLM context.
Techniques: compression, MMR, deduplication, coverage, packing, ordering.

## 33. One very important production principle

**Never optimize only retrieval accuracy.** You need to optimize retrieval quality +
answer quality + latency + cost + security + reliability together. A retrieval
improvement that never improves *final answer quality* may not be worth deploying at
all — this echoes Module 5's distinction between retrieval metrics and end-to-end
answer metrics, now scaled up to the whole architecture.

## 34. The RAG architecture, fully evolved

```
                         USER QUERY
                              │
                              ▼
                    Authorization / Identity
                              │
                              ▼
                     Intent / Complexity
                              │
                              ▼
                    Query Transformation
                              │
                              ▼
                   Dense + Sparse Retrieval
                              │
                              ▼
                            Fusion
                              │
                              ▼
                          Reranking
                              │
                              ▼
                   Parent / Neighbor Expansion
                              │
                              ▼
                     Multi-Hop / Graph
                              │
                              ▼
                       Evidence Assembly
                              │
                    ┌─────────┼─────────┐
                    ▼         ▼         ▼
                  MMR       Dedup     Coverage
                    │         │         │
                    └─────────┼─────────┘
                              ▼
                       Context Packing
                              │
                              ▼
                       Context Ordering
                              │
                              ▼
                              LLM
                              │
                              ▼
                         Verification
                              │
                              ▼
                            Answer
```
This is a major milestone — we've now traced the entire path from "RAG = vector
search" all the way to a serious enterprise retrieval architecture.

---

## Practical Lab 9 — Query Decomposition & Two-Level Evidence Aggregation
**MODEL:** `qwen2.5:7b` primary, `llama3.2:3b` for plumbing

This lab builds the piece that sits between Module 8's query transformer and full
multi-hop retrieval (Module 12): given a compound question, split it into
sub-questions, retrieve and rerank evidence *per sub-question* (local ranking), then
merge everything into one budgeted, deduplicated evidence set (global aggregation) —
directly implementing §3's "evidence sufficiency" concept and §25's coverage
optimization, instead of just concatenating everything.

### 9.1 — `src/config.py` (edits the file — two new constants)

```python
# FILE: src/config.py
# STATUS: edits the file — add these two lines to the RETRIEVAL section
```
```python
MAX_SUBQUERIES = 3          # hard ceiling — never let decomposition run away
GLOBAL_EVIDENCE_TOP_K = 6   # final evidence budget after aggregating across all subqueries
```
**Why cap `MAX_SUBQUERIES` in config instead of trusting the model to decompose
"reasonably"?** Because an LLM asked to "split this into sub-questions" has no
built-in sense of *your* resource budget — without a hard ceiling enforced in code,
a single ambiguous compound question could decompose into 8 or 10 sub-queries, each
triggering its own retrieval + rerank pass, silently multiplying your latency and
cost by that same factor. This is the same "hard limits enforced in code, never left
to the model's judgment" discipline Deep Module 12 uses for `MAX_HOPS`.

### 9.2 — `src/query_decomposer.py` (new file)

```python
# FILE: src/query_decomposer.py
# STATUS: new file
```
```python
import json
from ollama import chat
from config import MAX_SUBQUERIES

class QueryDecomposer:
    def __init__(self, model="qwen2.5:7b"):
        self.model = model

    def decompose(self, query):
        prompt = self._build_prompt(query)
        response = chat(model=self.model, options={"num_predict": 200, "temperature": 0.0},
                         messages=[{"role": "user", "content": prompt}])
        return self._parse_response(response["message"]["content"], query)

    def _build_prompt(self, query):
        return f"""You are a query decomposition component for a local RAG system.

Determine whether the user's search query contains multiple distinct information needs.

If it is simple, return exactly one query.

If it contains multiple distinct information needs, split it into at most
{MAX_SUBQUERIES} self-contained search queries.

Rules:
- Preserve the original intent.
- Do not answer the questions.
- Do not invent facts.
- Keep each query concise.
- Each query must be understandable on its own.
- Do not create multiple queries merely by rephrasing the same information need.
- Return JSON only.

Format:
{{"queries":["query 1","query 2"]}}

Search query:
{query}""".strip()

    def _parse_response(self, response, original_query):
        try:
            data = json.loads(response)
            queries = data.get("queries")
            if isinstance(queries, list):
                cleaned = []
                for q in queries:
                    if not isinstance(q, str):
                        continue
                    q = q.strip()
                    if q and q not in cleaned:
                        cleaned.append(q)
                    if len(cleaned) >= MAX_SUBQUERIES:
                        break
                if cleaned:
                    return cleaned
        except json.JSONDecodeError:
            pass
        return [original_query]    # decomposition failure -> treat as a single simple query
```
**The fallback is important, worth restating from Module 8's pattern:** `decomposition
failure → [original_query]` — a single-item list containing exactly what you started
with. This means a malformed decomposition can *never* destroy the retrieval
pipeline; worst case, the question just doesn't get split, and everything downstream
(retrieval, aggregation) still runs correctly on that one query. Notice this is
structurally identical to `QueryTransformer`'s safety net from Module 8 — same shape,
same reasoning, applied to a different failure point.

**Do NOT split every question, only genuinely compound ones — test this explicitly:**
```python
decomposer = QueryDecomposer(model="llama3.2:3b")
print(decomposer.decompose("What is our vacation policy?"))
# Expect: ["What is our vacation policy?"] -- one item, unchanged
print(decomposer.decompose("What is our vacation policy and how does it differ for contractors?"))
# Expect: two distinct, self-contained sub-questions
```

### 9.3 — `src/evidence_aggregator.py` (new file — the two-level evidence architecture)

```python
# FILE: src/evidence_aggregator.py
# STATUS: new file. Reuses reranker.py from Module 7 rather than re-implementing
# ranking logic — the aggregator's job is ORGANIZING evidence across sub-queries,
# not re-deriving relevance scores.
```
```python
from reranker import Reranker
from config import FINAL_TOP_K, GLOBAL_EVIDENCE_TOP_K

class EvidenceAggregator:
    def __init__(self):
        self.reranker = Reranker()

    def rank_query_evidence(self, query, candidates):
        """LOCAL ranking: for ONE sub-query, rerank its own candidates."""
        if not candidates:
            return []
        documents = [item["document"] for item in candidates]
        reranked = self.reranker.rerank(query, documents, top_k=FINAL_TOP_K)

        results = []
        for document, score in reranked:
            original = next(item for item in candidates if item["document"] == document)
            results.append({
                "query": query,
                "document": document,
                "metadata": original["metadata"],
                "retrieval_score": original.get("score"),
                "rerank_score": float(score),
            })
        return results

    def aggregate(self, query_results: dict):
        """GLOBAL aggregation: merge every sub-query's local evidence into one
        deduplicated, budgeted final set."""
        all_evidence = []
        for query, results in query_results.items():
            for result in results:
                item = dict(result)
                item["query"] = query
                all_evidence.append(item)

        all_evidence.sort(key=lambda item: item["rerank_score"], reverse=True)

        selected, seen_documents = [], set()
        for evidence in all_evidence:
            document = evidence["document"]
            if document in seen_documents:
                continue                          # cross-subquery deduplication
            selected.append(evidence)
            seen_documents.add(document)
            if len(selected) >= GLOBAL_EVIDENCE_TOP_K:
                break
        return selected
```
**Why two levels of ranking instead of one flat rerank over everything?** Trace the
shape explicitly:
```
LOCAL (per sub-query)              GLOBAL (across all sub-queries)
Q1 -> candidates -> rerank -> best Q1 evidence  ┐
Q2 -> candidates -> rerank -> best Q2 evidence  ├──> aggregate -> global evidence budget
Q3 -> candidates -> rerank -> best Q3 evidence  ┘
```
If you instead pooled every sub-query's raw candidates and reranked *once* globally,
a sub-query whose evidence is individually strong but slightly less strong than
another sub-query's evidence could get crowded out entirely — you'd risk answering
two of three sub-questions well and silently dropping the third. Local ranking
guarantees every sub-question gets a fair chance to contribute its own best evidence
*before* the global budget cut happens; only then does cross-subquery deduplication
and prioritization kick in.

**Evidence provenance, worth inspecting concretely.** Every evidence item now carries
`{"query": ..., "document": ..., "metadata": ..., "retrieval_score": ...,
"rerank_score": ...}` — meaning you can always answer *"why is this chunk in the
final context?"* with a real, structured reason: `"Chunk about embeddings" — retrieved
because "Why are embeddings useful for retrieval?" — retrieval_score=0.031,
rerank_score=6.42`. You haven't built a formal provenance database yet (that's Module
24), but the pipeline already carries provenance in memory — worth noticing this is
the very first appearance of a pattern that becomes a whole module's topic later.

### 9.4 — `src/inspect_evidence.py` (new file — your main debugging tool for this module)

```python
# FILE: src/inspect_evidence.py
# STATUS: new file
```
```python
from hybrid_retriever import HybridRetriever
from query_decomposer import QueryDecomposer
from query_transformer import QueryTransformer
from evidence_aggregator import EvidenceAggregator

def main():
    transformer = QueryTransformer(model="llama3.2:3b")
    decomposer = QueryDecomposer(model="llama3.2:3b")
    aggregator = EvidenceAggregator()
    # ... construct retriever exactly as in Module 6/7 ...

    question = input("Question: ").strip()
    if not question:
        return

    transformed = transformer.transform(question)
    queries = decomposer.decompose(transformed)

    print("\nTRANSFORMED QUERY")
    print(transformed)
    print("\nSUBQUERIES")
    for i, q in enumerate(queries, start=1):
        print(f"{i}. {q}")

    query_results = {}
    for q in queries:
        candidates = retriever.retrieve(q, candidate_k=10, final_k=10)  # wide candidate set
        query_results[q] = aggregator.rank_query_evidence(q, candidates)

    print("\nQUERY-SPECIFIC EVIDENCE")
    for q, results in query_results.items():
        print("\nQuery:", q)
        for rank, r in enumerate(results, start=1):
            print(f"\nEvidence {rank}")
            print("Rerank:", r["rerank_score"])
            print(r["document"])

    final_evidence = aggregator.aggregate(query_results)
    print("\nGLOBAL EVIDENCE")
    for rank, e in enumerate(final_evidence, start=1):
        print(f"\nEvidence {rank}")
        print("From query:", e["query"])
        print("Rerank:", e["rerank_score"])
        print(e["document"])

if __name__ == "__main__":
    main()
```
Run: `python src/inspect_evidence.py`. This is now your **main debugging tool for
compound questions** — it shows you the transformed query, the sub-questions, each
sub-question's *local* best evidence, and the *global* budgeted final set, all in one
screen. When a multi-part answer looks incomplete, this is where you look first: did
decomposition even split the question correctly? Did one sub-question's evidence get
crowded out during global aggregation?

### 9.5 — `tests/test_evidence_aggregator.py` (new file)

```python
# FILE: tests/test_evidence_aggregator.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from evidence_aggregator import EvidenceAggregator

def test_aggregate_deduplicates_across_subqueries():
    aggregator = EvidenceAggregator()
    query_results = {
        "sub-question A": [{"query": "sub-question A", "document": "shared chunk",
                             "metadata": {}, "retrieval_score": 0.5, "rerank_score": 8.0}],
        "sub-question B": [{"query": "sub-question B", "document": "shared chunk",
                             "metadata": {}, "retrieval_score": 0.4, "rerank_score": 7.0}],
    }
    result = aggregator.aggregate(query_results)
    assert len(result) == 1, "the same document retrieved by two sub-queries should appear once"

def test_aggregate_respects_global_budget():
    aggregator = EvidenceAggregator()
    query_results = {f"q{i}": [{"query": f"q{i}", "document": f"doc{i}", "metadata": {},
                                  "retrieval_score": 0.5, "rerank_score": float(i)}]
                      for i in range(20)}
    result = aggregator.aggregate(query_results)
    from config import GLOBAL_EVIDENCE_TOP_K
    assert len(result) <= GLOBAL_EVIDENCE_TOP_K, "aggregation should never exceed the global budget"

if __name__ == "__main__":
    test_aggregate_deduplicates_across_subqueries()
    test_aggregate_respects_global_budget()
    print("All evidence aggregator tests passed.")
```

### 9.6 — `src/parent_child_store.py` (new file — a genuinely different technique from decomposition/aggregation)

```python
# FILE: src/parent_child_store.py
# STATUS: new file. Deliberately separate from evidence_aggregator.py — parent-child
# retrieval solves "this individual chunk lacks context," while the aggregator
# solves "this question has multiple distinct information needs." Different
# problems, different files, even though both eventually feed the same context
# window.
```
```python
from dataclasses import dataclass, field
from embedder import embed_texts

@dataclass
class ParentChildStore:
    parents: dict = field(default_factory=dict)     # parent_id -> full text
    children: list = field(default_factory=list)     # [{id, text, parent_id, embedding}]

    def add_document(self, parent_id: str, full_text: str, child_chunks: list[str]):
        self.parents[parent_id] = full_text
        for i, chunk in enumerate(child_chunks):
            self.children.append({
                "id": f"{parent_id}_child_{i}",
                "text": chunk,
                "parent_id": parent_id,
                "embedding": embed_texts([chunk])[0],
            })

    def expand_to_parent(self, child_id: str) -> str:
        child = next(c for c in self.children if c["id"] == child_id)
        return self.parents[child["parent_id"]]
```

**Metadata-aware filtering**, implementing §11-14's temporal/version-aware retrieval —
add this as a function in `evidence_aggregator.py`, since it's a filter applied
*before* the aggregator's ranking, not a separate concept:
```python
from datetime import datetime

def filter_by_freshness(candidates, as_of_date=None):
    """Hard-filters out documents not yet effective or already superseded."""
    now = as_of_date or datetime.now().isoformat()
    valid = []
    for c in candidates:
        meta = c["metadata"]
        effective_from = meta.get("effective_from", "0000-01-01")
        effective_until = meta.get("effective_until") or "9999-12-31"
        if effective_from <= now <= effective_until:
            valid.append(c)
    return valid
```

**Simple MMR-based diversity selection**, implementing §25's worked example — also
belongs in `evidence_aggregator.py` as an alternative to `aggregate()`'s pure
relevance-based selection:
```python
def mmr_select(query_emb, candidates, k=3, lam=0.7):
    import numpy as np
    selected, remaining = [], candidates[:]
    while remaining and len(selected) < k:
        def mmr_score(c):
            relevance = np.dot(query_emb, c["embedding"])
            if not selected:
                return relevance
            redundancy = max(np.dot(c["embedding"], s["embedding"]) for s in selected)
            return lam * relevance - (1 - lam) * redundancy
        remaining.sort(key=mmr_score, reverse=True)
        selected.append(remaining.pop(0))
    return selected
```
Test this on a small synthetic set mirroring §25's `D1: definition, D2: same
definition, D3: same definition, D4: exception, D5: example` example, and confirm MMR
selects the diverse set rather than three near-duplicate definitions.

**9.7. Test with a genuinely compound question** against your test corpus (something
needing 2–3 sub-facts combined, mirroring §2's pre-2020/parental-leave example) using
`src/inspect_evidence.py`. Confirm: (a) decomposition correctly splits it into
distinct sub-questions, (b) each sub-question retrieves its own locally-ranked
evidence, (c) global aggregation deduplicates and respects `GLOBAL_EVIDENCE_TOP_K`.

**9.8. Parent expansion test.** Retrieve a small child chunk that you know, by
inspection, is ambiguous or incomplete on its own (mirroring §9's "Employees are
exempt from this requirement" example). Confirm `expand_to_parent()` retrieves
surrounding context that resolves the ambiguity, and compare the LLM's answer quality
with vs. without expansion.

**9.9. Missing-evidence test.** Ask a compound question where you know one part has
no answer anywhere in your corpus, and confirm the final generation step (Deep Module
11's territory, previewed here) explicitly flags the gap rather than confidently
inventing the missing piece — you can check this manually for now by inspecting
`src/inspect_evidence.py`'s output and noticing a sub-question with empty or weak
local evidence.

---

## Checkpoint
- [ ] Can explain relevance vs evidence sufficiency with your own worked example
- [ ] Can implement parent-child retrieval with a small/large data model
- [ ] Can explain sentence-window retrieval and when it's a good lighter alternative to full parent-child
- [ ] Understands retrieval text vs display text and why you keep both separately
- [ ] Can explain the pre-filter/post-filter tradeoff for metadata, and why security filters must always be pre-filters
- [ ] Can explain temporal/version-aware retrieval with a worked example of "current" vs "as of a past date"
- [ ] Can distinguish multi-query from iterative retrieval precisely
- [ ] Has a working evidence aggregator that flags missing sub-question coverage instead of silently proceeding
- [ ] Can explain evidence coverage optimization with the A/B/C/D worked example
- [ ] Understands why "add every technique" doesn't automatically improve a RAG system, and can describe the evidence-driven alternative

## Common mistakes
- Embedding parent chunks directly (losing retrieval precision) instead of embedding children and expanding at generation time
- Treating metadata purely as a hard filter when it's often better used as a ranking signal — except for security, which must always be a hard pre-filter
- Concatenating multi-hop evidence into one blob with no provenance, making failures impossible to debug
- Ignoring version/freshness metadata and letting outdated policy text answer "current" questions
- Adding retrieval sophistication (multi-query + HyDE + graph + parent-child + MMR) without measuring each addition's actual contribution to answer quality
- Selecting context purely by relevance score, missing that a lower-scored chunk covering a different facet of the question is often more valuable than a redundant high-scored one
