# Deep Module 5 — Chunking Strategies Deep Dive

## 1. Why this lesson matters more than it looks

A lot of people think: *"Split the document every 500 tokens. Done."* That works for a
demo. For production RAG, **chunking is a retrieval design problem.** The goal isn't
to create equally sized pieces — the goal is to **create retrieval units that contain
enough meaning to answer questions, while remaining focused enough to retrieve
precisely.** Those two halves of that sentence are in tension, and this entire module
is about how to navigate that tension deliberately instead of by accident.

## 2. Where chunking sits in the architecture

```
Raw Documents
     ↓
Parsing
     ↓
Cleaning
     ↓
Structure Detection
     ↓
         ★ CHUNKING ★
     ↓
Metadata
     ↓
Embedding
     ↓
Vector Index
     ↓
Retrieval
     ↓
Reranking
     ↓
LLM
```
Chunking sits between document understanding (Module 4) and semantic retrieval
(Modules 2–3, 6–7). That position — the seam between the two halves of the system —
is exactly why it's so important, and exactly why bugs introduced here are so hard to
trace later: a bad chunk *looks* like a retrieval bug, or even an LLM reasoning bug,
until you trace it all the way back.

## 3. What exactly is a chunk?

Suppose the document says:
```
Refund Policy

Customers may request a refund within 30 days
of the original purchase.

Refund requests must include the order number.

Refunds are generally processed within five
business days.
```
A chunking decision could produce:
```
Chunk 1: "Customers may request a refund within 30 days of the original
          purchase. Refund requests must include the order number."

Chunk 2: "Refunds are generally processed within five business days."
```
Each chunk becomes an independent retrieval unit: `Chunk → Embedding → Vector index`.
Every later decision in this course treats a chunk as the atomic thing that gets
searched, scored, and (eventually) shown to the LLM — which is exactly why getting
this right matters so much.

## 4. The fundamental chunking objective

Imagine a query: *"How long do I have to request a refund?"* We want the relevant
chunk retrieved: `Query → Relevant chunk → Correct context → Correct answer`.
Chunking should therefore **maximize**: semantic coherence + retrievability + context
completeness — while **minimizing**: noise + redundancy + storage + embedding cost.
These two lists pull against each other constantly; there's no chunking strategy that
maximizes the first list while minimizing the second for free.

## 5. The two major failure modes, worked through

**Fragmentation** — you split one idea across multiple chunks:
```
Chunk A: "Refunds are available for eligible purchases"
Chunk B: "within 30 days of the purchase date."
```
Neither chunk independently contains the complete answer — a query embedding compared
against either chunk alone gets a partial, weaker match than it should.

**Dilution** — you put too many unrelated ideas into one chunk:
```
Refund policy
Shipping policy
Privacy policy
Employee benefits
Password requirements
Office locations
...
```
The embedding becomes a representation of *many* topics averaged together (recall
Module 2's pooling discussion — mean pooling literally averages token representations,
so a chunk covering six unrelated topics produces a vector that's a blurry compromise
between all six, matching none of them precisely). Retrieval becomes less precise as a
direct, mechanical consequence.

## 6. Chunking as a signal-to-noise problem

```
              CHUNK
        ┌─────────────────┐
        │ Relevant signal │
        │                 │
        │ Relevant signal │
        │                 │
        │ Noise           │
        │ Noise           │
        └─────────────────┘
```
We want signal ↑, noise ↓ — but we also don't want the chunk so small that context
disappears entirely. The real goal:
```
                 Optimal
                   │
                   ▼
        ┌────────────────────┐
        │ Focused + Complete │
        └────────────────────┘
```

## 7. Strategy #1 — Fixed character chunking

The simplest approach: `chunk_size = 2000 characters`, split blindly:
`Document → 2000 chars → 2000 chars → 2000 chars → ...`

**Advantages:** very simple, fast, predictable, easy to implement.

**Problems:** characters aren't semantic units. You can split sentences, paragraphs,
code, tables, headings right in the middle. `2000 characters` does **not** mean
`2000 meaningful characters` — it just means 2000 characters, whatever happened to
fall inside that window.

## 8. Strategy #2 — Token-based chunking

Instead of characters, use `500 tokens`: `Document → tokens 1–500 → tokens 501–1000 →
tokens 1001–1500`. This is better aligned with LLM processing — it lets you reason
directly about context window limits, embedding model limits, and LLM input cost in
the same units the model actually consumes. But it still has the same core problem:
**tokens aren't necessarily semantic boundaries** — you can still cut a paragraph in
half, just at a token boundary instead of a character boundary.

## 9. Strategy #3 — Sentence-based chunking

Use sentences as boundaries: `Sentence 1, Sentence 2, Sentence 3, Sentence 4...` then
group sentences until reaching a target size:
```
Chunk 1: Sentence 1, Sentence 2, Sentence 3
Chunk 2: Sentence 4, Sentence 5, Sentence 6
```
This is usually better than arbitrary character/token splitting, since it guarantees
you never cut a sentence in half — a meaningful, if modest, improvement.

## 10. Strategy #4 — Paragraph-based chunking

Use paragraphs as natural semantic units: `Paragraph 1 → Chunk`, `Paragraph 2 →
Chunk`, `Paragraph 3 → Chunk`. This works particularly well for articles,
documentation, reports, essays, and policies — authors already group related ideas
into paragraphs, so you're reusing structure that's already there. But some paragraphs
may be 50 tokens while others are 2000 tokens — **paragraph-only chunking can create
chunks that are too small or too large**, with no size control at all.

## 11. Strategy #5 — Recursive chunking (the common practical default)

The basic idea: **try to split at the highest-quality boundary first. If the resulting
piece is still too large, recursively split using a smaller boundary.**
```
Document → Sections → Paragraphs → Sentences → Words
```
```
Try section boundary
       ↓
Still too large?
       ↓
Try paragraph boundary
       ↓
Still too large?
       ↓
Try sentence boundary
       ↓
Still too large?
       ↓
Split further
```
This is much more sensible than blindly cutting every N characters, because it
respects natural boundaries whenever the piece is already small enough, and only falls
back to a cruder split when it genuinely has to.

**Worked example.** Target: 500 tokens. We have `Section = 1800 tokens` — too large.
Split by paragraphs: `Paragraph A = 400`, `Paragraph B = 350`, `Paragraph C = 500`,
`Paragraph D = 550`. Try combining: `Chunk 1 = A + B = 750` — still too large, so we
need finer splitting (perhaps just A alone as one chunk, B alone or combined with the
start of C as another). The exact combination logic depends on implementation, but the
governing principle throughout is: **preserve semantic boundaries whenever possible,
only sacrificing them when the size budget genuinely requires it.**

## 12. Strategy #6 — Structure-aware chunking

More powerful still. Suppose the document is:
```
# Refund Policy

## Standard Customers
Customers may request refunds within 30 days.

## Enterprise Customers
Enterprise customers may request refunds within 90 days.

## Refund Processing
Refunds are processed within five business days.
```
Instead of blindly splitting tokens, preserve the hierarchy:
```
Chunk A: "Refund Policy — Standard Customers — Customers may request refunds
          within 30 days."
Chunk B: "Refund Policy — Enterprise Customers — Enterprise customers may
          request refunds within 90 days."
Chunk C: "Refund Policy — Refund Processing — Refunds are processed within
          five business days."
```
Notice something important: **we repeated the parent heading in every chunk.** Why?
Because it gives the chunk context that survives on its own, independent of whatever
else was retrieved alongside it.

## 13. Contextual chunking

Compare: `"Customers may request refunds within 30 days."` alone (okay) vs.
`"Refund Policy — Standard Customers — Customers may request refunds within 30
days."` (much better). The embedding now has more context. This is the basic
intuition behind **contextual chunking**: add relevant surrounding context to a chunk
before embedding or retrieval. The number "30 days" by itself is ambiguous — 30 days
until what? Whereas "Refund Policy — Standard Customers — within 30 days" is far more
informative and specifically distinguishable from "Enterprise Customers — within 90
days."

**But contextual information creates a subtle problem of its own.** If every chunk
gets `Company: MegaCorp / Department: Customer Support / Document: Refund Policy /
Section: Standard Customers` prepended, the chunk becomes `metadata + content` — useful
in moderation. But add *too much* context (entire document title + entire section
hierarchy + large metadata block + the actual chunk), and you increase token count,
embedding cost, storage, and — counterintuitively — **retrieval noise**, because now
every chunk in the document shares the same bulky prefix, diluting what actually
distinguishes one chunk from another in embedding space. **Contextualization must be
selective**, not maximal.

## 14. Strategy #7 — Sliding-window chunking

Suppose `chunk size = 500 tokens`, `step = 400 tokens`. Then:
```
Chunk 1 → tokens 1–500
Chunk 2 → tokens 401–900
Chunk 3 → tokens 801–1300
```
The overlap is `500 - 400 = 100 tokens`. This reduces boundary problems — a fact that
would otherwise be split can survive intact in at least one of the overlapping
windows. **But overlap isn't free.** With 1 million tokens of source text, 500-token
chunks, and 100-token overlap, you create more total *embedded* text than the original
document contained — more embeddings, more storage, more indexing, more retrieval
candidates, more cost. **Overlap is a tool, not a rule** — apply it deliberately, not
by default at maximum settings.

## 15. How chunk size affects retrieval — three cases reasoned through

**Very small chunks (~50 tokens).** Potential benefits: high specificity, less noise.
Potential problems: missing context, fragmentation, many more vectors to manage.

**Medium chunks (~300–800 tokens).** Potentially: good semantic coherence, reasonable
retrieval precision, reasonable context. This is often a useful *starting range* — but
not a universal optimum for every corpus and every query type.

**Very large chunks (3000+ tokens).** Potential benefits: more context, less
fragmentation. Problems: more noise, larger embedding inputs (which, per Module 2's
pooling discussion, can dilute the resulting vector), less precise retrieval, more LLM
context consumption per chunk retrieved.

## 16. Chunk size is NOT a magic constant

Never blindly say *"Use 512 tokens because that's the industry standard."* There isn't
one universally correct number. Instead:
```
Start with a hypothesis
        ↓
Build evaluation dataset
        ↓
Test multiple chunk sizes
        ↓
Measure retrieval
        ↓
Measure answer quality
        ↓
Measure latency/cost
        ↓
Choose based on evidence
```
This is how production engineers actually approach chunking — as an empirical
question with a measurable answer for *your* corpus and *your* query distribution, not
a settled constant borrowed from a tutorial.

## 17. Chunking is coupled to the embedding model

Suppose embedding model A performs well on short passages, while embedding model B
performs better on longer passages. Then the optimal chunking strategy differs between
them: `Chunking ↕ Embedding model` are **coupled design decisions** — you shouldn't
optimize them independently, and swapping your embedding model (recall Module 2's
warning about re-embedding migrations) is also a good moment to reconsider your
chunking strategy, not just re-run the old one on the new model.

## 18. Chunking is coupled to the query distribution

Consider two applications. **Application A** asks short, precise factual queries
("What is the maximum refund period?") — smaller, focused chunks may work well here.
**Application B** asks broader questions ("Explain all the conditions under which
enterprise customers can terminate their contracts") — the answer may require multiple
paragraphs, multiple clauses, exceptions, and definitions together. Larger or
hierarchical retrieval works better here. Therefore: `Query distribution → Chunking
strategy` — you cannot choose a chunking strategy well without first understanding
what kinds of questions the system will actually be asked.

## 19. Chunking is coupled to the answer's own shape

Suppose the answer requires `Clause A + Exception B + Definition C` together. If these
live as three unrelated tiny chunks, retrieval must successfully retrieve **all
three** — missing even one produces an incomplete answer. This is exactly why some
systems use **small retrieval units + larger contextual reconstruction** (parent-child,
§20) rather than simply sending tiny chunks directly to the LLM: the small unit gets
you precise matching, the larger reconstruction gets you completeness.

## 20. Parent-child chunking, examined in depth

```
Parent: "Enterprise Refund Policy"
Children:
 ├── Eligibility
 ├── Refund Window
 ├── Exceptions
 └── Processing
```
Search: `Query → Search child chunks → "Refund Window" is highly relevant → retrieve
Parent + child context`. The architecture:
```
                  Document
                     │
                     ▼
                   Parent
                     │
          ┌──────────┼──────────┐
          ↓          ↓          ↓
        Child      Child      Child
          │          │          │
          └──────────┼──────────┘
                     ↓
                  Retrieval
                     ↓
              Parent expansion
                     ↓
                    LLM
```
This gives you **retrieval precision + context completeness** simultaneously — the
core reason this pattern shows up again and again throughout the rest of this course
(Module 9 builds the full code for it).

## 21. Late chunking — an important modern idea

Traditional pipeline: `Document → Chunk → Embed each chunk independently`. **Late
chunking** conceptually reorders this: `Long document → Model representation → Chunk
representations` — i.e., run the embedding model's attention over the *entire*
document first (so every token's representation is informed by full-document context),
and only *afterward* pool sub-ranges into per-chunk vectors. The motivation: preserve
more document-level context while still creating representations for smaller retrieval
units — particularly valuable for long documents where locally-embedded chunks (the
traditional approach) can lose surrounding context that a later attention pass would
have captured. This requires embedding models/infrastructure that support long-context
encoding, and is a more advanced technique than the rest of this module — worth knowing
exists, not necessarily worth reaching for by default.

## 22. Chunking for code is fundamentally different from chunking prose

Consider:
```python
def calculate_refund(order):
    if order.age_days <= 30:
        return True
    return False
```
If you blindly split every 50 tokens, you could separate `if order.age_days <= 30:`
from `return True` — the chunk loses meaning entirely; a human (or an LLM) reading
either half alone cannot reconstruct the function's logic. For code, boundaries such
as function, class, method, and module are far more meaningful than any fixed token
count. **Text chunking ≠ code chunking** — a chunker tuned for prose will actively
damage code, and vice versa; if your corpus mixes both, you need type-aware routing to
different chunking logic per content type.

## 23. Chunking tables is also fundamentally different

For a table `Product | Region | Price` with rows `A | India | 100`, `B | US | 150`,
you likely want to represent each row as its own self-contained statement —
`"Product: A, Region: India, Price: 100"` — rather than flattening everything into
arbitrary running text, or you might preserve the entire table intact if questions
depend on relationships *between* rows (comparisons, totals, trends). **The
representation should match the retrieval task** — there's no single correct table
serialization independent of what questions will be asked against it.

## 24. Multilingual chunking

If your knowledge base contains English, Hindi, Japanese, Arabic — sentence
boundaries differ, tokenization differs, script characteristics differ. A chunking
strategy designed only around English assumptions may behave poorly on the rest.
Consider a Hindi document — *"ग्राहक 30 दिनों के भीतर रिफंड का अनुरोध कर सकते हैं"* —
with an English query, *"How many days do customers have to request a refund?"* Now
the embedding model needs cross-lingual semantic alignment *and* the Hindi text needs
to have been chunked correctly in the first place — if the Hindi sentence is split
badly, cross-lingual retrieval degrades on top of whatever cross-lingual gap already
exists. `language → tokenization → chunking → embedding → retrieval` are
interconnected; evaluating chunking quality only on your primary language and assuming
it generalizes is a common, quietly-costly mistake.

## 25. Chunking and security — a less obvious but critical connection

Suppose a confidential document contains employee salary information, and chunks are
created without carrying `access_control`, `department`, `tenant`, `classification`.
Later retrieval might return that chunk to an unauthorized user — **the damage
happens at chunking/ingestion time, when the metadata should have been attached, not
at retrieval time when it's discovered.** Metadata must sometimes contain:
`tenant_id`, `user_scope`, `access_policy`, `classification`, `document_acl`. Then
retrieval becomes:
```
User → Authorization → Allowed document set → Semantic retrieval
```
not:
```
Semantic retrieval → Oops, sensitive document
```
This is the beginning of security-aware RAG (developed fully in Module 4's practical
lab and again in the full course's security track).

## 26. Chunking and multi-tenancy

```
Tenant A     Tenant B     Tenant C
```
All documents stored in one infrastructure. A **dangerous** architecture:
`All vectors → Search → Filter tenant afterward` — because the retrieval layer may
already have surfaced unauthorized data before the filter ever runs. A safer
conceptual model:
```
User → Tenant identity → Authorization filter → Candidate search → Ranking
```

## 27. Chunking evaluation — becoming an engineer, not a guesser

Don't ask *"Which chunking strategy sounds best?"* Ask **"Which strategy performs best
on our workload?"** Build a benchmark: `Questions → Known relevant chunks`. Test
multiple strategies (A, B, C...), measure `Recall@K`, `Precision@K`, `MRR`, `NDCG`,
answer correctness, faithfulness, latency, and cost.

**Example experiment, worked through:**

| Strategy | Recall@5 | Answer accuracy | Avg latency |
|---|---|---|---|
| 200-token fixed | 0.81 | 0.78 | 110 ms |
| 500-token fixed | 0.86 | 0.84 | 125 ms |
| Recursive | 0.90 | 0.88 | 130 ms |
| Parent-child | 0.93 | 0.91 | 155 ms |

Now you have *evidence*. Maybe parent-child is worth the extra latency for your
application. But another application with strict latency requirements might correctly
choose recursive instead, accepting slightly lower accuracy for a real speed win —
**this is engineering, not dogma.** There's no single "best" row in this table
independent of your actual constraints.

## 28. A crucial distinction: retrieval quality vs answer quality

Suppose Strategy A retrieves the correct chunk at `Recall@5 = 95%`, but LLM answer
accuracy is only `80%`. Strategy B: `Recall@5 = 92%` but answer accuracy `89%`. Which
is better? **It depends on the application** — but the deeper point is that **retrieval
metrics and end-to-end answer metrics are different objectives.** Optimizing only
retrieval can produce surprising, even counterproductive, results if you never measure
all the way through to the final answer. This is exactly why Modules 10 and 11 exist:
retrieval quality is necessary but not sufficient for answer quality.

## 29. Chunking creates a hidden database problem

Suppose 10 million documents, each producing 100 chunks: `10,000,000 × 100 =
1,000,000,000` — one billion chunks, one billion vectors (if one embedding per chunk).
**Changing chunk size isn't merely a quality decision** — it affects vector count,
storage, index size, memory, build time, query time, network traffic, backup size,
replication, and cost. This is a very important systems connection, echoing Module 3's
memory math directly.

**Smaller chunks can explode your infrastructure.** Suppose 100 million chunks becomes
300 million chunks because you reduced chunk size — you might improve retrieval
precision, but you also created 3× the vector count, potentially 3× the embedding
work, 3× the metadata records, larger indexes, higher memory, more disk, more
replication traffic. **Chunking is simultaneously an ML problem and a systems
problem** — a "quality" decision made in isolation from its infrastructure cost is an
incomplete decision.

## 30. The production chunking decision framework

When choosing a chunking strategy, ask, in order:
```
1. What type of data?        PDF, DOCX, HTML, code, tables, emails, database records?
2. What type of questions?   fact lookup, summarization, comparison, multi-hop
                              reasoning, legal interpretation, technical troubleshooting?
3. What context is required? single sentence, paragraph, section, multiple sections,
                              whole document?
4. What retrieval architecture? dense, sparse, hybrid, reranked, hierarchical, graph?
5. What are the constraints?  latency, memory, storage, cost, throughput?
6. What does evaluation show? — this is the final authority, always
```

## 31. The architecture we're building

```
                         DOCUMENT
                            │
                            ▼
                       Extraction
                            │
                            ▼
                    Structure Detection
                            │
                            ▼
                        Cleaning
                            │
                            ▼
                      Chunk Strategy
                            │
            ┌───────────────┼───────────────┐
            ↓               ↓               ↓
         Metadata        Parent           Content
            │            Context             │
            └───────────────┼────────────────┘
                            ↓
                       Embedding
                            ↓
                     Vector Storage
                            ↓
                        ANN Index
```
And retrieval:
```
User Query → Query Embedding → Metadata/ACL filtering → ANN retrieval →
Candidate chunks → Parent expansion → Reranking → Context assembly → LLM
```

## 32. The most important lesson of this module

Don't memorize *"use 500 tokens."* Memorize this instead: **chunking is the process of
defining the retrieval unit.** And the retrieval unit should be small enough to be
precise, large enough to preserve meaning, while fitting the real constraints of
embedding, retrieval, LLM context, latency, storage, cost, and security.

## 33. Your challenge — think through this before the practical lab

Design a chunking strategy for: *"Enterprise Cloud Service Agreement,"* 50 pages,
containing definitions, pricing tables, SLA clauses, termination clauses, security
requirements, legal exceptions, and appendices. Users ask: *"What is the SLA uptime?"*,
*"When can the customer terminate the contract?"*, *"What happens if the provider
breaches the security requirements?"*, *"What is the price for 500 users?"*

Don't just choose a chunk size. Think: What are the natural retrieval units here (are
clauses the unit? sections? individual pricing tiers)? What metadata is needed
(effective dates, clause numbers, section names)? Which sections need special handling
(pricing tables clearly do — §23)? Should parent-child retrieval be used (a specific
clause retrieved precisely, but its parent section's context included for
completeness)? Where would overlap actually help (probably not much for pricing
tables, possibly a lot for narrative legal text with cross-referencing clauses)?

---

## Practical Lab 5 — Building & Benchmarking Four Chunkers Side by Side
**MODEL:** `llama3.2:3b` for plumbing, no LLM strictly required for the benchmark itself

> **Naming collision, resolved deliberately.** `src/chunker.py` already exists (from
> Module 1, edited in Module 3) and holds one function, `chunk_text`. This lab adds
> *three more* strategies. Rather than renaming the file or scattering strategies
> across multiple files, `chunker.py` becomes a small **strategy module** — one file,
> multiple interchangeable functions with a common shape `(text, ...) -> list[str]`.
> This is deliberate: every later module that retrieves needs to import "a chunker"
> without caring which strategy is active, and a single file with a clearly-named
> function per strategy makes swapping strategies a one-line change, not a refactor.

### 5.1 — `src/chunker.py` (edits the file from Modules 1 and 3 — adds new functions, keeps the old one)

```python
# FILE: src/chunker.py
# STATUS: edits the existing file — ADD these functions below the existing
# chunk_text(), do not delete chunk_text() itself; strategy 1 below reuses its name
# deliberately for continuity, strategies 2-4 get their own names
```

**Strategy 1 — the simplest possible chunker, word-based with overlap** (this
*replaces* `chunk_text`'s body one more time, upgrading it from Module 3's
paragraph-aware version to a word+overlap version — useful for seeing the mechanics
before reaching for anything smarter):
```python
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
```
Test it on a tiny example with small numbers so you can read every chunk directly —
add this as a throwaway check in a Python REPL or a scratch cell, not a permanent
file, since it's just for your own eyes right now:
```python
text = """Customers may request a refund within 30 days.
Refund requests must include the order number.
Refunds are generally processed within five business days."""

chunks = chunk_text(text, chunk_size=10, overlap=2)
for i, chunk in enumerate(chunks):
    print(i, chunk)
```
This implementation is intentionally simple and intentionally weak — it doesn't
understand sentences, paragraphs, headings, tables, code, or document hierarchy. It
just sees words. **This is the demonstration, not the solution** — building it makes
the next, smarter version's value obvious rather than assumed.

**Strategy 2 — recursive chunking respecting semantic boundaries (§11):**
```python
def recursive_chunk(text, max_size=500, separators=("\n\n", "\n", ". ", " ")):
    if len(text) <= max_size:
        return [text]
    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            chunks, current = [], ""
            for part in parts:
                candidate = current + sep + part if current else part
                if len(candidate) <= max_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = part
            if current:
                chunks.append(current)
            return [c for chunk in chunks for c in
                    (recursive_chunk(chunk, max_size, separators) if len(chunk) > max_size else [chunk])]
    return [text[i:i + max_size] for i in range(0, len(text), max_size)]  # last resort
```

**Strategy 3 — structure-aware chunking**, importing from Module 4's file rather than
duplicating logic:
```python
from extraction_pipeline import detect_structure   # Module 4

def structure_aware_chunk(text, max_size=500):
    sections = detect_structure(text)
    all_chunks = []
    for section in sections:
        body_chunks = recursive_chunk(section["body"], max_size)
        for chunk in body_chunks:
            all_chunks.append(f"{section['heading']}\n{chunk}")   # repeat parent heading, §12
    return all_chunks
```
**Why import `detect_structure` instead of copy-pasting it into `chunker.py`?**
Because you already fixed one copy of this function in Module 4's test suite — if you
paste a second copy here and later find a bug in heading detection, you now have to
remember to fix it in two places, and you almost certainly won't remember the second
one. One function, one file, imported everywhere it's needed — the same principle
that put `document_model.py` and `extraction_pipeline.py` in separate files from
`ingest.py` in Module 4.

**Strategy 4 — contextual header wrapper, kept selective (§13)** — a small,
deliberate addition, not maximal context stuffing:
```python
def add_contextual_header(chunk: str, heading: str, doc_title: str) -> str:
    return f"[{doc_title} > {heading}]\n{chunk}"
```

### 5.2 — `src/chunking_benchmark.py` (new file — turning the theory's evaluation example into a real, reusable tool)

```python
# FILE: src/chunking_benchmark.py
# STATUS: new file. This is the FIRST evaluation tool in the whole course — the
# pattern it establishes (gold questions with substring matches, a Recall@K proxy,
# a loop comparing strategies) is reused and formalized much more fully in Module 15;
# building a small version now means Module 15 will feel like an upgrade, not a
# brand-new concept.
```

**1. A small gold-labeled evaluation set** — 8–10 questions against your test
corpus, each with the exact substring(s) that should appear in the retrieved
chunk(s) for a correct retrieval:
```python
eval_questions = [
    {"query": "How long do customers have to request a refund?",
     "gold_substrings": ["30 days"]},
    {"query": "What must a refund request include?",
     "gold_substrings": ["order number"]},
    # add 6-8 more from your own data/knowledge.txt content
]
```
**Why write these by hand instead of generating them with an LLM?** For a corpus this
small, hand-written gold questions cost you five minutes and guarantee you actually
know what "correct" means for each one — an LLM-generated set risks subtly testing
something other than what you think it's testing, and at this stage in the course you
want zero ambiguity about whether a benchmark failure is a real bug or a bad test.
(Module 15 covers synthetic generation properly, once you have a large enough corpus
that hand-writing everything stops being practical.)

**2. Benchmark loop, measuring the actual tradeoffs from §27 on your own data instead
of trusting the example table:**
```python
from chunker import chunk_text, recursive_chunk, structure_aware_chunk
from embedder import embed_texts
from vector_store import SimpleVectorStore

def evaluate_strategy(strategy_fn, document_text, questions, top_k=5):
    chunks = strategy_fn(document_text)
    embeddings = embed_texts(chunks)
    store = SimpleVectorStore(embeddings, chunks)
    hits = 0
    for q in questions:
        results = store.search(embed_texts([q["query"]])[0], top_k=top_k)
        retrieved_texts = {r["chunk"] for r in results}
        if any(gold in r for r in retrieved_texts for gold in q["gold_substrings"]):
            hits += 1
    return hits / len(questions)   # a crude Recall@K proxy

if __name__ == "__main__":
    with open("data/knowledge.txt", encoding="utf-8") as f:
        document_text = f.read()

    strategies = {
        "fixed_word": lambda t: chunk_text(t, 500, 100),
        "recursive": lambda t: recursive_chunk(t, 500),
        "structure_aware": lambda t: structure_aware_chunk(t, 500),
    }
    for name, fn in strategies.items():
        score = evaluate_strategy(fn, document_text, eval_questions)
        print(f"{name}: {score:.2f}")
```
Run it: `python src/chunking_benchmark.py`. Notice this file imports from *four*
other files you've now built (`chunker`, `extraction_pipeline`, `embedder`,
`vector_store`) — this is the first lab where the payoff of Module 1's "one feature,
one file" discipline becomes obvious: none of those four files needed to change to
support being benchmarked this way.

**3. Vary chunk size** (300 / 500 / 800 chars) for your best-performing strategy by
editing the `strategies` dict above and re-running — plot `Recall@5` against chunk
count by hand or in a spreadsheet. You should be able to *see* the small/medium/large
tradeoff from §15 in your own numbers, not just read about it in theory.

**4. Deliberately reproduce the fragmentation failure mode (§5).** Take a sentence in
your test corpus that spans what would naturally be a chunk boundary under the
fixed-size strategy, and confirm neither resulting chunk alone answers a question
depending on that full sentence — then confirm the recursive or structure-aware
chunker avoids the split entirely, and the question is answered correctly. This is
the single clearest way to internalize why fixed-size chunking is a starting point,
not an endpoint.

**5. Code-vs-prose test (§22), optional but illuminating if your corpus includes any
code.** Run your recursive/structure-aware chunker against a code snippet and observe
whether it ever splits a function mid-body. If it does, this is your hands-on
confirmation that text chunking and code chunking genuinely need different logic —
worth knowing before you ever point this pipeline at a real codebase.

### 5.3 — `tests/test_chunking_benchmark.py` (new file)

```python
# FILE: tests/test_chunking_benchmark.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from chunker import recursive_chunk

def test_recursive_never_exceeds_max_size_by_much():
    text = "Sentence one. " * 200   # long text with no natural small boundaries
    chunks = recursive_chunk(text, max_size=100)
    # the "last resort" fallback should still respect the budget
    assert all(len(c) <= 150 for c in chunks), "a chunk grew far past the requested max_size"

def test_recursive_preserves_short_text_untouched():
    text = "A short sentence."
    assert recursive_chunk(text, max_size=500) == [text]

if __name__ == "__main__":
    test_recursive_never_exceeds_max_size_by_much()
    test_recursive_preserves_short_text_untouched()
    print("All chunking benchmark tests passed.")
```

---

## Checkpoint
- [ ] Can list at least 7 chunking strategies (fixed-character, token-based, sentence,
      paragraph, recursive, structure-aware, sliding-window) and one clear tradeoff for each
- [ ] Can explain fragmentation vs dilution with your own worked example
- [ ] Understands why contextual headers help retrieval for ambiguous small chunks, and why over-contextualizing backfires
- [ ] Can explain parent-child chunking and late chunking in one sentence each
- [ ] Understands why chunk size is coupled to embedding model, query distribution, and answer shape — not an independent decision
- [ ] Has built and benchmarked at least 3 different chunkers against a gold eval set, with real numbers
- [ ] Can explain why chunk size is simultaneously an ML decision and an infrastructure decision, with the billion-chunk arithmetic
- [ ] Can articulate why retrieval Recall@K and end-to-end answer accuracy are different objectives

## Common mistakes
- Picking a chunk size because "500 sounds reasonable" instead of measuring it against a gold eval set
- Ignoring that retrieval-unit and generation-unit can (and often should) differ — parent-child exists for exactly this reason
- Chunking across section/table/code boundaries and silently corrupting meaning
- Forgetting multilingual corpora need their own chunking evaluation, not a shared English-tuned assumption
- Adding maximal contextual metadata to every chunk "just in case" and quietly diluting embedding precision
- Treating chunk size purely as a quality knob while ignoring its multiplicative effect on storage, index size, and cost at scale
