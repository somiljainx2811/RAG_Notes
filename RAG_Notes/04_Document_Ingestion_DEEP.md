# Deep Module 4 — Document Ingestion Pipelines

## 1. Moving backward in the pipeline

So far we've gone `Text → Embedding → Vector → Similarity → Nearest-neighbor search →
HNSW`. Now we move backward and ask: **how does a real-world document become the
clean, meaningful chunk that eventually gets embedded and retrieved?** This is where
many RAG systems quietly fail — not in the fancy retrieval algorithm, but here, at the
unglamorous beginning.

## 2. The real RAG pipeline starts with messy data

A production RAG system doesn't begin with embeddings — it begins with messy data:
```
                DATA SOURCES

 ┌────────┐  ┌────────┐  ┌────────┐
 │  PDF   │  │ DOCX   │  │  HTML  │
 └────┬───┘  └────┬───┘  └────┬───┘
      │           │           │
      └───────────┼───────────┘
                  ↓
          Document Ingestion
                  ↓
             Extraction
                  ↓
              Cleaning
                  ↓
            Transformation
                  ↓
               Chunking
                  ↓
              Metadata
                  ↓
              Embedding
                  ↓
             Vector Index
```
So the actual pipeline is: `Raw Data → Structured Knowledge → Searchable
Representation`.

## 3. Why ingestion is genuinely difficult

Suppose you receive `Company Employee Handbook.pdf`. It looks visually nice:
```
┌─────────────────────────────┐
│      EMPLOYEE HANDBOOK      │
│                             │
│  4.2 Paid Leave             │
│                             │
│  Employees receive 20 days  │
│  of annual paid leave...    │
│                             │
│  Table 4.1                  │
│  Department | Leave Days    │
│  Engineering | 20           │
│  HR          | 25           │
└─────────────────────────────┘
```
But the LLM never sees the page like a human does. A PDF may internally contain: text
blocks, coordinates, fonts, images, tables, headers, footers, columns, page numbers,
annotations — as *drawing instructions*, not structured text. The ingestion system has
to **reconstruct meaning** from this, which is a much harder problem than "read the
text."

## 4. Extraction is not the same as reading

Suppose the PDF visually contains:
```
Employee Leave Policy

Employees receive 20 days
of annual paid leave.
```
A naive extractor might return: *"Employee Leave Policy Employees receive 20 days of
annual paid leave."* — that's fine. But a **multi-column** document might become:
```
Column 1 text
Column 2 text
Column 1 continued
Column 2 continued
```
instead of the correct reading order:
```
Column 1
Column 1 continued

Column 2
Column 2 continued
```
The text is technically extracted — every character made it through — but the
**semantic structure is damaged**, because the reading order is now scrambled. This is
the first important lesson of this module: **text extraction can succeed while
information extraction fails.** A pipeline that only checks "did we get some text out"
will not catch this failure.

## 5. The ingestion pipeline, stage by stage

**Stage 1 — Discovery.** Find incoming data: files, APIs, databases, object storage,
web pages, message queues. For example, `s3://company-documents/` might contain
`contracts/`, `policies/`, `manuals/`, `engineering/`, `finance/`. The ingestion
service detects new files, modified files, deleted files.

**Stage 2 — File identification.** Before processing, determine what a file actually
is: `report.pdf`, `manual.docx`, `page.html`, `data.csv`, `image.png` — identify MIME
type, file format, encoding, size, language. This matters because processing differs
entirely by type: PDF → PDF parser, DOCX → document parser, HTML → DOM extraction,
CSV → tabular processing, Image → OCR/vision, Audio → transcription.

**Stage 3 — Parsing.** Now extract content. Conceptually: `PDF → Parser → Pages → Text
blocks, Tables, Images, Metadata`. For DOCX: `DOCX → Parser → Paragraphs, Headings,
Tables, Lists, Metadata`. For HTML: `HTML → DOM → Remove navigation → Extract
article/content`. **The goal isn't simply "get text" — the goal is to recover the
document's semantic structure.**

## 6. Why structure matters — a worked example

Imagine the source document is:
```
# Refund Policy

## Standard Customers
Customers can request refunds within 30 days.

## Enterprise Customers
Enterprise customers can request refunds within 90 days.
```
If we **preserve** the structure:
```
Document
 ├── Refund Policy
 │
 ├── Standard Customers
 │    └── 30 days
 │
 └── Enterprise Customers
      └── 90 days
```
we can later produce chunks that know which number belongs to which tier. If we
**destroy** the structure (flatten everything into one run of text):
```
Refund Policy Standard Customers Customers can request refunds within 30 days
Enterprise Customers Enterprise customers can request refunds within 90 days
```
we've made retrieval strictly harder — a naive chunk boundary could now easily attach
"90 days" to "Standard Customers" instead of "Enterprise Customers," which is exactly
Module 1's Failure #2 (bad chunking) made concrete.

## 7. Stage 4 — Cleaning, and its dangerous side

Raw extraction often contains garbage:
```
EMPLOYEE HANDBOOK
Page 1 of 87
Employee handbook Employee handbook Employee handbook
Employees receive...
Page 2 of 87
```
We may need to remove repeated headers, repeated footers, page numbers, navigation,
HTML boilerplate, tracking content, irrelevant formatting. **But be careful — cleaning
can also destroy useful information.** Suppose the original document says:
```
Version: 2026.04
Effective Date: April 1, 2026
```
A bad cleaning process might strip this as "metadata noise." But if the user later
asks *"What was the refund policy in January 2026?"*, this exact version/date
information determines which document is authoritative. **Cleaning isn't "delete
everything that looks unnecessary" — it's "remove noise while preserving meaning,"**
and those two things are not always easy to tell apart automatically.

## 8. Stage 5 — Normalization, and why it can't be universal

We may normalize whitespace, line breaks, Unicode, encoding, punctuation — e.g.
`"refund    policy"` → `"refund policy"`. But normalization must be **context-aware**.
For code:
```python
if x == 10:
    return True
```
whitespace (indentation) is semantically meaningful — collapsing it breaks the code.
For tables, `Product | Price | Quantity` — the structure (the pipe delimiters, the
column alignment) matters and shouldn't be casually stripped. **There is no universal
cleaning function that is correct for every data type.** A cleaning step tuned for
prose paragraphs can silently corrupt code blocks or tables sitting right next to that
prose in the same document.

## 9. Stage 6 — Structure detection

Instead of treating everything as plain text, detect: Title, Heading, Paragraph, List,
Table, Code, Quote, Footnote, Caption, Image, Section:
```
Document
│
├── Title
│
├── Section
│   ├── Heading
│   ├── Paragraph
│   ├── Table
│   └── Paragraph
│
└── Section
    ├── Heading
    └── List
```
This lets us build **structure-aware RAG** — chunking that respects the document's own
organization instead of blindly counting characters (the full chunking strategy
comparison is Module 5).

## 10. Now we reach chunking — the core tension

Suppose a document has 100 pages. We cannot embed the entire document as one vector
(recall Module 2's discussion of embeddings losing precision as they average over more
and more content). Instead: `100-page document → chunks → embeddings`. This creates
the difficult question that Module 5 answers in full: **how large should a chunk be?**

A beginner might say "every 500 tokens" — easy, but language isn't naturally divided
every 500 tokens. Consider:
```
Chunk 1: "The refund process requires customers to submit their request through
the portal. Requests must include the original order number and..."

Chunk 2: "...the customer's payment information. Refunds are processed within
five business days."
```
The semantic boundary (where one complete idea ends) can occur right in the middle of
a fixed-size chunk, splitting a single coherent fact across two chunks that neither
fully capture it.

## 11. Why chunking matters so much — the quality chain

```
Chunk quality → Embedding quality → Retrieval quality → Context quality → LLM answer quality
```
If chunking is poor: bad chunks → bad representations → bad retrieval → bad answer.
**No amount of prompting can completely fix missing evidence** — if the fact was never
in a coherent chunk, the LLM cannot cite it correctly no matter how the prompt is
written.

**Chunk too small** (e.g. 20 tokens): you might get *"Refunds are available..."*
without *"...within 30 days for standard customers."* The chunk loses context —
retrieval finds the sentence fragment, but the critical number is somewhere else
entirely.

**Chunk too large** (e.g. 10,000 tokens): each vector now represents a huge amount of
information. A query about "refund period" might retrieve a giant chunk also
containing shipping, billing, privacy, security, employee policies, legal terms — the
relevant signal becomes diluted, and the LLM receives lots of irrelevant context along
with the fact it actually needed.

```
              Chunk Size
                  │
       ┌──────────┼──────────┐
       ↓          ↓          ↓
     Small      Optimal     Large
       │          │          │
       ↓          ↓          ↓
 context loss  balance   noisy context
 fragmentation             ↓
                         expensive
```
There isn't one universally correct chunk size — it depends on document type,
embedding model, query type, language, retrieval method, context window, downstream
LLM, and (ultimately, decisively) **evaluation results on your own workload.**

## 12. Chunk overlap, worked through with real numbers

Suppose chunk size = 500 tokens, overlap = 100 tokens. Then:
```
Chunk 1: tokens 1–500
Chunk 2: tokens 401–900
Chunk 3: tokens 801–1300
```
```
Chunk 1
████████████████████
              ████████████████████
              Chunk 2
```
**Why overlap helps:** suppose the important sentence crosses a boundary — *"...
customers can request refunds within 30 days of the purchase..."* Without overlap:
`Chunk A: "customers can request refunds"`, `Chunk B: "within 30 days of the
purchase"` — neither chunk alone is useful. With overlap, at least one chunk likely
contains the full idea intact.

**But overlap has a real cost.** If you use 500-token chunks with 400-token overlap,
you're creating enormous duplication: storage ↑, embedding cost ↑, index size ↑,
retrieval candidates ↑, potential redundancy ↑. Overlap is another engineering
tradeoff, not a free quality improvement — this is exactly why Module 10's
deduplication step exists downstream, to clean up the redundancy overlap intentionally
introduces.

## 13. Semantic chunking

Instead of "every N tokens," chunk according to meaning:
```
# Refund Policy
## Standard Customers
[paragraphs...]
## Enterprise Customers
[paragraphs...]
```
becomes:
```
Chunk A: "Refund Policy — Standard Customers — [related paragraphs]"
Chunk B: "Refund Policy — Enterprise Customers — [related paragraphs]"
```
This often preserves meaning far better than blind token counting, because the
boundary is chosen by the document's own logical structure, not an arbitrary count.

## 14. Hierarchical chunking and parent-child retrieval

Instead of `Document → independent flat chunks`, maintain hierarchy:
```
Document
│
├── Section A
│   ├── Chunk A1
│   ├── Chunk A2
│   └── Chunk A3
│
├── Section B
│   ├── Chunk B1
│   └── Chunk B2
│
└── Section C
    ├── Chunk C1
    └── Chunk C2
```
Then retrieval can happen at different levels: `find relevant section → find relevant
child chunks`. This is the foundation of **parent-child retrieval**:
```
Parent: "Refund Policy — Standard Customers"
Children:
    Child 1 → eligibility
    Child 2 → refund period
    Child 3 → refund process
```
The small child chunk is excellent for precise retrieval matching. But when sending
context to the LLM, you might provide the larger *parent* for full context:
```
Search small chunk → Identify parent → Retrieve richer context → LLM
```
This is an important production technique that Module 9 builds out in full code.

## 15. Metadata — not a convenience, a correctness mechanism

Every chunk should generally carry metadata, e.g.:
```json
{
    "document_id": "policy_2026_04",
    "source": "refund_policy.pdf",
    "page": 17,
    "section": "Standard Customers",
    "document_type": "policy",
    "version": "2026.04",
    "department": "support",
    "language": "en"
}
```
Why? Because retrieval doesn't have to depend only on semantic similarity — you can
**filter** by `department = "support"`, or `version = "2026.04"`, or
`document_type = "policy"`. This turns plain vector search into **metadata-aware
retrieval**:
```
Query → Metadata filter → Vector similarity → Top K
```
For example, "What is the refund policy for enterprise customers?" might restrict
search to `document_type = policy, customer_type = enterprise` *before* performing
semantic retrieval — dramatically reducing irrelevant candidates before similarity
scoring even runs.

## 16. Hard filters vs soft ranking — a distinction worth internalizing

- **Hard filter** (`department != HR → completely excluded`) — use for
  non-negotiable requirements: tenant isolation, permissions, document status
  (active/archived).
- **Soft signal** (`department = HR → increases relevance but doesn't necessarily
  exclude others`) — use for preferences: freshness, source preference, topic
  proximity.

Confusing these two is a common design mistake — using a hard filter for something
that should be a ranking preference (over-restricts results unnecessarily), or a soft
signal for something that should be a hard filter (a security or correctness risk —
see next section).

## 17. Security metadata — never rely on vector similarity for access control

Suppose `Document A → Public`, `Document B → Finance`, `Document C → HR`, and the
current user is only allowed to see `Public + HR`. The retrieval system **must
enforce** that. You attach:
```json
{"permissions": {"groups": ["hr"], "classification": "internal"}}
```
and enforce authorization before context assembly.

**This is critical, worth restating as its own principle:** suppose an unauthorized
document happens to be highly semantically relevant to the query — `Query → Vector
search → Secret document ranks #1`. If you only use vector similarity for ranking, the
system can genuinely leak confidential information, because nothing about "high
cosine similarity" implies "this user is allowed to see it." **Security filtering must
be integrated into retrieval, or enforced immediately afterward — before the LLM ever
sees the content**, not applied as an optional post-hoc check.

## 18. Multi-tenancy

```
Tenant A
 ├── documents
 └── users

Tenant B
 ├── documents
 └── users
```
A query from Tenant A must **never** retrieve Tenant B's data. A typical metadata
filter is `tenant_id = current_tenant`, but this filter should be backed by strong
authorization controls at the infrastructure level, not treated as the only line of
defense — the same "never rely on similarity alone" principle from §17 applies here
too.

## 19. Connectors and the canonical document model

A **connector** is responsible for obtaining data from a specific source: S3, Google
Drive, SharePoint, Notion, Confluence, Git repositories, PostgreSQL, MongoDB, REST
APIs, internal CMS, file systems. The connector should produce a **standardized
document object**, e.g.:
```python
document = {
    "document_id": "...",
    "source": "sharepoint",
    "source_uri": "...",
    "content": "...",
    "mime_type": "application/pdf",
    "created_at": "...",
    "updated_at": "...",
    "metadata": {},
}
```
**Why normalize sources early?** Without normalization: `PDF parser → format A`,
`API connector → format B`, `database → format C` — everything downstream becomes
source-specific, which is bad architecture (every future stage needs a special case
per source type). Instead:
```
PDF ───────┐
HTML ──────┤
DOCX ──────┤
API ───────┤
Database ──┘
      ↓
Canonical Document Model
      ↓
Same downstream pipeline
```
This reduces complexity dramatically — chunking, embedding, and indexing code never
needs to know or care which connector originally produced a given document.

A useful internal model:
```python
class Document:
    id: str
    source: str
    source_uri: str
    title: str
    text: str
    mime_type: str
    created_at: datetime
    updated_at: datetime
    version: str
    metadata: dict
    permissions: dict
```

**Document-level vs chunk-level metadata** is a distinction worth being deliberate
about:
```
Document metadata: document_id, title, author, source, created_at, updated_at,
                    version, permissions
Chunk metadata:     chunk_id, document_id, page, section, heading, position, token_count
```
```
Document
   │
   ├── metadata
   │
   └── chunks
          │
          ├── metadata
          ├── metadata
          └── metadata
```
Chunk metadata typically *inherits* relevant document-level fields (permissions,
version) plus adds chunk-specific position/location info — get this inheritance wrong
and you can end up with chunks that "forget" which document's access rules they should
follow.

## 20. Document identity, versioning, and why it's a correctness mechanism

Here's a real production problem: suppose you have `refund_policy_2025.pdf` and
`refund_policy_2026.pdf`, both containing *"Refunds are available within 30 days,"*
but the 2026 version changed a different rule elsewhere. If you don't track
`document_id`, `version`, `effective_date`, you can accidentally retrieve **stale
information** with no way to tell it's stale. **Metadata is not just a convenience —
it can be a correctness mechanism.**

A robust ingestion pipeline tracks: `document_id`, `version`, `content_hash`,
`created_at`, `updated_at`, `effective_from`, `effective_until`, `source`. For example:
```
policy_123
version: 7
hash: abc123...
effective_from: 2026-04-01
```
If the source document changes: `new content → new hash → new ingestion version → new
embeddings → index update`. This prevents silent inconsistency between what's in the
index and what's actually current.

## 21. Idempotency — a major production concept

Imagine your ingestion worker processes `policy.pdf`, then crashes, then restarts. You
don't want `same document → embedded twice → duplicate chunks → duplicate vectors`.
Ingestion should be **idempotent**: processing the same input repeatedly should not
create unintended duplicate state. A common design:
```
content → hash → document identity → check existing version → process only if changed
```
This single design decision — check the hash before doing any expensive work — is
what makes crash recovery safe: rerunning ingestion after a crash simply re-checks
hashes and re-processes only what actually changed, rather than blindly re-embedding
everything and doubling your index.

## 22. The ingestion system, assembled

```
                     SOURCE
                       │
                       ▼
                File Discovery
                       │
                       ▼
                 File Identity
                       │
                       ▼
                    Parser
                       │
                       ▼
             Structure Extraction
                       │
                       ▼
                    Cleaning
                       │
                       ▼
                 Normalization
                       │
                       ▼
                   Chunking
                       │
                       ▼
                  Metadata
                       │
                       ▼
                  Embeddings
                       │
                       ▼
                 Vector Index
```
And wrapped around all of it: versioning, idempotency, validation, retries,
monitoring, dead-letter handling, access control — the operational concerns that turn
a script into a production system.

## 23. Special cases that break naive pipelines

**Tables.** `Plan | Monthly Cost | Users` with rows `Basic|$10|5`, `Pro|$50|20`,
`Enterprise|Custom|Unlimited` — if flattened badly into
`"Plan Monthly Cost Users Basic 10 5 Pro 50 20 Enterprise Custom Unlimited"`, the
relationship between columns becomes ambiguous. A simple question ("How many users are
included in Pro?") might still work by luck, but more complex questions ("Which plan
costs the least per user?") can fail outright. **Tables need specialized handling** —
Module 4's practical lab builds a table-aware serializer for exactly this reason.

**Images.** A PDF containing *"Figure 7: Architecture diagram"* — text extraction may
only give you the caption; the actual information is locked inside the image itself.
Ordinary text RAG cannot see it. This requires `PDF → Image extraction → OCR/vision
model → Image description/structured representation → Index` — the beginning of
multimodal RAG, a topic the full course explores later.

**Scanned PDFs.** A scanned PDF may contain only images, page after page, rather than
actual text — `PDF parser → almost no text`. This requires OCR: `OCR → recognized text
→ validation → chunking`. But **OCR introduces its own errors** — "30 days" could
become "80 days," which is catastrophic for a policy document (this is literally
Module 1's Failure #1, traced back to its actual root cause). Production ingestion for
scanned documents needs OCR confidence scoring, validation, human review for
low-confidence extractions, and document-specific rules.

## 24. Quality gates — don't blindly embed everything you ingest

This is a powerful architecture principle: add **validation** before chunking, not
just at the very end:
```
Extracted document
        ↓
Validation
        ↓
Is text present?
        ↓
Is language expected?
        ↓
Is extraction quality acceptable?
        ↓
Are tables preserved?
        ↓
Are sections detected?
        ↓
Pass → Chunk
```
If validation fails: `→ Quarantine → Retry / alternate parser / human review`. This
turns "garbage in, garbage out" from a silent failure into a *visible, actionable*
one — a document that failed extraction gets flagged and fixed, instead of silently
polluting your index with corrupted content that will produce confidently wrong
answers for months before anyone notices.

## 25. How quality propagates through the whole system

Think of the entire system as a chain of multipliers (not a literal formula, but a
genuinely useful mental model):
```
Q_final ≈ Q_data × Q_parsing × Q_chunking × Q_embedding × Q_retrieval × Q_generation
```
If any one stage is terrible, downstream components **cannot fully compensate**. A
perfect LLM + perfect HNSW index + perfect reranker cannot recover information that
was never correctly extracted from the PDF in the first place. This is the single most
important takeaway of this module: **RAG quality begins before retrieval.** Many
engineers immediately optimize the LLM, the prompt, or the vector database, while
ignoring data quality, parsing, structure, chunking, metadata, and versioning — but
your system is only ever as good as the knowledge representation you feed into
retrieval.

## 26. The complete architecture, connecting Modules 1–4

```
                     RAW KNOWLEDGE
                          │
          ┌───────────────┼────────────────┐
          ↓               ↓                ↓
         PDF             DOCX             HTML
          │               │                │
          └───────────────┼────────────────┘
                          ↓
                     INGESTION
                          ↓
                       PARSING
                          ↓
                  STRUCTURE EXTRACTION
                          ↓
                       CLEANING
                          ↓
                     CHUNKING
                          ↓
                      METADATA
                          ↓
                    EMBEDDING MODEL
                          ↓
                       VECTORS
                          ↓
                    HNSW / ANN INDEX
                          │
USER ──→ QUERY ────────────┘
          ↓
      QUERY EMBEDDING
          ↓
       RETRIEVAL
          ↓
       RERANKING
          ↓
      CONTEXT
          ↓
         LLM
          ↓
       ANSWER
```

## 27. Your engineering challenge (think through this before the practical lab)

You're building a company knowledge assistant. You receive 10,000 PDFs, 2,000 DOCX
files, 5 million HTML pages. The data contains English, Hindi, tables, images, scanned
documents, old versions, duplicate documents, confidential documents. Your ingestion
system needs to answer, concretely, not hand-wavingly:
```
Which parser should process each document?
How do we detect duplicate files?
How do we detect changed files?
How do we preserve document structure?
How should tables be represented?
How should scanned PDFs be handled?
How should multilingual content be handled?
How should documents be chunked?
How much overlap should we use?
What metadata should every chunk carry?
How do we prevent stale documents from being retrieved?
What happens if embedding generation fails?
What happens if 100,000 documents arrive simultaneously?
How do we retry failed documents?
How do we prevent duplicate indexing?
```
These questions are the actual beginning of production RAG engineering — not "which
vector database," but this list.

---

## Practical Lab 4 — A Structure-Aware, Idempotent Ingestion Pipeline
**MODEL:** none required · builds on Module 3's `ingest.py`

> This lab splits what was a single conceptual block in the theory into three real
> files, following the same "one feature = one file" rule from
> `00_PROJECT_STRUCTURE.md`. Cramming the document model, structure detection, and
> quality gates into `ingest.py` directly would make that file untestable as a whole —
> by the end of this lab you'll be able to run `python tests/test_document_model.py`
> without needing a working Chroma connection at all.

**0. New source data layout.** Before writing any code, create:
```
local_rag_lab/
└── data/
    ├── knowledge.txt              # from Module 1 — leave as-is
    └── documents/                 # new folder, this module
        ├── incoming/               # raw files land here, untouched
        └── quarantine/             # files that failed validate_extraction() land here
```
**Why a separate `quarantine/` folder instead of just logging an error and moving
on?** Because §24's "turn silent corruption into a visible, actionable failure"
principle needs an actual place for the failure to be visible — a document that
fails validation but stays in `incoming/` will just get silently retried (and
silently fail again) on every future ingestion run unless something moves it out of
the normal flow. A quarantine folder makes "12 documents are currently stuck and
need a human to look at them" a `ls data/documents/quarantine/` away, not something
buried in a log file nobody reads.

### 4.1 — `src/document_model.py` (new file)

```python
# FILE: src/document_model.py
# STATUS: new file. Holds ONLY the data model and format-specific extraction —
# no chunking, no validation, no embedding. Keeping this file single-purpose means
# you can add a new source format later (Module 18's connectors) by touching only
# this file, nothing downstream.
```
```python
from dataclasses import dataclass, field

@dataclass
class Document:
    id: str
    source: str
    source_uri: str
    title: str
    text: str
    mime_type: str
    version: str = "1"
    metadata: dict = field(default_factory=dict)
    permissions: dict = field(default_factory=dict)

def extract(path: str) -> Document:
    if path.endswith(".pdf"):
        text = extract_pdf(path)          # e.g. pdfplumber / PyMuPDF
    elif path.endswith(".docx"):
        text = extract_docx(path)         # e.g. python-docx
    elif path.endswith(".html"):
        text = extract_html(path)         # e.g. BeautifulSoup, strip nav/footer tags
    else:
        text = open(path, encoding="utf-8").read()

    return Document(
        id=path, source="local_fs", source_uri=path,
        title=path.rsplit("/", 1)[-1], text=text,
        mime_type=path.rsplit(".", 1)[-1],
    )
```
This mirrors the canonical document model from §19 — notice `id` is set to the file
path for now, a placeholder you'll replace with a real stable `document_id` scheme
in Module 18 once documents can have multiple versions.

### 4.2 — `src/extraction_pipeline.py` (new file)

```python
# FILE: src/extraction_pipeline.py
# STATUS: new file. Everything that happens to a Document AFTER extract() but BEFORE
# chunking lives here: hashing, structure detection, table handling, and the quality
# gate. Separated from document_model.py because these are pipeline STAGES, not
# properties of a document.
```
```python
import hashlib
import re

def content_hash(text: str) -> str:
    """Idempotent hashing (§21) — lets should_reprocess() skip unchanged documents
    on every future ingestion run, not just this one."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def should_reprocess(doc_id: str, new_text: str, existing_hashes: dict) -> bool:
    new_hash = content_hash(new_text)
    old_hash = existing_hashes.get(doc_id)
    return old_hash != new_hash

def detect_structure(text: str) -> list[dict]:
    """Restores the heading/section hierarchy (§6, §9) so the chunker can respect
    section boundaries instead of blindly counting characters."""
    heading_pattern = re.compile(r"^(#{1,3}\s+.+|[A-Z][A-Za-z ]{3,60}:?)$", re.MULTILINE)
    sections, last_end, current_heading = [], 0, "Introduction"
    for match in heading_pattern.finditer(text):
        body = text[last_end:match.start()].strip()
        if body:
            sections.append({"heading": current_heading, "body": body})
        current_heading = match.group().strip("# ").rstrip(":")
        last_end = match.end()
    tail = text[last_end:].strip()
    if tail:
        sections.append({"heading": current_heading, "body": tail})
    return sections

def flatten_table_row(headers: list[str], row: list[str], subject_col: int = 0) -> str:
    """Table-safe serialization (§23) — converts each row into a standalone sentence
    BEFORE it reaches the chunker, so a chunk boundary can never silently split a
    row from its column headers.
    Example: headers=["Plan","Monthly Cost","Users"], row=["Pro","$50","20"]
             -> "For Pro, Monthly Cost is $50, Users is 20."
    """
    subject = row[subject_col]
    facts = [f"{headers[i]} is {row[i]}" for i in range(len(row)) if i != subject_col]
    return f"For {subject}, " + ", ".join(facts) + "."

def validate_extraction(text: str) -> tuple[bool, str]:
    """The quality gate (§24) — turns silent corruption into a visible, actionable
    failure instead of letting garbage text silently reach the chunker and embedder."""
    if len(text.strip()) < 20:
        return False, "extraction produced almost no text (possible scanned PDF)"
    if text.count("\ufffd") > 5:
        return False, "encoding corruption detected"
    alpha_ratio = sum(c.isalpha() for c in text) / max(len(text), 1)
    if alpha_ratio < 0.3:
        return False, "text looks mostly non-alphabetic (possible extraction garbage)"
    return True, "ok"
```

### 4.3 — `src/ingest.py` (edits the file from Module 3)

```python
# FILE: src/ingest.py
# STATUS: edits the file from Module 3 — replace its body with the version below,
# which now calls into document_model.py and extraction_pipeline.py instead of
# reading data/knowledge.txt directly
```
```python
import os
import shutil
import chromadb
from sentence_transformers import SentenceTransformer
from chunker import chunk_text
from document_model import extract
from extraction_pipeline import content_hash, should_reprocess, detect_structure, validate_extraction

INCOMING_DIR = "data/documents/incoming"
QUARANTINE_DIR = "data/documents/quarantine"
DB_PATH = "vector_db/chroma"

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection("knowledge")
model = SentenceTransformer("all-MiniLM-L6-v2")

def load_existing_hashes() -> dict:
    existing = collection.get(include=["metadatas"])
    return {m["document_id"]: m["content_hash"] for m in existing["metadatas"] if m.get("document_id")}

def ingest_file(path: str, existing_hashes: dict):
    doc = extract(path)
    valid, reason = validate_extraction(doc.text)
    if not valid:
        os.makedirs(QUARANTINE_DIR, exist_ok=True)
        shutil.move(path, os.path.join(QUARANTINE_DIR, os.path.basename(path)))
        print(f"QUARANTINED {path}: {reason}")
        return

    if not should_reprocess(doc.id, doc.text, existing_hashes):
        print(f"SKIPPED {path} (unchanged, content hash matches)")
        return

    sections = detect_structure(doc.text)
    chunks, metadatas = [], []
    for section in sections:
        section_chunks = chunk_text(section["body"], 500)
        for i, chunk in enumerate(section_chunks):
            chunks.append(f"{section['heading']}\n{chunk}")
            metadatas.append({
                "document_id": doc.id, "source": doc.source_uri,
                "heading": section["heading"], "content_hash": content_hash(doc.text),
                "chunk_index": i,
            })

    if not chunks:
        return
    embeddings = model.encode(chunks, normalize_embeddings=True).tolist()
    ids = [f"{doc.id}::chunk-{i}" for i in range(len(chunks))]
    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    print(f"INGESTED {path}: {len(chunks)} chunks")

if __name__ == "__main__":
    existing_hashes = load_existing_hashes()
    for filename in os.listdir(INCOMING_DIR):
        ingest_file(os.path.join(INCOMING_DIR, filename), existing_hashes)
```
Notice `collection.upsert(...)` instead of `collection.add(...)` from Module 3 —
this single change is what makes re-running `ingest.py` on an unchanged corpus safe
rather than duplicating every chunk; `add()` always inserts, `upsert()` inserts-or-
replaces by ID, which is what idempotent ingestion (§21) actually requires.

### 4.4 — `tests/test_extraction_pipeline.py` (new file)

```python
# FILE: tests/test_extraction_pipeline.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from extraction_pipeline import validate_extraction, flatten_table_row, detect_structure

def test_rejects_near_empty_text():
    valid, reason = validate_extraction("   \n  ")
    assert not valid and "almost no text" in reason

def test_accepts_normal_text():
    valid, reason = validate_extraction("This is a perfectly normal paragraph of text.")
    assert valid

def test_table_row_flattening():
    result = flatten_table_row(["Plan", "Monthly Cost", "Users"], ["Pro", "$50", "20"])
    assert result == "For Pro, Monthly Cost is $50, Users is 20."

def test_structure_detection_preserves_headings():
    text = "Introduction\nSome intro text.\n\nRefund Policy\nRefunds are allowed."
    sections = detect_structure(text)
    headings = [s["heading"] for s in sections]
    assert "Refund Policy" in headings

if __name__ == "__main__":
    test_rejects_near_empty_text()
    test_accepts_normal_text()
    test_table_row_flattening()
    test_structure_detection_preserves_headings()
    print("All extraction pipeline tests passed.")
```
Run this **before** wiring anything into `ingest.py` for real — per Module 1's habit,
confirm each piece works in isolation first.

**4.5. Corruption test — do this, don't skip it.** Deliberately mangle one fact in a
test document in `data/documents/incoming/` (change "30 days" to "80 days" mid-file,
simulating an OCR error) and run `python src/ingest.py`, then query through your full
pipeline. Confirm the system confidently repeats the wrong number with no warning.
This is Module 1's Failure #1, reproduced by your own hands — and it should make the
case for the quality gate viscerally, not just theoretically. (Note this test is
about *semantic* corruption a hash-and-alpha-ratio gate cannot catch — it's there to
show you the *limits* of `validate_extraction()`, not a bug in it.)

**4.6. Idempotency test.** Run `python src/ingest.py` twice on the same unchanged
files in `incoming/` and confirm the chunk/vector count in your database does **not**
double (check via `collection.count()`). Then change one line in a source file and
run again — confirm only that document's chunks get re-embedded (`SKIPPED` printed
for everything else), not the entire corpus.

**4.7. Quarantine test.** Drop a nearly-empty or garbage-text file into
`data/documents/incoming/` and run ingestion — confirm it ends up in
`data/documents/quarantine/` with a printed reason, and confirm it does **not**
appear anywhere in query results.

**4.8. Access-control test (preview of the full course's security track, worth doing
now).** Add a `permissions: {"groups": ["hr"]}` field to one test document's metadata,
and write a `search(query, user_groups)` wrapper in `query.py` that filters *before*
returning results — not after. Confirm a user without the `"hr"` group never sees
that document, even when it's the most semantically relevant result for their query.
This is the hands-on version of §17's warning.

---

## Checkpoint
- [ ] Can list at least 6 source formats a production RAG ingestion pipeline must handle
- [ ] Can explain, with the multi-column example, why extraction can succeed while information extraction fails
- [ ] Understands why a canonical document representation matters before chunking
- [ ] Can explain why table flattening into plain text is dangerous, and demonstrate one fix
- [ ] Has ingestion code that attaches heading/section metadata to every chunk
- [ ] Can explain hard filters vs soft ranking with an example of each
- [ ] Understands why access-control metadata must be attached at ingestion, not retrieval time, and why vector similarity alone must never gate access
- [ ] Has a working idempotent ingestion pipeline that skips unchanged documents on re-run

## Common mistakes
- Treating all documents as flat plain text and losing table/structure semantics
- Over-cleaning text and destroying structural cues chunking needs later
- Not versioning ingested documents — silent re-ingestion drift is very hard to debug later
- Forgetting that a "confidently wrong" answer is very often an ingestion bug, not an LLM bug
- Using vector similarity as the *only* access-control mechanism — a real information-leak risk, not a theoretical one
- Skipping idempotency — a crashed-and-restarted ingestion job silently duplicating your entire index
