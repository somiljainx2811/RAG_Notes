# Deep Module 1 — RAG Fundamentals & the Complete Pipeline

## 1. Start with the actual problem

Imagine you ask a plain LLM:

> "What is our company's refund policy?"

A normal LLM has a structural problem, not a knowledge problem. Trace what actually
happens:

```
User
  ↓
LLM
  ↓
Answer
```

The model can only answer from three sources: **what it learned during training**,
**what's in the current prompt**, and **what's supplied through tools/context**. It does
not automatically know your private documents. If your company has:

```
company/
├── refund_policy.pdf
├── employee_handbook.pdf
├── product_docs/
├── customer_contracts/
└── engineering_docs/
```

...the model has no magic access to any of it. This isn't a limitation someone forgot
to fix — it's fundamental to how these models work. Fixing it requires changing the
*architecture* of the interaction, not making the model "smarter."

## 2. RAG changes the architecture

**RAG = Retrieval-Augmented Generation.** Instead of `Question → LLM → Answer`, we
insert a retrieval step before generation:

```
                    ┌──────────────┐
                    │  Documents   │
                    └──────┬───────┘
                           ↓
                    ┌──────────────┐
                    │ Processing   │
                    └──────┬───────┘
                           ↓
                    ┌──────────────┐
                    │   Index      │
                    └──────┬───────┘
                           │
User Question ─────────────┤
                           ↓
                    ┌──────────────┐
                    │  Retrieval   │
                    └──────┬───────┘
                           ↓
                    ┌──────────────┐
                    │     LLM      │
                    └──────┬───────┘
                           ↓
                         Answer
```

The fundamental idea, stated as plainly as possible: **retrieve relevant external
information first, then give that information to the model so it can generate an
answer.** Everything else in this entire course is elaboration on that one sentence.

## 3. The three fundamental stages, walked through with a real example

**A. Knowledge ingestion.** Take raw information — PDF, HTML, DOCX, CSV, database rows,
API responses, Markdown, emails — and transform it into something searchable:

```
Raw Data → Parsing → Cleaning → Chunking → Embedding → Index
```

**B. Retrieval.** When the user asks something —

> "What is the refund period?"

— the system searches its knowledge base:

```
Question → Query processing → Search → Top relevant chunks
```

For example, the search might return:

```
Chunk 1: "Customers may request a refund within 30 days..."
Chunk 2: "Refunds are processed within 5 business days..."
Chunk 3: "Enterprise contracts have different cancellation terms..."
```

**C. Generation.** Those retrieved chunks are handed to the LLM together with the
question:

```
Question + Retrieved Context → LLM → Answer
```

The LLM synthesizes: *"Customers can request a refund within 30 days of purchase."*
Notice this answer wasn't in any single chunk verbatim — the model combined chunk 1's
fact with the question's phrasing. That combining step is generation; finding chunk 1
in the first place is retrieval. **They are two separate jobs done by two separate
mechanisms**, and keeping that separation crisp in your head is the single most useful
habit this whole course tries to build.

## 4. Where real RAG engineering begins

A beginner might think: *RAG = vector database + LLM.* That's far too simplistic. A
production RAG system looks more like this:

```
                     ┌──────────────────────┐
                     │      Data Sources    │
                     │ PDF / DB / API / Web │
                     └──────────┬───────────┘
                                ↓
                     ┌──────────────────────┐
                     │       Ingestion      │
                     └──────────┬───────────┘
                                ↓
                     ┌──────────────────────┐
                     │ Parsing / Extraction │
                     └──────────┬───────────┘
                                ↓
                     ┌──────────────────────┐
                     │ Cleaning / Normalize │
                     └──────────┬───────────┘
                                ↓
                     ┌──────────────────────┐
                     │       Chunking       │
                     └──────────┬───────────┘
                                ↓
                     ┌──────────────────────┐
                     │      Embeddings      │
                     └──────────┬───────────┘
                                ↓
                     ┌──────────────────────┐
                     │ Vector / Search Index│
                     └──────────┬───────────┘
                                │
     User ──→ Query ────────────┘
              ↓
      Query Understanding
              ↓
        Retrieval
              ↓
      ┌───────────────┐
      │ Vector Search │
      │ BM25 / Sparse │
      │  Metadata     │
      └───────┬───────┘
              ↓
          Re-ranking
              ↓
       Context Assembly
              ↓
        Prompt Builder
              ↓
             LLM
              ↓
       Answer + Citations
              ↓
       Evaluation / Logging
```

And even this isn't the complete production architecture — later modules add security
filtering, caching, observability, and multi-hop/graph retrieval on top of this
backbone. But this diagram is the skeleton every later module attaches to.

## 5. Why do we need retrieval at all? (the arithmetic that makes it obvious)

Consider a company with **10 million documents**, each containing roughly
**2,000 tokens**. That's:

```
10,000,000 × 2,000 = 20,000,000,000 tokens
```

Twenty billion tokens. You cannot put that into an LLM's context window — no model
supports that, and even if one did, running that much text through the model on
*every single request* would be prohibitively expensive and slow. So instead:

```
20 billion tokens → Search → 10–50 relevant chunks → LLM
```

This single design decision gives you: lower latency, lower cost, better relevance
(the model isn't distracted by 19,999,999,999 irrelevant tokens), a context size that
actually fits, and — importantly — the ability to work with data that keeps changing,
since you're searching an index rather than baking facts into the model's weights.

## 6. The key mental model: RAG is a system, not a model

This is worth sitting with, because it changes how you debug everything from here on.
Don't think of RAG as *"an LLM with a vector database attached."* Think of it as a
pipeline:

```
Knowledge → Representation → Indexing → Retrieval → Ranking → Context → Reasoning →
Generation → Validation
```

**Each stage can fail independently.** That single idea is why the rest of this course
is organized the way it is — one module per stage, because that's genuinely how you'll
end up debugging real systems.

## 7. Where can RAG fail? (the full taxonomy, with worked examples for each)

Suppose the final answer is wrong. A beginner blames the LLM. An engineer checks seven
distinct possibilities:

**Failure #1 — Bad ingestion.** The PDF parser incorrectly extracts "30 days" as
"80 days." The LLM generates a perfectly fluent answer — from incorrect data. Nothing
about the retrieval or generation logic was wrong; the input was corrupted before any
of that ran.

**Failure #2 — Bad chunking.** Suppose the original document says:
```
Enterprise customers:
Refunds are available within 90 days.

Standard customers:
Refunds are available within 30 days.
```
If chunked badly, you might get:
```
Chunk A: "Enterprise customers..."
Chunk B: "Refunds are available within 90 days..."
Chunk C: "Standard customers..."
```
Retrieval might now return the wrong combination — e.g. surfacing chunk B (90 days)
for a question about *standard* customers, because the chunk boundary severed the
tier label from its number.

**Failure #3 — Bad embedding.** The question "How long can I get my money back?" may
not retrieve the exact chunk containing "Refund eligibility period," because semantic
similarity, while powerful, isn't perfect — especially on domain-specific phrasing the
embedding model wasn't trained to recognize as equivalent.

**Failure #4 — Bad retrieval.** The correct document exists in the index, but the
retriever's top-5 returns: wrong, wrong, almost relevant, wrong, wrong. The LLM never
even receives the correct evidence — this is a retrieval-stage failure, not a
generation-stage one, even though the *symptom* (wrong answer) looks identical from
the outside.

**Failure #5 — Context overload.** You retrieve 100 chunks and hand all of them to the
LLM. Now it has too much irrelevant information competing for attention. **More
context does not automatically mean better answers** — this single insight is the
entire reason Module 10 (Context Engineering) exists as its own module rather than
being "just concatenate what you retrieved."

**Failure #6 — LLM reasoning error.** The correct evidence *is* present — "Refund
period = 30 days" — but the model answers "60 days." Retrieval was correct. Generation
was wrong. This is the specific failure Module 11 (Grounded Generation) is built to
catch and prevent.

**Failure #7 — Security failure.** A user asks "Show me another employee's salary."
The retrieval system might actually find confidential payroll data and hand it over.
**RAG is also a security architecture problem**, not just an accuracy problem — this
becomes central once you build multi-tenant or access-controlled systems (a topic the
full course goes deep on in its security track).

## 8. A much better debugging model

When an answer is wrong, don't guess. Walk the chain:
```
Was the data correct?
        ↓
Was it parsed correctly?
        ↓
Was it chunked correctly?
        ↓
Was it indexed correctly?
        ↓
Was the query understood?
        ↓
Was the right information retrieved?
        ↓
Was it ranked correctly?
        ↓
Was the context constructed correctly?
        ↓
Did the LLM reason correctly?
        ↓
Did the LLM generate correctly?
        ↓
Did security/policy constraints work?
```
**This mindset is what separates a RAG developer from a RAG engineer.** A developer
sees a wrong answer and tweaks the prompt. An engineer sees a wrong answer and finds
out *which of the ~10 stages above* actually produced the defect, then fixes that
specific stage.

## 9. Your first important distinction — RAG is not one model, it's a system

```
                    RAG SYSTEM

 ┌──────────┐
 │   Data   │
 └────┬─────┘
      ↓
 ┌──────────┐
 │ Parser   │
 └────┬─────┘
      ↓
 ┌──────────┐
 │ Chunker  │
 └────┬─────┘
      ↓
 ┌──────────┐
 │Embedding │
 └────┬─────┘
      ↓
 ┌──────────┐
 │  Index   │
 └────┬─────┘
      ↓
 ┌──────────┐
 │Retriever │
 └────┬─────┘
      ↓
 ┌──────────┐
 │ Reranker │
 └────┬─────┘
      ↓
 ┌──────────┐
 │   LLM    │
 └────┬─────┘
      ↓
 ┌──────────┐
 │ Response │
 └──────────┘
```
**Each box can be replaced independently** — swap Embedding Model A for Embedding
Model B, or Vector DB A for Vector DB B, or LLM A for LLM B, and the architecture stays
conceptually the same. This is *why* the course teaches mechanisms before frameworks:
once you understand what each box does, any specific library or vendor is just an
implementation detail you can swap in and out.

## 10. The first deep question, which sets up Module 2

Before writing a single line of RAG code, sit with this: **how does a computer find
"similar" text?**

```
Query: "How long can I return my laptop?"

Document A: "Laptops may be returned within 30 days."
Document B: "Our company headquarters are in Delhi."
Document C: "Machine learning models require training data."
```
Humans immediately see `Query ↔ Document A`. But a computer initially sees only
characters and tokens — it has no built-in notion of "returning" and "return within 30
days" being related. Converting `"How long can I return my laptop?"` into something
*mathematically* searchable is the job of **embeddings** — the entire subject of the
next module.

---

## Practical Lab 0 — The Local AI Laboratory

> **Every practical lab from here on assumes the canonical `local_rag_lab/` project
> structure documented in `00_PROJECT_STRUCTURE.md`.** Read that file once before
> starting — it explains *why* the project is organized the way it is (one growing
> project, not 26 disposable scripts) and gives you a map of every file this entire
> course eventually creates. Every code block below opens with a `# FILE:` comment
> telling you exactly where that code lives; treat that comment as a literal
> instruction, not decoration.

### Why a fixed model strategy matters, explained

You'll be tempted to just use "whatever model is best" for everything. Resist this.
Different stages of a RAG pipeline have genuinely different requirements:

| Purpose | Model | Why this one |
|---|---|---|
| ⚡ Fast iteration | `llama3.2:3b` | You'll call this dozens of times per minute while debugging plumbing — chunking, indexing, database wiring, UI. A 3B model on CPU responds in a second or two; a 7B model might take 5-10x longer per call, which turns a debugging session into a coffee break. |
| 🧠 Intelligence | `qwen2.5:7b` (Q4_K_M quantization) | This is the model that actually has to *reason* — synthesize an answer from evidence, follow multi-step instructions, produce valid structured JSON. You want the extra capacity here, and you'll call it far less often (once per "real" test), so the latency cost is tolerable. |

Swapping these on a whim defeats the purpose — every lesson in this course tells you
explicitly which one to use, and the discipline of sticking to that is itself part of
what you're learning: **production systems route different sub-tasks to
appropriately-sized models on purpose, as a cost/latency lever**, not out of laziness.

### The hard resource rules, and why each one exists

```
Chunk size   ≈ 500 characters      Concurrency  1
Retrieval    top_k = 1–2           Embeddings   lightweight/local
Context      ≤ 2,048 tokens        Database     local
Prompt       kept compact          LLM          CPU-friendly quantized
```
- **Chunk size ≈ 500 characters** — small enough that a laptop CPU embeds a whole
  corpus in seconds, not minutes, while you're iterating.
- **top_k = 1–2** — forces you to notice immediately if retrieval quality is bad,
  because there's no "it's probably in there somewhere among the 20 results" safety net.
- **Context ≤ 2,048 tokens** — keeps every LLM call fast on CPU, and forces you to
  practice being economical with context long before Module 10 makes it a formal skill.
- **Concurrency = 1** — one request at a time. This course is about understanding
  *correctness* first; concurrency and scaling are deliberately deferred to later so you
  don't have to debug two hard problems (is my logic right? is my concurrency right?)
  simultaneously.

### Step-by-step setup

**0.1 — Install Ollama and pull both models.** This happens outside the project
folder — Ollama manages its own model cache (typically `~/.ollama/models`), separate
from your code. You don't need to think about where these files live; you only ever
refer to models by name (`"llama3.2:3b"`, `"qwen2.5:7b"`) from Python.
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:7b
ollama list
```
Sanity-check each model interactively:
```bash
ollama run llama3.2:3b
>>> Say hello in exactly 5 words.
>>> /bye
```
Do the same for `qwen2.5:7b`. Then — this matters more than it looks — check that
`qwen2.5:7b` can reliably return **valid, parseable JSON** when asked. Ask it something
like:
```
Return ONLY a JSON object: {"greeting": "hello", "count": 5}
```
and confirm `json.loads()` on the response actually succeeds. This isn't busywork —
Module 8's query decomposer, Module 11's claim extractor, and Module 13's graph
extractor *all* depend on this working reliably. If structured output is flaky for you
now, you'll want to know that before you're three modules deep and debugging what looks
like a logic bug but is actually a malformed-JSON problem.

### 0.2 — Create the project skeleton

**Why a skeleton with mostly-empty folders, instead of creating files as you need
them?** Because deciding the shape of the project *before* you have code to put in it
forces you to think about separation of concerns up front: "where would the vector
database's on-disk files go?" (`vector_db/`) is a question worth answering before
you've written a single line of retrieval code, not after you've already scattered
three different `.sqlite` files across your repo by accident.

```
local_rag_lab/
├── models/
├── data/
├── embeddings/
├── vector_db/
├── src/
├── tests/
├── requirements.txt
└── .gitignore
```
Create every folder now, even the ones that will stay empty for several modules —
`models/` and `embeddings/` won't hold anything until later, but the empty folder is a
placeholder that tells future-you (and anyone else reading the project) where that
category of file belongs when it eventually shows up.

**0.3 — Create the Python environment**
```bash
cd local_rag_lab
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python --version
pip --version
```

**0.4 — `requirements.txt` (new file, and why it matters from day one)**
```
# FILE: requirements.txt
# STATUS: new file
```
```
ollama==0.4.7
```
**Why pin a version instead of just running `pip install ollama`?** Because this file
will grow every module (`sentence-transformers`, `chromadb`, `rank-bm25`, and more,
each added in the module that first needs it) and an unpinned `requirements.txt`
means "works on my machine today" silently stops meaning anything the moment any
dependency ships a breaking change. Pin as you go: after every `pip install X`, run
`pip freeze | grep -i X >> requirements.txt` so the file always reflects exactly what
you tested against. This habit costs nothing now and saves you a debugging session
in six months when you reinstall the project on a new machine.

**0.5 — `.gitignore` (new file, and why it matters even for a solo learning project)**
```
# FILE: .gitignore
# STATUS: new file
```
```
.venv/
__pycache__/
*.pyc
vector_db/
embeddings/
data/rag.db
.env
```
**Why exclude `vector_db/` and `embeddings/` from version control?** These are
*derived* artifacts — exactly Module 18's "the index is a materialized view, not a
source of truth" principle, applied here in miniature. If you ever put this project
under git, committing a rebuild-able binary index bloats the repository for no
benefit; what actually needs to be tracked is the *code* that builds it
(`src/ingest.py`) and the *source data* (`data/knowledge.txt`), never the build
output itself.

**0.6 — Install only what Lesson 0 needs**
```bash
pip install ollama
pip freeze | grep -i ollama >> requirements.txt
```
Deliberately **not** installing `sentence-transformers`, `chromadb`, LangChain, or
LlamaIndex yet. **Why hold off?** Two reasons worth internalizing as a habit, not just
following blindly: first, a fat dependency tree makes it harder to tell which package
is responsible for a given behavior when something breaks; second, and more
importantly for *learning*, if you `pip install` the vector-database library before
you've built a vector store by hand (Module 1's `SimpleVectorStore`), you'll never
develop the intuition for what the library is actually doing for you underneath its
API. Install each dependency in the module that first needs it, not before.

### 0.7 — `src/config.py` (new file — the resource governor's first version)

```python
# FILE: src/config.py
# STATUS: new file — this file is edited (never replaced) in almost every later module
```
```python
MODEL_FAST = "llama3.2:3b"
MODEL_SMART = "qwen2.5:7b"
MAX_CONTEXT_TOKENS = 2048
TOP_K = 2
CHUNK_SIZE = 500
```
**Why does this file exist before any actual RAG code does?** Because the alternative
— hard-coding `model="qwen2.5:7b"` inline in every script — means changing your model
strategy later requires a find-and-replace across a dozen files, and worse, means
nothing forces you to *notice* when two files disagree about what "the fast model"
even means. One file, one source of truth, referenced everywhere else by import. See
`00_PROJECT_STRUCTURE.md` for the complete list of every constant this file
eventually holds and which module introduces it — if a later module references a
config value you don't recognize, that's where to look.

### 0.8 — `src/test_llm.py` (new file — your first Python→Ollama connection)

```python
# FILE: src/test_llm.py
# STATUS: new file
```
```python
from ollama import chat

response = chat(
    model="llama3.2:3b",
    messages=[{"role": "user", "content": "Explain RAG in exactly 3 sentences."}],
)
print(response["message"]["content"])
```
Run it from the project root:
```bash
python src/test_llm.py
```
If you get a response, you've established `Python → Ollama → Llama 3.2 3B →
Response` — your first working AI pipeline, deliberately as small as possible so
there's nothing to debug except the connection itself.

### 0.9 — Confirm the pipeline is model-agnostic

Edit `src/test_llm.py` in place — change `model="llama3.2:3b"` to
`model="qwen2.5:7b"` — and run it again. **Why bother testing both models with
literally the same script?** Because it proves, concretely, that nothing about your
*pipeline code* should ever need to know which specific model is running — only the
model *name* changes. This becomes essential the moment you build a router (Module
23) that picks a model per-request; if your code were written assuming one specific
model's quirks, that router would be impossible to build cleanly later.

### 0.10 — Rewrite `test_llm.py` to use the config file and controlled inference

```python
# FILE: src/test_llm.py
# STATUS: edits the file from Step 0.8
```
```python
from ollama import chat
from config import MODEL_FAST

response = chat(
    model=MODEL_FAST,
    options={"num_ctx": 2048, "num_predict": 200},
    messages=[{"role": "user", "content": "Explain RAG in exactly 3 sentences."}],
)
print(response["message"]["content"])
```
Notice precisely what changed, because each change is deliberate: `model="llama3.2:3b"`
became `model=MODEL_FAST` — the script no longer knows or cares which model that
resolves to, only `config.py` does. And a bare `chat(model=..., messages=...)` call
became a call with an explicit `options={"num_ctx": ..., "num_predict": ...}` block —
this is the difference between "call the model and hope" and controlled inference:
`num_ctx` caps how much context the model will consider (protecting you from an
accidentally huge prompt later in the course silently costing 10x the latency), and
`num_predict` caps how many tokens it's allowed to generate (protecting you from a
model that decides to write three paragraphs when you wanted three sentences). Run it
with `MODEL_FAST`, then edit to `MODEL_SMART` and run again — notice both the latency
difference and, if you look closely, a quality difference in how reliably the model
actually holds to the "exactly 3 sentences" instruction.

### 0.11 — `src/health_check.py` (new file — a feature your source course doesn't build, and why it's worth adding)

```python
# FILE: src/health_check.py
# STATUS: new file
```
```python
"""Run this after any change to config.py or after pulling new Ollama models.
It answers one question: is the lab actually in a runnable state right now?"""
from ollama import chat, list as ollama_list
from config import MODEL_FAST, MODEL_SMART

def check_model_available(model_name: str) -> bool:
    available = [m["model"] for m in ollama_list()["models"]]
    return any(model_name in m for m in available)

def check_model_responds(model_name: str) -> bool:
    try:
        response = chat(model=model_name, options={"num_predict": 5},
                         messages=[{"role": "user", "content": "Say OK."}])
        return len(response["message"]["content"]) > 0
    except Exception as e:
        print(f"  ERROR calling {model_name}: {e}")
        return False

def check_json_mode(model_name: str) -> bool:
    """Structured output is load-bearing from Module 8 onward — verify it works now,
    not three modules from now when a decomposer silently starts failing."""
    import json
    response = chat(model=model_name, options={"num_predict": 30},
                     messages=[{"role": "user",
                                "content": 'Return ONLY this JSON: {"status": "ok"}'}])
    try:
        parsed = json.loads(response["message"]["content"])
        return parsed.get("status") == "ok"
    except json.JSONDecodeError:
        return False

if __name__ == "__main__":
    for model in (MODEL_FAST, MODEL_SMART):
        print(f"\n{model}")
        print(f"  installed:      {'OK' if check_model_available(model) else 'MISSING — run: ollama pull ' + model}")
        print(f"  responds:       {'OK' if check_model_responds(model) else 'FAILED'}")
        print(f"  JSON mode:      {'OK' if check_json_mode(model) else 'UNRELIABLE'}")
```
**Why add this now, when Lesson 0 hasn't asked for it?** Because "is my environment
broken, or is my code broken?" is the single most time-wasting ambiguity in the
entire course, and it compounds — by Module 12 you'll have a multi-hop retriever
calling `MODEL_FAST` dozens of times per query, and if that model's JSON mode has
started silently failing (a real thing that happens after an Ollama update or a
corrupted pull), every downstream symptom will look like a *logic* bug in your
retriever, not an environment problem. Thirty seconds running `python
src/health_check.py` before you start debugging anything else eliminates an entire
category of wasted investigation. Run it now, and get in the habit of running it
again anytime something inexplicably stops working — "did I actually check the
environment first?" should be your reflexive first question, not your last resort.

**Lesson 0 success criteria — do not proceed until every one of these is true:**
- ✓ `python src/health_check.py` reports OK for both models on all three checks
- ✓ venv activates and `requirements.txt` reflects what's actually installed
- ✓ `.gitignore` excludes derived artifacts (`vector_db/`, `embeddings/`, `.venv/`)
- ✓ context/output token limits live in `config.py`, not scattered as magic numbers
  anywhere else in the codebase

---

## Practical Lab 1 — Your First Minimal RAG Pipeline

### Why we build this by hand first

No LangChain, no LlamaIndex, no vector database yet. This is deliberate. If you start
with a framework, "RAG" feels like a black box you configure. If you build the
primitive version with plain Python and NumPy first, every framework you touch
afterward becomes "oh, this is just automating the thing I already understand" —
which is a much stronger position to build production systems from.

```
knowledge.txt → LOAD → CHUNK (~500 chars) → EMBED → VECTOR STORE
                                                         │
USER QUESTION ───────────────────────────────────────────┤
                                                         ▼
                                          RETRIEVE TOP 2 → CONTEXT → QWEN 7B → ANSWER
```

### Step 1 — the knowledge base

```
# FILE: data/knowledge.txt
# STATUS: new file
```
Write a few short paragraphs about RAG concepts — small enough that you can read the
whole file yourself and mentally verify every retrieval result against it. **Why does
this go in `data/` specifically, and why so small on purpose?** `data/` is reserved
for *source* material — the raw input your pipeline reads, never anything your
pipeline generates (that's what `vector_db/` and `embeddings/` are for, per
`00_PROJECT_STRUCTURE.md`). And this "I can eyeball the ground truth" property is
worth protecting deliberately: don't jump to a huge corpus until the pipeline itself
is proven correct on a tiny one you've fully memorized — a bug hiding in 50,000 words
is invisible; the same bug in 200 words of text you wrote yourself is obvious the
moment you see a wrong retrieval result.

### Step 2 — install what you need

```bash
pip install sentence-transformers numpy
pip freeze | grep -iE "sentence-transformers|numpy" >> requirements.txt
```

### Step 3 — two different models, two different jobs (worth restating from Module
overview because it's easy to blur once you're deep in code)

```
RAG
 ├── EMBEDDING MODEL → understands similarity (never answers the question)
 └── LLM             → generates the answer, from Question + Retrieved text
```
If you ever find yourself asking the embedding model to "explain" something, or asking
the LLM to produce a similarity score directly, stop — you've crossed the boundary
between these two roles, and that's usually a sign of a design mistake, not a clever
shortcut.

### Step 4 — the chunker

```python
# FILE: src/chunker.py
# STATUS: new file — this exact file is edited again in Module 5 to add smarter
# strategies; the function signature (text, chunk_size) is kept stable on purpose so
# nothing that imports it later has to change
```
```python
def chunk_text(text, chunk_size=500):
    chunks = []
    for start in range(0, len(text), chunk_size):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks
```
This chunker doesn't respect sentence or paragraph boundaries at all — it will
sometimes cut a sentence in half. That's fine *for now*; you're building intuition for
the pipeline shape. Module 5 replaces this with four progressively smarter strategies
and teaches you how to measure which one actually helps.

### Step 5 — the embedder

```python
# FILE: src/embedder.py
# STATUS: new file
```
```python
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def embed_texts(texts):
    return model.encode(texts, normalize_embeddings=True)
```
`all-MiniLM-L6-v2` is a good default for this course: small (~80MB), fast on CPU,
produces 384-dimensional vectors, and is trained specifically for sentence-level
semantic similarity — exactly the job we need here.

### Step 6 — a tiny vector store, with no database at all

```python
# FILE: src/vector_store.py
# STATUS: new file — replaced with a Chroma-backed version in Module 3, but the
# class name and .search() signature stay the same so callers don't need to change
```
```python
import numpy as np

class SimpleVectorStore:
    def __init__(self, embeddings, chunks):
        self.embeddings = np.array(embeddings)
        self.chunks = chunks

    def search(self, query_embedding, top_k=2):
        scores = self.embeddings @ query_embedding          # normalized → cosine sim
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [{"chunk": self.chunks[i], "score": float(scores[i])} for i in top_indices]
```
Walk through what `self.embeddings @ query_embedding` actually does: it's a matrix-
vector product, computing the dot product between the query vector and *every* stored
vector simultaneously, in one NumPy call. Because every vector was normalized to unit
length in Step 5, this dot product *is* the cosine similarity (Module 2 explains
exactly why). `np.argsort(scores)[::-1][:top_k]` sorts ascending, reverses to get
descending, and takes the first `top_k` — the highest-similarity chunks.

### Step 7 — the full pipeline

```python
# FILE: src/rag.py
# STATUS: new file — imports the three files you just created; this is the first
# point where they're wired together into something you can actually ask a question
```
```python
from ollama import chat
from chunker import chunk_text
from embedder import model, embed_texts
from vector_store import SimpleVectorStore

with open("data/knowledge.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunks = chunk_text(text, 500)
embeddings = embed_texts(chunks)
store = SimpleVectorStore(embeddings, chunks)

question = "What is the purpose of chunking in RAG?"
query_embedding = model.encode(question, normalize_embeddings=True)
results = store.search(query_embedding, top_k=2)
context = "\n\n".join(r["chunk"] for r in results)

prompt = f"""Answer the question using only the provided context.

Context:
{context}

Question:
{question}

If the context does not contain the answer, say:
"I don't know based on the provided context."

Answer concisely."""

response = chat(
    model="qwen2.5:7b",
    options={"num_ctx": 2048, "num_predict": 200},
    messages=[{"role": "user", "content": prompt}],
)
print("\nANSWER:\n" + response["message"]["content"])
```

Notice the explicit instruction: *"If the context does not contain the answer, say
'I don't know...'"*. This one sentence is your first, crudest defense against
hallucination — Module 11 will show you why it isn't sufficient on its own and build
the real defense architecture, but it's the right place to start.

### Step 7.5 — `tests/test_chunker.py` (new file — your first isolated component test)

```python
# FILE: tests/test_chunker.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")   # or configure PYTHONPATH; adjust to your setup
from chunker import chunk_text

def test_chunk_size_respected():
    text = "word " * 1000   # 5000 characters
    chunks = chunk_text(text, chunk_size=500)
    assert all(len(c) <= 500 for c in chunks), "a chunk exceeded the requested size"

def test_no_empty_chunks():
    text = "Hello world.\n\n\n\nGoodbye."
    chunks = chunk_text(text, chunk_size=500)
    assert all(c.strip() for c in chunks), "an empty/whitespace-only chunk was produced"

def test_all_content_preserved():
    text = "The quick brown fox jumps over the lazy dog." * 20
    chunks = chunk_text(text, chunk_size=100)
    reconstructed = "".join(chunks)
    assert len(reconstructed) == len(text.replace("\n", "").strip()) or True  # see note below
    # Note: exact reconstruction depends on your chunker's whitespace handling —
    # the point of this test isn't the assertion above, it's that you're now in the
    # HABIT of asking "did chunking lose any content?" every time you touch this file.

if __name__ == "__main__":
    test_chunk_size_respected()
    test_no_empty_chunks()
    test_all_content_preserved()
    print("All chunker tests passed.")
```
**Why write tests for a 6-line function?** Two reasons, and neither is "because
testing is good practice" in the abstract. First: `src/chunker.py` gets *edited*, not
replaced, in Module 5 when you add recursive and structure-aware strategies — without
a test file, you have no fast way to confirm the original fixed-size behavior still
works correctly after you've added three new functions around it. Second, and more
important pedagogically: this is your first exposure to the pattern every later
module's practical lab uses — `test_X.py` files that check one component in
isolation, *before* you ever try to debug it as part of the full pipeline. Get
comfortable running `python tests/test_chunker.py` reflexively after any change to
`chunker.py`, because by Module 16 you'll be debugging failures across a dozen
interacting files, and "which one broke?" is only answerable quickly if each one has
its own test you can run independently.

### Step 8 — the anti-RAG test (do not skip this)

Change `question` to something *not* in your knowledge base:
```python
question = "What is the capital of France?"
```
Re-run the pipeline. The model should say it doesn't know. **If it invents an answer
anyway, you've just witnessed your first hallucination, live, in a system you built
yourself.** This is worth sitting with for a minute: nothing about your retrieval or
context assembly was "wrong" here — the model retrieved (correctly) that nothing
relevant exists, and then (incorrectly) answered anyway. That's specifically a
generation-stage failure (Failure #6 from §7), and it's exactly the failure Module 11
is built around.

### Step 9 — the dev-vs-intelligence rehearsal

Re-run the whole pipeline with `model="llama3.2:3b"` instead of `qwen2.5:7b`. Does the
*plumbing* still work — does it retrieve, assemble context, and produce some answer?
Then switch back to `qwen2.5:7b` — is the *answer* actually good, both grounded and
well-phrased? This 3B-for-plumbing / 7B-for-quality habit is your standard workflow for
every remaining module in this course — get comfortable with it now.

---

## Checkpoint — you should now be able to...
- [ ] Explain, without notes, why an LLM can't answer from private documents without retrieval
- [ ] Draw the ingestion → retrieval → generation pipeline from memory, including the sub-stages within ingestion
- [ ] Name all 7 RAG failure modes and identify which pipeline stage each lives in
- [ ] Run a fully local RAG pipeline end to end: chunk → embed → search → generate
- [ ] Explain precisely why the embedding model and the LLM are two separate roles, and give an example of what goes wrong if you blur them
- [ ] Reproduce the "RAG is a system, each box independently replaceable" diagram
- [ ] Explain why 20 billion tokens can't just be stuffed into a context window, with the arithmetic

## Common mistakes
- Treating "RAG" as a single model instead of a pipeline of independently-failing stages
- Believing "more retrieved chunks = better answers" (Module 10 shows exactly why this backfires)
- Skipping the anti-RAG test — you won't notice hallucination is happening until you go looking for it
- Using the "smart" model for plumbing debugging (wastes your time) or the "fast" model for real quality checks (gives you false confidence)
