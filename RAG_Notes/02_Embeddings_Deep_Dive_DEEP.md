# Deep Module 2 — Embeddings: From Zero to Transformer Internals

## 1. Start with the simplest possible representation

Suppose we have three sentences:
```
A: I love dogs.
B: I really like puppies.
C: The stock market crashed today.
```
Humans can immediately see `A ≈ B` and `A ≠ C`, `B ≠ C`. But computers need numbers. A
naive approach might assign each word an ID:
```
I → 1, love → 2, dogs → 3, really → 4, like → 5, puppies → 6, stock → 7, market → 8, ...
```
Then `"I love dogs"` becomes `[1, 2, 3]`. This doesn't capture meaning at all. `dog → 3`
and `puppy → 6` — the numbers 3 and 6 tell you nothing about the fact that dogs and
puppies are semantically related. We need something much richer.

## 2. The core idea of an embedding

An embedding converts an object into a vector of numbers such that useful
relationships in the data are represented **geometrically**. Conceptually:
```
"I love dogs"            → [0.21, -0.73, 0.44, 0.18, ...]      (maybe 384 numbers)
"I really like puppies"  → [0.19, -0.70, 0.41, 0.21, ...]
"The stock market crashed"→ [-0.82, 0.14, 0.77, -0.35, ...]
```
The exact numbers don't matter to us. **The relationships between vectors matter.**

## 3. Think geometrically

Reduce the vectors to 2 dimensions so you can visualize them:
```
                  ↑
      dogs ●      │   ● puppies
                  │
                  │              ● stock market
──────────────────┼────────────────────→
```
The embedding model has transformed language into a mathematical space. Related
concepts occupy nearby regions — this is called an **embedding space**. Real systems
don't use 2 dimensions; they use hundreds or thousands (`[0.13, -0.82, 0.44, 0.019,
..., 0.71]`, hundreds of dimensions). Humans cannot visualize this directly, but
mathematics operates on it identically regardless of how many dimensions there are.

## 4. What is a vector, precisely?

A vector is an ordered collection of numbers: `v = [2, 4, 7]` is a 3-dimensional
vector, written `v ∈ R³` ("v belongs to three-dimensional real-valued space"). For
embeddings, `v ∈ R^d` where `d` is the embedding dimension — e.g. `d = 384` gives
`v ∈ R³⁸⁴`. An embedding model transforms `Text → 384-dimensional vector` (or 768,
1536, etc., depending on the model).

## 5. Why hundreds of dimensions?

Because language contains enormous amounts of information. Consider the word "Apple" —
it could mean 🍎 the fruit, or the technology company. Context matters:
```
"The Apple phone uses a powerful processor."
"I ate an apple after lunch."
```
An embedding model attempts to encode this contextual semantic information. So instead
of thinking `word → number`, think:
```
text + context → semantic representation → high-dimensional vector
```

## 6. Embeddings are learned, not hand-designed

This is critical: we don't manually decide `dog = [0.1, 0.7, -0.4, ...]`. An embedding
model **learns** a representation from data. During training, it encounters enormous
numbers of linguistic relationships and learns patterns like `dog ↔ puppy`,
`car ↔ automobile`, `doctor ↔ physician`, `Paris ↔ France`, and contextual
relationships the training objective rewards it for capturing. An embedding is a
**learned representation**, not a hand-designed feature vector.

**An important correction beginners get wrong:** it's tempting to think "the embedding
contains the meaning of the sentence." That's an oversimplification — a vector is not
a perfect container of meaning. It's a learned representation optimized for a
*specific training objective*, and its quality depends on: training data, training
objective, model architecture, model size, tokenizer, language, domain, input length,
and even the type of query it was optimized for. Two embedding models trained
differently can disagree meaningfully about what counts as "similar."

## 7. Similarity becomes the key operation

Suppose the query is *"What is the refund period?"*, embedded as
`Q = [q₁, q₂, ..., qₙ]`. Suppose the database has:
```
Document 1: "Customers can request refunds within 30 days."
Document 2: "Our headquarters are located in Mumbai."
Document 3: "Refund requests are processed within five business days."
```
Each gets embedded: `D₁ = embedding(Document 1)`, `D₂ = embedding(Document 2)`,
`D₃ = embedding(Document 3)`. Now compute `similarity(Q, D₁)`, `similarity(Q, D₂)`,
`similarity(Q, D₃)` — conceptually maybe `D₁ → 0.91`, `D₂ → 0.12`, `D₃ → 0.83`.
Therefore the relevance ranking is `D₁, D₃, D₂`. **This is the foundation of semantic
retrieval** — everything Modules 3, 6, and 7 build on is elaboration on this one
ranking operation.

## 8. Cosine similarity, precisely

For vectors `A = [a₁, ..., aₙ]` and `B = [b₁, ..., bₙ]`:
```
cosine(A, B) = (A · B) / (||A|| · ||B||)
```
where `A · B` is the dot product and `||A||` is the magnitude (length) of vector A.

**Why cosine, specifically?** Imagine two vectors as arrows from the origin. Cosine
similarity considers primarily the **angle** between them. If they point in roughly
the same direction, similarity → high; if they point in very different directions,
similarity → low. For normalized vectors this becomes particularly convenient (see
§10).

## 9. A worked numeric example, done in full

Use two dimensions for clarity: `A = [1, 0]`, `B = [0.8, 0.6]`.

Dot product: `A · B = 1(0.8) + 0(0.6) = 0.8`

Magnitude of A: `||A|| = √(1² + 0²) = 1`

Magnitude of B: `||B|| = √(0.8² + 0.6²) = √(0.64 + 0.36) = √1 = 1`

Therefore: `cos(A, B) = 0.8 / (1 × 1) = 0.8`

Their cosine similarity is `0.8` — they point in a relatively similar direction (recall
the range is `-1` to `1`, so `0.8` is fairly high).

## 10. Why normalization makes retrieval cheap

If every embedding is normalized to unit length (`||v|| = 1`) *before* it's stored,
then the denominator `||A|| · ||B||` in the cosine formula always equals `1`, which
means **cosine similarity becomes exactly the dot product**. This matters a lot in
practice: dot products are dramatically cheaper to compute at scale than full cosine
similarity (which would otherwise require computing magnitudes at query time, every
time). This is precisely why `normalize_embeddings=True` appears in every embedding
call throughout this course, and why the tiny vector store in Module 1 could just do
`self.embeddings @ query_embedding` and call it cosine similarity — it's *only* valid
because both sides were pre-normalized.

## 11. Why this matters to RAG — connecting the whole chain

```
DOCUMENTS → Embedding Model → Vector Embeddings → Vector Index

Query → Embedding Model → Query Vector → Similarity Search → Relevant Chunks → LLM → Answer
```
This is the basic mathematical heart of vector-based RAG — everything else is
engineering built around making this fast, accurate, and safe at scale.

## 12. But there's a subtle problem: exact words rarely match

Suppose the document says: *"Our refund policy allows customers to request their money
back within 30 days."* The user asks: *"Can I get my money back after three weeks?"*
The exact words don't match — there's no literal "three weeks" in the document. But
semantically: `money back ≈ refund`, `three weeks ≈ 21 days`, `30 days ≈ refund
window`. A good embedding model captures enough semantic relationship that the
document can still be retrieved — this is embeddings' major advantage over simple
keyword matching.

## 13. Keyword search vs semantic search — a direct comparison

Query: *"Can I get my money back?"* Document: *"Customers may request reimbursement
within 30 calendar days."*

**Keyword search** looks for `money`, `back` — but the document contains
`reimbursement`, not those words, so exact keyword overlap is poor.

**Semantic search** recognizes the relationship between `money back`, `refund`, and
`reimbursement`, so semantic similarity is high. This is exactly why embeddings are
powerful for RAG — but keep reading, because it isn't magic.

## 14. Semantic search isn't magic (one of the most important production lessons)

Embeddings can fail. Query: *"Apple processor performance"*. Database contains:
`A: "Apple fruit nutrition"` and `B: "Apple M-series processor benchmarks"`. A weak or
poorly-configured retrieval system may retrieve A when you wanted B — because both
contain the literal word "Apple," and semantic similarity alone isn't guaranteed to
understand every business-specific distinction the way a human immediately would. This
is exactly why production RAG combines **dense retrieval + sparse retrieval + metadata
filtering + reranking** — a preview of Modules 6, 7, and 9.

## 15. Embedding dimensions are not "concepts" — a common beginner misconception

Suppose an embedding has 768 dimensions. It does **not** mean `dimension 1 = cats`,
`dimension 2 = dogs`, `dimension 3 = finance`, etc. The dimensions are generally
**distributed representations** — information is encoded across many dimensions
jointly, not localized to individual ones. Think: `Meaning → distributed across many
numerical dimensions`, not `Dimension 1 → meaning A, Dimension 2 → meaning B`. This
matters practically: you cannot inspect a single dimension of an embedding and learn
anything meaningful from it in isolation.

## 16. Embedding model ≠ LLM — a distinction worth over-stating

An LLM is designed for generation, reasoning, instruction-following, conversation. An
embedding model is designed to produce semantic representations:
```
Text → Embedding model → Vector
Prompt → Generative LLM → Generated tokens
```
They can be related architecturally (both often built on transformers), but their
purposes are genuinely different, and conflating them is a common source of confused
system design (e.g. asking an embedding model to "explain" something, or asking an LLM
to output a numeric similarity score directly instead of using proper vector math).

## 17. The complete embedding pipeline, in full detail

```
                TEXT
                  │
                  ▼
          ┌───────────────┐
          │ Tokenization  │
          └───────┬───────┘
                  │
                  ▼
          ┌───────────────┐
          │ Neural Model  │
          └───────┬───────┘
                  │
                  ▼
          ┌───────────────┐
          │ Representation│
          └───────┬───────┘
                  │
                  ▼
          ┌───────────────┐
          │ Pooling /     │
          │ Projection    │
          └───────┬───────┘
                  │
                  ▼
             EMBEDDING
          [x₁, x₂, ..., xₙ]
```
**Tokenization** breaks text into sub-word units (`"How long can I return my laptop?"`
→ `[How][ long][ can][ I][ return]...`). Tokenization matters to RAG directly: it
determines the atomic units the model reasons over, and caps how much text fits per
model call — this connects straight back to chunk-size decisions in Module 5. Note
also: characters ≠ tokens. Roughly 4 characters per token in English is a common rule
of thumb, but this varies substantially across languages and content types (code and
non-Latin scripts tokenize very differently — a fact that matters a lot the moment you
work with multilingual or code-heavy corpora).

**The neural model / transformer layers** apply self-attention, letting each token
"see" every other token in the sequence. Each token produces a Query, a Key, and a
Value vector; a token's new representation is a weighted sum of all Value vectors,
where the weights come from comparing its Query against every token's Key. This is
*why* embeddings are contextual — "bank" in "river bank" attends differently than
"bank" in "savings bank," because the surrounding tokens (and thus the attention
weights) differ.

**Pooling** turns many token-level vectors into one sentence/chunk vector:
- **Mean pooling** — average all token vectors (usually masked to ignore padding
  tokens). This is the default for most sentence-embedding models, including
  `all-MiniLM-L6-v2`.
- **CLS pooling** — use only a special `[CLS]` token's final vector, which the model
  was specifically trained to treat as a whole-sequence summary. Common in BERT-family
  encoders.
- **Attention pooling** — a small learned layer decides how much weight each token
  gets when combining them.

There's no universally "correct" pooling choice — it's determined by how the specific
model was trained, and **mixing pooling strategies with a model that wasn't trained for
them silently degrades retrieval quality with no obvious error message.** Always use
the pooling method the model card specifies.

**Normalization** scales the final vector to unit length, enabling the dot-product
shortcut from §10.

## 18. Now connect embeddings to storage

Suppose you have 1,000,000 chunks, each with a 768-dimensional embedding. Your system
needs to store and search these efficiently:
```
Chunk → Embedding → Vector Database

ID       Vector                    Metadata
------------------------------------------------
001      [0.12, ..., 0.72]        HR
002      [0.51, ..., 0.11]        Finance
003      [0.31, ..., 0.92]        Engineering
```
When the user asks a question:
```
Question → Embedding → Search vector database → Nearest vectors → Retrieve associated chunks
```
This lands us squarely in the topic of Module 3: **vector search**.

## 19. The problem with naive vector search (a preview that motivates Module 3)

With 1,000 vectors, comparing the query against every one is trivial. With
1 billion vectors, `Query → Compare against 1,000,000,000 vectors → Find closest` is
expensive — and at 1,000 queries/second, the computational requirement becomes
enormous. This is exactly why specialized algorithms exist:
```
Nearest Neighbor Search → Approximate Nearest Neighbor → HNSW → IVF → PQ → Vector indexes
```
This is where RAG starts connecting to algorithms, data structures, memory, CPU/GPU,
distributed systems, and databases — the entire subject of Module 3.

## 20. Bi-encoder architecture — why query and documents are embedded separately

```
        RAG
         │
 ┌───────┴────────┐
 │                 │
EMBEDDING MODEL    LLM
 │                 │
understands       generates
similarity         answers
```
A **bi-encoder** embeds the query and each document *independently*, then compares
vectors. This is what makes pre-computing millions of document embeddings once, then
searching them cheaply at query time, possible. The alternative — feeding
`(query, document)` pairs jointly into one model — is far more accurate but far too
slow to run against a whole corpus (this alternative is exactly a **cross-encoder
reranker**, the subject of Module 7). Bi-encoders trade some precision for the speed
needed at index scale; cross-encoders trade speed for precision on a short candidate
list. Production systems use both, in sequence.

## 21. Dense vs sparse embeddings

- **Dense embeddings** (everything above): every dimension has a real value; hundreds
  of dimensions; captures meaning; can miss exact-term matches.
- **Sparse representations** (TF-IDF, BM25, SPLADE): mostly-zero vectors over a huge
  vocabulary; each nonzero dimension corresponds to an actual term; excellent at exact
  matches (IDs, codes, rare proper nouns); poor at synonymy.

These are complementary — Module 6 builds a retriever that fuses both.

## 22. Production concerns tutorials usually skip

**Embedding dimension vs storage cost.** 1M chunks × 768-dim float32 vectors ≈
`1,000,000 × 768 × 4 bytes ≈ 2.9 GB`, before any index overhead at all. Bigger
dimension theoretically means better recall potential, but it's a real, calculable
storage/memory/latency cost — a systems tradeoff, not just an ML one.

**Quantization** (float32 → float16 → int8) roughly halves or quarters storage with
usually-small recall loss — critical at billion-vector scale, where even small
per-vector savings compound enormously.

**Matryoshka embeddings** — some newer models are trained so that *truncating* the
vector (e.g. using only the first 256 of 1024 dimensions) still gives a usable, just
slightly less precise, embedding. This lets you trade recall for speed/storage
*without* re-embedding your whole corpus — you simply store fewer numbers per vector.

**Embedding model versioning and drift.** If you upgrade your embedding model, old and
new vectors live in **different, incompatible spaces** — cosine similarity between a
vector from model A and a vector from model B is meaningless, even if both are unit
length. You cannot mix them in one index. An embedding model upgrade is therefore a
**full re-embedding migration**, not a config change. Always log which model version
produced every stored vector, so you can detect and fix this before it silently
degrades your production retrieval quality.

**Domain-specific embeddings.** General-purpose models (MiniLM, OpenAI embeddings)
work well broadly, but legal, medical, or code-heavy corpora often benefit from
domain-tuned or fine-tuned embedding models. These are typically trained via
**contrastive learning**: pull matching query/passage pairs together in embedding
space, push mismatched pairs apart — and especially **hard negatives** (near-misses
that look relevant but aren't) apart, since training only on obviously-wrong negatives
teaches the model very little discriminative power.

## 23. Your mental model after this module

```
                     RAG
                      │
                      ▼
               ┌────────────┐
               │   Query    │
               └─────┬──────┘
                     ↓
               Embedding Model
                     ↓
                Query Vector
                     ↓
             ┌───────────────┐
             │ Vector Search │
             └───────┬───────┘
                     ↓
               Relevant Data
                     ↓
                    LLM
                     ↓
                  Answer
```
And the knowledge base side: `Documents → Chunking → Embedding Model → Vectors →
Vector Index`.

## 24. Self-check — you should be able to answer these without looking anything up

What is an embedding? Why can't we simply assign an ID to every word? What is a
vector? What does embedding dimension mean? Why are embeddings useful for RAG? What is
cosine similarity, and why does normalizing vectors let you use the dot product
instead? Why can semantic search find information even when exact words differ? Why
isn't semantic search perfect — give a concrete failure example? Why is vector search
a systems problem at scale, not just a math problem?

---

## Practical Lab 2 — Comparing Embedding Behavior Before You Trust It
**MODEL:** embeddings only (no LLM needed) · **WHY:** you should *see* semantic
similarity behave correctly, and fail predictably, before building anything on top of it

> This lab doesn't add a new pipeline stage — `src/embedder.py` from Module 1 is
> already correct and doesn't need changing. Instead we build a standalone
> **diagnostic** script, because "does my embedding model actually behave the way the
> theory says it should, on my machine, with this exact model file" is a question
> worth answering with real numbers before you build four more modules on top of an
> assumption.

### 2.1 — `src/embedding_diagnostics.py` (new file)

```python
# FILE: src/embedding_diagnostics.py
# STATUS: new file. Imports embedder.py from Module 1 rather than re-implementing
# embedding logic — this file's job is only to interrogate behavior, never to
# duplicate what embedder.py already does correctly.
```

**1. Confirm normalization → dot product == cosine, with real numbers:**
```python
import numpy as np
from embedder import model

def cosine(a, b):
    return float(np.dot(a, b))                      # valid because vectors are unit length

def check_normalization_and_similarity():
    texts = [
        "Customers can request a refund within 30 days.",
        "How long can I get my money back?",
        "Our headquarters are located in Mumbai.",
    ]
    embs = model.encode(texts, normalize_embeddings=True)

    norm = np.linalg.norm(embs[0])
    print(f"Norm of first vector (should be ~1.0): {norm:.6f}")

    print("refund vs money-back:", cosine(embs[0], embs[1]))   # expect high (~0.6-0.9)
    print("refund vs HQ location:", cosine(embs[0], embs[2]))  # expect low
```
Run it (`python -c "from embedding_diagnostics import check_normalization_and_similarity as f; f()"`,
or add a small `if __name__ == "__main__":` block calling each check function in turn).
The printed norm is the concrete proof that normalization actually happened — not
just a claim in a docstring you're trusting blindly.

**2. Stress-test the "not magic" limitation from §14**, added as its own function in
the same file so it's re-runnable any time you swap embedding models later:
```python
def check_polysemy_and_exact_match():
    ambiguous_query = model.encode("Apple processor performance", normalize_embeddings=True)
    fruit_doc = model.encode("Apple pie recipe with cinnamon", normalize_embeddings=True)
    processor_doc = model.encode("M-series chip benchmark results", normalize_embeddings=True)
    print("query vs fruit doc:", cosine(ambiguous_query, fruit_doc))
    print("query vs processor doc:", cosine(ambiguous_query, processor_doc))

    code_query = model.encode("ERR_AUTH_4037", normalize_embeddings=True)
    matching_doc = model.encode("Troubleshooting ERR_AUTH_4037 login failures", normalize_embeddings=True)
    other_code_doc = model.encode("Troubleshooting ERR_NET_1102 timeout issues", normalize_embeddings=True)
    print("code query vs matching doc:", cosine(code_query, matching_doc))
    print("code query vs different-code doc:", cosine(code_query, other_code_doc))
```
Watch dense embeddings do reasonably well on the polysemy pair and struggle to
sharply distinguish the exact-code pair — this is the concrete, hands-on version of
the theory in §14, and it's the entire motivation for Module 6's hybrid retrieval.

**3. Compare pooling behavior (advanced, optional but illuminating).** Requires
`pip install transformers torch` (add to `requirements.txt`) — this is a genuinely
optional, heavier dependency, which is exactly why it's isolated in its own function
rather than imported at the top of the file where it would slow down every other
diagnostic:
```python
def check_manual_pooling_matches_library():
    from transformers import AutoTokenizer, AutoModel
    import torch

    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    raw_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    def manual_mean_pool(text):
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = raw_model(**inputs)
        token_embeddings = outputs.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return (summed / counts).squeeze().numpy()

    text = "Customers can request a refund within 30 days."
    manual = manual_mean_pool(text)
    library = model.encode(text, normalize_embeddings=False)
    print("Manual pooling matches library:", np.allclose(manual, library, atol=1e-3))
```
This demystifies exactly what `SentenceTransformer` is doing for you under the hood
— worth doing once, so every later module's use of `model.encode()` stops being a
black box.

**4. Measure real storage cost for your own corpus** — this function takes a
parameter rather than hard-coded numbers, specifically so you can call it again with
your *actual* project's chunk count once you have one, not just this lesson's toy
example:
```python
def estimate_storage(n_chunks: int):
    for dim, label in [(384, "MiniLM"), (768, "BERT-base-sized"), (1536, "OpenAI-ada-sized")]:
        gb = (n_chunks * dim * 4) / 1e9   # float32 = 4 bytes
        print(f"{label} (dim={dim}): {gb:.3f} GB raw embedding storage, before index overhead")
```
Run `estimate_storage(50_000)` now as a sanity check, and re-run it later with your
capstone project's real chunk count before ever choosing an embedding model for
something you intend to keep — "which model is best" should always be answered
together with "and what does that cost us at our actual scale."

**5. Embedding drift demonstration (optional, advanced).**
```python
def check_cross_model_incompatibility(other_model_name="paraphrase-MiniLM-L3-v2"):
    from sentence_transformers import SentenceTransformer
    other_model = SentenceTransformer(other_model_name)
    text = "Customers can request a refund within 30 days."
    emb_a = model.encode(text, normalize_embeddings=True)
    emb_b = other_model.encode(text, normalize_embeddings=True)
    print(f"Same sentence, two models, cosine similarity: {cosine(emb_a, emb_b):.4f}")
    print("(This number is essentially meaningless — proof you cannot mix vectors")
    print(" from different models in one index. See §22.)")
```

### 2.2 — `tests/test_embedding_diagnostics.py` (new file)

```python
# FILE: tests/test_embedding_diagnostics.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from embedding_diagnostics import cosine
from embedder import model

def test_identical_text_has_similarity_near_one():
    emb = model.encode("test sentence", normalize_embeddings=True)
    assert cosine(emb, emb) > 0.999, "a vector should be maximally similar to itself"

def test_unrelated_sentences_score_lower_than_related_ones():
    a = model.encode("refund policy for enterprise customers", normalize_embeddings=True)
    b = model.encode("reimbursement window for business accounts", normalize_embeddings=True)
    c = model.encode("weather forecast for tomorrow", normalize_embeddings=True)
    assert cosine(a, b) > cosine(a, c), "semantically related text should score higher than unrelated text"

if __name__ == "__main__":
    test_identical_text_has_similarity_near_one()
    test_unrelated_sentences_score_lower_than_related_ones()
    print("All embedding diagnostic tests passed.")
```
**Why write a test for something you're about to run interactively anyway?** Because
`check_normalization_and_similarity()` above is something you *read the output of*
and judge by eye — that's an `inspect_`-style function, not a real regression test.
These two assertions are cheap, fast, and will catch a real problem automatically
(e.g. if you accidentally swap `normalize_embeddings=True` for `False` somewhere
later in the course) without you having to remember to eyeball numbers every time.
This is the same `inspect_X` vs. `test_X` distinction from `00_PROJECT_STRUCTURE.md`,
now applied for the first time to something other than chunking.

---

## Checkpoint
- [ ] Can compute cosine similarity by hand for a 2D example (reproduce the worked example in §9)
- [ ] Can explain why normalized vectors let you use dot product instead of full cosine, precisely
- [ ] Can reproduce the full pipeline: tokenize → token embeddings → transformer/attention → pool → project → normalize
- [ ] Can explain bi-encoder vs cross-encoder in one sentence each, and why RAG needs both eventually
- [ ] Can explain, with an example, why embedding dimensions aren't individually interpretable "concepts"
- [ ] Understands *why* switching embedding models requires re-embedding everything, not just a config change
- [ ] Has run the pooling-comparison and storage-cost experiments above and can state the actual numbers observed

## Common mistakes
- Mixing embeddings from two different models (or even two versions of the same model) in one index
- Assuming higher dimension always means better retrieval — it means more cost; quality depends far more on training data/objective than raw dimension count
- Forgetting to normalize before computing similarity, then wondering why scores look wrong or inconsistent
- Treating a single embedding dimension as meaningful in isolation (it isn't — meaning is distributed)
