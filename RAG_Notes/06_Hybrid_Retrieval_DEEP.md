# Deep Module 6 — Hybrid Retrieval: Sparse + Dense + Rank Fusion

## 1. Where we start

So far, our retrieval pipeline is: `User Query → Query Embedding → ANN Search →
Top-K`. That works surprisingly well. But production RAG systems encounter a
fundamental problem: **semantic similarity is not the same thing as relevance.** A
vector can be semantically close to a query and still be the wrong evidence. This
module solves that problem.

## 2. The retrieval problem, made concrete

Suppose the user asks: *"What is the refund period for enterprise customers?"* Our
vector search might return:
```
1. Standard Refund Policy
2. Enterprise Customer Agreement
3. Refund Processing Procedure
4. Enterprise Pricing Policy
5. Customer Support Policy
```
The problem is that "refund," "enterprise," and "customers" appear in *many*
documents. Semantic similarity alone may not identify the single best passage among
several plausible ones. We need another stage.

## 3. The modern retrieval pattern

```
                     Query
                       │
              ┌────────┴────────┐
              ↓                 ↓
        Dense Retrieval    Sparse Retrieval
              │                 │
              ↓                 ↓
          Candidates         Candidates
              │                 │
              └────────┬────────┘
                       ↓
                 Fusion / Merge
                       ↓
                  Top 50–100
                       ↓
                   Reranker
                       ↓
                    Top 5–10
                       ↓
                    Context
                       ↓
                      LLM
```
This is called **multi-stage retrieval.** This module covers dense + sparse + fusion
(down to the top 50-100 candidate pool); Deep Module 7 covers the reranker stage that
narrows that pool down to the final top 5-10.

## 4. Why use multiple retrieval methods at all?

Because different retrieval methods are good at fundamentally different things.
**Dense retrieval** is good at meaning, paraphrases, semantic relationships,
conceptual similarity. **Sparse retrieval** is good at exact words, rare terms, names,
IDs, product codes, error messages, specific terminology. A production system exploits
both rather than betting everything on one.

## 5. Sparse retrieval — classic information retrieval

Suppose our documents contain:
```
Document A: "Customers can request refunds within 30 days."
Document B: "Enterprise customers can request refunds within 90 days."
Document C: "Password resets require administrator approval."
```
Query: *"enterprise refund period"*. A keyword-based system notices `enterprise`,
`refund`, `period`, and gives strong importance to documents containing those terms.
This is **sparse retrieval** — the term "sparse" refers to the representation (a huge
vocabulary-sized vector with only a few nonzero entries per document), not the method
being weak.

## 6. TF-IDF intuition

One of the foundational ideas: **TF-IDF**. `TF` = Term Frequency — how often does a
term occur in a document? `IDF` = Inverse Document Frequency — how *rare* is the term
across the whole collection? A simplified formulation:
```
TFIDF(t, d) = TF(t, d) × IDF(t)

IDF(t) = log(N / df(t))
```
where `N` = number of documents, `df(t)` = number of documents containing term `t`.

**Why rarity matters, with real numbers.** Suppose your corpus contains 10,000,000
documents, and the word "the" appears in 9,900,000 of them — it's not useful for
distinguishing documents at all; it's everywhere. But suppose
`"ERR_CONNECTION_RESET"` appears in only 312 documents — that's highly informative,
because a document containing it is almost certainly relevant to a query mentioning
it. Sparse retrieval naturally gives more importance to distinctive, rare terms than
to common, uninformative ones — this is exactly what the `IDF` factor encodes
mathematically.

## 7. BM25

A much more important practical algorithm than plain TF-IDF: **BM25**. It improves
upon simple TF-IDF-style ranking by accounting for term frequency, document frequency,
document length, and **term saturation** (diminishing returns from repeated
occurrences of the same term). A simplified formula:
```
score(D, Q) = Σ_{t∈Q} IDF(t) · [ f(t,D)(k₁+1) ] / [ f(t,D) + k₁(1 - b + b·|D|/avgdl) ]
```
You don't need to memorize this — understand the *behavior* it produces.

**BM25 intuition:** BM25 asks *"how important are the query terms in this document,
while accounting for how long the document is?"* Query: `"enterprise refund period"`.
Document A: *"Enterprise customers may request refunds within 90 days"* — short,
focused, terms are prominent. Document B: a 10,000-word document that happens to
mention "enterprise" once and "refund" once, buried among thousands of unrelated
words. Even though B technically contains the query terms, **BM25 accounts for
document length and term distribution** — B's terms are diluted across a huge
document, so B scores much lower than a short, focused document like A that says
essentially the same thing more concentratedly. This length normalization (`b`,
`avgdl` in the formula) is exactly what prevents long documents from unfairly
dominating rankings simply by containing more words overall.

## 8. Why sparse retrieval remains powerful — a case dense retrieval can't match

Suppose the query is `"ERR_AUTH_4037"`. Dense retrieval might understand that this
relates to authentication, authorization, access, security — a reasonable semantic
neighborhood. But **the exact error code matters** — a user debugging this specific
error needs the document about *this exact code*, not documents about authentication
in general. Sparse retrieval can say: `"ERR_AUTH_4037" appears exactly in Document
782` — that's an extremely valuable, precise signal that dense retrieval's fuzzy
semantic matching can miss entirely, especially if the error code is rare/unusual
enough that the embedding model never learned a strong representation for it during
training.

## 9. Dense retrieval has the opposite strength

Suppose the query is *"How do I get my money back?"* and a document says *"Customers
may request reimbursement within thirty calendar days."* The words differ — "money
back" vs. "reimbursement" — but the meaning is essentially identical. Dense retrieval
recognizes this relationship (recall Module 2's discussion of embeddings capturing
synonymy); sparse retrieval, matching on literal tokens, might score this document
quite low since none of the query's exact words appear.

So: `Dense → semantic match`, `Sparse → lexical match` — genuinely complementary
strengths, not competing approaches to the same problem.

## 10. Hybrid retrieval — combining both

Query: *"What is ERR_AUTH_4037?"* Dense retrieval might return:
```
1. Authentication troubleshooting
2. Authorization errors
3. Access control documentation
4. ERR_AUTH_4037
5. Login troubleshooting
```
Sparse retrieval might return:
```
1. ERR_AUTH_4037 exact match
2. ERR_AUTH_4037 troubleshooting
3. Authentication error codes
```
Combining them gives `ERR_AUTH_4037` a much stronger combined signal — it appeared in
both lists, reinforcing that it's genuinely the right answer, not just an artifact of
one particular retrieval method's blind spot.

## 11. But how do we actually combine two rankings?

This is a genuinely subtle problem. Dense scores might be `0.92, 0.89, 0.87`. BM25
scores might be `17.2, 13.7, 8.1`. **You cannot simply add `0.92 + 17.2`** — the score
scales are completely different (cosine similarity is bounded `[-1, 1]`; BM25 scores
are unbounded and depend on corpus statistics). We need a **fusion strategy** that
doesn't depend on the two scores being on comparable scales.

## 12. Reciprocal Rank Fusion (RRF)

A very useful method: **RRF — Reciprocal Rank Fusion**. The basic idea: **reward
documents that rank highly across multiple retrieval systems**, using each document's
*rank position* rather than its raw score. A simplified formula:
```
RRF(d) = Σ_r  1 / (k + rank_r(d))
```
where `r` = a retrieval system, `rank_r(d)` = the rank of document `d` in system `r`'s
results, `k` = a smoothing constant.

**Worked example.** Dense ranking: `1.A, 2.B, 3.C, 4.D, 5.E`. Sparse ranking: `1.C,
2.B, 3.F, 4.A, 5.G`. Notice: `A` is high in dense (rank 1) but lower in sparse (rank
4). `B` is high in both (rank 2 in dense, rank 2 in sparse). `C` is high in both (rank
3 in dense, rank 1 in sparse). RRF rewards documents that appear favorably in
*multiple* lists, so `B` and `C` — which are consistently strong across both retrieval
methods — rise toward the top of the fused ranking, potentially above `A`, which was
#1 in one list but relatively weak in the other. This is powerful precisely because we
never needed to compare dense's `0.92` against sparse's `17.2` — the fusion operates
entirely on rank positions, which are always comparable regardless of the underlying
scoring scale.

## 13. Why rank fusion works — the two-experts analogy

Imagine two independent experts. Expert 1 (dense) says: `A is #1, B is #2, C is #3`.
Expert 2 (sparse) says: `C is #1, B is #2, A is #4`. Even though they disagree on the
*exact* scores and even the exact order, they strongly **agree** that `A, B, C` are all
important documents — none of them appears far down either list. Rank fusion captures
exactly this kind of cross-method agreement, which is a much more robust signal of
true relevance than either method's opinion alone.

## 14. The retrieval funnel, in full

```
                 Millions of chunks
                         │
                         ▼
                 ┌─────────────┐
                 │ Dense ANN   │
                 └──────┬──────┘
                        │
                       100
                        │
                        ▼
                 ┌─────────────┐
                 │ Sparse/BM25 │
                 └──────┬──────┘
                        │
                     100–200
                        │
                        ▼
                 ┌─────────────┐
                 │    Fusion   │
                 └──────┬──────┘
                        │
                        50
                        │
                        ▼
                 ┌─────────────┐
                 │  Reranker   │
                 └──────┬──────┘
                        │
                        10
                        │
                        ▼
                       LLM
```
Each stage reduces the search space, from millions of chunks down to the handful that
actually reach the LLM. Notice the specific *purpose* shift as you move through the
funnel: early stages (dense/sparse/fusion) are about **casting a wide enough net** to
not miss anything important; the reranker (Deep Module 7) is about **precisely
ordering** what's already been found.

## 15. Query rewriting — a preview connecting forward to Module 8

Sometimes the query itself is poor. A user types `"refund?"` — ambiguous. A retrieval
system might expand it into `refund eligibility, refund period, refund policy,
enterprise refund, refund conditions` before searching. This can improve retrieval —
but it also has risks: **the rewritten query could introduce assumptions that weren't
present in the user's actual request**, silently shifting what gets retrieved away
from what was actually asked. This needs evaluation to trust, not just intuition —
Module 8 covers this in full, including the concrete danger of "retrieval drift."

## 16. Multi-query retrieval — another preview

A related strategy: `Original query → Generate multiple queries (Q1, Q2, Q3, Q4) →
Retrieve for each → Fuse results`. For example, user asks *"Why was my refund
rejected?"* — possible generated retrieval queries: `refund rejection reasons`,
`refund eligibility conditions`, `refund denial policy`, `refund request
requirements`. This can improve recall for complex questions where a single phrasing
might miss relevant evidence phrased differently in the corpus.

**But query expansion isn't free.** More queries mean more embedding calls, more
search calls, more candidates, more latency, more cost. The architecture becomes:
`quality ↕ latency ↕ cost` — production ML is optimization under real constraints, not
maximization of quality in a vacuum. (Module 8 builds this out in full code.)

---

## Practical Lab 6 — A Real Hybrid Retriever (TF-IDF/BM25 + Vector + RRF)
**MODEL:** `qwen2.5:7b` for the final generation step, none needed for retrieval itself

### 6.1 — `src/keyword_search.py` (new file — built by hand before reaching for a library)

```python
# FILE: src/keyword_search.py
# STATUS: new file
```
**Why write your own scorer instead of `pip install rank_bm25` immediately?** Because
— exactly like Module 1's decision to hand-build `SimpleVectorStore` before touching
Chroma — understanding *what* a keyword search algorithm actually rewards (rare-term
specificity) is much stickier when you've written the term-frequency/inverse-document-
frequency arithmetic yourself. This is a small, deliberately educational TF-IDF-style
scorer, not a production BM25 implementation — it's missing BM25's length
normalization and term-saturation terms (Deep Module 6 §7), which is exactly why the
theory distinguishes "TF-IDF intuition" from "BM25" as two separate steps.
```python
import re
import math
from collections import Counter

def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())

class KeywordSearch:
    def __init__(self, documents):
        self.documents = documents
        self.tokenized = [tokenize(document) for document in documents]
        self.document_frequency = Counter()
        for tokens in self.tokenized:
            for token in set(tokens):
                self.document_frequency[token] += 1
        self.total_documents = len(self.documents)

    def search(self, query, top_k=2):
        query_tokens = tokenize(query)
        scores = []
        for index, tokens in enumerate(self.tokenized):
            token_counts = Counter(tokens)
            score = 0.0
            for token in query_tokens:
                if token not in token_counts:
                    continue
                tf = token_counts[token]
                df = self.document_frequency[token]
                idf = math.log((self.total_documents + 1) / (df + 1)) + 1
                score += tf * idf
            scores.append((index, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [result for result in scores[:top_k] if result[1] > 0]
```

### 6.2 — `tests/test_keyword.py` (new file)

```python
# FILE: tests/test_keyword.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from keyword_search import KeywordSearch

documents = [
    "RAG retrieves external information for language models.",
    "Embeddings convert text into numerical vectors.",
    "HTTP 429 indicates too many requests.",
    "Python uses indentation to define blocks.",
]

search = KeywordSearch(documents)

queries = ["HTTP 429", "Python indentation", "embeddings", "RAG"]

for query in queries:
    print("\nQUERY:", query)
    for index, score in search.search(query, top_k=2):
        print(f"score={score:.3f}", documents[index])
```
Run: `python tests/test_keyword.py`. You should see exact-term matching (`"HTTP
429"`) behave differently from semantic search — this is the concrete, hands-on
"why we need this" moment mirroring Deep Module 6 §8's `ERR_AUTH_4037` example, not
just a claim on paper.

### 6.3 — `src/hybrid_retriever.py` (new file — the fusion function, verified by hand first)

```python
# FILE: src/hybrid_retriever.py
# STATUS: new file
```
Build the fusion function exactly as derived in Deep Module 6 §12, and verify it by
hand on a tiny example before trusting it on real data — this verification snippet is
worth running once interactively, even though it's not part of the final file:
```python
def reciprocal_rank_fusion(result_lists, k=60):
    scores = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            idx = result["index"]
            scores[idx] = scores.get(idx, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

# Verify against Deep Module 6 §13's worked example (run this once, then delete it —
# it's a sanity check, not part of the file):
# dense = [{"index": "A"}, {"index": "B"}, {"index": "C"}, {"index": "D"}, {"index": "E"}]
# sparse = [{"index": "C"}, {"index": "B"}, {"index": "F"}, {"index": "A"}, {"index": "G"}]
# print(reciprocal_rank_fusion([dense, sparse]))
# Confirm B and C rise above A, matching the theory's prediction.
```

Now build the hybrid retriever, combining Module 3's vector search with the keyword
index above:
```python
from embedder import embed_texts

class HybridRetriever:
    def __init__(self, vector_store, keyword_index, documents, metadatas):
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.documents = documents
        self.metadatas = metadatas

    def vector_search(self, query, top_k=5):
        q_emb = embed_texts([query])[0]
        return self.vector_store.search(q_emb, top_k=top_k)  # must return {"index": i, ...}

    def keyword_search_results(self, query, top_k=5):
        return [{"index": i, "document": self.documents[i], "score": s}
                for i, s in self.keyword_index.search(query, top_k=top_k)]

    def retrieve(self, query, top_k=2):
        vector_results = self.vector_search(query, top_k=5)
        keyword_results = self.keyword_search_results(query, top_k=5)
        fused = reciprocal_rank_fusion([vector_results, keyword_results])
        return [{"document": self.documents[i], "metadata": self.metadatas[i], "score": s}
                for i, s in fused[:top_k]]
```

**Important — candidate count vs. context count, made explicit in code and worth
internalizing as a diagram:**
```
Vector candidates = 5
Keyword candidates = 5
                              HARD LLM LIMIT
       ↓                          TOP 2
   Fused pool (up to 10)     ────────→   small context
       ↓                                  ≤ 2048 tokens
  top_k=2 returned                            ↓
                                          Qwen 7B
```
This is safe because the 5+5 candidates are processed **locally during retrieval** —
the LLM only ever receives the final 2. Never confuse "how many results we searched"
with "how many we hand to the model" — Deep Module 7 narrows this gap further with
reranking, but the discipline starts here.

### 6.4 — `src/hybrid_retriever.py`'s known limitation, and the fix as a new feature

Your source course flags something worth taking seriously rather than quietly
patching: **the vector store side of this retriever calls `self.documents.index(...)`
internally to map a matched text back to its position.** This works fine for a
handful of documents, but is a real problem at scale — searching for an index by
scanning the whole list of documents (`O(n)` per lookup) is wasteful once you have
100,000 documents, and worse, `.index()` returns the position of the *first* matching
string, so **duplicate chunk text silently resolves to the wrong metadata.**

**The fix — stable IDs instead of list position — as a genuinely new addition your
source course promises but doesn't build until later:**
```python
# FILE: src/hybrid_retriever.py
# STATUS: edits the class above — replace list-position indexing with stable IDs
```
```python
class HybridRetriever:
    def __init__(self, vector_store, keyword_index, chunk_records):
        """chunk_records: list of {"id": str, "document": str, "metadata": dict} —
        replaces separate parallel `documents` / `metadatas` lists with one list of
        records, so every result carries its own stable id and can never be confused
        with another chunk that happens to have identical text."""
        self.vector_store = vector_store
        self.keyword_index = keyword_index
        self.chunk_records = chunk_records
        self.by_id = {r["id"]: r for r in chunk_records}   # O(1) lookup, not .index()

    def retrieve(self, query, top_k=2):
        vector_results = self.vector_store.search(query, top_k=5)     # now returns stable ids
        keyword_results = self.keyword_index.search(query, top_k=5)   # now returns stable ids
        fused = reciprocal_rank_fusion([vector_results, keyword_results])
        return [{"document": self.by_id[cid]["document"],
                 "metadata": self.by_id[cid]["metadata"], "score": s}
                for cid, s in fused[:top_k]]
```
**Why fix this now instead of leaving it as a known limitation like the source course
does?** Because Module 18 introduces `chunk_id` as a first-class, stable identifier
that survives across document versions — building the habit of using stable IDs
instead of list positions *now*, while the fix is small and the reason is obvious
(duplicate text = wrong metadata), makes Module 18's chunk-identity discussion land
as "oh, I already do this" instead of a retrofit across a dozen files.

### 6.5 — `tests/test_hybrid.py` (new file)

```python
# FILE: tests/test_hybrid.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from keyword_search import KeywordSearch

def test_rrf_rewards_cross_method_agreement():
    dense = [{"index": "A"}, {"index": "B"}, {"index": "C"}]
    sparse = [{"index": "C"}, {"index": "B"}, {"index": "A"}]
    fused = reciprocal_rank_fusion([dense, sparse])
    top_id = fused[0][0]
    assert top_id in ("B", "C"), "a document strong in both lists should rank highest"

def test_exact_term_query_beats_pure_semantic_miss():
    # Head-to-head comparison — the real proof of Deep Module 6 §4's claim.
    documents = ["Enterprise customers get 90 day refunds.",
                 "ERR_AUTH_4037 relates to token expiry.",
                 "General company background information."]
    keyword_index = KeywordSearch(documents)
    results = keyword_index.search("ERR_AUTH_4037", top_k=1)
    assert results[0][0] == 1, "exact error code should retrieve the matching document first"

if __name__ == "__main__":
    test_rrf_rewards_cross_method_agreement()
    test_exact_term_query_beats_pure_semantic_miss()
    print("All hybrid retrieval tests passed.")
```

### 6.6 — `src/hybrid_rag.py` (new file — wiring hybrid retrieval into generation)

```python
# FILE: src/hybrid_rag.py
# STATUS: new file. Mirrors src/rag.py from Module 1, but imports HybridRetriever
# instead of calling SimpleVectorStore.search() directly.
```
```python
from ollama import chat
from hybrid_retriever import HybridRetriever
# ... construct vector_store, keyword_index, chunk_records exactly as in Module 3/6.1 ...

def answer(question, retriever, model="qwen2.5:7b"):
    results = retriever.retrieve(question, top_k=2)
    context = "\n\n".join(r["document"] for r in results)
    prompt = f"""Answer the question using only the provided context.

Context:
{context}

Question:
{question}

If the context does not contain the answer, say:
"I don't know based on the provided context."
"""
    response = chat(model=model, options={"num_ctx": 2048, "num_predict": 200},
                     messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]
```
Re-run Module 1's anti-RAG test through this file to confirm grounding behavior still
holds with hybrid retrieval swapped in.

**Retrieval debugging becomes richer from this point on** — worth printing explicitly
rather than only the final fused result, since this is exactly the debugging
technique Deep Module 6 §13 and Module 16's trace-based debugging build on:
```
VECTOR RESULTS          KEYWORD RESULTS         FUSED
───────────────         ───────────────         ─────
1. Chunk A               1. Chunk C              1. Chunk C
2. Chunk B               2. Chunk F              2. Chunk A
3. Chunk C               3. Chunk A
4. Chunk D               4. Chunk H
5. Chunk E               5. Chunk B
```
If something goes wrong, you can now ask: did vector search fail? Did keyword search
fail? Did fusion fail? — instead of treating retrieval as one opaque operation, which
is precisely the shift from "developer" to "engineer" debugging habits Module 1
introduced and Module 16 formalizes.

**6.7. Head-to-head comparison** — run the *same* set of test queries through: (a)
vector only, (b) keyword only, (c) hybrid+RRF. Include at least 2 "exact code/rare
term" queries and 2 "paraphrase" queries. You should see hybrid win or tie on every
query, never lose to both individually.

**6.8. Build a tiny gold evaluation set and compute Recall@K by hand:**
```python
evaluation_data = [
    {"query": "What is the enterprise refund period?", "relevant_chunks": ["chunk_04"]},
    {"query": "How do I reset my password?", "relevant_chunks": ["chunk_12"]},
]

def recall_at_k(retriever, eval_data, k=5):
    total_recall = 0
    for item in eval_data:
        results = retriever.retrieve(item["query"], top_k=k)
        retrieved_ids = {r["metadata"]["chunk_id"] for r in results}
        relevant = set(item["relevant_chunks"])
        total_recall += len(retrieved_ids & relevant) / len(relevant)
    return total_recall / len(eval_data)
```
Run this for vector-only, keyword-only, and hybrid retrievers, and record the actual
numbers — this is your own version of Module 15's benchmark table, built from real
data instead of an example, and it directly reuses the pattern `src/
chunking_benchmark.py` established in Module 5.

**6.9. 3B/7B comparison, one more time, now with retrieval debugging in view.** Phase
A: switch `hybrid_rag.py` to `MODEL_FAST`, ask a few questions — you're checking
*retrieval plumbing* only. Phase B: switch to `MODEL_SMART`, ask the same
questions — now you're checking *grounded answer quality*. Remember the architectural
principle this proves: **the retrieval system is completely independent of the
generator** — nothing about `hybrid_retriever.py` needed to change between phases.

---

## Checkpoint
- [ ] Can explain, with a concrete example, a query where dense retrieval fails and sparse succeeds, and vice versa
- [ ] Can explain BM25's length-normalization behavior with the short-vs-long document example
- [ ] Can implement Reciprocal Rank Fusion from memory and verify it against a worked hand-example
- [ ] Understands why raw score addition across dense/sparse is invalid
- [ ] Can describe the full retrieval funnel from millions of chunks down to final context
- [ ] Has a working hybrid retriever measurably beating single-method retrieval on a mixed test set, with real Recall@K numbers

## Common mistakes
- Averaging or adding raw similarity/BM25 scores instead of fusing by rank
- Retrieving only a very small candidate set per method before fusion — fuse from a wider net (e.g. top-5 to top-100 depending on scale), then narrow downstream
- Assuming hybrid retrieval alone fixes hallucination or context-overload problems it was never meant to solve
- Skipping BM25 as "old-fashioned" — it remains a critical component precisely because dense retrieval systematically misses exact/rare-term queries
