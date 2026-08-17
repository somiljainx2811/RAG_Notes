# Deep Module 12 — Multi-Hop RAG & Iterative Retrieval

## 1. Moving beyond single-hop RAG

We now move beyond the assumption that `One query → one retrieval operation → one
answer`. That architecture works surprisingly well for simple questions. But many
real-world questions require multiple pieces of evidence connected across documents.
This is where Multi-Hop RAG becomes important.

## 2. The limitation of single-hop RAG, worked through in full

Suppose we have these documents:
```
D1: "Project Atlas was led by Sarah Chen."
D2: "Sarah Chen joined Acme in 2018."
D3: "Acme acquired VectorLabs in 2021."
D4: "VectorLabs developed the Orion system."
```
User asks: *"Which system was developed by the company acquired by the company where
Project Atlas's leader worked?"* This requires: `Project Atlas → Sarah Chen → Acme →
VectorLabs → Orion`. **A single retrieval query may not retrieve all four documents**
— the query text itself doesn't share strong lexical or even semantic overlap with
D4's content about Orion; you can only get there by first discovering the intermediate
entities.

## 3. What is multi-hop retrieval?

Multi-hop retrieval means **retrieving evidence through multiple connected retrieval
steps.** Instead of `Query → Retrieve → Answer`, we have:
```
Query → Retrieve → Reason → New query → Retrieve → Reason → Answer
```

## 4. Why top-K retrieval fails, with real numbers

Suppose `top_k = 5`. The initial query retrieves `D1, D7, D12, D18, D22`. But the
document required for the second hop is `D43` — it wasn't in the initial top-5. So
even though D43 is crucial to the answer, **the system never sees it.** This gives us
an important distinction: **initial retrieval recall ≠ multi-hop evidence recall** — a
system can have excellent Recall@5 for the *literal query text* while still
completely failing to surface the evidence actually needed to answer a multi-hop
question, because that evidence was never going to match the original query directly.

## 5. The core multi-hop problem

The retrieval system must discover: `Evidence A → Entity/fact → Evidence B →
Entity/fact → Evidence C`. **The output of one retrieval stage becomes the input to
the next.** This is fundamentally different from ordinary semantic search, where every
query is independent and self-contained.

## 6. Query decomposition, applied to the worked example

Break *"Which system was developed by the company acquired by the company where
Project Atlas's leader worked?"* into:
```
Q1: Who led Project Atlas?
Q2: Where did that person work?
Q3: Which company did that company acquire?
Q4: What system did the acquired company develop?
```
Now each sub-question is dramatically easier to retrieve for individually — each one
is a simple, single-fact lookup rather than a compound chain.

## 7. Decomposition architecture

```
                    COMPLEX QUERY
                         │
                         ▼
                  QUERY PLANNER
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
         Q1             Q2             Q3
          │              │              │
          ▼              ▼              ▼
      Retrieval       Retrieval       Retrieval
          │              │              │
          └──────────────┼──────────────┘
                         ▼
                    EVIDENCE JOIN
                         │
                         ▼
                       ANSWER
```
The critical component is the **query planner**.

## 8. Query planning — what a planner actually determines

A planner determines: what do I need to know first? What depends on what? What can be
retrieved independently? What must happen sequentially? For example, `Q1 → Q2 → Q3 →
Q4` is strictly sequential (each depends on the previous). But `Q1 ── Q4, Q2 ──┘` may
allow **parallel** retrieval if Q1 and Q2 are independent facts that both feed into
Q4. This becomes a **dependency graph**, not just a linear list.

## 9. The retrieval dependency graph

Represent `Q1 → Q2 → Q3 → Q4` (fully sequential) or `Q1 ──┐, Q2 ──┴──→ Q3` (partial
parallelism) explicitly. This lets us reason about dependencies, parallelism, latency,
and failure propagation — a dependency-aware planner can run independent sub-queries
concurrently (echoing Deep Module 8's parallel-retrieval discussion), reducing
wall-clock latency compared to a naive fully-sequential execution.

## 10. Intermediate answers and evidence-conditioned retrieval

Suppose `Q1: "Who led Project Atlas?"` and retrieved evidence gives `Sarah Chen`. Now
we have an intermediate result: `answer_1 = Sarah Chen`. The next query becomes
*"Where did Sarah Chen work?"* — this is **evidence-conditioned retrieval**: **the
next query depends on the result of the previous step**, not just on the original
question in isolation. This is the key mechanical difference between decomposition
(Deep Module 8, where all sub-queries are generated up front from the original
question alone) and true iterative multi-hop retrieval (where each query is generated
*after seeing* the previous hop's actual results).

## 11. Iterative retrieval, in pseudocode

```python
evidence = []
question = original_query

while not enough_information(evidence):
    result = retrieve(question)
    evidence.append(result)
    question = generate_next_question(original_query, evidence)
```
This is the basic idea behind iterative RAG.

## 12. The general retrieval loop

```
Question
   ↓
Plan
   ↓
Retrieve
   ↓
Observe
   ↓
Reason
   ↓
Need more information?
   │
   ├── YES → New retrieval
   │
   └── NO
        ↓
      Answer
```
This is extremely powerful. **But it introduces new failure modes.**

## 13. Failure mode — infinite retrieval

Suppose the agent repeatedly thinks *"I need more information"* — then
`retrieve → reason → retrieve → reason → retrieve → ...` indefinitely. This can
create `latency → ∞`, `cost → ∞`. **Production systems therefore need stopping
criteria** — this isn't optional polish, it's a hard requirement for any iterative
retrieval loop deployed to real users.

## 14. Agent stopping criteria — the full set

```
stop if:
    evidence coverage >= threshold
OR:
    answer confidence >= threshold
OR:
    max_iterations reached
OR:
    no_new_information detected
OR:
    retrieval quality declining
```
For example: `MAX_HOPS = 4`. This prevents runaway loops — always enforce a hard
ceiling in code, never rely solely on the model deciding when it's "done," exactly as
Deep Module 8's agentic-retrieval discussion warned.

## 15. No-new-information detection

Suppose retrieval repeatedly returns `D1, D2, D3`, and the next iteration again
returns `D1, D2, D3`. **The agent isn't learning anything new** — `new_information =
0`. We can stop. This is a simple but powerful optimization: comparing each hop's
retrieved set against everything already collected, and treating a near-total overlap
as a signal that further hops won't help.

## 16. Evidence coverage — a quantifiable stopping signal

Suppose the original question requires `Fact A, Fact B, Fact C, Fact D`. Current
evidence contains `A, B, C`. Then `coverage = 3/4 = 75%`. The agent may decide
`coverage < 90% → retrieve more`. **This is a conceptual architecture; exact
thresholds need empirical tuning** on your own workload, not borrowed from a tutorial.

## 17. Multi-hop doesn't necessarily mean multiple documents

A hop can also mean `entity → attribute → relation → entity`, traversed *within* a
single rich document or a small connected cluster of documents. For example: `Company
A → acquired → Company B → developed → Product C → launched → Year D`. This is a
**knowledge traversal problem** — and it leads directly into knowledge graphs, the
subject of Deep Module 13.

---

## Practical Lab 12 — A Controlled Iterative Multi-Hop Retriever
**MODEL:** `llama3.2:3b` for the hop-planning step (fast, frequent calls); `qwen2.5:7b`
for final answer generation

### 12.1 — `src/config.py` (edits the file — the safety envelope for this lab, non-negotiable)

```python
# FILE: src/config.py
# STATUS: edits the file — add these four lines to their own MULTI-HOP section
```
```python
MAX_HOPS = 2                 # deliberately small — see the note below
MAX_NEXT_QUERIES = 1
MIN_NEXT_QUERY_LENGTH = 8
MAX_HOP_EVIDENCE = 3          # top evidence items kept per hop
```
**Why `MAX_HOPS = 2` and not 3 or higher, at least while you're learning this?**
Because this is explicitly your **first agentic resource boundary** — the first
config value in the whole project whose entire job is preventing a loop, not tuning
quality. Starting deliberately small (`2`, not `5`) makes it fast and cheap to run
the runaway-loop test in step 12.7 below without burning through your hardware
budget, and it's easy to raise later once you trust the guards around it. Later
modules (Deep Module 12 §14's full list: token budgets, time budgets, tool budgets,
confidence thresholds, termination policies) generalize this single hop budget into a
much richer resource-governance system — this is the seed of all of that.

### 12.2 — `src/iterative_retriever.py` (new file — the core of this module)

```python
# FILE: src/iterative_retriever.py
# STATUS: new file. Reuses HybridRetriever (Module 7) and EvidenceAggregator
# (Module 9) rather than re-implementing retrieval or ranking — this file's only
# new responsibility is the LOOP and its stopping logic.
```
```python
from ollama import chat
from config import MAX_HOPS, MIN_NEXT_QUERY_LENGTH, MAX_HOP_EVIDENCE

class IterativeRetriever:
    def __init__(self, retriever, aggregator, model="llama3.2:3b"):
        self.retriever = retriever
        self.aggregator = aggregator
        self.model = model

    def retrieve(self, initial_query):
        hop_history = []
        current_query = initial_query
        seen_queries = set()

        for hop in range(1, MAX_HOPS + 1):
            normalized_query = current_query.strip().lower()
            if normalized_query in seen_queries:
                break                                   # §15: repeating a query = no new info
            seen_queries.add(normalized_query)

            evidence = self._retrieve_for_query(current_query)
            hop_history.append({"hop": hop, "query": current_query, "evidence": evidence})

            if hop >= MAX_HOPS:
                break                                    # §14: hard ceiling, always enforced

            next_query = self._generate_next_query(initial_query, hop_history)
            if not next_query or len(next_query) < MIN_NEXT_QUERY_LENGTH:
                break
            current_query = next_query

        return hop_history

    def _retrieve_for_query(self, query):
        candidates = self.retriever.retrieve_candidates(query)     # Module 7's wide candidate set
        evidence = self.aggregator.rank_query_evidence(query, candidates)  # Module 9's local ranking
        return evidence[:MAX_HOP_EVIDENCE]

    def _generate_next_query(self, original_query, hop_history):
        evidence_text = self._format_evidence(hop_history)
        prompt = f"""You are a controlled multi-hop retrieval planner.

The original user question is:
{original_query}

The system has already retrieved the following evidence:
{evidence_text}

Determine whether another retrieval step could help answer the original question.

Rules:
- Generate at most one next search query.
- The query must depend on information discovered in the retrieved evidence.
- Do not answer the question.
- Do not invent entities.
- Do not introduce facts absent from the evidence.
- If another retrieval step is unnecessary, return exactly: STOP
- Return only the next search query or STOP.

Next query:""".strip()

        response = chat(model=self.model, options={"num_predict": 96, "temperature": 0.0},
                         messages=[{"role": "user", "content": prompt}])
        text = response["message"]["content"].strip()
        if not text or text.upper() == "STOP":
            return None
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return lines[0] if lines else None

    @staticmethod
    def _format_evidence(hop_history):
        parts = []
        for hop in hop_history:
            parts.append(f"HOP {hop['hop']}")
            parts.append(f"QUERY: {hop['query']}")
            for evidence in hop["evidence"]:
                parts.append("EVIDENCE:")
                parts.append(evidence["document"])
        return "\n\n".join(parts)
```

**Why the small model here specifically, worth calling out since it's easy to
default to your best model out of habit:** notice `model="llama3.2:3b"` in the
constructor default. The planning step only ever answers two narrow questions —
*"should we retrieve again?"* and, if so, *"what should we search for?"* — a
lightweight reasoning/planning task, not the kind of nuanced synthesis Module 11's
final answer generation needs. So: `LLM generation (planning) → Llama 3.2 3B`, while
`final answer → Qwen 7B`, preserving your hardware budget exactly as Module 1's
resource governor intended — the fast/smart split isn't just a development
convenience, it's load-bearing in the finished pipeline.

**Why `seen_queries` matters, made concrete.** Imagine the planner generates *"Who
created Framework X?"*, evidence comes back inconclusive, and — without this guard —
the planner generates the exact same question again next hop. Without `seen_queries`,
that can repeat indefinitely: `Q1 → Q2 → Q2 → Q2 → ...`. The `seen_queries` set
catches this the moment it happens and breaks the loop — this is a second, independent
agentic control mechanism alongside `MAX_HOPS`, not a substitute for it: `MAX_HOPS`
catches "too many *distinct* hops," `seen_queries` catches "stuck asking the *same*
thing."

### 12.3 — `src/inspect_hops.py` (new file — your debugging tool for this module)

```python
# FILE: src/inspect_hops.py
# STATUS: new file
```
```python
from hybrid_retriever import HybridRetriever
from evidence_aggregator import EvidenceAggregator
from iterative_retriever import IterativeRetriever

def main():
    # ... construct retriever and aggregator exactly as in Modules 7/9 ...
    iterative = IterativeRetriever(retriever, aggregator, model="llama3.2:3b")

    question = input("Question: ").strip()
    if not question:
        return

    history = iterative.retrieve(question)

    print("\nMULTI-HOP RETRIEVAL")
    for hop in history:
        print("\n====================")
        print(f"HOP {hop['hop']}")
        print("QUERY:")
        print(hop["query"])
        print("\nEVIDENCE:")
        for index, evidence in enumerate(hop["evidence"], start=1):
            print(f"\nEvidence {index}")
            print("Score:", evidence["rerank_score"])
            print(evidence["document"])

if __name__ == "__main__":
    main()
```
Run: `python src/inspect_hops.py`. This is your primary tool for everything in the
rest of this lab — every test below is really just "run `inspect_hops.py` with a
specific kind of question and read what comes out."

**12.4. Reproduce the exact worked example from §2.** Build a tiny 4-document test
corpus matching `D1: "Project Atlas was led by Sarah Chen"`, `D2: "Sarah Chen joined
Acme in 2018"`, `D3: "Acme acquired VectorLabs in 2021"`, `D4: "VectorLabs developed
the Orion system"`. Ask the compound question through `inspect_hops.py` and watch the
planner generate `Q1 → Q2 → Q3` matching §6's decomposition, discovering each entity
in sequence. This is the single clearest way to see multi-hop retrieval actually
working, since you can verify every intermediate step by inspection.

### 12.5 — `tests/test_iterative_retriever.py` (new file)

```python
# FILE: tests/test_iterative_retriever.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from iterative_retriever import IterativeRetriever
from config import MAX_HOPS

def test_stops_at_max_hops(retriever, aggregator):
    iterative = IterativeRetriever(retriever, aggregator)
    history = iterative.retrieve("some question that always finds a next hop")
    assert len(history) <= MAX_HOPS, "loop exceeded the configured hop ceiling"

def test_single_fact_question_stops_after_one_hop(retriever, aggregator):
    iterative = IterativeRetriever(retriever, aggregator)
    history = iterative.retrieve("What is our vacation policy?")   # simple, single-fact
    assert len(history) == 1, "a simple question should not manufacture unnecessary hops"

if __name__ == "__main__":
    print("Wire in your retriever/aggregator fixtures, then run these two tests.")
```

**12.6. Break it on purpose — the single-hop test.** Feed a *simple* single-fact
question through `inspect_hops.py` and confirm it correctly stops after hop 1 (`STOP`
returned immediately) rather than manufacturing unnecessary extra hops. A planner
that always finds "one more useful query" regardless of the question is a planner you
can't trust in production — this test directly validates that your planner respects
§17's principle that not every question needs multiple hops.

**12.7. Runaway-loop test — reproducing the exact failure mode §11's `MAX_HOPS`
guard prevents, deliberately.** Temporarily set `MAX_HOPS = 10` in `config.py` and
remove the `seen_queries` check from `iterative_retriever.py`, run a question the
planner tends to loop on (or one entirely outside your corpus, where it may keep
"trying"), and observe the failure mode directly. Then restore both guards and
`MAX_HOPS = 2` and confirm the loop terminates correctly. This makes the necessity of
every guard concrete rather than theoretical — you should be able to point at the
exact line of code that stopped the runaway behavior.

**12.8. Ungrounded-planner test.** Deliberately weaken the planner prompt in
`_generate_next_query` (remove "Do not invent entities") and check whether it starts
generating follow-up queries about entities that were never actually retrieved — a
live demonstration of why the evidence-conditioning constraint must be enforced in
the prompt, not assumed.

**12.9. Raise the hop budget deliberately, once you trust the guards.** Change
`MAX_HOPS` from `2` to `3` or `4` in `config.py`, re-run a genuinely complex question
through `inspect_hops.py`, and confirm the additional hop headroom is actually used
productively (new evidence discovered) rather than just adding latency for no
benefit — this is your first hands-on encounter with the latency-vs-capability
tradeoff Module 19 formalizes.

---

## Checkpoint
- [ ] Can explain, with the Project Atlas worked example, why single-hop retrieval fails on chained questions
- [ ] Can distinguish initial retrieval recall from multi-hop evidence recall precisely
- [ ] Can distinguish query decomposition (parallel, pre-planned) from iterative retrieval (sequential, evidence-conditioned)
- [ ] Can name all the stopping criteria for iterative retrieval and why each is needed
- [ ] Understands why the "next query" planner must be constrained to evidence-only reasoning
- [ ] Has a working multi-hop retriever that correctly reconstructs the full entity chain on a known test case
- [ ] Has reproduced the runaway-loop failure mode deliberately, and confirmed each guard prevents it

## Common mistakes
- No hard `MAX_HOPS` ceiling — an unconstrained loop can run indefinitely on some queries
- Letting the planner "answer" mid-loop instead of strictly planning the next query
- Not deduplicating evidence across hops, quietly wasting later context budget (Module 10)
- Treating every question as multi-hop — needlessly looping on simple single-fact queries
- Generating the next query from the original question alone instead of from the accumulated evidence — this collapses iterative retrieval back into ordinary multi-query retrieval
- Trusting the planner not to hallucinate entities without an explicit constraint and a real test verifying it
