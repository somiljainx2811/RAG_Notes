# Module 15 — RAG Evaluation, Benchmarking & Observability
*(Source: L22, L23, L27 — merged. This is the first genuinely new module past your
original 20-lesson batch. From here on, "is it good?" replaces "does it work?" as the
central question.)*

## 1. Why this module exists

A RAG system that *sounds* intelligent can still be fundamentally broken — it may
retrieve the wrong document, lose the correct evidence during reranking, compress away
the important sentence, hallucinate an answer, cite the wrong source, or become
dramatically slower after an "optimization." From this module onward, the question
changes from **building** RAG to **measuring** RAG.

## 2. RAG is a multi-stage system — evaluate every stage, not just the final answer

A common mistake: evaluate only `Question → Final Answer`. That's insufficient,
because:
```
                         ┌→ Retrieval
                         │
Query → Understanding ───┼→ Reranking
                         │
                         ├→ Context
                         │
                         └→ Generation
```
Each stage can fail independently. Example: `Retrieval = bad, Reranking = excellent,
Generation = excellent → Final answer = BAD`, because the correct evidence never
entered the pipeline in the first place. Evaluating only the final answer tells you
*that* something failed, never *what*.

## 3. The evaluation pyramid

```
                 ┌──────────────────────┐
                 │   User Satisfaction  │
                 └──────────┬───────────┘
                 ┌──────────▼───────────┐
                 │   Answer Quality     │
                 └──────────┬───────────┘
                 ┌──────────▼───────────┐
                 │   Faithfulness       │
                 └──────────┬───────────┘
                 ┌──────────▼───────────┐
                 │   Context Quality    │
                 └──────────┬───────────┘
                 ┌──────────▼───────────┐
                 │   Retrieval Quality  │
                 └──────────────────────┘
```
And underneath all of them: latency, cost, reliability, security.

## 4. Ground truth and the evaluation dataset

Before measuring anything: what *should* the system have retrieved and answered? A
dataset entry:
```json
{
  "query": "What is the parental leave policy?",
  "relevant_documents": ["D17"],
  "relevant_chunks": ["D17-C42"],
  "expected_answer": "Employees receive 20 weeks of parental leave.",
  "required_facts": ["20 weeks", "parental leave"]
}
```
**Your dataset matters more than your metric.** "95% accuracy" is meaningless if the
questions are trivial. A strong benchmark includes easy, medium, hard, ambiguous,
multi-hop, negative, temporal, long-context, and adversarial queries — mirroring
directly the failure modes built out across Deep Modules 6-13.

**Synthetic vs. human data.** Human-created: high quality, realistic, expensive, slow.
Synthetic (LLM-generated): cheap, scalable, but carries synthetic bias and
LLM-generated errors. Best practice: `Synthetic generation → Human validation →
Curated benchmark`.

## 5. Retrieval metrics — the full set, precisely defined

**Recall@K** — `relevant items retrieved in top K / total relevant items`. Worked
example: 3 relevant documents exist; top-5 retrieves 2 of them → `Recall@5 = 66.7%`.
**Recall places an upper bound on everything downstream** — no reranker, no prompt, no
LLM can recover evidence that was never retrieved (this is Deep Module 7 §9's
principle, restated as a measurement).

**Precision@K** — `relevant retrieved / K`. Recall and precision trade off: retrieve
almost everything → high recall, low precision. RAG retrieval typically favors high
recall first (broad candidate generation), then lets the reranker deliver precision —
exactly the funnel architecture from Deep Modules 6-7.

**Hit@K** — did *at least one* relevant result appear in top K? A simpler binary
signal.

**MRR (Mean Reciprocal Rank)** — averages `1/rank_of_first_relevant_result` across
queries. Distinguishes a system that finds the answer at rank 1 from one that finds it
at rank 10, even when both eventually achieve the same Recall@10.

**NDCG** — rewards both relevance *and* rank position when relevance is graded (0-5)
rather than binary. Two systems retrieving the identical document set can score very
differently on NDCG if one ranks the most relevant document first and the other ranks
it last.

## 6. The retrieval funnel as a measurement object

```
10,000,000 documents → Retriever → 100 candidates → Reranker → 20 candidates →
Context selector → 8 chunks → LLM → answer
```
Measure recall, precision, latency, and cost at **every transition**, not just the
start and end. This tells you exactly where the funnel is losing evidence or burning
time — e.g. discovering the reranker actually *pushes* the relevant item from rank 3
down to rank 15 (a reranker regression, invisible if you only measured retriever
Recall@20 and final answer accuracy).

## 7. Context metrics — the layer between retrieval and generation

**Context Recall** — did the final assembled context (after Deep Module 10's
dedup/compression/packing) contain all the facts needed? If ground truth needs facts
A, B, C and the final context only has A, B → `Context Recall = 2/3`, even if
retrieval itself found all three originally.

**Context Precision** — of what made it into the final context, how much was
actually useful? 7 chunks in context, only 3 useful → `Context Precision = 3/7`.

**Context Utilization** — did the model actually *use* the retrieved information, or
ignore relevant chunks that were present? Distinguishing "context had it but model
ignored it" from "context never had it" is exactly the Failure-3-vs-Failure-4
distinction from Deep Module 10 §32.

## 8. Generation metrics — precisely distinguished, not conflated

**Answer Correctness** — does the answer match the expected answer factually?

**Answer Relevance** — does the answer actually address the question asked, even if
factually true? ("How many vacation days?" answered with "founded in 1998, operates
in 40 countries" — factually true, answer relevance = poor.)

**Faithfulness** — is the answer supported by the *supplied context*, independent of
whether it's globally true? This is Deep Module 11 §5's groundedness-vs-correctness
distinction, now formalized as its own measured metric: context says "20 weeks," real
policy is "26 weeks," model says "26 weeks" → correctness may be high, faithfulness is
low (unsupported by what was actually retrieved); the reverse (model says "20 weeks,"
matching context but not reality) is faithful but incorrect. **A production RAG system
must optimize both** — they are not substitutes for each other.

## 9. Claim-level evaluation — the diagnostic upgrade

Instead of scoring a whole answer as one unit, decompose it (exactly as Deep Module
11's claim extraction does) and score each claim: *"Employees receive 20 weeks"* →
supported; *"The policy applies globally"* → unsupported; *"Employees can split the
leave"* → supported. `Faithfulness = supported_claims / total_claims` — a single
answer with one bad claim among four good ones scores 75%, not a binary pass/fail,
giving you a far more actionable signal than "the answer was wrong."

## 10. Citation evaluation — precision, recall, and entailment strength

**Citation Precision** — of the citations attached, how many actually support their
claim? **Citation Recall** — of the claims that needed a citation, how many got one?
**Citation Entailment strength** — a citation can be topically related without
actually proving the claim: claim *"Employees receive 20 weeks"* cited against a
document that only *"describes vacation benefits"* generally is weak entailment, even
though the citation isn't technically wrong-document. This directly extends Deep
Module 11 §16's "citation ≠ proof" principle into a measurable score.

## 11. LLM-as-judge — power and danger

LLMs can evaluate at a scale humans can't match. **But LLM judges are not ground
truth.** Known biases:
- **Verbosity bias** — judges may prefer longer, more "sophisticated-sounding"
  answers even when a terse correct answer ("20 weeks") is objectively better than
  a flowery, padded one that says the same thing.
- **Position bias** — in pairwise comparison (`A vs B`), some judges systematically
  favor whichever answer appears first or second. **Fix: run both `A vs B` and `B vs
  A`, then compare.**
- **Overconfidence/miscalibration** — a judge might assign high scores 90% of the
  time while humans only agree with those scores 60% of the time. **Always validate
  judges against human-labeled examples before trusting them at scale.**

## 12. Human evaluation — still essential

Humans remain necessary for new domains, high-risk systems, ambiguous questions,
safety-critical judgments, complex reasoning, and — importantly — **validating the
LLM judges themselves.** A useful rubric: Correctness (1-5), Relevance (1-5),
Faithfulness (1-5), Completeness (1-5).

**Inter-annotator agreement** matters too: if two humans score the same answer `4` and
`5`, that's reasonable agreement; `5` and `1` signals ambiguous guidelines or a poorly
specified rubric. **Evaluate your evaluators** — both the RAG system and the
evaluation system can contain bugs, and an uncalibrated evaluation system produces
confidently wrong signals about system quality.

## 13. Triangulated evaluation — using the right tool per claim type

```
                 Evaluation
                      │
       ┌──────────────┼───────────────┐
       ↓              ↓               ↓
   Programmatic     LLM Judge       Humans
       │              │               │
   deterministic    semantic        expert
```
Numeric answers → programmatic checks (exact string/number match, no LLM call needed —
echoing Deep Module 11 §24's deterministic-verification principle). Factual
support/faithfulness → LLM judge. Safety-critical claims → human review. **Use the
cheapest reliable method for each claim type**, not a uniform LLM-judge-for-everything
approach.

## 14. Composite scores and quality gates — why averaging is dangerous

You can build a weighted score: `RAG Score = 0.25×Retrieval + 0.20×Context +
0.30×Answer + 0.15×Faithfulness + 0.10×Citation`. **But a composite score can hide
catastrophic failures.** `Answer quality = 95%, Security = 40%` might still average to
a number that "looks good." **Critical metrics need hard thresholds, not weighted
averaging:**
```
Retrieval Recall@20 ≥ 95%
Faithfulness ≥ 95%
Citation precision ≥ 98%
P95 latency ≤ 2.5 sec
Unauthorized retrieval = 0
```
A release passes only if **all** required gates pass — this is dramatically safer than
`overall_score > 90`, because a single catastrophic metric (like unauthorized
retrieval) can never be averaged away by strong performance elsewhere.

## 15. Offline vs online evaluation

**Offline** — fixed benchmark, controlled, reproducible, fast iteration, but doesn't
capture real user behavior. **Online** — real traffic, real latency, real failures,
thumbs up/down, task completion, click-through, abandonment — noisy but reflects
actual production use. **You need both**: offline for development and regression
testing, online for validating that offline gains actually translate to better
real-world outcomes.

**A/B testing** — split traffic between old and new versions, measure differences in
answer quality, latency, cost, and failure rate directly on real usage. **Shadow
testing** — route production requests to a new system in parallel, without exposing
its output to users, purely for hidden evaluation before any real traffic risk.
**Canary deployment** — roll out gradually (1% → 5% → 25% → 100%), watching quality
gates at each step, rolling back immediately if any gate fails.

## 16. Regression testing — the discipline that prevents silent quality erosion

Suppose retrieval improves: `Recall@10: 90% → 95%`. Great. But faithfulness quietly
falls: `96% → 88%`. **You introduced a regression** — a change that looked like a pure
win on the metric you were watching actually broke something else entirely. This is
why every meaningful change (new embedding model, new reranker, new prompt, new
chunking strategy) should run the **full** evaluation suite — retrieval, context,
generation, safety, latency — not just the metric you were trying to improve.

## 17. Golden datasets — versioned, not ad hoc

A curated set of high-value questions with known-correct answers and evidence:
```json
{
  "id": "HR-042",
  "query": "How many vacation days do employees receive?",
  "gold_documents": ["handbook-v3"],
  "gold_chunks": ["vacation-4.2"],
  "required_claims": ["25 vacation days"]
}
```
**Version everything**: dataset version, model version, retriever version, reranker
version, prompt version, embedding version. `rag_eval_v1 → rag_eval_v2 → ...` — without
versioning, "our accuracy went from 88% to 91%" is unfalsifiable, because you can't be
sure the underlying benchmark stayed the same.

## 18. Experiment tracking

Every experiment run should record: experiment ID, dataset version, embedding model,
retriever config, top-K, reranker, compression method, LLM, prompt version,
temperature, latency, cost, and all metrics. `Experiment 142` should be fully
reproducible from this record alone — this is what lets a team confidently compare
architecture decisions months later, rather than relying on memory or informal notes.

## 19. The evaluation pipeline, end to end

```
                   CODE / MODEL CHANGE
                           ↓
                    Build Experiment
                           ↓
                    Run Golden Set
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
      Retrieval         Context         Generation
       Metrics           Metrics           Metrics
          └────────────────┼────────────────┘
                           ▼
                     Safety Tests
                           ↓
                    Cost / Latency
                           ↓
                     Compare Baseline
                           ↓
                    Quality Gate
                     /          \
                   PASS          FAIL
                    │              │
                    ▼              ▼
                 Deploy        Investigate
```

## 20. Observability — what happened on *this* request

Evaluation answers "is the system good?" **Observability** answers "what happened
during this specific request?" — essential for debugging a single user complaint, not
just tracking aggregate quality. A distributed trace with `trace_id = abc123` records
every stage: `query_rewrite, dense_search, sparse_search, fusion, reranker,
context_compression, LLM, citation_verification` — each independently inspectable.

**Latency breakdown, worked example.** Total: 1.8s. Breakdown: query rewrite 100ms,
dense retrieval 80ms, sparse retrieval 50ms, fusion 5ms, reranking 400ms, compression
250ms, LLM 850ms, citation checking 65ms. **Without this breakdown you might
mistakenly optimize retrieval** (130ms combined) when the real bottlenecks are the
LLM call and reranker (1,250ms combined) — this directly echoes Deep Module 7 §23's
latency-budget discipline, now applied as an ongoing observability practice rather
than a one-time design exercise.

**P50/P95/P99, restated for production monitoring** (Deep Module 3 §35): average
latency of 1 second can hide a P99 of 12 seconds — track all three, always, never just
the average.

## 21. Cost observability

Track cost per request explicitly: embedding cost + retrieval infrastructure +
reranker inference + LLM input tokens + LLM output tokens + tool calls. Worked
example: `$0.002 retrieval + $0.004 reranking + $0.030 generation + $0.003
verification = $0.039/request`. At 1,000,000 requests/month, that's **$39,000/month**
— a small per-request optimization compounds into a very real budget line at scale.

## 22. The quality-cost frontier

Maximum quality and minimum cost genuinely conflict. `System A: Quality=90, Cost=
$0.02`, `System B: Quality=94, Cost=$0.10`, `System C: Quality=93, Cost=$0.03`. System
C is likely the best engineering choice — nearly System B's quality at close to System
A's cost. This is **Pareto optimization**: among non-dominated options, choose based
on your actual constraints, not by chasing the single highest-quality option
regardless of cost.

## 23. The complete evaluation matrix

| Layer | Metrics |
|---|---|
| Retrieval | Recall@K, Precision@K, MRR, NDCG |
| Reranking | Recall@K after reranking, NDCG |
| Context | Recall, precision, coverage, redundancy |
| Generation | Correctness, relevance, completeness |
| Grounding | Faithfulness, citation entailment |
| Safety | Unauthorized retrieval, prompt injection resistance |
| Performance | P50/P95/P99 latency |
| Cost | Cost/request, tokens/request |
| Reliability | Error rate, timeout rate |
| Product | User satisfaction, task completion |

## 24. What should you optimize first? — a diagnostic order, not a preference

When quality is disappointing, check in this order (this is the practical, ordered
version of Deep Module 1's failure taxonomy, now backed by actual metrics):
```
1. Is the correct document indexed at all?
2. Can retrieval find it (Recall@K)?
3. Does reranking preserve it (Recall@K after reranking)?
4. Does the assembled context contain the necessary evidence (Context Recall)?
5. Is compression destroying information (compare pre/post-compression context)?
6. Is the LLM using the evidence (Context Utilization, Faithfulness)?
7. Are citations correct (Citation Precision/Entailment)?
```
Each numbered step corresponds to a metric you can actually compute — "improve
quality" stops being vague once you have this checklist backed by real numbers at
each stage.

---

## Practical Lab 15 — A Reproducible RAG Evaluation Framework
**MODEL:** `qwen2.5:7b` for LLM-judge and claim extraction; `llama3.2:3b` for cheap
plumbing checks

> Modules 15 onward extend `local_rag_lab/` past what your source course's
> practicals (`P0-P14`) cover — from here on, file placement follows the same
> conventions `00_PROJECT_STRUCTURE.md` established, applied to genuinely new
> territory (evaluation, debugging, security, and beyond) rather than lifted
> directly from a source practical lesson.

### 15.1 — `data/eval_cases.json` (new file — gold evaluation data as data, not code)

```
# FILE: data/eval_cases.json
# STATUS: new file
```
```json
[
  {"id": "HR-042", "query": "How many vacation days do employees receive?",
   "gold_chunks": ["chunk_12"], "expected_answer": "25 vacation days",
   "required_claims": ["25 vacation days"]}
]
```
**Why JSON in `data/` instead of a Python list inside `eval_framework.py`?** Because
this file is going to grow — Module 15 §17 explicitly calls for a *versioned* golden
dataset (`rag_eval_v1 → rag_eval_v2 → ...`), and a growing, versioned dataset that
non-engineers might eventually contribute to belongs in a plain data file, not
buried inside application code. It also means `eval_framework.py` can load different
dataset versions without any code change — exactly the separation of concerns
`document_model.py` vs. `extraction_pipeline.py` established back in Module 4.

### 15.2 — `src/eval_framework.py` (new file)

```python
# FILE: src/eval_framework.py
# STATUS: new file. Imports claim_verifier.py (Module 11) rather than
# reimplementing claim extraction/verification — evaluation should measure the
# SAME grounding logic your pipeline actually uses in production, not a
# parallel, possibly-divergent copy of it.
```
```python
import json
import time
from claim_verifier import ClaimVerifier

def load_eval_cases(path="data/eval_cases.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def recall_at_k(retrieved_ids, gold_ids, k):
    top_k = set(retrieved_ids[:k])
    return len(top_k & set(gold_ids)) / len(gold_ids)

def mrr(retrieved_ids, gold_ids):
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_ids:
            return 1 / rank
    return 0.0

def context_recall(context_chunks, required_facts):
    context_text = " ".join(context_chunks).lower()
    found = [f for f in required_facts if f.lower() in context_text]
    return len(found) / len(required_facts)

def faithfulness_score(answer, context_chunks, verifier: ClaimVerifier):
    claims = verifier.extract_claims(answer)
    if not claims:
        return 1.0
    supported = 0
    for claim in claims:
        mapping = verifier.map_claims_to_evidence([claim], context_chunks)[0]
        verdict = verifier.verify_claim(claim, mapping["chunk"])
        if verdict == "ENTAILMENT":
            supported += 1
    return supported / len(claims)

def quality_gate(results: dict) -> bool:
    """Hard thresholds, never a weighted composite score (§14) — a release passes
    only if EVERY gate passes, so a catastrophic single metric can never be
    averaged away by strong performance elsewhere."""
    return (
        results["recall_at_10"] >= 0.90 and
        results["faithfulness"] >= 0.90 and
        results["p95_latency_ms"] <= 2500
    )

def run_evaluation_case(case, rag_pipeline_fn, verifier: ClaimVerifier):
    start = time.perf_counter()
    result = rag_pipeline_fn(case["query"])
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "id": case["id"],
        "retrieval": {"recall_at_5": recall_at_k(result["retrieved_ids"], case["gold_chunks"], 5)},
        "context": {"recall": context_recall(result["context_chunks"], case["required_claims"])},
        "answer": {"faithfulness": faithfulness_score(result["answer"], result["context_chunks"], verifier)},
        "performance": {"latency_ms": latency_ms},
    }

def run_full_suite(rag_pipeline_fn, cases_path="data/eval_cases.json"):
    verifier = ClaimVerifier()
    cases = load_eval_cases(cases_path)
    return [run_evaluation_case(case, rag_pipeline_fn, verifier) for case in cases]
```

### 15.3 — `src/llm_judge.py` (new file — kept separate from `eval_framework.py` deliberately)

```python
# FILE: src/llm_judge.py
# STATUS: new file
```
```python
from ollama import chat

def llm_judge_pairwise(question, answer_a, answer_b, model="qwen2.5:7b"):
    def ask(a_first, b_first):
        prompt = f"""Question: {question}
Answer A: {a_first}
Answer B: {b_first}
Which answer is more correct and relevant? Reply with exactly "A" or "B"."""
        r = chat(model=model, options={"num_predict": 5},
                  messages=[{"role": "user", "content": prompt}])
        return r["message"]["content"].strip().upper()

    result_1 = ask(answer_a, answer_b)
    result_2 = ask(answer_b, answer_a)   # swapped order
    if result_1 == "A" and result_2 == "B":
        return "A"
    if result_1 == "B" and result_2 == "A":
        return "B"
    return "TIE"   # inconsistent across order = position bias detected, treat as tie
```
**Why a separate file from `eval_framework.py`?** `eval_framework.py`'s functions are
all either deterministic (`recall_at_k`, `context_recall`) or reuse an already-tested
component (`faithfulness_score` calls into `ClaimVerifier`). `llm_judge.py` is
different in kind: it's a *second, independent* LLM call whose entire purpose is
judging quality, and it carries its own specific bias risks (§11) that deserve to be
tested and reasoned about in isolation — mirroring exactly why `abstractive_compress`
got its own file (`compression.py`) separate from the deterministic
`ContextAssembler` back in Module 10.

Test this deliberately with a terse-but-correct answer vs. a verbose-but-equally-correct
one (mirroring §11's "20 weeks" vs. flowery paraphrase example) and check whether your
judge shows verbosity bias.

### 15.4 — `tests/test_eval_framework.py` (new file)

```python
# FILE: tests/test_eval_framework.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from eval_framework import recall_at_k, mrr, context_recall, quality_gate

def test_recall_at_k_partial_match():
    assert recall_at_k(["a", "x", "b"], ["a", "b", "c"], k=3) == 2/3

def test_mrr_rewards_early_rank():
    assert mrr(["x", "a"], ["a"]) == 0.5
    assert mrr(["a", "x"], ["a"]) == 1.0

def test_quality_gate_fails_on_single_bad_metric():
    good_but_one_bad = {"recall_at_10": 0.99, "faithfulness": 0.99, "p95_latency_ms": 5000}
    assert quality_gate(good_but_one_bad) is False, "one failing gate should fail the whole check"

if __name__ == "__main__":
    test_recall_at_k_partial_match()
    test_mrr_rewards_early_rank()
    test_quality_gate_fails_on_single_bad_metric()
    print("All eval framework tests passed.")
```

### 15.5 — `src/run_regression_suite.py` (new file — the script you'll actually run repeatedly)

```python
# FILE: src/run_regression_suite.py
# STATUS: new file
```
```python
from eval_framework import run_full_suite, quality_gate

def summarize(results):
    n = len(results)
    avg_recall = sum(r["retrieval"]["recall_at_5"] for r in results) / n
    avg_faithfulness = sum(r["answer"]["faithfulness"] for r in results) / n
    p95_latency = sorted(r["performance"]["latency_ms"] for r in results)[int(n * 0.95)]
    gate_input = {"recall_at_10": avg_recall, "faithfulness": avg_faithfulness,
                  "p95_latency_ms": p95_latency}
    return gate_input, quality_gate(gate_input)

if __name__ == "__main__":
    from hybrid_rag import answer as rag_pipeline_fn   # your capstone pipeline
    results = run_full_suite(rag_pipeline_fn)
    summary, passed = summarize(results)
    print("SUMMARY:", summary)
    print("QUALITY GATE:", "PASS" if passed else "FAIL")
```
Run: `python src/run_regression_suite.py` **every time you change anything** in the
pipeline — this is the single most important habit this module teaches. Pick a
baseline configuration, then deliberately change one thing (e.g. `CHUNK_SIZE` in
`config.py`, or comment out the reranking step in `hybrid_retriever.py`) and confirm
this script catches both the improvement in the metric you targeted *and* any
regression in a metric you weren't watching.

---

## Checkpoint
- [ ] Can explain why evaluating only the final answer misses which stage actually failed
- [ ] Can compute Recall@K, MRR by hand, and explain what NDCG adds over both
- [ ] Can distinguish faithfulness from correctness with a worked example
- [ ] Understands claim-level evaluation and why it's more actionable than whole-answer scoring
- [ ] Can name at least 3 LLM-judge biases and one mitigation for each
- [ ] Understands why composite scores can hide catastrophic failures, and can write a quality-gate check instead
- [ ] Can distinguish offline, online, A/B, shadow, and canary evaluation and when each is appropriate
- [ ] Has a working evaluation framework producing a structured per-case record across retrieval, context, and generation

## Common mistakes
- Evaluating only final-answer accuracy, with no visibility into which stage caused a failure
- Trusting an LLM judge without validating it against human-labeled examples first
- Averaging a composite quality score that hides a catastrophic single-metric failure (e.g. security)
- Changing one component and only checking the metric you expected to improve, missing a regression elsewhere
- Running an unversioned benchmark, making "did we actually improve?" unfalsifiable over time
