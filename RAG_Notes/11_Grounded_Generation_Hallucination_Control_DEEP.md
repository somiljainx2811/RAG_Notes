# Deep Module 11 — Grounded Generation, Hallucination Control & Answer Verification


## 1. Where we start — a major transition point

Up to now, we've built: `User Query → Query Processing → Dense Retrieval ─ Fusion,
Sparse Retrieval ─┘ → Reranking → Context Engineering → Context Assembly`. Now we
have to answer the hardest question: **how do we make the LLM generate an answer that
is actually supported by the retrieved evidence?** Retrieving the correct document is
not enough.

## 2. The fundamental RAG equation

A useful mental model:
```
Answer = f(Query, Evidence, Instructions, Model)
```
The model has access to `Query + Retrieved Evidence + Instructions`. But **the model
can still generate information that isn't supported by the evidence.** That's
hallucination.

## 3. What exactly is hallucination? A precise taxonomy, worked through one type at a time

People often use "hallucination" loosely for several genuinely different failures. We
should separate them.

**Type 1 — Unsupported claim.** Context says: *"Refunds are available within 90
days."* Model says: *"Refunds are available within 90 days and require manager
approval."* The manager approval wasn't in the evidence — it's an **unsupported
claim**, added on top of an otherwise correct statement.

**Type 2 — Contradiction.** Context says: `Refund period = 90 days`. Model says:
`Refund period = 30 days`. That's worse — **the answer directly contradicts the
evidence** it was supposedly grounded in.

**Type 3 — Knowledge leakage.** Context doesn't mention something, but the model uses
information from its pretrained knowledge instead. Context: *"Company's internal
refund policy..."* Model: *"According to the company's 2024 policy..."* — even though
the model had no evidence for that specific year. The model's own training-time
knowledge "leaked" into an answer that should have been strictly evidence-bound.

**Type 4 — Incorrect reasoning.** The evidence is correct: `90-day refund period`,
`Purchase date = Jan 1`. Model calculates: `Refund expires March 15` — when the
correct date is actually April 1. **The evidence was retrieved correctly. The
reasoning was wrong.** This is a pure generation-stage arithmetic/logic failure, with
no retrieval or grounding problem at all.

## 4. Groundedness

This gives us a key concept: **Groundedness** — an answer is grounded when its claims
are supported by the provided evidence: `Evidence → Claim`, and there should be a
defensible relationship between them.

## 5. Faithfulness vs correctness — a distinction worth internalizing precisely

Suppose retrieved context says: *"Employees receive 20 vacation days."* Model answers:
*"Employees receive 20 vacation days."* That's `Grounded = Yes, Correct = Probably`.
But suppose the *real* company policy is actually 25 days, and the retrieved document
is simply out of date. **The answer is grounded in the supplied evidence but globally
incorrect.** Therefore: **Groundedness ≠ Truth.** A RAG system can be perfectly
faithful to bad evidence — this is exactly why data quality (Module 4) and freshness
(Module 9) matter as much as generation-stage faithfulness; grounding alone cannot fix
a corpus that's simply wrong.

## 6. The evidence pipeline, with a new stage added

A mature system needs: `Knowledge Base → Retrieval → Evidence → Generation → Claims →
Verification → Answer`. Notice the new stage: **Verification** — this is what the rest
of this module builds.

## 7. The simplest grounding prompt, and why it isn't enough

A basic RAG prompt: *"Answer the question using only the provided context. If the
answer cannot be determined from the context, say you don't know. Context: {context}
Question: {query}"* This is useful. **But it isn't a security boundary or a
guarantee.** The model can still violate it.

**Why prompting alone isn't enough, worked example.** Context: *"Refunds are
available within 90 days."* Question: *"Do refunds require manager approval?"* Model:
*"Yes, manager approval is required."* — even though the prompt explicitly said "use
only the context," and nothing about manager approval was in the context at all. The
model may still generate unsupported information despite clear instructions.
Therefore: `Prompting → behavioral guidance`, `Verification → actual system control`
— **we need both.**

## 8. Answerability

Before generating an answer, ask: **does the evidence actually contain enough
information to answer the question?** This is answerability detection. Example:
question *"What is the enterprise refund period?"* evidence *"Enterprise customers may
request refunds within 90 days."* → answerable = YES. Now: question *"What happens if
the customer violates the refund policy?"* with the same evidence → answerable = NO.
**The system should ideally abstain here.**

## 9. Abstention — not a failure state, often a sign of a better system

A trustworthy RAG system needs to know when to say *"I don't have enough information
to answer that."* This is not failure. Consider: **System A** answers every question,
`Accuracy = 75%`. **System B** answers only answerable questions and correctly
abstains on the rest, `Accuracy = 95%` (on the questions it does answer). **If System
B correctly abstains on uncertain questions, it may be much more useful overall** —
even though it "answers" fewer questions, the ones it does answer are far more
trustworthy, and knowing when it's declining to guess is itself valuable information
for the user.

## 10. Selective prediction, and the hard measurement problem underneath it

We can think of the system as choosing `Answer` or `Abstain` based on confidence:
```
Decision = Answer   if confidence ≥ threshold
           Abstain  if confidence < threshold
```
But the difficult part is: **how do we measure confidence?** LLM confidence scores
are not automatically trustworthy — a model saying "I'm confident" is not the same as
the model actually being right, and this gap is exactly what the rest of this module
addresses.

## 11. Retrieval confidence — useful signals, with an important caveat

We can use signals such as top retrieval score, score gap, number of supporting
chunks, reranker score, source authority, document freshness, evidence agreement.
Example: `Top result = 0.94, Second = 0.93, Third = 0.91` (tight cluster, weak signal
about which is truly best) versus `Top result = 0.94, Second = 0.51, Third = 0.43`
(strong separation, the top result stands out clearly). The second case might indicate
stronger concentration around one genuinely relevant result. **But again: retrieval
score is not answer confidence** — a strong retrieval score tells you the evidence was
found well; it says nothing about whether the *generation* step used that evidence
correctly.

## 12. Evidence sufficiency — a sharper question than "was something retrieved"

A stronger system asks: **does the evidence support the exact question?** Question:
*"Can enterprise customers request refunds after 60 days?"* Evidence: *"Enterprise
customers can request refunds within 90 days."* This supports the answer *"Yes, 60
days is within the 90-day period"* — a genuine logical inference from the evidence.
Now consider evidence: *"Customers can request refunds."* — this does **not**
establish "90 days" at all. **So the answer should not invent the missing detail**,
even though it might feel natural to assume a similar number.

## 13. Claim decomposition

A powerful technique: break an answer into individual claims. Suppose the model
produces: *"Enterprise customers can request refunds within 90 days, except for
customized products, and manager approval is required."* This contains at least three
distinct claims:
```
Claim 1: Refund period = 90 days
Claim 2: Customized products are excluded
Claim 3: Manager approval is required
```
Now **verify each independently**, rather than judging the whole answer as one
monolithic unit.

## 14. Claim-level grounding

We can represent: `Claim 1 → DOC_1`, `Claim 2 → DOC_1`, `Claim 3 → NO SUPPORT`.
Therefore: `Claim 1 → valid`, `Claim 2 → valid`, `Claim 3 → unsupported`. **The system
can remove or revise Claim 3** specifically, while keeping the two valid claims
intact. This is much stronger than checking the whole answer as one unit — a single
unsupported claim mixed into an otherwise-correct answer would fail a whole-answer
check entirely, throwing away two genuinely good claims along with the one bad one.

## 15. Citation generation

Instead of *"Enterprise customers can request refunds within 90 days,"* generate
*"Enterprise customers can request refunds within 90 days. [DOC_1]"* Then `DOC_1 →
chunk_123 → Enterprise Refund Policy → section: Eligibility` — this creates
traceability, connecting directly to Module 10's provenance discussion.

## 16. Citation ≠ proof — an important warning

Be careful: an LLM might generate *"Refunds require manager approval. [DOC_1]"* **but
DOC_1 may not actually support that claim.** The model can cite a real, existing
source while still being wrong about what that source says. So: **citation presence ≠
citation correctness.** We need actual **citation verification**, not just the
presence of a citation marker.

## 17. Citation verification

For each claim: `Claim → Candidate evidence → Entailment check → Supported?` Possible
outputs: `SUPPORTED`, `CONTRADICTED`, `NOT ENOUGH EVIDENCE`.

## 18. NLI-style verification, worked through with real examples

One approach comes from **Natural Language Inference**. Given premise *"Enterprise
customers may request refunds within 90 days"* and hypothesis *"Enterprise customers
can request refunds within 90 days"* — the verifier should classify this
**Entailed** (same meaning, different phrasing). Now hypothesis *"Enterprise customers
need manager approval"* → classification **Not supported** (the premise says nothing
about approval). And hypothesis *"Enterprise customers have a 30-day refund period"* →
classification **Contradicted** (the premise explicitly states 90 days, directly
conflicting with 30).

## 19. Verification architecture

```
             Generated Answer
                    │
                    ▼
              Claim Extractor
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
       Claim 1   Claim 2   Claim 3
          │         │         │
          ▼         ▼         ▼
       Evidence  Evidence  Evidence
          │         │         │
          └─────────┼─────────┘
                    ▼
                Verifier
                    │
                    ▼
          Supported / Unsupported
                    │
                    ▼
             Final Answer
```

## 20. Two-pass generation

**Pass 1 — generate a draft:** `Context → LLM → Draft Answer`. **Pass 2 — verify it:**
`Draft → Claim extraction → Evidence verification → Correct/remove unsupported claims
→ Verified Answer`. This increases latency and cost. **But it can substantially
improve reliability** — you're trading a real, measurable cost for a real, measurable
reduction in hallucination risk, which is often a good trade for high-stakes
applications.

## 21. Three-pass architecture — for higher-stakes applications

`Retrieve → Generate → Verify → Repair → Verify again`. The repair stage might say:
*"Rewrite the answer using only supported claims."* This creates a controlled loop.

## 22. The verification loop, in pseudocode

```python
answer = generate(query, context)

for attempt in range(2):
    claims = extract_claims(answer)
    verification = verify(claims, context)
    if verification.is_supported:
        break
    answer = repair(answer, verification)
```
This is not necessarily the optimal production implementation, but it demonstrates
the architecture clearly: generate, check, and — if needed — fix, with a bounded
number of attempts (echoing the "hard limits on loops" discipline from Module 8's
agentic retrieval and Module 12's multi-hop retriever).

## 23. The danger of self-verification

There is an important limitation here. If you ask the LLM *"Are you correct?"*, the
**same model** may simply say *"Yes"* — that's not a strong independent verification
mechanism, because the model's own biases and blind spots that produced the original
error are just as likely to be present when it evaluates its own work. You want:
`generation model → verification model / rule system / evidence matcher`, with some
degree of genuine independence between the generator and the checker.

## 24. Deterministic verification — not everything needs an LLM

Suppose the answer says *"Refunds are available for 90 days"* and the source data
literally has `refund_period_days = 90`. **A deterministic check can validate this
directly** — no LLM call needed at all. For structured data, use rules, schemas,
calculations, or database lookups instead of asking another LLM. This leads to an
important architecture principle: **use deterministic systems whenever deterministic
verification is possible** — it's cheaper, faster, and more reliable than an LLM-based
check for anything that's actually checkable by a simple comparison.

## 25. Structured generation

Instead of asking for free-form text (*"Answer the question"*), ask for structured
output:
```json
{
    "answer": "...",
    "claims": [
        {"text": "...", "source_ids": ["DOC_1"]}
    ],
    "confidence": "...",
    "abstain": false
}
```
Now downstream systems can inspect the result programmatically.

**Why structured output matters.** Without structure: `LLM text → ???` — you have to
parse and infer everything after the fact. With structure: `answer, claims, citations,
abstention, metadata` — directly available fields. This enables validation, logging,
UI rendering, citation mapping, and analytics, all without fragile text-parsing logic.

## 26. Grounded answer schema, worked through fully

```python
response = {
    "answer": "Enterprise customers can request refunds within 90 days.",
    "citations": [
        {"claim": "Enterprise customers can request refunds within 90 days.",
         "source_id": "DOC_1"}
    ],
    "grounded": True,
}
```
Now the application can verify `DOC_1` actually exists and actually supports the claim
**before** displaying the citation to the user — closing the citation ≠ proof gap
from §16.

## 27. Evidence-to-claim mapping as a graph

Think of the answer as a graph, not a flat string:
```
              Answer
                 │
        ┌────────┼────────┐
        ▼        ▼        ▼
      Claim1   Claim2   Claim3
        │        │        │
        ▼        ▼        ▼
      DOC_1    DOC_2    DOC_1
```
This is much more powerful than a simple `Answer → Sources` list, because each *claim*
has its own explicit evidence — you can verify, cite, and (if needed) repair at the
claim level rather than the whole-answer level.

## 28. Contradictory evidence — the generation-side resolution policy

Suppose `DOC_1: Refund = 30 days` and `DOC_2: Refund = 90 days`. **The system should
not blindly merge them.** Instead:
```
Detect contradiction → Check metadata → Check version → Check authority →
Check effective date → Choose valid evidence
```
Or tell the user directly: *"The available documents conflict; the latest policy says
90 days."* This is much better than silently averaging the information into something
that exists in neither source — directly connecting to Module 10's §18-19
contradictory-documents discussion, now resolved at the generation-policy level rather
than left implicit.

## 29. Evidence hierarchy — defining source priorities explicitly

You can define source priorities, e.g.:
```
Official current policy       → 1.0
Approved internal document    → 0.9
Internal wiki                 → 0.7
User-generated content        → 0.4
Unverified external source    → 0.2
```
Then ranking (and conflict resolution) can incorporate authority explicitly. **But
these values are application-specific** — a legal-compliance system's hierarchy looks
very different from a casual internal FAQ bot's.

## 30. "I don't know" isn't enough — a better abstention pattern

A weak RAG system says simply *"I don't know."* A better system says *"I couldn't find
information in the available documents that specifies the refund approval process."*
**This is much more useful — it tells the user what is missing**, rather than
pretending the system has no knowledge or reasoning capability at all.

## 31. Answerability categories — beyond binary

Instead of binary `answerable / not answerable`, use:
```
FULLY_SUPPORTED       — Evidence directly answers question.
PARTIALLY_SUPPORTED   — Evidence answers part of question.
CONTRADICTORY         — Sources disagree.
INSUFFICIENT_EVIDENCE — No adequate evidence.
```
This makes downstream behavior much more precise than a single yes/no gate.

## 32. Generation policy — explicit rules, not "try your best"

```
IF evidence is sufficient:
    answer
IF evidence is partial:
    answer supported portion; clearly identify missing part
IF evidence conflicts:
    surface conflict; prioritize authoritative/current source
IF evidence is insufficient:
    abstain
```
This is much more robust than a vague instruction to "try your best" — each
answerability category from §31 gets a specific, defined behavior, rather than leaving
the model to improvise a response to uncertainty.

## 33. Hallucination control is a system property, not a prompt property

This is a very important lesson: **you cannot eliminate hallucination with one
prompt.** You need multiple layers:
```
Layer 1 → Better retrieval
Layer 2 → Better context
Layer 3 → Grounded generation
Layer 4 → Structured output
Layer 5 → Claim verification
Layer 6 → Citation validation
Layer 7 → Abstention
Layer 8 → Monitoring
```
Each layer reduces risk — none of them eliminates it alone, and that's expected: this
is defense in depth, exactly mirroring the security architecture principle from
Modules 4, 9, and 10.

## 34. The grounded generation architecture, assembled

```
                         USER
                           │
                           ▼
                         QUERY
                           │
                           ▼
                    RETRIEVAL SYSTEM
                           │
                           ▼
                       RERANKING
                           │
                           ▼
                   CONTEXT ENGINEERING
                           │
                           ▼
                   EVIDENCE ASSEMBLY
                           │
                           ▼
                  ANSWERABILITY CHECK
                           │
                    ┌──────┴──────┐
                    │             │
                 Enough?        Not enough
                    │             │
                   YES            ▼
                    │          ABSTAIN
                    ▼
                 GENERATE
                    │
                    ▼
              CLAIM EXTRACTION
                    │
                    ▼
                VERIFICATION
                    │
          ┌─────────┴─────────┐
          │                   │
       Supported          Unsupported
          │                   │
          ▼                   ▼
       ANSWER              REPAIR
          │                   │
          └─────────┬─────────┘
                    ▼
                 FINAL
```

## 35. Generation evaluation metrics — beyond retrieval metrics

Earlier we evaluated retrieval with `Recall@K, MRR, NDCG, Hit Rate` (Deep Module 7).
Now we need **generation metrics**:
- **Faithfulness** — are claims supported by context?
- **Answer relevance** — does the answer actually answer the question that was asked?
- **Citation correctness** — do citations support the claims they're attached to?
- **Completeness** — did the answer cover the important supported information, or
  leave out something the evidence actually did contain?
- **Abstention quality** — does the system correctly refuse when evidence is
  genuinely insufficient?

## 36. A useful evaluation matrix, worked through query by query

| Query | Retrieval | Context | Grounded | Answer |
|---|---|---|---|---|
| Q1 | ✅ | ✅ | ✅ | ✅ |
| Q2 | ❌ | ❌ | — | ❌ |
| Q3 | ✅ | ❌ | — | ❌ |
| Q4 | ✅ | ✅ | ❌ | ❌ |
| Q5 | ✅ | ✅ | ✅ | ❌ |

Now we can diagnose the *specific* failure per query, instead of a single opaque
"wrong" verdict: `Q2 → retrieval problem`, `Q3 → context assembly problem`, `Q4 →
generation/grounding problem`, `Q5 → reasoning/answer formulation problem` (evidence
was grounded correctly but the final phrasing/reasoning still went wrong). **This is
much more useful than just "RAG accuracy = 82%"** — it tells you exactly which stage
to fix.

## 37. End-to-end quality decomposition — why fixing one stage isn't enough

A useful conceptual model:
```
P(correct answer) ≈ P(retrieve evidence) × P(select evidence) × P(generate correctly | evidence)
```
This isn't a universal exact equation, but it's a valuable engineering approximation.
**Worked example.** If `retrieval = 0.90`, `context selection = 0.95`, `generation
given evidence = 0.90`, then:
```
0.90 × 0.95 × 0.90 = 0.7695 ≈ 77%
```
**This demonstrates why improving one stage may not solve everything** — even three
individually-strong stages (90%, 95%, 90%) compound down to a 77% overall success
rate, because errors at any stage propagate through. A system that looks "pretty good"
at every individual stage can still have a disappointing end-to-end accuracy, which is
exactly why holistic evaluation (not just per-stage metrics) matters.

## 38. A complete worked production example, end to end

User asks: *"Can an enterprise customer get a refund after 60 days?"*

**Step 1 — Retrieval.** Find `DOC_17 — Enterprise Refund Policy`.

**Step 2 — Reranking.** High relevance confirmed.

**Step 3 — Context assembly.** Extract: *"Enterprise customers may request refunds
within 90 days of purchase."*

**Step 4 — Answerability.** Sufficient evidence = YES.

**Step 5 — Generation.** *"Yes. Enterprise customers may request refunds within 90
days of purchase."*

**Step 6 — Claim extraction.** Claim: *"Enterprise customers may request refunds
within 90 days."*

**Step 7 — Verification.** Evidence DOC_17 supports the claim.

**Step 8 — Citation.** *"Yes. Enterprise customers may request refunds within 90 days
of purchase. [DOC_17]"*

That's grounded RAG — every stage visible, every claim traceable.

## 39. What if the evidence is insufficient? — the correct abstention behavior

Question: *"Does enterprise refund approval require a manager?"* Evidence:
*"Enterprise customers may request refunds within 90 days."* The correct behavior is
**not** *"Yes, manager approval is required"* (fabricated). Instead: *"The available
policy specifies the 90-day refund period, but it does not state whether manager
approval is required."* **This is an excellent example of grounded generation** — it
directly demonstrates the "I don't know isn't enough" pattern from §30, applied to a
real production scenario.

## 40. What if documents conflict? — the correct resolution behavior

Suppose `DOC_10: Refund period = 30 days, Updated: 2025` and `DOC_21: Refund period =
90 days, Updated: 2026`. The context builder should preserve version, date, and
authority (Module 10's provenance discussion). Then the generation layer can answer:
*"The current policy specifies a 90-day refund period; an older 2025 document lists 30
days."* **This is much safer** than silently picking one or averaging both.

## 41. What if the user asks something outside the corpus?

Question: *"What is the capital of Brazil?"* Your enterprise RAG corpus may contain
nothing about Brazil. A **bad** RAG system answers *"Brasília"* — that may be
factually correct, but it violates a strict internal knowledge policy if the
application is supposed to answer *only* from enterprise documents. **A grounded
system should know the application's policy: is external knowledge allowed? YES/NO.**
This is an important product-level decision, not just a technical one.

## 42. RAG isn't always about "only context" — two legitimate operating modes

**Closed-book RAG** — answer only from retrieved evidence. Useful for enterprise
policies, legal documents, internal knowledge, regulated environments.

**Open-book RAG** — use retrieved evidence plus model knowledge. Useful when general
knowledge, research, or web search is genuinely part of the intended use case — **but
you need clear provenance** distinguishing which parts of the answer came from
retrieved evidence versus the model's own training-time knowledge.

## 43. Grounding policy should be explicit — system requirements, not prompt afterthoughts

Your application should define, deliberately: can model knowledge be used? Can
external sources be used? Must every claim have a citation? When should the system
abstain? What sources are authoritative? How are conflicts handled? **These aren't
merely prompt questions. They're system requirements** — decisions that should be made
at design time and enforced architecturally, not left to whatever the prompt happens
to say on a given day.

## 44. The complete architecture, extended through grounded generation

```
                              USER
                                │
                                ▼
                         Authentication
                                │
                                ▼
                              Query
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
          Dense Retrieval                 Sparse Retrieval
                 │                             │
                 └──────────────┬──────────────┘
                                ▼
                             Fusion
                                │
                                ▼
                           Reranking
                                │
                                ▼
                       Candidate Evidence
                                │
                                ▼
                          Authorization
                                │
                                ▼
                         Deduplication
                                │
                                ▼
                       Relevance Filtering
                                │
                                ▼
                       Parent Context
                                │
                                ▼
                          Compression
                                │
                                ▼
                         Context Ordering
                                │
                                ▼
                         Token Packing
                                │
                                ▼
                       Context Construction
                                │
                                ▼
                       Answerability Check
                                │
                     ┌──────────┴──────────┐
                     ▼                     ▼
                  Answerable          Insufficient
                     │                     │
                     ▼                     ▼
                 Generation             Abstain
                     │
                     ▼
                Claim Extraction
                     │
                     ▼
                  Verification
                     │
               ┌─────┴─────┐
               ▼           ▼
           Supported    Unsupported
               │           │
               ▼           ▼
             Answer      Repair
               │           │
               └─────┬─────┘
                     ▼
               Citation Mapping
                     │
                     ▼
                FINAL ANSWER
```
This is the core of a serious RAG system.

## 45. The threshold we've crossed

At the beginning (Module 1), RAG looked like `PDF → Embedding → Vector DB → LLM`. Now
it looks like:
```
Data → Ingestion → Parsing → Chunking → Embedding → Indexing → Query Understanding →
Hybrid Retrieval → Fusion → Reranking → Authorization → Deduplication →
Context Engineering → Context Compression → Answerability → Grounded Generation →
Claim Verification → Citation Validation → Abstention/Repair → Final Answer →
Observability → Evaluation
```
And we're not finished — the full course continues into evaluation, security,
performance engineering, and agentic RAG.

## 46. The deeper lesson of this whole module

The goal of RAG is **not** *"give an LLM some documents."* The real goal is: **build a
reliable evidence pipeline that allows a language model to produce useful answers
under constraints.** Those constraints include accuracy, latency, cost, security,
privacy, freshness, traceability, availability, and scalability. **That's why RAG is
fundamentally a systems engineering problem, not just a prompt-engineering
technique** — this single sentence is the thesis of the entire course, and by this
module you have the full architecture needed to actually understand why it's true.

---

## Practical Lab 11 — A Claim-Extraction and Verification Pipeline
**MODEL:** `qwen2.5:7b` for generation and claim extraction; a second, cheaper pass
with `llama3.2:3b` for verification to reduce self-verification bias (§23)

> Like Module 10, this lab has no direct `P`-file source — your course's practical
> track doesn't build a dedicated verification lesson. Everything below follows the
> same file conventions as the rest of `local_rag_lab/` so it integrates cleanly.

### 11.1 — `src/config.py` (edits the file)

```python
# FILE: src/config.py
# STATUS: edits the file — add this as its own VERIFICATION section
```
```python
GENERATION_MAX_TOKENS = 300
VERIFICATION_MODEL = MODEL_FAST     # cross-model verification, not self-verification — see §23
MAX_REPAIR_ATTEMPTS = 2
```
**Why `VERIFICATION_MODEL = MODEL_FAST` instead of reusing whatever model generated
the draft?** This single line is where §23's "danger of self-verification" argument
becomes an actual architectural decision instead of just prose — the constant exists
specifically so nothing downstream can accidentally verify a model's output using
that same model, even if someone later changes `GENERATION_MODEL` and forgets the
implication.

### 11.2 — `src/claim_verifier.py` (new file)

```python
# FILE: src/claim_verifier.py
# STATUS: new file. One class, three responsibilities that map directly onto the
# theory's three-pass architecture (§21): draft, extract+map, verify. Kept as
# methods on one class (unlike context_assembler.py's split) because these three
# steps are never meaningfully reused independently — you always run them in
# sequence as one verification pass.
```
```python
import json
from ollama import chat
from embedder import embed_texts
from prompt import build_isolated_rag_prompt
from config import GENERATION_MAX_TOKENS, VERIFICATION_MODEL, MAX_REPAIR_ATTEMPTS

class ClaimVerifier:
    def __init__(self, generation_model="qwen2.5:7b"):
        self.generation_model = generation_model

    def generate_draft(self, question, context, conflict_note=None):
        prompt = build_isolated_rag_prompt(question, context, conflict_note)   # Module 10
        response = chat(model=self.generation_model,
                         options={"num_ctx": 2048, "num_predict": GENERATION_MAX_TOKENS},
                         messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]

    def extract_claims(self, answer_text):
        prompt = f"""Break the following answer into a JSON list of individual factual
claims. Each claim should be a short, standalone sentence. Return ONLY valid JSON.

Answer: {answer_text}"""
        response = chat(model=self.generation_model, options={"num_ctx": 2048, "num_predict": 200},
                         messages=[{"role": "user", "content": prompt}])
        try:
            return json.loads(response["message"]["content"])
        except json.JSONDecodeError:
            return [answer_text]     # fallback: treat the whole answer as one claim

    def map_claims_to_evidence(self, claims, context_chunks):
        """Deterministic — no LLM call needed for this step (§24)."""
        claim_embs = embed_texts(claims)
        chunk_embs = embed_texts(context_chunks)
        mapping = []
        for claim, c_emb in zip(claims, claim_embs):
            scores = chunk_embs @ c_emb
            best_idx = int(scores.argmax())
            mapping.append({"claim": claim, "chunk": context_chunks[best_idx],
                             "score": float(scores[best_idx])})
        return mapping

    def verify_claim(self, claim, evidence_chunk):
        prompt = f"""You are a strict fact-checker. Does the EVIDENCE support the CLAIM?
Answer with exactly one word: ENTAILMENT, CONTRADICTION, or INSUFFICIENT.

EVIDENCE: {evidence_chunk}
CLAIM: {claim}"""
        response = chat(model=VERIFICATION_MODEL, options={"num_ctx": 1024, "num_predict": 10},
                         messages=[{"role": "user", "content": prompt}])
        verdict = response["message"]["content"].strip().upper()
        for label in ("ENTAILMENT", "CONTRADICTION", "INSUFFICIENT"):
            if label in verdict:
                return label
        return "INSUFFICIENT"    # fail safe: unknown verdicts are treated as unsupported

    def grounded_answer(self, question, context_chunks, conflict_note=None):
        context = "\n\n".join(context_chunks)
        draft = self.generate_draft(question, context, conflict_note)
        claims = self.extract_claims(draft)
        mapped = self.map_claims_to_evidence(claims, context_chunks)

        verified_claims = []
        for m in mapped:
            verdict = self.verify_claim(m["claim"], m["chunk"])
            verified_claims.append({**m, "verdict": verdict})

        unsupported = [c for c in verified_claims if c["verdict"] != "ENTAILMENT"]
        caveats = [f"Unverified: '{c['claim']}'" for c in unsupported]

        return {"answer": draft, "claims": verified_claims,
                "fully_grounded": len(unsupported) == 0, "caveats": caveats}

    def grounded_answer_with_repair(self, question, context_chunks, conflict_note=None):
        result = None
        for attempt in range(MAX_REPAIR_ATTEMPTS):
            result = self.grounded_answer(question, context_chunks, conflict_note)
            if result["fully_grounded"]:
                return result
            supported_text = " ".join(c["claim"] for c in result["claims"]
                                       if c["verdict"] == "ENTAILMENT")
            repair_prompt = f"""Rewrite this answer using ONLY these verified facts:
{supported_text}
Original question: {question}"""
            response = chat(model=self.generation_model, options={"num_predict": GENERATION_MAX_TOKENS},
                             messages=[{"role": "user", "content": repair_prompt}])
            result["answer"] = response["message"]["content"]   # re-verified next loop iteration
        return result   # return best effort after MAX_REPAIR_ATTEMPTS
```
**Why does `generate_draft` import `build_isolated_rag_prompt` from Module 10's
`prompt.py` instead of building its own prompt string?** Because the injection
isolation Module 10 built (`SYSTEM INSTRUCTIONS / USER REQUEST / REFERENCE MATERIAL`)
needs to apply to *every* generation call in the pipeline, not just the first one you
happened to add it to — a verification/repair system built on top of an
un-isolated prompt would inherit the exact injection vulnerability Module 10 spent a
whole lab defending against.

### 11.3 — `src/inspect_verification.py` (new file — your debugging tool for grounding)

```python
# FILE: src/inspect_verification.py
# STATUS: new file
```
```python
from hybrid_retriever import HybridRetriever
from context_assembler import ContextAssembler
from claim_verifier import ClaimVerifier

def main():
    # ... construct retriever and assembler exactly as in Modules 7/10 ...
    verifier = ClaimVerifier()

    question = input("Question: ").strip()
    candidates = retriever.retrieve(question, candidate_k=10, final_k=8)
    assembled = assembler.assemble(question, candidates)
    context_chunks = [c["document"] for c in candidates]

    result = verifier.grounded_answer(question, context_chunks, assembled["conflict_note"])

    print("\nDRAFT ANSWER")
    print(result["answer"])
    print(f"\nFULLY GROUNDED: {result['fully_grounded']}")
    print("\nCLAIM-BY-CLAIM BREAKDOWN")
    for claim in result["claims"]:
        print(f"\n[{claim['verdict']}] {claim['claim']}")
        print(f"  Evidence: {claim['chunk'][:100]}...")
    if result["caveats"]:
        print("\nCAVEATS")
        for caveat in result["caveats"]:
            print(f"- {caveat}")

if __name__ == "__main__":
    main()
```
Run: `python src/inspect_verification.py`. **Reproduce §7's failure first.**
Deliberately test with a context that mentions the 90-day refund window but nothing
about manager approval, and a question asking about approval. Confirm (or disprove)
that the model adds unsupported detail despite the instruction — this is the concrete
demonstration that prompting alone is insufficient, motivating everything else in
this file.

### 11.4 — `tests/test_claim_verifier.py` (new file)

```python
# FILE: tests/test_claim_verifier.py
# STATUS: new file
```
```python
import sys
sys.path.insert(0, "../src")
from claim_verifier import ClaimVerifier

def test_verify_claim_entailment():
    verifier = ClaimVerifier()
    verdict = verifier.verify_claim(
        "Enterprise customers can request refunds within 90 days.",
        "Enterprise customers may request refunds within 90 days of purchase.")
    assert verdict == "ENTAILMENT"

def test_verify_claim_contradiction():
    verifier = ClaimVerifier()
    verdict = verifier.verify_claim(
        "The refund period is 30 days.",
        "Enterprise customers may request refunds within 90 days of purchase.")
    assert verdict == "CONTRADICTION"

def test_verify_claim_insufficient():
    verifier = ClaimVerifier()
    verdict = verifier.verify_claim(
        "Manager approval is required for refunds.",
        "Enterprise customers may request refunds within 90 days of purchase.")
    assert verdict == "INSUFFICIENT"

if __name__ == "__main__":
    test_verify_claim_entailment()
    test_verify_claim_contradiction()
    test_verify_claim_insufficient()
    print("All claim verifier tests passed.")
```
Test it directly against §18's three worked examples (entailed refund-period
rephrasing, unsupported manager-approval claim, contradicted 30-vs-90-day claim)
exactly as coded above, and confirm your verifier classifies all three correctly
before trusting it on real data.

**11.5. Deliberately break it, three times — this is the most important part of the lab:**
- Feed a question outside your corpus (Module 1's anti-RAG test) through
  `inspect_verification.py` and confirm the pipeline abstains or heavily caveats
  rather than verifying a fabricated answer as `ENTAILMENT`.
- Feed a question where you know the model tends to over-generalize (drop a
  qualifier, like §16's manager-approval example) and confirm your verifier catches
  the mismatch.
- Reproduce §41's out-of-corpus test explicitly: ask something with no relevant
  evidence at all in your corpus, and confirm the system's behavior matches your
  intended grounding policy (§43) — closed-book abstention, not confident external
  knowledge.

**11.6. Compare self-verification vs cross-model verification (§23), directly.**
Temporarily set `VERIFICATION_MODEL = "qwen2.5:7b"` in `config.py` (matching the
generation model) and re-run `inspect_verification.py`, then restore
`VERIFICATION_MODEL = MODEL_FAST`. Note any cases where self-verification
rubber-stamps a claim the cross-model pass catches — a first-hand demonstration of
why independent verification matters, and why that constant exists in `config.py` in
the first place.

**11.7. Deterministic verification test (§24).** For a claim containing a specific
number that also exists as structured data somewhere in your test setup (e.g. a
`refund_period_days = 90` value you control), write a simple deterministic check
(`str(90) in claim_text`) instead of calling `verify_claim()`, and confirm it's both
faster and just as reliable as the LLM-based verifier for this specific, checkable
case. Consider adding this as a fast-path inside `verify_claim()` itself: check
deterministically first, fall back to the LLM call only when a deterministic check
isn't possible.

**11.8. Build the evaluation matrix from §36 on your own test set.** Run 5-10 test
queries through `src/inspect_verification.py` and manually score each stage
(Retrieval / Context / Grounded / Answer) as ✅/❌, exactly like the worked table.
Identify which stage is responsible for each failure you observe — this is the
single most useful exercise for transferring this module's diagnostic framework into
your own hands, and it directly previews Module 16's `failure_classifier.py`.

---

## Checkpoint
- [ ] Can name and give a worked example of all 4 hallucination types (unsupported claim, contradiction, knowledge leakage, incorrect reasoning)
- [ ] Can distinguish groundedness, faithfulness, and correctness precisely, with the vacation-days worked example
- [ ] Understands why abstention should be a designed outcome, not a failure, with the System A/B accuracy comparison
- [ ] Can explain why LLM self-reported confidence is unreliable, and what to use instead
- [ ] Has a working claim-extraction → evidence-mapping → NLI-verification pipeline, tested against known entailment/contradiction/insufficient examples
- [ ] Can explain citation presence vs citation correctness, and has implemented citation verification
- [ ] Understands the end-to-end quality decomposition and can compute a worked example (77% from 0.90×0.95×0.90)
- [ ] Has built and manually scored an evaluation matrix diagnosing failures by stage

## Common mistakes
- Relying entirely on a system-prompt instruction ("only use context") with no verification layer
- Treating "the model cited a source" as proof the claim is actually supported by it
- Using the same model, same prompt style, to both answer and verify — weak self-verification
- Not distinguishing "no evidence retrieved" (abstain) from "evidence retrieved but contradicts the claim" (different fix, different message to the user)
- Averaging or silently picking between contradictory sources instead of surfacing the conflict explicitly
- Reaching for an LLM verification call when a deterministic check (string/number match) would be faster and more reliable
