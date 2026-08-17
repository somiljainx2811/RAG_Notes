# Module 48 — Closed-Loop RAG: Self-RAG, Corrective RAG & Reflection-Token Architectures
*(This module goes beyond the source course's own lessons, covering current
industry techniques circa 2024-2025. Modules 11, 12, and 28 built the
substance of closed-loop reasoning — claim verification, iterative
retrieval, agent replanning — but never under the names practitioners
actually use for them, and never with the specific mechanisms three
influential published frameworks introduced. This module names them,
builds them, and — critically — shows exactly where each one is just a
specific configuration of machinery this course already has, versus where
it introduces something genuinely new.)*

## 1. Loopback, precisely defined, and why it's not one technique

Naive RAG is a straight line: `Query → Retrieve → Generate`. **Loopback
architectures** treat every stage's output as *provisional* — subject to a
critique step that can send execution backward to an earlier stage:
```
[Query] → [Query Processing] → [Retrieval] → [Generation]
              ▲                                    │
              └──────── [Critique & Validate] ◄─────┘
```
This is not one technique — it's a *family*, and the family splits cleanly
along **where the loop closes**, which is the organizing principle this
module uses instead of treating "loopback RAG" as a single thing to learn:

```
Small loops  (pre-retrieval):    critique the QUERY before searching
Medium loops (generation):        critique the ANSWER against evidence
Big loops    (agentic):            critique the WHOLE TRAJECTORY
```
Each size closes the loop at a different point in the pipeline, catches a
different failure mode, and costs a different amount — and each maps onto
machinery this course has already built, which is the first thing worth
being precise about before treating any of them as new.

## 2. Small loops — pre-retrieval query critique

Before retrieval ever runs, the system asks: *is this query well-formed
enough to search with?* If ambiguous (*"what's the policy?"* — which
policy?), underspecified, or missing required context, the loop sends
execution back to query processing rather than searching with a bad query
and hoping reranking fixes it downstream.

**This is not new machinery** — it's Module 8's query transformation and
Module 21 §9's clarification-over-guessing principle, formalized as an
explicit loop rather than a single-pass rewrite:

```python
# FILE: src/small_loop_query_critic.py
# STATUS: new file (Module 48)

from dataclasses import dataclass
from enum import Enum


class QueryCritique(Enum):
    PROCEED = "proceed"
    REWRITE = "rewrite"       # loop back to query_rewriter.py (Module 8), no user involvement
    CLARIFY = "clarify"       # loop back to the USER — genuinely underspecified, not just poorly phrased


@dataclass
class CritiqueResult:
    verdict: QueryCritique
    reason: str
    rewritten_query: str | None = None


class SmallLoopQueryCritic:
    """Runs BEFORE retrieval, not after — this is the architectural
    distinction that makes it a 'small' loop: the cost of looping is one
    cheap classification call, never a wasted retrieval + generation pass.
    Directly extends Module 8's query_rewriter.py with an explicit
    accept/reject gate instead of always rewriting once and moving on."""

    def __init__(self, ambiguity_classifier, rewriter, max_rewrite_attempts: int = 2):
        self.ambiguity_classifier = ambiguity_classifier
        self.rewriter = rewriter
        self.max_rewrite_attempts = max_rewrite_attempts

    def run(self, query: str) -> CritiqueResult:
        for attempt in range(self.max_rewrite_attempts):
            classification = self.ambiguity_classifier.classify(query)

            if classification == "clear":
                return CritiqueResult(QueryCritique.PROCEED, "query is well-formed")

            if classification == "ambiguous_resolvable":
                # e.g. "what's the policy?" with a SINGLE plausible intended
                # meaning inferable from context — rewrite silently, no user friction
                query = self.rewriter.rewrite(query)
                continue

            if classification == "ambiguous_unresolvable":
                # multiple genuinely plausible meanings with no way to pick
                # one confidently — Module 21 section 9's "ask, don't guess"
                return CritiqueResult(QueryCritique.CLARIFY,
                                       "query has multiple plausible interpretations")

        return CritiqueResult(QueryCritique.PROCEED, "max rewrite attempts reached; proceeding as-is",
                               rewritten_query=query)
```

```python
# FILE: src/test_small_loop_query_critic.py
# STATUS: new file (Module 48)

from small_loop_query_critic import SmallLoopQueryCritic, QueryCritique


class MockClassifier:
    def __init__(self, sequence):
        self.sequence = list(sequence)
    def classify(self, query):
        return self.sequence.pop(0) if self.sequence else "clear"


class MockRewriter:
    def rewrite(self, query):
        return f"{query} (rewritten)"


def main():
    # Ambiguous-but-resolvable: should silently rewrite and proceed, no CLARIFY
    critic = SmallLoopQueryCritic(MockClassifier(["ambiguous_resolvable", "clear"]), MockRewriter())
    result = critic.run("what's the policy?")
    assert result.verdict == QueryCritique.PROCEED

    # Genuinely ambiguous with no resolvable interpretation: must escalate to the USER,
    # never silently guess one interpretation and proceed.
    critic = SmallLoopQueryCritic(MockClassifier(["ambiguous_unresolvable"]), MockRewriter())
    result = critic.run("what's the policy?")
    assert result.verdict == QueryCritique.CLARIFY

    print("Small loop query critic test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_small_loop_query_critic.py
```

## 3. Medium loops — Self-RAG's reflection tokens, precisely

**Self-RAG** is the most influential named framework in this category, and
its specific contribution is worth isolating: instead of a separate
verifier model running *after* generation (Module 11's `ClaimVerifier`,
which is a distinct model call), Self-RAG trains the *generator itself* to
interleave special **reflection tokens** into its own output stream as it
generates — tokens like `[Retrieve]` (should I search now?), `[IsRel]`
(is the retrieved passage relevant?), `[IsSup]` (is my claim supported by
it?), and `[IsUse]` (is this response actually useful?).

**The architectural difference this makes, precisely**: Module 11's
verification is a *separate pass* — generate fully, then verify. Self-RAG's
reflection tokens make verification *concurrent with generation* — the
model self-assesses token-by-token as it writes, which can catch and
correct a problem mid-generation rather than only after the fact. This is a
genuine architectural difference, not just a naming difference, and it
requires the underlying model to be specifically trained to emit these
tokens meaningfully — it isn't a prompting trick you can apply to any base
model and expect equivalent behavior from.

```python
# FILE: src/self_rag_controller.py
# STATUS: new file (Module 48)

from dataclasses import dataclass
from enum import Enum


class ReflectionToken(Enum):
    RETRIEVE = "[Retrieve]"
    NO_RETRIEVE = "[NoRetrieve]"
    RELEVANT = "[IsRel]"
    IRRELEVANT = "[IsIrrel]"
    SUPPORTED = "[IsSup]"
    UNSUPPORTED = "[IsUnsup]"
    USEFUL = "[IsUse]"
    NOT_USEFUL = "[IsNotUse]"


@dataclass
class SegmentEvaluation:
    text_segment: str
    retrieve_decision: ReflectionToken
    relevance: ReflectionToken | None
    support: ReflectionToken | None
    usefulness: ReflectionToken | None


class SelfRAGController:
    """Orchestrates generation as a sequence of SEGMENTS, each gated by
    reflection tokens BEFORE being accepted into the final answer -- unlike
    claim_verifier.py (Module 11), which checks a COMPLETE answer after
    generation finishes. A segment failing IsSup triggers regeneration of
    that segment specifically, not the whole answer."""

    def __init__(self, generator, retriever, max_segment_retries: int = 2):
        self.generator = generator
        self.retriever = retriever
        self.max_segment_retries = max_segment_retries

    def generate_segment(self, query: str, prior_context: str) -> SegmentEvaluation:
        retrieve_decision = self.generator.decide_retrieve(query, prior_context)

        evidence = None
        relevance = None
        if retrieve_decision == ReflectionToken.RETRIEVE:
            evidence = self.retriever.search(query)
            relevance = self.generator.assess_relevance(evidence, query)
            if relevance == ReflectionToken.IRRELEVANT:
                # Self-RAG's own escape hatch: irrelevant evidence doesn't
                # block generation, it just means this segment proceeds
                # WITHOUT retrieval support -- flagged, not silently dropped.
                evidence = None

        for _ in range(self.max_segment_retries):
            segment_text = self.generator.generate_segment(query, prior_context, evidence)
            support = (self.generator.assess_support(segment_text, evidence)
                       if evidence else ReflectionToken.UNSUPPORTED)
            usefulness = self.generator.assess_usefulness(segment_text, query)

            if support == ReflectionToken.SUPPORTED or evidence is None:
                return SegmentEvaluation(segment_text, retrieve_decision, relevance, support, usefulness)
            # support == UNSUPPORTED with evidence present: regenerate THIS
            # segment before moving on, rather than let it stand.

        return SegmentEvaluation(segment_text, retrieve_decision, relevance, support, usefulness)
```
**What this buys over Module 11's post-hoc verification**: catching an
unsupported claim at the *segment* level, before it's woven into a longer
answer with other segments building on it — directly reducing the
compounding-error risk Module 28 §12 described for long agent trajectories,
now applied to generation itself rather than sequential tool calls. **What
it costs**: this requires a model actually trained to emit meaningful
reflection tokens (or, for models that aren't, an approximation via
structured prompting that asks the model to emit similar judgments — a
materially weaker substitute, since a prompted judgment is post-hoc within
the same forward pass rather than a trained, calibrated signal).

## 4. Corrective RAG (CRAG) — confidence-tiered fallback, precisely

**CRAG**'s specific contribution is a confidence-tiered response to
retrieval quality, evaluated *before* generation ever runs:
```
Retrieved documents → Confidence Evaluator
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
     CORRECT            AMBIGUOUS            INCORRECT
   (high conf.)         (mid conf.)          (low conf.)
        │                   │                   │
   use as-is         refine + web search    discard, web search only
```
This is a direct, named formalization of exactly the confidence-tiered
decision policy Module 39's `EvidenceDecisionPolicy` built generically
(ACCEPT/UNCERTAIN/REJECT) — CRAG's specific contribution is pairing the
`INCORRECT`/low-confidence tier with a **concrete fallback action**: web
search as an alternative retrieval source, rather than simply abstaining.

```python
# FILE: src/corrective_rag.py
# STATUS: new file (Module 48)

from enum import Enum


class RetrievalConfidence(Enum):
    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


class CorrectiveRAG:
    """Formalizes CRAG's specific policy on top of evidence_decision_policy.py
    (Module 39): a confidence-tiered response to retrieval quality that
    names a CONCRETE fallback (web search) for the low-confidence tier,
    rather than only accept/reject/uncertain."""

    def __init__(self, confidence_evaluator, refiner, web_search_fallback):
        self.confidence_evaluator = confidence_evaluator
        self.refiner = refiner                    # strips irrelevant sub-passages from ambiguous evidence
        self.web_search_fallback = web_search_fallback

    def get_context(self, query: str, retrieved_documents: list[str]) -> tuple[list[str], str]:
        confidence = self.confidence_evaluator.evaluate(query, retrieved_documents)

        if confidence == RetrievalConfidence.CORRECT:
            return retrieved_documents, "used retrieved documents as-is"

        if confidence == RetrievalConfidence.AMBIGUOUS:
            # Neither fully trust nor fully discard -- refine what was
            # retrieved AND supplement with an external source, rather than
            # forcing a binary accept/reject the way a cruder gate would.
            refined = self.refiner.strip_irrelevant(retrieved_documents, query)
            web_results = self.web_search_fallback.search(query)
            return refined + web_results, "refined retrieved documents + web search supplement"

        # INCORRECT: retrieved evidence is discarded entirely, not merely
        # down-weighted -- CRAG's position is that low-confidence evidence
        # is worse than no evidence, echoing Module 21 section 5's
        # hard-constraint-vs-soft-ranking distinction.
        web_results = self.web_search_fallback.search(query)
        return web_results, "retrieved documents discarded; web search only"
```

```python
# FILE: src/test_corrective_rag.py
# STATUS: new file (Module 48)

from corrective_rag import CorrectiveRAG, RetrievalConfidence


class MockEvaluator:
    def __init__(self, verdict):
        self.verdict = verdict
    def evaluate(self, query, docs):
        return self.verdict


class MockRefiner:
    def strip_irrelevant(self, docs, query):
        return [d for d in docs if "irrelevant" not in d]


class MockWebSearch:
    def search(self, query):
        return ["web_result_1"]


def main():
    # INCORRECT confidence: retrieved docs must be FULLY discarded, not
    # blended with web results.
    crag = CorrectiveRAG(MockEvaluator(RetrievalConfidence.INCORRECT), MockRefiner(), MockWebSearch())
    context, action = crag.get_context("query", ["stale_doc"])
    assert "stale_doc" not in context
    assert context == ["web_result_1"]

    # AMBIGUOUS confidence: refined retrieved docs AND web results combined.
    crag = CorrectiveRAG(MockEvaluator(RetrievalConfidence.AMBIGUOUS), MockRefiner(), MockWebSearch())
    context, action = crag.get_context("query", ["good_doc", "irrelevant_doc"])
    assert "good_doc" in context and "web_result_1" in context
    assert "irrelevant_doc" not in context

    print("Corrective RAG test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_corrective_rag.py
```

## 5. Big loops — agentic orchestration, and what's actually new here

The "big loop" description — a multi-turn coordinator gathering chunks
sequentially until a completeness metric is satisfied — is, precisely,
Module 12's `IterativeRetriever` combined with Module 28's `AgentLoop` and
policy gateway. **There is no new mechanism to build here** — this is the
clearest case in the whole "loopback" family where the industry name
describes exactly what this course already built under a different name.
The one genuinely useful addition worth naming explicitly: **LoopRAG-style
check-agents** — a *dedicated*, separate agent whose only job is auditing
the primary agent's output against the original task plan, structurally
identical to Module 28 §13's independent-verification-agent pattern
(cross-agent verification, run by a genuinely separate process rather than
the same model grading its own work).

## 6. The unifying cost/latency tradeoff across all three loop sizes

Every loop size trades latency and cost for reliability, and the trade gets
more expensive the larger the loop:
```
Small  (query critique):     +1 cheap classification call
Medium (segment/answer verify): +1 verification call per segment or per answer
Big    (agentic, multi-hop):     +N tool calls, potentially N model calls
```
This is a direct instance of Module 45's cost multiplier principle
(orchestration iterations multiply the base pipeline cost, not add to it
linearly) — which means the decision of *which* loop size to apply to a
given query is exactly `decision_engine.py`'s (Module 23) job, not a fixed
architectural choice made once for the whole system. A simple factual query
doesn't need Self-RAG-style segment-level reflection or a CRAG-style
web-search fallback; a genuinely hard, high-risk query might need all three
loop sizes simultaneously — small loop to sharpen the query, medium loop to
verify each generated segment, big loop to coordinate multi-hop retrieval
across the whole task.

```python
# FILE: src/loop_size_router.py
# STATUS: new file (Module 48)

class LoopSizeRouter:
    """Extends decision_engine.py's (Module 23) RoutingDecision with a
    loop-size dimension -- the SAME complexity signal that already drives
    model tier and retrieval strategy should ALSO drive which loop sizes
    are active, rather than applying every loop unconditionally to every
    query regardless of cost."""

    def select_loops(self, complexity: str, risk: str) -> dict[str, bool]:
        if complexity == "low" and risk == "low":
            return {"small_loop": False, "medium_loop": False, "big_loop": False}
        if complexity == "medium":
            return {"small_loop": True, "medium_loop": True, "big_loop": False}
        # high complexity, or any elevated risk regardless of complexity
        return {"small_loop": True, "medium_loop": True, "big_loop": True}
```

## 7. What's genuinely new here vs. what's a rename

Being honest about this matters for anyone learning the field, not just for
this course's internal consistency: **the "closed-loop RAG" trend as
covered in current industry writing is, for the most part, a
*consolidation and naming* of techniques this course built independently in
Modules 11, 12, and 28** — the underlying architectural principles
(verify before trusting, retry with better information, bound the loop with
a budget) are not new ideas. **What is genuinely new, and worth learning by
name specifically**: Self-RAG's *trained* reflection tokens as a
concurrent-with-generation mechanism (§3) — a real architectural
alternative to post-hoc verification, not just a rename of it — and CRAG's
specific three-tier confidence policy with a named, concrete fallback
action (§4), which sharpens Module 39's generic accept/uncertain/reject
policy into something directly implementable. Knowing which is which is
part of genuine expertise in this space: being able to name-drop "Self-RAG"
correctly in a design conversation, while also knowing precisely which part
of it is new architecture and which part restates a principle you already
know under a different name.

## 8. What this module adds, precisely

Nothing in Modules 1–47 is replaced. This module organizes and names three
specific, industry-influential loopback frameworks against machinery this
course already built — confirming that Module 12/28's big loops are largely
a naming match, while Self-RAG's concurrent reflection-token verification
(§3) and CRAG's confidence-tiered fallback with a named action (§4) are
genuine, specific additions worth building explicitly — and ties all three
loop sizes together under one routing principle (§6) so that a production
system applies loopback machinery proportionally to query complexity and
risk, rather than paying its cost on every request regardless of need.
