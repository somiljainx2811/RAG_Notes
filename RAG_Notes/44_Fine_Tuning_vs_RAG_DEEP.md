# Module 44 — Fine-Tuning vs. RAG: Embedding Fine-Tuning, LoRA Adapters, RAFT & the Hybrid Decision Framework
*(This module goes beyond the source course's own lessons. Every module up
to this point treated the generator and embedder as fixed, swappable
components (Module 23's model gateway routes between them, but never asks
whether one of them should be *adapted* to the domain instead of just
selected). This module builds the other axis entirely: when does fine-tuning
actually solve a problem retrieval can't, when does it make things worse,
and how do the two combine — because for most production systems the answer
isn't "RAG or fine-tuning," it's a specific, principled mix of both.)*

## 1. The question is almost always framed wrong

*"Should we fine-tune or use RAG?"* treats these as competing solutions to
one problem. **They solve different problems, and conflating them leads to
the two most common mistakes in this space**: fine-tuning a model on
company documents hoping it will "know" the company's current policies (it
will memorize a stale snapshot — Module 22's knowledge drift applies to
model weights exactly as it applies to a document index, except a
fine-tuned model can't be re-indexed in an afternoon), and relying purely on
RAG for a task that's actually about *behavior* — output format, tone,
domain-specific reasoning style, tool-use conventions — that retrieval
cannot supply no matter how good the retrieved evidence is, because
retrieval injects *content* into context, not a change in how the model
*processes* that content.

## 2. What each technique actually changes

```
RAG:          changes what the model KNOWS at inference time (via retrieved context)
Fine-tuning:   changes how the model BEHAVES (via updated weights)
```
A model fine-tuned on customer support transcripts learns the *pattern* of
a good support response — tone, structure, what to ask, when to escalate —
without memorizing any specific customer's data as fact (assuming the
fine-tuning set is used for behavior, not knowledge injection, per §3).
Retrieval then supplies the specific, current facts that behavior pattern
should be applied to. **This is the central insight the rest of this module
elaborates: fine-tuning teaches behavior; RAG supplies facts; conflating the
two roles is the source of most fine-tuning disappointments.**

## 3. The knowledge-injection fine-tuning trap

The most common fine-tuning mistake: taking the exact corpus RAG would
retrieve from, and fine-tuning the generator on it directly, hoping the
model will "learn" the facts. This fails for reasons this course has already
established elsewhere:

- **Staleness** (Module 22): a fact baked into model weights is exactly as
  stale as the training snapshot, and updating it requires a full
  fine-tuning run — hours to days — versus Module 22's `BitemporalStore`
  update, which is near-instantaneous.
- **No provenance** (Module 24): a fine-tuned model's output has no
  traceable citation back to a specific source document — Module 24's
  entire reproducibility tuple assumes evidence is retrievable and
  attributable; a fact recalled from fine-tuned weights has neither.
- **Hallucination risk increases, not decreases**: fine-tuning on a
  knowledge corpus teaches the model to produce *fluent text in that
  domain's style*, which measurably increases the model's tendency to
  generate plausible-sounding but incorrect facts when its weight-encoded
  "memory" of a specific detail is imperfect — the model has learned to
  sound authoritative about the domain without a reliable retrieval
  mechanism keeping it honest.
- **No conflict handling** (Module 21): weights cannot represent "these two
  sources disagree" the way a `ConflictDetector` can — training on
  contradictory documents just averages them into a single, unpredictable
  blend.

**The rule this section establishes**: if the goal is "the model should know
X," the answer is almost always retrieval, not fine-tuning — precisely
because retrieval gives you all four of the properties above for free, and
fine-tuning gives you none of them.

## 4. What fine-tuning is actually good for

Fine-tuning earns its cost when the goal is genuinely behavioral, not
factual:

- **Output format compliance**: consistently producing valid JSON matching
  a specific schema, a specific citation format, or a house writing style —
  patterns few-shot prompting can approximate but fine-tuning enforces far
  more reliably at scale.
- **Domain-specific reasoning style**: a legal-document-analysis model that
  has learned to systematically check for specific clause types, or a
  medical-triage model that has learned a specific differential-diagnosis
  reasoning pattern — the *process*, not the facts the process operates on.
- **Tool-use conventions**: an agent (Module 28) that needs to reliably
  produce well-formed tool calls in a specific format, especially for
  smaller models that struggle with complex tool schemas out of the box.
- **Latency/cost reduction via distillation**: Module 25 §9 already
  introduced this — a large teacher model's behavior on a specific,
  narrow task distilled into a smaller, cheaper, faster student model. This
  is fine-tuning's strongest, least controversial use case, because the
  target behavior (not knowledge) is exactly what's being transferred.
- **Domain vocabulary and jargon fluency**: a model that has seen enough
  domain-specific terminology to use it naturally and interpret it
  correctly in queries — a real, if narrower, benefit distinct from
  knowledge injection, since fluency with a vocabulary is a behavioral
  property even though it's acquired from a text corpus.

## 5. Embedding fine-tuning — a different, usually better-justified case

Everything in §3 argues against fine-tuning the *generator* on domain
knowledge. Fine-tuning the *embedder* used for retrieval is a substantially
different, often well-justified decision, because it doesn't inject facts —
it improves the geometry of the space Module 3's vector search operates in.

**When it helps**: a general-purpose embedder trained on broad web text may
not place domain-specific synonyms and jargon near each other correctly —
"CVE" and "vulnerability," or a company's internal product code names and
their public descriptions, might not cluster well in a general embedding
space. Fine-tuning the embedder on domain-specific (query, relevant
document) pairs directly improves retrieval recall for exactly this
vocabulary, without touching the generator or injecting any facts into
weights the way §3 warns against.

```python
# FILE: src/embedding_finetune_dataset.py
# STATUS: new file (Module 44)

from dataclasses import dataclass


@dataclass
class ContrastivePair:
    """The standard training unit for embedding fine-tuning: a query, a
    relevant (positive) document, and one or more irrelevant (negative)
    documents. The training objective pulls query+positive together in
    embedding space and pushes query+negative apart — directly shaping the
    geometry hybrid_retriever.py (Module 6) searches over."""
    query: str
    positive: str
    negatives: list[str]


class ContrastiveDatasetBuilder:
    """Builds a fine-tuning dataset FROM PRODUCTION RETRIEVAL LOGS, not
    from scratch — reusing exactly the signal eval_framework.py (Module 15)
    and the reranker (Module 7) already produce: a query, the document a
    human or the reranker confirmed as relevant, and lower-ranked documents
    from the same retrieval as negatives."""

    def __init__(self, hard_negative_ratio: float = 0.7):
        # "hard negatives" — documents that were RETRIEVED (so superficially
        # plausible) but NOT selected as relevant — teach the embedder a much
        # sharper decision boundary than random negatives would.
        self.hard_negative_ratio = hard_negative_ratio

    def build_from_retrieval_log(self, query: str, ranked_results: list[str],
                                  confirmed_relevant_id: str, num_negatives: int = 4) -> ContrastivePair:
        positive = confirmed_relevant_id
        candidates = [doc_id for doc_id in ranked_results if doc_id != positive]

        num_hard = int(num_negatives * self.hard_negative_ratio)
        hard_negatives = candidates[:num_hard]           # top-ranked-but-wrong: hardest to distinguish
        easy_negatives = candidates[-(num_negatives - num_hard):] if num_negatives > num_hard else []

        return ContrastivePair(query=query, positive=positive, negatives=hard_negatives + easy_negatives)
```
**Why hard negatives matter so much**: a random, obviously-irrelevant
document as a negative example teaches the embedder almost nothing new — it
was already far away in embedding space. A hard negative (retrieved highly,
but confirmed wrong by the reranker or a human) is exactly the case where
the embedder's current geometry is *insufficiently discriminating* — these
are the examples that actually move the decision boundary where it needs to
move.

### Evaluating whether embedding fine-tuning actually helped
Fine-tuning an embedder is not something to deploy on faith — it needs
exactly the regression-suite discipline Module 15 established for any other
pipeline change:
```python
# FILE: src/embedding_finetune_eval.py
# STATUS: new file (Module 44)

class EmbeddingFineTuneEvaluator:
    """Compares fine-tuned vs. base embedder on Module 15's held-out eval
    set — this is deployment_gate.py's (Module 32 section 10) conjunction
    check, applied specifically to a retrieval-quality metric rather than
    end-to-end answer quality, since embedding fine-tuning should ONLY be
    judged on whether it improves retrieval, not on unrelated dimensions."""

    def __init__(self, min_recall_improvement: float = 0.02, max_regression_on_general_queries: float = 0.01):
        self.min_recall_improvement = min_recall_improvement
        self.max_regression_on_general_queries = max_regression_on_general_queries

    def should_deploy(self, domain_recall_base: float, domain_recall_finetuned: float,
                       general_recall_base: float, general_recall_finetuned: float) -> tuple[bool, str]:
        domain_improvement = domain_recall_finetuned - domain_recall_base
        general_regression = general_recall_base - general_recall_finetuned

        if domain_improvement < self.min_recall_improvement:
            return False, f"domain recall improvement {domain_improvement:.3f} below threshold"
        if general_regression > self.max_regression_on_general_queries:
            # A fine-tuned embedder that gets BETTER at domain jargon but
            # WORSE at general queries has overfit — exactly the regression
            # a conjunction gate (not an average) is designed to catch.
            return False, f"general-query recall regressed by {general_regression:.3f}, exceeding tolerance"
        return True, "improves domain recall without regressing general-query performance"
```
**The general-query regression check is the critical safeguard**: fine-
tuning on narrow domain data can overfit the embedding space to that
domain's vocabulary at the expense of everything else the corpus
contains — a model that gets much better at retrieving legal clauses but
measurably worse at retrieving general HR documents has not been correctly
fine-tuned, it's been narrowed, and this check is what catches that before
deployment rather than after a support ticket surfaces it.

## 6. Parameter-efficient fine-tuning — LoRA and why it changes the cost calculus

Full fine-tuning updates every weight in the model — expensive in compute,
storage (a full new model copy per fine-tuned variant), and risk (harder to
verify what changed, harder to roll back cleanly). **Low-Rank Adaptation
(LoRA)** freezes the base model entirely and trains a small number of
additional low-rank matrices injected into specific layers — typically well
under 1% of the base model's parameter count.

```
Base model weights:  FROZEN, unchanged
LoRA adapter:        small trainable matrices, added on top
Effective model:     base_output + adapter_output
```
**Why this matters architecturally, not just computationally**: because the
base model is untouched, **multiple LoRA adapters can be trained
independently and swapped at inference time** — a support-tone adapter, a
legal-analysis adapter, and a code-generation adapter can all sit alongside
one shared base model, loaded per-request based on the task, rather than
maintaining three entirely separate fine-tuned model copies. This connects
directly to Module 23's model gateway: adapter selection becomes another
routing dimension the gateway can decide per request, alongside model tier
and provider.

```python
# FILE: src/lora_adapter_router.py
# STATUS: new file (Module 44)

from dataclasses import dataclass


@dataclass
class LoRAAdapter:
    adapter_id: str
    task_domain: str          # "support_tone" | "legal_analysis" | "code_generation"
    base_model_id: str        # must match the currently-loaded base model exactly
    version: str


class LoRAAdapterRouter:
    """Extends decision_engine.py's (Module 23) routing decision with adapter
    selection — one more dimension alongside model tier, exactly like
    retrieval strategy and verification depth were already routed per
    request. Adapters are matched to base model VERSION explicitly, because
    an adapter trained against one base model checkpoint is not guaranteed
    compatible with a different one."""

    def __init__(self, adapters: list[LoRAAdapter]):
        self._by_domain = {a.task_domain: a for a in adapters}

    def select(self, task_domain: str, loaded_base_model_id: str) -> LoRAAdapter | None:
        adapter = self._by_domain.get(task_domain)
        if adapter is None:
            return None   # no adapter for this domain — fall back to the base model, unadapted
        if adapter.base_model_id != loaded_base_model_id:
            # Never silently apply a mismatched adapter — this is the same
            # "compatibility must be explicit, not assumed" discipline
            # Module 35's typed operators enforce for plan compatibility.
            return None
        return adapter
```
**Rollback and risk, compared to full fine-tuning**: if a LoRA adapter
underperforms in production, disabling it is instantaneous — the base
model is untouched and immediately available. A full fine-tune gone wrong
requires redeploying an entirely different model artifact. This makes LoRA
adapters a substantially lower-risk way to experiment with behavioral
adaptation, directly compatible with Module 33's experimentation framework:
an adapter can be A/B tested (Module 33 §4-§6) exactly like any other
system variant, with a kill switch (Module 33 §15) that simply stops
applying the adapter rather than rolling back a full model deployment.

## 7. RAFT — Retrieval-Augmented Fine-Tuning

A technique specifically designed to combine both worlds rather than choose
between them: fine-tune the generator not on raw domain facts (§3's
mistake) but on **the actual RAG task itself** — given a query and a mix of
relevant and irrelevant retrieved documents (matching what real retrieval
will actually hand it at inference time), teach the model to correctly
identify and cite the relevant ones while ignoring the distractors.

```python
# FILE: src/raft_dataset_builder.py
# STATUS: new file (Module 44)

import random
from dataclasses import dataclass


@dataclass
class RAFTExample:
    """Training example structure for RAFT: the query, a MIX of relevant
    and distractor documents (mirroring what hybrid_retriever.py, Module 6,
    actually returns — imperfect, not hand-picked), and the target answer
    with citations pointing ONLY at the genuinely relevant documents."""
    query: str
    documents: list[str]           # relevant + distractor documents, SHUFFLED
    relevant_document_indices: list[int]
    target_answer: str


class RAFTDatasetBuilder:
    """Builds training data that teaches the model the actual skill RAG
    needs at inference time: distinguishing relevant from irrelevant
    retrieved context, not recalling facts from weights. This directly
    trains the behavior claim_verifier.py (Module 11) checks for at
    inference time, baking grounding discipline into the model itself as
    a complementary, not competing, defense."""

    def __init__(self, num_distractors: int = 3, seed: int = 0):
        self.num_distractors = num_distractors
        self.rng = random.Random(seed)

    def build_example(self, query: str, relevant_docs: list[str],
                       distractor_pool: list[str], answer: str) -> RAFTExample:
        distractors = self.rng.sample(distractor_pool, min(self.num_distractors, len(distractor_pool)))
        all_docs = relevant_docs + distractors
        indices = list(range(len(all_docs)))
        self.rng.shuffle(indices)

        shuffled_docs = [all_docs[i] for i in indices]
        relevant_indices_after_shuffle = [
            new_idx for new_idx, old_idx in enumerate(indices) if old_idx < len(relevant_docs)
        ]

        return RAFTExample(
            query=query, documents=shuffled_docs,
            relevant_document_indices=relevant_indices_after_shuffle,
            target_answer=answer,
        )
```

```python
# FILE: src/test_raft_dataset_builder.py
# STATUS: new file (Module 44)

from raft_dataset_builder import RAFTDatasetBuilder


def main():
    builder = RAFTDatasetBuilder(num_distractors=3, seed=42)

    example = builder.build_example(
        query="What is the refund policy?",
        relevant_docs=["Refunds are processed within 14 days."],
        distractor_pool=["Office hours are 9-5.", "The API rate limit is 100/min.", "Parking is on level 2."],
        answer="Refunds are processed within 14 days.",
    )

    assert len(example.documents) == 4   # 1 relevant + 3 distractors
    assert len(example.relevant_document_indices) == 1
    # The relevant document, wherever it landed after shuffling, must
    # actually be the refund policy sentence.
    relevant_idx = example.relevant_document_indices[0]
    assert "14 days" in example.documents[relevant_idx]

    print("RAFT dataset builder test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_raft_dataset_builder.py
```
**Why RAFT is a meaningfully better fit than either pure fine-tuning or
pure prompting for this specific skill**: prompting alone (Module 10's
context assembly) relies on the base model's general instruction-following
ability to correctly weigh relevant against irrelevant context, which
smaller models in particular can do inconsistently. RAFT trains this
specific discrimination skill directly, while — critically — **never
training the model on domain facts as ground truth to memorize**; the facts
stay in the retrieved documents where Module 22's freshness machinery can
keep them current, and only the *skill* of using them correctly gets baked
into weights.

## 8. The decision framework

```python
# FILE: src/adaptation_decision_engine.py
# STATUS: new file (Module 44) — a companion to architecture_decision.py
# (Module 26), applied to the fine-tuning-vs-RAG axis specifically

from dataclasses import dataclass
from enum import Enum


class AdaptationStrategy(Enum):
    RAG_ONLY = "rag_only"
    RAG_PLUS_EMBEDDING_FINETUNE = "rag_plus_embedding_finetune"
    RAG_PLUS_LORA_BEHAVIOR = "rag_plus_lora_behavior"
    RAG_PLUS_RAFT = "rag_plus_raft"
    FULL_FINETUNE_JUSTIFIED = "full_finetune_justified"


@dataclass
class AdaptationRequirements:
    needs_current_facts: bool          # will the underlying facts change over time?
    needs_citations: bool               # does the answer need traceable provenance?
    domain_vocabulary_mismatch: bool     # does the general embedder underperform on domain jargon?
    needs_specific_output_format: bool   # structured output, tone, or reasoning style?
    needs_context_discrimination: bool    # will retrieval hand back a mix of relevant/irrelevant docs?
    latency_cost_critical: bool           # would a smaller, distilled model meaningfully help?


class AdaptationDecisionEngine:
    """Mirrors architecture_decision.py's (Module 26) conservative,
    lowest-sufficient-complexity philosophy: never recommends fine-tuning
    of any kind unless a SPECIFIC requirement in this list actually demands
    it. 'needs_current_facts and needs_citations' alone should never route
    toward full fine-tuning, per section 3's entire argument."""

    def recommend(self, req: AdaptationRequirements) -> tuple[AdaptationStrategy, list[str]]:
        reasons = ["RAG handles current, citable facts by default — this is always the baseline."]

        if req.needs_current_facts or req.needs_citations:
            reasons.append("Facts must stay current and/or traceable — do NOT fine-tune knowledge into weights.")

        strategy = AdaptationStrategy.RAG_ONLY

        if req.domain_vocabulary_mismatch:
            strategy = AdaptationStrategy.RAG_PLUS_EMBEDDING_FINETUNE
            reasons.append("Domain vocabulary underserved by the general embedder -> fine-tune the EMBEDDER only.")

        if req.needs_context_discrimination:
            strategy = AdaptationStrategy.RAG_PLUS_RAFT
            reasons.append("Retrieval returns a realistic mix of relevant/irrelevant context -> train discrimination via RAFT.")

        if req.needs_specific_output_format or req.latency_cost_critical:
            strategy = AdaptationStrategy.RAG_PLUS_LORA_BEHAVIOR
            reasons.append("Behavioral/format/latency requirement -> a LoRA adapter for BEHAVIOR, not knowledge.")

        return strategy, reasons
```

```python
# FILE: src/test_adaptation_decision_engine.py
# STATUS: new file (Module 44)

from adaptation_decision_engine import AdaptationDecisionEngine, AdaptationRequirements, AdaptationStrategy


def main():
    engine = AdaptationDecisionEngine()

    # Facts change often, citations required, nothing else unusual: pure RAG.
    simple = AdaptationRequirements(True, True, False, False, False, False)
    strategy, _ = engine.recommend(simple)
    assert strategy == AdaptationStrategy.RAG_ONLY

    # Domain jargon mismatch only: embedding fine-tune, not the generator.
    jargon_case = AdaptationRequirements(True, True, True, False, False, False)
    strategy, _ = engine.recommend(jargon_case)
    assert strategy == AdaptationStrategy.RAG_PLUS_EMBEDDING_FINETUNE

    # Needs to discriminate relevant from irrelevant retrieved context: RAFT.
    discrimination_case = AdaptationRequirements(True, True, False, False, True, False)
    strategy, _ = engine.recommend(discrimination_case)
    assert strategy == AdaptationStrategy.RAG_PLUS_RAFT

    print("Adaptation decision engine test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_adaptation_decision_engine.py
```

## 9. When full fine-tuning actually is justified

The decision engine above deliberately never routes to
`FULL_FINETUNE_JUSTIFIED` automatically — this is a deliberate design
choice, not an oversight. Full fine-tuning is justified in narrow cases:
deploying to an environment where even a LoRA adapter's inference-time
overhead is unacceptable and a permanently-merged, self-contained model is
required; a task so specialized that behavior needs to be baked in at every
layer, not just the low-rank subspace LoRA modifies; or regulatory
environments that specifically require a single, auditable, frozen model
artifact rather than a base-model-plus-adapter composition. **These are
deployment-topology decisions, not quality decisions** — full fine-tuning
rarely outperforms RAFT or LoRA on the underlying task itself; it's
justified by operational constraints, and should be selected explicitly for
that reason, never as a default.

## 10. What this module adds, precisely

Nothing in Modules 1–43 is replaced — Module 23's model gateway now has an
adapter-routing dimension to route across (§6); Module 33's experimentation
framework applies directly to adapter and fine-tune rollout (§6); Module 15's
regression suite is exactly what gates an embedding fine-tune's deployment
(§5). What this module adds is the missing other half of "which model
should handle this request": not just *which* model or provider, but
*whether the model itself should be adapted at all*, and if so, along which
axis — knowledge (almost never, per §3), retrieval geometry (§5), behavior
(§6), or the combined skill of using retrieved context correctly (§7) —
each with a fundamentally different risk profile, cost structure, and
rollback story, and a decision framework that defaults to the cheapest,
lowest-risk option unless a specific, named requirement justifies more.
