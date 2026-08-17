# Module 46 — Multilingual & Cross-Lingual RAG
*(This module goes beyond the source course's own lessons. Every module so
far has implicitly assumed queries and documents share one language. Real
enterprise corpora rarely do — a French support ticket may need answering
from English documentation, and a single knowledge base often spans a dozen
languages simultaneously. This module builds cross-lingual retrieval,
language-aware chunking, and the specific failure modes — script mixing,
transliteration, translation-induced hallucination — that a
monolingual-first pipeline silently mishandles.)*

## 1. Three distinct problems hiding under "multilingual RAG"

**Multilingual retrieval**: documents exist in many languages; retrieval
must find the right one regardless of which language it's written in.
**Cross-lingual retrieval**: the query is in one language, the relevant
document is in another — a strictly harder version of the first problem,
since similarity now has to hold *across* languages, not just within one
corpus that happens to contain several. **Multilingual generation**: the
answer must be produced in the user's language, correctly citing evidence
that may have been retrieved in a different one. **These require different
solutions, and treating them as one problem is why naive multilingual RAG
deployments underperform**: a system solved for #1 (documents in many
languages, queried in their own language) can fail completely at #2 (a
Japanese query needing an English-only source document).

## 2. Cross-lingual embeddings — and their real, measurable limits

Module 2's embedder assumed one language. **Multilingual embedding models**
are trained specifically so that semantically equivalent text in different
languages lands near each other in the same vector space — *"refund
policy"* (English) and *"politique de remboursement"* (French) should embed
close together, enabling a French query to retrieve an English document
directly, without an intermediate translation step.

**This alignment is real but imperfect, and the imperfection is
predictable**: cross-lingual similarity is consistently weaker than
same-language similarity for the same semantic content, and the gap widens
for low-resource language pairs (the model saw far less parallel training
data for, say, Swahili↔Finnish than for English↔Spanish) and for
domain-specific terminology that a general multilingual model was never
trained to align (a legal or medical term's cross-lingual embedding
alignment is often noticeably worse than everyday vocabulary). **A
retrieval threshold tuned for monolingual similarity will systematically
under-retrieve valid cross-lingual matches** — this single fact is the root
cause of most "multilingual RAG doesn't work well" complaints, and the fix
is a language-pair-aware threshold, not a uniform one.

```python
# FILE: src/cross_lingual_threshold.py
# STATUS: new file (Module 46)

class CrossLingualThresholdAdjuster:
    """Applies a language-pair-specific similarity discount BEFORE
    comparing against retrieval thresholds, correcting for the systematic
    cross-lingual similarity gap section 2 describes. Thresholds should be
    calibrated empirically per pair (via eval_framework.py, Module 15,
    with a cross-lingual eval set) rather than guessed."""

    # Illustrative starting discounts — MUST be calibrated per deployment,
    # exactly like Module 21's DEFAULT_AUTHORITY_TIERS were never meant to
    # ship unmodified.
    _PAIR_DISCOUNTS = {
        ("en", "es"): 0.02, ("en", "fr"): 0.02, ("en", "de"): 0.03,
        ("en", "ja"): 0.06, ("en", "zh"): 0.06,
        ("en", "sw"): 0.12, ("fi", "sw"): 0.15,   # low-resource pairs: larger gap
    }
    _DEFAULT_DISCOUNT = 0.10   # conservative default for any untested pair

    def adjusted_threshold(self, base_threshold: float, query_lang: str, doc_lang: str) -> float:
        if query_lang == doc_lang:
            return base_threshold
        pair = tuple(sorted((query_lang, doc_lang)))
        discount = self._PAIR_DISCOUNTS.get(pair, self._DEFAULT_DISCOUNT)
        return max(0.0, base_threshold - discount)
```

## 3. Language identification — a mandatory, easy-to-skip first step

Every downstream decision in this module — which threshold to apply, which
chunking rules to use, which generation language to target — depends on
correctly identifying the language of both the query and each document.
**Skipping explicit language ID and assuming the corpus's "primary"
language is a common, silent source of degraded retrieval**: a
multilingual corpus with 95% English content and 5% Spanish will have its
Spanish documents systematically under-retrieved by any pipeline tuned
purely on English similarity statistics, because the 5% minority never gets
its own threshold calibration (§2) applied.

```python
# FILE: src/language_router.py
# STATUS: new file (Module 46)

class LanguageAwareRetriever:
    """Wraps hybrid_retriever.py (Module 6) with explicit language
    detection and per-pair threshold adjustment — the multilingual
    counterpart to Module 22's TemporalRouter: classify first, THEN apply
    the right strategy, never one global behavior for every request."""

    def __init__(self, base_retriever, language_detector, threshold_adjuster):
        self.base_retriever = base_retriever
        self.language_detector = language_detector
        self.threshold_adjuster = threshold_adjuster

    def search(self, query: str, base_threshold: float, top_k: int = 10) -> list[dict]:
        query_lang = self.language_detector.detect(query)
        raw_results = self.base_retriever.search(query, top_k=top_k * 3)   # over-fetch before filtering

        filtered = []
        for result in raw_results:
            doc_lang = result.get("language") or self.language_detector.detect(result["content"])
            threshold = self.threshold_adjuster.adjusted_threshold(base_threshold, query_lang, doc_lang)
            if result["score"] >= threshold:
                filtered.append({**result, "detected_language": doc_lang})

        return filtered[:top_k]
```

```python
# FILE: src/test_language_router.py
# STATUS: new file (Module 46)

from language_router import LanguageAwareRetriever
from cross_lingual_threshold import CrossLingualThresholdAdjuster


class MockDetector:
    def detect(self, text):
        return "fr" if "remboursement" in text.lower() else "en"


class MockBaseRetriever:
    def search(self, query, top_k):
        return [
            {"content": "Refund policy: 14 days.", "score": 0.62, "language": "en"},
            {"content": "Politique de remboursement: 14 jours.", "score": 0.58, "language": "fr"},
        ]


def main():
    retriever = LanguageAwareRetriever(MockBaseRetriever(), MockDetector(), CrossLingualThresholdAdjuster())

    # A French query against an English-dominant corpus: the English
    # document (score 0.62) would pass a flat 0.60 threshold anyway, but
    # the FRENCH document (score 0.58) would be WRONGLY dropped by a flat
    # threshold -- the cross-lingual discount must let it through.
    results = retriever.search("politique de remboursement", base_threshold=0.60, top_k=5)
    languages_returned = {r["detected_language"] for r in results}

    assert "fr" in languages_returned   # would fail without the threshold adjustment
    print(f"Returned languages: {languages_returned}")
    print("Language router test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_language_router.py
```

## 4. Query translation vs. native cross-lingual embedding — a real architectural choice

Two competing strategies exist, and the right one depends on the corpus:
**translate-then-retrieve** (translate the query into the corpus's dominant
language, then retrieve monolingually) is simpler and benefits from
mature, well-calibrated monolingual retrieval, but introduces translation
error as an additional failure point — a mistranslated query retrieves
against the wrong meaning entirely, with no downstream signal that anything
went wrong. **Native cross-lingual embedding** (§2) avoids the translation
step but inherits the cross-lingual similarity gap. **A hybrid approach is
often strongest**: retrieve via both paths independently and fuse with
Module 42 §7's cross-modal RRF (which needs no score comparability, only
rank — exactly the property that makes it work here too, fusing a
translated-query result list with a native-cross-lingual result list
despite their scores living in entirely different spaces).

## 5. Language-aware chunking — script and tokenization boundaries differ

Module 5's chunking assumed whitespace-delimited words and roughly
consistent information density per character. **Neither assumption holds
universally**: Chinese and Japanese text has no whitespace word boundaries
at all, meaning a chunker relying on word-count heuristics silently breaks;
languages with different average token-per-character ratios (a
`CHUNK_SIZE` tuned in tokens for English produces wildly different amounts
of actual content when applied unchanged to a language with a different
tokenization density). **Chunking parameters need to be language-aware, not
globally fixed**, exactly the same principle Module 5 established for
document-type-aware chunking, now extended along the language axis.

## 6. Transliteration and mixed-script queries

Real user queries are frequently messier than clean monolingual text: a
Hindi speaker might type a query in Latin script (Hinglish), a technical
query might mix English product names into an otherwise non-English
sentence, and proper nouns are often transliterated inconsistently across a
corpus (the same company name spelled three different ways when
transliterated from Cyrillic or Arabic script). **This is Module 30's
entity resolution problem, recurring specifically at the cross-script
level**: `"Moskva"`, `"Moscow"`, and `"Москва"` need to resolve to the same
canonical entity, and a naive text-matching or even monolingual-embedding
approach will treat them as unrelated strings unless the entity resolution
pipeline explicitly accounts for transliteration variants — extending
Module 30 §6's normalization stage with script-aware canonicalization, not
just case-folding and punctuation stripping.

## 7. Multilingual generation and citation across languages

Once retrieval succeeds cross-lingually, generation has its own failure
mode: **the answer must be produced in the user's query language, while
correctly citing evidence retrieved in a different one.** This means the
generation prompt has to carry an explicit target-language instruction
separate from the language of the assembled context (Module 10) — a system
that infers output language from context language alone will answer a
French query with an English answer whenever the best evidence happened to
be an English document, which is often exactly wrong for the user's actual
need.

**Citation across languages introduces a verification wrinkle**: Module
11's `ClaimVerifier`, checking whether a generated French claim is
supported by an English source passage, is itself doing cross-lingual
entailment — a harder, less reliable check than monolingual verification,
with the same measurable reliability gap §2 described for retrieval.
**Verification confidence should be discounted for cross-lingual citation
pairs**, feeding directly into Module 34's confidence decomposition (§10)
as one more explicit uncertainty source: `cross_lingual_verification
_uncertainty`, alongside data, retrieval, semantic, model, and temporal
uncertainty.

```python
# FILE: src/cross_lingual_citation_confidence.py
# STATUS: new file (Module 46)

class CrossLingualCitationConfidence:
    """Discounts claim_verifier.py's (Module 11) confidence when a claim's
    language differs from its cited evidence's language — feeding directly
    into Module 34's ConfidenceAggregator as an additional, explicit
    uncertainty component rather than silently trusting cross-lingual
    entailment at the same rate as monolingual entailment."""

    def __init__(self, cross_lingual_discount: float = 0.85):
        self.cross_lingual_discount = cross_lingual_discount

    def adjust(self, base_verification_confidence: float, claim_lang: str, evidence_lang: str) -> float:
        if claim_lang == evidence_lang:
            return base_verification_confidence
        return base_verification_confidence * self.cross_lingual_discount
```

## 8. Multilingual evaluation — a corpus in one language cannot validate the others

Module 15's regression suite and Module 32's hidden test set both need
**per-language stratification**, not one blended pass/fail. A system that
scores 95% on an English-only eval set can be badly broken for every other
language it claims to support — averaging across languages hides this
exactly the way Module 33 §10's aggregate treatment effect hides
per-segment regressions. **The deployment gate (Module 32 §10) needs a
per-language conjunction**: `min(groundedness across all supported
languages) >= threshold`, not `average(groundedness across languages) >=
threshold` — the same conjunction-over-average principle applied along the
language axis instead of the metric axis.

## 9. Multilingual chunking in practice — a worked implementation

```python
# FILE: src/multilingual_chunker.py
# STATUS: new file (Module 46)

class MultilingualChunker:
    """Extends chunker.py (Module 5) with per-language parameters, rather
    than one global CHUNK_SIZE — a chunk size tuned in tokens for English
    prose produces a very different amount of actual information when
    applied unchanged to a language with a different tokens-per-character
    ratio or no whitespace word boundaries at all (CJK languages)."""

    _LANGUAGE_CHUNK_PROFILES = {
        # (target_chunk_tokens, sentence_boundary_strategy)
        "en": (400, "period_space"),
        "de": (350, "period_space"),   # German compounds pack more meaning per token
        "zh": (250, "punctuation_only"),   # no whitespace word boundaries
        "ja": (250, "punctuation_only"),
        "ar": (380, "period_space"),
    }
    _DEFAULT_PROFILE = (400, "period_space")

    def __init__(self, base_chunker, language_detector):
        self.base_chunker = base_chunker
        self.language_detector = language_detector

    def chunk(self, document_text: str) -> list[dict]:
        language = self.language_detector.detect(document_text)
        target_tokens, boundary_strategy = self._LANGUAGE_CHUNK_PROFILES.get(
            language, self._DEFAULT_PROFILE)
        chunks = self.base_chunker.chunk(
            document_text, chunk_size=target_tokens, boundary_strategy=boundary_strategy)
        return [{"content": c, "language": language} for c in chunks]
```

```python
# FILE: src/test_multilingual_chunker.py
# STATUS: new file (Module 46)

from multilingual_chunker import MultilingualChunker


class MockBaseChunker:
    def chunk(self, text, chunk_size, boundary_strategy):
        # records what parameters it was actually called with, so the test
        # can confirm language-specific routing occurred
        self.last_chunk_size = chunk_size
        self.last_boundary_strategy = boundary_strategy
        return [text]


class MockDetector:
    def detect(self, text):
        return "zh" if any("\u4e00" <= ch <= "\u9fff" for ch in text) else "en"


def main():
    base = MockBaseChunker()
    chunker = MultilingualChunker(base, MockDetector())

    chunker.chunk("This is English prose with normal spacing.")
    assert base.last_chunk_size == 400
    assert base.last_boundary_strategy == "period_space"

    chunker.chunk("这是中文文本没有空格分词")
    assert base.last_chunk_size == 250   # Chinese profile: smaller token budget, no whitespace boundaries
    assert base.last_boundary_strategy == "punctuation_only"

    print("Multilingual chunker test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_multilingual_chunker.py
```

## 10. Language-stratified deployment gates — closing the averaging trap concretely

```python
# FILE: src/multilingual_deployment_gate.py
# STATUS: new file (Module 46) — extends deployment_gate.py (Module 32)
# with per-language conjunction instead of one blended metric

class MultilingualDeploymentGate:
    """A candidate must clear the quality floor for EVERY supported
    language independently — never an average across languages, which
    would let strong English performance mask a badly broken minority-
    language experience exactly the way Module 33 section 10's aggregate
    treatment effect hides per-segment regressions."""

    def __init__(self, min_groundedness: float = 0.90):
        self.min_groundedness = min_groundedness

    def evaluate(self, groundedness_by_language: dict[str, float]) -> tuple[bool, list[str]]:
        failures = [
            f"{lang}: groundedness {score:.3f} below {self.min_groundedness}"
            for lang, score in groundedness_by_language.items()
            if score < self.min_groundedness
        ]
        return len(failures) == 0, failures
```

```python
# FILE: src/test_multilingual_deployment_gate.py
# STATUS: new file (Module 46)

from multilingual_deployment_gate import MultilingualDeploymentGate


def main():
    gate = MultilingualDeploymentGate(min_groundedness=0.90)

    # Strong English, badly broken Japanese -- a blended AVERAGE
    # (0.97+0.72)/2 = 0.845 could look "close enough" on some fixed
    # threshold; the per-language conjunction correctly rejects it.
    scores = {"en": 0.97, "es": 0.93, "ja": 0.72}
    passed, failures = gate.evaluate(scores)

    assert passed is False
    assert any("ja" in f for f in failures)
    assert not any("en" in f for f in failures)

    print(f"Gate failures: {failures}")
    print("Multilingual deployment gate test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_multilingual_deployment_gate.py
```

## 11. What this module adds, precisely

Nothing in Modules 1–45 is replaced. What this module adds is the
recognition that "language" is a dimension that has to be threaded through
retrieval thresholds, chunking parameters, entity resolution, generation
targeting, and evaluation stratification — exactly the way Module 42
threaded "modality" through the same set of stages. A RAG system validated
only in its primary language, deployed against a genuinely multilingual
corpus and user base, will silently under-retrieve minority-language
content, mis-transliterate entities, answer in the wrong language, and
report evaluation numbers that mean nothing for the languages the hidden
test set never stratified against.
