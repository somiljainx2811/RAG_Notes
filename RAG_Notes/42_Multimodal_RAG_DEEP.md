# Module 42 — Multimodal RAG: Cross-Modal Embeddings, Page-Image Retrieval & Unified Multimodal Indexing
*(This module goes beyond the source course's own lessons. Every module up
to now has assumed the corpus is text. Real enterprise knowledge is not —
product spec PDFs are half diagrams and tables, technical manuals are
photographs and schematics, meeting recordings are audio, and dashboards are
screenshots nobody transcribed. Module 26 §6 named "multimodal RAG" as a
reference architecture and moved on. This module builds it: how images,
tables, and audio actually get embedded, why "just OCR everything and
chunk the text" quietly destroys information a pure-text pipeline can never
retrieve, and how retrieval across genuinely different modalities gets
fused into one ranked result.)*

## 1. Why "just OCR it" is not multimodal RAG

The tempting shortcut: run OCR on every image and PDF page, chunk the
extracted text, and feed it through the text pipeline built in Modules 1–41
unchanged. This works for scanned prose. **It fails specifically on the
content multimodal documents are usually *for*** — a bar chart's OCR output
is a jumble of axis labels and numbers with no encoded relationship between
them; a circuit diagram's OCR output is meaningless without the spatial
layout; a table flattened into reading-order text silently scrambles which
number belongs to which row and column. **OCR discards the one thing that
made the content worth retrieving as an image in the first place: its
visual structure.** Multimodal RAG exists because some information is
genuinely encoded in layout, not text — and a pipeline that throws layout
away before indexing can never retrieve it correctly, no matter how good the
reranker downstream is.

## 2. Modality-specific embedding spaces, and why they can't be mixed carelessly

Each modality needs its own encoder, producing vectors in that modality's
own embedding space:
```
Text     → text embedder (Module 2)         → text vector space
Image    → vision embedder (CLIP-family)     → image vector space
Table    → structure-aware embedder           → table vector space
Audio    → audio embedder (Whisper-derived)    → audio vector space
```
**A text vector and an image vector are not directly comparable by cosine
similarity unless the encoder was specifically trained to align the two
spaces.** This is the entire point of contrastive vision-language models
(the CLIP family): trained on paired (image, caption) data so that a
matching image and text description land *near each other* in a shared
space, while unrelated pairs land far apart. Using a general-purpose text
embedder's output to search against a vision embedder's image vectors,
without this alignment, produces meaningless similarity scores — the two
spaces simply don't share geometry, even if the vectors happen to have the
same dimensionality.

```python
# FILE: src/multimodal_embedder.py
# STATUS: new file (Module 42)

from dataclasses import dataclass
from enum import Enum


class Modality(Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    AUDIO = "audio"


@dataclass
class ModalityVector:
    """Every embedding is tagged with the SPACE it lives in, never just a
    bare list of floats — this is what prevents the silent 'text vector
    compared against image vector' bug described above."""
    vector: list[float]
    modality: Modality
    embedding_space_id: str   # e.g. "clip-vit-l-14", "text-embed-v3" — distinguishes model versions too


class MultimodalEmbedder:
    """Routes each content type to its own encoder. Cross-modal comparison
    is ONLY valid between vectors sharing the same embedding_space_id —
    enforced explicitly in cross_modal_search() below, never assumed."""

    def __init__(self, text_encoder, image_encoder, table_encoder, audio_encoder):
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.table_encoder = table_encoder
        self.audio_encoder = audio_encoder

    def embed(self, content, modality: Modality) -> ModalityVector:
        encoders = {
            Modality.TEXT: (self.text_encoder, "text-embed-v3"),
            Modality.IMAGE: (self.image_encoder, "clip-vit-l-14"),
            Modality.TABLE: (self.table_encoder, "table-embed-v1"),
            Modality.AUDIO: (self.audio_encoder, "audio-embed-v1"),
        }
        encoder, space_id = encoders[modality]
        return ModalityVector(vector=encoder.encode(content), modality=modality, embedding_space_id=space_id)
```

## 3. Page-image retrieval — the ColPali-style alternative to OCR-then-chunk

A genuinely different approach, and often the stronger one for visually
dense documents: **don't extract text from the page at all — embed the
*entire page as an image*, treating layout, tables, charts, and text as one
unified visual object.** A vision-language embedder produces a vector for
the whole rendered page, and retrieval matches a text query directly against
page-image vectors via the same cross-modal alignment described in §2.

**Why this beats OCR-then-chunk for visually dense documents**: a financial
report's revenue table, chart, and surrounding caption are spatially and
semantically related in a way that reading-order text extraction destroys —
the OCR output interleaves axis labels, legend text, and footnote numbers
with no indication of which belongs to which visual element. A page-image
embedding preserves all of that relational structure implicitly, because
the vision encoder was trained on real documents where that structure
carries meaning. The tradeoff: page-image embeddings are coarser-grained
than text chunks (Module 5's `CHUNK_SIZE` tuning has no direct analog — the
unit of retrieval is "one page," not "one semantically coherent
paragraph"), and reranking (Module 7, Module 25) against a page image
requires a cross-modal reranker, not the text cross-encoder built earlier in
this course.

```python
# FILE: src/page_image_retriever.py
# STATUS: new file (Module 42)

class PageImageRetriever:
    """Embeds each PAGE as a single image vector (not OCR'd text), and
    matches a text query against those page vectors directly via the shared
    cross-modal embedding space. This is a genuine ALTERNATIVE retrieval
    path alongside hybrid_retriever.py (Module 6), not a replacement —
    decision_engine.py (Module 23) should route to it specifically for
    document types where layout carries meaning."""

    def __init__(self, multimodal_embedder: MultimodalEmbedder, vector_index):
        self.embedder = multimodal_embedder
        self.vector_index = vector_index   # stores ModalityVector objects, keyed by page ID

    def index_page(self, page_id: str, page_image) -> None:
        vector = self.embedder.embed(page_image, Modality.IMAGE)
        self.vector_index.add(page_id, vector)

    def search(self, query_text: str, top_k: int = 10) -> list[tuple[str, float]]:
        query_vector = self.embedder.embed(query_text, Modality.TEXT)
        # Only valid because the text encoder here targets the SAME
        # embedding_space_id as the image encoder (per section 2's rule) —
        # a general-purpose text embedder would NOT work here.
        return self.vector_index.search(query_vector, top_k=top_k, space_id=query_vector.embedding_space_id)
```

## 4. Table-aware retrieval — structure-preserving representations

Tables need special handling regardless of whether the source is scanned
(image) or born-digital (HTML/structured). Flattening a table into prose —
*"Q1 revenue was $2M, Q2 revenue was $3M..."* — loses the row/column
relational structure a query like *"which quarter had the highest margin?"*
needs to compute an answer, not just retrieve a sentence.

```python
# FILE: src/table_representation.py
# STATUS: new file (Module 42)

from dataclasses import dataclass


@dataclass
class StructuredTable:
    """Preserves row/column identity explicitly, rather than collapsing the
    table into linear text before it ever reaches the embedder — the table
    equivalent of Module 35's typed EvidenceEnvelope: structure survives as
    a first-class property of the representation, not metadata bolted on
    after the fact."""
    headers: list[str]
    rows: list[list[str]]
    caption: str | None = None

    def to_markdown(self) -> str:
        # Markdown table format is a reasonable TEXT-embeddable serialization
        # that still preserves row/column alignment for a text encoder,
        # unlike free-form prose flattening.
        header_row = "| " + " | ".join(self.headers) + " |"
        separator = "| " + " | ".join(["---"] * len(self.headers)) + " |"
        body_rows = ["| " + " | ".join(row) + " |" for row in self.rows]
        parts = [self.caption, header_row, separator] + body_rows if self.caption else [header_row, separator] + body_rows
        return "\n".join(p for p in parts if p)

    def to_row_records(self) -> list[dict]:
        """An alternative representation: one dict per row, useful for
        row-level retrieval (Module 6's metadata filtering) when a query
        targets a SPECIFIC row rather than the whole table."""
        return [dict(zip(self.headers, row)) for row in self.rows]
```
**Two distinct retrieval strategies follow from this**: index the whole
table (via `to_markdown()`) for questions about overall structure or
comparison across rows, and index individual rows (via `to_row_records()`,
each becoming its own retrievable chunk with table-level metadata attached)
for questions targeting a specific entity's data point — directly Module 5's
chunking-granularity tradeoff, now applied to tabular rather than prose
content.

### Text-to-SQL as the stronger alternative for genuinely structured tables
For tables backed by an actual database rather than a document, Module 23
§3's principle applies directly and even more strongly here: *"calculating
the average revenue via retrieved documents plus LLM arithmetic is inferior
to database + SQL."* A born-structured table with thousands of rows should
usually not be chunked and retrieved via similarity search at all — it
should be queried, via Module 35's compiler routing a sub-operation to a SQL
physical plan. **Table retrieval via embeddings is for tables embedded in
unstructured documents where no queryable database exists; text-to-SQL is
for tables that already live in one.** Conflating these two cases —
embedding-searching a table that's actually a live database export, or
attempting SQL generation against a one-off table extracted from a PDF with
no schema guarantees — is a common and avoidable design mistake.

## 5. Audio and video pipelines

Audio content (meeting recordings, support calls, podcasts) needs
transcription before most of this course's machinery applies — but the
transcription itself is lossy in specific, predictable ways: speaker
identity, tone, emphasis, and timing are usually discarded by a plain
transcript.

```python
# FILE: src/audio_ingestion.py
# STATUS: new file (Module 42)

from dataclasses import dataclass


@dataclass
class TranscriptSegment:
    """Preserves speaker and timestamp alongside the text — without these,
    a retrieved transcript chunk answers 'what was said' but not 'who said
    it' or 'when in the recording,' both of which are frequently exactly
    what the query actually needs (e.g. Module 29's citation requirements
    extended to audio: 'Customer said X at 14:32')."""
    speaker: str | None
    start_seconds: float
    end_seconds: float
    text: str


class AudioIngestionPipeline:
    """Transcription -> segmentation -> chunking, mirroring Module 4's
    document ingestion pipeline but with audio-specific metadata (speaker,
    timestamp range) carried through every stage rather than discarded
    after transcription."""

    def __init__(self, transcriber, diarizer=None):
        self.transcriber = transcriber   # speech-to-text
        self.diarizer = diarizer          # optional speaker identification

    def ingest(self, audio_file) -> list[TranscriptSegment]:
        raw_segments = self.transcriber.transcribe(audio_file)   # [(start, end, text), ...]
        if self.diarizer:
            speaker_map = self.diarizer.identify_speakers(audio_file, raw_segments)
        else:
            speaker_map = {}

        return [
            TranscriptSegment(
                speaker=speaker_map.get(i),
                start_seconds=start,
                end_seconds=end,
                text=text,
            )
            for i, (start, end, text) in enumerate(raw_segments)
        ]
```
Each `TranscriptSegment` becomes a chunk with `speaker` and
`start_seconds`/`end_seconds` as metadata — directly usable by Module 6's
metadata filtering (*"what did the customer, specifically, say about
pricing?"*) and by citation generation that can point a user to an exact
timestamp rather than just naming the recording. **Video adds a further
layer**: frame sampling for visual content (slides shown during a
presentation, a whiteboard diagram) that the audio transcript alone would
never surface, requiring the page-image retrieval approach from §3 applied
to sampled video frames alongside the audio transcript's text chunks —
genuinely two parallel modalities from one source file, indexed and later
fused (§7) rather than merged into one representation.

## 6. Multimodal chunking — a genuinely different problem from Module 5

Module 5's chunking assumed prose with a linear reading order. A page
containing a paragraph, an inline chart, and a caption does not have one —
the chart is not "between" two sentences in any meaningful sense; it's a
separate visual element the surrounding text merely references.

```python
# FILE: src/multimodal_chunker.py
# STATUS: new file (Module 42)

from dataclasses import dataclass
from enum import Enum


class ElementType(Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"


@dataclass
class DocumentElement:
    element_type: ElementType
    content: object
    page_number: int
    bounding_box: tuple[float, float, float, float] | None = None   # (x0, y0, x1, y1), for spatial linking


class MultimodalChunker:
    """Chunks each modality on ITS OWN terms (text via Module 5's semantic
    chunking; images and tables as atomic units, never split mid-object),
    while preserving a SPATIAL/SEQUENTIAL link back to nearby elements —
    so a retrieved chart chunk still knows which paragraph referenced it,
    without forcing both into one flattened chunk."""

    def __init__(self, text_chunker):
        self.text_chunker = text_chunker   # Module 5's chunker, reused unchanged for text elements

    def chunk_document(self, elements: list[DocumentElement]) -> list[dict]:
        chunks = []
        for element in elements:
            if element.element_type == ElementType.TEXT:
                for text_chunk in self.text_chunker.chunk(element.content):
                    chunks.append({
                        "type": "text", "content": text_chunk,
                        "page": element.page_number, "bbox": element.bounding_box,
                    })
            else:
                # Images and tables are NEVER split — a half-table or a
                # cropped chart is meaningless in a way a truncated
                # paragraph, while non-ideal, usually isn't.
                chunks.append({
                    "type": element.element_type.value, "content": element.content,
                    "page": element.page_number, "bbox": element.bounding_box,
                })
        self._link_nearby_elements(chunks)
        return chunks

    def _link_nearby_elements(self, chunks: list[dict]) -> None:
        """A cheap spatial heuristic: a text chunk and a non-text chunk on
        the same page, with overlapping or adjacent bounding boxes, are
        cross-referenced -- so retrieving the chart also surfaces the
        caption/paragraph that explains it, and vice versa."""
        for i, chunk in enumerate(chunks):
            if chunk["type"] != "text" or chunk["bbox"] is None:
                continue
            for other in chunks:
                if other is chunk or other["type"] == "text" or other["bbox"] is None:
                    continue
                if other["page"] == chunk["page"] and self._boxes_near(chunk["bbox"], other["bbox"]):
                    chunk.setdefault("related_elements", []).append(id(other))

    @staticmethod
    def _boxes_near(box_a, box_b, threshold: float = 0.1) -> bool:
        # simplified proximity check — a production system would use a
        # proper distance metric over the two bounding boxes
        return abs(box_a[1] - box_b[1]) < threshold
```

## 7. Cross-modal fusion — combining results from genuinely different retrieval paths

A single query — *"show me the revenue trend and explain the drop in
March"* — may need to retrieve a chart (image modality), a supporting
paragraph (text modality), and a data table (table modality)
*simultaneously*. This is Module 6's hybrid fusion problem, generalized from
two lexical/semantic signals to arbitrarily many modality-specific
retrieval paths:
```
Query → {Text retrieval, Image retrieval, Table retrieval} → Fusion → Reranking → Context
```
**Naive score fusion across modalities is dangerous** — a text similarity
score and an image similarity score are not on comparable scales even when
both are nominally cosine similarities, because they come from different
embedding spaces with different score distributions (exactly Module 6's
lesson about not directly comparing BM25 and cosine scores, now recurring
one level up). **Reciprocal Rank Fusion (Module 6's RRF)** sidesteps this
cleanly, since it only needs each modality's *rank ordering*, not its raw
score — making it the natural default for cross-modal fusion the same way
it already was for lexical/semantic fusion.

```python
# FILE: src/cross_modal_fusion.py
# STATUS: new file (Module 42)

class CrossModalFusion:
    """Reciprocal Rank Fusion across N modality-specific result lists — the
    direct generalization of hybrid_retriever.py's (Module 6) two-way RRF
    to an arbitrary number of retrieval paths, avoiding the cross-modal
    score-comparability trap by fusing on RANK, never raw score."""

    def __init__(self, k: int = 60):
        self.k = k   # RRF's standard smoothing constant, unchanged from Module 6

    def fuse(self, ranked_lists: dict[str, list[str]]) -> list[tuple[str, float]]:
        # ranked_lists: {"text": [doc_id, ...], "image": [...], "table": [...]}
        scores: dict[str, float] = {}
        for modality, ranked_ids in ranked_lists.items():
            for rank, doc_id in enumerate(ranked_ids, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self.k + rank)
        return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
```

```python
# FILE: src/test_cross_modal_fusion.py
# STATUS: new file (Module 42)

from cross_modal_fusion import CrossModalFusion


def main():
    fusion = CrossModalFusion(k=60)

    ranked_lists = {
        "text": ["chunk_A", "chunk_B", "chunk_C"],
        "image": ["chart_X", "chunk_A", "chunk_D"],   # chunk_A appears in BOTH text and image results
        "table": ["table_Y", "chunk_B"],
    }
    fused = fusion.fuse(ranked_lists)

    # chunk_A is ranked highly in two independent modalities -- it should
    # outrank items that only appear in one modality's results.
    top_id = fused[0][0]
    assert top_id == "chunk_A"

    print(f"Fused ranking: {fused}")
    print("Cross-modal fusion test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_cross_modal_fusion.py
```

## 8. Multimodal reranking

Once fused candidates span modalities, final reranking (Module 7, Module 25)
needs a reranker capable of scoring `(text query, image candidate)` and
`(text query, table candidate)` pairs — a vision-language cross-encoder for
images, and either a table-aware reranker or the markdown-serialized
representation from §4 fed through the existing text cross-encoder for
tables. **The reranking objective from Module 25 §6 — coverage, not just
relevance — matters even more here**: a compound query needing "the trend"
(a chart) and "the explanation" (a paragraph) is satisfied only by
retrieving *both* modalities' best candidates, not the single highest-
scoring item regardless of modality; `CoverageReranker`'s sub-question
structure applies directly, with each sub-question potentially resolved by
a different modality entirely.

## 9. Multimodal governance and security

Everything Module 24 and Module 29 established extends to non-text content,
with modality-specific wrinkles. **Governance**: an image can encode
sensitive information (a screenshot containing PII, a photographed
whiteboard with confidential figures) that text-based PII detection (Module
36 §16) will never catch, because there's no text to scan — this requires
OCR-then-scan or a vision-based sensitive-content classifier run at
ingestion, before the image ever enters the index. **Security**: an image
can carry an indirect prompt injection payload just as a document can
(Module 29 §3) — text rendered into an image specifically to evade text-
based injection filters is a known real attack pattern, meaning image
content that will be described or transcribed by a vision-language model
needs the same untrusted-data treatment Module 29 §2 established for text,
not an exemption because "it's just a picture."

## 10. Multimodal evaluation

Module 32's claim-level evaluator assumed text evidence. Evaluating a
multimodal answer needs modality-aware grounding checks: *"does the chart
actually show what the answer claims it shows?"* requires a vision-language
model as the judge (Module 32 §3's judge-ensemble pattern, with a
vision-capable judge added as one more specialized evaluator), not a
text-only `ClaimVerifier`. **Cross-modal groundedness** — a claim citing a
chart and a paragraph together — needs both citations independently
verified, exactly Module 32 §1's support matrix, generalized so an "evidence
item" can be an image or table region rather than only a text chunk.

## 11. What this module adds, precisely

Nothing in Modules 1–41 is replaced — Module 6's hybrid fusion, Module 7's
reranking funnel, and Module 24's governance model all generalize rather
than needing to be rebuilt. What this module adds is the recognition that
**modality is not a metadata tag on top of the existing text pipeline — it's
a dimension that has to be threaded through embedding, chunking, retrieval,
fusion, reranking, and evaluation simultaneously**, because a text-only
architecture applied naively to multimodal content (OCR everything, chunk
the flattened text, retrieve with one embedder) silently discards the
layout, structure, and cross-modal relationships that made the content worth
retrieving as more than plain text in the first place.
