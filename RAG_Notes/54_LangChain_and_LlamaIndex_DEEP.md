# Module 54 — LangChain & LlamaIndex: Framework Integration
*(This module goes beyond the source course's own lessons and marks a
deliberate shift: every module before this one built raw Python to teach
the underlying architecture. This module maps that architecture onto the
two frameworks most production teams actually reach for, using their real
APIs and idioms — because knowing *why* hybrid retrieval, reranking, and
verification work doesn't automatically tell you how `EnsembleRetriever`
or `VectorStoreIndex` want you to wire them up, and the gap between the two
is where a lot of real engineering time goes.)*

## 1. What these frameworks actually are, and how they differ

**LangChain** is fundamentally a **composability framework** — its core
abstraction, `Runnable`, is a unit that takes an input and produces an
output, and its real contribution is **LCEL** (LangChain Expression
Language): the `|` pipe operator lets you compose Runnables into chains
declaratively, with automatic support for streaming, batching, and async
execution across the whole composed chain for free. **LlamaIndex** is
fundamentally a **data framework** — its center of gravity is ingestion,
indexing, and query engines, with historically stronger, more
opinionated support for advanced retrieval patterns (auto-merging
retrieval, recursive retrieval, RAPTOR-style hierarchical indexes) than
LangChain natively provides. **Neither replaces the other, and mature
production stacks often use both**: LlamaIndex for the ingestion/indexing
layer, LangChain (specifically LangGraph, §5) for agent orchestration on
top of it.

## 2. LCEL — mapping Module 10's context assembly onto real composition

```python
# FILE: src/langchain_rag_chain.py
# STATUS: new file (Module 54) — real LangChain code (as of the
# langchain-core / LCEL API surface), implementing this course's
# hybrid_retriever.py + context_assembler.py + generator (Modules 6, 10)

from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma


def build_hybrid_retriever(documents, bm25_weight: float = 0.4, vector_weight: float = 0.6):
    """Directly implements hybrid_retriever.py's Module 6 fusion — LangChain's
    EnsembleRetriever performs Reciprocal Rank Fusion (Module 6's RRF)
    across its constituent retrievers by default, so this is not a
    reimplementation, it's the framework's native support for the exact
    technique this course built from scratch."""
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = 20

    vectorstore = Chroma.from_documents(documents, OpenAIEmbeddings())
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[bm25_weight, vector_weight],
    )


def format_context(docs) -> str:
    # Directly context_assembler.py's (Module 10) packing step —
    # deliberately kept explicit here rather than hidden inside a
    # framework default, because packing strategy (order, dedup, budget)
    # is exactly the kind of decision this course argues should be
    # deliberate, not implicit.
    return "\n\n".join(f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs))


def build_rag_chain(retriever):
    prompt = ChatPromptTemplate.from_template(
        "Answer using ONLY the numbered context below. Cite sources as [n].\n\n"
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # THIS is LCEL: a declarative pipeline built with the | operator.
    # RunnablePassthrough carries the original question through unchanged
    # while retriever | format_context transforms it into packed context —
    # both feed the prompt template as a single dict.
    chain = (
        {"context": retriever | RunnableLambda(format_context), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
```
**What LCEL gives you for free that Module 10's raw implementation didn't**:
streaming (`chain.stream(query)` streams tokens through the whole composed
pipeline automatically), batching (`chain.batch([q1, q2, q3])` runs multiple
queries with automatic concurrency), and async (`chain.ainvoke(query)`) —
all without writing separate code paths, because every `Runnable` in the
chain implements all three interfaces uniformly. **What it costs**: the
declarative composition is genuinely harder to step through with a debugger
than the explicit, linear Python this course has been writing — a failure
inside a deeply nested LCEL chain produces a stack trace through the
framework's internals, not through your own function calls, which is
exactly the "abstraction leak" cost every framework-vs-raw-code decision
carries (§7).

## 3. Reranking — mapping Module 7/25 onto ContextualCompressionRetriever

```python
# FILE: src/langchain_reranking.py
# STATUS: new file (Module 54)

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder


def build_reranked_retriever(base_retriever, top_n: int = 5):
    """LangChain's own name for reranker.py's (Module 7) cross-encoder
    stage is 'compression' — the metaphor is that reranking COMPRESSES a
    large candidate set down to the best few, which is the same funnel
    principle Module 7 built, just named differently by the framework."""
    cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=top_n)

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,   # e.g. build_hybrid_retriever() from section 2
    )
```
**A concrete gotcha worth naming**: `ContextualCompressionRetriever`'s
default behavior reranks whatever candidate set the base retriever returns
— it does not, by itself, implement Module 25's coverage-and-redundancy-
aware objective. Achieving that requires writing a custom
`BaseDocumentCompressor` subclass that ports `coverage_reranker.py`'s logic
(Module 25 §6) into the framework's compressor interface — the framework
gives you the *pipeline slot*, not the *specific reranking objective* this
course argued for.

## 4. Verification as an LCEL branch

```python
# FILE: src/langchain_verification.py
# STATUS: new file (Module 54) — implements claim_verifier.py's (Module 11)
# support-checking as an LCEL branch, not a bolt-on afterthought

from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

_VERIFY_PROMPT = ChatPromptTemplate.from_template(
    "Context:\n{context}\n\nClaim: {answer}\n\n"
    "Does the context support this claim? Answer SUPPORTED, UNSUPPORTED, or CONTRADICTED."
)
_verifier_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def verify_step(inputs: dict) -> dict:
    verdict = (_VERIFY_PROMPT | _verifier_llm).invoke(
        {"context": inputs["context"], "answer": inputs["answer"]}
    ).content.strip()
    return {**inputs, "verification": verdict}


def build_verified_chain(rag_chain, retriever):
    """Wraps build_rag_chain()'s output (section 2) with a verification
    branch — RunnableBranch is LCEL's native conditional-routing construct,
    directly implementing evidence_decision_policy.py's (Module 39)
    ACCEPT/REJECT/UNCERTAIN branching inside the framework's own
    composition primitives rather than bypassing them with plain Python
    if/else outside the chain."""

    def _run_and_verify(inputs: dict) -> dict:
        context_docs = retriever.invoke(inputs["question"])
        context = "\n\n".join(d.page_content for d in context_docs)
        answer = rag_chain.invoke(inputs["question"])
        return verify_step({"context": context, "answer": answer, "question": inputs["question"]})

    return RunnableLambda(_run_and_verify) | RunnableBranch(
        (lambda x: x["verification"] == "SUPPORTED", RunnableLambda(lambda x: x["answer"])),
        (lambda x: x["verification"] == "CONTRADICTED",
         RunnableLambda(lambda x: "I found conflicting evidence and cannot confirm this answer.")),
        RunnableLambda(lambda x: f"{x['answer']}\n\n(Note: this claim could not be fully verified.)"),
    )
```

## 5. LangGraph — the modern mapping for Module 28's agent loop

LangChain's original `AgentExecutor` is a fixed loop with limited control
over intermediate state — it does not map well onto Module 28's explicit
`AgentState` and `PolicyGateway`. **LangGraph**, LangChain's graph-based
agent orchestration layer, maps directly and far more precisely:

```python
# FILE: src/langgraph_agent.py
# STATUS: new file (Module 54) — real LangGraph code implementing
# agent_state.py and agent_loop.py (Module 28 sections 2 and 6)

from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, END


class AgentGraphState(TypedDict):
    """LangGraph's state is a typed dict, checkpointed automatically between
    nodes — this is a direct, framework-native analog of AgentState
    (Module 28 section 2) and the event-sourced projection pattern
    (Module 31 section 7), except LangGraph provides the checkpointing
    infrastructure natively instead of requiring EventSourcedAgent to be
    hand-built."""
    goal: str
    evidence: Annotated[list[str], operator.add]   # accumulates across nodes, like state.evidence
    tool_calls_made: int
    final_answer: str | None


def plan_node(state: AgentGraphState) -> dict:
    # Maps to planner.determine_next_action() (Module 28 section 6)
    return {"tool_calls_made": state["tool_calls_made"]}


def retrieve_node(state: AgentGraphState) -> dict:
    # Maps to the retrieval action inside AgentLoop._execute()
    new_evidence = [f"evidence for: {state['goal']}"]   # placeholder for a real retriever call
    return {"evidence": new_evidence, "tool_calls_made": state["tool_calls_made"] + 1}


def should_continue(state: AgentGraphState) -> str:
    # Directly AgentLoop._budget_exceeded() (Module 28 section 6) —
    # LangGraph calls this a "conditional edge," this course calls it a
    # budget check; same architectural role, different vocabulary.
    if state["tool_calls_made"] >= 3 or len(state["evidence"]) >= 2:
        return "finalize"
    return "retrieve"


def finalize_node(state: AgentGraphState) -> dict:
    return {"final_answer": f"Based on {len(state['evidence'])} pieces of evidence: ..."}


def build_agent_graph():
    graph = StateGraph(AgentGraphState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_conditional_edges("retrieve", should_continue, {"retrieve": "retrieve", "finalize": "finalize"})
    graph.add_edge("finalize", END)

    return graph.compile()
```
**Where PolicyGateway (Module 28 §10) fits**: LangGraph does not provide
an authorization gateway natively — every tool-calling node still needs
`policy_gateway.py`'s `evaluate()` call inserted explicitly before any
tool actually executes, exactly the same discipline this course built,
now inside a LangGraph node function rather than a hand-rolled loop.
**The framework gives you the state machine and checkpointing
infrastructure; it does not give you the safety boundary** — that remains
this course's responsibility to wire in, every time, regardless of which
orchestration framework sits underneath it.

## 6. LlamaIndex — ingestion, indexing, and advanced retrieval natively

```python
# FILE: src/llamaindex_pipeline.py
# STATUS: new file (Module 54) — real LlamaIndex code

from llama_index.core import VectorStoreIndex, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes


def build_auto_merging_index(raw_texts: list[str]):
    """LlamaIndex's AutoMergingRetriever is a NATIVE implementation of
    Module 5's parent-child (sentence-window) chunking strategy: chunks at
    multiple granularities are indexed together, and if enough of a
    parent's child chunks are retrieved, the retriever automatically
    'merges' them back into the larger parent chunk for generation --
    exactly Module 5's small-chunk-for-matching, large-chunk-for-context
    principle, implemented as a first-class framework feature rather than
    hand-built."""
    documents = [Document(text=t) for t in raw_texts]

    # Three granularities: large parent chunks, medium, and small leaf
    # chunks — directly Module 5's parent-child hierarchy, expressed as
    # chunk_sizes rather than an explicit parent/child class hierarchy.
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[2048, 512, 128])
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)

    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)   # ALL nodes (parents included), not just leaves

    index = VectorStoreIndex(leaf_nodes)   # only LEAF nodes get embedded and searched
    base_retriever = index.as_retriever(similarity_top_k=12)

    # This is the merging step: if enough leaf children of the same parent
    # are retrieved, they're replaced by the single parent chunk instead
    # of being returned as separate fragments.
    return AutoMergingRetriever(base_retriever, docstore, verbose=False)


def build_query_engine_with_reranking(retriever):
    """Maps directly to Module 7/25's reranking stage — LlamaIndex's
    SentenceTransformerRerank is functionally identical to LangChain's
    CrossEncoderReranker (section 3); both wrap the same underlying
    cross-encoder model class, just through each framework's own
    postprocessor/compressor abstraction."""
    reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=5)
    from llama_index.core.query_engine import RetrieverQueryEngine
    return RetrieverQueryEngine.from_args(retriever, node_postprocessors=[reranker])
```

## 7. When to use a framework vs. this course's raw architecture

Directly extending Module 45 §5's build-vs-buy framework to this specific
decision:

```python
# FILE: src/framework_decision.py
# STATUS: new file (Module 54)

from dataclasses import dataclass
from enum import Enum


class FrameworkRecommendation(Enum):
    USE_FRAMEWORK = "use_framework"
    USE_RAW = "use_raw_architecture"
    HYBRID = "hybrid"   # framework for standard stages, raw code for the differentiating logic


@dataclass
class FrameworkDecisionInputs:
    needs_standard_retrieval_patterns: bool     # hybrid search, reranking, auto-merging — well-served by frameworks
    needs_custom_verification_logic: bool         # Module 11/21-level conflict/trust reasoning — poorly served
    team_debugging_tolerance_for_abstraction: str  # "low" | "medium" | "high"
    velocity_matters_more_than_control: bool


class FrameworkDecisionEngine:
    """Mirrors architecture_decision.py's (Module 26) conservative
    philosophy: recommend the framework for genuinely standard, solved
    problems (hybrid retrieval, reranking, basic chunking strategies) and
    raw code for the DIFFERENTIATING logic this course spent 50+ modules
    building (trust scoring, conflict resolution, formal temporal
    reasoning, truth maintenance) -- because no framework has caught up
    to that level of architectural sophistication, and building it inside
    a framework's abstractions is usually harder than building it directly."""

    def recommend(self, inputs: FrameworkDecisionInputs) -> tuple[FrameworkRecommendation, str]:
        if inputs.needs_custom_verification_logic and not inputs.velocity_matters_more_than_control:
            return (FrameworkRecommendation.HYBRID,
                    "Use a framework for standard retrieval/chunking/reranking (sections 2-3, 6), "
                    "but implement conflict/trust/temporal reasoning (Modules 21, 37, 38) as raw code "
                    "wrapped in a custom Runnable/QueryEngine, not forced into the framework's own abstractions.")

        if inputs.team_debugging_tolerance_for_abstraction == "low":
            return (FrameworkRecommendation.USE_RAW,
                    "A team that needs to step through failures in a debugger will fight the framework's "
                    "own internals more than it benefits from its composability.")

        if inputs.needs_standard_retrieval_patterns and inputs.velocity_matters_more_than_control:
            return FrameworkRecommendation.USE_FRAMEWORK, "Standard patterns, velocity prioritized: use the framework as-is."

        return FrameworkRecommendation.HYBRID, "Default to hybrid — framework for the solved parts, raw code for the differentiator."
```

## 8. The honest cost of framework abstraction — three specific, named gotchas

**Version instability**: both frameworks have historically shipped
breaking changes across minor versions more aggressively than mature
infrastructure libraries typically do — pin versions explicitly and treat
upgrades as a tested change (Module 15's regression suite applies to a
framework version bump exactly as it applies to a prompt or model change).
**Debugging depth**: a failure inside a deeply composed LCEL chain or a
multi-node LangGraph produces a stack trace through framework internals,
not through your own logic — Module 16's tracing discipline (log every
stage's input/output explicitly) becomes *more* important with a
framework, not less, because the framework's own internals won't do that
for you by default. **Abstraction ceiling**: neither framework natively
implements this course's more sophisticated machinery — trust scoring
(Module 21), formal temporal reasoning (Module 37), truth maintenance
(Module 38), or a policy-gated agent loop (Module 28 §10) — meaning a
team building a genuinely sophisticated RAG system will, at some point,
write custom code that sits *outside* the framework's own abstractions and
calls into them, exactly what §7's `HYBRID` recommendation describes.

## 9. What this module adds, precisely

Nothing in Modules 1–53 is replaced — this module is a translation layer,
mapping architecture this course built from first principles onto the
actual APIs two dominant frameworks expose: LCEL for declarative
composition (§2), `ContextualCompressionRetriever`/`SentenceTransformerRerank`
for reranking (§3, §6), LangGraph for stateful agent orchestration (§5),
and LlamaIndex's `AutoMergingRetriever` as a native implementation of
Module 5's parent-child chunking (§6). The recurring finding worth
carrying forward: frameworks are genuinely strong at the *standard,
solved* parts of this architecture, and genuinely thin at the
*differentiating* parts — meaning the deep architectural knowledge this
course spent 53 modules building is not made obsolete by knowing these
frameworks; it's what tells you exactly where the framework's abstractions
stop being sufficient and your own code needs to take over.
