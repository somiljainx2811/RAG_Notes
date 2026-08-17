# Module 58 — Observability Tooling: LangSmith, Langfuse, Arize Phoenix & Prometheus/Grafana
*(This module goes beyond the source course's own lessons. Module 16 built
`trace.py` from scratch — record every stage's input/output, timing, and
scores. Real production teams rarely hand-roll this; they reach for a
dedicated LLM observability platform. This module maps Module 16's
concepts onto the actual tools, and — as important — draws the line
between LLM-specific tracing platforms and traditional infrastructure
monitoring, because conflating the two leaves genuine gaps in either
direction.)*

## 1. Two different observability problems, requiring two different tools

Module 19/20 built infrastructure-level observability (latency, error
rate, resource utilization) and Module 16 built LLM-pipeline-level tracing
(which retrieval strategy ran, what the reranker scored, what the verifier
concluded) as if they were one concern. **In production tooling, they are
answered by two different categories of platform**: traditional
infrastructure monitoring (Prometheus/Grafana) excels at time-series
metrics, alerting, and SLO dashboards (Module 20's exact vocabulary), but
has no native concept of a "trace through a RAG pipeline" — it doesn't
know what a chunk, a rerank score, or a groundedness verdict is. **LLM
observability platforms** (LangSmith, Langfuse, Arize Phoenix) are built
specifically around Module 16's concept — a trace as a tree of spans, each
carrying LLM-specific data (prompts, retrieved documents, token counts,
scores) — but are generally weaker at classic infrastructure alerting.
**A mature production stack runs both**, not one instead of the other.

## 2. OpenTelemetry as the provider-agnostic foundation

Before committing to any single vendor's SDK, the safer foundation —
directly following Module 53 §3's prediction that observability tooling is
converging toward standardization — is **OpenTelemetry's GenAI semantic
conventions**: a vendor-neutral standard for what a span representing an
LLM call, a retrieval operation, or an embedding call should look like.
Instrumenting against this standard means the underlying backend
(LangSmith, Langfuse, a self-hosted Jaeger/Tempo instance) can be swapped
without re-instrumenting the application — directly Module 45 §5's
build-vs-buy principle applied to observability tooling itself: buy the
commodity data-collection layer (OpenTelemetry), keep the choice of
backend/analysis layer reversible.

```python
# FILE: src/otel_rag_instrumentation.py
# STATUS: new file (Module 58)

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

tracer = trace.get_tracer("rag-pipeline")


def traced_retrieval(retriever, query: str, tenant_id: str):
    """Instruments hybrid_retriever.py's (Module 6) search call as an
    OpenTelemetry span, following GenAI semantic convention attribute
    naming (gen_ai.* prefix) — this is trace.py's (Module 16) exact
    concept, expressed in the vendor-neutral wire format every major
    observability backend can ingest."""
    with tracer.start_as_current_span("retrieval") as span:
        span.set_attribute("gen_ai.operation.name", "retrieval")
        span.set_attribute("gen_ai.request.tenant_id", tenant_id)
        span.set_attribute("gen_ai.request.query", query)

        try:
            results = retriever.search(query, top_k=20)
            span.set_attribute("gen_ai.response.document_count", len(results))
            span.set_status(Status(StatusCode.OK))
            return results
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.record_exception(exc)
            raise


def traced_generation(llm, prompt: str, model_name: str):
    """Same pattern applied to generation — token counts and model
    identity are EXACTLY Module 45's cost model's raw inputs, now
    captured automatically at the point of the actual API call rather
    than estimated after the fact."""
    with tracer.start_as_current_span("generation") as span:
        span.set_attribute("gen_ai.request.model", model_name)

        response = llm.generate(prompt)

        span.set_attribute("gen_ai.usage.input_tokens", response.usage.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", response.usage.output_tokens)
        span.set_attribute("gen_ai.response.finish_reason", response.finish_reason)
        return response
```
**Every span attribute here maps directly onto a field this course already
defined**: `gen_ai.request.tenant_id` is Module 17's authorization context;
`gen_ai.usage.input_tokens`/`output_tokens` are Module 45's
`QueryCostEstimator` inputs, now measured rather than projected; the parent
trace these spans nest under is exactly Module 24's `AnswerProvenance` —
the same reproducibility tuple, expressed as OpenTelemetry spans instead of
a custom dataclass.

## 3. LangSmith — native integration with Module 54's framework choice

If Module 54's `HYBRID` recommendation led to building on LangChain/
LangGraph, LangSmith provides tracing with near-zero additional
instrumentation — every `Runnable` in an LCEL chain and every node in a
LangGraph state machine is traced automatically once a project is
configured, because the framework itself emits the trace data.

```python
# FILE: src/langsmith_config.py
# STATUS: new file (Module 58)

import os

# Setting these environment variables is sufficient to trace every LCEL
# chain and LangGraph invocation built in Module 54 -- no per-call
# instrumentation code required, unlike section 2's manual OpenTelemetry
# spans, which are necessary specifically for the RAW architecture
# (Modules 1-53) LangSmith has no visibility into on its own.
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "rag-production"
os.environ["LANGCHAIN_API_KEY"] = "..."   # pulled from a secrets manager, per Module 55 section 8 — never hardcoded
```
**What LangSmith gives beyond raw tracing**: a **dataset** feature that
directly implements Module 15's hidden evaluation set and Module 32 §5's
train/validation/test discipline — production traces can be curated into
a dataset, annotated, and re-run against a new prompt or model version as
an actual regression test, connecting live production observability
directly to the offline evaluation loop rather than treating them as
separate systems. **What it doesn't give**: visibility into this course's
Modules 21-41 machinery unless that logic is itself wrapped in traced
Runnables — LangSmith traces what LangChain/LangGraph executes, not
arbitrary Python called from outside that framework.

## 4. Langfuse — the open-source, self-hostable alternative

Langfuse provides a broadly similar tracing and dataset feature set to
LangSmith, with one architecturally significant difference: **it can be
self-hosted**, which matters directly for Module 24's governance model —
an organization with strict data-residency requirements (Module 46's
jurisdiction concerns, Module 29's classification-driven access control)
may be unable to send trace data — which frequently contains retrieved
document content and generated answers, i.e. exactly the sensitive content
Module 24 §8 requires classification for — to a third-party SaaS platform
at all. Self-hosting Langfuse keeps that trace data inside the same trust
boundary Module 56's infrastructure module already established for the
rest of the stack.

```python
# FILE: src/langfuse_instrumentation.py
# STATUS: new file (Module 58)

from langfuse import Langfuse

langfuse = Langfuse()   # reads credentials from environment, per Module 55 section 8


def traced_pipeline(query: str, tenant_id: str, retriever, reranker, llm):
    trace = langfuse.trace(name="rag-query", metadata={"tenant_id": tenant_id})

    retrieval_span = trace.span(name="retrieval", input={"query": query})
    documents = retriever.search(query, top_k=20)
    retrieval_span.end(output={"document_count": len(documents)})

    rerank_span = trace.span(name="rerank", input={"candidate_count": len(documents)})
    reranked = reranker.rerank(query, documents, top_k=5)
    rerank_span.end(output={"top_k": len(reranked)})

    generation = trace.generation(
        name="answer_generation", model="gpt-4o",
        input=query, metadata={"context_docs": len(reranked)},
    )
    answer = llm.generate(query, reranked)
    generation.end(output=answer, usage={
        "input": answer.usage.input_tokens, "output": answer.usage.output_tokens,
    })

    # Langfuse SCORES attach directly to a trace — this is claim_level_evaluator.py's
    # (Module 32) groundedness output, recorded against the SAME trace the
    # answer came from, closing the loop between generation and evaluation
    # in one system rather than two disconnected ones.
    trace.score(name="groundedness", value=0.94)

    return answer
```

## 5. Arize Phoenix — retrieval- and embedding-specific debugging

Phoenix's specific strength is visualization purpose-built for exactly the
failure modes Module 27's vector search internals and Module 6's hybrid
fusion produce: **embedding-space visualization** (projecting query and
document embeddings into 2D/3D to visually inspect whether a failed
retrieval was a genuine embedding-space miss — Module 27 §13's recall
monitoring, made visually inspectable rather than only a numeric metric)
and **retrieval relevance debugging** (comparing what was retrieved against
what a golden dataset says *should* have been retrieved, directly Module
15's Recall@K, rendered as an interactive comparison rather than a single
aggregate number). **This tool answers a narrower question than
LangSmith/Langfuse, and answers it better**: not "what happened across the
whole pipeline" but specifically "why did retrieval — Modules 3, 6, 27 —
return what it returned," which is exactly the debugging Module 16's
`trace.py` argued dense/sparse scores need to be logged separately for.

## 6. Prometheus and Grafana — the infrastructure layer these tools don't cover

None of the three LLM-specific platforms above natively answer "is the
Kubernetes pod running out of memory" or "what's the p99 latency across
all replicas over the last hour" — that remains Prometheus's job, exactly
as Module 19/20 already assumed, now with real configuration:

```yaml
# FILE: monitoring/prometheus-rules.yaml
# STATUS: new file (Module 58) — implements Module 20's SLOs as actual
# alerting rules, not written-down targets nobody enforces

groups:
  - name: rag-slos
    rules:
      - alert: RetrievalLatencyHigh
        expr: histogram_quantile(0.95, rag_retrieval_latency_seconds_bucket) > 0.5
        for: 5m
        labels: { severity: warning }
        annotations:
          summary: "Retrieval p95 latency exceeds 500ms — Module 26's critical-path budget"

      - alert: GroundednessRegression
        # This queries a metric the APPLICATION pushes (from Module 32's
        # ClaimLevelEvaluator running as a sampled production check), not
        # infrastructure data Prometheus collects on its own — the bridge
        # between LLM-specific quality signal and infra-native alerting.
        expr: avg_over_time(rag_groundedness_score[1h]) < 0.90
        for: 15m
        labels: { severity: critical }
        annotations:
          summary: "Groundedness dropped below Module 32's deployment gate threshold IN PRODUCTION"
```
```python
# FILE: src/prometheus_metrics_bridge.py
# STATUS: new file (Module 58)

from prometheus_client import Histogram, Gauge

retrieval_latency = Histogram("rag_retrieval_latency_seconds", "Retrieval latency")
groundedness_gauge = Gauge("rag_groundedness_score", "Sampled production groundedness")


def record_retrieval_latency(seconds: float) -> None:
    retrieval_latency.observe(seconds)


def record_groundedness(score: float) -> None:
    # Called from a SAMPLED subset of production traffic running
    # claim_level_evaluator.py (Module 32) — running full verification on
    # every request would defeat the cost discipline Module 45 built;
    # sampling gives Grafana/Prometheus a continuously-updated signal
    # without that cost.
    groundedness_gauge.set(score)
```
This is the concrete bridge Module 39's calibration monitoring and Module
20's reliability alerting both need: **LLM-quality signal (groundedness,
calibration, drift) pushed into the same metrics system that already
alerts on latency and error rate**, so a single Grafana dashboard — not
three separate tools with three separate login screens — is where an
on-call engineer actually looks during an incident.

## 7. Choosing among them — a decision, not a default

```python
# FILE: src/observability_stack_decision.py
# STATUS: new file (Module 58)

from dataclasses import dataclass
from enum import Enum


class ObservabilityChoice(Enum):
    LANGSMITH = "langsmith"
    LANGFUSE_SELF_HOSTED = "langfuse_self_hosted"
    ARIZE_PHOENIX = "arize_phoenix"
    OTEL_CUSTOM_BACKEND = "otel_custom_backend"


@dataclass
class ObservabilityInputs:
    built_on_langchain: bool
    strict_data_residency: bool         # Module 24/29 — trace data cannot leave the trust boundary
    primary_need_is_retrieval_debugging: bool


class ObservabilityStackDecisionEngine:
    def recommend(self, inputs: ObservabilityInputs) -> tuple[ObservabilityChoice, str]:
        if inputs.strict_data_residency:
            return (ObservabilityChoice.LANGFUSE_SELF_HOSTED,
                    "Trace data classification (Module 24) requires it stay inside the trust boundary — "
                    "self-hosted is the only option that satisfies this, regardless of framework choice.")

        if inputs.primary_need_is_retrieval_debugging:
            return (ObservabilityChoice.ARIZE_PHOENIX,
                    "Embedding-space and retrieval-relevance visualization is Phoenix's specific strength — "
                    "use it alongside, not instead of, whichever platform covers general tracing.")

        if inputs.built_on_langchain:
            return ObservabilityChoice.LANGSMITH, "Native, zero-instrumentation tracing for an LCEL/LangGraph stack."

        return (ObservabilityChoice.OTEL_CUSTOM_BACKEND,
                "No framework lock-in yet — instrument against OpenTelemetry's GenAI conventions "
                "and keep the backend choice reversible (Module 45 section 5).")
```

## 8. What this module adds, precisely

Nothing in Modules 1–57 is replaced. Module 16's `trace.py` and Module 20's
reliability monitoring described *what* to record; this module maps that
onto the actual tools production teams use to record it — OpenTelemetry's
vendor-neutral GenAI conventions as the safest foundation, LangSmith for
zero-friction tracing on top of Module 54's framework choice, Langfuse
specifically when Module 24's data-residency requirements rule out a
third-party SaaS platform, Arize Phoenix for the retrieval- and embedding-
specific debugging Modules 6 and 27 need, and Prometheus/Grafana as the
infrastructure layer none of the LLM-specific tools cover — with sampled
quality signal (groundedness, calibration) bridged into the same alerting
system that already watches latency and error rate, so an incident has one
dashboard, not three.
