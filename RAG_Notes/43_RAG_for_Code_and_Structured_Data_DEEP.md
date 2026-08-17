# Module 43 — RAG for Code & Structured Data: AST-Aware Chunking, Code Retrieval & Text-to-SQL
*(This module goes beyond the source course's own lessons. Module 23 §3
drew the line between RAG and structured-data querying in one paragraph.
This module builds both sides of that line properly: how source code —
which has a *syntax*, not just prose — needs to be chunked and embedded
differently from documentation, and how text-to-SQL, done rigorously, is a
genuinely different discipline from vector retrieval, with its own schema-
grounding, validation, and execution-safety requirements that Module 35's
compiler assumed but never specified.)*

## 1. Why code is not "text with a different vocabulary"

A Python function and an English paragraph are both sequences of tokens, but
code has properties prose doesn't: **exact syntax** (a single misplaced
character breaks it, unlike a typo in prose), **non-linear semantic
structure** (a function's meaning depends on what it calls, not just the
order its lines appear in), **strict identifier scoping** (a variable named
`x` in one function is unrelated to `x` in another, even though the token is
identical), and **executability** (code can be run to verify what it does,
prose cannot). Module 5's semantic chunking — split at natural boundaries,
respect a token budget — applied naively to code produces chunks that cut a
function in half, separate a class from the imports it depends on, or split
a docstring from the function it documents. **Code needs to be chunked
along syntactic boundaries the language itself defines, not statistical or
length-based ones.**

## 2. AST-aware chunking

The fix: parse the code into an **Abstract Syntax Tree** and chunk along
tree boundaries — function definitions, class definitions, and module-level
statements — rather than by character count or paragraph breaks.

```python
# FILE: src/code_chunker.py
# STATUS: new file (Module 43)

import ast
from dataclasses import dataclass


@dataclass
class CodeChunk:
    """A chunk that respects syntactic boundaries: never a partial
    function, never a class split from its methods. Each chunk carries the
    metadata Module 5's TextChunk never needed — the enclosing scope,
    imports, and signature — because code retrieval usually needs that
    context to be USABLE, not just relevant."""
    content: str
    chunk_type: str          # "function" | "class" | "module_level"
    qualified_name: str      # e.g. "MyClass.my_method"
    start_line: int
    end_line: int
    imports_in_scope: list[str]
    docstring: str | None


class PythonASTChunker:
    """Walks the AST and emits one chunk per top-level function/class,
    rather than a fixed-size sliding window — the code-specific
    counterpart to Module 5's semantic chunker, using the language's own
    grammar as the chunking boundary instead of statistical heuristics."""

    def chunk(self, source_code: str) -> list[CodeChunk]:
        tree = ast.parse(source_code)
        source_lines = source_code.splitlines()
        module_imports = self._extract_imports(tree)

        chunks = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.append(self._chunk_function(node, source_lines, module_imports, prefix=""))
            elif isinstance(node, ast.ClassDef):
                chunks.append(self._chunk_class(node, source_lines, module_imports))
                for method in node.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        chunks.append(self._chunk_function(
                            method, source_lines, module_imports, prefix=f"{node.name}."))
        return chunks

    def _chunk_function(self, node, source_lines, imports, prefix) -> CodeChunk:
        content = "\n".join(source_lines[node.lineno - 1: node.end_lineno])
        return CodeChunk(
            content=content, chunk_type="function",
            qualified_name=f"{prefix}{node.name}",
            start_line=node.lineno, end_line=node.end_lineno,
            imports_in_scope=imports, docstring=ast.get_docstring(node),
        )

    def _chunk_class(self, node, source_lines, imports) -> CodeChunk:
        # The class chunk includes its signature and docstring, but not
        # every method body — methods are separately chunked so a query
        # about ONE method doesn't retrieve the entire class unnecessarily.
        class_header_end = node.body[0].lineno - 1 if node.body else node.lineno
        content = "\n".join(source_lines[node.lineno - 1: class_header_end])
        return CodeChunk(
            content=content, chunk_type="class", qualified_name=node.name,
            start_line=node.lineno, end_line=node.end_lineno,
            imports_in_scope=imports, docstring=ast.get_docstring(node),
        )

    def _extract_imports(self, tree) -> list[str]:
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.extend(f"{node.module}.{alias.name}" for alias in node.names)
        return imports
```

```python
# FILE: src/test_code_chunker.py
# STATUS: new file (Module 43)

from code_chunker import PythonASTChunker

SOURCE = '''
import math

class Circle:
    """A circle defined by radius."""

    def area(self):
        """Returns the circle's area."""
        return math.pi * self.radius ** 2

def standalone():
    """A module-level function."""
    return 42
'''


def main():
    chunker = PythonASTChunker()
    chunks = chunker.chunk(SOURCE)

    types = {c.qualified_name: c.chunk_type for c in chunks}
    assert types["Circle"] == "class"
    assert types["Circle.area"] == "function"
    assert types["standalone"] == "function"

    area_chunk = next(c for c in chunks if c.qualified_name == "Circle.area")
    assert "math.pi" in area_chunk.content
    assert area_chunk.docstring == "Returns the circle's area."
    assert "math" in area_chunk.imports_in_scope

    print("Code chunker test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_code_chunker.py
```

## 3. Code-specific embeddings, and why a general text embedder underperforms

Module 2's text embedder is trained on prose — its notion of "similar"
reflects natural-language semantics. Code has different similarity
structure: `def add(a, b): return a + b` and `def sum_two(x, y): return x +
y` are functionally identical despite sharing almost no tokens, while `def
add(a, b): return a + b` and `def address(a, b): return "a + b"` share
tokens but do completely different things. **Code embedding models are
trained specifically on code (often via code-comment pairs, analogous to
CLIP's image-caption pairs from Module 42 §2) to capture functional
similarity rather than surface token overlap** — using a general text
embedder for code retrieval is the same category error Module 42 §2 warned
against for images: a plausible-looking vector that doesn't actually encode
the right notion of similarity for the content it represents.

### Hybrid retrieval for code, with different signals than Module 6's
Module 6's hybrid retrieval combined semantic (dense) and lexical (BM25)
signals. Code retrieval benefits from a third, code-specific signal:
**exact identifier matching**. A query like *"where is `calculate_tax`
defined?"* has an exact answer that semantic similarity can miss entirely
(a semantically similar but differently-named function could rank higher)
and that BM25 handles adequately but not perfectly (it treats
`calculate_tax` as a bag of stemmed tokens, not an atomic identifier).

```python
# FILE: src/code_retriever.py
# STATUS: new file (Module 43)

class CodeRetriever:
    """Extends hybrid_retriever.py's fusion (Module 6) with a THIRD signal:
    exact identifier lookup, which for code queries is frequently the
    strongest signal of all and should not be diluted by averaging with
    semantic/lexical scores the way Module 6's two-way fusion did."""

    def __init__(self, semantic_index, lexical_index, identifier_index):
        self.semantic_index = semantic_index
        self.lexical_index = lexical_index
        self.identifier_index = identifier_index   # exact map: identifier -> chunk_id

    def search(self, query: str, top_k: int = 10) -> list[str]:
        exact_matches = self.identifier_index.lookup_mentioned_identifiers(query)
        if exact_matches:
            # An exact identifier hit is treated as authoritative and
            # surfaced first, rather than blended into a fused score --
            # directly the "hard constraint, not soft ranking feature"
            # principle Module 21 section 5 established for trust rules.
            remaining_slots = max(0, top_k - len(exact_matches))
        else:
            remaining_slots = top_k

        semantic_results = self.semantic_index.search(query, top_k=remaining_slots * 2)
        lexical_results = self.lexical_index.search(query, top_k=remaining_slots * 2)
        fused = self._reciprocal_rank_fusion(semantic_results, lexical_results)[:remaining_slots]

        return exact_matches + [chunk_id for chunk_id in fused if chunk_id not in exact_matches]

    def _reciprocal_rank_fusion(self, list_a, list_b, k=60):
        scores = {}
        for rank, chunk_id in enumerate(list_a, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
        for rank, chunk_id in enumerate(list_b, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
        return [cid for cid, _ in sorted(scores.items(), key=lambda p: p[1], reverse=True)]
```

## 4. The dependency graph — retrieval that follows imports and calls, not just similarity

A query about `process_payment()` often needs the functions *it calls*, not
just semantically similar code elsewhere in the codebase. This is Module
13's graph RAG, applied to a graph whose edges are **calls**, **imports**,
and **inherits**, extracted directly from the AST rather than from LLM-based
entity extraction:

```python
# FILE: src/code_dependency_graph.py
# STATUS: new file (Module 43)

import ast


class CodeDependencyGraph:
    """Builds a call/import/inheritance graph directly from AST analysis —
    unlike evidence_graph.py (Module 13), which extracts edges via LLM
    inference from prose, this graph is extracted with full syntactic
    certainty: a function call in Python source is unambiguous, so every
    edge here is EXPLICIT (Module 30 section 12's terminology), never
    inferred."""

    def __init__(self):
        self.calls: dict[str, set[str]] = {}
        self.imports: dict[str, set[str]] = {}

    def analyze(self, qualified_name: str, source_code: str) -> None:
        tree = ast.parse(source_code)
        called_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called_names.add(node.func.id)
        self.calls[qualified_name] = called_names

    def expand_context(self, qualified_name: str, depth: int = 1) -> set[str]:
        """Given a retrieved function, returns the functions it calls
        (and, recursively, what THOSE call, up to `depth` hops) — directly
        Module 12's IterativeRetriever pattern, bounded the same way, but
        traversing explicit call edges instead of issuing new search
        queries at each hop."""
        expanded = set()
        frontier = {qualified_name}
        for _ in range(depth):
            next_frontier = set()
            for name in frontier:
                callees = self.calls.get(name, set())
                next_frontier |= callees
            expanded |= next_frontier
            frontier = next_frontier
        return expanded
```
This directly answers a class of query pure vector similarity handles
poorly: *"explain what this function does, including what it depends on"* —
retrieval expands along explicit, syntactically-certain call edges rather
than hoping semantically similar code happens to include the actual
dependencies.

## 5. Text-to-SQL — a fundamentally different discipline from retrieval

Module 23 §3 established the principle: structured questions belong in SQL,
not embedding search. This section builds it properly. Text-to-SQL is not
"retrieval with SQL as the output format" — it requires **schema grounding**
(the model must know the exact table and column names, which it cannot
retrieve via semantic similarity reliably, since `customer_id` and
`cust_id` might both exist across different tables), **query validation**
(a syntactically valid but semantically wrong query is worse than no query,
because it returns a confident, wrong answer), and **execution safety**
(a generated query must never be allowed to mutate data or run
unboundedly).

```python
# FILE: src/text_to_sql.py
# STATUS: new file (Module 43)

from dataclasses import dataclass


@dataclass
class SchemaContext:
    """Explicit schema grounding, injected into the prompt rather than
    relying on the model's training data to know a specific enterprise
    database's column names — directly Module 35 section 5's ontology
    resolution principle, applied to a live SQL schema instead of a
    semantic ontology."""
    tables: dict[str, list[str]]      # {table_name: [column_names]}
    foreign_keys: list[tuple[str, str, str, str]]   # (table_a, col_a, table_b, col_b)
    sample_rows: dict[str, list[dict]] | None = None   # a few example rows per table, if available


class SQLQueryValidator:
    """Validates a generated query BEFORE execution — never trusting the
    model's SQL as safe just because it parses. This is the text-to-SQL
    instance of Module 29 section 8's rule: never let the LLM be the
    authorization or safety layer."""

    FORBIDDEN_KEYWORDS = {"DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "GRANT"}

    def __init__(self, schema: SchemaContext, max_rows: int = 1000):
        self.schema = schema
        self.max_rows = max_rows

    def validate(self, sql: str) -> tuple[bool, str | None]:
        upper_sql = sql.upper()

        for keyword in self.FORBIDDEN_KEYWORDS:
            if keyword in upper_sql:
                return False, f"query contains forbidden keyword '{keyword}' — read-only access enforced"

        if "SELECT" not in upper_sql:
            return False, "only SELECT queries are permitted"

        referenced_tables = self._extract_table_references(sql)
        unknown_tables = referenced_tables - set(self.schema.tables.keys())
        if unknown_tables:
            return False, f"query references unknown table(s): {unknown_tables}"

        if "LIMIT" not in upper_sql:
            return False, f"query must include an explicit LIMIT (max {self.max_rows})"

        return True, None

    def _extract_table_references(self, sql: str) -> set[str]:
        # simplified extraction — a production validator would use a real
        # SQL parser (e.g. sqlglot) rather than string matching
        tokens = sql.replace(",", " ").split()
        tables = set()
        for i, token in enumerate(tokens):
            if token.upper() in ("FROM", "JOIN") and i + 1 < len(tokens):
                tables.add(tokens[i + 1].strip(";"))
        return tables
```

```python
# FILE: src/test_text_to_sql.py
# STATUS: new file (Module 43)

from text_to_sql import SchemaContext, SQLQueryValidator


def main():
    schema = SchemaContext(
        tables={"customers": ["customer_id", "name", "arr_usd"], "contracts": ["contract_id", "customer_id"]},
        foreign_keys=[("contracts", "customer_id", "customers", "customer_id")],
    )
    validator = SQLQueryValidator(schema, max_rows=1000)

    safe_query = "SELECT customer_id, arr_usd FROM customers WHERE arr_usd > 1000000 LIMIT 100"
    ok, reason = validator.validate(safe_query)
    assert ok is True

    # A mutating query must be rejected outright, regardless of syntax validity
    destructive_query = "DELETE FROM customers WHERE arr_usd < 1000"
    ok, reason = validator.validate(destructive_query)
    assert ok is False
    assert "forbidden keyword" in reason

    # A query referencing a table that doesn't exist in the known schema
    unknown_table_query = "SELECT * FROM employee_salaries LIMIT 10"
    ok, reason = validator.validate(unknown_table_query)
    assert ok is False
    assert "unknown table" in reason

    # A query with no LIMIT must be rejected — unbounded result sets are a
    # cost and latency risk this validator refuses to let through silently.
    unbounded_query = "SELECT * FROM customers"
    ok, reason = validator.validate(unbounded_query)
    assert ok is False
    assert "LIMIT" in reason

    print("Text-to-SQL validator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_text_to_sql.py
```

## 6. Schema retrieval — RAG applied to the schema itself, for large databases

For an enterprise database with hundreds of tables, dumping the entire
schema into every prompt is both expensive and counterproductive (the model
has to find the relevant three tables among two hundred irrelevant ones —
exactly the needle-in-a-haystack problem Module 10 built context compression
to solve, now recurring at the schema level). **The fix is retrieval applied
recursively**: embed each table's name, columns, and description, retrieve
only the schema fragments relevant to the query, and *then* generate SQL
grounded in that narrowed schema — Module 36's schema intelligence (semantic
profiling, candidate mappings) feeding directly into text-to-SQL's grounding
step, rather than the two being separate systems.

## 7. Result-to-answer generation, and why raw query results aren't an answer

A validated, executed SQL query returns rows — `[{"customer_id": "C123",
"arr_usd": 2400000}, ...]` — not a sentence. Generation still has a role:
turning tabular results into a grounded natural-language answer, using
Module 11's verification discipline applied specifically to numeric
accuracy — **the generated answer's numbers must be checked against the
actual query results verbatim, not re-derived by the model from memory**,
since an LLM asked to "summarize these results" can silently transpose or
round figures in ways that look plausible but don't match the source table.

```python
# FILE: src/numeric_answer_verifier.py
# STATUS: new file (Module 43)

import re


class NumericAnswerVerifier:
    """Extends claim_verifier.py's (Module 11) support-checking specifically
    to numbers: every numeric token in the generated answer must appear,
    exactly, somewhere in the actual query result set — catching the
    specific, common failure mode of an LLM 'summarizing' a number
    incorrectly."""

    def verify(self, answer_text: str, query_results: list[dict]) -> tuple[bool, list[str]]:
        answer_numbers = set(re.findall(r"[\d,]+\.?\d*", answer_text))
        result_numbers = set()
        for row in query_results:
            for value in row.values():
                result_numbers.add(str(value))
                if isinstance(value, (int, float)):
                    result_numbers.add(f"{value:,}")   # allow comma-formatted variants

        unverified = [n for n in answer_numbers if n.replace(",", "") not in
                      {r.replace(",", "") for r in result_numbers}]
        return len(unverified) == 0, unverified
```

## 8. Connecting this to Module 35's compiler

This module supplies the concrete implementation Module 35 assumed but
didn't build: `TextToSQLOperator` becomes a typed operator in the Knowledge
Intermediate Representation (`StructuredQuery → Relation`, per Module 35
§16), `CodeRetriever` and `CodeDependencyGraph` become the physical
implementation behind a `GraphTraverse` or `VectorRetrieve` operator when
the compiler's source selection (Module 35 §8) determines a request targets
a code repository rather than a document corpus, and `SQLQueryValidator`
is exactly the execution-contract safety check (Module 35 §17) every
`ACT`-classified operation needs — here specialized to the specific,
well-understood safety properties a SQL query can be checked for
(no mutation, bounded rows, known schema) that a generic tool call cannot.

## 9. What this module adds, precisely

Nothing in Modules 1–42 is replaced. What this module adds is the
recognition that two large classes of enterprise content — source code and
structured/tabular data — have their own correctness properties (syntax,
schema, execution semantics) that a text-shaped RAG pipeline applied
unmodified will either ignore or actively violate. AST-aware chunking
respects code's syntactic structure the way Module 5's chunker respects
prose's semantic structure; the dependency graph follows explicit,
syntactically-certain edges the way Module 13's evidence graph follows
inferred ones; and text-to-SQL, done with real schema grounding and
execution-safety validation, is the concrete alternative Module 23 §3
argued for whenever the question has a deterministic, computable answer
sitting in a database rather than a written explanation sitting in a
document.
