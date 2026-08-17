# Module 40 — Provenance as a Persistent Database: Lineage Storage, Graph Validation & Time-Scoped Queries
*(Source: P67, P68, P70 — the course's own `rag_lab/` practicals. Modules
24, 31, and 38 all described provenance graphs conceptually — `Answer →
Claim → Chunk → Document`, retraction propagation, dependency chains. None
of them addressed the unglamorous but essential engineering question: where
does this graph actually *live*? An in-memory Python dictionary disappears
the moment the process restarts. This module builds the persistent,
validated, time-queryable database that a production provenance graph
actually requires.)*

## 1. The problem with in-memory provenance

Every provenance structure this course has built so far — Module 13's
`EvidenceGraph`, Module 21's `ContradictionGraph`, Module 38's
`ProvenanceStore` — has lived in Python dictionaries, scoped to a single
process. This is fine for reasoning within one request, but it cannot answer
*"which document ultimately supported the answer we gave a customer three
months ago?"* once the process that computed that answer has long since
restarted. **Provenance that matters for compliance, audit, or long-term
trust has to be persisted, not just computed** — this is the same durability
requirement Module 24 §6's lifecycle events and Module 38's dependency index
both assumed a storage layer would provide, without ever building one.

## 2. The persistent schema — sources, documents, chunks, families, edges

```python
# FILE: db/provenance_schema.sql
# STATUS: new file (Module 40) — the persistent schema underneath
# ProvenanceStore, matching rag_lab/'s own db/provenance_schema.sql

"""
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    source_family_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS source_families (
    family_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS provenance_edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_node_id TEXT NOT NULL,
    target_node_id TEXT NOT NULL,
    relation TEXT NOT NULL,       -- e.g. "DERIVED_FROM", "CITES", "SUPPORTS"
    valid_from TEXT,              -- NULL = always valid from the start of time
    valid_to TEXT,                -- NULL = still valid (open interval, per Module 22)
    created_at TEXT NOT NULL
);
"""
```
This is not a new invention layered on top of the course's conventions — it
directly mirrors `documents/chunks` from Module 4, and adds exactly the
edges, families, and validity windows the provenance and belief-revision
machinery in Modules 24 and 38 assumed would exist somewhere.

## 3. The store — a thin, correct persistence layer

```python
# FILE: src/provenance_store.py
# STATUS: new file (Module 40) — matches rag_lab/'s own src/provenance_store.py

import sqlite3
from datetime import datetime, timezone


class ProvenanceStore:
    """The persistence layer underneath every higher-level provenance
    operation in this module. Deliberately thin — it does CRUD against
    SQLite and nothing else. All graph reasoning (ancestor traversal,
    dependency scoring, cycle detection) lives in separate classes that
    consume this store, exactly the separation of concerns Module 31 sec 7
    established between event log, state store, and memory store."""

    def __init__(self, db_path: str, schema_path: str):
        self.db_path = db_path
        self.schema_path = schema_path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with open(self.schema_path) as f:
            schema_sql = f.read()
        with self.connect() as connection:
            connection.executescript(schema_sql)

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def add_source(self, source_id: str, source_family_id: str | None = None) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO sources (source_id, source_family_id, created_at) VALUES (?, ?, ?)",
                (source_id, source_family_id, self.now()),
            )

    def add_edge(self, source_node_id: str, target_node_id: str, relation: str,
                 valid_from: str | None = None, valid_to: str | None = None) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO provenance_edges
                   (source_node_id, target_node_id, relation, valid_from, valid_to, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (source_node_id, target_node_id, relation, valid_from, valid_to, self.now()),
            )

    def get_source(self, source_id: str) -> dict | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM sources WHERE source_id = ?", (source_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_edges_from(self, node_id: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM provenance_edges WHERE source_node_id = ?", (node_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_edges_to(self, node_id: str) -> list[dict]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM provenance_edges WHERE target_node_id = ?", (node_id,)
            ).fetchall()
            return [dict(r) for r in rows]
```
**The central achievement here is unglamorous but load-bearing**: after
restarting the Python process entirely, the graph still exists — a property
none of Modules 13, 21, 24, or 38's in-memory structures had, and the
precondition for any of them being usable for post-hoc audit.

## 4. Ancestor traversal — where did this conclusion actually come from?

```python
# FILE: src/provenance_queries.py
# STATUS: new file (Module 40) — matches rag_lab/'s own src/provenance_queries.py

class ProvenanceQueries:
    """Graph reasoning over the persisted edges — deliberately separate from
    ProvenanceStore, so the reasoning logic can be tested independently of
    SQLite and reused against an in-memory graph during development."""

    def __init__(self, store: ProvenanceStore):
        self.store = store

    def direct_parents(self, node_id: str) -> set[str]:
        return {edge["source_node_id"] for edge in self.store.get_edges_to(node_id)}

    def ancestors(self, node_id: str) -> set[str]:
        """Iterative DFS (not recursive — avoids stack-depth issues on deep
        provenance chains) walking every parent, grandparent, and so on,
        back to the graph's original sources. This is the concrete
        implementation of 'trace an answer all the way back to origin' that
        Module 24 sec 8 described only as a diagram."""
        visited = set()
        stack = [node_id]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            for parent in self.direct_parents(current):
                if parent not in visited:
                    stack.append(parent)
        visited.discard(node_id)   # a node is not its own ancestor
        return visited

    def is_dependent(self, node_a: str, node_b: str) -> bool:
        """True if node_a and node_b share ANY common ancestor, or one is
        the ancestor of the other. This is the exact mechanism the
        correlated-evidence problem (Module 34 sec 5) needs: two claims
        derived from a shared upstream source are dependent, and must not
        be treated as independent corroboration."""
        ancestors_a = self.ancestors(node_a)
        ancestors_b = self.ancestors(node_b)
        if node_a in ancestors_b or node_b in ancestors_a:
            return True
        return bool(ancestors_a & ancestors_b)

    def same_family(self, source_a: str, source_b: str) -> bool:
        family_a = self.store.get_source(source_a)
        family_b = self.store.get_source(source_b)
        if not family_a or not family_b:
            return False
        fam_a, fam_b = family_a.get("source_family_id"), family_b.get("source_family_id")
        return fam_a is not None and fam_a == fam_b

    def dependency_score(self, node_a: str, node_b: str) -> float:
        """A DIRECT, database-backed implementation of the correlated-
        evidence discount Module 34's CorrelationAwareConfidence estimated
        heuristically via a single 'derived_from' pointer. Here it's
        computed from the ACTUAL graph structure: any shared ancestry
        collapses the pair's combined evidentiary weight to 0.25 instead
        of the full 1.0 two genuinely independent sources would carry."""
        return 0.25 if self.is_dependent(node_a, node_b) else 1.0
```

```python
# FILE: src/test_provenance_queries.py
# STATUS: new file (Module 40)

import os
import tempfile
from provenance_store import ProvenanceStore
from provenance_queries import ProvenanceQueries

SCHEMA = """
CREATE TABLE sources (source_id TEXT PRIMARY KEY, source_family_id TEXT, created_at TEXT);
CREATE TABLE provenance_edges (edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_node_id TEXT, target_node_id TEXT, relation TEXT,
    valid_from TEXT, valid_to TEXT, created_at TEXT);
"""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        schema_path = os.path.join(tmp, "schema.sql")
        with open(schema_path, "w") as f:
            f.write(SCHEMA)

        store = ProvenanceStore(db_path, schema_path)
        store.initialize()

        # A -> B -> D  and  A -> C -> D : D has two paths back to the SAME
        # ultimate source A, so D's two "parents" B and C are dependent.
        store.add_edge("A", "B", "DERIVED_FROM")
        store.add_edge("A", "C", "DERIVED_FROM")
        store.add_edge("B", "D", "DERIVED_FROM")
        store.add_edge("C", "D", "DERIVED_FROM")

        queries = ProvenanceQueries(store)

        ancestors_of_d = queries.ancestors("D")
        assert ancestors_of_d == {"A", "B", "C"}

        # B and C share ancestor A -- they are dependent, so their combined
        # evidentiary weight should be heavily discounted.
        assert queries.is_dependent("B", "C") is True
        assert queries.dependency_score("B", "C") == 0.25

        print("Provenance queries test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_provenance_queries.py
```

## 5. Graph validation — a persistent graph accumulates real, structural errors

An in-memory graph built fresh every request can't accumulate corruption —
it's discarded at the end of the request. A persistent graph, written to
over months by many ingestion runs, absolutely can: cycles, orphaned nodes,
duplicate lineage, and structurally invalid edges all become real
possibilities that need active detection, not just theoretical concerns.

### Cycle detection
A provenance edge means *"derived from"* — and a cycle (`A derived from B,
B derived from C, C derived from A`) is a logical impossibility: nothing can
be derived from itself, even transitively. **Cycles most commonly arise from
ingestion bugs** — a document accidentally re-processed as its own source,
or a merge operation (Module 30 §7) that creates a self-referential edge.

```python
# FILE: src/provenance_validator.py
# STATUS: new file (Module 40) — matches rag_lab/'s own
# src/provenance_validator.py

class ProvenanceValidator:
    """Runs structural integrity checks against the PERSISTED graph —
    checks that are meaningless for an in-memory, single-request graph but
    essential for one that accumulates edits over months of production use."""

    DEPENDENCY_RELATIONS = {"DERIVED_FROM", "CITES", "SUPPORTS"}

    def __init__(self, store: ProvenanceStore):
        self.store = store

    def _all_edges(self) -> list[dict]:
        with self.store.connect() as connection:
            rows = connection.execute("SELECT * FROM provenance_edges").fetchall()
            return [dict(r) for r in rows]

    def detect_cycles(self) -> list[dict]:
        """Classic DFS cycle detection using the 'active path' (gray-node)
        pattern: a node currently on the recursion stack that's revisited
        means a cycle; a node fully explored and off the stack is safe to
        revisit freely without re-triggering a false cycle report."""
        edges = self._all_edges()
        adjacency = {}
        for edge in edges:
            if edge["relation"] not in self.DEPENDENCY_RELATIONS:
                continue
            adjacency.setdefault(edge["source_node_id"], []).append(edge["target_node_id"])

        visited, active, cycles = set(), set(), []

        def visit(node, path):
            if node in active:
                if node in path:
                    index = path.index(node)
                    cycles.append(path[index:] + [node])
                return
            if node in visited:
                return
            visited.add(node)
            active.add(node)
            for target in adjacency.get(node, []):
                visit(target, path + [node])
            active.remove(node)   # backtrack: node is no longer on the active path

        all_nodes = set(adjacency.keys())
        for targets in adjacency.values():
            all_nodes.update(targets)
        for node in all_nodes:
            if node not in visited:
                visit(node, [])

        # de-duplicate cycles that were discovered from different starting points
        unique_cycles, seen = [], set()
        for cycle in cycles:
            normalized = tuple(sorted(set(cycle)))
            if normalized not in seen:
                seen.add(normalized)
                unique_cycles.append(cycle)

        return [{"issue_type": "CYCLE", "nodes": cycle} for cycle in unique_cycles]
```

### Orphan and duplicate-lineage detection
Beyond cycles, a validator checks: **orphan documents** (a document with no
`source_id` pointing to any known source — evidence with no traceable
origin at all, which should be treated as untrusted per Module 21's default
low-authority handling of unregistered sources), **orphan chunks** (a chunk
referencing a document that no longer exists — likely from an incomplete
delete, connecting to Module 24 §16's deletion-propagation problem), and
**duplicate lineage** (the same document registered under two different
`document_id`s, silently double-counting evidence — the ingestion-time
counterpart to Module 10's near-duplicate context filtering).

### Automatic repair, cautiously
```python
# FILE: src/provenance_validator.py (continued)

class ProvenanceRepair:
    """Automated repair is deliberately conservative: it removes edges
    proven structurally invalid (a self-loop; an edge pointing at a source
    that doesn't exist), never GUESSES a correct replacement. This mirrors
    Module 36 section 9's rule that inference must never be silently
    treated as fact -- a repair that INVENTS a plausible parent would
    violate exactly that principle."""

    def __init__(self, store: ProvenanceStore):
        self.store = store
        self.repairs_made: list[dict] = []

    def _record_repair(self, action: str, details: dict) -> None:
        self.repairs_made.append({"action": action, **details})

    def repair_self_loops(self) -> int:
        with self.store.connect() as connection:
            rows = connection.execute(
                "SELECT edge_id FROM provenance_edges WHERE source_node_id = target_node_id"
            ).fetchall()
            for row in rows:
                connection.execute("DELETE FROM provenance_edges WHERE edge_id = ?", (row["edge_id"],))
                self._record_repair("REMOVE_SELF_LOOP", {"edge_id": row["edge_id"]})
            return len(rows)
```

```python
# FILE: src/test_provenance_validator.py
# STATUS: new file (Module 40)

import os
import tempfile
from provenance_store import ProvenanceStore
from provenance_validator import ProvenanceValidator, ProvenanceRepair

SCHEMA = """
CREATE TABLE sources (source_id TEXT PRIMARY KEY, source_family_id TEXT, created_at TEXT);
CREATE TABLE provenance_edges (edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_node_id TEXT, target_node_id TEXT, relation TEXT,
    valid_from TEXT, valid_to TEXT, created_at TEXT);
"""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        schema_path = os.path.join(tmp, "schema.sql")
        with open(schema_path, "w") as f:
            f.write(SCHEMA)

        store = ProvenanceStore(db_path, schema_path)
        store.initialize()

        # A genuine cycle: A -> B -> C -> A
        store.add_edge("A", "B", "DERIVED_FROM")
        store.add_edge("B", "C", "DERIVED_FROM")
        store.add_edge("C", "A", "DERIVED_FROM")
        # A self-loop bug
        store.add_edge("D", "D", "DERIVED_FROM")

        validator = ProvenanceValidator(store)
        cycles = validator.detect_cycles()
        assert len(cycles) >= 1

        repair = ProvenanceRepair(store)
        removed_count = repair.repair_self_loops()
        assert removed_count == 1
        assert repair.repairs_made[0]["action"] == "REMOVE_SELF_LOOP"

        print(f"Detected {len(cycles)} cycle(s), repaired {removed_count} self-loop(s).")
        print("Provenance validator test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_provenance_validator.py
```

## 6. Time-scoped queries — reconstructing what the graph looked like in the past

This is where the persistent provenance graph connects directly back to
Module 22's `BitemporalStore` and Module 24 §15's `as_of_system_time`
reproducibility requirement — but at the *graph structure* level rather
than the document-version level.

```python
# FILE: src/temporal_graph.py
# STATUS: new file (Module 40) — matches rag_lab/'s own src/temporal_graph.py

from datetime import datetime


class TemporalGraph:
    """Every edge carries valid_from/valid_to, exactly like Module 22's
    VersionedDocument -- but here applied to RELATIONSHIPS rather than
    document content, so the graph's own STRUCTURE can be queried as of
    any point in time, not just which document version was active."""

    def __init__(self, store: ProvenanceStore):
        self.store = store

    def _parse_time(self, value) -> datetime | None:
        if value is None:
            return None
        return value if isinstance(value, datetime) else datetime.fromisoformat(value)

    def _edge_is_active(self, edge: dict, timestamp) -> bool:
        timestamp = self._parse_time(timestamp)
        valid_from = self._parse_time(edge["valid_from"])
        valid_to = self._parse_time(edge["valid_to"])
        if valid_from is not None and timestamp < valid_from:
            return False
        if valid_to is not None and timestamp > valid_to:
            return False
        return True

    def all_edges(self) -> list[dict]:
        with self.store.connect() as connection:
            rows = connection.execute("SELECT * FROM provenance_edges ORDER BY edge_id").fetchall()
            return [dict(r) for r in rows]

    def edges_at(self, timestamp) -> list[dict]:
        return [e for e in self.all_edges() if self._edge_is_active(e, timestamp)]

    def snapshot(self, timestamp) -> dict:
        """Reconstructs the ENTIRE graph structure as it existed at a given
        moment -- directly what an auditor needs to answer 'what evidence
        relationships did the system believe were valid on this date?',
        the graph-structure counterpart to Module 24's answer-provenance
        reconstruction."""
        edges = self.edges_at(timestamp)
        nodes = set()
        for edge in edges:
            nodes.add(edge["source_node_id"])
            nodes.add(edge["target_node_id"])
        return {
            "timestamp": self._parse_time(timestamp).isoformat(),
            "nodes": sorted(nodes),
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }
```

```python
# FILE: src/test_temporal_graph.py
# STATUS: new file (Module 40)

import os
import tempfile
from provenance_store import ProvenanceStore
from temporal_graph import TemporalGraph

SCHEMA = """
CREATE TABLE sources (source_id TEXT PRIMARY KEY, source_family_id TEXT, created_at TEXT);
CREATE TABLE provenance_edges (edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_node_id TEXT, target_node_id TEXT, relation TEXT,
    valid_from TEXT, valid_to TEXT, created_at TEXT);
"""


def main():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        schema_path = os.path.join(tmp, "schema.sql")
        with open(schema_path, "w") as f:
            f.write(SCHEMA)

        store = ProvenanceStore(db_path, schema_path)
        store.initialize()

        # An edge valid only during Q1 2025, and one that's always valid
        store.add_edge("A", "B", "DERIVED_FROM", valid_from="2025-01-01", valid_to="2025-03-31")
        store.add_edge("A", "C", "DERIVED_FROM", valid_from=None, valid_to=None)

        graph = TemporalGraph(store)

        during_q1 = graph.snapshot("2025-02-15")
        assert during_q1["edge_count"] == 2   # both edges active in February

        after_q1 = graph.snapshot("2025-06-01")
        assert after_q1["edge_count"] == 1   # A-B has expired; only the always-valid A-C remains

        print("Temporal graph test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_temporal_graph.py
```

## 7. Connecting this to the rest of the course

This module is the storage and query layer every prior provenance-adjacent
module implicitly assumed. **Module 24's `AnswerProvenance.to_evidence_graph()`**
should write into `ProvenanceStore` rather than returning a transient
dictionary — making an answer's citation trail durably queryable months
later. **Module 38's `ProvenanceStore` class** (same name, different scope
— that module's version tracked in-memory support paths for a single
truth-maintenance session) can be layered on top of *this* module's
persistent store: support-path invalidation still happens in memory for
speed, but the underlying edges it operates on are durably backed, so a
process restart doesn't lose the dependency structure truth maintenance
needs. **Module 34's `CorrelationAwareConfidence`** should call
`ProvenanceQueries.dependency_score()` directly instead of relying on a
single `derived_from` field — the database-backed version detects
dependency through *any* shared ancestry, not just a direct one-hop copy
relationship. And **Module 29's incident response** (§15) gets its actual
implementation here: `TemporalGraph.snapshot(incident_time)` is the concrete
query that answers *"what evidence relationships did the system believe
were valid at the moment of the incident?"*

## 8. What this module adds, precisely

Nothing in Modules 1–39 is replaced. What this module adds is the
unglamorous infrastructure layer that makes every other module's provenance
claims actually durable and checkable: a real schema, a real store, ancestor
traversal and dependency scoring that work against persisted data rather
than a single request's in-memory graph, structural validation that catches
cycles and orphans a long-lived graph will eventually accumulate, and
time-scoped queries that let the *structure* of the evidence graph — not
just document content — be reconstructed as of any point in the past.
