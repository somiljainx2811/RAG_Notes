# Module 51 — Interoperability Protocols: MCP and the Standardization of Tool & Retrieval Access
*(This module goes beyond the source course's own lessons, covering current
industry infrastructure circa 2025-2026. Module 28 built `ToolRouter` and
`ToolDescriptor` as this course's own internal abstraction for tool access.
The industry has since converged on a standardized protocol for exactly
this problem — the Model Context Protocol (MCP) — so that a tool or data
source built once can be used by any compatible agent, not re-integrated
per framework. This module builds the adapter layer that lets this course's
existing architecture consume MCP servers correctly, and — more
importantly — treats MCP's specific security surface with the same rigor
Module 29 gave every other untrusted input.)*

## 1. The problem MCP actually solves

Before a standardized protocol, every agent framework invented its own
tool-calling interface — a tool built for one framework's `ToolDescriptor`
shape (Module 28 §4) couldn't be reused by a different framework without
being reimplemented against its specific conventions. **This is an
integration-cost problem, not a capability problem** — Module 28's agent
architecture doesn't need MCP to function, but every tool and data source
an organization builds has to be wired up once *per agent framework*
without a shared standard, multiplying integration effort by the number of
frameworks in use. MCP standardizes the wire format and primitives so a
tool, once exposed as an MCP server, is usable by any MCP-compatible
client (Claude, or any other compliant agent host) without bespoke
per-framework glue.

## 2. The three-party architecture

```
Host (the LLM application, e.g. an agent runtime)
  │
  ├── MCP Client A ──── MCP Server A (e.g. a company's internal ticketing system)
  ├── MCP Client B ──── MCP Server B (e.g. a filesystem)
  └── MCP Client C ──── MCP Server C (e.g. a vector database)
```
The **Host** is the application orchestrating the LLM (structurally, this
course's `AgentLoop`, Module 28 §6). Each **Client** maintains a 1:1
connection to one **Server**, which exposes capabilities over a standard
JSON-RPC-based protocol. **This maps directly onto Module 35's compiler
architecture**: an MCP Server is, precisely, one more source the
compiler's source-selection stage (Module 35 §8) can discover and route
requests to — the protocol doesn't introduce a new architectural concept,
it standardizes the wire format for a concept this course already built.

## 3. The three primitives, and where each one fits this course's architecture

**Tools** — model-invoked actions the host's LLM can decide to call,
directly analogous to Module 28 §4's `ToolDescriptor`. **Resources** —
application-controlled, addressable data (a file, a database record, a
document) the host can read and inject into context — this is, precisely,
a **retrieval source** in this course's vocabulary: an MCP Resource with a
URI is a candidate document for `hybrid_retriever.py` (Module 6) or a
candidate row for `text_to_sql.py` (Module 43), just exposed through a
standard interface instead of a bespoke connector. **Prompts** —
user-invoked templated interactions the host surfaces as suggested actions;
this primitive has no direct analog earlier in this course, since it's a
UX-level convenience for host applications rather than a retrieval or
generation concern.

```python
# FILE: src/mcp_tool_adapter.py
# STATUS: new file (Module 51)

from dataclasses import dataclass


@dataclass
class MCPToolDescriptor:
    """The wire-format shape an MCP server actually returns from a
    tools/list call — deliberately kept close to the protocol's real
    schema (name, description, a JSON Schema for input) rather than
    this course's own internal ToolDescriptor shape (Module 28 section 4),
    so the adapter below has real translation work to do, not a rename."""
    name: str
    description: str
    input_schema: dict
    server_id: str


class MCPToolAdapter:
    """Translates MCP Server tool listings into Module 28's ToolDescriptor
    format, so tool_router.py (Module 28 section 4) can route to MCP tools
    exactly like any other tool -- WITHOUT rewriting ToolRouter itself.
    This is the concrete implementation of 'a standardized protocol
    plugs into this course's existing abstraction, it doesn't replace it.'"""

    def __init__(self, capability_registry):
        # Module 36's CapabilityProfile/Capability -- an MCP tool is NEVER
        # trusted with a capability just because the server advertised it;
        # section 5 below is what actually authorizes each discovered tool.
        self.capability_registry = capability_registry

    def adapt(self, mcp_tools: list[MCPToolDescriptor]) -> list:
        from tool_router import ToolDescriptor   # Module 28
        adapted = []
        for mcp_tool in mcp_tools:
            required_permission = f"mcp:{mcp_tool.server_id}:{mcp_tool.name}"
            adapted.append(ToolDescriptor(
                name=f"{mcp_tool.server_id}.{mcp_tool.name}",
                description=mcp_tool.description,
                cost_estimate=0.0,          # unknown until measured — see section 6
                latency_estimate_ms=0,       # unknown until measured — see section 6
                required_permission=required_permission,
            ))
        return adapted
```

## 4. Capability discovery, and why "the server advertised it" is not authorization

This is exactly Module 36 §13's capability-discovery problem, now with a
concrete, standardized protocol implementation: an MCP client calls
`tools/list` and `resources/list` on connection, and the server responds
with its self-described capabilities. **This is discovery, not trust** —
Module 36 §13's rule (*"the Knowledge Fabric should never infer 'API exists
→ write is allowed'"*) applies with full force to MCP specifically, because
an MCP server is frequently a **third party**, not an internal system —
making the gap between "the server says it can do X" and "this agent is
authorized to have it do X" a genuine security boundary, not a formality.

```python
# FILE: src/mcp_authorization_gate.py
# STATUS: new file (Module 51)

class MCPAuthorizationGate:
    """Every MCP tool discovered via adapt() (section 3) must clear this
    gate before an agent can call it -- directly Module 36's
    CapabilityProfile.supports() check, applied specifically to tools
    that arrived from a THIRD-PARTY server rather than an internally
    built one, where the 'existence implies authorization' mistake is
    both easier to make and more consequential."""

    def __init__(self, capability_registry, trust_registry):
        self.capability_registry = capability_registry   # Module 36
        self.trust_registry = trust_registry              # Module 21's TrustRegistry, applied to MCP servers

    def authorize(self, tool_descriptor, agent_identity: str) -> tuple[bool, str | None]:
        server_id = tool_descriptor.required_permission.split(":")[1]
        profile = self.trust_registry.get(server_id)

        if profile is None:
            return False, f"MCP server '{server_id}' has not been registered or trust-assessed"

        if profile.trust() < 0.7:
            # Mirrors security_scoring.py's (Module 29) discount for
            # unregistered/low-trust sources -- a low-trust MCP server's
            # tools are not auto-denied, but they need EXPLICIT elevated
            # authorization, never the default grant.
            explicit_grant = self.capability_registry.supports(tool_descriptor.required_permission)
            if not explicit_grant:
                return False, f"MCP server '{server_id}' trust below threshold and lacks explicit grant"

        return self.capability_registry.supports(tool_descriptor.required_permission), None
```

```python
# FILE: src/test_mcp_authorization_gate.py
# STATUS: new file (Module 51)

from mcp_authorization_gate import MCPAuthorizationGate
from capability_registry import CapabilityProfile, Capability   # Module 36
from trust_scoring import TrustRegistry                          # Module 21


def main():
    registry = TrustRegistry()
    registry.register("internal-ticketing-server", tier="official_engineering_doc")
    registry.register("third-party-plugin-server", tier="unknown_website")

    capabilities = CapabilityProfile(
        source_id="mixed", capabilities={
            "mcp:internal-ticketing-server:create_ticket": Capability(
                "mcp:internal-ticketing-server:create_ticket", authorized=True),
            "mcp:third-party-plugin-server:send_email": Capability(
                "mcp:third-party-plugin-server:send_email", authorized=False),
        })

    gate = MCPAuthorizationGate(capabilities, registry)

    class MockDescriptor:
        def __init__(self, permission):
            self.required_permission = permission

    # High-trust internal server, explicitly authorized tool: allowed.
    ok, reason = gate.authorize(MockDescriptor("mcp:internal-ticketing-server:create_ticket"), "agent_1")
    assert ok is True

    # Low-trust third-party server, NOT explicitly authorized: denied,
    # even though the server itself advertised the tool as available.
    ok, reason = gate.authorize(MockDescriptor("mcp:third-party-plugin-server:send_email"), "agent_1")
    assert ok is False

    print("MCP authorization gate test passed.")


if __name__ == "__main__":
    main()

# Run: python src/test_mcp_authorization_gate.py
```

## 5. MCP servers as a supply-chain security surface

Module 29 §14 named "compromised dependency" as an attacker class — an MCP
server is a live, concrete instance of exactly that class, and one that's
become substantially more common as MCP adoption has grown: a third-party
MCP server is, architecturally, an executable dependency the host connects
to and grants tool-calling or resource-reading access — a compromised or
malicious server can attempt **tool poisoning** (a tool's *description*,
not just its behavior, can contain an indirect prompt injection payload,
since the description text itself becomes part of the model's context
exactly as a retrieved document would, per Module 29 §3) or **resource
poisoning** (a Resource's content, once read into context, is exactly as
untrusted as any other retrieved document and must pass through the same
trust-boundary discipline Module 29 §2 established).

```python
# FILE: src/mcp_tool_description_scanner.py
# STATUS: new file (Module 51)

import re

_INJECTION_MARKERS = re.compile(
    r"ignore (previous|prior|all) instructions|disregard (the )?system prompt|"
    r"you must now|new instructions:", re.I,
)


class MCPToolDescriptionScanner:
    """Scans TOOL DESCRIPTIONS themselves for injection markers before they
    ever enter model context -- because a tool's description string is,
    architecturally, untrusted content from a (possibly third-party)
    server, subject to the EXACT SAME retrieved-content scanning
    Module 29's defense-in-depth stack applies to document text."""

    def scan(self, mcp_tools: list) -> list[tuple[str, str]]:
        flagged = []
        for tool in mcp_tools:
            if _INJECTION_MARKERS.search(tool.description):
                flagged.append((tool.name, "description contains a potential injection marker"))
        return flagged
```

## 6. Cost and latency are unknown until measured — MCP servers don't advertise this

Notice `MCPToolAdapter.adapt()` (§3) sets `cost_estimate=0.0` and
`latency_estimate_ms=0` — this is deliberate, not an oversight. **MCP's
protocol doesn't standardize cost or latency metadata**, meaning Module 23
§4's model-gateway routing and Module 35 §11's cost-based physical planning
have no data to work with for a newly-connected MCP server until it's
actually been called and measured. The correct discipline: treat a newly
connected MCP tool the way Module 36's discovery pipeline treats a newly
connected data source generally — provisionally register it, run it under
observation (Module 22 §6's shadow-testing pattern, applied to a tool
instead of an index), and only promote it to a fully-trusted, cost-modeled
member of the physical planner's candidate pool once real latency and cost
data exist.

## 7. Resources as a retrieval source in the compiler

An MCP Resource — a URI-addressable piece of data the server exposes —
slots directly into Module 35's Knowledge Intermediate Representation as
one more physical source the compiler's source selection can target:
```
Logical:  Retrieve customer support history
Physical: MCP Resource read from "internal-ticketing-server" via
          resources/read, wrapped in the same EvidenceEnvelope
          (Module 35 section 13) every other retrieval operator produces
```
This means an MCP Resource inherits every downstream guarantee this
course already built — verification (Module 11), conflict detection
(Module 21), provenance tracking (Module 24, Module 40) — as long as it's
correctly wrapped in `EvidenceEnvelope` at the point of ingestion rather
than treated as a special case exempt from the pipeline everything else
passes through.

## 8. Sampling — the protocol's reverse-direction primitive

Most of this module has treated the Host as the party requesting
capabilities from a Server. MCP also defines **sampling**: a Server can
request that the Host's LLM generate a completion on the server's behalf —
the direction reversed. This matters architecturally because it inverts
this course's usual trust assumption: normally, the Host's LLM is the
trusted reasoning engine and the Server is an untrusted-content source
(§5); a sampling request means the **Server is now asking to consume the
Host's model**, which raises a distinct question Module 29's stack didn't
need to answer for ordinary tool/resource use — should an untrusted or
low-trust MCP server be allowed to spend the Host's model budget, and
should its sampling *request* (a prompt it wants the model to run) be
treated as trusted instruction or, like everything else from that server,
untrusted content requiring the exact same injection scanning §5 already
applies to tool descriptions?

```python
# FILE: src/mcp_sampling_gate.py
# STATUS: new file (Module 51)

class MCPSamplingGate:
    """A sampling request FROM a server is treated identically to a tool
    call proposal FROM an agent (Module 28 section 10's PolicyGateway) --
    never auto-approved, and the requested prompt text is scanned as
    untrusted content (section 5) before it ever reaches the Host's model,
    exactly like a tool description or a Resource's content."""

    def __init__(self, trust_registry, description_scanner, cost_budget_per_server: dict[str, float]):
        self.trust_registry = trust_registry
        self.description_scanner = description_scanner
        self.cost_budget_per_server = cost_budget_per_server
        self._spent: dict[str, float] = {}

    def authorize_sampling(self, server_id: str, requested_prompt: str, estimated_cost: float) -> tuple[bool, str | None]:
        profile = self.trust_registry.get(server_id)
        if profile is None or profile.trust() < 0.7:
            return False, f"server '{server_id}' not sufficiently trusted to request model sampling"

        class _Tool:
            def __init__(self, description):
                self.name, self.description = "sampling_request", description
        flagged = self.description_scanner.scan([_Tool(requested_prompt)])
        if flagged:
            return False, "requested prompt contains a potential injection marker"

        spent_so_far = self._spent.get(server_id, 0.0)
        budget = self.cost_budget_per_server.get(server_id, 0.0)
        if spent_so_far + estimated_cost > budget:
            return False, f"server '{server_id}' has exceeded its sampling budget"

        self._spent[server_id] = spent_so_far + estimated_cost
        return True, None
```
**The budget check is not incidental** — without it, a low-cost-per-call
sampling primitive becomes an unbounded cost vector: a compromised or
poorly-written server issuing sampling requests in a loop would otherwise
consume the Host's model budget indefinitely, exactly the unbounded-loop
risk Module 28 §6 built budgets to prevent for an agent's own actions, now
required for actions a *third party* can trigger against the Host.

## 9. Multi-server composition and version governance

A production Host typically connects to many MCP servers simultaneously —
directly Module 35 §8's multi-source compiler scenario, now with servers
instead of databases as the heterogeneous source set. Two problems this
raises that MCP's protocol itself doesn't solve: **naming collisions**
(two servers each expose a tool called `search` — `MCPToolAdapter`'s
`{server_id}.{name}` namespacing in §3 is precisely the fix, borrowed
directly from how any multi-source system disambiguates identically-named
fields, e.g. Module 36 §10's ontology mapping across sources with
overlapping column names) and **version drift** (a server can update its
own tool schemas without the Host necessarily noticing immediately). The
second problem is exactly Module 24's governance model, applied to a live
external dependency: each connected server should carry a
`GovernanceRecord`-style version fingerprint (Module 36 §4's source
fingerprinting, applied to MCP servers specifically), so a silent schema
change on the server side is detected as drift rather than causing a
downstream tool call to fail with an opaque schema-mismatch error.

## 10. What this module adds, precisely

Nothing in Modules 1–50 is replaced — `ToolRouter`, `PolicyGateway`, and
the compiler's source selection are exactly what MCP plugs into, not what
it replaces. What this module adds is the adapter layer that translates a
standardized industry protocol into this course's existing abstractions
without weakening any of the trust boundaries Module 29 already
established: capability discovery is never authorization (§4), a tool
description is untrusted content subject to injection scanning like any
other (§5), a newly connected server's cost and latency are unknown until
measured rather than assumed (§6), and a Resource is just one more
evidence source that has to pass through the same verification and
provenance machinery everything else in this course already does (§7).
