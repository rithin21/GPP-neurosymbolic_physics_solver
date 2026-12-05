"""The chapter knowledge graph: laws, equations, constraints, quantities.

Loaded from ``data/kinematics_graph.json`` (strict ``{meta, nodes, edges}``
shape). The JSON file is the single source of truth for which equations
exist and what each constraint implies - Python code only reads it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from calcmate.config import KNOWLEDGE_GRAPH_PATH


class PhysicsKnowledgeGraph:
    def __init__(self, graph: nx.MultiDiGraph, meta: dict[str, str]):
        self.graph = graph
        self.meta = meta

    @classmethod
    def from_json(cls, path: Path | str) -> "PhysicsKnowledgeGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cls._validate_graph_data(data)
        graph = nx.MultiDiGraph()
        for node in data["nodes"]:
            node_id = node["id"]
            attrs = {key: value for key, value in node.items() if key != "id"}
            graph.add_node(node_id, **attrs)
        for edge in data["edges"]:
            graph.add_edge(edge["from"], edge["to"], type=edge["type"])
        return cls(graph, meta=data["meta"])

    @staticmethod
    def _validate_graph_data(data: dict[str, Any]) -> None:
        required_top_level = {"meta", "nodes", "edges"}
        missing = required_top_level - set(data)
        if missing:
            raise ValueError(f"Knowledge graph missing keys: {sorted(missing)}")
        for key in ("domain", "subject", "chapter"):
            if key not in data["meta"]:
                raise ValueError(f"Knowledge graph meta missing {key!r}")
        node_ids = set()
        for node in data["nodes"]:
            if "id" not in node or "type" not in node:
                raise ValueError(f"Invalid graph node: {node}")
            node_ids.add(node["id"])
        for edge in data["edges"]:
            if not {"from", "to", "type"}.issubset(edge):
                raise ValueError(f"Invalid graph edge: {edge}")
            if edge["from"] not in node_ids or edge["to"] not in node_ids:
                raise ValueError(f"Edge references unknown node: {edge}")

    # ---- Structural queries

    def node(self, node_id: str) -> dict[str, Any]:
        """Attributes of one node (a copy). Raises KeyError if it doesn't exist."""
        return dict(self.graph.nodes[node_id])

    def nodes_by_type(self, node_type: str) -> list[tuple[str, dict[str, Any]]]:
        """``[(node_id, attrs), ...]`` for every node of ``node_type``
        ("equation", "constraint", "law", "quantity")."""
        return [
            (node_id, attrs)
            for node_id, attrs in self.graph.nodes(data=True)
            if attrs.get("type") == node_type
        ]

    def outgoing(self, node_id: str, edge_type: str) -> list[str]:
        results: list[str] = []
        for _, target, attrs in self.graph.out_edges(node_id, data=True):
            if attrs.get("type") == edge_type:
                results.append(target)
        return results

    def incoming(self, node_id: str, edge_type: str) -> list[str]:
        results: list[str] = []
        for source, _, attrs in self.graph.in_edges(node_id, data=True):
            if attrs.get("type") == edge_type:
                results.append(source)
        return results

    def law_of_equation(self, equation_id: str) -> str:
        """The law node an equation expresses, or "law_unknown"."""
        laws = self.incoming(equation_id, "expressed_as") or self.outgoing(equation_id, "derives_from")
        return laws[0] if laws else "law_unknown"

    # ---- Student-facing names (used by narration and the unresolved diagnosis)

    def quantity_name(self, symbol: str) -> str:
        for _, attrs in self.nodes_by_type("quantity"):
            if attrs.get("symbol") == symbol:
                return attrs.get("name", symbol)
        return symbol

    def constraint_name(self, constraint_id: str) -> str:
        if constraint_id in META_RULE_NAMES:
            return META_RULE_NAMES[constraint_id]
        if constraint_id in self.graph.nodes:
            return self.graph.nodes[constraint_id].get("name", constraint_id)
        return constraint_id

    def equation_info(self, node_id: str) -> dict[str, Any]:
        attrs = self.node(node_id)
        laws = self.incoming(node_id, "expressed_as")
        return {
            "id": node_id,
            "name": attrs.get("name", node_id),
            "expression": attrs.get("expression", ""),
            "symbols": list(attrs.get("symbols", [])),
            "law": {"id": laws[0], "name": self.node(laws[0]).get("name", laws[0])} if laws else None,
        }


# The reasoner's meta-rules are not graph nodes, so they carry no "name".
META_RULE_NAMES = {
    "meta_free_fall_a_minus_g": "Free fall: acceleration is -9.8 m/s^2",
    "meta_from_rest_u_zero": "Starts from rest: initial velocity is 0",
}


def load_default_graph() -> PhysicsKnowledgeGraph:
    return PhysicsKnowledgeGraph.from_json(KNOWLEDGE_GRAPH_PATH)
