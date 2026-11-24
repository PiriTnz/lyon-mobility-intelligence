"""Verified route membership graph, without inferred passenger-routing edges."""
from functools import lru_cache
from typing import Annotated, Literal

import networkx as nx
from pydantic import Field

from assistant import StrictModel
from data_catalog import tabular

MAX_NODES = 14_000
MAX_EDGES = 95_000
Node = Annotated[str, Field(pattern=r"^(?:stop|route|iris|admin|mode):[A-Za-z0-9:_-]{1,42}$")]


class GraphArgs(StrictModel):
    operation: Literal["overview", "degree", "compare", "traverse", "components", "communities"]
    nodes: list[Node] = Field(default_factory=list, max_length=8)
    depth: int = Field(default=1, ge=1, le=2)
    limit: int = Field(default=8, ge=1, le=20)
    membership: bool = False


@lru_cache(maxsize=1)
def transport_graph():
    graph = nx.Graph()
    modes = {"BUS": "bus", "TRA": "tram", "MET": "metro", "FUN": "funicular"}
    lookup = {}
    for dataset in ("bus", "tram", "rail"):
        for code, family in tabular(dataset)[["code_ligne", "famille_transport"]].dropna().itertuples(index=False):
            if family in modes:
                lookup.setdefault(code.strip().upper(), set()).add(modes[family])
    for code, families in sorted(lookup.items()):
        if len(families) == 1:
            mode = next(iter(families))
            route = f"route:{code}"
            graph.add_node(route, kind="route")
            graph.add_node(f"mode:{mode}", kind="mode")
            graph.add_edge(route, f"mode:{mode}", kind="classified_as")
    for iris, insee in tabular("iris")[["codeiris", "insee"]].dropna().itertuples(index=False):
        if not iris.startswith(insee):
            raise ValueError("Inconsistent IRIS membership")
        graph.add_node(f"iris:{iris}", kind="iris")
        graph.add_node(f"admin:{insee}", kind="admin")
        graph.add_edge(f"iris:{iris}", f"admin:{insee}", kind="belongs_to")
    stops = tabular("stops")
    if stops.id.isna().any() or not stops.id.is_unique:
        raise ValueError("Stop identities must be unique")
    for stop_id, iris, services in stops[["id", "iris_code", "desserte"]].itertuples(index=False):
        stop = f"stop:{stop_id}"
        graph.add_node(stop, kind="stop")
        if f"iris:{iris}" in graph:
            graph.add_edge(stop, f"iris:{iris}", kind="assigned_to")
        for code in sorted({part.partition(":")[0].strip().upper() for part in str(services).split(",")}):
            route = f"route:{code}"
            if route in graph:
                graph.add_edge(stop, route, kind="listed_service")
    if graph.number_of_nodes() > MAX_NODES or graph.number_of_edges() > MAX_EDGES:
        raise ValueError("Graph exceeds resource limits")
    return nx.freeze(graph)


@lru_cache(maxsize=2)
def view(membership=False):
    graph = transport_graph()
    if membership:
        return graph
    return graph.subgraph([node for node, attrs in graph.nodes(data=True) if attrs["kind"] in {"stop", "route"}])


def analyze_graph(_executor, spec):
    from analytical_tools import Evidence
    graph = view(spec.membership)
    if any(node not in graph for node in spec.nodes):
        raise ValueError("Unknown graph node in the requested view")
    op = spec.operation

    def metric(value, unit, calculation):
        return dict(value=value, unit=unit, calculation=calculation)

    if op == "overview":
        rows = [{"group": [], "metrics": [metric(len(graph), "nodes", "node_count"),
                 metric(graph.number_of_edges(), "edges", "edge_count"),
                 metric(nx.number_connected_components(graph), "components", "component_count")]}]
    elif op == "components":
        groups = sorted((sorted(nodes) for nodes in nx.connected_components(graph)), key=lambda nodes: (-len(nodes), nodes[0]))
        rows = [{"group": [nodes[0]], "metrics": [metric(len(nodes), "nodes", "component_size")]}
                for nodes in groups[:spec.limit]]
    elif op in {"degree", "compare"}:
        if op == "compare" and len(spec.nodes) < 2:
            raise ValueError("Specify at least two nodes")
        nodes = spec.nodes or sorted(graph, key=lambda node: (-graph.degree[node], node))[:spec.limit]
        rows = [{"group": [node], "metrics": [metric(graph.degree[node], "edges", "direct_degree"),
                 metric(graph.degree[node] / max(1, len(graph)-1), "ratio", "degree_centrality")]} for node in nodes]
    elif op == "traverse":
        if len(spec.nodes) != 1:
            raise ValueError("Specify one starting node")
        hops = nx.single_source_shortest_path_length(graph, spec.nodes[0], cutoff=spec.depth)
        rows = [{"group": [node], "metrics": [metric(distance, "edges", "membership_hops")]}
                for node, distance in sorted(hops.items(), key=lambda pair: (pair[1], pair[0]))[1:spec.limit + 1]]
        if not rows:
            rows = [{"group": [spec.nodes[0]], "metrics": [metric(0, "nodes", "reachable_neighbours")]}]
    else:
        if len(spec.nodes) != 1:
            raise ValueError("Community analysis requires one ego node")
        nodes = nx.single_source_shortest_path_length(graph, spec.nodes[0], cutoff=spec.depth)
        if not 3 <= len(nodes) <= 180:
            raise ValueError("Ego graph must contain 3 to 180 nodes")
        subgraph = graph.subgraph(sorted(nodes))
        communities = nx.community.greedy_modularity_communities(subgraph, cutoff=1, best_n=None)
        rows = [{"group": [min(group)], "metrics": [metric(len(group), "nodes", "ego_community_size")]}
                for group in communities[:spec.limit]]
    return Evidence("analyze_graph", spec.model_dump(),
                    ["processed/stops.geojson", "processed/bus.geojson", "processed/tram.geojson",
                     "processed/metro_funicular.geojson"] + (["processed/iris.geojson"] if spec.membership else []),
                    "Edges describe recorded associations. Hops, components and degree do not model trips, stops in sequence or travel times.", rows)
