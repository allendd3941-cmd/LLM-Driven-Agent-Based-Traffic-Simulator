"""Routing and metrics on a small synthetic network (no OSM data)."""

from __future__ import annotations

import dataclasses
import math

from llm_abm_simulator.config import DEFAULT_CONFIG
from llm_abm_simulator.domain.agent import VehicleAgent
from llm_abm_simulator.simulation import metrics
from llm_abm_simulator.spatial import routing
from llm_abm_simulator.spatial.road_network import build_synthetic_graph, _wrap


def _synthetic_network():
    cfg = dataclasses.replace(DEFAULT_CONFIG, synthetic_grid_size=5)
    return _wrap(build_synthetic_graph(cfg))


def test_find_path_connected():
    net = _synthetic_network()
    nodes = list(net.graph.nodes())
    path = routing.find_path(net, nodes[0], nodes[-1])
    assert len(path) >= 2
    assert path[0] == nodes[0] and path[-1] == nodes[-1]


def test_find_path_same_node():
    net = _synthetic_network()
    n = list(net.graph.nodes())[0]
    assert routing.find_path(net, n, n) == [n]


def test_find_path_unknown_node():
    net = _synthetic_network()
    n = list(net.graph.nodes())[0]
    assert routing.find_path(net, n, "does_not_exist") == []


def test_path_length_positive():
    net = _synthetic_network()
    nodes = list(net.graph.nodes())
    path = routing.find_path(net, nodes[0], nodes[-1])
    assert routing.path_length_m(net, path) > 0


def _path_cost(net, path, strategy, seed=0, avoid_circles=None):
    total = 0.0
    for a, b in zip(path, path[1:]):
        road = net.road_between(a, b)
        assert road is not None, f"邊不存在: {a}->{b}"
        total += routing._edge_cost(net, a, b, road, strategy, seed, avoid_circles)
    return total


def test_destination_tree_matches_find_path():
    """With randomness=0 a destination-tree path costs the same as the find_path result."""
    net = _synthetic_network()
    nodes = list(net.graph.nodes())
    strategy = {"time": 0.45, "distance": 0.25, "comfort": 0.20, "capacity": 0.10, "randomness": 0.0}
    dest = nodes[-1]
    origins = [nodes[0], nodes[1], nodes[2]]
    trees = routing.DestinationTrees(net, strategy, seed=42)
    paths = trees.paths_to(dest, origins)
    for o in origins:
        tp = paths[o]
        fp = routing.find_path(net, o, dest, strategy, seed=42)
        assert tp and tp[0] == o and tp[-1] == dest
        assert fp and fp[0] == o and fp[-1] == dest
        assert abs(_path_cost(net, tp, strategy) - _path_cost(net, fp, strategy)) < 1e-6


def test_destination_tree_matches_find_path_with_avoid_circles():
    """With the same avoid circles, a destination-tree path still costs the same as the find_path result."""
    net = _synthetic_network()
    nodes = list(net.graph.nodes())
    strategy = {"time": 0.45, "distance": 0.25, "comfort": 0.20, "capacity": 0.10, "randomness": 0.0}
    o, dest = nodes[0], nodes[-1]
    mid = nodes[len(nodes) // 2]
    mx, my = net.node_xy(mid)
    circles = [(mx, my, 1.0)]  # entering the middle node is penalized
    tp = routing.DestinationTrees(net, strategy, seed=42, avoid_circles=circles).paths_to(dest, [o])[o]
    fp = routing.find_path(net, o, dest, strategy, seed=42, avoid_circles=circles)
    assert tp and tp[0] == o and tp[-1] == dest
    assert fp and fp[0] == o and fp[-1] == dest
    assert abs(_path_cost(net, tp, strategy, avoid_circles=circles)
               - _path_cost(net, fp, strategy, avoid_circles=circles)) < 1e-6


def test_destination_tree_edge_cases():
    net = _synthetic_network()
    nodes = list(net.graph.nodes())
    trees = routing.DestinationTrees(net, {"randomness": 0.0}, seed=0)
    assert trees.paths_to(nodes[0], [nodes[0]])[nodes[0]] == [nodes[0]]  # origin equals destination
    assert trees.paths_to("nope", [nodes[0]])[nodes[0]] == []  # destination not in the graph
    assert trees.paths_to(nodes[0], ["nope"])["nope"] == []  # origin not in the graph


def test_overall_environment_counts():
    net = _synthetic_network()
    roads = net.all_roads()
    # Flow at or above capacity gives congestion_proxy = 1, which always counts as crowded.
    roads[0].update_flow(math.ceil(roads[0].capacity), 10.0, 2.0)
    env = metrics.overall_environment(roads, DEFAULT_CONFIG, agent_count=3)
    assert env["active_road_count"] >= 1
    assert env["crowded_road_count"] >= 1
    assert env["average_congestion_proxy"] > 0


def test_distributions():
    a1 = VehicleAgent.from_config("v1", DEFAULT_CONFIG)
    a1.action_mode = "fast"
    a2 = VehicleAgent.from_config("v2", DEFAULT_CONFIG)
    a2.action_mode = "fast"
    mode, status = metrics.distributions([a1, a2])
    assert mode["fast"] == 2
    assert sum(status.values()) == 2
