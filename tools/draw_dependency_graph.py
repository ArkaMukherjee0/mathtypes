import json
import sys
import os
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


def load_registry(path="mathtypes.json"):
    with open(path) as f:
        return json.load(f)


def load_annotation(path):
    with open(path) as f:
        return json.load(f)


def build_type_graph(registry):
    """Build the type-level dependency DAG from the registry."""
    G = nx.DiGraph()
    types = registry["types"]
    categories = registry.get("categories", {})

    for type_id, typedef in types.items():
        if type_id == "informal_step":
            continue  # skip meta escape type in visualization
        cat = typedef.get("category", "unknown")
        color = categories.get(cat, {}).get("color", "#CCCCCC")
        G.add_node(
            type_id,
            label=typedef["name"],
            category=cat,
            color=color,
        )

    # edges: depends_on means "can consume output of"
    # so edge direction is: dependency -> consumer
    # Read directly from each type's depends_on field (single source of truth)
    for type_id, typedef in types.items():
        if type_id == "informal_step":
            continue
        dependencies = typedef.get("depends_on", [])
        if dependencies == ["*"]:
            continue
        for dep in dependencies:
            if dep != "*" and dep in types and dep != "informal_step":
                G.add_edge(dep, type_id)

    return G


def build_problem_graph(annotation, registry):
    """Build the actual step-chain graph from an annotated problem."""
    G = nx.DiGraph()
    categories = registry.get("categories", {})
    types = registry.get("types", {})
    steps = annotation["solution_steps"]

    for step in steps:
        tid = step["type_id"]
        cat = types.get(tid, {}).get("category", "unknown")
        color = categories.get(cat, {}).get("color", "#CCCCCC")
        node_id = f"S{step['step_number']}"
        label = f"S{step['step_number']}: {types.get(tid, {}).get('name', tid)}"
        G.add_node(
            node_id,
            label=label,
            type_id=tid,
            category=cat,
            color=color,
            verified=step.get("verified"),
        )

    # chain: each step depends on the previous (simple linear chain)
    # TODO: more sophisticated dependency tracking via variable flow
    for i in range(1, len(steps)):
        prev = f"S{steps[i-1]['step_number']}"
        curr = f"S{steps[i]['step_number']}"
        G.add_edge(prev, curr)

    return G


def draw_type_graph(G, output_path="mathtypes/mathtypes_dependency_graph.png"):
    """Draw the type-level dependency DAG."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Use topological generations for layered layout
    try:
        # hierarchical layout via topological sort
        for layer, nodes in enumerate(nx.topological_generations(G)):
            for node in nodes:
                G.nodes[node]["layer"] = layer
        pos = nx.multipartite_layout(G, subset_key="layer", align="horizontal")
        # flip so roots are on left
        pos = {k: (v[0], -v[1]) for k, v in pos.items()}
    except nx.NetworkXUnfeasible:
        pos = nx.spring_layout(G, k=2.5, seed=42)

    # draw edges
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color="#30363D",
        arrows=True,
        arrowsize=20,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1",
        width=2,
        min_source_margin=25,
        min_target_margin=25,
    )

    # draw nodes
    colors = [G.nodes[n].get("color", "#CCCCCC") for n in G.nodes()]
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=colors,
        node_size=2200,
        edgecolors="#C9D1D9",
        linewidths=2,
    )

    # labels
    labels = {n: G.nodes[n].get("label", n) for n in G.nodes()}
    nx.draw_networkx_labels(
        G,
        pos,
        labels,
        ax=ax,
        font_size=9,
        font_weight="bold",
        font_color="#000000",
        font_family="monospace",
    )

    # legend by category
    seen_cats = {}
    for n in G.nodes():
        cat = G.nodes[n].get("category", "unknown")
        col = G.nodes[n].get("color", "#CCCCCC")
        if cat not in seen_cats:
            seen_cats[cat] = col

    legend_patches = [
        mpatches.Patch(color=c, label=cat.replace("_", " ").title())
        for cat, c in seen_cats.items()
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower left",
        fontsize=10,
        framealpha=0.8,
        facecolor="#D2D0D0",
        edgecolor="#30363D",
        labelcolor="#000000",
    )

    ax.set_title(
        "MathTypes Type Dependency Graph",
        fontsize=16,
        fontweight="bold",
        color="#000000",
        pad=20,
    )
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="#FFFFFF",
        edgecolor="none",
    )
    plt.close()
    print(f"Type-level graph saved to: {output_path}")
    return output_path


def draw_problem_graph(G, problem_id, output_path=None):
    """Draw the problem-level step flow."""
    if output_path is None:
        output_path = f"{problem_id}_flow.png"

    fig, ax = plt.subplots(1, 1, figsize=(14, 5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # linear layout
    nodes = list(G.nodes())
    pos = {n: (i * 2.5, 0) for i, n in enumerate(nodes)}

    # draw edges
    nx.draw_networkx_edges(
        G,
        pos,
        ax=ax,
        edge_color="#58A6FF",
        arrows=True,
        arrowsize=20,
        arrowstyle="-|>",
        width=2.5,
        min_source_margin=30,
        min_target_margin=30,
    )

    # node colors based on verification status
    node_colors = []
    for n in G.nodes():
        v = G.nodes[n].get("verified")
        if v is True:
            node_colors.append("#238636")  # green = verified
        elif v is False:
            node_colors.append("#DA3633")  # red = failed
        else:
            node_colors.append("#D9A84A")  # amber = unverified

    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=2800,
        node_shape="s",
        edgecolors="#C9D1D9",
        linewidths=2,
    )

    labels = {n: G.nodes[n].get("label", n) for n in G.nodes()}
    nx.draw_networkx_labels(
        G,
        pos,
        labels,
        ax=ax,
        font_size=8,
        font_weight="bold",
        font_color="#000000",
        font_family="monospace",
    )

    # legend
    legend_patches = [
        mpatches.Patch(color="#238636", label="Verified ✓"),
        mpatches.Patch(color="#DA3633", label="Failed ✗"),
        mpatches.Patch(color="#D9A84A", label="Unverified"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        fontsize=10,
        framealpha=0.8,
        facecolor="#D2D0D0",
        edgecolor="#30363D",
        labelcolor="#000000",
    )

    ax.set_title(
        f"Solution Flow — {problem_id}",
        fontsize=14,
        fontweight="bold",
        color="#000000",
        pad=20,
    )
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
        facecolor="#FFFFFF",
        edgecolor="none",
    )
    plt.close()
    print(f"Problem flow saved to: {output_path}")
    return output_path


def print_graph_stats(G, registry):
    """Print useful statistics about the type graph."""
    print("\n" + "=" * 50)
    print("MathTypes Dependency Graph Statistics")
    print("=" * 50)
    print(f"Total types (excl. InformalStep): {G.number_of_nodes()}")
    print(f"Total dependency edges:           {G.number_of_edges()}")
    print(f"Is DAG:                           {nx.is_directed_acyclic_graph(G)}")

    # root types (no dependencies)
    roots = [n for n in G.nodes() if G.in_degree(n) == 0]
    print(f"Root types (no deps):             {roots}")

    # leaf types (nothing depends on them)
    leaves = [n for n in G.nodes() if G.out_degree(n) == 0]
    print(f"Terminal types (no consumers):    {leaves}")

    # hub types (most things depend on them)
    if G.nodes():
        hub = max(G.nodes(), key=lambda n: G.out_degree(n))
        print(
            f"Most connected hub:               {hub} "
            f"(feeds {G.out_degree(hub)} types)"
        )

    # categories breakdown
    cats = {}
    for n in G.nodes():
        cat = G.nodes[n].get("category", "unknown")
        cats[cat] = cats.get(cat, 0) + 1
    print("\nBy category:")
    for cat, count in sorted(cats.items()):
        print(f"  {cat}: {count}")

    print("=" * 50)


if __name__ == "__main__":
    registry = load_registry(str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "registry.json"))
    type_graph = build_type_graph(registry)

    print_graph_stats(type_graph, registry)
    type_graph_path = draw_type_graph(type_graph)

    # draw problem-level graphs for all annotations
    annotations_dir = Path(str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "annotations"))
    if annotations_dir.exists():
        print("Annotations directory found, drawing problem-level graphs...")
        for ann_file in sorted(annotations_dir.rglob("*.json")):
            annotation = load_annotation(ann_file)
            problem_id = annotation["problem_id"]
            prob_graph = build_problem_graph(annotation, registry)
            draw_problem_graph(
                prob_graph,
                problem_id,
                output_path=str(Path(__file__).resolve().parents[1] / "mathtypes_v0.2.0" / "annotations" / f"{problem_id}_flow.png"),
            )
    else:
        print("No annotations directory found, skipping problem-level graphs.")