from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ._visual_style import (
    CELL_COLORS as _CELL_COLORS,
    PROB_COLORS,
    TERMINAL_COLOR,
    categorical_palette,
)
from .analysis import CCCResult, compute_pathway_communication
from .patterns import CommunicationPatterns
from ._plot_data import (
    attach_trace as _attach_trace,
    get_trace_views as _get_trace_views,
    pathway_flow_table as _pathway_flow_table,
    prepare_lr_bubbles as _prepare_lr_bubbles,
    prepare_network_edges as _prepare_network_edges,
    prepare_pathway_bars as _prepare_pathway_bars,
)
from .render_trace import (
    plotly_primitives as _plotly_primitives,
    write_render_trace_sidecar as _write_render_trace_sidecar,
)

NODE_COLORS = list(_CELL_COLORS)


def interactive_pathway_river(
    result: CCCResult,
    *,
    mode: str = "outgoing",
    pathways: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    top_n: int | None = 12,
    min_prob: float = 0.0,
    significant_only: bool = False,
    title: str | None = None,
    width: int = 1100,
    height: int = 720,
):
    """Interactive Plotly Sankey from cell groups to signaling pathways."""

    go = _go()
    flows = _pathway_flow_table(
        result,
        mode=mode,
        pathways=pathways,
        groups=groups,
        top_n=top_n,
        min_prob=min_prob,
        significant_only=significant_only,
    )
    if flows.empty:
        flows = pd.DataFrame({"group": ["No interactions"], "pathway": ["No interactions"], "prob": [0.0]})

    group_order = [group for group in result.groups if group in set(flows["group"])]
    group_order += [group for group in flows["group"].drop_duplicates() if group not in set(group_order)]
    pathway_order = flows.groupby("pathway", observed=True)["prob"].sum().sort_values(ascending=False).index.tolist()
    labels = group_order + pathway_order
    index = {label: i for i, label in enumerate(labels)}
    group_colors = _palette(group_order)
    node_colors = [group_colors[label] for label in group_order] + [TERMINAL_COLOR] * len(pathway_order)

    links = flows.sort_values(["group", "pathway"]).copy()
    link_colors = [_rgba(group_colors[group], 0.32) for group in links["group"]]
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node={
                    "label": labels,
                    "color": node_colors,
                    "pad": 14,
                    "thickness": 18,
                    "line": {"color": "white", "width": 0.5},
                },
                link={
                    "source": [index[group] for group in links["group"]],
                    "target": [index[pathway] for pathway in links["pathway"]],
                    "value": links["prob"].astype(float).tolist(),
                    "color": link_colors,
                    "customdata": links[["group", "pathway", "prob"]].to_numpy(),
                    "hovertemplate": "%{customdata[0]} -> %{customdata[1]}<br>probability=%{customdata[2]:.4g}<extra></extra>",
                },
            )
        ]
    )
    fig.update_layout(title_text=title or f"Interactive pathway river ({mode})", width=width, height=height, font={"size": 13})
    return fig


def interactive_network_edges(
    result: CCCResult,
    *,
    value: str = "prob",
    pathways: Sequence[str] | None = None,
    significant_only: bool = False,
    title: str | None = None,
    width: int = 760,
    height: int = 680,
):
    """Plotly source-target heatmap with shared network-edge mark IDs."""

    go = _go()
    trace_view = _prepare_network_edges(
        result,
        value=value,
        pathway=pathways,
        significant_only=significant_only,
    )
    lookup = {
        (str(row.source), str(row.target)): (
            float(row.value),
            str(row.mark_id),
            int(row.row_count),
        )
        for row in trace_view.marks.itertuples(index=False)
    }
    groups = list(result.groups)
    values = [
        [lookup.get((source, target), (0.0, "", 0))[0] for target in groups]
        for source in groups
    ]
    customdata = [
        [
            [
                lookup.get((source, target), (0.0, "", 0))[1],
                source,
                target,
                lookup.get((source, target), (0.0, "", 0))[2],
            ]
            for target in groups
        ]
        for source in groups
    ]
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=values,
                x=groups,
                y=groups,
                customdata=customdata,
                colorscale=_plotly_colorscale(PROB_COLORS),
                colorbar={"title": value},
                hovertemplate=(
                    "source=%{customdata[1]}<br>"
                    "target=%{customdata[2]}<br>"
                    f"{value}=%{{z:.4g}}<br>"
                    "rows=%{customdata[3]}<br>"
                    "mark_id=%{customdata[0]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title_text=title or "Interactive source-target network",
        width=width,
        height=height,
        xaxis_title="Target",
        yaxis_title="Source",
    )
    return _attach_trace(fig, trace_view)


def interactive_pathway_bar(
    result: CCCResult,
    *,
    top_n: int | None = 30,
    significant_only: bool = False,
    title: str | None = None,
    width: int = 760,
    height: int = 680,
):
    """Plotly pathway ranking with shared pathway-bar mark IDs."""

    go = _go()
    trace_view = _prepare_pathway_bars(
        result,
        top_n=top_n,
        significant_only=significant_only,
    )
    frame = trace_view.marks.iloc[::-1].copy()
    fig = go.Figure(
        data=[
            go.Bar(
                x=frame["prob"].astype(float),
                y=frame["pathway"].astype(str),
                orientation="h",
                customdata=frame[
                    ["mark_id", "count", "mean_prob"]
                ].to_numpy(),
                marker={"color": "#4f81bd"},
                hovertemplate=(
                    "pathway=%{y}<br>total=%{x:.4g}<br>"
                    "rows=%{customdata[1]}<br>"
                    "mean=%{customdata[2]:.4g}<br>"
                    "mark_id=%{customdata[0]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title_text=title or "Interactive pathway ranking",
        width=width,
        height=height,
        xaxis_title="Total probability",
        yaxis_title="",
    )
    return _attach_trace(fig, trace_view)


def interactive_bubble(
    result: CCCResult,
    *,
    sources: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
    pathways: Sequence[str] | None = None,
    interactions: Sequence[str] | None = None,
    top_n: int | None = None,
    top_pairs: int | None = None,
    compact_pairs: bool = False,
    size_by: str = "prob",
    max_pvalue: float | None = None,
    significant_only: bool = False,
    title: str | None = None,
    width: int = 1000,
    height: int = 760,
):
    """Plotly LR bubble view using the shared mark-to-row mapping."""

    go = _go()
    trace_view = _prepare_lr_bubbles(
        result,
        sources=sources,
        targets=targets,
        pathways=pathways,
        interactions=interactions,
        top_n=top_n,
        top_pairs=top_pairs,
        compact_pairs=compact_pairs,
        size_by=size_by,
        max_pvalue=max_pvalue,
        significant_only=significant_only,
    )
    frame = trace_view.marks.copy()
    maximum = float(frame["size_value"].max()) if len(frame) else 0.0
    sizes = (
        8.0 + 28.0 * frame["size_value"].astype(float) / (maximum or 1.0)
        if len(frame)
        else []
    )
    custom_columns = [
        "mark_id",
        "source",
        "target",
        "ligand",
        "receptor",
        "pathway",
        "count",
    ]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=frame["pair"].astype(str),
                y=frame["interaction"].astype(str),
                mode="markers",
                customdata=frame[custom_columns].to_numpy(),
                marker={
                    "size": sizes,
                    "color": frame["prob"].astype(float),
                    "colorscale": _plotly_colorscale(PROB_COLORS),
                    "showscale": True,
                    "colorbar": {"title": "probability"},
                    "line": {"color": "#2f3136", "width": 0.4},
                    "opacity": 0.9,
                },
                hovertemplate=(
                    "%{customdata[1]} -> %{customdata[2]}<br>"
                    "%{customdata[3]} - %{customdata[4]}<br>"
                    "pathway=%{customdata[5]}<br>"
                    "probability=%{marker.color:.4g}<br>"
                    "rows=%{customdata[6]}<br>"
                    "mark_id=%{customdata[0]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title_text=title or "Interactive LR bubble",
        width=width,
        height=height,
        xaxis_title="",
        yaxis_title="",
    )
    return _attach_trace(fig, trace_view)


def interactive_pattern_river(
    patterns: CommunicationPatterns,
    *,
    top_groups: int | None = 12,
    top_pathways: int | None = 18,
    title: str | None = None,
    width: int = 1200,
    height: int = 760,
):
    """Interactive Plotly Sankey for cell groups -> latent patterns -> pathways."""

    go = _go()
    group_weights, pathway_weights = _pattern_tables(patterns, top_groups=top_groups, top_pathways=top_pathways)
    groups = group_weights.index.tolist()
    pattern_names = group_weights.columns.tolist()
    pathways = pathway_weights.columns.tolist()
    labels = groups + pattern_names + pathways
    index = {label: i for i, label in enumerate(labels)}
    pattern_colors = _palette(pattern_names)
    group_colors = [TERMINAL_COLOR] * len(groups)
    pathway_colors = [TERMINAL_COLOR] * len(pathways)
    node_colors = group_colors + [pattern_colors[label] for label in pattern_names] + pathway_colors

    sources: list[int] = []
    targets: list[int] = []
    values: list[float] = []
    colors: list[str] = []
    hovers: list[tuple[str, str, float]] = []
    for group in groups:
        for pattern in pattern_names:
            weight = float(group_weights.loc[group, pattern])
            if weight <= 0:
                continue
            sources.append(index[group])
            targets.append(index[pattern])
            values.append(weight)
            colors.append(_rgba(pattern_colors[pattern], 0.30))
            hovers.append((group, pattern, weight))
    for pattern in pattern_names:
        for pathway in pathways:
            weight = float(pathway_weights.loc[pattern, pathway])
            if weight <= 0:
                continue
            sources.append(index[pattern])
            targets.append(index[pathway])
            values.append(weight)
            colors.append(_rgba(pattern_colors[pattern], 0.30))
            hovers.append((pattern, pathway, weight))

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node={
                    "label": labels,
                    "color": node_colors,
                    "pad": 13,
                    "thickness": 18,
                    "line": {"color": "white", "width": 0.5},
                },
                link={
                    "source": sources,
                    "target": targets,
                    "value": values,
                    "color": colors,
                    "customdata": hovers,
                    "hovertemplate": "%{customdata[0]} -> %{customdata[1]}<br>loading=%{customdata[2]:.4g}<extra></extra>",
                },
            )
        ]
    )
    fig.update_layout(title_text=title or f"Interactive pattern river ({patterns.mode})", width=width, height=height, font={"size": 13})
    return fig


def save_interactive_html(
    fig,
    path: str | Path,
    *,
    include_plotlyjs: str | bool = "cdn",
    trace_sidecar: bool = True,
) -> Path:
    """Save Plotly HTML and, when available, its trace JSON sidecar."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs=include_plotlyjs, full_html=True)
    if trace_sidecar and _get_trace_views(fig):
        _write_render_trace_sidecar(
            path,
            fig,
            _plotly_primitives(fig),
        )
    return path


def _go():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError("Install interactive plotting support with `uv sync --extra interactive`.") from exc
    return go


def _pattern_tables(
    patterns: CommunicationPatterns,
    *,
    top_groups: int | None,
    top_pathways: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = patterns.group_weights.sum(axis=1).sort_values(ascending=False)
    pathways = patterns.pathway_weights.sum(axis=0).sort_values(ascending=False)
    if top_groups is not None:
        groups = groups.head(top_groups)
    if top_pathways is not None:
        pathways = pathways.head(top_pathways)
    return patterns.group_weights.loc[groups.index], patterns.pathway_weights.loc[:, pathways.index]


def _palette(labels: Sequence[str]) -> dict[str, str]:
    return categorical_palette(labels)


def _rgba(hex_color: str, alpha: float) -> str:
    color = hex_color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _plotly_colorscale(colors: Sequence[str]) -> list[list[object]]:
    if len(colors) == 1:
        return [[0.0, colors[0]], [1.0, colors[0]]]
    return [
        [index / (len(colors) - 1), color]
        for index, color in enumerate(colors)
    ]
