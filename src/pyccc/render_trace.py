"""Renderer-level mark selection and persistent visual geometry.

The backend-neutral :class:`~pyccc.PreparedTraceView` records which result
rows contributed to a plotted mark.  This module binds those mark identifiers
to concrete Matplotlib, plotnine and Plotly primitives so a user can start
from the object they clicked or selected rather than from ``view.marks``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from ._plot_data import (
    attach_trace,
    get_trace_views,
    load_trace_sidecar,
    write_trace_sidecar,
)


RENDER_TRACE_SCHEMA = "pyccc-rendered-primitives"
RENDER_TRACE_SCHEMA_VERSION = 1
_MARK_URI_PREFIX = "pyccc-mark:"
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


@dataclass(frozen=True)
class RenderedPrimitive:
    """Persistent identity and geometry for one visible graphical mark."""

    renderer: str
    mark_id: str
    view_type: str
    primitive_id: str
    mark_label: str
    page: int | None
    panel: str | None
    geometry: dict[str, object]
    object_path: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe representation."""

        return {
            "renderer": self.renderer,
            "mark_id": self.mark_id,
            "view_type": self.view_type,
            "primitive_id": self.primitive_id,
            "mark_label": self.mark_label,
            "page": self.page,
            "panel": self.panel,
            "geometry": _json_safe(self.geometry),
            "object_path": self.object_path,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "RenderedPrimitive":
        """Restore a primitive from a sidecar record."""

        geometry = payload.get("geometry", {})
        if not isinstance(geometry, dict):
            raise ValueError("Rendered primitive geometry must be an object.")
        return cls(
            renderer=str(payload["renderer"]),
            mark_id=str(payload["mark_id"]),
            view_type=str(payload.get("view_type", "")),
            primitive_id=str(payload["primitive_id"]),
            mark_label=str(payload.get("mark_label", "")),
            page=(
                None
                if payload.get("page") is None
                else int(payload["page"])
            ),
            panel=(
                None
                if payload.get("panel") is None
                else str(payload["panel"])
            ),
            geometry=_json_safe(geometry),
            object_path=str(payload.get("object_path", "")),
        )

    def trace(self, result):
        """Resolve this rendered primitive through ``CCCResult.trace``."""

        return result.trace(self.mark_id)


@dataclass(frozen=True)
class RenderTraceArchive:
    """A loaded visual sidecar with persistent renderer-level primitives."""

    path: Path
    views: tuple[object, ...]
    primitives: tuple[RenderedPrimitive, ...]

    def select(
        self,
        primitive_id: str | None = None,
        *,
        renderer: str | None = None,
        page: int | None = None,
        panel: str | None = None,
        mark_label: str | None = None,
    ) -> RenderedPrimitive:
        """Select exactly one persistent primitive by identity or context."""

        matches = list(self.primitives)
        if primitive_id is not None:
            matches = [
                item
                for item in matches
                if item.primitive_id == str(primitive_id)
            ]
        if renderer is not None:
            matches = [
                item for item in matches if item.renderer == str(renderer)
            ]
        if page is not None:
            matches = [item for item in matches if item.page == int(page)]
        if panel is not None:
            matches = [item for item in matches if item.panel == str(panel)]
        if mark_label is not None:
            matches = [
                item
                for item in matches
                if item.mark_label == str(mark_label)
            ]
        if len(matches) != 1:
            raise KeyError(
                "Rendered primitive selection must identify exactly one mark; "
                f"found {len(matches)}."
            )
        return matches[0]

    def select_at(
        self,
        *,
        page: int,
        x: float,
        y: float,
        panel: str | None = None,
    ) -> RenderedPrimitive:
        """Select a static primitive at page-fraction coordinates.

        ``x`` and ``y`` are fractions of the exported page measured from its
        lower-left corner.  The smallest containing bounding box wins, which
        resolves overlapping network-edge boxes deterministically.
        """

        candidates: list[tuple[float, RenderedPrimitive]] = []
        for primitive in self.primitives:
            if primitive.page != int(page):
                continue
            if panel is not None and primitive.panel != str(panel):
                continue
            bbox = primitive.geometry.get("page_fraction_bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = map(float, bbox)
            if x0 <= x <= x1 and y0 <= y <= y1:
                candidates.append(
                    (max((x1 - x0) * (y1 - y0), 0.0), primitive)
                )
        if not candidates:
            raise KeyError(
                f"No rendered primitive contains page={page}, x={x}, y={y}."
            )
        candidates.sort(key=lambda item: (item[0], item[1].primitive_id))
        return candidates[0][1]


def mark_id_from_matplotlib_artist(
    artist,
    *,
    point_index: int | None = None,
) -> str:
    """Return the mark ID bound to a Matplotlib artist or collection point."""

    direct = getattr(artist, "_pyccc_mark_id", None)
    if direct is not None:
        return str(direct)
    gid_getter = getattr(artist, "get_gid", None)
    if gid_getter is not None:
        gid = gid_getter()
        if gid and str(gid) != "pyccc-lr-bubble-marks":
            return str(gid)
    mark_ids = tuple(getattr(artist, "_pyccc_mark_ids", ()))
    if not mark_ids:
        raise KeyError("The Matplotlib artist has no pyccc mark identity.")
    if point_index is None:
        if len(mark_ids) != 1:
            raise ValueError(
                "`point_index` is required for a multi-mark collection."
            )
        point_index = 0
    if point_index < 0 or point_index >= len(mark_ids):
        raise IndexError("Matplotlib collection point index is out of range.")
    return str(mark_ids[point_index])


def mark_id_from_matplotlib_pick(event) -> str:
    """Return ``mark_id`` from a Matplotlib ``pick_event``."""

    indices = getattr(event, "ind", None)
    point_index = None
    if indices is not None and len(indices):
        point_index = int(indices[0])
    return mark_id_from_matplotlib_artist(
        event.artist,
        point_index=point_index,
    )


def trace_matplotlib_pick(result, event):
    """Resolve a Matplotlib pick event directly to contributing rows."""

    return result.trace(mark_id_from_matplotlib_pick(event))


def enable_matplotlib_trace(
    target,
    result,
    *,
    callback: Callable[[object, object], None] | None = None,
    picker: float | bool = 5.0,
) -> int:
    """Enable artist picking and connect selections to ``result.trace``.

    The callback receives ``(TraceSelection, pick_event)``.  The most recent
    selection is also stored on the figure as
    ``figure._pyccc_last_trace_selection`` for notebook use.
    """

    figure = _matplotlib_figure(target)
    for artist in _matplotlib_mark_artists(figure):
        artist.set_picker(picker)

    def _on_pick(event) -> None:
        selection = trace_matplotlib_pick(result, event)
        figure._pyccc_last_trace_selection = selection
        figure._pyccc_last_mark_id = selection.mark_id
        if callback is not None:
            callback(selection, event)

    connection_id = figure.canvas.mpl_connect("pick_event", _on_pick)
    figure._pyccc_trace_connection_id = connection_id
    return int(connection_id)


def matplotlib_primitives(
    target,
    *,
    renderer: str = "matplotlib",
    page: int = 1,
    panel_labels: dict[int, str] | None = None,
    tight_bbox: bool = True,
    pad_inches: float = 0.04,
) -> tuple[RenderedPrimitive, ...]:
    """Describe concrete Matplotlib artists in exported-page coordinates."""

    figure = _matplotlib_figure(target)
    figure.canvas.draw()
    mpl_renderer = figure.canvas.get_renderer()
    mark_context = _mark_context(target)
    if not mark_context:
        mark_context = _mark_context(figure)
    page_bbox = _page_bbox_inches(
        figure,
        mpl_renderer,
        tight_bbox=tight_bbox,
        pad_inches=pad_inches,
    )
    records: list[RenderedPrimitive] = []
    for axes_index, axes in enumerate(figure.axes):
        panel = (
            panel_labels.get(axes_index)
            if panel_labels is not None
            else f"axes-{axes_index + 1}"
        )
        children = list(axes.get_children())
        for artist_index, artist in enumerate(children):
            direct = getattr(artist, "_pyccc_mark_id", None)
            mark_ids = tuple(getattr(artist, "_pyccc_mark_ids", ()))
            if direct is not None:
                mark_id = str(direct)
                geometry = _single_artist_geometry(
                    artist,
                    figure,
                    mpl_renderer,
                    page_bbox,
                )
                records.append(
                    _primitive_record(
                        renderer=renderer,
                        mark_id=mark_id,
                        object_path=(
                            f"figure.axes[{axes_index}].children"
                            f"[{artist_index}]"
                        ),
                        primitive_id=(
                            f"{renderer}:page-{page}:axes-{axes_index}:"
                            f"artist-{artist_index}"
                        ),
                        mark_context=mark_context,
                        page=page,
                        panel=panel,
                        geometry=geometry,
                    )
                )
            elif mark_ids:
                for point_index, mark_id in enumerate(mark_ids):
                    geometry = _collection_point_geometry(
                        artist,
                        point_index,
                        figure,
                        mpl_renderer,
                        page_bbox,
                    )
                    records.append(
                        _primitive_record(
                            renderer=renderer,
                            mark_id=str(mark_id),
                            object_path=(
                                f"figure.axes[{axes_index}].children"
                                f"[{artist_index}].points[{point_index}]"
                            ),
                            primitive_id=(
                                f"{renderer}:page-{page}:axes-{axes_index}:"
                                f"artist-{artist_index}:point-{point_index}"
                            ),
                            mark_context=mark_context,
                            page=page,
                            panel=panel,
                            geometry=geometry,
                        )
                    )
    return tuple(records)


def mark_id_from_plotly_event(event: dict[str, object]) -> str:
    """Extract ``mark_id`` from Plotly click/hover/selection event data."""

    points = event.get("points")
    if not isinstance(points, Sequence) or not points:
        raise KeyError("Plotly event contains no selected points.")
    point = points[0]
    if not isinstance(point, dict):
        raise TypeError("Plotly event point must be a mapping.")
    customdata = point.get("customdata")
    if isinstance(customdata, np.ndarray):
        customdata = customdata.tolist()
    if not isinstance(customdata, Sequence) or isinstance(
        customdata, (str, bytes)
    ):
        raise KeyError("Plotly point customdata does not contain a mark ID.")
    if not customdata or not str(customdata[0]):
        raise KeyError("Plotly point has no pyccc mark identity.")
    return str(customdata[0])


def trace_plotly_event(result, event: dict[str, object]):
    """Resolve a Plotly event payload directly to contributing rows."""

    return result.trace(mark_id_from_plotly_event(event))


def mark_id_from_svg_element(element) -> str:
    """Return ``mark_id`` from an exported SVG element."""

    getter = getattr(element, "get", None)
    if getter is None:
        raise TypeError("Expected an SVG/XML element with a `.get()` method.")
    mark_id = getter("data-pyccc-mark-id") or getter("id")
    if not mark_id:
        raise KeyError("The SVG element has no pyccc mark identity.")
    return str(mark_id)


def trace_svg_element(result, element):
    """Resolve an SVG element directly to contributing result rows."""

    return result.trace(mark_id_from_svg_element(element))


def plotly_mark_id(
    figure,
    *,
    curve_number: int,
    point_number: int | Sequence[int],
) -> str:
    """Resolve a Plotly primitive index to its mark ID.

    Heatmaps use ``point_number=(row, column)``; bars and scatter traces use a
    single integer.
    """

    trace = figure.data[int(curve_number)]
    customdata = np.asarray(trace.customdata, dtype=object)
    if isinstance(point_number, Sequence) and not isinstance(
        point_number, (str, bytes)
    ):
        index = tuple(int(value) for value in point_number)
        selected = customdata[index]
    else:
        selected = customdata[int(point_number)]
    if isinstance(selected, np.ndarray):
        selected = selected.tolist()
    if not isinstance(selected, Sequence) or isinstance(selected, (str, bytes)):
        raise KeyError("Plotly primitive customdata has no mark ID.")
    mark_id = str(selected[0])
    if not mark_id:
        raise KeyError("Plotly primitive is an empty cell without a mark ID.")
    return mark_id


def plotly_primitives(
    figure,
    *,
    page: int = 1,
    panel: str = "interactive",
) -> tuple[RenderedPrimitive, ...]:
    """Describe Plotly points/cells using data coordinates and customdata."""

    mark_context = _mark_context(figure)
    records: list[RenderedPrimitive] = []
    for curve_index, trace in enumerate(figure.data):
        customdata = getattr(trace, "customdata", None)
        if customdata is None:
            continue
        data = np.asarray(customdata, dtype=object)
        trace_type = str(getattr(trace, "type", type(trace).__name__))
        if trace_type == "heatmap" and data.ndim >= 3:
            for row_index in range(data.shape[0]):
                for column_index in range(data.shape[1]):
                    selected = data[row_index, column_index]
                    mark_id = _first_customdata_value(selected)
                    if not mark_id:
                        continue
                    x = _sequence_item(getattr(trace, "x", ()), column_index)
                    y = _sequence_item(getattr(trace, "y", ()), row_index)
                    records.append(
                        _primitive_record(
                            renderer="plotly",
                            mark_id=mark_id,
                            primitive_id=(
                                f"plotly:curve-{curve_index}:"
                                f"cell-{row_index}-{column_index}"
                            ),
                            object_path=(
                                f"figure.data[{curve_index}].customdata"
                                f"[{row_index}][{column_index}]"
                            ),
                            mark_context=mark_context,
                            page=page,
                            panel=panel,
                            geometry={
                                "kind": "heatmap_cell",
                                "row_index": row_index,
                                "column_index": column_index,
                                "x": _json_safe(x),
                                "y": _json_safe(y),
                            },
                        )
                    )
            continue
        for point_index in range(len(data)):
            mark_id = _first_customdata_value(data[point_index])
            if not mark_id:
                continue
            records.append(
                _primitive_record(
                    renderer="plotly",
                    mark_id=mark_id,
                    primitive_id=(
                        f"plotly:curve-{curve_index}:point-{point_index}"
                    ),
                    object_path=(
                        f"figure.data[{curve_index}].customdata[{point_index}]"
                    ),
                    mark_context=mark_context,
                    page=page,
                    panel=panel,
                    geometry={
                        "kind": f"{trace_type}_point",
                        "point_index": point_index,
                        "x": _json_safe(
                            _sequence_item(getattr(trace, "x", ()), point_index)
                        ),
                        "y": _json_safe(
                            _sequence_item(getattr(trace, "y", ()), point_index)
                        ),
                    },
                )
            )
    return tuple(records)


def plotnine_built_primitives(plot) -> tuple[RenderedPrimitive, ...]:
    """Recover mark identity from plotnine's post-build layer data."""

    plot.draw(show=False)
    mark_context = _mark_context(plot)
    records: list[RenderedPrimitive] = []
    layers = getattr(getattr(plot, "_build_objs", None), "layers", ())
    for layer_index, layer in enumerate(layers):
        data = getattr(layer, "data", None)
        if data is None or "label" not in data.columns:
            continue
        for row_index, row in data.reset_index(drop=True).iterrows():
            mark_id = str(row["label"])
            if mark_id not in mark_context:
                continue
            geometry = {
                "kind": "plotnine_layer_row",
                "layer_index": layer_index,
                "row_index": int(row_index),
            }
            for column in (
                "PANEL",
                "x",
                "y",
                "xmin",
                "xmax",
                "ymin",
                "ymax",
                "size",
            ):
                if column in row:
                    geometry[column] = _json_safe(row[column])
            records.append(
                _primitive_record(
                    renderer="plotnine",
                    mark_id=mark_id,
                    primitive_id=(
                        f"plotnine:layer-{layer_index}:row-{row_index}"
                    ),
                    object_path=(
                        f"plot._build_objs.layers[{layer_index}].data"
                        f".iloc[{row_index}]"
                    ),
                    mark_context=mark_context,
                    page=1,
                    panel=f"panel-{int(row.get('PANEL', 1))}",
                    geometry=geometry,
                )
            )
    return tuple(records)


def plotnine_mark_id(
    plot,
    *,
    layer_index: int,
    row_index: int,
) -> str:
    """Return a mark ID from plotnine's built layer row."""

    plot.draw(show=False)
    layers = plot._build_objs.layers
    data = layers[int(layer_index)].data
    if "label" not in data.columns:
        raise KeyError(
            "This plotnine layer does not carry pyccc mark identity."
        )
    mark_id = str(data.iloc[int(row_index)]["label"])
    if mark_id not in _mark_context(plot):
        raise KeyError("Selected plotnine layer row is not a pyccc mark.")
    return mark_id


def bind_plotnine_figure(plot, figure) -> tuple[RenderedPrimitive, ...]:
    """Bind built plotnine mark IDs to the Matplotlib collections it drew."""

    built = plotnine_built_primitives(plot)
    for view in get_trace_views(plot):
        attach_trace(figure, view)
    by_panel: dict[int, list[str]] = {}
    for primitive in built:
        panel_number = int(
            primitive.geometry.get("PANEL", 1)
        )
        by_panel.setdefault(panel_number, []).append(primitive.mark_id)
    for panel_number, mark_ids in by_panel.items():
        axes_index = max(panel_number - 1, 0)
        if axes_index >= len(figure.axes):
            continue
        collection = _matching_collection(figure.axes[axes_index], len(mark_ids))
        if collection is None:
            continue
        collection._pyccc_mark_ids = tuple(mark_ids)
        collection.set_picker(True)
        if hasattr(collection, "set_urls"):
            collection.set_urls(
                [f"{_MARK_URI_PREFIX}{mark_id}" for mark_id in mark_ids]
            )
    return built


def merge_plotnine_export_primitives(
    built: Iterable[RenderedPrimitive],
    static: Iterable[RenderedPrimitive],
) -> tuple[RenderedPrimitive, ...]:
    """Combine plotnine layer addresses with exported static geometry."""

    static_by_mark = {
        primitive.mark_id: primitive for primitive in static
    }
    merged: list[RenderedPrimitive] = []
    for primitive in built:
        rendered = static_by_mark.get(primitive.mark_id)
        geometry = dict(primitive.geometry)
        if rendered is not None:
            geometry["static_geometry"] = rendered.geometry
            geometry["static_object_path"] = rendered.object_path
        merged.append(
            RenderedPrimitive(
                renderer="plotnine",
                mark_id=primitive.mark_id,
                view_type=primitive.view_type,
                primitive_id=primitive.primitive_id,
                mark_label=primitive.mark_label,
                page=1 if rendered is None else rendered.page,
                panel=primitive.panel if rendered is None else rendered.panel,
                geometry=geometry,
                object_path=primitive.object_path,
            )
        )
    return tuple(merged)


def annotate_svg_mark_ids(
    path: str | os.PathLike[str],
    primitives: Iterable[RenderedPrimitive],
) -> Path:
    """Write mark identity onto SVG primitive elements.

    Single Matplotlib artists already use ``gid=mark_id``.  Multi-point
    collections are exported with per-point ``pyccc-mark:`` URLs; this
    function converts the corresponding SVG child into an addressable element
    with both ``id`` and ``data-pyccc-mark-id``.
    """

    source = Path(path)
    tree = ET.parse(source)
    root = tree.getroot()
    expected = {primitive.mark_id for primitive in primitives}
    observed: set[str] = set()
    for element in root.iter():
        element_id = element.get("id")
        if element_id in expected:
            element.set("data-pyccc-mark-id", str(element_id))
            observed.add(str(element_id))
        href = element.get(_XLINK_HREF)
        if href and href.startswith(_MARK_URI_PREFIX):
            mark_id = href[len(_MARK_URI_PREFIX) :]
            children = list(element)
            target = children[0] if children else element
            target.set("id", mark_id)
            target.set("data-pyccc-mark-id", mark_id)
            observed.add(mark_id)
    # A metadata group keeps sidecar-only primitives addressable even when a
    # backend rasterizes or collapses a collection during SVG serialization.
    missing = sorted(expected.difference(observed))
    if missing:
        group = ET.SubElement(root, "g")
        group.set("id", "pyccc-sidecar-addresses")
        group.set("display", "none")
        for mark_id in missing:
            child = ET.SubElement(group, "g")
            child.set("id", mark_id)
            child.set("data-pyccc-mark-id", mark_id)
            child.set("data-pyccc-sidecar-only", "true")
    tree.write(source, encoding="utf-8", xml_declaration=True)
    return source.resolve()


def write_render_trace_sidecar(
    artifact_path: str | os.PathLike[str],
    trace_source,
    primitives: Iterable[RenderedPrimitive],
    *,
    sidecar_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Write normal trace data plus persistent renderer primitive geometry."""

    sidecar = write_trace_sidecar(
        artifact_path,
        trace_source,
        sidecar_path=sidecar_path,
    )
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["rendered_primitives_schema"] = RENDER_TRACE_SCHEMA
    payload["rendered_primitives_schema_version"] = (
        RENDER_TRACE_SCHEMA_VERSION
    )
    payload["rendered_primitives"] = [
        primitive.to_dict() for primitive in primitives
    ]
    _atomic_json_write(sidecar, payload)
    return sidecar


def load_render_trace_sidecar(
    path: str | os.PathLike[str],
    *,
    result=None,
    verify_artifact: bool = True,
) -> RenderTraceArchive:
    """Restore renderer geometry and optionally register row mappings."""

    source = Path(path)
    views = load_trace_sidecar(
        source,
        result=result,
        verify_artifact=verify_artifact,
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    schema = payload.get("rendered_primitives_schema")
    version = payload.get("rendered_primitives_schema_version")
    if schema != RENDER_TRACE_SCHEMA or version != RENDER_TRACE_SCHEMA_VERSION:
        raise ValueError(
            f"{source} does not contain supported rendered-primitive data."
        )
    primitives = tuple(
        RenderedPrimitive.from_dict(item)
        for item in payload.get("rendered_primitives", [])
    )
    if not primitives:
        raise ValueError(f"{source} contains no rendered primitives.")
    known_marks = {
        str(mark_id)
        for view in views
        for mark_id in view.marks["mark_id"].astype(str)
    }
    unknown = sorted(
        {
            primitive.mark_id
            for primitive in primitives
            if primitive.mark_id not in known_marks
        }
    )
    if unknown:
        raise ValueError(
            "Rendered primitives reference marks absent from the trace views: "
            + ", ".join(unknown)
            + "."
        )
    return RenderTraceArchive(
        path=source.resolve(),
        views=tuple(views),
        primitives=primitives,
    )


def _matplotlib_figure(target):
    figure = getattr(target, "figure", None)
    if figure is not None:
        return figure
    if hasattr(target, "canvas") and hasattr(target, "axes"):
        return target
    raise TypeError("Expected a Matplotlib Figure or Axes.")


def _matplotlib_mark_artists(figure) -> tuple[object, ...]:
    artists: list[object] = []
    for axes in figure.axes:
        for artist in axes.get_children():
            if getattr(artist, "_pyccc_mark_id", None) is not None or getattr(
                artist, "_pyccc_mark_ids", ()
            ):
                artists.append(artist)
    return tuple(artists)


def _mark_context(target) -> dict[str, tuple[str, str]]:
    context: dict[str, tuple[str, str]] = {}
    for view in get_trace_views(target):
        for _, row in view.marks.iterrows():
            record = row.to_dict()
            mark_id = str(record["mark_id"])
            context[mark_id] = (
                str(view.view_type),
                _mark_label(str(view.view_type), record),
            )
    return context


def _mark_label(view_type: str, mark: dict[str, object]) -> str:
    if view_type == "network_edge":
        return f"{mark.get('source', '')} \u2192 {mark.get('target', '')}"
    if view_type == "pathway_bar":
        return str(mark.get("pathway", ""))
    if view_type == "lr_bubble":
        pair = f"{mark.get('source', '')} \u2192 {mark.get('target', '')}"
        interaction = (
            f"{mark.get('ligand', '')}\u2013{mark.get('receptor', '')}"
        )
        return f"{pair} | {interaction}"
    for key in ("label", "pathway", "interaction", "group"):
        if key in mark:
            return str(mark[key])
    return str(mark.get("mark_id", ""))


def _primitive_record(
    *,
    renderer: str,
    mark_id: str,
    primitive_id: str,
    object_path: str,
    mark_context: dict[str, tuple[str, str]],
    page: int | None,
    panel: str | None,
    geometry: dict[str, object],
) -> RenderedPrimitive:
    view_type, mark_label = mark_context.get(mark_id, ("", mark_id))
    return RenderedPrimitive(
        renderer=renderer,
        mark_id=mark_id,
        view_type=view_type,
        primitive_id=primitive_id,
        mark_label=mark_label,
        page=page,
        panel=panel,
        geometry=_json_safe(geometry),
        object_path=object_path,
    )


def _page_bbox_inches(
    figure,
    renderer,
    *,
    tight_bbox: bool,
    pad_inches: float,
):
    from matplotlib.transforms import Bbox

    if tight_bbox:
        return figure.get_tightbbox(renderer).padded(float(pad_inches))
    width, height = figure.get_size_inches()
    return Bbox.from_bounds(0.0, 0.0, float(width), float(height))


def _single_artist_geometry(artist, figure, renderer, page_bbox):
    bbox = artist.get_window_extent(renderer)
    return _bbox_geometry(
        bbox,
        figure,
        page_bbox,
        kind=type(artist).__name__,
    )


def _collection_point_geometry(
    artist,
    point_index: int,
    figure,
    renderer,
    page_bbox,
):
    from matplotlib.transforms import Bbox

    paths = list(getattr(artist, "get_paths", lambda: [])())
    offsets = np.asarray(
        getattr(artist, "get_offsets", lambda: np.empty((0, 2)))(),
        dtype=float,
    )
    if (
        len(offsets) > point_index
        and (len(offsets) > 1 or len(paths) <= 1)
    ):
        center = artist.get_offset_transform().transform(
            offsets[point_index]
        )
        sizes = np.asarray(
            getattr(artist, "get_sizes", lambda: np.array([]))(),
            dtype=float,
        )
        size = float(
            sizes[min(point_index, len(sizes) - 1)]
            if len(sizes)
            else 36.0
        )
        radius_px = max(math.sqrt(max(size, 0.0)) / 2.0, 2.0) * (
            figure.dpi / 72.0
        )
        bbox = Bbox.from_bounds(
            float(center[0] - radius_px),
            float(center[1] - radius_px),
            float(2.0 * radius_px),
            float(2.0 * radius_px),
        )
        geometry = _bbox_geometry(
            bbox,
            figure,
            page_bbox,
            kind=type(artist).__name__,
        )
        geometry["point_index"] = int(point_index)
        geometry["data_point"] = [
            float(offsets[point_index][0]),
            float(offsets[point_index][1]),
        ]
        return geometry
    if len(paths) > point_index:
        bbox = paths[point_index].get_extents(artist.get_transform())
        geometry = _bbox_geometry(
            bbox,
            figure,
            page_bbox,
            kind=type(artist).__name__,
        )
        geometry["point_index"] = int(point_index)
        return geometry
    bbox = artist.get_window_extent(renderer)
    geometry = _bbox_geometry(
        bbox,
        figure,
        page_bbox,
        kind=type(artist).__name__,
    )
    geometry["point_index"] = int(point_index)
    return geometry


def _bbox_geometry(bbox, figure, page_bbox, *, kind: str):
    bbox_inches = bbox.transformed(figure.dpi_scale_trans.inverted())
    x0 = (bbox_inches.x0 - page_bbox.x0) / page_bbox.width
    y0 = (bbox_inches.y0 - page_bbox.y0) / page_bbox.height
    x1 = (bbox_inches.x1 - page_bbox.x0) / page_bbox.width
    y1 = (bbox_inches.y1 - page_bbox.y0) / page_bbox.height
    return {
        "kind": kind,
        "display_pixel_bbox": [
            float(bbox.x0),
            float(bbox.y0),
            float(bbox.x1),
            float(bbox.y1),
        ],
        "page_fraction_bbox": [
            float(x0),
            float(y0),
            float(x1),
            float(y1),
        ],
        "page_bbox_inches": [
            float(page_bbox.x0),
            float(page_bbox.y0),
            float(page_bbox.x1),
            float(page_bbox.y1),
        ],
    }


def _matching_collection(axes, expected_count: int):
    candidates: list[object] = []
    for artist in axes.get_children():
        paths = list(getattr(artist, "get_paths", lambda: [])())
        offsets = np.asarray(
            getattr(artist, "get_offsets", lambda: np.empty((0, 2)))()
        )
        if len(paths) == expected_count or len(offsets) == expected_count:
            candidates.append(artist)
    return candidates[0] if candidates else None


def _first_customdata_value(value) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ""
    return str(value[0]) if value and str(value[0]) else ""


def _sequence_item(values, index: int):
    try:
        return values[index]
    except (IndexError, KeyError, TypeError):
        return None


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return str(value)
    return None if not math.isfinite(converted) else converted


def _atomic_json_write(path: Path, payload: dict[str, object]) -> None:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(encoded)
            handle.write("\n")
            temporary = Path(handle.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
