#!/usr/bin/env python3
"""Build round-3 evidence for multi-parent and role-aware trace views."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pyccc as pc
import pyccc.plotting as cp


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "results"
    / "manuscript_visual_lora_v2"
    / "major_revision_round2"
    / "traceability"
    / "human_skin_ls_traceability.pyccc"
)
DEFAULT_OUTPUT = (
    ROOT
    / "results"
    / "manuscript_visual_lora_v2"
    / "major_revision_round3"
    / "derived_trace_views"
)
IDENTITY_COLUMNS = {
    "row_id",
    "row_instance_id",
    "row_content_hash",
    "biological_row_key",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(
        input_path=args.input.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def run(*, input_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = pc.CCCResult.from_file(input_path)
    rows = base.interactions.drop(
        columns=list(IDENTITY_COLUMNS),
        errors="ignore",
    ).copy()
    treated = _copy_result(base, rows, condition="LS")
    reference_rows = rows.copy()
    reference_rows["prob"] = pd.to_numeric(
        reference_rows["prob"],
        errors="coerce",
    ).fillna(0.0) * reference_rows.apply(_reference_factor, axis=1)
    reference = _copy_result(
        base,
        reference_rows,
        condition="reference_fixture",
    )

    contrast = pc.prepare_condition_contrast(
        treated,
        reference,
        label_a="LS",
        label_b="reference_fixture",
        value="prob",
        by=("source", "target"),
    )
    role_view = pc.prepare_signaling_roles(treated, value="prob")
    contrast_archive = contrast.to_file(
        output_dir / "condition_contrast.pyccc"
    )
    role_archive = treated.to_file(output_dir / "signaling_roles.pyccc")

    contrast_axis = pc.plot_condition_contrast(
        contrast,
        title="Two-parent signed condition contrast",
    )
    role_axis = pc.plot_signaling_roles(
        treated,
        role_view,
        title="Outgoing and incoming signaling roles",
    )
    contrast_pdf = cp.save_figure(
        contrast_axis.figure,
        output_dir / "condition_contrast.pdf",
        also_svg=True,
    )
    role_pdf = cp.save_figure(
        role_axis.figure,
        output_dir / "signaling_roles.pdf",
        also_svg=True,
    )
    contrast_primitives = pc.matplotlib_primitives(contrast_axis.figure)
    role_primitives = pc.matplotlib_primitives(role_axis.figure)
    plt.close(contrast_axis.figure)
    plt.close(role_axis.figure)

    contrast.marks.to_csv(
        output_dir / "condition_contrast_marks.tsv",
        sep="\t",
        index=False,
    )
    contrast.mapping.to_csv(
        output_dir / "condition_contrast_mapping.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    role_view.marks.to_csv(
        output_dir / "signaling_role_marks.tsv",
        sep="\t",
        index=False,
    )
    role_view.mapping.to_csv(
        output_dir / "signaling_role_mapping.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    coverage = pc.traceability_coverage_matrix()
    coverage.to_csv(
        output_dir / "traceability_coverage_matrix.tsv",
        sep="\t",
        index=False,
    )
    rendered = pd.DataFrame(
        [
            {
                **primitive.to_dict(),
                "geometry": json.dumps(
                    primitive.geometry,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
            for primitive in (*contrast_primitives, *role_primitives)
        ]
    )
    rendered.to_csv(
        output_dir / "rendered_primitive_index.tsv",
        sep="\t",
        index=False,
    )

    contrast_mark = contrast.marks.iloc[
        contrast.marks["delta"].abs().argmax()
    ]
    role_mark = role_view.marks.iloc[role_view.marks["total"].argmax()]
    contrast_selection = contrast.trace(str(contrast_mark["mark_id"]))
    role_selection = treated.trace(str(role_mark["mark_id"]))
    _write_selection(
        output_dir,
        prefix="condition_contrast_selected",
        selection=contrast_selection,
    )
    _write_selection(
        output_dir,
        prefix="signaling_role_selected",
        selection=role_selection,
    )
    _write_json(
        output_dir / "condition_contrast_transformation.json",
        contrast_selection.transformation,
    )
    _write_json(
        output_dir / "signaling_role_transformation.json",
        role_selection.transformation,
    )
    _write_json(
        output_dir / "parent_results.json",
        contrast_selection.parent_results,
    )
    nodes = []
    for view_name, selection in (
        ("condition_contrast", contrast_selection),
        ("signaling_role", role_selection),
    ):
        for index, step in enumerate(selection.transformation["steps"]):
            nodes.append(
                {
                    "view": view_name,
                    "step_index": index,
                    "node_id": step.get("node_id"),
                    "operation": step["operation"],
                    "inputs": json.dumps(step.get("inputs", [])),
                    "formula": step.get("formula"),
                    "payload": json.dumps(
                        step,
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
    pd.DataFrame(nodes).to_csv(
        output_dir / "transformation_dag_nodes.tsv",
        sep="\t",
        index=False,
    )

    autocrine = role_view.mapping[
        role_view.mapping.duplicated(
            ["mark_id", "row_instance_id"],
            keep=False,
        )
    ].copy()
    autocrine.to_csv(
        output_dir / "signaling_role_multi_role_rows.tsv",
        sep="\t",
        index=False,
    )
    roundtrip = _fresh_process_roundtrip(
        contrast_archive=contrast_archive,
        role_archive=role_archive,
        contrast_mark_id=str(contrast_mark["mark_id"]),
        role_mark_id=str(role_mark["mark_id"]),
    )
    _write_json(output_dir / "fresh_process_roundtrip.json", roundtrip)

    checks = pd.DataFrame(
        [
            {
                "check": "condition_contrast_two_parent",
                "observed": len(contrast_selection.parent_results),
                "expected": 2,
                "pass": len(contrast_selection.parent_results) == 2,
            },
            {
                "check": "condition_contrast_coefficients",
                "observed": ",".join(
                    map(
                        str,
                        sorted(
                            contrast_selection.contributions[
                                "coefficient"
                            ].unique()
                        ),
                    )
                ),
                "expected": "-1.0,1.0",
                "pass": set(
                    contrast_selection.contributions["coefficient"]
                )
                == {-1.0, 1.0},
            },
            {
                "check": "condition_contrast_numeric_replay",
                "observed": float(
                    (
                        contrast_selection.rows["prob"]
                        * contrast_selection.contributions.set_index(
                            "row_instance_id"
                        )
                        .loc[
                            contrast_selection.rows["row_instance_id"],
                            "coefficient",
                        ]
                        .to_numpy()
                    ).sum()
                ),
                "expected": float(contrast_mark["delta"]),
                "pass": np.isclose(
                    (
                        contrast_selection.rows["prob"]
                        * contrast_selection.contributions.set_index(
                            "row_instance_id"
                        )
                        .loc[
                            contrast_selection.rows["row_instance_id"],
                            "coefficient",
                        ]
                        .to_numpy()
                    ).sum(),
                    contrast_mark["delta"],
                ),
            },
            {
                "check": "signaling_role_multi_role_mapping",
                "observed": int(len(autocrine)),
                "expected": ">0",
                "pass": len(autocrine) > 0,
            },
            {
                "check": "fresh_process_roundtrip",
                "observed": bool(roundtrip["pass"]),
                "expected": True,
                "pass": bool(roundtrip["pass"]),
            },
        ]
    )
    checks.to_csv(output_dir / "validation_checks.tsv", sep="\t", index=False)

    summary = {
        "input_archive": str(input_path),
        "input_rows": int(len(rows)),
        "contrast_source_rows": int(len(contrast.result.interactions)),
        "contrast_marks": int(len(contrast.marks)),
        "contrast_mapping_entries": int(len(contrast.mapping)),
        "contrast_parents": int(len(contrast_selection.parent_results)),
        "role_marks": int(len(role_view.marks)),
        "role_mapping_entries": int(len(role_view.mapping)),
        "multi_role_mapping_entries": int(len(autocrine)),
        "coverage_yes": int(
            coverage["implementation_status"].eq("yes").sum()
        ),
        "coverage_partial": int(
            coverage["implementation_status"].eq("partial").sum()
        ),
        "coverage_no": int(coverage["implementation_status"].eq("no").sum()),
        "condition_contrast_pdf": str(contrast_pdf),
        "signaling_roles_pdf": str(role_pdf),
        "fresh_process_roundtrip": bool(roundtrip["pass"]),
        "all_checks_pass": bool(checks["pass"].all()),
        "reference_condition_note": (
            "deterministic score-scaled fixture for software validation; "
            "not a biological comparison"
        ),
    }
    _write_json(output_dir / "summary.json", summary)
    _write_readme(output_dir, summary)
    manifest = _artifact_manifest(output_dir)
    manifest.to_csv(
        output_dir / "artifact_manifest.tsv",
        sep="\t",
        index=False,
    )
    return summary


def _copy_result(
    base: pc.CCCResult,
    rows: pd.DataFrame,
    *,
    condition: str,
) -> pc.CCCResult:
    rows = rows.copy()
    rows["condition"] = condition
    metadata = dict(base.metadata)
    metadata["round3_derived_trace_fixture"] = {
        "condition": condition,
        "source": "official human-skin LS row-level result",
    }
    return pc.CCCResult(
        interactions=rows,
        groupby=base.groupby,
        groups=base.groups,
        condition=condition,
        lr_name=base.lr_name,
        pvalue_cutoff=base.pvalue_cutoff,
        metadata=metadata,
        provenance=base.provenance,
    )


def _reference_factor(row: pd.Series) -> float:
    key = "|".join(
        str(row.get(column, ""))
        for column in ("source", "target", "pathway")
    )
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 7
    return 0.58 + 0.06 * bucket


def _write_selection(
    output_dir: Path,
    *,
    prefix: str,
    selection,
) -> None:
    selection.rows.to_csv(
        output_dir / f"{prefix}_rows.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    selection.contributions.to_csv(
        output_dir / f"{prefix}_contributions.tsv",
        sep="\t",
        index=False,
    )
    _write_json(
        output_dir / f"{prefix}_context.json",
        {
            "mark": selection.mark,
            "filters": selection.filters,
            "formula": selection.formula,
            "parent_results": selection.parent_results,
        },
    )


def _fresh_process_roundtrip(
    *,
    contrast_archive: Path,
    role_archive: Path,
    contrast_mark_id: str,
    role_mark_id: str,
) -> dict[str, object]:
    code = """
import json
import pyccc as pc
contrast = pc.DerivedTraceResult.from_file(r'{contrast_archive}')
roles = pc.CCCResult.from_file(r'{role_archive}')
a = contrast.trace(r'{contrast_mark_id}')
b = roles.trace(r'{role_mark_id}')
print(json.dumps({{
  "contrast_rows": len(a.rows),
  "contrast_parents": len(a.parent_results),
  "contrast_coefficients": sorted(a.contributions["coefficient"].unique().tolist()),
  "role_rows": len(b.rows),
  "role_contributions": len(b.contributions),
  "role_roles": sorted(b.contributions["role"].unique().tolist()),
}}))
""".format(
        contrast_archive=contrast_archive,
        role_archive=role_archive,
        contrast_mark_id=contrast_mark_id,
        role_mark_id=role_mark_id,
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    payload["pass"] = (
        payload["contrast_parents"] == 2
        and payload["contrast_coefficients"] == [-1.0, 1.0]
        and set(payload["role_roles"]) == {"incoming", "outgoing"}
        and payload["role_contributions"] >= payload["role_rows"]
    )
    return payload


def _artifact_manifest(output_dir: Path) -> pd.DataFrame:
    records = []
    for path in sorted(output_dir.iterdir()):
        if path.name == "artifact_manifest.tsv" or not path.is_file():
            continue
        records.append(
            {
                "artifact": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return pd.DataFrame(records)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def _write_readme(
    output_dir: Path,
    summary: dict[str, object],
) -> None:
    (output_dir / "README.md").write_text(
        f"""# Round-3 derived trace-view evidence

This directory tests trace schema 2 beyond direct single-result aggregates.
`condition_contrast.pyccc` contains {summary['contrast_source_rows']} exact
source-row copies from two independently fingerprinted parent results and a
signed `+1/-1` mapping. `signaling_roles.pyccc` preserves role fan-out, so an
autocrine row can contribute to one point as both outgoing and incoming.

The LS row table comes from the existing official human-skin analysis. The
second condition is a deterministic score-scaled software fixture; it is not
presented as a biological comparison. Its purpose is to make every signed
aggregate exactly replayable.

PDF/SVG artifacts have renderer-level mark identity and adjacent trace
sidecars. `fresh_process_roundtrip.json` verifies that both transformation
DAGs and contribution mappings remain traceable after archive restoration.
`traceability_coverage_matrix.tsv` states unsupported and partial surfaces
explicitly rather than generalizing these guarantees to heatmap, spatial,
report, or signaling-pattern marks.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
