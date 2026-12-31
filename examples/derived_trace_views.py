"""Minimal signed-contrast and signaling-role trace example."""

from pathlib import Path

import pandas as pd

import pyccc
import pyccc.plotting as plotting


def result(condition: str, values: list[float]) -> pyccc.CCCResult:
    return pyccc.CCCResult(
        interactions=pd.DataFrame(
            {
                "source": ["fibroblast", "fibroblast", "myeloid"],
                "target": ["myeloid", "fibroblast", "fibroblast"],
                "ligand": ["L1", "L2", "L3"],
                "receptor": ["R1", "R2", "R3"],
                "pathway": ["P1", "P1", "P2"],
                "prob": values,
                "pvalue": [0.01, 0.02, 0.03],
            }
        ),
        groupby="cell_type",
        groups=["fibroblast", "myeloid"],
        condition=condition,
    )


treated = result("treated", [2.0, 1.0, 0.5])
control = result("control", [1.0, 0.25, 0.75])

contrast = pyccc.prepare_condition_contrast(treated, control)
contrast_axis = pyccc.plot_condition_contrast(contrast)
contrast_mark = contrast.marks.query(
    "source == 'fibroblast' and target == 'myeloid'"
).iloc[0]["mark_id"]
print(contrast.trace(contrast_mark).contributions)

role_view = pyccc.prepare_signaling_roles(treated)
role_axis = pyccc.plot_signaling_roles(treated, role_view)
role_mark = role_view.marks.query(
    "group == 'fibroblast' and pathway == 'P1'"
).iloc[0]["mark_id"]
print(treated.trace(role_mark).contributions)

output = Path("derived-trace-example")
output.mkdir(exist_ok=True)
contrast.to_file(output / "condition_contrast.pyccc")
treated.to_file(output / "signaling_roles.pyccc")
plotting.save_figure(
    contrast_axis.figure,
    output / "condition_contrast.pdf",
    also_svg=True,
)
plotting.save_figure(
    role_axis.figure,
    output / "signaling_roles.pdf",
    also_svg=True,
)
