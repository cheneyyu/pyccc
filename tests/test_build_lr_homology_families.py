from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pandas as pd


def _module():
    path = Path(__file__).parents[1] / "scripts" / "build_lr_homology_families.py"
    spec = importlib.util.spec_from_file_location("build_lr_homology_families", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_stable_family_ids_are_independent_of_assignment_order():
    module = _module()
    proteins = pd.DataFrame(
        {
            "species": ["s1", "s1", "s2"],
            "gene_id": ["A", "B", "A"],
            "protein_id": ["pA", "pB", "qA"],
            "protein_sequence": ["AAAA", "BBBB", "AAAA"],
        }
    )
    mapping = pd.DataFrame(
        {
            "internal_id": ["p0", "p1", "p2"],
            "species": ["s1", "s1", "s2"],
            "gene_id": ["A", "B", "A"],
            "protein_id": ["pA", "pB", "qA"],
        }
    )
    assignments = pd.DataFrame(
        {
            "representative_internal_id": ["p0", "p0", "p1"],
            "member_internal_id": ["p0", "p2", "p1"],
        }
    )
    first = module.stable_family_table(proteins, mapping, assignments)
    second = module.stable_family_table(
        proteins,
        mapping.sample(frac=1.0, random_state=2),
        assignments.sample(frac=1.0, random_state=3),
    )
    pd.testing.assert_frame_equal(first, second)
    homologs = first.loc[first["gene_id"].eq("A")]
    assert homologs["family_id"].nunique() == 1
    assert set(homologs["family_size"]) == {2}


def test_missing_mmseqs_members_are_explicit_singletons():
    module = _module()
    proteins = pd.DataFrame(
        {
            "species": ["s1", "s1"],
            "gene_id": ["A", "B"],
            "protein_id": ["pA", "pB"],
            "protein_sequence": ["AAAA", "BBBB"],
        }
    )
    mapping = pd.DataFrame(
        {
            "internal_id": ["p0", "p1"],
            "species": ["s1", "s1"],
            "gene_id": ["A", "B"],
            "protein_id": ["pA", "pB"],
        }
    )
    assignments = pd.DataFrame(
        {"representative_internal_id": ["p0"], "member_internal_id": ["p0"]}
    )
    output = module.stable_family_table(proteins, mapping, assignments)
    assert len(output) == 2
    assert set(output["family_size"]) == {1}
