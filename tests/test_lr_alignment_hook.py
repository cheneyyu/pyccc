"""Precomputed sequence evidence is applied only to the selected LR pairs."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import pyccc as pc
from pyccc.lr_alignment import LRAlignment, align_lr_sequences


class _Alignment:
    def __init__(self, species="toy"):
        self.species = species
        self.calls = []

    def annotate(self, frame, *, ligand_col, receptor_col):
        assert (ligand_col, receptor_col) == ("ligand", "receptor")
        self.calls.append(frame.copy())
        return frame.assign(alignment_label=frame[ligand_col] + "/" + frame[receptor_col])


@pytest.fixture
def prediction():
    genes = ["L1", "L2", "R1", "R2"]
    adata = AnnData(
        np.array([[4, 2, 0, 0], [5, 1, 0, 0], [0, 0, 3, 4], [0, 0, 4, 2]], dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}, index=["a", "b", "c", "d"]),
        var=pd.DataFrame(
            {"gene_id": genes, "aa": ["MCCCCCC", "MAAAAA", "MAVVVVVVVVVVVVV", "MYYYYY"]},
            index=["gene0", "gene1", "gene2", "gene3"],
        ),
    )
    options = dict(
        protein_sequence_key="aa",
        gene_id_key="gene_id",
        species_name="toy",
        model="heuristic",
        role_model=None,
        ligand_candidates=genes[:2],
        receptor_candidates=genes[2:],
        embedding_backend="hash",
        allow_fixture_models=True,
        density_prior=1.0,
        min_score=0.0,
        max_pairs=2,
        expression_min_fraction=0.0,
        annotate_nearest_reference=False,
    )
    return adata, options


def test_public_alignment_exports():
    assert pc.LRAlignment is LRAlignment
    assert pc.align_lr_sequences is align_lr_sequences
    assert {"LRAlignment", "align_lr_sequences"} <= set(pc.__all__)


def test_alignment_only_appends_to_final_pairs(prediction):
    adata, options = prediction
    original = pc.predict_lr_dbfree(adata, **options)
    alignment = _Alignment()
    db = pc.predict_lr_dbfree(adata, sequence_alignment=alignment, **options)

    assert len(alignment.calls) == 1
    assert len(original.interactions) == 2
    assert original.metadata["prediction_summary"].loc[0, "candidate_pair_count"] == 4
    assert "alignment_label" not in original.interactions
    pd.testing.assert_frame_equal(alignment.calls[0], original.interactions, check_exact=True)
    pd.testing.assert_frame_equal(
        db.interactions.drop(columns="alignment_label"), original.interactions, check_exact=True
    )
    assert db.interactions.alignment_label.equals(db.interactions.ligand + "/" + db.interactions.receptor)
    assert db.metadata.keys() == original.metadata.keys()
    pd.testing.assert_frame_equal(db.metadata["prediction_summary"], original.metadata["prediction_summary"])


def test_communication_forwards_alignment_without_changing_scores(prediction):
    adata, options = prediction
    kwargs = dict(groupby="cell_type", min_pct=0.0, return_lr_table=True, **options)
    baseline, _ = pc.compute_dbfree_communication(adata, **kwargs)
    alignment = _Alignment()
    result, db = pc.compute_dbfree_communication(adata, sequence_alignment=alignment, **kwargs)
    assert len(alignment.calls) == 1
    assert result.metadata["dbfree_lr_table"] is db
    assert "alignment_label" in db.interactions
    assert not result.interactions.empty
    # Trace hashes cover the entire annotated row, including new evidence.
    hashes = ["row_id", "row_instance_id", "row_content_hash"]
    common = baseline.interactions.columns.drop(hashes)
    pd.testing.assert_frame_equal(
        result.interactions[common], baseline.interactions[common], check_exact=True
    )
    for col in hashes:
        assert result.interactions[col].ne(baseline.interactions[col]).all()


@pytest.mark.parametrize("species", ["different_target", "", None])
def test_alignment_requires_matching_species(prediction, species):
    adata, options = prediction
    alignment = _Alignment(species)
    with pytest.raises(ValueError, match=r"sequence_alignment\.species.*species_name"):
        pc.predict_lr_dbfree(adata, sequence_alignment=alignment, **options)
    assert not alignment.calls


@pytest.mark.parametrize("problem", ["shuffle", "score", "drop"])
def test_alignment_cannot_modify_selected_pairs(prediction, problem):
    adata, options = prediction

    class InvalidAlignment(_Alignment):
        def annotate(self, frame, **kwargs):
            if problem == "shuffle":
                return frame.iloc[::-1].reset_index(drop=True)
            if problem == "drop":
                return frame.drop(columns="warning")
            frame["model_score"] = -1.0
            return frame

    with pytest.raises(ValueError, match="preserve selected LR rows"):
        pc.predict_lr_dbfree(adata, sequence_alignment=InvalidAlignment(), **options)
