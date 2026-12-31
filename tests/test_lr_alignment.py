"""Directed reference transfer with synthetic proteins and local BLAST+ only."""

import random
import shutil

import pandas as pd
import pytest

import pyccc as pc
from pyccc import _lr_blast
from pyccc.lr_alignment import _assemble


requires_blast = pytest.mark.skipif(
    not all(shutil.which(name) for name in ("blastp", "makeblastdb")),
    reason="local NCBI BLAST+ executables unavailable",
)


def _seq(seed):
    return "".join(random.Random(seed).choices("ACDEFGHIKLMNPQRSTVWY", k=130))


def _proteins(*genes):
    return pd.DataFrame({"gene_id": genes, "protein_sequence": [_seq(g) for g in genes]})


def _ref(pair_id="p", ligand="L", receptor="R", species="ref", resources="Atlas", **overrides):
    row = dict(
        pair_id=pair_id, species=species, ligand_gene=ligand, receptor_gene=receptor,
        ligand_sequence=_seq(ligand), receptor_sequence=_seq(receptor),
        support_resources=resources, directed=True, interaction_entity_class="protein_pair",
    )
    return {**row, **overrides}


def _hit(gene, target, species="ref", **overrides):
    row = dict(
        gene_id=gene, ref_species=species, ref_gene=target, identity_pct=100.0,
        query_cov_pct=100.0, subject_cov_pct=100.0, evalue=1e-30, bitscore=100.0,
    )
    return {**row, **overrides}


def _result(references, hits):
    genes = sorted({h["gene_id"] for h in hits})
    q, r, _ = _lr_blast.prepare(_proteins(*genes), pd.DataFrame(references))
    return _assemble(q, r, pd.DataFrame(hits), species="toy", version="fixture")


def _annotate(result, *pairs):
    return result.annotate(pd.DataFrame(pairs, columns=["ligand_gene", "receptor_gene"]))


@requires_blast
def test_real_blast_keeps_labels_direction_and_duplicate_candidates():
    # Headers containing spaces, Unicode or pipes must never become BLAST identifiers.
    q = _proteins("L α", "R|2", "other")
    q["protein_sequence"] = [_seq(1), _seq(2), _seq(3)]
    q.loc[3] = ["L α", _seq(1).lower() + "*"]
    r = pd.DataFrame([_ref(ligand_sequence=_seq(1), receptor_sequence=_seq(2))])
    input_q, input_r = q.copy(), r.copy()
    result = pc.align_lr_sequences(q, r, species="toy", threads=1, max_evalue=1e-20)
    pd.testing.assert_frame_equal(q, input_q)
    pd.testing.assert_frame_equal(r, input_r)
    assert isinstance(result, pc.LRAlignment)
    assert "blastp" in result.metadata["blast_version"].lower()
    assert result.metadata["n_query"] == 3
    assert result.metadata["n_reference"] == 1
    assert set(zip(result.hits.gene_id, result.hits.ref_gene)) == {("L α", "L"), ("R|2", "R")}
    assert result.hits.passes.all()
    assert result.templates.alignment_score.tolist() == [1.0]
    pairs = pd.DataFrame(
        {
            "ligand": ["L α", "R|2", "other", "L α", "missing", "other"],
            "receptor": ["R|2", "L α", "R|2", "R|2", "R|2", "other"],
            "model_score": [0.6, 0.7, 0.9, 0.2, 0.1, 0.8],
        },
        index=[7, 3, 9, 7, 0, 2],
    )
    original = pairs.copy()
    annotated = result.annotate(pairs, ligand_col="ligand", receptor_col="receptor")
    pd.testing.assert_frame_equal(original, pairs)
    pd.testing.assert_frame_equal(original, annotated[pairs.columns])
    assert annotated.lr_sequence_status.tolist() == [
        "aligned_pair", "neither_role", "one_role", "aligned_pair", "missing_sequence", "neither_role",
    ]
    assert annotated.lr_n_templates.tolist() == [1, 0, 0, 1, 0, 0]
    assert annotated.lr_reverse_match.tolist() == [False, True, False, False, False, False]
    assert not annotated.lr_in_catalog.any()
    assert not annotated.lr_query_complete.iloc[4]


@requires_blast
def test_real_empty_blast_separates_catalog_membership_from_sequence_support():
    q = _proteins("L", "R")
    q["protein_sequence"] = [_seq(1), _seq(2)]
    r = pd.DataFrame([_ref(species="Toy", ligand_sequence=_seq(3), receptor_sequence=_seq(4))])
    result = pc.align_lr_sequences(q, r, species="toy", max_evalue=1e-20)
    assert result.hits.empty and result.templates.empty and result.summary.empty
    view = _annotate(result, ("L", "R"), ("R", "L"))
    assert view.lr_in_catalog.tolist() == [True, False]
    assert view.lr_catalog_resources.tolist() == ["Atlas", ""]
    assert view.lr_query_complete.all()
    assert view.lr_sequence_status.eq("neither_role").all()
    assert view.lr_alignment_score.isna().all()
    assert (view[["lr_n_templates", "lr_n_species", "lr_n_resources"]] == 0).all().all()


@requires_blast
def test_real_partial_hits_have_separate_query_and_subject_coverage():
    q = _proteins("short", "long")
    q["protein_sequence"] = [_seq(1)[:65], _seq(2)]
    r = pd.DataFrame([_ref(ligand_sequence=_seq(1), receptor_sequence=_seq(2)[:65])])
    result = pc.align_lr_sequences(q, r, species="toy", min_coverage=70, max_evalue=1e-10)
    hits = result.hits.set_index("gene_id")
    assert hits.loc["short", ["query_cov_pct", "subject_cov_pct"]].tolist() == [100.0, 50.0]
    assert hits.loc["long", ["query_cov_pct", "subject_cov_pct"]].tolist() == [50.0, 100.0]
    assert not hits.passes.any()
    assert result.summary.empty


def test_endpoints_must_belong_to_the_same_directed_reference_record():
    refs = [
        _ref("a", species="sp1", resources="X"),
        _ref("b", species="sp2", resources="Y"),
        _ref("c", "L2", "R2", species="sp1", resources="Z"),
    ]
    hits = [_hit("ql", "L", "sp1"), _hit("qr", "R", "sp1"),
            _hit("other_species", "R", "sp2"), _hit("other_record", "R2", "sp1")]
    result = _result(refs, hits)
    assert result.templates.ref_pair_id.tolist() == ["a"]
    view = _annotate(result, ("ql", "other_species"), ("ql", "other_record"), ("qr", "ql"), ("ql", "qr"))
    assert view.lr_sequence_status.tolist() == ["both_unlinked", "both_unlinked", "neither_role", "aligned_pair"]
    assert view.lr_reverse_match.tolist() == [False, False, True, False]
    assert view.lr_all_resources.iloc[-1] == "X"


def test_same_species_exact_ids_precede_a_stronger_cross_species_match():
    refs = [_ref("a", species="other", resources="Z;B"), _ref("z", species="Toy", resources="B;A")]
    hits = [
        _hit("L", "L", "toy", identity_pct=81, query_cov_pct=80),
        _hit("R", "R", "toy", identity_pct=90, subject_cov_pct=90),
        _hit("L", "L", "other"), _hit("R", "R", "other"),
        _hit("similar_L", "L", "other", identity_pct=77),
    ]
    result = _result(refs, hits)
    rows = _annotate(result, ("L", "R"), ("similar_L", "R"))
    assert rows.lr_in_catalog.tolist() == [True, False]
    assert rows.lr_catalog_resources.tolist() == ["A;B", ""]
    assert rows.lr_ref_pair_id.tolist() == ["z", "a"]
    assert rows.lr_n_templates.tolist() == [2, 1]
    assert rows.lr_n_species.tolist() == [2, 1]
    assert rows.lr_n_resources.tolist() == [3, 2]
    assert rows.lr_all_resources.tolist() == ["A;B;Z", "B;Z"]
    assert rows.lr_alignment_score.tolist() == pytest.approx([0.81 * 0.80, 0.77])
    assert result.templates.same_ids.tolist() == [True, False, False]
    pd.testing.assert_frame_equal(result.summary, _result(refs[::-1], hits[::-1]).summary)


def test_a_single_query_cannot_fill_both_roles_unless_reference_is_a_self_pair():
    result = _result([_ref("different"), _ref("self", "S", "S")],
                     [_hit("x", "L"), _hit("x", "R"), _hit("y", "S")])
    assert result.templates.ref_pair_id.tolist() == ["self"]
    view = _annotate(result, ("x", "x"), ("y", "y"))
    assert view.lr_sequence_status.tolist() == ["both_unlinked", "aligned_pair"]
    assert not view.lr_reverse_match.any()


@pytest.mark.parametrize("metric,value", [
    ("identity_pct", 29.99), ("query_cov_pct", 69.99), ("subject_cov_pct", 69.99), ("evalue", 1.01e-5),
])
def test_inclusive_thresholds_and_both_endpoint_requirements(metric, value):
    boundary = dict(identity_pct=30, query_cov_pct=70, subject_cov_pct=70, evalue=1e-5)
    hits = [_hit("l", "L", **boundary), _hit("r", "R", **boundary),
            _hit("bad_l", "L", **{metric: value}), _hit("bad_r", "R", **{metric: value})]
    result = _result([_ref()], hits)
    assert result.hits.passes.tolist() == [True, True, False, False]
    assert result.summary.lr_alignment_score.tolist() == pytest.approx([0.21])
    assert _annotate(result, ("l", "bad_r"), ("bad_l", "r")).lr_sequence_status.eq("one_role").all()


@pytest.mark.parametrize("change", [
    {"directed": False}, {"interaction_entity_class": "protein_complex"},
    {"support_resources": ""}, {"ligand_sequence": "ABC*DEF"}, {"receptor_sequence": "ABC-DEF"},
])
def test_invalid_reference_rejected_before_search(change):
    with pytest.raises(ValueError):
        pc.align_lr_sequences(_proteins("L", "R"), pd.DataFrame([_ref(**change)]), species="toy")


def test_reject_ambiguous_isoforms_mixed_queries_and_duplicate_pair_ids():
    q = _proteins("L", "R")
    r = pd.DataFrame([_ref()])
    with pytest.raises(ValueError, match="isoform"):
        pc.align_lr_sequences(q.assign(gene_id="L"), r, species="toy")
    with pytest.raises(ValueError, match="one query species"):
        pc.align_lr_sequences(q.assign(species=["toy", "other"]), r, species="toy")
    with pytest.raises(ValueError, match="pair_id"):
        pc.align_lr_sequences(q, pd.concat([r, r]), species="toy")
    with pytest.raises(ValueError, match="Conflicting reference"):
        pc.align_lr_sequences(q, pd.DataFrame([_ref(), _ref("p2", receptor_sequence=_seq(8))]), species="toy")


def test_annotation_rejects_ambiguous_columns_collisions_missing_ids_and_mixed_species():
    result = _result([_ref()], [_hit("l", "L"), _hit("r", "R")])
    pairs = pd.DataFrame({"ligand_gene": ["l"], "receptor_gene": ["r"]})
    for invalid in (pairs.assign(lr_alignment_score=0.5), pairs.assign(species="other"),
                    pairs.assign(ligand_gene=None), pairs.assign(receptor_gene=" "),
                    pd.concat([pairs, pairs[["ligand_gene"]]], axis=1)):
        with pytest.raises(ValueError):
            result.annotate(invalid)


def test_missing_blast_reports_the_local_dependency(monkeypatch):
    monkeypatch.setattr(_lr_blast.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="BLAST"):
        pc.align_lr_sequences(_proteins("L", "R"), pd.DataFrame([_ref()]), species="toy")


@requires_blast
def test_real_tied_proteins_retain_templates_but_cannot_claim_a_unique_best_match():
    q = _proteins("a", "b")
    q["protein_sequence"] = [_seq(1), _seq(2)]
    refs = pd.DataFrame([
        _ref(key, ligand, ligand_sequence=_seq(1), receptor_sequence=_seq(2), fit_overlap=False)
        for key, ligand in [("second", "L2"), ("first", "L1")]
    ])
    result = pc.align_lr_sequences(q, refs, species="toy", max_evalue=1e-20)
    assert result.hits.query("gene_id == 'a'").unique_best.tolist() == [False, False]
    assert result.templates.ref_pair_id.tolist() == ["first", "second"]
    row = _annotate(result, ("a", "b")).iloc[0]
    assert row.lr_sequence_status == "aligned_pair"
    assert row.lr_n_templates == 2
    assert not row.lr_both_best and not row.lr_best_unseen


def test_best_hit_is_per_species_among_passing_proteins_before_role_assignment():
    refs = [_ref("primary", fit_overlap=False), _ref("alternate", "L2", "R2", fit_overlap=True),
            _ref("other", species="elsewhere", fit_overlap=True)]
    hits = [
        _hit("a", "L", bitscore=95), _hit("a", "R2", bitscore=99),
        _hit("b", "L", bitscore=88), _hit("b", "L2", bitscore=120, subject_cov_pct=25),
        _hit("b", "L", "elsewhere", bitscore=200), _hit("r", "R"),
    ]
    result = _result(refs, hits)
    assert result.hits.unique_best.tolist() == [False, True, True, False, True, True]
    rows = _annotate(result, ("a", "r"), ("b", "r"))
    assert rows.lr_sequence_status.eq("aligned_pair").all()
    assert rows.lr_both_best.tolist() == [False, True]
    assert rows.lr_best_unseen.tolist() == [False, True]


def test_fit_overlap_is_distinct_from_query_catalog_membership():
    hits = [_hit("L", "L", "toy"), _hit("R", "R", "toy")]
    for overlap, unseen in [("True", False), ("0", True)]:
        result = _result([_ref(species="toy", fit_overlap=overlap)], hits)
        row = _annotate(result, ("L", "R")).iloc[0]
        assert row.lr_in_catalog and row.lr_both_best
        assert bool(row.lr_best_unseen) == unseen
    unknown = _result([_ref(species="toy")], hits)
    assert pd.isna(_annotate(unknown, ("L", "R")).lr_best_unseen.iloc[0])
    with pytest.raises(ValueError, match="fit_overlap"):
        _result([_ref(species="toy", fit_overlap="unspecified")], hits)


@pytest.mark.parametrize("option", [
    {"threads": 0}, {"threads": True}, {"min_identity": -1}, {"min_coverage": 101},
    {"min_identity": float("nan")}, {"max_evalue": 0}, {"max_evalue": float("inf")},
])
def test_invalid_search_options_fail_before_invoking_blast(option):
    with pytest.raises(ValueError):
        pc.align_lr_sequences(_proteins("L", "R"), pd.DataFrame([_ref()]), species="toy", **option)


@pytest.mark.parametrize("resources", [";", "; ;", " ;  ; "])
def test_separator_only_support_resources_rejected(resources):
    with pytest.raises(ValueError, match="support_resources"):
        pc.align_lr_sequences(_proteins("L", "R"), pd.DataFrame([_ref(resources=resources)]), species="toy")


def test_bidirectional_matches_preserve_each_direction_rank_and_prior_row_order():
    refs = [_ref("forward", "A", "B", resources="F"), _ref("reverse", "B", "A", resources="R")]
    result = _result(refs, [_hit("a", "A"), _hit("b", "B")])
    candidates = pd.DataFrame(
        {"ligand_gene": ["b", "a", "b"], "receptor_gene": ["a", "b", "a"],
         "model_score": [0.9, 0.8, 0.3], "density_rank": [1, 2, 3]},
        index=[7, 1, 7],
    )
    original = candidates.copy()
    annotated = result.annotate(candidates)
    pd.testing.assert_frame_equal(annotated[original.columns], original, check_exact=True)
    assert annotated.lr_reverse_match.all()
    assert annotated.lr_ref_pair_id.tolist() == ["reverse", "forward", "reverse"]
    assert annotated.lr_all_resources.tolist() == ["R", "F", "R"]
    assert annotated.lr_n_templates.eq(1).all()
