"""Opt-in v3 scoring, calibration isolation, and v2 serialization regressions."""
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from pyccc.lr_metric import PairMetricConfig, ProteinPairRanker
from test_lr_metric import _toy_tables


def _tables():
    pairs, embeddings = _toy_tables()
    pairs["ligand_family"] = pairs.ligand_gene
    pairs["receptor_family"] = pairs.receptor_gene
    return pairs, embeddings


def _oof():
    logits = np.tile(np.linspace(-4, 4, 30), 3)
    labels = np.tile(([0] * 12 + [1, 0] * 3 + [1] * 12), 3)
    return pd.DataFrame(dict(compatibility_logit=logits, label=labels,
                             fold=np.repeat([0, 1, 2], 30), is_oof=True))


@pytest.mark.parametrize("architecture", ["sym_residual", "canonical_residual", "sym_ensemble"])
def test_v3_swap_batch_reload_and_localization(tmp_path, architecture):
    pytest.importorskip("torch")
    pairs, emb = _tables()
    model = ProteinPairRanker(PairMetricConfig(architecture=architecture, hidden_dim=8, epochs=2,
                                              independent_direction=True, calibrate=True))
    model.fit(pairs, emb, background_pairs=pairs.iloc[:10])
    with pytest.raises(ValueError, match="OOF"):
        model.predict(pairs, emb)
    model.fit_calibrator(_oof())
    fwd = model.predict(pairs, emb)
    rev = pairs.rename(columns={"ligand_gene": "receptor_gene", "receptor_gene": "ligand_gene"})
    reverse = model.predict(rev, emb, batch_size=3)
    np.testing.assert_allclose(fwd.compatibility_logit, reverse.compatibility_logit, atol=1e-6)
    np.testing.assert_allclose(fwd.direction_score + reverse.direction_score, 1, atol=1e-12)
    loc = pd.DataFrame(dict(ligand_role_score=np.linspace(0, 1, len(pairs)), receptor_role_score=0.5))
    scored = model.predict(pairs, emb, localization_scores=loc)
    np.testing.assert_allclose(scored.raw_score, expit(scored.compatibility_logit), atol=1e-7)
    np.testing.assert_allclose(scored.candidate_score, scored.model_score * loc.ligand_role_score * 0.5)
    model.save(tmp_path / "v3.joblib")
    loaded = ProteinPairRanker.load(tmp_path / "v3.joblib")
    order = pairs.sample(frac=1, random_state=4)
    after = loaded.predict(order, emb, batch_size=3).sort_index()
    np.testing.assert_allclose(fwd.model_score, after.model_score, atol=1e-6)
    np.testing.assert_allclose(fwd.direction_score, after.direction_score, atol=1e-12)
    if architecture == "sym_ensemble":
        assert len(loaded.members) == 4
        assert loaded.members[2].config.background_loss_weight == 0.25
        assert loaded.members[3].config.family_balance_power == 0.5
    if architecture == "canonical_residual":
        loaded.network.canonical_direction.zero_()
        a = loaded.predict(pairs, emb)
        b = loaded.predict(rev, emb)
        np.testing.assert_array_equal(a.compatibility_logit, b.compatibility_logit)


@pytest.mark.parametrize("architecture", ["mlp", "sym_residual"])
def test_independent_direction_does_not_update_compatibility(architecture):
    pytest.importorskip("torch")
    pairs, emb = _tables()
    # Both opt-in variants must preserve even the original v2 MLP RNG stream.
    base = ProteinPairRanker(PairMetricConfig(architecture=architecture, hidden_dim=8, epochs=2, direction_weight=0)).fit(pairs, emb)
    independent = ProteinPairRanker(PairMetricConfig(architecture=architecture, hidden_dim=8, epochs=2,
                                                    independent_direction=True)).fit(pairs, emb)
    for key, value in base.network.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), independent.network.state_dict()[key].numpy())
    assert np.isfinite(independent.predict(pairs, emb).direction_score).all()


def test_crossfit_does_not_use_held_groups_labels():
    oof = _oof()
    model = ProteinPairRanker(PairMetricConfig(calibrate=True))
    before = model.fit_calibrator(oof)
    changed = oof.copy()
    changed.loc[[0, 29], "label"] = 1 - changed.loc[[0, 29], "label"]
    after = model.fit_calibrator(changed)
    np.testing.assert_array_equal(before.loc[oof.fold.eq(0), "model_score"], after.loc[oof.fold.eq(0), "model_score"])
    with pytest.raises(ValueError, match="OOF"):
        model.fit_calibrator(oof.drop(columns="is_oof"))
    with pytest.raises(ValueError, match="three"):
        model.fit_calibrator(oof.loc[oof.fold.ne(2)])


def test_crossfit_recomposes_candidate_score_after_calibration():
    oof = _oof().assign(eligibility_score=0.4, candidate_score=0.99)
    model = ProteinPairRanker(PairMetricConfig(calibrate=True))
    after = model.fit_calibrator(oof)
    np.testing.assert_allclose(after.candidate_score, after.model_score * after.eligibility_score)


def test_explicit_localization_identity_mismatch_is_rejected():
    pytest.importorskip("torch")
    pairs, emb = _tables()
    model = ProteinPairRanker(PairMetricConfig(architecture="sym_residual", hidden_dim=8, epochs=1)).fit(pairs, emb)
    loc = pairs.iloc[::-1].assign(ligand_role_score=0.8, receptor_role_score=0.5)
    with pytest.raises(ValueError, match="row-aligned"):
        model.predict(pairs, emb, localization_scores=loc)


def test_detailed_localization_scores_use_natural_role_product():
    pytest.importorskip("torch")
    pairs, emb = _tables()
    model = ProteinPairRanker(PairMetricConfig(architecture="sym_residual", hidden_dim=8, epochs=1)).fit(pairs, emb)
    loc = pairs.assign(ligand_secreted_localization_score=0.8, ligand_surface_localization_score=0.3,
                       receptor_surface_localization_score=0.5)
    prediction = model.predict(pairs, emb, localization_scores=loc)
    np.testing.assert_allclose(prediction.eligibility_score, 0.4)
    np.testing.assert_allclose(prediction.candidate_score, prediction.model_score * 0.4)
    loc["ligand_secreted_localization_score"] = -0.1
    with pytest.raises(ValueError, match="Localization scores"):
        model.predict(pairs, emb, localization_scores=loc)


@pytest.mark.parametrize("architecture", [pytest.param("tree", marks=pytest.mark.predict), "bilinear", "mlp"])
def test_legacy_v2_dictionary_loads_without_new_fields(tmp_path, architecture):
    pytest.importorskip("lightgbm" if architecture == "tree" else "torch")
    pairs, emb = _tables()
    cfg = PairMetricConfig(architecture=architecture, hidden_dim=8, epochs=2, trees=10, direction_weight=0)
    model = ProteinPairRanker(cfg).fit(pairs, emb)
    state = model._state()
    original = {"architecture", "hidden_dim", "pca_components", "epochs", "learning_rate", "weight_decay",
                "dropout", "direction_weight", "trees", "seed"}
    state["config"] = {k: v for k, v in asdict(cfg).items() if k in original}
    for key in ("format_version", "members", "direction_coefficient", "calibration"):
        state.pop(key)
    joblib.dump(state, tmp_path / "v2.joblib")
    loaded = ProteinPairRanker.load(tmp_path / "v2.joblib")
    pd.testing.assert_frame_equal(model.predict(pairs, emb), loaded.predict(pairs, emb))


def test_v3_requires_explicit_background_and_complete_families():
    pytest.importorskip("torch")
    pairs, emb = _tables()
    model = ProteinPairRanker(PairMetricConfig(architecture="sym_ensemble", hidden_dim=8, epochs=1))
    with pytest.raises(ValueError, match="background_pairs"):
        model.fit(pairs, emb)
    model = ProteinPairRanker(PairMetricConfig(architecture="sym_residual", family_balance_power=0.5))
    with pytest.raises(ValueError, match="Family balancing"):
        model.fit(pairs.drop(columns="ligand_family"), emb)


def test_v3_workflow_preserves_separate_scores_and_default_prior():
    pytest.importorskip("torch")
    from pyccc.lr_metric_workflow import score_metric_candidates

    pairs, emb = _tables()
    model = ProteinPairRanker(PairMetricConfig(architecture="sym_residual", hidden_dim=8, epochs=1,
                                              independent_direction=True, calibrate=True)).fit(pairs, emb)
    model.fit_calibrator(_oof())
    pairs = pairs.assign(ligand_role_score=0.8, receptor_role_score=0.5)
    direct = model.predict(pairs, emb)
    workflow = score_metric_candidates(pairs, emb, model=model)
    for column in ("raw_score", "model_score", "compatibility_logit", "direction_score", "candidate_score", "eligibility_score"):
        np.testing.assert_allclose(workflow[column], direct[column])
    np.testing.assert_allclose(workflow.candidate_score, workflow.model_score * 0.4)


def test_v3_ccc_does_not_apply_candidate_and_compatibility_twice():
    pytest.importorskip("torch")
    from pyccc.lr_metric_workflow import compute_metric_communication, score_metric_candidates
    from test_lr_metric_workflow import _toy_adata, _toy_embeddings, _toy_training_pairs

    pairs, emb = _toy_training_pairs(), _toy_embeddings()
    model = ProteinPairRanker(PairMetricConfig(architecture="sym_residual", hidden_dim=8, epochs=1,
                                              independent_direction=True, calibrate=True)).fit(pairs, emb)
    model.fit_calibrator(_oof())
    candidates = pd.DataFrame(dict(species=["sp", "sp"], ligand_gene=["L1", "L2"],
                                   receptor_gene=["R1", "R2"], ligand_role_score=0.5, receptor_role_score=0.5))
    scored = score_metric_candidates(candidates, emb, model=model)
    result = compute_metric_communication(_toy_adata(), "cell_type", scored, min_pct=0, aggregate="mean")
    edges = result.interactions.query("source == 'A' and target == 'B'").set_index("ligand")
    expected = scored.set_index("ligand").loc[edges.index, "model_score"].to_numpy()
    np.testing.assert_allclose(edges.lr_prior_score, expected)
    np.testing.assert_allclose(edges.communication_score, edges.expression_score * expected)
    np.testing.assert_allclose(scored.candidate_score, scored.model_score * 0.25)
