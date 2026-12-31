"""Sequence-only ligand/receptor compatibility learning on cached protein embeddings.

Compatibility and annotation direction are separate tasks. Scores are ranking
scores, not probabilities of biochemical binding. No LR lookup is used at
prediction time; species/gene columns only identify the supplied embeddings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class PairMetricConfig:
    architecture: str = "bilinear"
    hidden_dim: int = 128
    pca_components: int = 128
    epochs: int = 60
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    dropout: float = 0.2
    direction_weight: float = 0.2
    trees: int = 350
    seed: int = 0
    # Opt-in v3 features. The original v2 initialization/training path is intact.
    independent_direction: bool = False
    direction_regularization_C: float = 0.1
    positive_class_weight: float | None = None
    label_smoothing: float | None = None
    background_loss_weight: float = 0.0
    family_balance_power: float = 0.0
    calibrate: bool = False


def _residual_network(config: PairMetricConfig, dimension: int):
    """The development-selected v3 network; no shared direction objective."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResidualNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            h = config.hidden_dim
            self.canonical = config.architecture == "canonical_residual"
            if self.canonical:
                self.register_buffer("canonical_direction", torch.zeros(dimension))
            self.encoder = nn.Sequential(nn.Linear(dimension, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(config.dropout))
            self.head = nn.Sequential(nn.Linear(h * (4 if self.canonical else 3), h), nn.GELU(),
                                      nn.Dropout(config.dropout), nn.Linear(h, 1))
            self.a = nn.Linear(h, h, bias=False)
            self.b = nn.Linear(h, h, bias=False)
            self.logscale = nn.Parameter(torch.tensor(np.log(4.0), dtype=torch.float32))

        def forward(self, x, y):
            if self.canonical:
                delta = ((x - y) * self.canonical_direction).sum(-1)
                flip, ties = delta < 0, delta == 0
                if ties.any():
                    tx, ty = x[ties], y[ties]
                    first = (tx != ty).to(torch.int32).argmax(-1, keepdim=True)
                    flip[ties] = tx.gather(-1, first).squeeze(-1) < ty.gather(-1, first).squeeze(-1)
                x, y = torch.where(flip[:, None], y, x), torch.where(flip[:, None], x, y)
            a, b = self.encoder(x), self.encoder(y)
            features = [a, b, abs(a - b), a * b] if self.canonical else [a + b, abs(a - b), a * b]
            score = self.head(torch.cat(features, -1)).squeeze(-1)
            residual = (F.normalize(self.a(a), dim=-1) * F.normalize(self.b(b), dim=-1)).sum(-1)
            if not self.canonical:
                reverse = (F.normalize(self.a(b), dim=-1) * F.normalize(self.b(a), dim=-1)).sum(-1)
                residual = (residual + reverse) * 0.5
            return score + self.logscale.exp().clamp(max=30) * residual

    return ResidualNetwork()


def _network(config: PairMetricConfig, dimension: int):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class PairNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            h = config.hidden_dim
            self.encoder = nn.Sequential(nn.Linear(dimension, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(config.dropout))
            self.direction = nn.Linear(h, 1, bias=False)
            if config.architecture == "bilinear":
                self.left = nn.Linear(h, h, bias=False)
                self.right = nn.Linear(h, h, bias=False)
                self.log_scale = nn.Parameter(torch.tensor(np.log(8.0), dtype=torch.float32))
                self.bias = nn.Parameter(torch.zeros(()))
            else:
                self.pair_head = nn.Sequential(nn.Linear(h * 4, h), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(h, 1))

        def forward(self, ligand, receptor):
            left, right = self.encoder(ligand), self.encoder(receptor)
            direction = self.direction(left).squeeze(-1) - self.direction(right).squeeze(-1)
            if config.architecture == "bilinear":
                a, b = F.normalize(self.left(left), dim=-1), F.normalize(self.right(right), dim=-1)
                compatibility = (a * b).sum(-1) * self.log_scale.exp().clamp(max=50) + self.bias
            else:
                compatibility = self.pair_head(torch.cat([left, right, abs(left - right), left * right], -1)).squeeze(-1)
            return compatibility, direction

    return PairNetwork()


class ProteinPairRanker:
    """Fit reusable compatibility and direction heads on sequence embeddings."""

    def __init__(self, config: PairMetricConfig | None = None):
        self.config = config or PairMetricConfig()
        if self.config.architecture not in {"tree", "bilinear", "mlp", "sym_residual", "canonical_residual", "sym_ensemble"}:
            raise ValueError("Unknown pair-metric architecture")
        if self.config.label_smoothing is not None and not 0 <= self.config.label_smoothing < 1:
            raise ValueError("label_smoothing must be in [0, 1)")
        if self.config.positive_class_weight is not None and (not np.isfinite(self.config.positive_class_weight) or self.config.positive_class_weight <= 0):
            raise ValueError("positive_class_weight must be positive")
        if not np.isfinite(self.config.direction_regularization_C) or self.config.direction_regularization_C <= 0:
            raise ValueError("direction_regularization_C must be positive")
        if (not np.isfinite(self.config.background_loss_weight) or not np.isfinite(self.config.family_balance_power)
                or self.config.background_loss_weight < 0 or self.config.family_balance_power < 0):
            raise ValueError("Background and family weights must be nonnegative")
        self.pca = None
        self.network = None
        self.tree = None
        self.direction_tree = None
        self.history = []
        self.members = []
        self.direction_coefficient = None
        self.calibration = None

    @staticmethod
    def _arrays(pairs: pd.DataFrame, embeddings: pd.DataFrame):
        required = {"species", "gene_id", "embedding"}
        if not required.issubset(embeddings):
            raise ValueError(f"Embedding table requires {sorted(required)}")
        keys = list(zip(embeddings.species.astype(str), embeddings.gene_id.astype(str)))
        if len(keys) != len(set(keys)):
            raise ValueError("Embedding species/gene identities must be unique")
        lookup = dict(zip(keys, range(len(keys))))
        matrix = np.vstack(embeddings.embedding).astype(np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError("Embeddings must be finite")
        left, right = [], []
        for row in pairs.itertuples(index=False):
            left.append(lookup[(str(row.species), str(row.ligand_gene))])
            right.append(lookup[(str(row.species), str(row.receptor_gene))])
        return matrix, np.asarray(left, dtype=int), np.asarray(right, dtype=int)

    @staticmethod
    def _pair_features(left, right):
        cosine = (left * right).sum(-1) / np.maximum(np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-8)
        return np.column_stack([left, right, abs(left - right), left * right, cosine]).astype(np.float32)

    def fit(self, pairs: pd.DataFrame, embeddings: pd.DataFrame, *, known_positive_keys=None,
            background_pairs: pd.DataFrame | None = None, device="cpu"):
        """Fit using observed directed annotations, not a reverse-expanded blacklist.

        ``known_positive_keys`` disambiguates genuinely bidirectional annotations
        for the direction objective. Negative-sampling exclusions belong upstream.
        """
        matrix, li, ri = self._arrays(pairs, embeddings)
        self.pca = self.network = self.tree = self.direction_tree = None
        self.history = []
        self.members = []
        self.direction_coefficient = self.calibration = None
        unique = np.unique(np.r_[li, ri])
        self.dimension = matrix.shape[1]
        self.mean = matrix[unique].mean(0)
        self.scale = np.maximum(matrix[unique].std(0), 0.05)
        self.embedding_contract = {
            key: sorted(embeddings[key].dropna().astype(str).unique().tolist())
            for key in ("model_name", "model_revision", "model_weight_sha256", "pooling") if key in embeddings
        }
        y = pairs.label.to_numpy(dtype=np.float32)
        if set(np.unique(y)) != {0.0, 1.0}:
            raise ValueError("Both positive and unlabelled training examples are required")
        known = set(known_positive_keys if known_positive_keys is not None else
                    pairs.loc[pairs.label.eq(1), ["species", "ligand_gene", "receptor_gene"]].itertuples(index=False, name=None))
        directed = np.asarray([r.label == 1 and (r.species, r.receptor_gene, r.ligand_gene) not in known for r in pairs.itertuples()])
        v3 = self.config.architecture in {"sym_residual", "canonical_residual", "sym_ensemble"}
        needs_direction = self.config.independent_direction or self.config.architecture in {"canonical_residual", "sym_ensemble"}
        if (needs_direction or (self.config.direction_weight and not v3)) and not directed.any():
            raise ValueError("Direction supervision requires unambiguous directed positives; "
                              "known_positive_keys must not be a reverse-expanded blacklist")
        if needs_direction:
            from sklearn.linear_model import LogisticRegression
            z = (matrix - self.mean) / self.scale
            difference = z[li[directed]] - z[ri[directed]]
            head = LogisticRegression(C=self.config.direction_regularization_C, fit_intercept=False, max_iter=2000)
            head.fit(np.r_[difference, -difference], np.r_[np.ones(len(difference)), np.zeros(len(difference))])
            self.direction_coefficient = head.coef_[0]
        if self.config.architecture == "sym_ensemble":
            # Frozen same-seed architecture ensemble, not a seed ensemble.
            base = replace(self.config, calibrate=False, independent_direction=False, direction_weight=0.0)
            configs = [
                replace(base, architecture="canonical_residual", dropout=0.3, label_smoothing=0.05,
                        background_loss_weight=0.0, family_balance_power=0.0),
                replace(base, architecture="sym_residual", dropout=0.2, label_smoothing=0.05,
                        background_loss_weight=0.0, family_balance_power=0.0),
                replace(base, architecture="sym_residual", dropout=0.2, label_smoothing=0.05,
                        background_loss_weight=0.25, family_balance_power=0.0),
                replace(base, architecture="sym_residual", dropout=0.3, label_smoothing=0.05,
                        learning_rate=0.0005, background_loss_weight=0.0, family_balance_power=0.5),
            ]
            for config in configs:
                member = ProteinPairRanker(config).fit(pairs, embeddings, known_positive_keys=known,
                                                       background_pairs=background_pairs, device=device)
                self.members.append(member)
            self.history = [{"member": i, "epochs": member.history} for i, member in enumerate(self.members)]
            return self
        if v3:
            return self._fit_residual(pairs, matrix, li, ri, y, embeddings, background_pairs, device)
        if self.config.architecture == "tree":
            from lightgbm import LGBMClassifier
            z = matrix
            if self.config.pca_components:
                self.pca = PCA(n_components=min(self.config.pca_components, self.dimension, len(unique) - 1), random_state=0)
                self.pca.fit(matrix[unique])
                z = self.pca.transform(matrix).astype(np.float32)
            params = dict(n_estimators=self.config.trees, learning_rate=0.04, num_leaves=31,
                          min_child_samples=30, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.5,
                          class_weight="balanced", n_jobs=4, verbosity=-1, random_state=self.config.seed)
            self.tree = LGBMClassifier(**params).fit(self._pair_features(z[li], z[ri]), y)
            if self.config.direction_weight and not self.config.independent_direction:
                forward = self._pair_features(z[li[directed]], z[ri[directed]])
                reverse = self._pair_features(z[ri[directed]], z[li[directed]])
                self.direction_tree = LGBMClassifier(**params).fit(np.vstack([forward, reverse]), np.r_[np.ones(len(forward)), np.zeros(len(reverse))])
            return self

        import torch
        from torch.nn import functional as F
        torch.manual_seed(self.config.seed)
        torch.set_num_threads(4)
        self.network = _network(self.config, self.dimension).to(device)
        z = torch.tensor((matrix - self.mean) / self.scale, device=device)
        lt, rt = torch.tensor(li, device=device), torch.tensor(ri, device=device)
        yt = torch.tensor(y, device=device)
        dt = torch.tensor(directed, device=device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        weight = self.config.positive_class_weight
        pos_weight = torch.tensor(float((y == 0).sum() / (y == 1).sum()) if weight is None else weight, device=device)
        smoothing = self.config.label_smoothing or 0.0
        if smoothing:
            yt = yt * (1 - smoothing) + 0.5 * smoothing
        for epoch in range(self.config.epochs):
            self.network.train()
            order = torch.randperm(len(y), device=device)
            losses = []
            for index in order.split(512):
                optimizer.zero_grad(set_to_none=True)
                compatibility, direction = self.network(z[lt[index]], z[rt[index]])
                loss = F.binary_cross_entropy_with_logits(compatibility, yt[index], pos_weight=pos_weight)
                mask = dt[index]
                if self.config.direction_weight and not self.config.independent_direction and mask.any():
                    loss = loss + self.config.direction_weight * F.softplus(-direction[mask]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            self.history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})
        self.network.eval().cpu()
        return self

    def _fit_residual(self, pairs, matrix, li, ri, y, embeddings, background_pairs, device):
        import torch
        from torch.nn import functional as F

        torch.manual_seed(self.config.seed)
        torch.set_num_threads(4)
        self.network = _residual_network(self.config, self.dimension).to(device)
        if self.config.architecture == "canonical_residual":
            self.network.canonical_direction.copy_(torch.as_tensor(self.direction_coefficient, dtype=torch.float32, device=device))
        z = torch.tensor((matrix - self.mean) / self.scale, device=device)
        lt, rt = torch.tensor(li, device=device), torch.tensor(ri, device=device)
        smoothing = 0.05 if self.config.label_smoothing is None else self.config.label_smoothing
        target = torch.tensor(y * (1 - smoothing) + 0.5 * smoothing, device=device)
        weight = self.config.positive_class_weight
        pw = torch.tensor(float((y == 0).sum() / (y == 1).sum()) if weight is None else weight, device=device)
        sw = None
        if self.config.family_balance_power:
            columns = ["label", "ligand_family", "receptor_family"]
            if not set(columns).issubset(pairs) or pairs[columns].isna().any().any():
                raise ValueError("Family balancing requires complete ligand_family and receptor_family")
            weights = pairs.groupby(columns).label.transform("size").to_numpy(float) ** (-self.config.family_balance_power)
            for cls in (0, 1):
                mask = y == cls
                weights[mask] /= weights[mask].mean()
            sw = torch.tensor(weights, dtype=torch.float32, device=device)
        bg = None
        if self.config.background_loss_weight:
            if background_pairs is None or background_pairs.empty:
                raise ValueError("Background supervision requires explicit independently annotated background_pairs")
            _, bl, br = self._arrays(background_pairs, embeddings)
            bg = torch.tensor(np.column_stack([bl, br]), device=device)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        for epoch in range(self.config.epochs):
            self.network.train()
            losses = []
            for ix in torch.randperm(len(y), device=device).split(512):
                optimizer.zero_grad(set_to_none=True)
                score = self.network(z[lt[ix]], z[rt[ix]])
                loss = F.binary_cross_entropy_with_logits(score, target[ix], pos_weight=pw, reduction="none")
                loss = (loss * sw[ix]).mean() if sw is not None else loss.mean()
                if bg is not None:
                    bix = bg[torch.randint(len(bg), (256,), device=device)]
                    bs = self.network(z[bix[:, 0]], z[bix[:, 1]])
                    loss = loss + self.config.background_loss_weight * F.binary_cross_entropy_with_logits(bs, torch.full_like(bs, 0.5 * smoothing))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
                optimizer.step()
                losses.append(float(loss.detach()))
            self.history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})
        self.network.eval().cpu()
        return self

    def fit_calibrator(self, oof_predictions: pd.DataFrame, *, group_column="fold"):
        """Cross-fit Platt on held-out score groups; fit deployment transform on all.

        The caller must produce genuinely out-of-fold raw logits, explicitly
        marked ``is_oof=True``. Never pass in-sample or confirmation predictions.
        Returned scores exclude their own group's labels from calibration. They
        assess calibration under the sampled unlabelled distribution, not binding.
        """
        from sklearn.linear_model import LogisticRegression

        required = {"compatibility_logit", "label", "is_oof", group_column}
        if not required.issubset(oof_predictions) or not oof_predictions.is_oof.eq(True).all():
            raise ValueError("Calibration requires explicit OOF logits, labels, groups, and is_oof=True")
        x = oof_predictions.compatibility_logit.to_numpy(float)
        y = oof_predictions.label.to_numpy(float)
        groups = oof_predictions[group_column]
        if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all() or groups.isna().any() or groups.nunique() < 3:
            raise ValueError("Calibration requires finite logits, binary labels and at least three nonmissing OOF groups")

        def fit(mask):
            if len(np.unique(y[mask])) != 2:
                raise ValueError("Every calibration training partition requires both classes")
            clf = LogisticRegression(C=1e6, max_iter=2000).fit(x[mask, None], y[mask])
            slope, intercept = float(clf.coef_[0, 0]), float(clf.intercept_[0])
            if slope <= 0:
                raise ValueError("Platt slope must be positive to preserve compatibility ranking")
            return {"slope": slope, "intercept": intercept}

        calibrated = np.empty(len(x))
        fits = []
        for group in groups.unique():
            held = groups.eq(group).to_numpy()
            coefficients = fit(~held)
            calibrated[held] = expit(coefficients["slope"] * x[held] + coefficients["intercept"])
            fits.append({"held_out": str(group), **coefficients, "n_train": int((~held).sum()), "n_test": int(held.sum())})
        self.calibration = {**fit(np.ones(len(x), dtype=bool)), "method": "family_oof_platt",
                            "n_oof": len(x), "group_column": group_column, "crossfit": fits}
        out = oof_predictions.copy()
        out["raw_score"] = expit(x)
        out["model_score"] = calibrated
        if "eligibility_score" in out:
            eligibility = out.eligibility_score.to_numpy(float)
            if not np.isfinite(eligibility).all() or ((eligibility < 0) | (eligibility > 1)).any():
                raise ValueError("OOF eligibility scores must be finite and in [0, 1]")
            out["candidate_score"] = calibrated * eligibility
        return out

    def predict(self, pairs: pd.DataFrame, embeddings: pd.DataFrame, *, device="cpu", batch_size=4096,
                calibrated: bool | None = None, localization_scores: pd.DataFrame | None = None):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        matrix, li, ri = self._arrays(pairs, embeddings)
        if matrix.shape[1] != self.dimension:
            raise ValueError("Embedding dimension differs from training")
        for key, expected in self.embedding_contract.items():
            if key in embeddings and not set(embeddings[key].dropna().astype(str)).issubset(expected):
                raise ValueError(f"Embedding {key} differs from training")
        v3 = self.config.architecture in {"sym_residual", "canonical_residual", "sym_ensemble"}
        logits = []
        if self.config.architecture == "sym_ensemble":
            member_logits = [member.predict(pairs, embeddings, device=device, batch_size=batch_size,
                                            calibrated=False).compatibility_logit.to_numpy() for member in self.members]
            logits = np.mean(member_logits, axis=0)
            score, direction = expit(logits), np.full(len(pairs), np.nan)
        elif self.config.architecture == "tree":
            z = self.pca.transform(matrix).astype(np.float32) if self.pca is not None else matrix
            score, direction = [], []
            for start in range(0, len(pairs), batch_size):
                a, b = z[li[start:start + batch_size]], z[ri[start:start + batch_size]]
                features = self._pair_features(a, b)
                score.extend(self.tree.booster_.predict(features, num_threads=4))
                logits.extend(self.tree.booster_.predict(features, raw_score=True, num_threads=4))
                if self.direction_tree is not None:
                    f = self.direction_tree.booster_.predict(features, num_threads=4)
                    r = self.direction_tree.booster_.predict(self._pair_features(b, a), num_threads=4)
                    direction.extend(expit(8 * (f - r)))
                else:
                    direction.extend(np.full(len(features), np.nan))
        else:
            import torch
            self.network.to(device).eval()
            z = torch.tensor((matrix - self.mean) / self.scale, device=device)
            score, direction = [], []
            with torch.no_grad():
                for start in range(0, len(pairs), batch_size):
                    a, b = li[start:start + batch_size], ri[start:start + batch_size]
                    if v3:
                        c = self.network(z[a], z[b])
                        d = None
                    else:
                        c, d = self.network(z[a], z[b])
                    logits.extend(c.cpu().numpy())
                    score.extend(c.sigmoid().cpu().numpy())
                    direction.extend(d.sigmoid().cpu().numpy() if d is not None and self.config.direction_weight else np.full(len(a), np.nan))
            self.network.cpu()
        if self.config.independent_direction:
            z = (matrix - self.mean) / self.scale
            # Avoid materializing n_pairs x embedding_dim arrays when scoring
            # a proteome-scale candidate universe (millions of pairs).
            direction = np.empty(len(pairs), dtype=float)
            for start in range(0, len(pairs), batch_size):
                a, b = li[start:start + batch_size], ri[start:start + batch_size]
                direction[start:start + batch_size] = expit((z[a] - z[b]) @ self.direction_coefficient)
        use_calibration = self.config.calibrate if calibrated is None else calibrated
        if use_calibration and self.calibration is None:
            raise ValueError("calibrate=True requires fit_calibrator on OOF logits before prediction; use calibrated=False to collect OOF scores")
        out = pairs.copy()
        out["model_score"] = np.asarray(score)
        out["direction_score"] = np.asarray(direction)
        if v3 or self.config.calibrate or self.config.independent_direction or use_calibration or calibrated is not None:
            out["compatibility_logit"] = np.asarray(logits)
            out["raw_score"] = np.asarray(score)
        if use_calibration:
            out["model_score"] = expit(self.calibration["slope"] * np.asarray(logits) + self.calibration["intercept"])
        # Explicit eligibility is separate from compatibility and direction.
        loc = pairs if localization_scores is None else localization_scores
        identity = ["species", "ligand_gene", "receptor_gene"]
        if localization_scores is not None and set(identity).issubset(loc):
            if not loc[identity].reset_index(drop=True).equals(pairs[identity].reset_index(drop=True)):
                raise ValueError("Localization score identities must be row-aligned with pairs")
        columns = ["ligand_role_score", "receptor_role_score"]
        detailed = ["ligand_secreted_localization_score", "ligand_surface_localization_score", "receptor_surface_localization_score"]
        if set(detailed).issubset(loc):
            values = loc[detailed].to_numpy(float)
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError("Localization scores must be finite and in [0, 1]")
            roles = np.column_stack([values[:, :2].max(axis=1), values[:, 2]])
        elif set(columns).issubset(loc):
            roles = loc[columns].to_numpy(float)
        elif localization_scores is not None:
            raise ValueError("localization_scores requires ligand_role_score/receptor_role_score or detailed endpoint localization scores")
        else:
            roles = None
        if roles is not None and (v3 or localization_scores is not None):
            if len(roles) != len(pairs) or not np.isfinite(roles).all() or ((roles < 0) | (roles > 1)).any():
                raise ValueError("Localization scores must be row-aligned, finite and in [0, 1]")
            out["eligibility_score"] = roles.prod(axis=1)
            out["candidate_score"] = out.model_score.to_numpy() * out.eligibility_score.to_numpy()
        return out

    def save(self, path: str | Path):
        from joblib import dump
        dump(self._state(), path, compress=3)

    def _state(self):
        state = {"config": asdict(self.config), "dimension": self.dimension, "mean": self.mean,
                 "scale": self.scale, "embedding_contract": self.embedding_contract, "pca": self.pca,
                 "tree": self.tree, "direction_tree": self.direction_tree, "history": self.history,
                  "network_state": None}
        state.update(format_version=3, members=[member._state() for member in self.members],
                     direction_coefficient=self.direction_coefficient, calibration=self.calibration)
        if self.network is not None:
            state["network_state"] = {key: value.detach().cpu().numpy() for key, value in self.network.state_dict().items()}
        return state

    @classmethod
    def load(cls, path: str | Path):
        from joblib import load
        return cls._from_state(load(path))

    @classmethod
    def _from_state(cls, state):
        state = state.copy()
        model = cls(PairMetricConfig(**state.pop("config")))
        weights = state.pop("network_state")
        members = state.pop("members", [])
        state.pop("format_version", None)
        for key, value in state.items():
            setattr(model, key, value)
        if weights is not None:
            import torch
            factory = _residual_network if model.config.architecture in {"sym_residual", "canonical_residual"} else _network
            model.network = factory(model.config, model.dimension)
            model.network.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items()})
            model.network.eval()
        model.members = [cls._from_state(member) for member in members]
        return model
