"""Directed LR annotation using two local protein alignments to one reference record.

Call align_lr_sequences directly without a trained model, or attach its result
after scoring. The sequence-only candidate list is available in result.summary.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd

from ._lr_blast import prepare, search

_KEYS = ["ligand_gene", "receptor_gene"]
_FIELDS = ["identity_pct", "query_cov_pct", "subject_cov_pct", "evalue", "bitscore"]


def _resources(values):
    return ";".join(sorted({item.strip() for v in values for item in str(v).split(";") if item.strip()}))


def _limits(identity, coverage):
    for val in (identity, coverage):
        if not math.isfinite(val) or not 0 <= val <= 100:
            raise ValueError("Minimum identity and coverage percentages must be between 0 and 100")


@dataclass
class LRAlignment:
    """Results for one query species. All reference matches remain available in templates."""
    species: str
    hits: pd.DataFrame
    templates: pd.DataFrame
    summary: pd.DataFrame
    query_genes: frozenset[str]
    catalog: pd.DataFrame
    metadata: dict

    def annotate(self, pairs, *, ligand_col="ligand_gene", receptor_col="receptor_gene"):
        """Append LR evidence by row position without filtering, reranking or replacing scores."""
        if ligand_col == receptor_col or not pairs.columns.is_unique:
            raise ValueError("Use distinct ligand and receptor columns and unique column names")
        for key in (ligand_col, receptor_col):
            if key not in pairs or pairs[key].isna().any() or pairs[key].astype(str).str.strip().eq("").any():
                raise ValueError(f"Missing or empty gene identifier in {key}")
        if "species" in pairs and not pairs.species.astype(str).str.strip().str.lower().eq(self.species.lower()).all():
            raise ValueError("Candidate species differs from the sequence alignment")
        left, right = [pairs[col].astype(str).str.strip().reset_index(drop=True)
                       for col in (ligand_col, receptor_col)]
        keys = pd.MultiIndex.from_arrays([left, right], names=_KEYS)
        reverse = pd.MultiIndex.from_arrays([right, left], names=_KEYS)
        mapped = self.summary.set_index(_KEYS)
        data = mapped.reindex(keys).reset_index(drop=True)
        for col in ("lr_n_templates", "lr_n_resources", "lr_n_species"):
            data[col] = pd.to_numeric(data[col]).fillna(0).astype("int64")
        data["lr_both_best"] = data.lr_both_best.eq(True)
        data["lr_best_unseen"] = data.lr_best_unseen.astype("boolean")
        exact = self.catalog.set_index(_KEYS)
        data["lr_catalog_resources"] = exact["resources"].reindex(keys).fillna("").to_numpy()
        data["lr_in_catalog"] = data.lr_catalog_resources.ne("")
        data["lr_reverse_match"] = reverse.isin(mapped.index) & left.ne(right)
        data["lr_ligand_hit"] = left.isin(self.hits.loc[self.hits.ligand_hit, "gene_id"])
        data["lr_receptor_hit"] = right.isin(self.hits.loc[self.hits.receptor_hit, "gene_id"])
        available = left.isin(self.query_genes) & right.isin(self.query_genes)
        data["lr_query_complete"] = available
        status = pd.Series("neither_role", index=data.index)
        status[data.lr_ligand_hit ^ data.lr_receptor_hit] = "one_role"
        status[data.lr_ligand_hit & data.lr_receptor_hit] = "both_unlinked"
        status[~available] = "missing_sequence"
        status[data.lr_n_templates.gt(0)] = "aligned_pair"
        data["lr_sequence_status"] = status
        collisions = sorted(set(pairs.columns) & set(data.columns))
        if collisions:
            raise ValueError(f"Existing columns would be overwritten: {collisions}")
        data.index = pairs.index
        return pd.concat([pairs, data], axis=1)


def _summarize(templates):
    # This score is a conservative ordering statistic, not a probability of binding.
    top = templates.drop_duplicates(_KEYS).set_index(_KEYS)
    out = top[["ref_pair_id", "ref_species", "ref_ligand", "ref_receptor", "ref_resources",
               "alignment_score"] + [f"{s}_{c}" for s in ("ligand", "receptor") for c in _FIELDS]].add_prefix("lr_")
    by_pair = templates.groupby(_KEYS, sort=False)
    out["lr_n_templates"] = by_pair.size()
    out["lr_both_best"] = by_pair.both_best.any()
    out["lr_best_unseen"] = by_pair.best_unseen.any() if "best_unseen" in templates else pd.NA
    out["lr_n_species"] = by_pair.ref_species.nunique()
    out["lr_all_resources"] = by_pair.ref_resources.agg(_resources)
    out["lr_n_resources"] = out.lr_all_resources.map(lambda s: len(s.split(";")))
    return out.reset_index().sort_values(["lr_alignment_score"]+_KEYS,
                                          ascending=[False, True, True]).reset_index(drop=True)


def _assemble(q, r, hits, *, species, version, min_identity=30, min_coverage=70, max_evalue=1e-5):
    _limits(min_identity, min_coverage)
    if not isinstance(species, str) or not species.strip():
        raise ValueError("Specify the query species")
    species = species.strip()
    h = hits.copy()
    h["passes"] = (h.evalue.le(max_evalue) & h.identity_pct.ge(min_identity)
                   & h.query_cov_pct.ge(min_coverage) & h.subject_cov_pct.ge(min_coverage))
    # Require an untied best bit score per query and reference species.
    # Search among all passing reference proteins before looking at their roles.
    groups = [h.gene_id, h.ref_species]
    eligible = h.bitscore.where(h.passes)
    top_hit = eligible.eq(eligible.groupby(groups).transform("max"))
    h["unique_best"] = top_hit & top_hit.groupby(groups).transform("sum").eq(1)
    add = [col for col in ("fit_overlap", "fit_positive", "extra_only", "source_ids",
                            "ligand_protein_id", "receptor_protein_id") if col in r]
    required = ["pair_id", "species", *_KEYS, "support_resources"]
    pairs = r[required + add].rename(columns=dict(zip(
        required, ["ref_pair_id", "ref_species", "ref_ligand", "ref_receptor", "ref_resources"])))
    for side in ("ligand", "receptor"):
        idx = pd.MultiIndex.from_frame(r[["species", side+"_gene"]])
        h[side+"_hit"] = h.passes & pd.MultiIndex.from_frame(h[["ref_species","ref_gene"]]).isin(idx)
        links = h.loc[h[side+"_hit"], ["gene_id","ref_species","ref_gene","unique_best"] + _FIELDS].rename(columns={
            "gene_id": side+"_gene", "ref_gene": "ref_"+side, "unique_best": side+"_best", **{k:side+"_"+k for k in _FIELDS}})
        pairs = pairs.merge(links, on=["ref_species","ref_"+side], how="inner", sort=False)
        pairs[side+"_score"] = (pairs[side+"_identity_pct"] *
            pairs[[side+"_query_cov_pct",side+"_subject_cov_pct"]].min(axis=1) / 10000)
    # Disallow mapping one target gene to both members of a heteromeric record.
    pairs = pairs.loc[pairs.ligand_gene.ne(pairs.receptor_gene) |
                      pairs.ref_ligand.eq(pairs.ref_receptor)].copy()
    pairs["both_best"] = pairs.ligand_best & pairs.receptor_best
    if "fit_overlap" in pairs:
        flags = pairs.fit_overlap.astype(str).str.strip().str.lower()
        if not flags.isin(["true", "false", "1", "0"]).all():
            raise ValueError("fit_overlap must be boolean")
        pairs["fit_overlap"] = flags.isin(["true", "1"])
        pairs["best_unseen"] = pairs.both_best & ~pairs.fit_overlap
    pairs["alignment_score"] = pairs[["ligand_score","receptor_score"]].min(axis=1)
    pairs["same_ids"] = (pairs.ref_species.eq(species.lower()) &
                         pairs.ref_ligand.eq(pairs.ligand_gene) & pairs.ref_receptor.eq(pairs.receptor_gene))
    pairs = pairs.sort_values(_KEYS+["same_ids","both_best","alignment_score","ref_pair_id"],
                              ascending=[True,True,False,False,False,True]).reset_index(drop=True)
    catalog = (r.loc[r.species.eq(species.lower())].groupby(_KEYS,sort=False)
               .support_resources.agg(_resources).rename("resources").reset_index())
    meta = dict(blast_version=version, min_identity=min_identity, min_coverage=min_coverage,
                max_evalue=max_evalue, n_query=len(q), n_reference=len(r))
    return LRAlignment(species, h, pairs, _summarize(pairs), frozenset(q.gene_id), catalog, meta)


def align_lr_sequences(proteins: pd.DataFrame, reference: pd.DataFrame, *, species: str,
                       threads: int = 1, min_identity: float = 30, min_coverage: float = 70,
                       max_evalue: float = 1e-5) -> LRAlignment:
    """Infer candidates directly from protein sequences using installed NCBI BLAST+.

    proteins needs gene_id and protein_sequence for one species. Each reference
    row requires species, pair_id, ligand_gene, receptor_gene, ligand_sequence,
    receptor_sequence, support_resources, directed=True and
    interaction_entity_class='protein_pair'. Supply one sequence per gene.
    Thresholds are percentages evaluated on one HSP for both endpoints. Query
    and subject coverage must each pass. No embeddings or query labels are used.
    """
    _limits(min_identity,min_coverage)
    if not isinstance(species,str) or not species.strip():
        raise ValueError("Specify the query species")
    if "species" in proteins and not proteins.species.astype(str).str.strip().str.lower().eq(species.strip().lower()).all():
        raise ValueError("Use one query species at a time")
    q,r,t = prepare(proteins,reference)
    h,version = search(q,t,threads,max_evalue)
    return _assemble(q,r,h,species=species,version=version,min_identity=min_identity,
                     min_coverage=min_coverage,max_evalue=max_evalue)
