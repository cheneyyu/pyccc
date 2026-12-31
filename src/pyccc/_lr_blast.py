"""Local BLAST+ I/O. FASTA headers are opaque numeric keys, never gene symbols."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pandas as pd

FIELDS = ("qseqid sseqid nident length qstart qend qlen sstart send slen evalue bitscore").split()


def _require(frame, columns, name):
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing {sorted(missing)}")
    if not frame.columns.is_unique or frame.empty:
        raise ValueError(f"{name} must have unique columns and at least one row")
    for key in columns:
        col = frame[key].astype(str)
        if frame[key].isna().any() or col.str.strip().eq("").any() or col.str.contains(r"[\t\r\n]").any():
            raise ValueError(f"Missing or invalid {key} in {name}")
        frame[key] = col.str.strip()


def _clean(sequence):
    text = sequence.strip().upper().removesuffix("*")
    if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWYBXZJUO]+", text):
        raise ValueError("Expected ungapped amino acids without internal stops")
    return text


def prepare(proteins, reference):
    q = proteins.copy()
    _require(q, ["gene_id", "protein_sequence"], "proteins")
    q = q[["gene_id", "protein_sequence"]].copy()
    q["protein_sequence"] = q["protein_sequence"].map(_clean)
    q = q.drop_duplicates().sort_values("gene_id").reset_index(drop=True)
    if q.gene_id.duplicated().any():
        raise ValueError("Select one protein isoform per query gene")
    r = reference.copy()
    required = ["pair_id", "species", "ligand_gene", "receptor_gene", "ligand_sequence",
                "receptor_sequence", "support_resources", "directed", "interaction_entity_class"]
    _require(r, required, "reference")
    r["species"] = r.species.str.lower()
    if r.support_resources.str.replace(";", "", regex=False).str.strip().eq("").any():
        raise ValueError("Provide at least one source name in support_resources")
    if not (r.directed.str.lower().isin(["true", "1"]).all()
            and r.interaction_entity_class.eq("protein_pair").all()):
        raise ValueError("Use only directed single-protein LR records, without complex endpoints")
    if r.pair_id.duplicated().any():
        raise ValueError("Unique reference pair_id required")
    parts = []
    for s in ("ligand", "receptor"):
        r[s+"_sequence"] = r[s+"_sequence"].map(_clean)
        parts.append(r[["species", s+"_gene", s+"_sequence"]].set_axis(
            ["ref_species", "ref_gene", "seq"], axis=1))
    targets = pd.concat(parts, ignore_index=True).drop_duplicates().sort_values(
        ["ref_species", "ref_gene"]).reset_index(drop=True)
    if targets.duplicated(["ref_species", "ref_gene"]).any():
        raise ValueError("Conflicting reference sequences within a species and gene")
    return q, r, targets


def search(q, targets, threads, max_evalue):
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    if not math.isfinite(max_evalue) or max_evalue <= 0:
        raise ValueError("Expected a finite positive max_evalue")
    for name in ("blastp", "makeblastdb"):
        if not shutil.which(name):
            raise RuntimeError("Sequence alignment requires local NCBI BLAST+ (blastp and makeblastdb)")
    env = {**os.environ, "LC_ALL": "C"}
    with tempfile.TemporaryDirectory(prefix="pyccc_blast_") as folder:
        for key, seqs in [("q", q.protein_sequence), ("s", targets.seq)]:
            with (Path(folder)/(key+".fa")).open("w", encoding="ascii") as handle:
                for i, seq in enumerate(seqs):
                    handle.write(f">{key}{i}\n{seq}\n")
        def run(args):
            proc = subprocess.run(args, cwd=folder, env=env, capture_output=True, text=True, check=False)
            if proc.returncode:
                raise RuntimeError(f"{args[0]} failed: {proc.stderr[-1200:]}")
            return proc.stdout
        version = run(["blastp", "-version"]).splitlines()[0]
        run(["makeblastdb", "-dbtype", "prot", "-in", "s.fa", "-out", "ref"])
        run(["blastp", "-query", "q.fa", "-db", "ref", "-out", "out.tsv",
             "-outfmt", "6 "+" ".join(FIELDS), "-seg", "yes", "-max_hsps", "1",
             "-max_target_seqs", str(max(5, len(targets))), "-evalue", str(max_evalue),
             "-num_threads", str(threads)])
        h = pd.read_csv(Path(folder)/"out.tsv", sep="\t", names=FIELDS, dtype={
            k: ("str" if k.endswith("id") else "float64" if k in ("evalue", "bitscore") else "int64")
            for k in FIELDS})
    h["gene_id"] = q.gene_id.to_numpy()[h.pop("qseqid").str[1:].to_numpy(dtype=int)]
    sub = targets.iloc[h.pop("sseqid").str[1:].to_numpy(dtype=int)]
    h[["ref_species", "ref_gene"]] = sub[["ref_species", "ref_gene"]].to_numpy()
    h["identity_pct"] = 100 * h.nident / h.length
    h["query_cov_pct"] = 100 * (h.qend - h.qstart + 1) / h.qlen
    h["subject_cov_pct"] = 100 * (h.send - h.sstart + 1) / h.slen
    if h.duplicated(["gene_id", "ref_species", "ref_gene"]).any():
        raise RuntimeError("Multiple BLAST HSPs returned for one endpoint")
    return h.sort_values(["gene_id","ref_species","ref_gene"]).reset_index(drop=True), version
