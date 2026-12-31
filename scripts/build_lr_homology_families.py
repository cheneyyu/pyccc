from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


def build_mmseqs_family_table(
    proteins: pd.DataFrame,
    *,
    mmseqs: str = "mmseqs",
    min_seq_id: float = 0.30,
    coverage: float = 0.70,
    cov_mode: int = 0,
    cluster_mode: int = 0,
    sensitivity: float = 7.5,
    threads: int = 1,
    work_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Cluster species-scoped proteins and return stable cross-species family IDs."""

    if not 0.0 <= float(min_seq_id) <= 1.0:
        raise ValueError("`min_seq_id` must be in [0, 1].")
    if not 0.0 < float(coverage) <= 1.0:
        raise ValueError("`coverage` must be in (0, 1].")
    if cov_mode not in {0, 1, 2, 3, 4, 5}:
        raise ValueError("Unsupported MMseqs2 `cov_mode`.")
    if cluster_mode not in {0, 1, 2, 3}:
        raise ValueError("Unsupported MMseqs2 `cluster_mode`.")
    if threads < 1:
        raise ValueError("`threads` must be at least 1.")
    frame = _validate_proteins(proteins)
    executable = shutil.which(mmseqs)
    if executable is None:
        raise FileNotFoundError(f"MMseqs2 executable was not found: {mmseqs}")
    version = subprocess.run(
        [executable, "version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    base = Path(work_dir) if work_dir is not None else None
    with tempfile.TemporaryDirectory(prefix="pyccc-mmseqs-family-", dir=base) as temporary:
        temporary_path = Path(temporary)
        fasta = temporary_path / "proteins.fasta"
        mapping = _write_internal_fasta(frame, fasta)
        output_prefix = temporary_path / "families"
        mmseqs_tmp = temporary_path / "tmp"
        command = [
            executable,
            "easy-cluster",
            str(fasta),
            str(output_prefix),
            str(mmseqs_tmp),
            "--min-seq-id",
            str(float(min_seq_id)),
            "-c",
            str(float(coverage)),
            "--cov-mode",
            str(int(cov_mode)),
            "--cluster-mode",
            str(int(cluster_mode)),
            "-s",
            str(float(sensitivity)),
            "--threads",
            str(int(threads)),
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        assignments_path = Path(f"{output_prefix}_cluster.tsv")
        if not assignments_path.exists():
            raise FileNotFoundError(f"MMseqs2 did not create the expected assignment table: {assignments_path}")
        assignments = pd.read_csv(
            assignments_path,
            sep="\t",
            names=["representative_internal_id", "member_internal_id"],
            dtype=str,
        )
        family = stable_family_table(frame, mapping, assignments)
    manifest = {
        "schema_version": 1,
        "method": "mmseqs2_easy_cluster",
        "mmseqs_version": version,
        "parameters": {
            "min_seq_id": float(min_seq_id),
            "coverage": float(coverage),
            "cov_mode": int(cov_mode),
            "cluster_mode": int(cluster_mode),
            "sensitivity": float(sensitivity),
            "threads": int(threads),
        },
        "n_proteins": int(len(frame)),
        "n_families": int(family["family_id"].nunique()),
        "n_singletons": int(family.loc[family["family_size"].eq(1), "family_id"].nunique()),
        "max_family_size": int(family["family_size"].max()),
        "entity_key": ["species", "gene_id"],
        "family_id_definition": "sha256_of_sorted_species_scoped_members",
        "stderr_tail": completed.stderr[-2000:],
    }
    return family, manifest


def stable_family_table(
    proteins: pd.DataFrame,
    internal_mapping: pd.DataFrame,
    assignments: pd.DataFrame,
) -> pd.DataFrame:
    """Convert MMseqs internal assignments into order-stable family IDs."""

    required_mapping = {"internal_id", "species", "gene_id", "protein_id"}
    missing = sorted(required_mapping - set(internal_mapping.columns))
    if missing:
        raise ValueError(f"Internal mapping is missing columns: {missing}")
    required_assignments = {"representative_internal_id", "member_internal_id"}
    missing = sorted(required_assignments - set(assignments.columns))
    if missing:
        raise ValueError(f"Assignment table is missing columns: {missing}")
    mapping = internal_mapping.copy()
    if mapping["internal_id"].duplicated().any():
        raise ValueError("Internal FASTA identifiers must be unique.")
    known = set(mapping["internal_id"].astype(str))
    observed = set(assignments["member_internal_id"].astype(str))
    unknown = sorted(observed - known)
    if unknown:
        raise ValueError(f"MMseqs2 returned unknown internal identifiers: {unknown[:5]}")
    assignment = assignments[["representative_internal_id", "member_internal_id"]].drop_duplicates().copy()
    if assignment["member_internal_id"].duplicated().any():
        raise ValueError("MMseqs2 assigned a protein to more than one family.")
    missing_members = sorted(known - observed)
    if missing_members:
        singleton = pd.DataFrame(
            {
                "representative_internal_id": missing_members,
                "member_internal_id": missing_members,
            }
        )
        assignment = pd.concat([assignment, singleton], ignore_index=True)
    assignment = assignment.merge(
        mapping,
        left_on="member_internal_id",
        right_on="internal_id",
        how="left",
        validate="one_to_one",
    )
    family_rows = []
    for _, sub in assignment.groupby("representative_internal_id", sort=False):
        members = sorted(
            f"{species}\x1f{gene}"
            for species, gene in zip(sub["species"].astype(str), sub["gene_id"].astype(str), strict=True)
        )
        family_id = "fam_" + hashlib.sha256("\n".join(members).encode("utf-8")).hexdigest()[:20]
        representative = sub.sort_values(["species", "gene_id", "protein_id"]).iloc[0]
        for row in sub.itertuples(index=False):
            family_rows.append(
                {
                    "species": str(row.species),
                    "gene_id": str(row.gene_id),
                    "protein_id": str(row.protein_id),
                    "family_id": family_id,
                    "family_size": int(len(sub)),
                    "family_representative_species": str(representative["species"]),
                    "family_representative_gene": str(representative["gene_id"]),
                }
            )
    output = pd.DataFrame(family_rows).sort_values(["species", "gene_id"]).reset_index(drop=True)
    expected = set(zip(proteins["species"].astype(str), proteins["gene_id"].astype(str), strict=True))
    observed_output = set(zip(output["species"], output["gene_id"], strict=True))
    if expected != observed_output:
        raise AssertionError("Stable family table does not cover the input entity universe exactly.")
    return output


def _validate_proteins(proteins: pd.DataFrame) -> pd.DataFrame:
    frame = proteins.copy()
    if "protein_sequence" not in frame and "sequence" in frame:
        frame["protein_sequence"] = frame["sequence"]
    required = {"species", "gene_id", "protein_sequence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Protein table is missing required columns: {missing}")
    if "protein_id" not in frame:
        frame["protein_id"] = frame["gene_id"]
    frame = frame[["species", "gene_id", "protein_id", "protein_sequence"]].copy()
    for column in frame.columns:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"Protein table contains empty `{column}` values.")
    if frame.duplicated(["species", "gene_id"], keep=False).any():
        duplicates = frame.loc[frame.duplicated(["species", "gene_id"], keep=False), ["species", "gene_id"]]
        raise ValueError(f"Protein entity keys must be unique: {duplicates.drop_duplicates().head(5).to_dict('records')}")
    invalid = ~frame["protein_sequence"].str.fullmatch(r"[A-Z*]+")
    if invalid.any():
        raise ValueError(f"Protein table contains {int(invalid.sum())} sequences with unsupported characters.")
    return frame.sort_values(["species", "gene_id"]).reset_index(drop=True)


def _write_internal_fasta(proteins: pd.DataFrame, path: Path) -> pd.DataFrame:
    rows = []
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(proteins.itertuples(index=False)):
            internal_id = f"p{index:08d}"
            sequence = str(row.protein_sequence).rstrip("*")
            if not sequence:
                raise ValueError(f"Protein {(row.species, row.gene_id)} becomes empty after terminal-stop removal.")
            handle.write(f">{internal_id}\n{sequence}\n")
            rows.append(
                {
                    "internal_id": internal_id,
                    "species": str(row.species),
                    "gene_id": str(row.gene_id),
                    "protein_id": str(row.protein_id),
                }
            )
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        frame.to_csv(temporary_path, sep="\t", index=False)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary)
    try:
        temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build cross-species operational homology families for strict LR ranker validation."
    )
    parser.add_argument("--protein-table", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--min-seq-id", type=float, default=0.30)
    parser.add_argument("--coverage", type=float, default=0.70)
    parser.add_argument("--cov-mode", type=int, default=0)
    parser.add_argument("--cluster-mode", type=int, default=0)
    parser.add_argument("--sensitivity", type=float, default=7.5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--work-dir")
    args = parser.parse_args()

    input_path = Path(args.protein_table)
    proteins = pd.read_csv(input_path, sep="\t")
    family, manifest = build_mmseqs_family_table(
        proteins,
        mmseqs=args.mmseqs,
        min_seq_id=args.min_seq_id,
        coverage=args.coverage,
        cov_mode=args.cov_mode,
        cluster_mode=args.cluster_mode,
        sensitivity=args.sensitivity,
        threads=args.threads,
        work_dir=args.work_dir,
    )
    manifest["input_path"] = str(input_path)
    manifest["input_sha256"] = _sha256(input_path)
    output = Path(args.output)
    manifest_path = Path(args.manifest) if args.manifest else output.with_suffix(".manifest.json")
    _atomic_write_table(family, output)
    _atomic_write_json(manifest, manifest_path)
    print(json.dumps({"output": str(output), "manifest": str(manifest_path), "n_families": manifest["n_families"]}, indent=2))


if __name__ == "__main__":
    main()
