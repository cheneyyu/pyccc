"""Run standalone LR transfer and optionally annotate a saved score table."""
import argparse
from pathlib import Path

import pandas as pd
import pyccc as pc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--species", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fasta", type=Path)
    group.add_argument("--proteins", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--ligand-col", default="ligand_gene")
    parser.add_argument("--receptor-col", default="receptor_gene")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--min-identity", type=float, default=30)
    parser.add_argument("--min-coverage", type=float, default=70)
    parser.add_argument("--max-evalue", type=float, default=1e-5)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if opt.out.exists():
        parser.error("Choose a new output directory")

    def table(p):
        return pd.read_csv(p, sep="\t", keep_default_na=False, dtype=str)

    if opt.fasta:
        proteins = pc.load_protein_fasta(opt.fasta)
        proteins = proteins.loc[proteins.selected_isoform]
    else:
        proteins = table(opt.proteins)
    found = pc.align_lr_sequences(
        proteins, table(opt.reference), species=opt.species, threads=opt.threads,
        min_identity=opt.min_identity, min_coverage=opt.min_coverage, max_evalue=opt.max_evalue,
    )
    files = {"candidates": found.summary, "templates": found.templates, "hits": found.hits}
    if opt.pairs:
        files["annotated"] = found.annotate(table(opt.pairs), ligand_col=opt.ligand_col,
                                            receptor_col=opt.receptor_col)
    opt.out.mkdir(parents=True)
    for name, frame in files.items():
        frame.to_csv(opt.out / f"{name}.tsv.gz", sep="\t", index=False)
    pd.Series({"species": found.species, **found.metadata}).to_json(opt.out / "parameters.json", indent=2)
    print(f"{len(found.summary)} ordered pairs from {len(found.templates)} matches")


if __name__ == "__main__":
    main()
