"""Run with python run_example.py after installing pyCCC and NCBI BLAST+.

All sequences are random amino acid strings. The two reference records and
three ranking scores are synthetic. No model or online database is needed.
"""

import os
from pathlib import Path

import pandas as pd
import pyccc as pc


def main():
    os.environ["BLAST_USAGE_REPORT"] = "false"
    folder = Path(__file__).resolve().parent
    proteins = pc.load_protein_fasta(folder / "query.fa")
    reference = pd.read_csv(folder / "reference.tsv", sep="\t", dtype=str, keep_default_na=False)
    ranked = pd.read_csv(folder / "ranked.tsv", sep="\t", keep_default_na=False)
    original = ranked.copy()

    evidence = pc.align_lr_sequences(proteins, reference, species="synthetic_query")
    annotated = evidence.annotate(ranked, ligand_col="ligand", receptor_col="receptor")

    # L1 matches the ligand of record A. Only the receptor changes.
    expected = [
        "aligned_pair",   # R1 matches the receptor of A.
        "both_unlinked",  # R2 matches the receptor of B.
        "one_role",       # R3 has a sequence but no receptor hit.
    ]
    if annotated["lr_sequence_status"].tolist() != expected:
        raise AssertionError(annotated["lr_sequence_status"].tolist())
    pd.testing.assert_frame_equal(annotated[original.columns], original, check_exact=True)

    print("Synthetic reference records")
    print(reference[["pair_id", "ligand_gene", "receptor_gene"]].to_string(index=False))
    print("\nBLASTP hits")
    print(evidence.hits.loc[evidence.hits["passes"], ["gene_id", "ref_gene"]].to_string(index=False))
    print("\nRanked pairs with their original scores")
    columns = ["ligand", "receptor", "score", "lr_sequence_status", "lr_ref_pair_id"]
    print(annotated[columns].to_string(index=False, na_rep="-"))


if __name__ == "__main__":
    main()
