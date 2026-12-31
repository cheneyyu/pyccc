from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN_ROOT = ROOT / "results/dbfree_lora_formal/human_esmc300m_lora_r8_v2_thermal_guard"
TRAINER = ROOT / "scripts/train_human_esmc_lora.py"
SUMMARIZER = ROOT / "scripts/summarize_human_esmc_lora.py"
INTERACTIONS = ROOT / "data/lr_training_v1/animal_v1_training_interactions_with_localization.tsv"
PROTEINS = ROOT / "data/lr_training_v1/animal_v1_training_proteins.tsv"
FAMILIES = ROOT / "data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv"
MODEL_SEEDS = (0, 1, 2)
SAMPLING_SEED = 0
EXPECTED_FOLDS = {
    "family": (
        (0, "endpoint_family_partition_0:0b54d698b61751d7", 2029, 457),
        (1, "endpoint_family_partition_1:3b32ab2abadb5d55", 2178, 606),
        (2, "endpoint_family_partition_2:a45a6e370a58807e", 2106, 534),
    ),
    "resource": (
        (0, "CellChatDB", 3442, 1274),
        (1, "cellphonedb", 3938, 778),
        (2, "celltalkdb", 1333, 3383),
        (3, "connectomedb2020", 2461, 2255),
        (4, "guide2pharma", 4053, 663),
        (5, "hpmr", 4122, 594),
    ),
}
REQUIRED_ARTIFACTS = (
    "manifest.json",
    "adapter.pt",
    "adapter_config.json",
    "pair_head.pt",
    "pair_head_config.json",
    "test_predictions.tsv",
)
TRAIN_CONFIG = {
    "negative_ratio": 5,
    "family_folds": 3,
    "epochs": 3,
    "batch_size": 8,
    "gradient_accumulation": 1,
    "inference_batch_size": 8,
    "max_sequence_length": 2048,
    "projection_dim": 128,
    "head_hidden_dim": 256,
    "lora_learning_rate": 1e-4,
    "head_learning_rate": 1e-3,
    "weight_decay": 1e-2,
    "gradient_clip": 1.0,
    "checkpoint_blocks": True,
    "length_bucketed_batches": True,
    "max_train_positives": None,
    "max_test_positives": None,
}
LORA_CONFIG = {
    "rank": 8,
    "alpha": 16.0,
    "dropout": 0.05,
    "last_n_layers": 8,
    "target_qkv": True,
    "target_output": True,
}
THERMAL_PAUSE_C = 84
THERMAL_RESUME_C = 78
THERMAL_POLL_SECONDS = 2.0


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _implementation_contract() -> dict[str, object]:
    paths = {
        "runner": Path(__file__).resolve(),
        "trainer": TRAINER,
        "summarizer": SUMMARIZER,
        "esmc_lora": ROOT / "src/pyccc/esmc_lora.py",
        "train_lr_pair_ranker_v1": ROOT / "scripts/train_lr_pair_ranker_v1.py",
        "pair_features": ROOT / "src/pyccc/pair_features.py",
        "uv_lock": ROOT / "uv.lock",
        "interactions": INTERACTIONS,
        "proteins": PROTEINS,
        "families": FAMILIES,
    }
    return {name: {"path": str(path), "sha256": _sha256(path)} for name, path in paths.items()}


def _campaign_contract() -> dict[str, object]:
    return {
        "format": "pyccc_human_esmc_lora_formal_campaign_v1",
        "training_species": ["human"],
        "model_seeds": list(MODEL_SEEDS),
        "sampling_seed": SAMPLING_SEED,
        "expected_run_count": 27,
        "folds": {
            split: [
                {
                    "fold_index": fold,
                    "held_out": held_out,
                    "n_train_positive": train_positive,
                    "n_test_positive": test_positive,
                }
                for fold, held_out, train_positive, test_positive in values
            ]
            for split, values in EXPECTED_FOLDS.items()
        },
        "train_config": TRAIN_CONFIG,
        "lora_config": LORA_CONFIG,
        "implementation": _implementation_contract(),
        "execution": {
            "gpu": 0,
            "single_gpu_serial": True,
            "lock_file": "/tmp/pyccc_esmc_lora_gpu0.lock",
            "output_leaf_must_not_preexist": True,
            "thermal_guard": {
                "policy": "sigstop_at_high_temperature_sigcont_after_cooling_v1",
                "pause_c": THERMAL_PAUSE_C,
                "resume_c": THERMAL_RESUME_C,
                "poll_seconds": THERMAL_POLL_SECONDS,
                "scientific_effect": "wall_time_only_no_change_to_batches_rng_or_optimizer_state",
            },
        },
    }


def _run_json(command: list[str], *, env: dict[str, str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(completed.stdout)


def _preflight(env: dict[str, str]) -> None:
    for split, expected in EXPECTED_FOLDS.items():
        payload = _run_json(
            [
                "uv",
                "run",
                "--frozen",
                "--extra",
                "predict",
                "python",
                str(TRAINER),
                "--preflight-only",
                "--split",
                split,
                "--family-folds",
                "3",
                "--sampling-seed",
                str(SAMPLING_SEED),
            ],
            env=env,
        )
        observed = payload.get("folds", [])
        if len(observed) != len(expected):
            raise RuntimeError(f"Preflight {split} fold count changed: {len(observed)}")
        for item, (index, held_out, train_positive, test_positive) in zip(observed, expected, strict=True):
            checks = {
                "fold_index": index,
                "held_out": held_out,
                "n_train_positive_before_sampling": train_positive,
                "n_test_positive_before_sampling": test_positive,
            }
            for key, value in checks.items():
                if item.get(key) != value:
                    raise RuntimeError(
                        f"Preflight {split} fold {index} changed {key}: "
                        f"expected {value}, observed {item.get(key)}"
                    )


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_").lower()[:48]


def _leaf(root: Path, split: str, fold_index: int, held_out: str, model_seed: int) -> Path:
    return root / "runs" / split / f"fold_{fold_index:02d}_{_slug(held_out)}" / f"model_seed_{model_seed:02d}"


def _finite_metric(payload: dict[str, object], *keys: str) -> bool:
    value: object = payload
    for key in keys:
        if not isinstance(value, dict):
            return False
        value = value.get(key)
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _validate_complete_leaf(
    leaf: Path,
    *,
    split: str,
    fold_index: int,
    held_out: str,
    model_seed: int,
    contract: dict[str, object],
) -> dict[str, object]:
    missing = [name for name in REQUIRED_ARTIFACTS if not (leaf / name).is_file()]
    if missing:
        raise RuntimeError(f"Existing run leaf is partial and must be quarantined: {leaf}; missing={missing}")
    manifest = json.loads((leaf / "manifest.json").read_text(encoding="utf-8"))
    expected_split = "leave_family_out" if split == "family" else "leave_resource_out"
    if manifest.get("training_species") != ["human"]:
        raise RuntimeError(f"Run is not human-only: {leaf}")
    fold = dict(manifest.get("fold", {}))
    if fold.get("split") != expected_split or fold.get("held_out") != held_out:
        raise RuntimeError(f"Fold identity mismatch in {leaf}")
    train = dict(manifest.get("train_config", {}))
    expected_train = {
        **TRAIN_CONFIG,
        "split": split,
        "sampling_seed": SAMPLING_SEED,
        "model_seed": model_seed,
    }
    if train != expected_train:
        raise RuntimeError(f"Train configuration mismatch in {leaf}")
    if dict(manifest.get("lora_config", {})) != LORA_CONFIG:
        raise RuntimeError(f"LoRA configuration mismatch in {leaf}")
    implementation = dict(dict(manifest.get("provenance", {})).get("implementation_sha256", {}))
    campaign_implementation = dict(contract["implementation"])
    expected_implementation = {
        name: campaign_implementation[name]["sha256"]
        for name in ("trainer", "esmc_lora", "train_lr_pair_ranker_v1", "pair_features")
    }
    if implementation != expected_implementation:
        raise RuntimeError(f"Implementation SHA mismatch in {leaf}")
    inputs = dict(manifest.get("inputs", {}))
    for name in ("interactions", "proteins", "families"):
        if dict(inputs.get(name, {})).get("sha256") != campaign_implementation[name]["sha256"]:
            raise RuntimeError(f"Input SHA mismatch for {name} in {leaf}")
    observed = dict(manifest.get("observed_rows", {}))
    full = dict(manifest.get("full_fold_sampling_audit", {}))
    for name in ("train_positive", "train_negative", "test_positive", "test_negative"):
        if observed.get(name) != full.get(f"n_{name}"):
            raise RuntimeError(f"Observed/full row mismatch for {name} in {leaf}")
    audit = dict(manifest.get("observed_subset_audit", {}))
    if audit.get("train_test_pair_identity_overlap") != 0:
        raise RuntimeError(f"Pair leakage in {leaf}")
    if split == "family" and audit.get("train_test_family_overlap") != 0:
        raise RuntimeError(f"Family leakage in {leaf}")
    if split == "resource" and audit.get("held_out_resource_present_in_train_positive") is not False:
        raise RuntimeError(f"Held-out resource leakage in {leaf}")
    for path in (
        ("frozen_pca_lgbm_report", "pr_auc"),
        ("frozen_metrics", "pr_auc"),
        ("lora_metrics", "pr_auc"),
        ("lora_pca_lgbm_report", "pr_auc"),
    ):
        if not _finite_metric(manifest, *path):
            raise RuntimeError(f"Non-finite metric {path} in {leaf}")
    if split == "resource":
        for model in (
            "frozen_pca_lgbm",
            "frozen_neural_head",
            "lora_neural_head",
            "lora_pca_lgbm",
        ):
            if not _finite_metric(manifest, "resource_stratum_metrics", "exclusive", "metrics", model, "pr_auc"):
                raise RuntimeError(f"Non-finite exclusive metric {model} in {leaf}")
    checksums = {
        "adapter.pt": manifest.get("adapter_sha256"),
        "pair_head.pt": manifest.get("pair_head_sha256"),
        "adapter_config.json": dict(manifest.get("provenance", {})).get("adapter_config_sha256"),
        "pair_head_config.json": dict(manifest.get("provenance", {})).get("pair_head_config_sha256"),
        "test_predictions.tsv": dict(manifest.get("provenance", {})).get("test_predictions_sha256"),
    }
    for name, expected in checksums.items():
        observed_sha = _sha256(leaf / name)
        if observed_sha != expected:
            raise RuntimeError(f"Checksum mismatch for {name} in {leaf}")
    return manifest


def _cross_seed_check(manifests: list[dict[str, object]], *, split: str, held_out: str) -> None:
    if len(manifests) != len(MODEL_SEEDS):
        raise RuntimeError(f"Cross-seed check for {split}/{held_out} needs three manifests.")
    invariants = {
        "train row hash": [dict(item["observed_subset_audit"])["train_row_identity_sha256"] for item in manifests],
        "test row hash": [dict(item["observed_subset_audit"])["test_row_identity_sha256"] for item in manifests],
        "test counts": [
            (
                dict(item["observed_rows"])["test_positive"],
                dict(item["observed_rows"])["test_negative"],
            )
            for item in manifests
        ],
        "batch plans": [
            tuple(dict(item["batching_contract"])["frozen_and_lora_batch_plan_sha256"])
            for item in manifests
        ],
        "prefix sequence contract": [
            dict(item["prefix_cache_contract"])["sequence_contract_sha256"]
            for item in manifests
        ],
    }
    for label, values in invariants.items():
        if any(value != values[0] for value in values[1:]):
            raise RuntimeError(f"Cross-seed {label} mismatch for {split}/{held_out}.")


def _command(output: Path, *, split: str, fold_index: int, model_seed: int) -> list[str]:
    return [
        "uv",
        "run",
        "--frozen",
        "--extra",
        "predict",
        "python",
        str(TRAINER),
        "--interactions",
        str(INTERACTIONS),
        "--proteins",
        str(PROTEINS),
        "--families",
        str(FAMILIES),
        "--output-dir",
        str(output),
        "--split",
        split,
        "--fold-index",
        str(fold_index),
        "--negative-ratio",
        "5",
        "--family-folds",
        "3",
        "--epochs",
        "3",
        "--batch-size",
        "8",
        "--gradient-accumulation",
        "1",
        "--inference-batch-size",
        "8",
        "--length-bucketed-batches",
        "--max-sequence-length",
        "2048",
        "--projection-dim",
        "128",
        "--head-hidden-dim",
        "256",
        "--lora-learning-rate",
        "0.0001",
        "--head-learning-rate",
        "0.001",
        "--weight-decay",
        "0.01",
        "--gradient-clip",
        "1.0",
        "--rank",
        "8",
        "--alpha",
        "16",
        "--dropout",
        "0.05",
        "--last-n-layers",
        "8",
        "--sampling-seed",
        str(SAMPLING_SEED),
        "--model-seed",
        str(model_seed),
        "--device",
        "cuda",
    ]


def _gpu_temperature_c() -> int:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return int(completed.stdout.strip().splitlines()[0])


def _run_and_tee(command: list[str], log_path: Path, *, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        output_lock = threading.Lock()

        def emit(line: str) -> None:
            with output_lock:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)

        emit(json.dumps({"event": "command", "argv": command}) + "\n")
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            start_new_session=True,
        )
        stop_guard = threading.Event()
        guard_error: list[str] = []

        def signal_process_group(value: signal.Signals) -> bool:
            try:
                os.killpg(process.pid, value)
                return True
            except ProcessLookupError:
                return False

        def thermal_guard() -> None:
            paused = False
            pause_started = 0.0
            try:
                while not stop_guard.wait(THERMAL_POLL_SECONDS):
                    if process.poll() is not None:
                        break
                    temperature = _gpu_temperature_c()
                    if not paused and temperature >= THERMAL_PAUSE_C:
                        if not signal_process_group(signal.SIGSTOP):
                            break
                        paused = True
                        pause_started = time.time()
                        emit(
                            json.dumps(
                                {
                                    "event": "thermal_guard_pause",
                                    "temperature_c": temperature,
                                    "pause_threshold_c": THERMAL_PAUSE_C,
                                }
                            )
                            + "\n"
                        )
                    elif paused and temperature <= THERMAL_RESUME_C:
                        if not signal_process_group(signal.SIGCONT):
                            break
                        paused = False
                        emit(
                            json.dumps(
                                {
                                    "event": "thermal_guard_resume",
                                    "temperature_c": temperature,
                                    "paused_seconds": time.time() - pause_started,
                                    "resume_threshold_c": THERMAL_RESUME_C,
                                }
                            )
                            + "\n"
                        )
            except Exception as exc:  # pragma: no cover - hardware/runtime guard
                guard_error.append(repr(exc))
                emit(json.dumps({"event": "thermal_guard_error", "error": repr(exc)}) + "\n")
                if process.poll() is None:
                    if paused:
                        signal_process_group(signal.SIGCONT)
                    signal_process_group(signal.SIGTERM)
            finally:
                if paused and process.poll() is None:
                    signal_process_group(signal.SIGCONT)

        guard_thread = threading.Thread(target=thermal_guard, name="pyccc-lora-thermal-guard", daemon=True)
        guard_thread.start()
        assert process.stdout is not None
        try:
            for line in process.stdout:
                emit(line)
            code = process.wait()
        except BaseException:
            stop_guard.set()
            if process.poll() is None:
                signal_process_group(signal.SIGCONT)
                signal_process_group(signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    signal_process_group(signal.SIGKILL)
                    process.wait()
            raise
        finally:
            stop_guard.set()
            guard_thread.join(timeout=10)
    if guard_error:
        raise RuntimeError(f"Thermal guard failed: {guard_error[0]}")
    if code != 0:
        raise RuntimeError(f"Training command failed with exit code {code}; see {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the immutable 27-fold human ESMC LoRA campaign.")
    parser.add_argument("--campaign-root", type=Path, default=DEFAULT_CAMPAIGN_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    campaign_root = args.campaign_root.resolve()
    contract = _campaign_contract()
    matrix = [
        {
            "split": split,
            "fold_index": fold_index,
            "held_out": held_out,
            "model_seed": model_seed,
            "output": str(_leaf(campaign_root, split, fold_index, held_out, model_seed)),
        }
        for split, folds in EXPECTED_FOLDS.items()
        for fold_index, held_out, _, _ in folds
        for model_seed in MODEL_SEEDS
    ]
    if args.dry_run:
        print(json.dumps({"contract": contract, "matrix": matrix}, indent=2))
        return

    campaign_root.mkdir(parents=True, exist_ok=True)
    contract_path = campaign_root / "campaign_contract.json"
    if contract_path.exists():
        observed_contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if observed_contract != contract:
            raise RuntimeError("Campaign contract or implementation SHA changed; start a new campaign root.")
    else:
        _write_json(contract_path, contract)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    _preflight(env)
    lock_path = Path(str(contract["execution"]["lock_file"]))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"GPU campaign lock is already held: {lock_path}") from exc

    state: dict[str, object] = {
        "format": "pyccc_human_esmc_lora_formal_state_v1",
        "campaign_root": str(campaign_root),
        "expected_runs": 27,
        "runs": {},
    }
    state_path = campaign_root / "campaign_state.json"
    started = time.time()
    for split, folds in EXPECTED_FOLDS.items():
        for fold_index, held_out, _, _ in folds:
            manifests = []
            for model_seed in MODEL_SEEDS:
                run_id = f"{split}.fold_{fold_index}.model_seed_{model_seed}"
                leaf = _leaf(campaign_root, split, fold_index, held_out, model_seed)
                log_path = campaign_root / "logs" / f"{run_id}.log"
                if leaf.exists():
                    manifest = _validate_complete_leaf(
                        leaf,
                        split=split,
                        fold_index=fold_index,
                        held_out=held_out,
                        model_seed=model_seed,
                        contract=contract,
                    )
                    status = "validated_existing"
                else:
                    leaf.parent.mkdir(parents=True, exist_ok=True)
                    command = _command(
                        leaf,
                        split=split,
                        fold_index=fold_index,
                        model_seed=model_seed,
                    )
                    print(
                        json.dumps(
                            {
                                "event": "formal_run_start",
                                "run_id": run_id,
                                "completed_before": len(state["runs"]),
                                "elapsed_campaign_seconds": time.time() - started,
                            }
                        ),
                        flush=True,
                    )
                    run_started = time.time()
                    _run_and_tee(command, log_path, env=env)
                    manifest = _validate_complete_leaf(
                        leaf,
                        split=split,
                        fold_index=fold_index,
                        held_out=held_out,
                        model_seed=model_seed,
                        contract=contract,
                    )
                    status = "completed"
                    print(
                        json.dumps(
                            {
                                "event": "formal_run_complete",
                                "run_id": run_id,
                                "elapsed_seconds": time.time() - run_started,
                            }
                        ),
                        flush=True,
                    )
                manifests.append(manifest)
                state["runs"][run_id] = {
                    "status": status,
                    "output": str(leaf),
                    "manifest_sha256": _sha256(leaf / "manifest.json"),
                }
                _write_json(state_path, state)
            _cross_seed_check(manifests, split=split, held_out=held_out)

    summary_dir = campaign_root / "summary"
    summary_json = summary_dir / "27run_point_estimate.json"
    summary_tsv = summary_dir / "27run_rows.tsv"
    summary_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "uv",
            "run",
            "--frozen",
            "python",
            str(SUMMARIZER),
            "--input-root",
            str(campaign_root / "runs"),
            "--output-json",
            str(summary_json),
            "--output-tsv",
            str(summary_tsv),
            "--expected-model-seeds",
            "0,1,2",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    print(completed.stdout, end="")
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    if summary.get("n_manifests") != 27 or summary.get("issues") or summary.get("missing_folds"):
        raise RuntimeError("The 27-run artifact campaign completed but failed the integrity summary.")
    state["status"] = "complete"
    state["elapsed_seconds"] = time.time() - started
    state["summary"] = str(summary_json)
    _write_json(state_path, state)


if __name__ == "__main__":
    main()
