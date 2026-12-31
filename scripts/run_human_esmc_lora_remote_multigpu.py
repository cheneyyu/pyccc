from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import run_human_esmc_lora_formal as formal


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN_ROOT = (
    ROOT / "results/dbfree_lora_formal/human_esmc300m_lora_r8_remote194_multigpu_v1"
)


def _direct_python_command(command: list[str]) -> list[str]:
    """Replace the local uv prefix with this interpreter without changing trainer args."""

    expected_prefix = ["uv", "run", "--frozen", "--extra", "predict", "python"]
    if command[: len(expected_prefix)] != expected_prefix:
        raise RuntimeError(f"Unexpected formal command prefix: {command[:6]}")
    return [sys.executable, *command[len(expected_prefix) :]]


def _gpu_inventory(gpu_indices: tuple[int, ...]) -> list[dict[str, object]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    available: dict[int, dict[str, object]] = {}
    for line in completed.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 4:
            raise RuntimeError(f"Unexpected nvidia-smi inventory line: {line!r}")
        index = int(fields[0])
        available[index] = {
            "physical_index": index,
            "name": fields[1],
            "uuid": fields[2],
            "memory_mib": int(fields[3]),
        }
    selected = []
    for index in gpu_indices:
        if index not in available:
            raise RuntimeError(f"Requested GPU index {index} is absent.")
        item = available[index]
        if item["name"] != "NVIDIA L40" or int(item["memory_mib"]) < 40_000:
            raise RuntimeError(f"GPU {index} is not the expected >=40 GiB NVIDIA L40: {item}")
        selected.append(item)
    return selected


def _implementation_contract() -> dict[str, object]:
    implementation = formal._implementation_contract()
    implementation["orchestrator"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": formal._sha256(Path(__file__).resolve()),
    }
    return implementation


def _campaign_contract(
    *, gpu_indices: tuple[int, ...], gpu_inventory: list[dict[str, object]]
) -> dict[str, object]:
    return {
        "format": "pyccc_human_esmc_lora_remote_multigpu_campaign_v1",
        "training_species": ["human"],
        "model_seeds": list(formal.MODEL_SEEDS),
        "sampling_seed": formal.SAMPLING_SEED,
        "expected_run_count": 27,
        "folds": {
            split: [
                {
                    "fold_index": fold_index,
                    "held_out": held_out,
                    "n_train_positive": train_positive,
                    "n_test_positive": test_positive,
                }
                for fold_index, held_out, train_positive, test_positive in folds
            ]
            for split, folds in formal.EXPECTED_FOLDS.items()
        },
        "train_config": formal.TRAIN_CONFIG,
        "lora_config": formal.LORA_CONFIG,
        "implementation": _implementation_contract(),
        "execution": {
            "host": os.uname().nodename,
            "python": sys.executable,
            "cuda_device_order": "PCI_BUS_ID",
            "physical_gpu_indices": list(gpu_indices),
            "gpu_inventory": gpu_inventory,
            "model_seed_to_physical_gpu": {
                str(seed): gpu_indices[position]
                for position, seed in enumerate(formal.MODEL_SEEDS)
            },
            "parallelism": len(gpu_indices),
            "one_model_seed_per_gpu": True,
            "thermal_control": "none_hardware_managed",
            "output_leaf_must_not_preexist_unless_complete_and_validated": True,
        },
    }


def _preflight(env: dict[str, str]) -> None:
    for split, expected in formal.EXPECTED_FOLDS.items():
        payload = formal._run_json(
            [
                sys.executable,
                str(formal.TRAINER),
                "--preflight-only",
                "--split",
                split,
                "--family-folds",
                "3",
                "--sampling-seed",
                str(formal.SAMPLING_SEED),
            ],
            env=env,
        )
        observed = payload.get("folds", [])
        if len(observed) != len(expected):
            raise RuntimeError(f"Preflight {split} fold count changed: {len(observed)}")
        for item, expected_fold in zip(observed, expected, strict=True):
            index, held_out, train_positive, test_positive = expected_fold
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


def _run_and_tee(
    command: list[str],
    log_path: Path,
    *,
    env: dict[str, str],
    run_id: str,
    output_lock: threading.Lock,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(json.dumps({"event": "command", "argv": command}) + "\n")
        log.flush()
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
        assert process.stdout is not None
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if '"event": "train_epoch_complete"' in line or '"event": "prefix_cache_complete"' in line:
                    with output_lock:
                        print(f"[{run_id}] {line}", end="", flush=True)
            code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        if code != 0:
            raise subprocess.CalledProcessError(code, command)


def _seed_worker(
    *,
    model_seed: int,
    physical_gpu: int,
    campaign_root: Path,
    contract: dict[str, object],
    base_env: dict[str, str],
    state: dict[str, object],
    state_path: Path,
    state_lock: threading.Lock,
    output_lock: threading.Lock,
) -> None:
    env = base_env.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
    for split, folds in formal.EXPECTED_FOLDS.items():
        for fold_index, held_out, _, _ in folds:
            run_id = f"{split}.fold_{fold_index}.model_seed_{model_seed}"
            leaf = formal._leaf(campaign_root, split, fold_index, held_out, model_seed)
            log_path = campaign_root / "logs" / f"{run_id}.log"
            started = time.time()
            if leaf.exists():
                manifest = formal._validate_complete_leaf(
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
                command = _direct_python_command(
                    formal._command(
                        leaf,
                        split=split,
                        fold_index=fold_index,
                        model_seed=model_seed,
                    )
                )
                with output_lock:
                    print(
                        json.dumps(
                            {
                                "event": "formal_run_start",
                                "run_id": run_id,
                                "physical_gpu": physical_gpu,
                            }
                        ),
                        flush=True,
                    )
                _run_and_tee(
                    command,
                    log_path,
                    env=env,
                    run_id=run_id,
                    output_lock=output_lock,
                )
                manifest = formal._validate_complete_leaf(
                    leaf,
                    split=split,
                    fold_index=fold_index,
                    held_out=held_out,
                    model_seed=model_seed,
                    contract=contract,
                )
                status = "completed"
            with state_lock:
                state["runs"][run_id] = {
                    "status": status,
                    "physical_gpu": physical_gpu,
                    "output": str(leaf),
                    "manifest_sha256": formal._sha256(leaf / "manifest.json"),
                    "elapsed_seconds": time.time() - started,
                }
                formal._write_json(state_path, state)
            with output_lock:
                print(
                    json.dumps(
                        {
                            "event": "formal_run_complete",
                            "run_id": run_id,
                            "physical_gpu": physical_gpu,
                            "elapsed_seconds": time.time() - started,
                        }
                    ),
                    flush=True,
                )


def _acquire_gpu_locks(gpu_indices: tuple[int, ...]):
    handles = []
    for index in gpu_indices:
        path = Path(f"/tmp/pyccc_human_esmc_lora_gpu{index}.lock")
        handle = path.open("w", encoding="utf-8")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            for opened in handles:
                opened.close()
            handle.close()
            raise RuntimeError(f"GPU campaign lock is already held: {path}") from exc
        handles.append(handle)
    return handles


def _final_validation(
    *, campaign_root: Path, contract: dict[str, object], env: dict[str, str]
) -> dict[str, object]:
    for split, folds in formal.EXPECTED_FOLDS.items():
        for fold_index, held_out, _, _ in folds:
            manifests = [
                formal._validate_complete_leaf(
                    formal._leaf(campaign_root, split, fold_index, held_out, model_seed),
                    split=split,
                    fold_index=fold_index,
                    held_out=held_out,
                    model_seed=model_seed,
                    contract=contract,
                )
                for model_seed in formal.MODEL_SEEDS
            ]
            formal._cross_seed_check(manifests, split=split, held_out=held_out)

    summary_dir = campaign_root / "summary"
    summary_json = summary_dir / "27run_point_estimate.json"
    summary_tsv = summary_dir / "27run_rows.tsv"
    summary_dir.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            sys.executable,
            str(formal.SUMMARIZER),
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
        raise RuntimeError("The 27-run campaign completed but failed the integrity summary.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the frozen human ESMC LoRA matrix on three remote L40 GPUs."
    )
    parser.add_argument("--campaign-root", type=Path, default=DEFAULT_CAMPAIGN_ROOT)
    parser.add_argument("--gpu-indices", default="1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    gpu_indices = tuple(int(value) for value in args.gpu_indices.split(",") if value.strip())
    if len(gpu_indices) != len(formal.MODEL_SEEDS) or len(set(gpu_indices)) != len(gpu_indices):
        raise ValueError("Exactly three distinct physical GPU indices are required.")
    inventory = _gpu_inventory(gpu_indices)
    contract = _campaign_contract(gpu_indices=gpu_indices, gpu_inventory=inventory)
    campaign_root = args.campaign_root.resolve()
    if args.dry_run:
        print(json.dumps({"contract": contract}, indent=2))
        return

    campaign_root.mkdir(parents=True, exist_ok=True)
    contract_path = campaign_root / "campaign_contract.json"
    if contract_path.exists():
        observed = json.loads(contract_path.read_text(encoding="utf-8"))
        if observed != contract:
            raise RuntimeError("Campaign contract or implementation SHA changed; use a new campaign root.")
    else:
        formal._write_json(contract_path, contract)

    base_env = os.environ.copy()
    base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    _preflight(base_env)
    lock_handles = _acquire_gpu_locks(gpu_indices)
    state: dict[str, object] = {
        "format": "pyccc_human_esmc_lora_remote_multigpu_state_v1",
        "campaign_root": str(campaign_root),
        "expected_runs": 27,
        "runs": {},
    }
    state_path = campaign_root / "campaign_state.json"
    state_lock = threading.Lock()
    output_lock = threading.Lock()
    started = time.time()
    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(
                    _seed_worker,
                    model_seed=model_seed,
                    physical_gpu=gpu_indices[position],
                    campaign_root=campaign_root,
                    contract=contract,
                    base_env=base_env,
                    state=state,
                    state_path=state_path,
                    state_lock=state_lock,
                    output_lock=output_lock,
                )
                for position, model_seed in enumerate(formal.MODEL_SEEDS)
            ]
            for future in as_completed(futures):
                future.result()
        summary = _final_validation(campaign_root=campaign_root, contract=contract, env=base_env)
        state["status"] = "complete"
        state["elapsed_seconds"] = time.time() - started
        state["summary"] = str(campaign_root / "summary" / "27run_point_estimate.json")
        state["scientific_status"] = summary.get("status")
        formal._write_json(state_path, state)
    finally:
        for handle in lock_handles:
            handle.close()


if __name__ == "__main__":
    main()
