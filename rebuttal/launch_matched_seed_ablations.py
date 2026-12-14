#!/usr/bin/env python3
"""Run the predeclared 80 matched BRACS7/BRACS3 text-ablation training jobs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_CONFIG = {
    "BRACS7": {
        "base_config": Path(r"C:\Users\Administrator\Desktop\实验结果汇总\bracs7-conch\对比实验\三倍率文本\debug_logs\run_config.json"),
        "split_dir": Path(r"C:\Users\Administrator\Desktop\new spilt"),
        "master_csv": Path(r"C:\Users\Administrator\Desktop\new spilt\bracs7_master.csv"),
        "source_prompt_root": Path(r"D:\bracs7\text feature"),
        "prompt_prefix": "bracs7_conch_text_features_",
        "task": "task_bracs_multires_7class",
        "class_order": ["Type_N", "Type_PB", "Type_UDH", "Type_FEA", "Type_ADH", "Type_DCIS", "Type_IC"],
        "control_code": 7,
    },
    "BRACS3": {
        "base_config": Path(r"C:\Users\Administrator\Desktop\实验结果汇总\bracs3-conch\消融实验\5x10x20x_text\debug_logs\run_config.json"),
        "split_dir": Path(r"C:\Users\Administrator\Desktop\实验结果汇总\bracs3-conch\数据划分task_bracs_multires_3class_100"),
        "master_csv": Path(r"D:\bracs7\TTTT\TPPR-MIL - plip\dataset_csv\bracs3_master.csv"),
        "source_prompt_root": Path(r"C:\Users\Administrator\Desktop\实验结果汇总\bracs3-conch\文本特征"),
        "prompt_prefix": "bracs3_conch_text_features_",
        "task": "task_bracs_multires_3class",
        "class_order": ["Type_N/PB/UDH", "Type_ADH/FEA", "Type_DCIS/IC"],
        "control_code": 3,
    },
}
FEATURE_ROOT = Path(r"D:\数据---------------------------------------------------------------------\bracs\bracs-conch")
TRAINING_ROOT_DEFAULT = Path(r"C:\Users\Administrator\Desktop\实验结果汇总\TPPR-MIL11")
OVERLAY_ROOT_DEFAULT = Path(r"D:\xuniranse\实验结果整理\PSM_MIL_Reviewer5_MatchedSeeds_20261214\env_overlay")
OUTPUT_ROOT_DEFAULT = Path(r"D:\xuniranse\实验结果整理\PSM_MIL_Reviewer5_MatchedSeeds_20261214")
MODEL_SEEDS = (2022, 2023)
VARIANTS = ("FULL", "RANDOM_SEMANTIC", "CLASS_SHUFFLED_SEMANTIC", "NO_TEXT_GUIDANCE")
SCALES = ("5x", "10x", "20x")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def write_status(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def split_ids(split_file: Path) -> dict[str, list[str]]:
    with split_file.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        if not {"train", "val", "test"}.issubset(columns):
            raise ValueError(f"Unexpected split columns in {split_file}: {reader.fieldnames}")
        result = {name: [] for name in ("train", "val", "test")}
        for row in reader:
            for name in result:
                value = (row.get(name) or "").strip()
                if value:
                    result[name].append(value)
    return result


def build_arg_parser_from_source(training_main: Path, overlay_root: Path):
    # Execute only imports and parser declarations, stopping before parse_args() and
    # before any data/model initialization. This keeps the saved run config aligned
    # with the exact training CLI without modifying the source tree.
    sys.path.insert(0, str(overlay_root))
    source = training_main.read_text(encoding="utf-8-sig")
    marker = "args = parser.parse_args()"
    if marker not in source:
        raise RuntimeError(f"Could not locate parser boundary in {training_main}")
    prefix = source.split(marker, 1)[0]
    namespace: dict[str, Any] = {"__file__": str(training_main), "__name__": "_matched_seed_arg_parser"}
    exec(compile(prefix, str(training_main), "exec"), namespace)
    return namespace["parser"]


def config_to_argv(config: dict[str, Any], parser) -> tuple[list[str], list[str]]:
    actions: dict[str, list[Any]] = defaultdict(list)
    for action in parser._actions:
        if action.dest and action.dest != "help":
            actions[action.dest].append(action)
    argv: list[str] = []
    ignored: list[str] = []
    for dest, value in config.items():
        candidates = actions.get(dest, [])
        if not candidates:
            ignored.append(dest)
            continue
        if value is None:
            continue
        if isinstance(value, bool):
            matching = []
            for action in candidates:
                name = action.__class__.__name__
                if name == "_StoreTrueAction" and value:
                    matching.append(action)
                elif name == "_StoreFalseAction" and not value:
                    matching.append(action)
            if matching:
                option = next((x for x in matching[0].option_strings if x.startswith("--")), None)
                if option is not None:
                    argv.append(option)
                continue
            if any(action.default == value for action in candidates):
                continue
            raise ValueError(f"Cannot preserve boolean config {dest}={value!r} with current parser actions")
        action = next((x for x in candidates if x.option_strings and x.__class__.__name__ == "_StoreAction"), None)
        if action is None:
            action = next((x for x in candidates if x.option_strings), None)
        if action is None:
            ignored.append(dest)
            continue
        option = next((x for x in action.option_strings if x.startswith("--")), action.option_strings[0])
        argv.append(option)
        if isinstance(value, (list, tuple)):
            argv.extend(str(item) for item in value)
        elif isinstance(value, dict):
            argv.append(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        else:
            argv.append(str(value))
    return argv, ignored


def gpu_free_mib() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    values = [int(line.strip().split()[0]) for line in result.stdout.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("nvidia-smi returned no GPU free-memory value")
    return max(values)


def nvidia_snapshot() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return result.stdout.strip()


def check_inputs(training_root: Path, overlay_root: Path, output_root: Path) -> dict[str, Any]:
    main_path = training_root / "main.py"
    required_source = [main_path, training_root / "core_utils.py", training_root / "model_MultiRes.py", training_root / "datasets" / "dataset_generic.py"]
    for path in required_source:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (overlay_root / "h5py" / "__init__.py", overlay_root / "datasets" / "__init__.py"):
        if not path.is_file():
            raise FileNotFoundError(f"Isolated Python overlay is incomplete: {path}")
    input_summary: dict[str, Any] = {"training_main": str(main_path), "training_main_sha256": sha256(main_path), "datasets": {}}
    for dataset, settings in DATASET_CONFIG.items():
        for path in (settings["base_config"], settings["master_csv"], *[settings["split_dir"] / f"splits_{i}.csv" for i in range(5)]):
            if not path.is_file():
                raise FileNotFoundError(path)
        config_blob = json.loads(settings["base_config"].read_text(encoding="utf-8-sig"))
        base_args = config_blob.get("args", config_blob)
        if not isinstance(base_args, dict):
            raise TypeError(f"Expected args object in {settings['base_config']}")
        with settings["master_csv"].open("r", newline="", encoding="utf-8-sig") as stream:
            master = list(csv.DictReader(stream))
        master_ids = {row.get("slide_id", "").strip() for row in master if row.get("slide_id", "").strip()}
        folds = {}
        union: set[str] = set()
        for fold in range(5):
            split_path = settings["split_dir"] / f"splits_{fold}.csv"
            membership = split_ids(split_path)
            for role, ids in membership.items():
                missing_from_master = sorted(set(ids) - master_ids)
                if missing_from_master:
                    raise ValueError(f"{dataset} split {fold} has {len(missing_from_master)} IDs absent from master CSV")
                union.update(ids)
            folds[str(fold)] = {"counts": {role: len(ids) for role, ids in membership.items()}, "split_sha256": sha256(split_path)}
        missing_files = []
        for slide_id in sorted(union):
            for scale in SCALES:
                feature = FEATURE_ROOT / f"pt_files_{scale}" / f"{slide_id}.pt"
                if not feature.is_file():
                    missing_files.append(str(feature))
            map_info = FEATURE_ROOT / "multi_zoom_map" / f"{slide_id}_map_info.pt"
            if not map_info.is_file():
                missing_files.append(str(map_info))
        if missing_files:
            raise FileNotFoundError("Missing feature/map inputs: " + ", ".join(missing_files[:8]))
        input_summary["datasets"][dataset] = {
            "base_config": str(settings["base_config"]),
            "base_config_sha256": sha256(settings["base_config"]),
            "master_csv": str(settings["master_csv"]),
            "master_csv_sha256": sha256(settings["master_csv"]),
            "split_dir": str(settings["split_dir"]),
            "master_slide_count": len(master_ids),
            "five_split_union_count": len(union),
            "five_splits": folds,
            "prompt_sources": {},
            "task": base_args.get("task"),
            "n_classes": base_args.get("n_classes"),
        }
        for scale in SCALES:
            prompt = settings["source_prompt_root"] / f"{settings['prompt_prefix']}{scale}.pt"
            if not prompt.is_file():
                raise FileNotFoundError(prompt)
            input_summary["datasets"][dataset]["prompt_sources"][scale] = {"path": str(prompt), "bytes": prompt.stat().st_size, "sha256": sha256(prompt)}
    source_records = []
    for source_file in sorted(training_root.rglob("*.py")):
        if any(part in {".git", "__pycache__"} for part in source_file.parts):
            continue
        source_records.append({"relative_path": str(source_file.relative_to(training_root)), "bytes": source_file.stat().st_size, "sha256": sha256(source_file)})
    source_manifest = output_root / "training_source_manifest.csv"
    write_status(source_manifest, source_records)
    input_summary["training_source_manifest"] = str(source_manifest)
    input_summary["training_source_count"] = len(source_records)
    input_summary["training_source_manifest_sha256"] = sha256(source_manifest)
    input_summary["feature_root"] = str(FEATURE_ROOT)
    input_summary["feature_asset_count_per_dataset"] = 535 * 4
    feature_summary_path = output_root / "feature_cache_summary.json"
    if not feature_summary_path.is_file():
        raise FileNotFoundError(f"Feature-cache content hashes must be recorded before training: {feature_summary_path}")
    feature_summary = json.loads(feature_summary_path.read_text(encoding="utf-8"))
    feature_manifest = Path(feature_summary["feature_cache_manifest"])
    if sha256(feature_manifest) != feature_summary["feature_cache_manifest_sha256"]:
        raise ValueError("Feature-cache manifest SHA-256 does not match its summary")
    input_summary["feature_cache_summary"] = feature_summary
    input_summary["experiment_output_root"] = str(output_root)
    return input_summary


def main() -> None:
    parser_cli = argparse.ArgumentParser()
    parser_cli.add_argument("--training-root", type=Path, default=TRAINING_ROOT_DEFAULT)
    parser_cli.add_argument("--overlay-root", type=Path, default=OVERLAY_ROOT_DEFAULT)
    parser_cli.add_argument("--output-root", type=Path, default=OUTPUT_ROOT_DEFAULT)
    parser_cli.add_argument("--min-free-mib", type=int, default=6000)
    parser_cli.add_argument("--gpu-poll-seconds", type=int, default=30)
    parser_cli.add_argument("--max-gpu-wait-hours", type=float, default=8.0)
    parser_cli.add_argument("--retry-failed", action="store_true")
    args = parser_cli.parse_args()
    training_root = args.training_root.resolve()
    overlay_root = args.overlay_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    input_summary = check_inputs(training_root, overlay_root, output_root)
    atomic_json(output_root / "input_audit_summary.json", input_summary)
    training_main = training_root / "main.py"
    model_parser = build_arg_parser_from_source(training_main, overlay_root)

    control_meta: dict[tuple[str, int], dict[str, Any]] = {}
    for dataset in DATASET_CONFIG:
        for seed in MODEL_SEEDS:
            p = output_root / "controls" / dataset / f"seed_{seed}" / "control_metadata.json"
            if not p.is_file():
                raise FileNotFoundError(f"Generate control features first: {p}")
            control_meta[(dataset, seed)] = json.loads(p.read_text(encoding="utf-8"))

    jobs: list[dict[str, Any]] = []
    for dataset in DATASET_CONFIG:
        for fold in range(5):
            for seed in MODEL_SEEDS:
                for variant in VARIANTS:
                    meta = control_meta[(dataset, seed)]
                    jobs.append({
                        "run_id": f"{dataset}_fold{fold}_seed{seed}_{variant}",
                        "pair_id": f"{dataset}_fold{fold}_seed{seed}",
                        "dataset": dataset,
                        "split_id": fold,
                        "model_seed": seed,
                        "variant": variant,
                        "random_semantic_seed": meta["control_seeds"]["random_semantic"] if variant == "RANDOM_SEMANTIC" else None,
                        "class_shuffle_seed": meta["control_seeds"]["class_shuffled_semantic"] if variant == "CLASS_SHUFFLED_SEMANTIC" else None,
                        "class_shuffle_permutation": meta["class_shuffle_permutation"] if variant == "CLASS_SHUFFLED_SEMANTIC" else None,
                    })
    order_path = output_root / "matched_run_order.csv"
    write_status(order_path, [{**job, "status": "planned"} for job in jobs])

    status_path = output_root / "matched_run_status.csv"
    events_path = output_root / "matched_run_events.jsonl"
    rows: list[dict[str, Any]] = []
    if status_path.is_file():
        with status_path.open("r", newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    by_id = {row.get("run_id"): row for row in rows}

    env = os.environ.copy()
    extra_path = str(overlay_root)
    env["PYTHONPATH"] = extra_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8:replace"

    pending = [job for job in jobs if by_id.get(job["run_id"], {}).get("status") != "completed"]
    if not pending:
        print("All 80 matched runs are already marked completed; nothing to launch.", flush=True)
        return
    print(f"Prepared {len(jobs)} planned runs; {len(pending)} remain. GPU: {nvidia_snapshot()}", flush=True)

    wait_deadline = time.monotonic() + args.max_gpu_wait_hours * 3600
    while gpu_free_mib() < args.min_free_mib:
        free = gpu_free_mib()
        event = {"timestamp": utc_now(), "state": "waiting_for_gpu", "free_mib": free, "required_free_mib": args.min_free_mib, "gpu": nvidia_snapshot()}
        append_jsonl(events_path, event)
        print(f"{event['timestamp']} waiting for GPU memory: {free} MiB free; need {args.min_free_mib} MiB", flush=True)
        if time.monotonic() >= wait_deadline:
            raise TimeoutError("GPU did not reach the configured free-memory threshold before the wait deadline")
        time.sleep(args.gpu_poll_seconds)

    for job in pending:
        while gpu_free_mib() < args.min_free_mib:
            free = gpu_free_mib()
            event = {"timestamp": utc_now(), "state": "waiting_for_gpu_before_run", "run_id": job["run_id"], "free_mib": free, "required_free_mib": args.min_free_mib, "gpu": nvidia_snapshot()}
            append_jsonl(events_path, event)
            print(f"{event['timestamp']} waiting before {job['run_id']}: {free} MiB free", flush=True)
            if time.monotonic() >= wait_deadline:
                raise TimeoutError("GPU memory threshold was not available before the configured deadline")
            time.sleep(args.gpu_poll_seconds)
        previous = by_id.get(job["run_id"], {})
        if previous.get("status") in ("failed", "interrupted") and not args.retry_failed:
            raise RuntimeError(f"Run {job['run_id']} has prior status {previous.get('status')}; pass --retry-failed to resume it")
        dataset = job["dataset"]
        seed = int(job["model_seed"])
        fold = int(job["split_id"])
        variant = job["variant"]
        settings = DATASET_CONFIG[dataset]
        base_blob = json.loads(settings["base_config"].read_text(encoding="utf-8-sig"))
        config = dict(base_blob.get("args", base_blob))
        control = control_meta[(dataset, seed)]
        prompt_paths = {}
        for scale in SCALES:
            if variant == "RANDOM_SEMANTIC":
                prompt_paths[scale] = output_root / "controls" / dataset / f"seed_{seed}" / "random_semantic" / f"{dataset.lower()}_conch_text_features_{scale}.pt"
            elif variant == "CLASS_SHUFFLED_SEMANTIC":
                prompt_paths[scale] = output_root / "controls" / dataset / f"seed_{seed}" / "class_shuffled_semantic" / f"{dataset.lower()}_conch_text_features_{scale}.pt"
            else:
                prompt_paths[scale] = settings["source_prompt_root"] / f"{settings['prompt_prefix']}{scale}.pt"
        run_dir = output_root / "runs" / dataset / f"fold_{fold}" / f"seed_{seed}" / variant
        exp_code = f"MATCHED_{dataset}_F{fold}_{variant}"
        result_dir = run_dir / f"{exp_code}_s{seed}"
        if result_dir.exists() and job["run_id"] not in by_id and any(result_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an unmanifested output directory: {result_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)
        config.update({
            "data_root_dir": str(FEATURE_ROOT),
            "csv_path": str(settings["master_csv"]),
            "split_dir": str(settings["split_dir"]),
            "task": settings["task"],
            "model_type": "ThreeBranchABMIL_TEXT",
            "mode": "multi_res",
            "multires_preset": "5_10_20",
            "max_epochs": 20,
            "seed": seed,
            "k": 5,
            "k_start": fold,
            "k_end": fold + 1,
            "results_dir": str(run_dir),
            "exp_code": exp_code,
            "es_metric": "auc",
            "early_stopping": False,
            "early_stop_patience": None,
            "early_stop_min_epoch": None,
            "no_preload": True,
            "text_prompt_5x_path": str(prompt_paths["5x"]),
            "text_prompt_10x_path": str(prompt_paths["10x"]),
            "text_prompt_20x_path": str(prompt_paths["20x"]),
            "disable_text_gate": variant == "NO_TEXT_GUIDANCE",
            "disable_text_classifier": variant == "NO_TEXT_GUIDANCE",
        })
        argv, ignored = config_to_argv(config, model_parser)
        parsed = vars(model_parser.parse_args(argv))
        expected = {
            "dataset": dataset,
            "variant": variant,
            "model_seed": seed,
            "split_id": fold,
            "max_epochs": 20,
            "es_metric": "auc",
            "early_stopping": False,
            "no_preload": True,
            "disable_text_gate": variant == "NO_TEXT_GUIDANCE",
            "disable_text_classifier": variant == "NO_TEXT_GUIDANCE",
            "model_type": "ThreeBranchABMIL_TEXT",
            "text_prompt_5x_path": str(prompt_paths["5x"]),
            "text_prompt_10x_path": str(prompt_paths["10x"]),
            "text_prompt_20x_path": str(prompt_paths["20x"]),
        }
        for key, value in expected.items():
            if key in {"dataset", "variant", "model_seed"}:
                continue
            actual = parsed.get(key)
            if key == "split_id":
                actual = parsed.get("k_start")
            if actual != value:
                raise ValueError(f"CLI round-trip mismatch for {job['run_id']}: {key}={actual!r}, expected {value!r}")
        command = [sys.executable, str(training_main), *argv]
        launch_record = {
            **job,
            "status": "planned",
            "timestamp_created_utc": utc_now(),
            "base_config_path": str(settings["base_config"]),
            "base_config_sha256": sha256(settings["base_config"]),
            "results_dir_arg": str(run_dir),
            "actual_result_dir": str(result_dir),
            "control_metadata": str(output_root / "controls" / dataset / f"seed_{seed}" / "control_metadata.json"),
            "control_seeds": control["control_seeds"],
            "class_shuffle_permutation": control["class_shuffle_permutation"],
            "parsed_args": parsed,
            "ignored_legacy_config_keys": ignored,
            "command": command,
        }
        atomic_json(run_dir / "launch_config.json", launch_record)
        log_path = output_root / "logs" / f"{job['run_id']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = utc_now()
        row = {**job, "status": "running", "started_utc": started, "ended_utc": "", "exit_code": "", "run_dir": str(run_dir), "result_dir": str(result_dir), "log_path": str(log_path), "gpu_at_start": nvidia_snapshot(), "first_train_evidence": "", "metrics_files": "", "checkpoint_files": "", "error": ""}
        by_id[job["run_id"]] = row
        rows = list(by_id.values())
        write_status(status_path, rows)
        append_jsonl(events_path, {"timestamp": started, "state": "started", **job, "gpu": row["gpu_at_start"]})
        print(f"\n[{len([x for x in by_id.values() if x.get('status')=='completed'])+1}/80] Starting {job['run_id']} | GPU {row['gpu_at_start']}", flush=True)
        first_evidence = ""
        process_return = None
        start_tick = time.monotonic()
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write(json.dumps(launch_record, ensure_ascii=False, indent=2) + "\n\n")
            log.flush()
            process = subprocess.Popen(command, cwd=training_root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                if not first_evidence and re.search(r"(?i)(epoch\s*[:=]?\s*0|iter\s*[:=]?\s*1|loss\s*[:=])", line):
                    first_evidence = line.strip()[:500]
                    row["first_train_evidence"] = first_evidence
                    write_status(status_path, list(by_id.values()))
                if re.search(r"(?i)(epoch\s*[:=]?\s*\d+|val_auc|train_loss|loss\s*[:=]|results saved|finished!|traceback|error)", line):
                    print(line.rstrip()[:500], flush=True)
            process_return = process.wait()
            log.flush()
        ended = utc_now()
        metrics_files = sorted(str(p) for p in result_dir.glob("*paper_metrics*.json")) if result_dir.exists() else []
        checkpoint_files = sorted(str(p) for p in result_dir.glob("s_*checkpoint*.pt")) if result_dir.exists() else []
        success = process_return == 0 and any(Path(p).name.startswith("test_best_paper_metrics_s") for p in metrics_files) and any(Path(p).name.endswith("checkpoint.pt") or "checkpoint_auc" in Path(p).name for p in checkpoint_files)
        row.update({
            "status": "completed" if success else "failed",
            "ended_utc": ended,
            "duration_seconds": round(time.monotonic() - start_tick, 1),
            "exit_code": process_return,
            "first_train_evidence": first_evidence,
            "metrics_files": json.dumps(metrics_files, ensure_ascii=False),
            "checkpoint_files": json.dumps(checkpoint_files, ensure_ascii=False),
            "gpu_at_end": nvidia_snapshot(),
        })
        if process_return != 0:
            row["error"] = f"training process exit code {process_return}"
        elif not success:
            row["error"] = "process exited 0 but expected AUC-selected metrics/checkpoint files were not found"
        by_id[job["run_id"]] = row
        write_status(status_path, list(by_id.values()))
        append_jsonl(events_path, {"timestamp": ended, "state": row["status"], **job, "duration_seconds": row["duration_seconds"], "exit_code": process_return, "first_train_evidence": first_evidence, "metrics_files": metrics_files, "checkpoint_files": checkpoint_files})
        if not success:
            print(f"Run failed and queue paused: {job['run_id']} (see {log_path})", flush=True)
            raise RuntimeError(row["error"])
        print(f"Completed {job['run_id']} in {row['duration_seconds']}s; metrics={len(metrics_files)}, checkpoints={len(checkpoint_files)}", flush=True)

    counts = defaultdict(int)
    for row in by_id.values():
        counts[row.get("status", "unknown")] += 1
    summary = {"updated_utc": utc_now(), "planned_runs": len(jobs), "status_counts": dict(counts), "gpu": nvidia_snapshot(), "status_csv": str(status_path)}
    atomic_json(output_root / "matched_run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
