"""Evaluate the fixed self-play checkpoints and opening/tail validation retention.

Run from the repository root after the fixed-budget training run completes:
  PYTHONPATH=/private/tmp/chess-training-runtime-20261130 .venv/bin/python \
    experiments/2026-11-30-hikaru-opening-tail-selfplay-01/evaluate_diagnostics.py

These diagnostics never train a model or select a checkpoint. The optional
--full-human-validation output is separate from the primary opening/tail task.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "chess"))

import torch

from scr.evaluate_models import compare_values, load_benchmark
from scr.experiment import write_json
from scr.human_data import iter_batches, load_manifest, supervision_counts
from scr.rl_interface import load_model
from scr.supervised import evaluate_batches


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text())


def check_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} differs from protocol: expected {expected!r}, got {actual!r}")


def validate_inputs(protocol_path, run, benchmark, dataset):
    """Validate frozen identities and populations before writing any diagnostics."""
    protocol = read_json(protocol_path)
    metadata, summary = read_json(run / "config.json"), read_json(run / "summary.json")
    config, training = metadata["config"], protocol["training"]
    if summary.get("status") != "completed" or summary.get("games_completed") != training["iterations"]:
        raise ValueError("Diagnostics require the completed fixed-budget training run")
    # The two prose fields describe objectives; every operational training
    # parameter is checked, including missing keys rather than silently skipping.
    for key, value in training.items():
        if key not in {"policy_supervision", "value_supervision"}:
            check_equal(config.get(key), value, f"Training {key}")
    check_equal(config.get("initialization"), "checkpoint_weights", "Training initialization")
    baseline_path = resolve(config["resume"])
    baseline_hash = sha256(baseline_path)
    check_equal(baseline_hash, protocol["baseline_sha256"], "Supervised baseline SHA256")
    check_equal(baseline_hash, config.get("initialization_checkpoint_sha256"), "Initialization SHA256")
    check_equal(sha256(resolve(protocol["baseline_checkpoint"])), baseline_hash, "Protocol baseline SHA256")

    curve_games = protocol["value_curve_games"]
    if (not curve_games or curve_games != sorted(set(curve_games))
            or curve_games[0] != 0 or curve_games[-1] != training["iterations"]):
        raise ValueError("Diagnostic checkpoints must begin at zero and end at the fixed final candidate")
    recorded = {entry["game"]: entry for entry in summary.get("checkpoints", [])}
    checkpoints = {}
    for game in curve_games:
        if game not in recorded:
            raise ValueError(f"No checkpoint recorded in summary for game {game}")
        entry = recorded[game]
        local = run / "checkpoints" / Path(entry["path"]).name
        path = local if local.is_file() else resolve(entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for game {game}: {path}")
        if game == 0:
            check_equal(entry["step"], 0, "Initial checkpoint update")
        if game == training["iterations"]:
            check_equal(entry["step"], summary["optimizer_steps"], "Final checkpoint update")
        checkpoints[game] = path

    games = [json.loads(line) for line in (run / "games.jsonl").read_text().splitlines() if line.strip()]
    check_equal([row["game"] for row in games], list(range(1, training["iterations"] + 1)), "Training game log")
    update_count = sum(bool(line.strip()) for line in (run / "updates.jsonl").read_text().splitlines())
    check_equal(update_count, summary["optimizer_steps"], "Training update log count")

    _, benchmark_manifest = load_benchmark(benchmark)
    check_equal(benchmark_manifest.get("checkpoint_sha256"), baseline_hash, "Benchmark generator SHA256")
    for key in ("games", "sims", "max_plies", "temperature", "seed", "threads", "root_noise"):
        check_equal(benchmark_manifest["settings"].get(key), protocol["value_benchmark"][key], f"Benchmark {key}")
    if protocol["value_benchmark"].get("freeze_before_training"):
        if datetime.fromisoformat(benchmark_manifest["completed_at"]) > datetime.fromisoformat(metadata["started_at"]):
            raise ValueError("The benchmark was not frozen before training started")

    retention = protocol["human_retention"]
    check_equal(retention["split"], "validation", "Human retention split")
    check_equal(retention["used_for_selection"], False, "Human candidate selection")
    windows = {key: retention[key] for key in ("policy_opening_plies", "value_tail_plies")}
    check_equal(windows, protocol["baseline_supervision"], "Human retention supervision windows")
    manifest = load_manifest(dataset)
    supervised_config_path = baseline_path.parent.parent / "config.json"
    supervised_config = read_json(supervised_config_path)
    check_equal(sha256(dataset / "manifest.json"), supervised_config["dataset_manifest_sha256"],
                "Human dataset manifest SHA256")
    for key, value in windows.items():
        check_equal(supervised_config.get(key), value, f"Supervised initialization {key}")
    counts = supervision_counts(dataset, **windows)["splits"][retention["split"]]
    for key in ("policy_positions", "value_positions"):
        check_equal(counts[key], retention[key], f"Human retention {key}")

    files = [protocol_path, baseline_path, supervised_config_path, run / "config.json", run / "summary.json",
             run / "games.jsonl", run / "updates.jsonl", benchmark / "manifest.json", benchmark / "games.jsonl",
             dataset / "manifest.json", dataset / "games.jsonl", *checkpoints.values()]
    files.extend(dataset / shard["path"] for shard in manifest["shards"] if shard["split"] == retention["split"])
    input_hashes = {str(path.resolve()): sha256(path) for path in files}
    # iter_batches verifies these again before decoding; include the exact shard
    # identities in the diagnostic configuration as well.
    for shard in manifest["shards"]:
        if shard["split"] == retention["split"]:
            check_equal(input_hashes[str((dataset / shard["path"]).resolve())], shard["sha256"],
                        f"Human validation shard {shard['path']} SHA256")
    return protocol, baseline_path, checkpoints, input_hashes, counts


def evaluate_retention(baseline, candidate, baseline_path, candidate_path, dataset, protocol, *, full=False):
    specification = protocol["human_retention"]
    windows = {key: None if full else specification[key] for key in ("policy_opening_plies", "value_tail_plies")}
    counts = supervision_counts(dataset, **windows)["splits"][specification["split"]]
    opening, tail = windows["policy_opening_plies"], windows["value_tail_plies"]
    previous_use = ("Validation was previously inspected and used to monitor/select the supervised initialization; "
                    "these are retention diagnostics, not untouched test evidence.")
    config = {
        "dataset": str(dataset), "split": specification["split"], **windows,
        "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
        "policy_population": ("Hikaru turns across full recorded games; full-action probabilities" if full else
                              f"Hikaru turns among the first {opening} recorded plies; full-action probabilities"),
        "value_population": ("Both players across full recorded games; recorded PGN outcomes" if full else
                             f"Both players among the last {tail} recorded plies; recorded PGN outcomes"),
        "window_semantics": "One ply is one player move. Use pre-move positions; tail boundaries use the complete recorded game.",
        "expected_policy_sample_count": counts["policy_positions"],
        "expected_value_sample_count": counts["value_positions"], "games": counts["games"],
        "used_for_selection": False, "previous_use_note": previous_use,
        "diagnostic_role": "secondary whole-game validation" if full else "primary opening-policy/tail-value retention",
        "limitations": [previous_use, "Human outcomes include resignations/timeouts and are not perfect-play values."]
                       + (["Full-game policy imitation includes middle/tail positions absent from supervised policy training; "
                           "it is descriptive and is not playing strength."] if full else []),
    }
    result = {"config": config,
              "baseline": {"checkpoint": str(baseline_path), "checkpoint_sha256": sha256(baseline_path)},
              "candidate": {"checkpoint": str(candidate_path), "checkpoint_sha256": sha256(candidate_path)}}
    for name, model in (("baseline", baseline), ("candidate", candidate)):
        metrics = evaluate_batches(model, iter_batches(dataset, specification["split"], 128, **windows), device="cpu")
        check_equal(metrics["policy_sample_count"], counts["policy_positions"], f"{name} policy evaluation count")
        check_equal(metrics["value_sample_count"], counts["value_positions"], f"{name} value evaluation count")
        result[name]["metrics"] = metrics
        print(f"Human {specification['split']} {'full-game' if full else 'opening/tail'} {name}: {metrics}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--benchmark-dir", type=Path)
    parser.add_argument("--human-dataset-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--full-human-validation", action="store_true",
                        help="Also write separate whole-game human_full_validation.json diagnostics")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("threads must be positive")
    protocol_path = args.protocol.resolve()
    protocol = read_json(protocol_path)
    run = resolve(args.run_dir or protocol["training_run"])
    benchmark = resolve(args.benchmark_dir or protocol["value_benchmark"]["directory"])
    dataset = resolve(args.human_dataset_dir or protocol["human_retention"]["dataset"])
    protocol, baseline_path, checkpoints, input_hashes, counts = validate_inputs(protocol_path, run, benchmark, dataset)
    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(), "status": "running",
        "selection": protocol["candidate_selection"], "device": "cpu", "threads": args.threads,
        "batch_size": 128, "bootstrap_samples": 2000, "bootstrap_seed": 1,
        "input_sha256": input_hashes, "script_sha256": sha256(__file__),
        "torch_version": str(torch.__version__), "human_split": protocol["human_retention"]["split"],
        "human_supervision_windows": protocol["baseline_supervision"], "human_counts": counts,
        "include_full_human_validation": args.full_human_validation,
        "population_note": "Frozen self-play benchmark and previously inspected human validation remain separate; neither selects the candidate.",
    }
    write_json(run / "diagnostics_config.json", metadata)
    try:
        torch.set_num_threads(args.threads)
        torch.manual_seed(1)
        baseline = load_model(baseline_path, device="cpu")
        curve = []
        for game, path in checkpoints.items():
            candidate = load_model(path, device="cpu")
            if game == 0:
                before, after = baseline.state_dict(), candidate.state_dict()
                if before.keys() != after.keys() or not all(torch.equal(tensor, after[name]) for name, tensor in before.items()):
                    raise ValueError("Starting self-play weights differ from the supervised baseline")
            metrics = compare_values(baseline, candidate, benchmark, batch_size=128, bootstrap_samples=2000, seed=1)
            curve.append({"game": game, "checkpoint": str(path), "checkpoint_sha256": sha256(path), "metrics": metrics})
            write_json(run / "value_curve.json", curve)
            print(f"Game {game}: fixed-benchmark value MSE {metrics['all']['candidate']['mse']}", flush=True)
        final_path = checkpoints[protocol["training"]["iterations"]]
        retention = evaluate_retention(baseline, candidate, baseline_path, final_path, dataset, protocol)
        write_json(run / "human_retention.json", retention)
        if args.full_human_validation:
            full = evaluate_retention(baseline, candidate, baseline_path, final_path, dataset, protocol, full=True)
            write_json(run / "human_full_validation.json", full)
        if any(sha256(path) != value for path, value in input_hashes.items()):
            raise ValueError("A diagnostic input changed during evaluation")
        metadata.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat())
        write_json(run / "diagnostics_config.json", metadata)
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error=f"{type(exc).__name__}: {exc}", completed_at=datetime.now(timezone.utc).isoformat())
        write_json(run / "diagnostics_config.json", metadata)
        raise


if __name__ == "__main__":
    main()
