"""Report only comparable results from one Router selection experiment."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from afl_vlm.experiments.router_ablation import GROUPS, MANIFEST_SCHEMA, group_output_directory
from afl_vlm.experiments.router_ablation_preparation import read_json, write_json

TASK_METRICS = {
    "cls": "accuracy",
    "caption": "FCIT_caption_average",
    "vqa": "VQA_accuracy",
    "chart_vqa": "answer_accuracy",
    "visual_reasoning": "answer_accuracy",
    "grounding": "IoU@0.5_accuracy",
}


def json_lines(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def score(metrics: dict, task: str) -> float | None:
    value = metrics.get("per_task", {}).get(task, {}).get(TASK_METRICS[task])
    return value if isinstance(value, (float, int)) and math.isfinite(value) else None


def run_measures(directory: Path, run: dict, seed: int) -> tuple[dict, dict]:
    final = read_json(directory / "metrics.json")
    checkpoints = {
        (row["server_version"], row["split"]): row
        for row in json_lines(directory / "task_metrics.jsonl")
    }
    checkpoints[(final["server_version"], final["split"])] = final
    measures, last_accepted = {}, {}
    ratios, actual_ratios = Counter(), Counter()
    elements, local_seconds = [], []
    total_bytes = uploads = eligible = changed = 0
    for event in json_lines(directory / "events.jsonl"):
        if event["accepted"]:
            last_accepted[event["task"]] = event["server_version_after"]
        for metadata in event["result_metadata"]:
            row = metadata.get("router_diagnostics")
            if not row:
                continue
            selection = row["ablation_selection"]
            if (
                selection["preparation_id"] != run["preparation_id"]
                or selection["experiment_seed"] != seed
                or selection["mode"] != run["mode"]
            ):
                raise ValueError(f"Unexpected selection provenance in {directory}")
            uploads += 1
            wire = row["communication"]
            elements.append(row["local"]["trainable_lora_elements"])
            total_bytes += wire["factor_tensor_bytes"]
            elapsed = row["local"].get("local_wall_time_seconds")
            if elapsed is not None:
                local_seconds.append(elapsed)
            for detail in selection["modules"].values():
                k, rank = detail["calibrated_rank"], detail["candidate_rank"]
                ratios[f"{k}/{rank}"] += 1
                actual_ratios[f"{detail['selected_count']}/{rank}"] += 1
                delta = detail["changed_vs_unshuffled"]
                if k < rank and delta is not None:
                    eligible += 1
                    changed += int(delta > 0)
    if not uploads:
        raise ValueError(f"No formal upload diagnostics in {directory}")
    changes = {}
    final_scores = []
    for task in TASK_METRICS:
        value = score(final, task)
        final_scores.append(value)
        measures[f"final_{task}"] = value
        version = last_accepted.get(task)
        exact = checkpoints.get((version, final["split"]))
        completion = score(exact, task) if exact is not None else None
        changes[task] = {
            "last_accepted_version": version,
            "final_split": final["split"],
            "at_completion": completion,
            "final": value,
            "status": "no_accepted_update"
            if version is None
            else "missing_exact_same_split_evaluation"
            if exact is None
            else "missing_task_score"
            if completion is None or value is None
            else "available",
        }
        measures[f"completion_minus_final_{task}"] = (
            completion - value if completion is not None and value is not None else None
        )
    measures["six_task_average"] = (
        mean(final_scores) if all(value is not None for value in final_scores) else None
    )
    stats = read_json(directory / "system_stats.json")
    measures.update(
        formal_wall_seconds=run.get("wall_seconds"),
        local_train_wall_seconds_sum=sum(local_seconds) if len(local_seconds) == uploads else None,
        cuda_peak_allocated_bytes=stats.get("cuda_peak_allocated_bytes"),
        cuda_peak_reserved_bytes=stats.get("cuda_peak_reserved_bytes"),
        trainable_lora_mean=mean(elements),
        trainable_lora_min=min(elements),
        trainable_lora_max=max(elements),
        uploaded_factor_bytes=total_bytes,
        upload_count=uploads,
    )
    return measures, {
        "task_completion": changes,
        "calibrated_k_over_r": dict(ratios),
        "selected_k_over_r": dict(actual_ratios),
        "eligible_shuffled_module_events": eligible if run["mode"] == GROUPS["A"] else None,
        "changed_shuffled_module_events": changed if run["mode"] == GROUPS["A"] else None,
    }


def summarize(experiment: Path) -> tuple[list[dict], list[dict]]:
    manifest = read_json(experiment / "manifest.json")
    schema = manifest["schema"]
    if schema not in (1, MANIFEST_SCHEMA):
        raise ValueError("Unsupported Router ablation manifest")
    runs, buckets = [], defaultdict(list)
    for scale, spec in sorted(manifest["scales"].items()):
        for seed_text, seed_record in sorted(spec["seeds"].items(), key=lambda pair: int(pair[0])):
            seed = int(seed_text)
            for group, mode in GROUPS.items():
                run = seed_record["groups"].get(group, {})
                status = run.get("status", "not_started")
                row = {
                    "scale": scale,
                    "seed": seed,
                    "group": group,
                    "mode": mode,
                    "status": status,
                    "preparation_id": run.get("preparation_id"),
                    "output": run.get("output"),
                    "error": run.get("error"),
                    "measures": {},
                    "diagnostics": {},
                }
                if status == "completed":
                    expected = (
                        experiment / scale / f"seed_{seed}" / f"{group}_{mode}"
                        if schema == 1
                        else group_output_directory(experiment, scale, seed, group)
                    )
                    if Path(run["output"]).resolve() != expected.resolve():
                        raise ValueError(
                            "Recorded run path is outside the expected experiment layout"
                        )
                    try:
                        row["measures"], row["diagnostics"] = run_measures(expected, run, seed)
                    except FileNotFoundError as exc:
                        row.update(status="missing_result", error=str(exc))
                runs.append(row)
                buckets[(scale, group)].append(row)
    aggregate = []
    for (scale, group), rows in buckets.items():
        completed = [row["measures"] for row in rows if row["status"] == "completed"]
        metrics = sorted({name for measures in completed for name in measures})
        summary = {
            "scale": scale,
            "group": group,
            "statuses": dict(Counter(row["status"] for row in rows)),
            "measures": {},
        }
        for name in metrics:
            values = [row[name] for row in completed if row.get(name) is not None]
            summary["measures"][name] = {
                "n": len(values),
                "mean": mean(values) if values else None,
                "sample_stddev": stdev(values) if len(values) >= 2 else None,
            }
        aggregate.append(summary)
    return runs, aggregate


def write_summary(experiment: Path) -> Path:
    runs, aggregate = summarize(experiment)
    out = experiment / "summary"
    out.mkdir(exist_ok=True)
    write_json(out / "per_seed.json", {"primary_metrics": TASK_METRICS, "runs": runs})
    write_json(out / "across_seeds.json", aggregate)
    fields = ["scale", "seed", "group", "mode", "status", "preparation_id", "output", "error"]
    metric_names = sorted({name for row in runs for name in row["measures"]})
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields + metric_names)
    writer.writeheader()
    for row in runs:
        writer.writerow({**{name: row[name] for name in fields}, **row["measures"]})
    (out / "per_seed.csv").write_text(buf.getvalue(), encoding="utf-8", newline="")
    return out
