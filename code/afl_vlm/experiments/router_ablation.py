"""Build an isolated, reproducible Router selection experiment from a frozen profile."""

from __future__ import annotations

import copy
import re
import subprocess
from pathlib import Path

from afl_vlm.config import load_config, resolved_public_config, validate_config
from afl_vlm.data.afvlm_cm import scan_partitions
from afl_vlm.experiments.router_ablation_preparation import identity, sha256_file
from afl_vlm.scheduling.train_plan import (
    load_system_profile,
    load_train_plan,
    optimizer_steps_for_epochs,
)

GROUPS = {"A": "shuffled_router", "B": "router", "C": "all_components"}
MANIFEST_SCHEMA = 2


def group_output_directory(experiment: Path, scale: str, seed: int, group: str) -> Path:
    """Place group outputs beside the shared router_selection experiment tree."""
    return experiment.parent.parent / GROUPS[group] / experiment.name / scale / f"seed_{seed}"


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value) or value.endswith("."):
        raise ValueError(f"Invalid experiment/profile name: {value!r}")
    return value


def code_version(repo: Path) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    files = sorted(
        {
            *repo.glob("code/afl_vlm/**/*.py"),
            *repo.glob("scripts/ablations/*.py"),
            *repo.glob("configs/ablations/router_selection/*.yaml"),
            repo / "scripts/run_experiment.py",
        }
    )
    return {
        "git_commit": commit,
        "source_sha256": identity(
            {path.relative_to(repo).as_posix(): sha256_file(path) for path in files}
        ),
    }


def inputs(config: dict) -> tuple[dict, list[str]]:
    dataset = config["dataset"]
    files = {}
    for key in ("partition_root", "image_root"):
        dataset[key] = str(Path(dataset[key]).resolve())
    if dataset.get("require_images", True) and not Path(dataset["image_root"]).is_dir():
        raise FileNotFoundError(f"Image root missing: {dataset['image_root']}")
    partition_root = Path(dataset["partition_root"])
    _, clients = scan_partitions(dataset)
    for client in clients:
        files[client.train_file.relative_to(partition_root).as_posix()] = sha256_file(
            client.train_file
        )
    evaluation = config["evaluation"]
    for split in {
        evaluation.get("periodic_split", "validation"),
        evaluation.get("final_split", "final"),
    }:
        filename = {"validation": "val", "final": "test"}.get(split, split)
        for task in dataset["tasks"]:
            path = partition_root / task / f"{filename}.json"
            files[path.relative_to(partition_root).as_posix()] = sha256_file(path)

    plans = {}
    for key in ("train_plan", "system_profile"):
        path = Path(config["federation"][key]).resolve()
        config["federation"][key] = str(path)
        plans[key] = {"path": str(path), "sha256": sha256_file(path)}
    events = load_train_plan(config["federation"]["train_plan"])
    system = load_system_profile(config["federation"]["system_profile"])
    data_by_id = {
        client.client_id: (client.task, client.dataset, client.num_samples) for client in clients
    }
    if {
        client.id: (client.task, client.dataset, client.num_samples) for client in system
    } != data_by_id:
        raise ValueError("The system profile does not match this data partition")
    rounds = config["federation"]["rounds"]
    if (
        set((event.client_id, event.local_round) for event in events)
        != {(client, i) for client in data_by_id for i in range(rounds)}
        or len(events) != len(data_by_id) * rounds
        or len({e.event_id for e in events}) != len(events)
    ):
        raise ValueError("The asynchronous Plan does not cover each client and round exactly once")
    training = config["training"]
    if any(
        (event.task, event.dataset) != data_by_id[event.client_id][:2]
        or event.local_steps
        != optimizer_steps_for_epochs(
            data_by_id[event.client_id][2],
            training["local_epochs"],
            training["batch_size"],
            training["gradient_accumulation"],
        )
        for event in events
    ):
        raise ValueError("The Plan task or local budget differs from the frozen configuration")

    models = {}
    for key in ("model_path", "vision_tower_path"):
        path = Path(config["model"][key]).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Local model directory missing: {path}")
        config["model"][key] = str(path)
        inventory = {}
        for item in sorted(path.rglob("*")):
            if item.is_file() and ".cache" not in item.relative_to(path).parts:
                stat = item.stat()
                inventory[item.relative_to(path).as_posix()] = [stat.st_size, stat.st_mtime_ns]
        if "config.json" not in inventory:
            raise FileNotFoundError(f"Local model config.json missing: {path}")
        models[key] = {"path": str(path), "inventory_sha256": identity(inventory)}
    return {"plans": plans, "partition_files_sha256": files, "models": models}, sorted(data_by_id)


def build_configs(
    repo: Path, base_path: Path, experiment: Path, scale: int, seed: int
) -> tuple[dict, dict[str, dict], dict, list[str]]:
    base = resolved_public_config(load_config(base_path))
    if not base.get("experiment_profile", {}).get("immutable_snapshot"):
        raise ValueError("Use a generated, frozen ours_router profile as the common recipe")
    if base["method"]["name"] != "ours_router" or base["dataset"]["clients_per_task"] != scale:
        raise ValueError("The profile is not ours_router at the requested client scale")
    if (
        base["training"].get("batch_size_scope") != "reference_ddp"
        or "reference_world_size" not in base["training"]
    ):
        raise ValueError("The ablation needs a frozen reference-DDP batch layout")
    if base["model"]["lora"].get("train_mm_projector", False):
        raise ValueError("The ablation requires a frozen multimodal projector")
    if "selection_ablation_mode" in base["method"]["params"] or "router_selection_ablation" in base:
        raise ValueError("Start from a formal profile, without ablation settings")
    if base["method"]["params"].get("server_calibration_enabled") is True:
        base["method"]["params"]["server_calibration_enabled"] = False
    base["runtime"].update(backend="client_ddp", executor_policy="fixed")
    base["output"].pop("directory", None)
    base["output"]["overwrite"] = False
    validate_config(base)
    input_ids, clients = inputs(base)
    common = copy.deepcopy(base)
    common["run"].pop("seed", None)
    version = code_version(repo)
    scale_spec = {
        "source_config": str(base_path),
        "code": version,
        "inputs": input_ids,
        "common_config": common,
    }
    recipe_id = identity({"scale": scale_spec, "seed": seed})
    base["run"]["seed"] = seed
    scale_name = f"{scale}clients"
    run_root = experiment / scale_name / f"seed_{seed}"
    prep_dir = run_root / "shared_preparation"
    variants = {}
    for group, mode in GROUPS.items():
        config = copy.deepcopy(base)
        overlay = load_config(repo / "configs" / "ablations" / "router_selection" / f"{group}.yaml")
        expected = {"params": {"conflict_penalty": 0.0, "selection_ablation_mode": mode}}
        if resolved_public_config(overlay) != {"method": expected}:
            raise ValueError(f"Ablation group {group} may only configure its selection mode")
        config["method"]["params"].update(expected["params"])
        config["output"]["directory"] = str(
            group_output_directory(experiment, scale_name, seed, group)
        )
        config["router_selection_ablation"] = {
            "phase": "formal",
            "shared_directory": str(prep_dir),
            "recipe_id": recipe_id,
        }
        validate_config(config)
        variants[group] = config
    prep = copy.deepcopy(variants["B"])
    prep["output"]["directory"] = str(prep_dir)
    prep["router_selection_ablation"]["phase"] = "prepare"
    return prep, variants, scale_spec, clients
