"""Persist the version-zero LoRA and reuse the existing private Router artifacts."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return (
            hashlib.file_digest(handle, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else _sha256_stream(handle)
        )


def _sha256_stream(handle: Any) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def identity(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def private_file(client: str) -> str:
    return f"client_private/{client}/router_latest.pt"


def artifact_paths(clients: Any) -> list[str]:
    return ["initial_lora.pt", *(private_file(client) for client in sorted(clients))]


def save_preparation(controller: Any, directory: Path, recipe_id: str, world_size: int) -> dict:
    import torch

    initial = controller.initialized_state
    if initial is None or not controller.capacities:
        raise RuntimeError("Preparation did not produce LoRA initialization and capacities")
    torch.save(
        {name: value.detach().cpu() for name, value in initial.items()},
        directory / "initial_lora.pt",
    )
    # Private Router weights, AdamW, scales and observation history were saved by the probe.
    metadata = {
        "schema": 1,
        "recipe_id": recipe_id,
        "world_size": world_size,
        "modules": controller.full_metadata,
        "capacities": controller.capacities,
        "files": {
            name: sha256_file(directory / name) for name in artifact_paths(controller.capacities)
        },
    }
    metadata["preparation_id"] = identity(metadata)
    write_json(directory / "preparation.json", metadata)
    return metadata


def check_preparation(directory: Path, recipe_id: str, clients: Any) -> dict:
    metadata = read_json(directory / "preparation.json")
    actual = identity({key: value for key, value in metadata.items() if key != "preparation_id"})
    if (
        metadata["schema"] != 1
        or metadata["recipe_id"] != recipe_id
        or metadata["preparation_id"] != actual
        or set(metadata["capacities"]) != set(clients)
        or set(metadata["files"]) != set(artifact_paths(clients))
    ):
        raise ValueError("Incompatible shared Router preparation")
    for name, expected in metadata["files"].items():
        if sha256_file(directory / name) != expected:
            raise ValueError(f"Shared preparation artifact changed: {name}")
    return metadata


def load_preparation(
    controller: Any, initial: dict, clients: Any, config: Any, output: Path, spec: dict
) -> dict:
    import torch

    directory = Path(spec["shared_directory"])
    metadata = read_json(directory / "preparation.json")
    capacities = metadata["capacities"]
    if (
        metadata["schema"] != 1
        or metadata["recipe_id"] != spec["recipe_id"]
        or metadata["preparation_id"] != spec["preparation_id"]
        or metadata["world_size"] != config.distributed_world_size
        or metadata["modules"] != controller.full_metadata
        or set(capacities) != set(clients)
        or controller.initialized_state is not None
        or controller.private
    ):
        raise ValueError("Shared preparation does not match clients, modules, or DDP layout")
    for modules in capacities.values():
        if set(modules) != set(controller.full_metadata) or any(
            type(row["rank"]) is not int
            or not 1 <= row["rank"] <= controller.full_metadata[name]["rank"]
            for name, row in modules.items()
        ):
            raise ValueError("Invalid shared calibrated capacity")
    state = torch.load(directory / "initial_lora.pt", map_location="cpu", weights_only=True)
    if set(state) != set(initial) or any(
        value.shape != initial[name].shape
        or value.dtype != initial[name].dtype
        or not bool(value.isfinite().all())
        for name, value in state.items()
    ):
        raise ValueError("Invalid shared version-zero LoRA factors")
    for client in clients:
        router = controller.router(client, config.seed)
        router.load_state_dict(
            torch.load(
                directory / private_file(client),
                map_location="cpu",
                weights_only=True,
            )
        )
        if not router.steps:
            raise ValueError(f"Shared Router was not warmed: {client}")
    controller.output = output
    controller.ablation_provenance = {
        "experiment_seed": config.seed,
        "preparation_id": spec["preparation_id"],
    }
    controller.capacities = copy.deepcopy(capacities)
    controller.initialized_state = {
        name: value.to(device=initial[name].device) for name, value in state.items()
    }
    return {
        "kind": "reused_full_rank_preparation",
        "preparation_id": spec["preparation_id"],
        "shared_directory": str(directory),
        "clients": len(capacities),
    }
