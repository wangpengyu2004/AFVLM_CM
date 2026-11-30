"""Launch selected Router ablation groups using a shared, immutable preparation."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from afl_vlm.experiments.router_ablation import (  # noqa: E402
    GROUPS,
    MANIFEST_SCHEMA,
    build_configs,
    safe_name,
)
from afl_vlm.experiments.router_ablation_preparation import (  # noqa: E402
    check_preparation,
    read_json,
    write_json,
)


@contextmanager
def manifest_lock(experiment: Path) -> Iterator[None]:
    path = experiment / ".manifest.lock"
    deadline = time.monotonic() + 15
    while True:
        try:
            handle = path.open("x", encoding="utf-8")
        except FileExistsError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for manifest lock: {path}") from exc
            time.sleep(0.1)
        else:
            break
    try:
        with handle:
            handle.write(f"{os.getpid()}\n")
        yield
    finally:
        path.unlink()


def launch(config: dict, config_path: Path, record: dict, sync: Callable[[], None]) -> None:
    output = Path(config["output"]["directory"])
    started = time.perf_counter()
    try:
        if output.exists() or config_path.exists():
            raise FileExistsError(f"Ablation target already exists: {output} / {config_path}")
        write_json(config_path, config)
        record.update(status="running", config=str(config_path), output=str(output))
        sync()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=gpu",
                str(ROOT / "scripts" / "run_experiment.py"),
                "--runtime-backend",
                "client_ddp",
                "--config",
                str(config_path),
            ],
            cwd=ROOT,
            check=True,
        )
        expected = (
            "preparation.json"
            if config["router_selection_ablation"]["phase"] == "prepare"
            else "metrics.json"
        )
        if not (output / expected).is_file():
            raise RuntimeError(f"Training process did not produce {expected}")
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        record["status"] = "completed"
    finally:
        record["wall_seconds"] = time.perf_counter() - started
        sync()


def orchestrate(
    experiment: Path,
    profile: str,
    scale: int,
    seed: int,
    groups: list[str],
    prepare_only: bool,
    prep: dict,
    variants: dict,
    scale_spec: dict,
    clients: list[str],
) -> None:
    experiment.mkdir(parents=True, exist_ok=True)
    manifest_path = experiment / "manifest.json"
    legacy_lock = experiment / ".launch.lock"
    if legacy_lock.exists():
        raise RuntimeError(
            f"An earlier launcher holds {legacy_lock}. Check that run or use a new ID."
        )
    scale_name, seed_name = f"{scale}clients", str(seed)
    directory = Path(prep["output"]["directory"])
    config_dir = directory.parent / "configs"
    recipe_id = prep["router_selection_ablation"]["recipe_id"]

    def seed_record(manifest: dict) -> dict:
        return manifest["scales"][scale_name]["seeds"][seed_name]

    def publish(record: dict, *, group: str | None = None) -> None:
        with manifest_lock(experiment):
            manifest = read_json(manifest_path)
            seed_run = seed_record(manifest)
            if group is None:
                seed_run["preparation"] = record
            else:
                seed_run["groups"][group] = record
            write_json(manifest_path, manifest)

    def assert_groups_available(record: dict) -> None:
        for group in groups:
            if (
                group in record["groups"]
                or Path(variants[group]["output"]["directory"]).exists()
                or (config_dir / f"{group}.json").exists()
            ):
                raise FileExistsError(
                    f"Group {group} already has a run. Select another group or ID."
                )

    with manifest_lock(experiment):
        manifest = (
            read_json(manifest_path)
            if manifest_path.exists()
            else {
                "schema": MANIFEST_SCHEMA,
                "profile": profile,
                "code": scale_spec["code"],
                "scales": {},
            }
        )
        if manifest["schema"] != MANIFEST_SCHEMA:
            raise ValueError("This experiment uses an older output layout. Choose a new ID.")
        if manifest["profile"] != profile or manifest["code"] != scale_spec["code"]:
            raise ValueError("This experiment ID belongs to a different profile or source version")
        scale_record = manifest["scales"].setdefault(
            scale_name,
            {
                "spec": scale_spec,
                "seeds": {},
            },
        )
        if scale_record["spec"] != scale_spec:
            raise ValueError("The configuration or inputs changed. Choose a new experiment ID.")
        record = scale_record["seeds"].setdefault(seed_name, {"preparation": {}, "groups": {}})
        assert_groups_available(record)
        prepared = record["preparation"]
        owns_preparation = not prepared
        if owns_preparation:
            config_dir.mkdir(parents=True, exist_ok=True)
            prepared["status"] = "queued"
            write_json(manifest_path, manifest)

    if owns_preparation:
        launch(prep, config_dir / "prepare.json", prepared, lambda: publish(prepared))
    if prepared["status"] in {"queued", "running"}:
        raise RuntimeError("Shared preparation is still running. Retry after it completes.")
    if prepared["status"] != "completed":
        raise RuntimeError("Shared preparation is incomplete. Use a fresh experiment ID.")

    metadata = check_preparation(directory, recipe_id, clients)
    preparation_id = metadata["preparation_id"]
    group_records = {
        group: {
            "mode": GROUPS[group], "preparation_id": preparation_id, "status": "queued",
        }
        for group in groups
    }
    with manifest_lock(experiment):
        manifest = read_json(manifest_path)
        record = seed_record(manifest)
        assert_groups_available(record)
        prepared = record["preparation"]
        if prepared.get("preparation_id", preparation_id) != preparation_id:
            raise ValueError("The shared preparation ID has changed")
        prepared["preparation_id"] = preparation_id
        record["groups"].update(group_records)
        write_json(manifest_path, manifest)
    if prepare_only:
        print(f"Shared preparation: {directory} ({preparation_id})")
        return

    failures = []
    for group, group_record in group_records.items():
        config = variants[group]
        config["router_selection_ablation"]["preparation_id"] = preparation_id
        try:
            launch(
                config, config_dir / f"{group}.json", group_record,
                lambda key=group, row=group_record: publish(row, group=key),
            )
        except Exception as exc:
            failures.append(group)
            print(f"Group {group} failed: {exc}", file=sys.stderr)
    if failures:
        raise RuntimeError(f"Failed groups: {', '.join(failures)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", type=safe_name, required=True)
    parser.add_argument("--profile", type=safe_name, required=True)
    parser.add_argument("--scale", type=int, choices=(2, 5, 10), required=True)
    parser.add_argument("--seed", type=int, default=42)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--group", choices=GROUPS, help="Run just one group")
    selection.add_argument(
        "--groups", choices=GROUPS, nargs="+",
        help="Run these groups in the given order. Default: A, B, C",
    )
    selection.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Unsupported for formal training")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.resume:
        parser.error("Formal resume is unsupported. Use a new experiment ID for a failed group.")
    if args.groups and len(args.groups) != len(set(args.groups)):
        parser.error("--groups cannot contain duplicate groups")
    os.chdir(ROOT)
    experiment = ROOT / "runs" / "ablations" / "router_selection" / args.experiment_id
    base_path = (
        ROOT
        / "experiment_profiles"
        / args.profile
        / "configs"
        / f"{args.scale}clients"
        / "ours_router.yaml"
    )
    prep, variants, scale_spec, clients = build_configs(
        ROOT, base_path, experiment, args.scale, args.seed
    )
    groups = args.groups or list(GROUPS)
    if args.group:
        groups = [args.group]
    if args.prepare_only:
        groups = []
    if args.dry_run:
        import json

        print(
            json.dumps(
                {
                    "experiment": str(experiment),
                    "clients": len(clients),
                    "seed": args.seed,
                    "plans": scale_spec["inputs"]["plans"],
                    "preparation": prep["output"]["directory"],
                    "preparation_exists": Path(prep["output"]["directory"]).exists(),
                    "groups": [
                        {
                            "group": key,
                            "mode": GROUPS[key],
                            "output": variants[key]["output"]["directory"],
                            "output_exists": Path(variants[key]["output"]["directory"]).exists(),
                        }
                        for key in groups
                    ],
                },
                indent=2,
            )
        )
        return
    orchestrate(
        experiment,
        args.profile,
        args.scale,
        args.seed,
        groups,
        args.prepare_only,
        prep,
        variants,
        scale_spec,
        clients,
    )


if __name__ == "__main__":
    main()
