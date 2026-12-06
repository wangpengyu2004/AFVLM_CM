"""Router aggregation, with one commit of the final applied functional direction.

No task-frequency multiplier, historical sensitivity denominator, age term,
overlap switch or repeated penalty in the fusion coefficient.
"""

from __future__ import annotations

import copy
import math
from time import perf_counter
from typing import Any

from afl_vlm.federation.types import ServerMutation
from afl_vlm.methods.ours_hc import payload
from afl_vlm.models.base import clone_state


def full_functional_drift(base: dict, current: dict, modules: dict) -> float:
    """Exact full-support BA distance; independent of upload, sensitivity and mask."""
    return float(sum(
        payload.lora_functional_distance_sq(
            current[item["a_name"]], current[item["b_name"]],
            base[item["a_name"]], base[item["b_name"]], float(item["scaling"]),
        ) for item in modules.values()
    ))


def oldest_download_after(method: Any, key: tuple[str, int], default: int | float) -> int | float:
    return min((version for job, (version, _) in method.downloads.items() if job != key),
               default=default)


def advance_task_protection(method: Any, key: tuple[str, int], record: dict | None,
                            accepted_at: int, device: Any) -> tuple[dict, dict | None]:
    from afl_vlm.methods.ours_router.server_calibration import advance_finished_protection

    task = method.planned[key]
    finished = not any(other_task == task and job != key and job not in method.resolved
                       for job, other_task in method.planned.items())
    return advance_finished_protection(
        method.calibration_protection, task, record=record, finished=finished,
        accepted_at=accepted_at, min_norm=method.conflict_window.min_norm, device=device,
    )


def resolve_terminal(method: Any, client: str, local_round: int, outcome: str,
                     virtual_time: float | None) -> dict:
    """Resolve a scheduler-confirmed terminal job that did not reach receive()."""
    key = (client, local_round)
    terminal_outcomes = {"rejected", "failed", "cancelled", "terminated"}
    if key not in method.planned or outcome not in terminal_outcomes:
        raise ValueError("Expected a known job with an unsuccessful terminal outcome")
    report = {"client_id": client, "local_round": local_round, "outcome": outcome,
              "virtual_time": virtual_time, "already_resolved": key in method.resolved}
    if report["already_resolved"]:
        return report
    grams = method.conflict_window.grams
    device = next(iter(grams.values())).device if grams else "cpu"
    protection, finished = advance_task_protection(method, key, None, method.accepted_count, device)
    method.calibration_protection = protection
    oldest = oldest_download_after(method, key, default=math.inf)
    method.calibration_history = {v: row for v, row in method.calibration_history.items()
                                  if v > oldest}
    method.resolved.add(key)
    method.downloads.pop(key, None)
    method.choices.pop(key, None)
    if finished is not None:
        report["finished_task"] = finished
    return report


def arrive(method: Any, update: Any, context: Any) -> list[ServerMutation]:
    payload.validate(update, method.modules)
    key = (update.client_id, update.local_round)
    if (key not in method.downloads or key not in method.choices
            or update.update_id in method.seen or key in method.resolved):
        raise ValueError("Duplicate/missing conflict-router virtual download")
    version, base = method.downloads[key]
    if (version != update.base_version or version > context.version
            or method.client_tasks.get(update.client_id) != update.task
            or (method.planned and method.planned.get(key) != update.task)):
        raise ValueError("Conflict-router upload has an invalid task/version/Plan identity")
    if method.choices[key]["indices"] != update.metadata["hc_selection"]:
        raise ValueError("Upload support differs from its virtual-download choice")
    modules = copy.deepcopy(method.modules)
    for name in modules:
        if modules[name]["scaling"] is None:
            modules[name]["scaling"] = float(update.metadata["lora_metadata"][name]["scaling"])
    window = method.conflict_window
    if window.modules != modules:
        if window.clock:
            raise ValueError("Conflict functional scaling changed during the run")
        window = window._new()
        window.modules = modules
    window.to(next(iter(context.global_state.values())).device)
    selected_drift, energy = payload.functional_energies(base, context.global_state, update)
    mode = method.params.get("staleness_mode", "selected_relative")
    drift = (full_functional_drift(base, context.global_state, modules)
             if mode == "full_functional_absolute" else selected_drift)
    if not all(math.isfinite(x) and x >= 0 for x in (drift, energy)):
        raise ValueError("Invalid conflict-router functional energy")
    distance = (math.sqrt(drift) if mode == "full_functional_absolute"
                else math.sqrt(drift / (energy + method.value("eps", 1e-12))))
    if not math.isfinite(distance):
        raise ValueError("Non-finite functional staleness")
    rho = math.exp(-method.value("gamma", 1) * distance)
    original_alpha = method.value("server_step_size", 1) * rho
    unit_alpha = method.params.get("server_unit_alpha", False)
    alpha = 1.0 if unit_alpha else original_alpha
    accepted = energy >= method.value("min_update_energy", 1e-16) and original_alpha > 0
    alphas = dict.fromkeys(modules, alpha if accepted else 0.0)
    candidate = (payload.fuse(context.global_state, update, alphas) if accepted
                 else clone_state(context.global_state))
    if not payload.finite_state(candidate):
        raise ValueError("Non-finite conflict-router fusion")
    applied_indices = update.metadata["hc_selection"]
    calibration = None
    next_history = None
    next_protection = None
    next_snapshots = None
    gate_report = None
    finished = None
    need_record = False
    track_task = method.finished_protection_enabled and key in method.planned
    if method.multitask_gate_enabled:
        from afl_vlm.methods.ours_router import router_snapshots
        from afl_vlm.methods.ours_router.router_gate import calibrate_gate

        snapshot = update.metadata.get("router_inference_snapshot")
        next_snapshots = dict(method.router_snapshots)
        previous = next_snapshots.get(update.client_id)
        refresh = (router_snapshots.valid(snapshot, modules, method.params, update.client_id,
                                          update.task, update.local_round)
                   and (previous is None or previous["local_round"] < update.local_round))
        if refresh:
            next_snapshots[update.client_id] = snapshot
        started = perf_counter()
        gate_report = (calibrate_gate(context.global_state, candidate, applied_indices, modules,
                                      next_snapshots, update.task, method.params) if accepted
                       else {"status": "upload_rejected"})
        gate_report.update(snapshot_refreshed=refresh, seconds=perf_counter() - started,
                           snapshots={client: row["snapshot_id"]
                                      for client, row in next_snapshots.items()})
    if accepted and method.geometric_calibration_enabled:
        from afl_vlm.methods.ours_router.server_calibration import calibrate_candidate

        start = perf_counter()
        applied_indices, calibration = calibrate_candidate(
            base, context.global_state, candidate, update, alpha,
            history=method.calibration_history, modules=modules,
            download_version=version, arrival_version=context.version,
            regularization=method.value("server_calibration_lambda", 1.0),
            min_norm=window.min_norm,
            finished_tasks=method.calibration_protection["frozen"],
            finished_weight=method.value("server_calibration_finished_weight", 0.),
            client_weight=(method.value("server_calibration_client_weight", 1.)
                           if method.params.get("server_calibration_mode") == "b_then_a" else None),
        )
        calibration["candidate_calibration_seconds"] = perf_counter() - start
    if method.geometric_calibration_enabled:
        # Only jobs already in flight can need older writes. Future downloads
        # start from the current or newly committed version.
        resulting_version = context.version + int(accepted)
        oldest_download = oldest_download_after(method, key, resulting_version)
        next_history = {v: row for v, row in method.calibration_history.items()
                        if v > oldest_download}
        need_record = accepted and resulting_version > oldest_download
    append_start = perf_counter() if calibration is not None else None
    pending = (window.append(context.global_state, candidate, applied_indices,
                             update.task, update.update_id, method.accepted_count + 1,
                             cache_full_norms=need_record or track_task)
               if accepted else window)
    if need_record:
        next_history[resulting_version] = pending.rows[-1]
    if calibration is not None:
        calibration["history_append_seconds"] = perf_counter() - append_start
    if track_task:
        next_protection, finished = advance_task_protection(
            method, key, pending.rows[-1] if accepted else None,
            method.accepted_count + int(accepted), next(iter(context.global_state.values())).device,
        )
    selection = copy.deepcopy(method.choices[key].get("conflict_selection", {}))
    diagnostic = {
        "method": method.name, "aggregation_mode": "conflict_router",
        "update_id": update.update_id, "client_id": update.client_id, "task": update.task,
        "local_round": update.local_round, "base_version": version,
        "server_version_before": context.version, "arrival_time": update.arrival_time,
        "optimizer_steps": update.optimizer_steps, "accepted": accepted,
        "version_staleness": context.version - version,
        "functional_drift": drift, "functional_local_energy": energy,
        "relative_staleness": distance if mode == "selected_relative" else None,
        "absolute_staleness": distance if mode == "full_functional_absolute" else None,
        "staleness_mode": mode, "selected_functional_drift": selected_drift,
        "reliability": rho,
        "server_step_size": method.value("server_step_size", 1),
        "uniform_alpha": alpha if accepted else 0.0, "module_alpha": alphas,
        "accepted_updates_before": method.accepted_count,
        "accepted_updates_after": method.accepted_count + int(accepted),
        "selected_indices": update.metadata["hc_selection"],
        "selected_rank": {m: len(v) for m, v in update.metadata["hc_selection"].items()},
        "module_sensitivity": update.metadata["module_sensitivity"],
        "sensitivity_transform": update.metadata["sensitivity_transform"],
        "sensitivity_valid": update.metadata["sensitivity_valid"],
        "sensitivity_observations": update.metadata["sensitivity_observations"],
        "conflict_selection": selection,
        "conflict_window_before": window.summary(), "conflict_window_after": pending.summary(),
        "summary_scope": "one_coefficient_for_the_entire_upload",
        "local": update.metadata["hc_local"], "communication": update.metadata["hc_communication"],
    }
    if calibration is not None:
        calibration["history_factor_bytes"] = sum(
            record[side].numel() * record[side].element_size()
            for row in next_history.values() for record in row["modules"].values()
            for side in ("left", "right")
        )
        calibration["retained_version_records"] = len(next_history)
        diagnostic["server_calibration"] = calibration
    if finished is not None:
        diagnostic["finished_task_protection"] = finished
    if gate_report is not None:
        diagnostic["multitask_router_gate"] = gate_report
    if unit_alpha:
        diagnostic["server_unit_alpha"] = True
        diagnostic["original_alpha"] = original_alpha
    ablation = method.choices[key].get("ablation_selection")
    if ablation is not None:
        diagnostic["ablation_selection"] = ablation

    def commit() -> None:
        # Candidate state/model copy is already successful at this point. A
        # A rejected LoRA upload can still deliver the separate Router snapshot.
        method.modules = modules
        method.conflict_window = pending
        if next_history is not None:
            method.calibration_history = next_history
        if next_protection is not None:
            method.calibration_protection = next_protection
        if next_snapshots is not None:
            method.router_snapshots = next_snapshots
        method.seen.add(update.update_id)
        method.downloads.pop(key)
        method.choices.pop(key)
        if accepted or track_task:
            method.resolved.add(key)
        if accepted:
            method.accepted_count += 1

    return [ServerMutation(candidate, alpha if accepted else 0.0, [update.update_id],
                           increment_version=accepted,
                           metadata={"router_diagnostics": diagnostic, **(
                               {} if accepted else {"rejected": "no_effective_update"}
                           )}, on_commit=commit)]
