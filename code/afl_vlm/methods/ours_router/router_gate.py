"""Joint box-constrained scaling of the LoRA components written by one upload."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from afl_vlm.methods.ours_router.router import component_features
from afl_vlm.methods.ours_router.router_snapshots import predict


def objective(z: torch.Tensor, q: torch.Tensor, peers: torch.Tensor,
              regularization: float, peer_weight: float) -> torch.Tensor:
    return regularization / 2 * z.square().sum() - q @ z + (
        peer_weight * (-(peers @ z)).clamp_min(0).sum()
    )


def solve_gate(q: torch.Tensor, peers: torch.Tensor, limits: torch.Tensor,
               regularization: float, peer_weight: float) -> torch.Tensor | None:
    """Solve on CPU in the task-sized dual, checking a primal-dual gap."""
    if peer_weight == 0 or not len(peers):
        return (q / regularization).clamp(-limits, limits)
    dual = q.new_zeros(len(peers))
    magnitude = float(q.abs() @ limits + peer_weight * (peers.abs() @ limits).sum())
    tolerance = max(1e-16, 1e-9 * magnitude)
    for _ in range(128):
        combined = q + dual @ peers
        for i, row in enumerate(peers):
            direction = combined - dual[i] * row
            # Dual derivative is row @ clip((direction + y * row) / lambda).
            # It is monotone, so each 1-D subproblem can be solved by bisection.
            low, high = 0., peer_weight
            at_high = ((direction + high * row) / regularization).clamp(-limits, limits)
            if float(row @ (direction / regularization).clamp(-limits, limits)) >= 0:
                high = low
            elif float(row @ at_high) <= 0:
                low = high
            else:
                for _ in range(40):
                    middle = (low + high) / 2
                    point = ((direction + middle * row) / regularization).clamp(-limits, limits)
                    if float(row @ point) > 0:
                        high = middle
                    else:
                        low = middle
            dual[i] = (low + high) / 2
            combined = direction + dual[i] * row
        z = ((q + dual @ peers) / regularization).clamp(-limits, limits)
        margins = peers @ z
        penalty = peer_weight * (-margins).clamp_min(0).sum()
        gap = float(penalty + dual @ margins)
        if gap <= tolerance:
            return z
    return None


def factor_limits(a0: torch.Tensor, b0: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                  scaling: float, tau: float, xi: float, eps: float) -> torch.Tensor:
    a0, b0, a, b = (value.double() for value in (a0, b0, a, b))
    da, db = a - a0, b - b0
    # Per-rank Frobenius norm of db * a + b0 * da (two rank-one terms).
    moved_sq = db.square().sum(0) * a.square().sum(1) + b0.square().sum(0) * da.square().sum(1)
    moved_sq += 2 * (db * b0).sum(0) * (a * da).sum(1)
    moved = scaling * moved_sq.clamp_min(0).sqrt()
    latest = scaling * b.norm(dim=0) * a.norm(dim=1)
    upper = (xi * moved / (latest + eps)).clamp_max(tau)
    valid = (latest > 0) & (moved > 0) & torch.isfinite(latest) & torch.isfinite(moved)
    return torch.where(valid, upper, 0.)


@dataclass(frozen=True)
class GateBlock:
    module: str
    b_name: str
    indices: torch.Tensor
    limits: torch.Tensor
    scores: torch.Tensor
    observed: torch.Tensor


def _task_scores(module: str, features: torch.Tensor, columns: torch.Tensor, tasks: list[str],
                 snapshots: dict, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    totals = features.new_zeros((len(tasks), columns.numel()), dtype=torch.float64)
    counts = torch.zeros_like(totals)
    task_rows = {task: i for i, task in enumerate(tasks)}
    for snapshot in snapshots.values():
        if not snapshot["observed"][module]:
            continue
        row = task_rows[snapshot["task"]]
        scores = predict(snapshot, module, features).index_select(0, columns).double()
        scores *= snapshot["scales"][module] + eps
        usable = scores.isfinite()
        totals[row] += torch.where(usable, scores, 0.)
        counts[row] += usable
    return totals / counts.clamp_min(1), counts > 0


@torch.no_grad()
def calibrate_gate(current: dict, candidate: dict, selected: dict, modules: dict,
                   snapshots: dict, task: str, params: dict) -> dict:
    eps = float(params.get("eps", 1e-12))
    regularization = float(params.get("server_calibration_lambda", 1.))
    mu = float(params.get("router_gate_peer_weight", 1.))
    tau = float(params.get("router_gate_tau", .05))
    xi = float(params.get("router_gate_xi", 1.))
    tasks = [task, *sorted({snapshot["task"] for snapshot in snapshots.values()} - {task})]
    blocks = []
    report = {"status": "insufficient_scores", "eligible_components": 0,
              "scaled_components": 0, "objective_before": 0., "objective_after": 0.}
    if len(tasks) < 2 or not any(snapshot["task"] == task for snapshot in snapshots.values()):
        return report
    for name, indices in selected.items():
        if not indices:
            continue
        module = modules[name]
        a_name, b_name = module["a_name"], module["b_name"]
        a, b = candidate[a_name], candidate[b_name]
        columns = torch.tensor(indices, device=b.device, dtype=torch.long)
        upper = factor_limits(current[a_name].index_select(0, columns),
                              current[b_name].index_select(1, columns),
                              a.index_select(0, columns), b.index_select(1, columns),
                              module["scaling"], tau, xi, eps)
        keep = upper.gt(0).nonzero(as_tuple=True)[0]
        if not keep.numel():
            continue
        columns, upper = columns[keep], upper[keep]
        scores, observed = _task_scores(name, component_features(a, b, eps), columns, tasks,
                                       snapshots, eps)
        keep = (observed[0] & observed[1:].any(0)).nonzero(as_tuple=True)[0]
        if keep.numel():
            blocks.append(GateBlock(name, b_name, columns[keep], upper[keep], scores[:, keep],
                                    observed[:, keep]))
    if not blocks:
        return report

    limits = torch.cat([block.limits for block in blocks]).cpu()
    scores = torch.cat([block.scores for block in blocks], dim=1).cpu()
    observed = torch.cat([block.observed for block in blocks], dim=1).any(1).tolist()
    peer_tasks = [p for p, seen in zip(tasks[1:], observed[1:], strict=True) if seen]
    peers = scores[1:][observed[1:]]
    peer_weight = mu / len(peer_tasks)
    report.update(eligible_components=len(limits), peer_tasks=peer_tasks)
    z = solve_gate(scores[0], peers, limits, regularization, peer_weight)
    if z is None or not bool(torch.isfinite(z).all()):
        return report | {"status": "solver_fallback"}

    proposals, changes, applied = [], [], {}
    sizes = [block.indices.numel() for block in blocks]
    for block, gate in zip(blocks, z.split(sizes), strict=True):
        b = candidate[block.b_name]
        original = b.index_select(1, block.indices).double()
        updated = (original * (1 + gate.to(b.device))).to(b.dtype)
        actual = updated.double() - original
        norm = original.norm(dim=0)
        # A is fixed, so this ratio is also the effective-weight norm ratio.
        tolerance = 2 * torch.finfo(b.dtype).eps
        if (not bool(torch.isfinite(updated).all())
                or bool((actual.norm(dim=0) > (block.limits + tolerance) * norm).any())):
            return report | {"status": "storage_fallback"}
        changes.append(((actual * original).sum(0) / norm.square()).cpu())
        proposals.append(updated)
    stored = torch.cat(changes)
    after = float(objective(stored, scores[0], peers, regularization, peer_weight))
    if not math.isfinite(after) or after >= 0:
        return report | {"status": "no_improvement"}
    for block, updated, gates in zip(blocks, proposals, stored.split(sizes), strict=True):
        candidate[block.b_name].index_copy_(1, block.indices, updated)
        applied[block.module] = {idx: value for idx, value in
                                zip(block.indices.tolist(), gates.tolist(), strict=True) if value}
    deltas = -(scores @ stored)
    return report | {"status": "scaled", "objective_after": after, "applied_gates": applied,
                     "scaled_components": sum(len(row) for row in applied.values()),
                     "task_loss_proxy": {p: float(value) for p, value, seen in
                                         zip(tasks, deltas, observed, strict=True) if seen}}
