"""Preserve the incoming projection while reducing conflicts with intervening writes."""

from __future__ import annotations

import math
from collections import Counter

import torch


def functional_inner(first, second):
    """Frobenius inner product of two L R^T matrices, including cross-rank terms."""
    left, right = first
    other_left, other_right = second
    return ((left.T @ other_left) * (right.T @ other_right)).sum()


def record_factors(left, right):
    """Flatten the window's [component, term, feature] factors into columns."""
    return left.flatten(0, 1).T, right.flatten(0, 1).T


def write_factors(a0, b0, a1, b1, scaling):
    return torch.cat((b1 - b0, b0), dim=1) * scaling, torch.cat((a1, a1 - a0)).T


def _nonnegative_qp(hessian, linear):
    """Solve a strictly convex nonnegative QP using its small active set on CPU."""
    hessian, linear = hessian.cpu(), linear.cpu()
    if not bool(torch.isfinite(hessian).all() & torch.isfinite(linear).all()):
        return None
    # Diagonal equilibration improves the restricted solves without changing
    # the nonnegative feasible cone.
    scaling = hessian.diagonal().sqrt()
    matrix = hessian / scaling[:, None] / scaling[None, :]
    linear = linear / scaling
    tolerance = 1e-10 * float(linear.abs().max())
    beta = torch.zeros_like(linear)
    free = torch.zeros_like(linear, dtype=torch.bool)
    for _ in range(10 * len(linear) ** 2):
        gradient = matrix @ beta + linear
        blocked = gradient.masked_fill(free, torch.inf)
        enter = int(blocked.argmin())
        if blocked[enter] >= -tolerance:
            if bool((gradient[free].abs() <= tolerance).all()):
                return beta / scaling
            return None
        free[enter] = True
        while bool(free.any()):
            restricted = matrix[free][:, free]
            solution, info = torch.linalg.solve_ex(restricted, -linear[free])
            if int(info) or not bool(torch.isfinite(solution).all()):
                return None
            target = torch.zeros_like(beta)
            target[free] = solution
            negative = free & (target <= 0)
            if not bool(negative.any()):
                beta = target
                break
            numerator = beta[negative]
            denominator = numerator - target[negative]
            fraction = torch.where(denominator > 0, numerator / denominator, 0.)
            step, boundary = fraction.min(0)
            beta = (beta + step * (target - beta)).clamp_min_(0)
            beta[negative.nonzero(as_tuple=True)[0][boundary]] = 0
            free &= beta > 0
    return None


def _selected_pair(state, item, index):
    a, b = state[item["a_name"]], state[item["b_name"]]
    return a.index_select(0, index.to(a.device)), b.index_select(1, index.to(b.device))


def _reference_factors(base, update, item, index, alpha):
    a0, b0 = _selected_pair(base, item, index)
    # Match payload.fuse at the actual snapshot dtype, on just the uploaded support.
    a1 = a0 + update.delta[item["a_name"]].to(a0) * alpha
    b1 = b0 + update.delta[item["b_name"]].to(b0) * alpha
    return write_factors(*(factor.to(index.device, torch.float64) for factor in (a0, b0, a1, b1)),
                         item["scaling"])


def _stage_direction(record: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    left, right = record_factors(
        record["left"].to(device=device, dtype=torch.float64),
        record["right"].to(device=device, dtype=torch.float64),
    )
    return left / record["full_norm"], right


def _correct_module(base, current, candidate, update, item, indices, alpha, rows, name,
                    regularization, min_norm):
    b = candidate[item["b_name"]]
    histories = [(row["task"], row["modules"][name]) for row in rows
                 if row["modules"][name]["full_norm"] > min_norm]
    diagnostic = {"valid_history": len(histories), "negative_history": 0}
    if not histories:
        return None, diagnostic | {"status": "no_history"}
    index = torch.tensor(indices, device=b.device, dtype=torch.long)
    a0, b0 = (factor.double() for factor in _selected_pair(current, item, index))
    a1, b1 = (factor.double() for factor in _selected_pair(candidate, item, index))
    write = write_factors(a0, b0, a1, b1, item["scaling"])
    h = torch.stack([functional_inner(write, _stage_direction(record, b.device))
                     for _, record in histories])
    negative = int((h < 0).sum())
    diagnostic["negative_history"] = negative
    if not negative:
        return None, diagnostic | {"status": "no_conflict"}

    counts = Counter(task for task, _ in histories)
    weights = h.new_tensor([1 / (len(counts) * counts[task]) for task, _ in histories])
    conflict_before = float(weights @ h.clamp_max(0).square())
    diagnostic.update(history_task_counts=dict(counts), conflict_before=conflict_before,
                      conflict_after=conflict_before)
    reference = _reference_factors(base, update, item, index, alpha)
    reference_norm = float(functional_inner(reference, reference).clamp_min(0).sqrt())
    if reference_norm <= min_norm:
        return None, diagnostic | {"status": "negligible_reference"}
    x = candidate[item["a_name"]].double() * item["scaling"]
    ref_left, ref_right = reference
    k_ref = ((ref_left / reference_norm) @ (x @ ref_right).T).flatten()
    ref_parameter_norm = k_ref.norm()

    # Stage one record at a time, keeping only the projected B-space rows on
    # the device. Keep the removed coefficients for the post-rounding check.
    ref_unit = k_ref / ref_parameter_norm if float(ref_parameter_norm) > 0 else None
    directions = h.new_empty((len(histories), b.numel()))
    removed_projection = torch.zeros_like(h)
    for i, (_, record) in enumerate(histories):
        left, right = _stage_direction(record, b.device)
        k = (left @ (x @ right).T).flatten()
        if ref_unit is not None:
            removed_projection[i] = k @ ref_unit
            k -= removed_projection[i] * ref_unit
        directions[i].copy_(k)
    hessian = (directions @ directions.T) / regularization + torch.diag(1 / weights)
    beta = _nonnegative_qp(hessian, h)
    if beta is None:
        return None, diagnostic | {"status": "numerical_fallback"}
    proposed = (b.double() + (beta.to(b.device) @ directions).view_as(b) / regularization)
    corrected = proposed.to(dtype=b.dtype)
    if not bool(torch.isfinite(corrected).all()):
        return None, diagnostic | {"status": "numerical_fallback"}

    # Recheck actual stored values. Orthogonality in FP64 alone does not imply
    # orthogonality after rounding the candidate to its storage dtype.
    actual = (corrected.double() - b.double()).flatten()
    projection_error = abs(float(actual @ k_ref))
    after = h + directions @ actual
    if ref_unit is not None:
        after += removed_projection * (actual @ ref_unit)
    conflict_after = float(weights @ after.clamp_max(0).square())
    write_norm = float(functional_inner(write, write).clamp_min(0).sqrt())
    projection_tolerance = max(min_norm, 2 * torch.finfo(b.dtype).eps * write_norm)
    if (not math.isfinite(conflict_after) or not math.isfinite(projection_error)
            or projection_error > projection_tolerance or conflict_after >= conflict_before):
        return None, diagnostic | {"status": "no_safe_improvement"}
    diagnostic.update(status="corrected", conflict_after=conflict_after,
                      reference_projection_error=projection_error,
                      reference_projection_tolerance=projection_tolerance)
    return corrected, diagnostic


@torch.no_grad()
def calibrate_candidate(base, current, candidate, update, alpha: float, *, history: dict[int, dict],
                        modules: dict, download_version: int, arrival_version: int,
                        regularization: float, min_norm: float) -> tuple[dict, dict]:
    if not 0 <= download_version <= arrival_version:
        raise ValueError("Invalid server calibration version interval")
    interval = range(download_version + 1, arrival_version + 1)
    if any(version not in history for version in interval):
        raise ValueError("Server calibration history is missing an intervening version")
    rows = [history[version] for version in interval if history[version]["task"] != update.task]
    applied = dict(update.metadata["hc_selection"])
    diagnostics = {}
    for name, indices in applied.items():
        if not indices:
            continue
        item = modules[name]
        corrected, result = _correct_module(
            base, current, candidate, update, item, indices, alpha, rows, name,
            regularization, min_norm,
        )
        diagnostics[name] = result
        if corrected is not None:
            b_name = item["b_name"]
            changed = (corrected != candidate[b_name]).any(dim=0).nonzero(as_tuple=True)[0].tolist()
            applied[name] = sorted(set(indices).union(changed))
            result["extra_applied_indices"] = sorted(set(changed).difference(indices))
            candidate[b_name] = corrected
    triggered = sum(row["negative_history"] > 0 for row in diagnostics.values())
    return applied, {
        "download_version": download_version, "arrival_version": arrival_version,
        "intervening_updates": len(interval),
        "regularization": regularization, "eligible_records": len(rows),
        "checked_modules": len(diagnostics), "triggered_modules": triggered,
        "triggered_fraction": triggered / len(diagnostics) if diagnostics else 0.,
        "corrected_modules": sum(row["status"] == "corrected" for row in diagnostics.values()),
        "modules": diagnostics,
    }
