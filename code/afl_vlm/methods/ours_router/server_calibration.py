"""Server factor calibration with protection for the incoming update and other tasks."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable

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


def _stage_direction(record: dict, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    left, right = record_factors(
        record["left"].to(device=device, dtype=torch.float64),
        record["right"].to(device=device, dtype=torch.float64),
    )
    return left / record["full_norm"], right


@torch.no_grad()
def advance_finished_protection(state: dict, task: str, *, record: dict | None, finished: bool,
                                accepted_at: int, min_norm: float,
                                device: torch.device | str) -> tuple[dict, dict | None]:
    """Keep three recent writes, freezing up to two distinct directions per module."""
    recent = dict(state["recent"])
    frozen = dict(state["frozen"])
    if record is not None:
        recent[task] = (recent.get(task, []) + [record])[-3:]
    if not finished:
        return {"recent": recent, "frozen": frozen}, None

    rows = recent.pop(task, [])
    representatives = {}
    if rows:
        for name in rows[-1]["modules"]:
            selected = []
            first_direction = None
            for row in reversed(rows):
                item = row["modules"][name]
                if item["full_norm"] <= min_norm:
                    continue
                direction = _stage_direction(item, device)
                if first_direction is not None and abs(float(
                    functional_inner(first_direction, direction)
                )) >= 0.95:
                    continue
                selected.append({**item, "update_id": row["update_id"],
                                 "accepted_at": row["accepted_at"]})
                if len(selected) == 2:
                    break
                first_direction = direction
            if selected:
                representatives[name] = selected
    frozen[task] = {"finished_at": accepted_at, "modules": representatives}
    return {"recent": recent, "frozen": frozen}, {
        "task": task, "finished_at": accepted_at,
        "representatives": {name: [item["update_id"] for item in records]
                            for name, records in representatives.items()},
    }


def _task_weights(histories: list[tuple[str, dict]], total: float) -> tuple[list[float], dict]:
    counts = Counter(task for task, _ in histories)
    return [total / (len(counts) * counts[task]) for task, _ in histories], dict(counts)


def _client_directions(reference: tuple[torch.Tensor, torch.Tensor], min_norm: float
                       ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[float]]:
    left, right = reference
    # write_factors stores all first terms before all second terms.
    left = torch.stack(left.chunk(2, dim=1), dim=2).transpose(0, 1)
    right = torch.stack(right.chunk(2, dim=1), dim=2).transpose(0, 1)
    norms = ((left.mT @ left) * (right.mT @ right)).sum((1, 2)).clamp_min(0).sqrt()
    valid = [(i, norm) for i, norm in enumerate(norms.tolist()) if norm > min_norm]
    total = math.fsum(norm for _, norm in valid)
    return ([(left[i] / norm, right[i]) for i, norm in valid],
            [norm / total for _, norm in valid])


def _solve_factor_step(
    factor: torch.Tensor, fixed: torch.Tensor, reference: tuple[torch.Tensor, torch.Tensor],
    rows: Iterable[tuple[torch.Tensor, torch.Tensor]], h: torch.Tensor, weights: torch.Tensor,
    regularization: float, projection: float, tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """One block solve; for A, use the transposed effective-weight space."""
    if not bool((h < 0).any()):
        return factor, h, projection

    left, right = reference
    k_ref = (left @ (fixed @ right).T).flatten()
    ref_norm = float(k_ref.norm())
    ref_unit = k_ref / ref_norm if ref_norm > 0 else None
    directions = h.new_empty((len(h), factor.numel()))
    removed_projection = torch.zeros_like(h)
    for i, (left, right) in enumerate(rows):
        k = (left @ (fixed @ right).T).flatten()
        if ref_unit is not None:
            removed_projection[i] = k @ ref_unit
            k -= removed_projection[i] * ref_unit
        directions[i].copy_(k)
    hessian = directions @ directions.T / regularization + torch.diag(1 / weights)
    multipliers = _nonnegative_qp(hessian, h)
    if multipliers is None:
        return factor, h, projection

    original = factor.double()
    correction = (multipliers.to(h.device) @ directions).reshape(factor.shape) / regularization
    proposed = (original + correction).to(dtype=factor.dtype)
    if not bool(torch.isfinite(proposed).all()):
        return factor, h, projection
    actual = (proposed.double() - original).flatten()
    proposed_projection = projection + float(actual @ k_ref)
    if not math.isfinite(proposed_projection) or abs(proposed_projection) > tolerance:
        return factor, h, projection

    after = h + directions @ actual
    if ref_unit is not None:
        after += removed_projection * (actual @ ref_unit)
    before_objective = float(weights @ h.clamp_max(0).square())
    # One half is common to all terms. In the A step the accepted B penalty
    # is constant, so it cancels in the comparison against the B candidate.
    after_objective = float(weights @ after.clamp_max(0).square()
                            + regularization * actual.square().sum())
    if (not math.isfinite(after_objective)
            or after_objective >= before_objective * (1.0 - 1e-12)):
        return factor, h, projection
    return proposed, after, proposed_projection


def _solve_b_then_a(
    a: torch.Tensor, b: torch.Tensor, scaling: float,
    reference: tuple[torch.Tensor, torch.Tensor],
    rows: Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor]]],
    h: torch.Tensor, weights: torch.Tensor, regularization: float, tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    b1, h, projection = _solve_factor_step(
        b, a.double() * scaling, reference, rows(), h, weights, regularization, 0., tolerance,
    )
    # Transpose C_A = kappa B1 Z_A to reuse the same factor mapping. B1 is
    # already rounded and accepted, so the product includes the cross term.
    a_transposed = a.T
    a2, h, projection = _solve_factor_step(
        a_transposed, b1.T.double() * scaling, reference[::-1],
        ((right, left) for left, right in rows()), h, weights, regularization,
        projection, tolerance,
    )
    return a if a2 is a_transposed else a2.T, b1, h, projection


def _correct_module(base, current, candidate, update, item, indices, alpha, rows, name,
                    regularization, min_norm, frozen, finished_weight, client_weight):
    b = candidate[item["b_name"]]
    waiting = [(row["task"], row["modules"][name]) for row in rows
               if row["modules"][name]["full_norm"] > min_norm]
    protected = [(task, record) for task, snapshot in frozen.items()
                 for record in snapshot["modules"].get(name, [])
                 if record["full_norm"] > min_norm]
    histories = waiting + protected
    diagnostic = {"valid_history": len(histories), "negative_history": 0}
    if finished_weight:
        diagnostic.update(waiting_valid_history=len(waiting), finished_valid_history=len(protected))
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
    boundary = len(waiting)
    if finished_weight:
        finished_negative = int((h[boundary:] < 0).sum())
        diagnostic.update(waiting_negative_history=negative - finished_negative,
                          finished_negative_history=finished_negative)
    if not negative:
        return None, diagnostic | {"status": "no_conflict"}

    waiting_weights, waiting_counts = _task_weights(waiting, 1.)
    finished_weights, finished_counts = _task_weights(protected, finished_weight)
    weights = h.new_tensor(waiting_weights + finished_weights)
    before_penalty = h.clamp_max(0).square()
    conflict_before = float(weights @ before_penalty)
    diagnostic.update(history_task_counts=waiting_counts, conflict_before=conflict_before,
                      conflict_after=conflict_before)
    if finished_weight:
        before_values = weights * before_penalty
        waiting_before = float(before_values[:boundary].sum())
        finished_before = float(before_values[boundary:].sum())
        diagnostic.update(finished_task_counts=finished_counts,
                          waiting_conflict_before=waiting_before,
                          waiting_conflict_after=waiting_before,
                          weighted_finished_conflict_before=finished_before,
                          weighted_finished_conflict_after=finished_before)
    reference = _reference_factors(base, update, item, index, alpha)
    reference_norm = float(functional_inner(reference, reference).clamp_min(0).sqrt())
    if reference_norm <= min_norm:
        return None, diagnostic | {"status": "negligible_reference"}
    if client_weight is not None:
        client_directions, client_weights = (
            _client_directions(reference, min_norm) if client_weight else ([], [])
        )

        def staged_rows():
            yield from (_stage_direction(record, b.device) for _, record in histories)
            yield from client_directions

        a = candidate[item["a_name"]]
        write_norm = float(functional_inner(write, write).clamp_min(0).sqrt())
        tolerance = max(min_norm, 2 * torch.finfo(b.dtype).eps * write_norm)
        normalized_reference = (reference[0] / reference_norm, reference[1])
        client_weights = weights.new_tensor(client_weights) * client_weight
        # Histories see F+C; client ranks see only C, initially zero. The
        # second solve receives both groups after the accepted B writeback.
        a2, b2, after, projection = _solve_b_then_a(
            a, b, item["scaling"], normalized_reference, staged_rows,
            torch.cat((h, torch.zeros_like(client_weights))), torch.cat((weights, client_weights)),
            regularization, tolerance,
        )
        if a2 is a and b2 is b:
            return None, diagnostic | {"status": "no_safe_improvement"}
        after_values = weights * after[:len(h)].clamp_max(0).square()
        diagnostic.update(status="corrected", conflict_after=float(after_values.sum()),
                          reference_projection_error=abs(projection),
                          reference_projection_tolerance=tolerance)
        if finished_weight:
            diagnostic.update(waiting_conflict_after=float(after_values[:boundary].sum()),
                              weighted_finished_conflict_after=float(after_values[boundary:].sum()))
        return (a2, b2), diagnostic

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
    if finished_weight:
        after_values = weights * after.clamp_max(0).square()
        diagnostic.update(waiting_conflict_after=float(after_values[:boundary].sum()),
                          weighted_finished_conflict_after=float(after_values[boundary:].sum()))
    return (candidate[item["a_name"]], corrected), diagnostic


@torch.no_grad()
def calibrate_candidate(base, current, candidate, update, alpha: float, *, history: dict[int, dict],
                        modules: dict, download_version: int, arrival_version: int,
                        regularization: float, min_norm: float, finished_tasks: dict | None = None,
                        finished_weight: float = 0., client_weight: float | None = None
                        ) -> tuple[dict, dict]:
    if not 0 <= download_version <= arrival_version:
        raise ValueError("Invalid server calibration version interval")
    interval = range(download_version + 1, arrival_version + 1)
    if any(version not in history for version in interval):
        raise ValueError("Server calibration history is missing an intervening version")
    rows = [history[version] for version in interval if history[version]["task"] != update.task]
    frozen = {task: snapshot for task, snapshot in (finished_tasks or {}).items()
              if finished_weight and task != update.task and snapshot["modules"]}
    applied = dict(update.metadata["hc_selection"])
    diagnostics = {}
    for name, indices in applied.items():
        if not indices:
            continue
        item = modules[name]
        corrected, result = _correct_module(
            base, current, candidate, update, item, indices, alpha, rows, name,
            regularization, min_norm, frozen, finished_weight, client_weight,
        )
        diagnostics[name] = result
        if corrected is not None:
            changed = set()
            for side, dim, value in zip(("a_name", "b_name"), (1, 0), corrected, strict=True):
                name_in_state = item[side]
                if value is not candidate[name_in_state]:
                    dirty = (value != candidate[name_in_state]).any(dim=dim)
                    changed.update(dirty.nonzero(as_tuple=True)[0].tolist())
                    candidate[name_in_state] = value
            applied[name] = sorted(set(indices).union(changed))
            result["extra_applied_indices"] = sorted(changed.difference(indices))
    triggered = sum(row["negative_history"] > 0 for row in diagnostics.values())
    return applied, {
        "download_version": download_version, "arrival_version": arrival_version,
        "intervening_updates": len(interval),
        "regularization": regularization, "eligible_records": len(rows),
        **({"finished_weight": finished_weight, "protected_finished_tasks": sorted(frozen)}
           if finished_weight else {}),
        "checked_modules": len(diagnostics), "triggered_modules": triggered,
        "triggered_fraction": triggered / len(diagnostics) if diagnostics else 0.,
        "corrected_modules": sum(row["status"] == "corrected" for row in diagnostics.values()),
        "modules": diagnostics,
    }
