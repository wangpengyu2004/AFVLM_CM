"""Score-only selection controls for the isolated ablation."""

from __future__ import annotations

from typing import Any

MODES = ("shuffled_router", "router", "all_components")


def choose(scores: Any, k: int, mode: str, seed: int, eps: float) -> dict:
    import torch

    scores = scores.detach().float()
    if scores.ndim != 1 or not bool(scores.isfinite().all()) or not 0 < k <= scores.numel():
        raise ValueError("Invalid ablation scores or calibrated rank")
    if mode not in MODES:
        raise ValueError(f"Unknown selection mode: {mode}")
    rank = scores.numel()
    normalized = scores / (scores.abs().max() + eps)
    selection_scores, permutation, changed = None, None, None
    if mode == "all_components":
        indices = list(range(rank))
    else:
        generator = torch.Generator(device=scores.device).manual_seed(seed)
        tie_order = torch.randperm(rank, generator=generator, device=scores.device)
        selection_scores = normalized
        if mode == "shuffled_router":
            order = torch.randperm(rank, generator=generator, device=scores.device)
            selection_scores = normalized[order]
            permutation = order.tolist()
        indices = sorted(
            tie_order[
                torch.argsort(selection_scores[tie_order], descending=True, stable=True)[:k]
            ].tolist()
        )
        if permutation is not None and k < rank:
            unshuffled = tie_order[
                torch.argsort(normalized[tie_order], descending=True, stable=True)[:k]
            ].tolist()
            changed = len(set(indices) - set(unshuffled))
    return {
        "candidate_rank": rank,
        "calibrated_rank": k,
        "selected_count": len(indices),
        "scores": scores.tolist(),
        "normalized_scores": normalized.tolist(),
        "selection_scores": selection_scores.tolist() if selection_scores is not None else None,
        "permutation": permutation,
        "selection_seed": seed,
        "selected_indices": indices,
        "changed_vs_unshuffled": changed,
    }


def select(controller: Any, state: dict, context: Any, mode: str) -> dict:
    import torch

    from afl_vlm.methods.ours_router.local import stable_seed

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    message = [None]
    if not distributed or torch.distributed.get_rank() == 0:
        router = controller.router(context.client_id, context.seed)
        if not router.steps:
            raise RuntimeError("Selection ablation requires a warmed Router")
        modules = {}
        for name, item in controller.full_metadata.items():
            event = f"ablation:{context.client_id}:{context.local_round}:{name}"
            modules[name] = choose(
                router.predict(state[item["a_name"]], state[item["b_name"]], name),
                controller.capacities[context.client_id][name]["rank"],
                mode,
                stable_seed(context.seed, event),
                float(controller.params.get("eps", 1e-12)),
            )
        message[0] = {
            "indices": {name: row["selected_indices"] for name, row in modules.items()},
            "source": dict.fromkeys(modules, mode),
            "ablation_selection": {
                **getattr(controller, "ablation_provenance", {}),
                "mode": mode,
                "conflict_penalty": 0.0,
                "modules": modules,
            },
        }
    if distributed:
        torch.distributed.broadcast_object_list(message, src=0)
    return message[0]
