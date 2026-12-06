"""CPU wire snapshots of client Router inference state, without private training state."""

from __future__ import annotations

import json
import math
from typing import Any

import torch

from afl_vlm.methods.ours_router.router import PrivateRouter


def capture(router: PrivateRouter, modules: dict, client: str, task: str, round_id: int) -> dict:
    device = next(router.heads.parameters()).device
    names = sorted(modules)
    zero = torch.zeros((), device=device)
    observation = torch.stack([
        value for name in names for value in (router.scales.get(name, zero),
                                              router.observed.get(name, zero).float())
    ]).detach().cpu().reshape(-1, 2).tolist()
    return {
        "snapshot_id": f"{client}:router:{round_id}", "local_round": round_id,
        "client_id": client, "task": task,
        "module_heads": {
            name: PrivateRouter.key(item["in_features"], item["out_features"], name, router.sharing)
            for name, item in modules.items()
        },
        "heads": {key: value.detach().to(device="cpu", copy=True)
                  for key, value in router.heads.state_dict().items()},
        "scales": {name: scale for name, (scale, _) in zip(names, observation, strict=True)},
        "observed": {name: bool(seen) for name, (_, seen) in zip(names, observation, strict=True)},
    }


def communication(snapshot: dict) -> dict[str, int]:
    return {
        "router_snapshot_tensor_bytes": sum(t.numel() * t.element_size()
                                            for t in snapshot["heads"].values()),
        "router_snapshot_control_bytes": len(json.dumps({
            k: v for k, v in snapshot.items() if k != "heads"
        }, ensure_ascii=False).encode("utf-8")),
    }


def valid(snapshot: Any, modules: dict, params: dict, client: str, task: str,
          round_id: int) -> bool:
    fields = {"snapshot_id", "local_round", "client_id", "task", "module_heads", "heads",
              "scales", "observed"}
    if not isinstance(snapshot, dict) or snapshot.keys() != fields:
        return False
    if (snapshot.get("client_id") != client or snapshot.get("task") != task
            or type(round_id) is not int or round_id < -1
            or type(snapshot.get("local_round")) is not int or snapshot["local_round"] != round_id
            or snapshot.get("snapshot_id") != f"{client}:router:{round_id}"):
        return False
    sharing = params.get("router_sharing", "dimension")
    hidden = int(params.get("router_hidden_size", 32))
    expected, shapes = {}, {}
    for name, module in modules.items():
        din, dout = module["in_features"], module["out_features"]
        key = PrivateRouter.key(din, dout, name, sharing)
        expected[name] = key
        for suffix, shape in (("0.weight", (hidden, din + dout + 2)), ("0.bias", (hidden,)),
                              ("2.weight", (1, hidden)), ("2.bias", (1,))):
            shapes[f"{key}.{suffix}"] = shape
    if snapshot.get("module_heads") != expected:
        return False
    heads, scales, observed = (snapshot.get(k) for k in ("heads", "scales", "observed"))
    if (not all(isinstance(value, dict) for value in (heads, scales, observed))
            or heads.keys() != shapes.keys() or scales.keys() != expected.keys()
            or observed.keys() != expected.keys()):
        return False
    return all(
        type(observed[name]) is bool and type(scale) in (int, float) and math.isfinite(scale)
        and (scale > 0 if observed[name] else scale == 0)
        for name, scale in scales.items()
    ) and all(
        isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32
        and not t.requires_grad and tuple(t.shape) == shapes[key] and bool(torch.isfinite(t).all())
        for key, t in heads.items()
    )


def predict(snapshot: dict, module: str, features: torch.Tensor) -> torch.Tensor:
    """Use the same ordered linear/SiLU head as the client, with shared input features."""
    from torch.nn import functional

    key, state = snapshot["module_heads"][module], snapshot["heads"]
    weight, bias, readout, offset = (
        state[f"{key}.{suffix}"].to(features.device)
        for suffix in ("0.weight", "0.bias", "2.weight", "2.bias")
    )
    hidden = functional.silu(functional.linear(features, weight, bias))
    return functional.linear(hidden, readout, offset).flatten()
