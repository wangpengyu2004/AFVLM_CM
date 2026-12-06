"""Check cached Router inference and joint gates without loading LLaVA."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from afl_vlm.federation.server import FederatedServer
from afl_vlm.federation.types import ClientSpec
from afl_vlm.methods.ours_router import router_snapshots
from afl_vlm.methods.ours_router.method import OursRouter
from afl_vlm.methods.ours_router.router import PrivateRouter, component_features
from afl_vlm.methods.ours_router.router_gate import calibrate_gate, factor_limits, solve_gate
from afl_vlm.methods.ours_router.wire import pack_indexed
from afl_vlm.models.base import clone_state
from test_ours_router import context
from test_ours_router_server_calibration import MODULE, A, B, initial_state, packet


def make_router(value, modules, params, scales):
    router = PrivateRouter([(2, 2)], torch.device("cpu"), 1, params, modules)
    with torch.no_grad():
        for head in router.heads.values():
            head[2].weight.zero_()
            head[2].bias.fill_(value)
    router.scales = {name: torch.tensor(scale) for name, scale in scales.items()}
    router.observed = {name: torch.tensor(True) for name in scales}
    return router


class RouterGateChecks(unittest.TestCase):
    def test_box_solve_combines_signed_changes_before_peer_hinge(self):
        q = torch.tensor([.4, .4], dtype=torch.float64)
        peers = q.new_tensor([[1., -1.]])
        limits = q.new_full((2,), .5)
        # Each coordinate alone would be penalized differently. A joint solve
        # restores equal scaling because the peer incurs zero net loss.
        torch.testing.assert_close(solve_gate(q, peers, limits, 1., 2.), q)
        q = q.new_tensor([-.8])
        torch.testing.assert_close(solve_gate(q, q.new_tensor([[1.]]), limits[:1], 1., .6),
                                   q.new_tensor([-.2]))
        torch.testing.assert_close(solve_gate(q, q.new_tensor([[1.]]), limits[:1], 1., 2.),
                                   q.new_zeros(1), atol=1e-10, rtol=0)

    def test_gate_limits_match_dense_change_and_exclude_an_unchanged_rank(self):
        a0 = torch.tensor([[1., -1.], [1., 2.], [1., 1.]], dtype=torch.float64)
        b0 = torch.tensor([[2., 0., 2.], [1., -1., 1.]], dtype=torch.float64)
        a, b = a0.clone(), b0.clone()
        a[0, 0] += .2
        b[1, 0] += .4
        b[:, 1] = 0
        old = torch.einsum("oj,ji->joi", b0, a0) * 2
        new = torch.einsum("oj,ji->joi", b, a) * 2
        expected = (.5 * (new - old).norm(dim=(1, 2)) /
                    (new.norm(dim=(1, 2)) + 1e-12)).clamp_max(.9)
        expected[1] = 0  # Multiplying a zero candidate cannot change it.
        torch.testing.assert_close(factor_limits(a0, b0, a, b, 2., .9, .5, 1e-12), expected)

    def test_scale_restore_precedes_task_average_and_missing_scores_skip(self):
        state = initial_state()
        params = {"rank_aggregation_mode": "conflict_router", "router_gate_tau": .5,
                  "router_gate_peer_weight": 1.}
        method = OursRouter(params)
        method.configure_server(state, [ClientSpec("q", "q", "q", 32, 1, 0, 0, 1)])
        modules = clone_state(method.modules)
        modules[MODULE]["scaling"] = 1.
        snapshots = {
            client: router_snapshots.capture(
                make_router(raw, modules, params, scales), modules, client, task, -1,
            ) for client, task, raw, scales in
            (("q1", "q", 2., {MODULE: .05}), ("q2", "q", 1., {MODULE: .3}),
             ("q3", "q", 99., {}), ("p", "p", 2., {MODULE: .2}))
        }
        candidate = clone_state(state)
        candidate[B][0, :2] = 1.
        before = clone_state(candidate)
        missing = calibrate_gate(state, candidate, {MODULE: [0]}, modules,
                                 {k: v for k, v in snapshots.items() if k != "p"}, "q", params)
        self.assertEqual(missing["status"], "insufficient_scores")
        report = calibrate_gate(state, candidate, {MODULE: [0]}, modules, snapshots, "q", params)
        self.assertEqual(report["status"], "scaled")
        self.assertAlmostEqual(report["applied_gates"][MODULE][0], .2, places=6)
        self.assertEqual(report["scaled_components"], 1)
        self.assertEqual(report["peer_tasks"], ["p"])
        torch.testing.assert_close(candidate[B][:, 1:], before[B][:, 1:])
        torch.testing.assert_close(candidate[A], before[A])

    def test_snapshot_matches_inference_and_wire_bytes_exclude_optimizer(self):
        params = {"router_sharing": "layer"}
        modules = {MODULE: {"in_features": 2, "out_features": 2}}
        router = make_router(.25, modules, params, {MODULE: .4})
        snapshot = router_snapshots.capture(router, modules, "q", "t", -1)
        state = initial_state()
        self.assertTrue(router_snapshots.valid(snapshot, modules, params, "q", "t", -1))
        expected = router.predict(state[A], state[B], MODULE)
        with torch.no_grad():
            next(iter(router.heads.values()))[2].bias.fill_(0)
        torch.testing.assert_close(router_snapshots.predict(
            snapshot, MODULE, component_features(state[A], state[B], 1e-12),
        ), expected)
        metadata = {"lora_metadata": {MODULE: {**modules[MODULE], "rank": 3,
                                             "a_name": A, "b_name": B}},
                    "hc_selection": {MODULE: [0]}, "router_inference_snapshot": snapshot}
        packed = pack_indexed(SimpleNamespace(metadata=metadata, base_state=state,
                                              local_state=state))
        counts = packed.metadata["hc_communication"]
        self.assertTrue(counts["includes_router_parameters"])
        self.assertGreater(counts["router_snapshot_tensor_bytes"], 0)
        self.assertGreater(counts["router_snapshot_control_bytes"], 0)
        self.assertNotIn("optimizer", packed.metadata["router_inference_snapshot"])

    def test_warm_snapshots_and_transaction_use_only_arrived_clients(self):
        params = {"rank_aggregation_mode": "conflict_router", "server_calibration_enabled": True,
                  "server_calibration_mode": "multitask_router_gate",
                  "server_calibration_finished_weight": 1.}
        state = initial_state()
        clients = [ClientSpec(f"{task}/client_0", task, task, 32, 1, 0, 0, 1)
                   for task in ("cls", "vqa")]
        method = OursRouter(params)
        method.configure_server(state, clients)
        method.configure_schedule([context(task="cls"), context(task="vqa"),
                                   context(task="vqa", round_number=1)])
        routers = {c.id: make_router(1., method.modules, params, {MODULE: .1}) for c in clients}
        method.controller = SimpleNamespace(private=routers, calibrate=Mock(return_value={}))
        warm = method.calibrate_clients(None, {c.id: c for c in clients}, state,
                                        SimpleNamespace(optimizer="adamw"), None)
        self.assertEqual(set(warm["warmup_router_snapshot_communication"]), set(routers))
        server = FederatedServer(None, method, 2, state)
        pending_peer = packet(method, server, "cls", 0, 1.)
        incoming = packet(method, server, "vqa", 0, 1.)
        for upload in (pending_peer, incoming):
            upload.metadata["router_inference_snapshot"] = router_snapshots.capture(
                routers[upload.client_id], method.modules, upload.client_id, upload.task, 0,
            )
        result = method.on_arrival(incoming, server.context())[0]
        self.assertEqual(method.router_snapshots[incoming.client_id]["local_round"], -1)
        router = result.metadata["router_diagnostics"]["multitask_router_gate"]
        self.assertEqual(router["status"], "scaled")
        self.assertEqual(router["snapshots"][incoming.client_id], f"{incoming.client_id}:router:0")
        self.assertEqual(router["snapshots"][pending_peer.client_id],
                         f"{pending_peer.client_id}:router:-1")
        server.receive(incoming)
        self.assertEqual(server.version, 1)
        self.assertEqual(method.router_snapshots[incoming.client_id]["local_round"], 0)
        self.assertFalse(method.finished_protection_enabled)
        self.assertFalse(method.calibration_history)
        self.assertFalse(method.calibration_protection["frozen"])
        restored = OursRouter(params)
        restored.load_state_dict(method.state_dict())
        self.assertEqual(restored.router_snapshots[incoming.client_id]["local_round"], 0)

        server.receive(pending_peer)
        # Classification has no remaining jobs. Its latest snapshot remains
        # eligible for a fresh VQA upload with no intervening writes.
        fresh = packet(method, server, "vqa", 1, 1., local_round=1)
        result = server.receive(fresh)[0].metadata["router_diagnostics"]["multitask_router_gate"]
        self.assertEqual(result["peer_tasks"], ["cls"])
        self.assertEqual(result["snapshots"][pending_peer.client_id],
                         f"{pending_peer.client_id}:router:0")
        self.assertTrue(result["status"] == "scaled" and not result["snapshot_refreshed"])
        self.assertEqual(server.version, method.conflict_window.clock)
