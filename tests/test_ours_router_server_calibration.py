"""Check factor calibration, causal history and transactions without loading LLaVA."""

from __future__ import annotations

import copy
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from afl_vlm.federation.server import FederatedServer
from afl_vlm.federation.types import ClientSpec, Update
from afl_vlm.methods.ours_hc import payload
from afl_vlm.methods.ours_router.conflict import TaskConflictWindow
from afl_vlm.methods.ours_router.method import OursRouter
from afl_vlm.methods.ours_router.server_calibration import (
    _client_directions,
    _solve_b_then_a,
    calibrate_candidate,
    record_factors,
    write_factors,
)
from afl_vlm.models.base import clone_state
from test_ours_router import context

MODULE = "model.layers.0.self_attn.q_proj"
A = MODULE + ".lora_A.default.weight"
B = MODULE + ".lora_B.default.weight"


def initial_state(dtype=torch.float64):
    return {A: torch.tensor([[1., 0.], [0., 1.], [1., -1.]], dtype=dtype),
            B: torch.zeros((2, 3), dtype=dtype)}


def write_delta(before, after):
    return after[B].double() @ after[A].double() - before[B].double() @ before[A].double()


def append(window, before, task, col, value):
    after = clone_state(before)
    after[B][0, col] += value
    clock = window.clock + 1
    new_window = window.append(before, after, {MODULE: [col]}, task, str(clock), clock,
                               cache_full_norms=True)
    return new_window, after


def packet(method, server, task, col, value, local_round=0, *, a_delta=None):
    ctx = context(round_number=local_round, task=task, version=server.version)
    choice = {MODULE: [col]}
    method.controller = SimpleNamespace(select=lambda *_: {"indices": choice})
    base = method.prepare_download(server.state, ctx)
    local = clone_state(base)
    local[B][0, col] += value
    if a_delta is not None:
        local[A][col] += local[A].new_tensor(a_delta)
    metadata = copy.deepcopy(method.modules)
    metadata[MODULE]["scaling"] = 1.
    return method.pack_local_update(Update(
        f"{ctx.client_id}-r{local_round}", ctx.client_id, task, task, 32,
        local_round, ctx.base_version, 1.,
        base, local, {}, 42, "samples", [], 4,
        metadata={"lora_metadata": metadata, "hc_selection": choice,
                  "module_sensitivity": {MODULE: 1.}, "sensitivity_valid": True,
                  "sensitivity_transform": {}, "sensitivity_observations": {},
                  "hc_local": {"trajectory": []}},
    ), ctx)


def calibrate(base, current, candidate, update, alpha, window, version, regularization):
    return calibrate_candidate(
        base, current, candidate, update, alpha, modules=window.modules,
        history={row["accepted_at"]: row for row in window.rows},
        download_version=version, arrival_version=window.clock, regularization=regularization,
        min_norm=window.min_norm,
    )


def dense_oracle(x, e, f, histories, weights, regularization, initial=None):
    k_ref = (e @ x.T).flatten()
    k = torch.stack([(direction @ x.T).flatten() for direction in histories])
    p = k - ((k @ k_ref) / k_ref.dot(k_ref))[:, None] * k_ref
    h = initial if initial is not None else torch.stack([(f * g).sum() for g in histories])
    hessian = p @ p.T / regularization + torch.diag(1 / weights)
    # Enumerate every support in the tiny fixture independently of the active set code.
    for size in range(len(h) + 1):
        for support in itertools.combinations(range(len(h)), size):
            beta = torch.zeros_like(h)
            if support:
                support = list(support)
                beta[support] = torch.linalg.solve(hessian[support][:, support], -h[support])
            residual = hessian @ beta + h
            if beta.min() >= -1e-12 and residual.min() >= -1e-12:
                return (beta @ p / regularization).reshape(e.shape[0], x.shape[0])
    raise AssertionError("No KKT point in the dense reference")


class CalibrationChecks(unittest.TestCase):
    def test_all_nonzero_uploaded_components_receive_norm_weight(self):
        a = torch.eye(4, dtype=torch.float64)
        b0 = torch.zeros_like(a)
        b1 = torch.diag(a.new_tensor([1., 2., 3., 0.]))
        directions, weights = _client_directions(write_factors(a, b0, a, b1, 2.), 1e-12)
        self.assertEqual(weights, [1 / 6, 2 / 6, 3 / 6])
        for i, (left, right) in enumerate(directions):
            torch.testing.assert_close(left @ right.T, torch.diag(a[i]))

    def test_a_inherits_stored_b_and_client_loss_uses_net_change(self):
        eye = torch.eye(2, dtype=torch.float64)
        histories = [eye.new_tensor([[1., 1.], [1., -2.]]),
                     eye.new_tensor([[-2., 3.], [0., -3.]])]
        histories = [g / g.norm() for g in histories]
        client = [torch.diag(eye[0]), torch.diag(eye[1])]
        directions = histories + client
        reference = eye / eye.norm()
        weights = eye.new_full((4,), .5)
        h0 = eye.new_tensor([(eye * g).sum() for g in histories] + [0., 0.])

        for dtype in (torch.float64, torch.float32):
            with self.subTest(dtype=dtype):
                a = torch.tensor([[.25, .5], [.25, 1.5]], dtype=dtype)
                b = torch.diag(torch.tensor([1.5, 1.25], dtype=dtype))
                zb = dense_oracle(a.double(), reference, eye, directions, weights, 1., h0)
                b1 = (b.double() + zb).to(dtype)
                cb = (b1.double() - b.double()) @ a.double()
                h1 = h0 + torch.stack([(cb * g).sum() for g in directions])
                self.assertLess(float(h1[3]), -.025)
                za = dense_oracle(b1.T.double(), reference.T, eye,
                                  [g.T for g in directions], weights, 1., h1).T
                a2 = (a.double() + za).to(dtype)
                correction = b1.double() @ a2.double() - b.double() @ a.double()
                expected = h0 + torch.stack([(correction * g).sum() for g in directions])

                actual_a, actual_b, actual, projection = _solve_b_then_a(
                    a, b, 1., (reference, eye), lambda: ((g, eye) for g in directions),
                    h0, weights, 1., 1e-7,
                )
                torch.testing.assert_close(actual_a, a2)
                torch.testing.assert_close(actual_b, b1)
                torch.testing.assert_close(actual, expected)
                self.assertGreater(float(actual[3]), float(h1[3]))
                self.assertAlmostEqual(projection, float((correction * reference).sum()))

    def test_a_alone_can_correct_fresh_upload_and_history_includes_unuploaded_row(self):
        state = initial_state()
        state[A] = state[A].new_tensor([[2., -1.], [1., 0.], [0., 0.]])
        state[B][0, :2] = state[B].new_tensor([1., .5])
        params = {"rank_aggregation_mode": "conflict_router", "server_calibration_enabled": True,
                  "server_calibration_mode": "b_then_a", "server_calibration_finished_weight": 1.}
        clients = [ClientSpec(f"{task}/client_0", task, task, 32, 1, 0, 0, 1)
                   for task in ("cls", "vqa")]
        method = OursRouter(params)
        method.configure_server(state, clients)
        method.configure_schedule([context(task="cls"), context(task="vqa")])
        server = FederatedServer(None, method, 2, state)
        server.receive(packet(method, server, "cls", 0, 0., a_delta=[-1., 1.]))
        update = packet(method, server, "vqa", 0, 1.)
        before = server.state
        ordinary = payload.fuse(before, update, {MODULE: 1.})
        result = server.receive(update)[0]
        router = result.metadata["router_diagnostics"]
        calibration = router["server_calibration"]
        detail = calibration["modules"][MODULE]
        self.assertEqual(calibration["intervening_updates"], 0)
        self.assertEqual(detail["status"], "corrected")
        self.assertEqual(detail["extra_applied_indices"], [1])
        self.assertEqual(router["selected_indices"], {MODULE: [0]})
        torch.testing.assert_close(server.state[B], ordinary[B])
        self.assertNotEqual(float(server.state[A][1, 1]), 0.)
        self.assertEqual((server.version, server.accepted_updates, method.conflict_window.clock),
                         (2, 2, 2))
        frozen = method.calibration_protection["frozen"]["vqa"]["modules"][MODULE][0]
        left, right = record_factors(frozen["left"], frozen["right"])
        torch.testing.assert_close(left @ right.T, write_delta(before, server.state))

    def test_joint_solution_includes_nonnegative_peer_and_cross_component_conflict(self):
        for dtype in (torch.float64, torch.float16):
            with self.subTest(dtype=dtype):
                base = initial_state(dtype)
                schema = {MODULE: {"a_name": A, "b_name": B, "rank": 3, "scaling": 1.,
                                   "in_features": 2, "out_features": 2}}
                window = TaskConflictWindow(schema, ["cls", "vqa", "caption"])
                window, start = append(window, base, "cls", 1, 4.)
                window, first = append(window, start, "caption", 2, -1.)
                window, second = append(window, first, "caption", 2, -.5)
                window, third = append(window, second, "cls", 1, -1.)
                window, current = append(window, third, "vqa", 1, 2.)
                update = SimpleNamespace(task="vqa", metadata={"hc_selection": {MODULE: [0]},
                                                               "lora_metadata": schema},
                                         delta={A: torch.zeros_like(base[A][:1]),
                                                B: torch.tensor([[1.], [0.]], dtype=dtype)})
                ordinary = payload.fuse(current, update, {MODULE: 1.})
                candidate = clone_state(ordinary)
                indices, report = calibrate(start, current, candidate, update, 1., window, 1, .3)
                detail = report["modules"][MODULE]
                self.assertEqual((report["eligible_records"], detail["negative_history"]), (3, 2))
                self.assertEqual(detail["history_task_counts"], {"caption": 2, "cls": 1})
                self.assertEqual(detail["status"], "corrected")
                self.assertEqual(update.metadata["hc_selection"], {MODULE: [0]})
                self.assertEqual(indices[MODULE], [0, 1, 2])
                self.assertEqual(detail["extra_applied_indices"], [1, 2])
                self.assertTrue(torch.equal(candidate[A], ordinary[A]))
                f = write_delta(current, ordinary)
                directions = [write_delta(u, v) for u, v in
                              ((start, first), (first, second), (second, third))]
                self.assertAlmostEqual(float((directions[-1] * f).sum()), 0.)
                correction = dense_oracle(ordinary[A].double(), f / f.norm(), f,
                                          [g / g.norm() for g in directions],
                                          f.new_tensor([.25, .25, .5]), .3)
                expected = (ordinary[B].double() + correction).to(dtype)
                torch.testing.assert_close(candidate[B], expected)
                self.assertLess(detail["conflict_after"], detail["conflict_before"])
                self.assertLessEqual(detail["reference_projection_error"],
                                     detail["reference_projection_tolerance"])
                _, fresh = calibrate(current, current, ordinary, update, 1.,
                                     window, window.clock, .3)
                self.assertEqual(fresh["modules"][MODULE]["status"], "no_history")

                # The same direction can contribute to both objectives, each
                # with its own task normalization.
                frozen = {"cls": {"modules": {MODULE: [window.rows[3]["modules"][MODULE]]}}}
                combined = clone_state(ordinary)
                _, combined_report = calibrate_candidate(
                    start, current, combined, update, 1., modules=schema,
                    history={row["accepted_at"]: row for row in window.rows},
                    download_version=1, arrival_version=window.clock,
                    regularization=.3, min_norm=window.min_norm,
                    finished_tasks=frozen, finished_weight=2.,
                )
                normalized = [g / g.norm() for g in directions]
                correction = dense_oracle(ordinary[A].double(), f / f.norm(), f,
                                          normalized + [normalized[-1]],
                                          f.new_tensor([.25, .25, .5, 2.]), .3)
                expected = (ordinary[B].double() + correction).to(dtype)
                torch.testing.assert_close(combined[B], expected)
                combined_detail = combined_report["modules"][MODULE]
                self.assertEqual(combined_detail["waiting_valid_history"], 3)
                self.assertEqual(combined_detail["finished_valid_history"], 1)

    def test_window_cache_norm_covers_cross_terms(self):
        state = initial_state()
        state[A][1] = state[A][0]
        schema = {MODULE: {"rank": 3, "a_name": A, "b_name": B, "scaling": 2.,
                           "in_features": 2, "out_features": 2}}
        window = TaskConflictWindow(schema, ["cls"])
        after = clone_state(state)
        after[B][0, :2] = torch.tensor([1., -1.])
        window = window.append(state, after, {MODULE: [0, 1]}, "cls", "once", 1,
                               cache_full_norms=True)
        self.assertEqual(window.rows[0]["modules"][MODULE]["full_norm"], 0.)
        self.assertTrue((window.grams[MODULE][:2, 0, 0] > 0).all())

    def test_reference_uses_download_factors_and_same_alpha_with_a_b_cross_term(self):
        base = initial_state()
        schema = {MODULE: {"a_name": A, "b_name": B, "rank": 3, "scaling": 1.,
                           "in_features": 2, "out_features": 2}}
        current = clone_state(base)
        current[A][0, 1] = .25
        current[B][0, 2] = -1.
        window = TaskConflictWindow(schema, ["cls", "vqa"])
        window = window.append(base, current, {MODULE: [0, 2]}, "cls", "prior", 1,
                               cache_full_norms=True)
        update = SimpleNamespace(task="vqa", metadata={"hc_selection": {MODULE: [0]},
                                                       "lora_metadata": schema},
                                 delta={A: base[A].new_tensor([[0., .5]]),
                                        B: base[B].new_tensor([[1.], [0.]])})
        alpha = .5
        ordinary = payload.fuse(current, update, {MODULE: alpha})
        candidate = clone_state(ordinary)
        _, report = calibrate(base, current, candidate, update, alpha, window, 0, 1.)
        self.assertEqual(report["corrected_modules"], 1)
        e = write_delta(base, payload.fuse(base, update, {MODULE: alpha}))
        f = write_delta(current, ordinary)
        g = write_delta(base, current)
        correction = dense_oracle(ordinary[A], e / e.norm(), f, [g / g.norm()], e.new_ones(1), 1.)
        torch.testing.assert_close(candidate[B], ordinary[B] + correction)
        torch.testing.assert_close(candidate[A], ordinary[A])
        self.assertAlmostEqual(float((write_delta(ordinary, candidate) * e).sum()), 0.)

        update.delta[B].neg_()
        aligned = payload.fuse(current, update, {MODULE: alpha})
        ordinary_b = aligned[B]
        _, report = calibrate(base, current, aligned, update, alpha, window, 0, 1.)
        self.assertEqual(report["modules"][MODULE]["status"], "no_conflict")
        self.assertIs(aligned[B], ordinary_b)

    def test_server_commits_actual_changes_and_restores_full_version_interval(self):
        state = initial_state()
        clients = [ClientSpec(f"{task}/client_0", task, task, 32, 1, 0, 0, 1)
                   for task in ("cls", "vqa")]
        params = {"rank_aggregation_mode": "conflict_router",
                  "server_calibration_enabled": True}
        method = OursRouter(params)
        method.configure_server(state, clients)
        server = FederatedServer(None, method, 2, state)

        stale = packet(method, server, "vqa", 0, 1.)
        server.receive(packet(method, server, "cls", 2, -1.))
        for local_round in range(1, 27):
            server.receive(packet(method, server, "cls", 1, .01, local_round))
        self.assertEqual(list(method.calibration_history), list(range(1, 28)))
        self.assertEqual(len(method.conflict_window.rows), 3)
        self.assertNotIn(1, [row["accepted_at"] for row in method.conflict_window.rows])
        state_before = server.state
        saved = method.state_dict()
        restored = OursRouter(params)
        restored.load_state_dict(saved)
        restored.configure_server(state_before, clients)
        self.assertEqual(restored.downloads[(stale.client_id, 0)][0], 0)
        self.assertEqual(list(restored.calibration_history), list(range(1, 28)))
        expected = restored.on_arrival(stale, server.context())[0]

        server.model = SimpleNamespace(load_trainable=Mock(side_effect=[RuntimeError(), None]))
        with self.assertRaises(RuntimeError):
            server.receive(stale)
        self.assertEqual((server.version, method.conflict_window.clock), (27, 27))
        self.assertEqual(len(method.calibration_history), 27)
        self.assertIn((stale.client_id, 0), method.choices)

        server.model = None
        result = server.receive(stale)[0].metadata["router_diagnostics"]
        self.assertEqual((server.version, method.conflict_window.clock), (28, 28))
        self.assertEqual(method.calibration_history, {})
        torch.testing.assert_close(server.state[B], expected.new_state[B])
        self.assertEqual(result["selected_indices"], {MODULE: [0]})
        report = result["server_calibration"]
        self.assertEqual(report["intervening_updates"], 27)
        self.assertEqual(report["eligible_records"], 27)
        self.assertEqual(report["modules"][MODULE]["negative_history"], 1)
        self.assertEqual(report["corrected_modules"], 1)
        record = method.conflict_window.rows[-1]["modules"][MODULE]
        self.assertEqual(record["indices"], [0, 1, 2])
        left, right = record_factors(record["left"], record["right"])
        torch.testing.assert_close(left @ right.T, write_delta(state_before, server.state))

    def test_finished_protection_keeps_distinct_writes_and_corrects_a_fresh_upload(self):
        state = initial_state()
        params = {"rank_aggregation_mode": "conflict_router", "server_calibration_enabled": True,
                  "conflict_per_task_window": 1, "conflict_max_age": 0,
                  "server_calibration_finished_weight": 2.}
        clients = [ClientSpec(f"{task}/client_0", task, task, 32, 1, 0, 0, 1)
                   for task in ("cls", "vqa")]
        method = OursRouter(params)
        method.configure_server(state, clients)
        method.configure_schedule([
            context(round_number=r, task=task)
            for task, rounds in (("cls", 4), ("vqa", 2)) for r in range(rounds)
        ])
        server = FederatedServer(None, method, 2, state)

        server.receive(packet(method, server, "cls", 1, 1.))
        server.receive(packet(method, server, "cls", 2, -1., 1))
        server.receive(packet(method, server, "cls", 2, -.5, 2))
        self.assertFalse(method.calibration_history)
        self.assertFalse(method.calibration_protection["frozen"])
        self.assertEqual(len(method.conflict_window.rows), 1)

        rejected = server.receive(packet(method, server, "cls", 2, 0., 3))[0]
        self.assertEqual(server.version, 3)
        diagnostic = rejected.metadata["router_diagnostics"]["finished_task_protection"]
        self.assertEqual(diagnostic["representatives"][MODULE], ["cls/client_0-r2",
                                                               "cls/client_0-r0"])
        self.assertNotIn("cls", method.calibration_protection["recent"])

        fresh = packet(method, server, "vqa", 0, 1.)
        restored = OursRouter(params)
        restored.load_state_dict(method.state_dict())
        self.assertTrue(restored.capabilities.requires_job_resolution)
        expected = restored.on_arrival(fresh, server.context())[0].new_state[B]
        report = server.receive(fresh)[0].metadata["router_diagnostics"]["server_calibration"]
        detail = report["modules"][MODULE]
        self.assertEqual(report["intervening_updates"], 0)
        self.assertEqual(report["protected_finished_tasks"], ["cls"])
        self.assertEqual(detail["waiting_valid_history"], 0)
        self.assertEqual(detail["finished_valid_history"], 2)
        self.assertEqual(detail["finished_negative_history"], 1)
        self.assertEqual(detail["status"], "corrected")
        self.assertLess(detail["weighted_finished_conflict_after"],
                        detail["weighted_finished_conflict_before"])
        torch.testing.assert_close(server.state[B], expected)

        report = server.resolve_job("vqa/client_0", 1, "cancelled", 9.)
        self.assertEqual(report["finished_task"]["task"], "vqa")
        self.assertEqual(server.version, 4)


if __name__ == "__main__":
    unittest.main()
