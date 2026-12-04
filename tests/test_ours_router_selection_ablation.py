"""Router ablation tensor, artifact and scheduling checks without VLM training."""

from __future__ import annotations

import copy
import io
import json
import runpy
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_ours_router_conflict as conflict_tests
import torch
from afl_vlm.config import load_config, resolved_public_config
from afl_vlm.data.afvlm_cm import TASK_DATASETS
from afl_vlm.experiments.router_ablation import GROUPS, build_configs
from afl_vlm.experiments.router_ablation_preparation import (
    check_preparation,
    load_preparation,
    private_file,
    save_preparation,
    write_json,
)
from afl_vlm.experiments.router_ablation_summary import TASK_METRICS, summarize, write_summary
from afl_vlm.federation.types import ClientSpec
from afl_vlm.methods.ours_router.local import LocalRouter
from afl_vlm.methods.ours_router.method import OursRouter
from afl_vlm.methods.ours_router.selection_ablation import choose
from afl_vlm.scheduling.train_plan import build_train_plan, event_records
from test_ours_router import ROOT, FactorRegistry, context

PARAMS = {
    "rank_aggregation_mode": "conflict_router",
    "conflict_penalty": 0.0,
    "local_frozen_background": True,
    "router_supervision": "full_candidates",
    "staleness_mode": "full_functional_absolute",
}


class SelectionChecks(unittest.TestCase):
    def test_score_permutation_topk_and_rng(self):
        scores = torch.tensor([8.0, -2, 5, 1])
        saved = scores.clone()
        state = torch.get_rng_state().clone()
        a, b, c = [choose(scores, 2, mode, 42, 1e-12) for mode in GROUPS.values()]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(scores, saved))
        self.assertEqual(a, choose(scores, 2, GROUPS["A"], 42, 1e-12))
        self.assertGreater(
            len(
                {tuple(choose(scores, 2, GROUPS["A"], n, 1e-12)["permutation"]) for n in range(10)}
            ),
            1,
        )
        self.assertEqual(
            a["selection_scores"], [a["normalized_scores"][i] for i in a["permutation"]]
        )
        self.assertEqual(sorted(a["selection_scores"]), sorted(a["normalized_scores"]))
        self.assertEqual(
            set(a["selected_indices"]),
            set(torch.tensor(a["selection_scores"]).topk(2).indices.tolist()),
        )
        self.assertEqual(b["selected_indices"], [0, 2])
        self.assertEqual(c["selected_indices"], list(range(4)))
        self.assertIsNone(c["selection_scores"])
        self.assertIsNone(choose(scores, 4, GROUPS["A"], 3, 1e-12)["changed_vs_unshuffled"])
        self.assertGreater(
            len(
                {
                    tuple(choose(torch.ones(4), 2, GROUPS["B"], n, 1e-12)["selected_indices"])
                    for n in range(10)
                }
            ),
            1,
        )

    def test_selection_does_not_use_conflict_or_reorder_factors_and_labels(self):
        controller = LocalRouter(
            FactorRegistry(), {**PARAMS, "selection_ablation_mode": GROUPS["A"]}
        )
        ctx = context()
        router = controller.router(ctx.client_id, ctx.seed)
        router.steps = 1
        labels = torch.tensor([0.5, 1.0, -1.0])
        router.predict = Mock(return_value=labels)
        controller.capacities[ctx.client_id] = {
            name: {"rank": 2} for name in controller.full_metadata
        }
        state = controller.model.snapshot_trainable()
        before = copy.deepcopy(state)
        first = controller.select(state, ctx, {"arbitrary_conflict": [1]})
        self.assertEqual(first, controller.select(state, ctx, {"arbitrary_conflict": [0]}))
        second = controller.select(state, context(round_number=1))
        for name, detail in first["ablation_selection"]["modules"].items():
            self.assertEqual(detail["scores"], labels.tolist())
            self.assertEqual(len(detail["selected_indices"]), 2)
            self.assertNotEqual(
                detail["selection_seed"],
                second["ablation_selection"]["modules"][name]["selection_seed"],
            )
        for name in state:
            torch.testing.assert_close(state[name], before[name])
        torch.testing.assert_close(labels, torch.tensor([0.5, 1.0, -1.0]))

    def test_all_component_forward_and_gradient_with_empty_frozen_background(self):
        fixture = FactorRegistry()
        controller = LocalRouter(fixture, {**PARAMS, "selection_ablation_mode": GROUPS["C"]})
        with torch.no_grad():
            for name, parameter in fixture.named_federated_parameters():
                if "lora_B" in name:
                    parameter.fill_(0.2)
        full = fixture.snapshot_trainable()
        indices = {name: list(range(3)) for name in controller.full_metadata}
        controller.prepare(context(), {"indices": indices, "source": {}})
        name, (module, adapter, _, _) = next(iter(controller.slots.items()))
        item = controller.full_metadata[name]
        a, b = module.lora_A[adapter], module.lora_B[adapter]
        aa = full[item["a_name"]].requires_grad_()
        bb = full[item["b_name"]].requires_grad_()
        x = torch.tensor([[0.7, -0.4]], requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        actual = module.scaling[adapter] * b(a(x))
        expected = item["scaling"] * (xr @ aa.T @ bb.T)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(x.grad, xr.grad)
        torch.testing.assert_close(a.weight.grad, aa.grad)
        torch.testing.assert_close(b.weight.grad, bb.grad)
        torch.testing.assert_close(controller.observation_gates[name].grad, (bb * bb.grad).sum(0))
        controller.restore()

    def test_server_bypasses_conflict_and_only_writes_original_selected_positions(self):
        fixture = conflict_tests.ConflictServerChecks()
        fixture.setUp()
        for group, positions in (("A", [0, 2]), ("B", [1, 2]), ("C", [0, 1, 2])):
            method = OursRouter({**PARAMS, "selection_ablation_mode": GROUPS[group]})
            method.configure_server(fixture.base, fixture.clients)
            method.controller = Mock()
            indices = dict.fromkeys(method.modules, positions)
            method.controller.select.return_value = {
                "indices": indices,
                "ablation_selection": {"mode": GROUPS[group]},
            }
            ctx = context(task="a")
            with patch.object(type(method.conflict_window), "scores", side_effect=AssertionError):
                method.prepare_download(fixture.base, ctx)
            method.controller.select.assert_called_once_with(fixture.base, ctx)
            packet = fixture.packet(method, selected=positions)
            (result,) = method.on_arrival(
                packet, SimpleNamespace(global_state=fixture.base, version=0)
            )
            self.assertEqual(result.applied_weight, 1.0)
            for item in method.modules.values():
                name = item["b_name"]
                expected = fixture.base[name].clone()
                expected[:, positions] += 0.1
                torch.testing.assert_close(result.new_state[name], expected)
        formal = load_config(ROOT / "configs" / "methods" / "ours_router.yaml")["method"]["params"]
        self.assertNotIn("selection_ablation_mode", formal)
        self.assertEqual(formal["conflict_penalty"], 0.3)
        with self.assertRaises(ValueError):
            OursRouter({**formal, "selection_ablation_mode": GROUPS["B"]})


class SharedPreparationChecks(unittest.TestCase):
    def test_forks_load_identical_factors_capacities_and_optimizer_without_aliasing(self):
        ctl = LocalRouter(FactorRegistry(), {**PARAMS, "router_sharing": "layer"})
        client = "vqa/client_0"
        ctl.initialized_state = ctl.model.snapshot_trainable()
        ctl.capacities[client] = {name: {"rank": 2} for name in ctl.full_metadata}
        router = ctl.router(client, 42)
        module, key = next(iter(router.module_heads.items()))
        router.learn(
            {module: (key, torch.arange(18.0).reshape(3, 6), torch.tensor([1.0, 2.0, 3.0]))}
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / private_file(client)
            private.parent.mkdir(parents=True)
            torch.save(router.state_dict(), private)
            prepared = save_preparation(ctl, root, "recipe", 8)
            self.assertEqual(check_preparation(root, "recipe", [client]), prepared)
            spec = {
                "recipe_id": "recipe",
                "preparation_id": prepared["preparation_id"],
                "shared_directory": str(root),
            }
            config = SimpleNamespace(seed=42, distributed_world_size=8)
            forks = []
            for mode in GROUPS.values():
                branch = LocalRouter(
                    FactorRegistry(),
                    {
                        **ctl.params,
                        "selection_ablation_mode": mode,
                    },
                )
                load_preparation(
                    branch, branch.model.snapshot_trainable(), [client], config, root / mode, spec
                )
                self.assertEqual(branch.capacities, ctl.capacities)
                for name in ctl.initialized_state:
                    torch.testing.assert_close(
                        branch.initialized_state[name], ctl.initialized_state[name]
                    )
                saved = router.state_dict()
                actual = branch.private[client].state_dict()
                for section in ("heads", "scales", "observed"):
                    torch.testing.assert_close(actual[section], saved[section])
                torch.testing.assert_close(actual["optimizer"], saved["optimizer"])
                self.assertEqual(actual["steps"], saved["steps"])
                forks.append(branch)
            next(iter(forks[0].initialized_state.values())).add_(5)
            self.assertFalse(
                torch.equal(
                    next(iter(forks[0].initialized_state.values())),
                    next(iter(forks[1].initialized_state.values())),
                )
            )
            with torch.no_grad():
                next(forks[0].private[client].heads.parameters()).add_(5)
            for name in router.state_dict()["heads"]:
                torch.testing.assert_close(
                    forks[1].private[client].state_dict()["heads"][name],
                    router.state_dict()["heads"][name],
                )
            with self.assertRaises(ValueError):
                check_preparation(root, "different-recipe", [client])


def fixture_config(repo: Path) -> Path:
    path = repo / "experiment_profiles" / "frozen" / "configs" / "2clients" / "ours_router.yaml"
    path.parent.mkdir(parents=True)
    shutil.copytree(ROOT / "configs" / "ablations", repo / "configs" / "ablations")
    config = resolved_public_config(
        load_config(
            ROOT
            / "configs"
            / "experiments"
            / "llava"
            / "afvlm_cm"
            / "2clients"
            / "ours_router.yaml"
        )
    )
    config["experiment_profile"] = {"immutable_snapshot": True}
    config["training"].update(batch_size_scope="reference_ddp", reference_world_size=8)
    config["dataset"].update(
        partition_root=str(repo / "partitions"), image_root=str(repo / "images")
    )
    (repo / "images").mkdir()
    for key in ("model_path", "vision_tower_path"):
        target = repo / key
        target.mkdir()
        write_json(target / "config.json", {})
        config["model"][key] = str(target)
    clients, system = [], []
    for task in config["dataset"]["tasks"]:
        target = repo / "partitions" / task
        target.mkdir(parents=True)
        for filename in ("client_0", "client_1", "val", "test"):
            write_json(target / f"{filename}.json", [{}])
        for i in range(2):
            client = ClientSpec(f"{task}/client_{i}", task, TASK_DATASETS[task], 1, 1, 0, 0, 1)
            clients.append(client)
            system.append(
                {
                    "client_id": client.id,
                    "task": task,
                    "dataset": client.dataset,
                    "num_samples": 1,
                    "speed_factor": 1,
                    "network_delay": 0,
                    "initial_availability": 0,
                    "base_training_cost": 1,
                }
            )
    config["federation"].update(
        rounds=1, train_plan=str(repo / "plan.json"), system_profile=str(repo / "system.json")
    )
    training = config["training"]
    plan = build_train_plan(
        clients,
        1,
        training["local_epochs"],
        training["batch_size"],
        training["gradient_accumulation"],
        "asynchronous",
    )
    write_json(repo / "plan.json", event_records(plan))
    write_json(repo / "system.json", {"clients": system})
    write_json(path, config)
    return path


class LauncherAndSummaryChecks(unittest.TestCase):
    def test_overlapping_launchers_reuse_preparation_and_keep_all_group_records(self):
        entry = runpy.run_path(str(ROOT / "scripts" / "ablations" / "run_router_selection.py"))
        orchestrate = entry["orchestrate"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture_config(root)
            ablations = root / "runs" / "ablations"
            experiment = ablations / "router_selection" / "ablate"
            with patch(
                "afl_vlm.experiments.router_ablation.code_version", return_value={"git_commit": "x"}
            ):
                prep, variants, spec, clients = build_configs(root, path, experiment, 2, 42)
            invoked = []

            def child(command, **_):
                config = load_config(command[-1])
                run = config["router_selection_ablation"]
                output = Path(config["output"]["directory"])
                output.mkdir(parents=True)
                phase = run["phase"]
                mode = config["method"]["params"]["selection_ablation_mode"]
                invoked.append(phase if phase == "prepare" else mode)
                if phase == "prepare":
                    write_json(output / "preparation.json", {"fixture": True})
                else:
                    self.assertEqual(run["preparation_id"], "shared")
                    if mode == "all_components":
                        self.assertFalse((experiment / ".manifest.lock").exists())
                        with self.assertRaises(FileExistsError):
                            orchestrate(
                                experiment, "frozen", 2, 42, ["C"], False,
                                prep, variants, spec, clients,
                            )
                        with self.assertRaisesRegex(RuntimeError, "Failed groups: A"):
                            orchestrate(
                                experiment, "frozen", 2, 42, ["A", "B"], False,
                                prep, variants, spec, clients,
                            )
                    if mode == "shuffled_router":
                        raise RuntimeError("mock group failure")
                    write_json(output / "metrics.json", {})

            with (
                patch("subprocess.run", side_effect=child),
                patch.dict(
                    orchestrate.__globals__,
                    {
                        "check_preparation": Mock(return_value={"preparation_id": "shared"}),
                    },
                ),
                redirect_stdout(io.StringIO()),
            ):
                orchestrate(experiment, "frozen", 2, 42, [], True, prep, variants, spec, clients)
                orchestrate(
                    experiment, "frozen", 2, 42, ["C"], False, prep, variants, spec, clients
                )
            self.assertEqual(invoked, ["prepare", "all_components", "shuffled_router", "router"])
            manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
            seed = manifest["scales"]["2clients"]["seeds"]["42"]
            self.assertEqual(seed["preparation"]["preparation_id"], "shared")
            self.assertEqual(
                [seed["groups"][key]["status"] for key in GROUPS],
                ["failed", "completed", "completed"],
            )
            for group, mode in GROUPS.items():
                self.assertEqual(
                    Path(seed["groups"][group]["output"]),
                    ablations / mode / "ablate" / "2clients" / "seed_42",
                )
            with patch(
                "afl_vlm.experiments.router_ablation_summary.run_measures", return_value=({}, {})
            ) as measure:
                runs, _ = summarize(experiment)
            self.assertEqual([row["status"] for row in runs], ["failed", "completed", "completed"])
            self.assertEqual(
                [call.args[0] for call in measure.call_args_list],
                [
                    ablations / mode / "ablate" / "2clients" / "seed_42"
                    for mode in ("router", "all_components")
                ],
            )

    def test_config_dry_run_and_overwrite_guard(self):
        script = ROOT / "scripts" / "ablations" / "run_router_selection.py"
        entry = runpy.run_path(str(script))["main"]
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            path = fixture_config(repo)
            formal = json.loads(path.read_text(encoding="utf-8"))
            formal["method"]["params"]["server_calibration_enabled"] = True
            write_json(path, formal)
            output = repo / "runs" / "ablations" / "router_selection" / "test"
            with patch(
                "afl_vlm.experiments.router_ablation.code_version", return_value={"git_commit": "x"}
            ):
                prep, variants, spec, clients = build_configs(repo, path, output, 2, 42)
                for key, mode in GROUPS.items():
                    self.assertEqual(
                        Path(variants[key]["output"]["directory"]),
                        repo / "runs" / "ablations" / mode / "test" / "2clients" / "seed_42",
                    )
                self.assertEqual(
                    {cfg["method"]["params"]["conflict_penalty"] for cfg in variants.values()},
                    {0.0},
                )
                self.assertTrue(load_config(path)["method"]["params"]["server_calibration_enabled"])
                for config in [prep, *variants.values()]:
                    self.assertFalse(config["method"]["params"]["server_calibration_enabled"])
                argv = [
                    str(script), "--experiment-id", "test", "--scale", "2", "--profile", "frozen",
                ]
                for options, expected in (
                    ([], ["A", "B", "C"]),
                    (["--groups", "C", "A"], ["C", "A"]),
                    (["--group", "B"], ["B"]),
                ):
                    with (
                        patch.dict(entry.__globals__, {"ROOT": repo, "os": Mock()}),
                        patch.object(sys, "argv", [*argv, "--dry-run", *options]),
                        patch("subprocess.run", side_effect=AssertionError("launched training")),
                        redirect_stdout(io.StringIO()) as stdout,
                    ):
                        entry()
                    self.assertEqual(
                        [row["group"] for row in json.loads(stdout.getvalue())["groups"]], expected,
                    )
                with (
                    patch.object(sys, "argv", [*argv, "--groups", "C", "C"]),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                ):
                    with self.assertRaises(SystemExit):
                        entry()
                self.assertIn("--groups cannot contain duplicate groups", stderr.getvalue())
                self.assertFalse(output.exists())
            Path(variants["A"]["output"]["directory"]).mkdir(parents=True)
            with patch("subprocess.run", side_effect=AssertionError("launched training")):
                with self.assertRaises(FileExistsError):
                    entry.__globals__["orchestrate"](
                        output, "frozen", 2, 42, ["A"], False, prep, variants, spec, clients
                    )

    def test_summary_keeps_missing_and_failed_separate_and_uses_exact_same_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seeds = {}
            for seed, value in ((42, 20), (43, 40)):
                mode = GROUPS["A"]
                directory = root / "2clients" / f"seed_{seed}" / f"A_{mode}"
                directory.mkdir(parents=True)
                seeds[str(seed)] = {
                    "groups": {
                        "A": {
                            "status": "completed",
                            "mode": mode,
                            "output": str(directory),
                            "preparation_id": "p",
                        },
                        "B": {"status": "failed", "error": "fixture"}
                        if seed == 42
                        else {
                            "status": "completed",
                            "mode": GROUPS["B"],
                            "preparation_id": "p",
                            "output": str(directory.parent / "B_router"),
                        },
                    }
                }
                per_task = {task: {metric: value} for task, metric in TASK_METRICS.items()}
                final = {"split": "final", "server_version": 2, "per_task": per_task}
                write_json(directory / "metrics.json", final)
                write_json(directory / "system_stats.json", {})
                (directory / "task_metrics.jsonl").write_text(
                    json.dumps({**final, "server_version": 1, "split": "validation"}) + "\n",
                    encoding="utf-8",
                )
                selection = {
                    "preparation_id": "p",
                    "experiment_seed": seed,
                    "mode": mode,
                    "modules": {
                        "m": {
                            "calibrated_rank": 2,
                            "candidate_rank": 3,
                            "selected_count": 2,
                            "changed_vs_unshuffled": 1,
                        }
                    },
                }
                diagnostic = {
                    "ablation_selection": selection,
                    "local": {"trainable_lora_elements": 8},
                    "communication": {"factor_tensor_bytes": 32},
                }
                events = [
                    {
                        "task": task,
                        "accepted": True,
                        "server_version_after": version,
                        "result_metadata": [{"router_diagnostics": diagnostic}],
                    }
                    for version, task in ((1, "cls"), (2, "vqa"))
                ]
                (directory / "events.jsonl").write_text(
                    "\n".join(map(json.dumps, events)),
                    encoding="utf-8",
                )
            write_json(
                root / "manifest.json", {"schema": 1, "scales": {"2clients": {"seeds": seeds}}}
            )
            runs, aggregated = summarize(root)
            self.assertEqual(runs[0]["measures"]["uploaded_factor_bytes"], 64)
            self.assertIsNone(runs[0]["measures"]["completion_minus_final_cls"])
            self.assertEqual(runs[0]["measures"]["completion_minus_final_vqa"], 0)
            self.assertEqual(runs[1]["status"], "failed")
            self.assertEqual(runs[2]["status"], "not_started")
            self.assertEqual(runs[4]["status"], "missing_result")
            average = aggregated[0]["measures"]["six_task_average"]
            self.assertEqual((average["n"], average["mean"]), (2, 30))
            self.assertAlmostEqual(average["sample_stddev"], 14.14213562)
            seeds.pop("43")
            write_json(
                root / "manifest.json", {"schema": 1, "scales": {"2clients": {"seeds": seeds}}}
            )
            _, aggregated = summarize(root)
            self.assertIsNone(aggregated[0]["measures"]["six_task_average"]["sample_stddev"])
            self.assertTrue((write_summary(root) / "per_seed.csv").is_file())
