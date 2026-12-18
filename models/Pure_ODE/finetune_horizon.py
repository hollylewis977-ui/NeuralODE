# 长窗口微调入口：把已训好的 Pure ODE 继续训练到更长的预测窗口（到 2000 ms）。
"""Adapt an existing Pure ODE to variable future windows with a fresh optimizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from configs.default_config import OPTION_NAMES, parse_args as training_args
from configs.data_loader import Scaler, load_data, set_seed, sha256
from configs.metrics import threshold_of
from models.common.trainer import restore_model, field_loss, loss_nodes, perturb_history
from models.common.long_horizon import (adaptation_loss, batch_tensors, evaluate, save,
                                 select_validation_cases, selection_score, reload_metrics,
                                 rollout_with_anchor, memory_closure_loss, late_nrmse_loss,
                                 trajectory_consistency, rollout_state_gradient_windows)


def make_plan(updates, seed, schedule="pilot", train_cases=600, samples_per_batch=30):
    rng = np.random.default_rng(seed)
    if schedule == "full":
        samples = []
        while len(samples) < updates:
            samples.extend(rng.permutation(train_cases).tolist())
        ends = []
        for _ in range(0, updates, 4):
            ends.extend(rng.permutation([2000, 2000, 2000, 1000]).tolist())
        return [{"batch_index": sample // samples_per_batch, "sample": sample % samples_per_batch,
                 "end_ms": end} for sample, end in zip(samples[:updates], ends[:updates])]
    stages = ([1000, 1250, 1000, 1250], [1000, 1250, 1500, 1500], [1000, 1500, 2000, 2000])
    ends = []
    for offset in range(0, updates, 4):
        ends.extend(rng.permutation(stages[min(2, 3 * offset // updates)]).tolist())
    return [{"batch_index": int(rng.integers(20)), "sample": int(rng.integers(30)), "end_ms": end}
            for end in ends[:updates]]


def early_acceptable(candidate, reference):
    current, initial = candidate["summary"]["500-1000"], reference["summary"]["500-1000"]
    fields = all(current[name] <= 1.05 * initial[name] for name in ("v_nrmse", "ca_nrmse"))
    current_f1, initial_f1 = current["activation"]["f1"], initial["activation"]["f1"]
    events = current_f1 is None or initial_f1 is None or current_f1 >= initial_f1 - .02
    return fields and events


def target_score(report, window="1000-2000"):
    window = report["summary"][window]
    return max(window["v_nrmse"], window["ca_nrmse"])


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def tensor_sha256(value):
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def model_sha256(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor_sha256(value).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strategies", nargs="+", choices=("plain", "balanced", "closure", "late_nrmse"), default=["plain", "balanced"])
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--val-cases", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--reference-run", type=Path, help="reuse a frozen baseline, case list and paired training plan")
    parser.add_argument("--training-plan-file", type=Path, help="replay only the training cases and endpoints, without reusing another model's baseline")
    parser.add_argument("--schedule", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--val-every", type=int, default=0)
    parser.add_argument("--final-validation", action="store_true", help="evaluate the selected checkpoint on all validation cases")
    parser.add_argument("--test-on-pass", action="store_true", help="evaluate test once if full validation passes both channel targets")
    parser.add_argument("--test-after-selection", action="store_true", help="evaluate all test cases once after validation selection, regardless of the absolute target")
    parser.add_argument("--target-nrmse", type=float, default=.10)
    parser.add_argument("--target-window-ms", choices=("1000-2000", "500-2000"), default="1000-2000")
    parser.add_argument("--closure-weight", type=float, default=.001)
    parser.add_argument("--history-noise", type=float, help="override inherited training history noise")
    parser.add_argument("--event-loss", choices=("split", "signed"), help="override inherited event loss")
    parser.add_argument("--validation-cases-file", type=Path, help="reuse fixed validation cases with a new training plan")
    parser.add_argument("--state-gradient-window-ms", type=int, default=None,
                        help="non-closure rollout: 0 for full gradients, 500 to detach every 500 ms")
    parser.add_argument("--deterministic", action="store_true", help="require deterministic algorithms without fallback")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        print("Submit through Slurm on server 254", flush=True)
        return 2
    run = args.output_dir
    run.mkdir(parents=True, exist_ok=True)
    cuda_initialized_before_policy = torch.cuda.is_initialized()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    scaler = Scaler.from_state_dict(saved["normalization"])
    options = training_args(["--model", "pure"])
    for key, value in saved["training_options"].items():
        setattr(options, key, value)
    if args.history_noise is not None:
        options.history_noise = args.history_noise
    if args.event_loss is not None:
        options.event_loss = args.event_loss
    data = load_data(args.data_dir, device)
    if args.training_plan_file:
        plan = json.loads(args.training_plan_file.read_text())
    elif args.reference_run:
        plan = json.loads((args.reference_run / "training_plan.json").read_text())
    else:
        plan = make_plan(args.updates, args.seed, args.schedule, len(data["train"]) * data["shape"][0],
                         data["shape"][0])
    plan = plan[:args.updates]
    save(run / "training_plan.json", plan)
    if args.reference_run:
        selection = json.loads((args.reference_run / "validation_cases.json").read_text())
        cases, strata = selection["cases"], selection["available_strata"]
    elif args.validation_cases_file:
        selection = json.loads(args.validation_cases_file.read_text())
        cases, strata = selection["cases"], selection["available_strata"]
    else:
        cases, strata = select_validation_cases(data, args.val_cases, args.seed)
    save(run / "validation_cases.json", {"cases": cases, "available_strata": strata})
    report = {"status": "running", "slurm_job_id": os.environ["SLURM_JOB_ID"],
              "parent_checkpoint": str(args.checkpoint.resolve()), "parent_sha256": sha256(args.checkpoint),
              "stage": "goal2_long_horizon_adaptation",
              "memory_mode": saved["model_config"]["memory_mode"],
              "training_plan_source": str(args.training_plan_file.resolve()) if args.training_plan_file else None,
              "training_plan_source_sha256": sha256(args.training_plan_file) if args.training_plan_file else None,
              "source_sha256": {str(path): sha256(path) for path in (
                  Path(__file__).resolve(),
                  *((Path(__file__).resolve().parents[2] / name) for name in (
                      "models/common/long_horizon.py", "models/Pure_ODE/pure_ode.py", "models/common/trainer.py",
                      "models/common/integrators.py", "models/common/graph_ode.py", "models/AR/ar_ode.py",
                      "configs/data_loader.py", "configs/default_config.py", "configs/metrics.py")))},
              "parent_long_horizon_updates": saved.get("long_horizon_updates", 0),
              "origin_epoch": saved.get("epoch", saved.get("origin_epoch")),
              "environment": {"torch": torch.__version__, "numpy": np.__version__,
                              "gpu": torch.cuda.get_device_name(), "threads": torch.get_num_threads(),
                              "matmul_precision": torch.get_float32_matmul_precision(),
                              "deterministic_requested": args.deterministic,
                              "cuda_initialized_before_policy": cuda_initialized_before_policy,
                              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                              "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                              "cudnn_benchmark": torch.backends.cudnn.benchmark,
                              "cudnn_deterministic": torch.backends.cudnn.deterministic,
                              "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                              "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32},
              "protocol": {"observed_ms": [0, 500], "forecast_ms": [502, 2000],
                           "supervision_end_ms": 2000, "checkpoint_selection_end_ms": 2000,
                           "solver": saved["model_config"].get("solver", "rk4"),
                           "ode_step_ms": saved["model_config"]["step_ms"], "dtype": "float32",
                           "full_future_gradient": args.state_gradient_window_ms in (None, 0),
                           "state_gradient_window_ms": args.state_gradient_window_ms,
                           "state_gradient_scope": "non-closure autonomous rollout; full field_loss retains cross-boundary adjacent-frame gradients",
                           "deterministic_requested": args.deterministic, "teacher_forcing": False,
                           "closure_regularization": {"strategy": "closure", "weight": args.closure_weight,
                               "teacher_uses_training_truth_prefix": True, "teacher_stop_gradient": True,
                               "future_truth_enters_autonomous_prediction": False},
                           "history_noise": options.history_noise,
                           "event_loss": options.event_loss,
                           "late_nrmse_objective": {"strategy": "late_nrmse", "window_ms": [1002, 2000],
                               "full_window_loss": "mean of case/channel RMSE on every node plus 0.1 * inherited composite loss",
                               "short_window_loss": "inherited composite loss"},
                           "optimizer_reset": True, "learning_rate": args.lr,
                           "updates_per_strategy": args.updates, "early_nrmse_relative_guard": .05,
                           "schedule": args.schedule, "validation_every_updates": args.val_every,
                           "target_nrmse": args.target_nrmse,
                           "target_window_ms": [int(args.target_window_ms.split("-")[0]) + 2, 2000],
                           "target_comparison": "both channels <= target; window affects selection and acceptance, not training loss",
                           "test_policy": ("one complete test evaluation after validation-only checkpoint selection; no target gate"
                                           if args.test_after_selection else "test only when requested and full validation passes target"),
                           "target_aggregation": "per-case space-time RMSE / fixed range, then equal case mean; both channels below target",
                           "early_activation_f1_absolute_guard": .02,
                           "val_cases": cases, "validation_available_strata": strata,
                           "nrmse_denominators": {"v_mv": 150, "ca_nm": 1200},
                           "selection_rule": (f"minimum maximum of V/Ca mean NRMSE over {args.target_window_ms}ms; early guards reported separately"
                                              if args.schedule == "full" else "weighted early/mid/late fields and late activation"),
                           "selection_field_weights_early_mid_late": [.5, .25, .25]},
              "strategies": {}, "data_headers": [{"batch": path.name, "shape": data["cache"].get(path).shape}
                                                      for path in data["files"]]}

    def fresh():
        set_seed(args.seed)
        model, _ = restore_model(saved, device)
        model.checkpoint_interval, model.rhs_checkpoint = 1, False
        return model

    model = fresh()
    model.eval()
    first_path = next(path for path in data["val"] if path.name == cases[0][0])
    if not args.reference_run:
        history, target = batch_tensors(data, scaler, device, first_path, cases[0][1])
        with torch.no_grad():
            full = model.rollout(history, data["coords"], data["adjacency"], 750)
            queries = model.forecast(history, data["coords"], data["adjacency"], [500., 1000., 1500.])
            query_check = trajectory_consistency(queries, full[:, [249, 499, 749]])
            state, streamed = model.initial_state(history), []
            for _ in range(3):
                state = model.advance(state, data["coords"], data["adjacency"], 500.)
                streamed.append(model.field(state))
            streaming_check = trajectory_consistency(torch.stack(streamed, 1), queries)
        numerical = {"queries": query_check, "streaming": streaming_check}
        query_passed, streaming_passed = query_check["passed"], streaming_check["passed"]
        finite_first = bool(torch.isfinite(full).all())
        del history, target, full, queries, state, streamed
    else:
        cached = json.loads((args.reference_run / "checks.json").read_text())
        finite_first = cached["finite_first_long_forecast"]
        query_passed = cached["selected_time_queries_match_full_rollout"]
        streaming_passed = cached["streaming_keeps_full_internal_state"]
        numerical = cached.get("numerical_consistency")
    scalar = torch.tensor([[[[.1, .1]]]])
    pred = torch.tensor([[[[.2, .2]], [[.3, .3]]]], requires_grad=True)
    truth = torch.tensor([[[[.6, .6]], [[.7, .7]]]])
    anchor = torch.tensor([[[[.5, .5]]]])
    toy_options = training_args(["--model", "pure", "--loss-nodes", "0"])
    _, parts = field_loss(pred, scalar, truth, torch.ones(1, 1).to_sparse(), scaler, toy_options, target_anchor=anchor)
    torch.testing.assert_close(torch.tensor(parts["delta"]), torch.tensor(0.), rtol=0, atol=1e-12)
    checks = {"selected_time_queries_match_full_rollout": query_passed,
        "streaming_keeps_full_internal_state": streaming_passed, "late_target_uses_true_boundary_for_loss_only": True,
        "target_end_ms": 2000, "finite_first_long_forecast": finite_first,
        "numerical_consistency": numerical,
        "baseline_reused_from": str(args.reference_run) if args.reference_run else None}
    save(run / "checks.json", checks)
    if not (query_passed and streaming_passed and finite_first):
        report.update(status="failed_initial_consistency", checks=checks)
        save(run / "report.json", report)
        print(json.dumps(checks, indent=2), flush=True)
        data["cache"].close()
        return 1
    del pred
    baseline = (json.loads((args.reference_run / "baseline_val.json").read_text()) if args.reference_run else
                evaluate(model, data, scaler, device, cases))
    save(run / "baseline_val.json", baseline)
    report["baseline"] = baseline
    save(run / "report.json", report)
    del model
    torch.cuda.empty_cache()

    def payload(model, optimizer, strategy, updates):
        return {"format_version": "long_horizon_finetune_v1", "model_type": model.model_type,
                "model_config": model.config(), "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "normalization": scaler.state_dict(),
                "policy": saved["policy"], "training_options": {
                    key: getattr(options, key) for key in (*OPTION_NAMES, "grad_clip", "loss_nodes", "weight_decay")},
                "origin_epoch": report["origin_epoch"], "origin_checkpoint_sha256": report["parent_sha256"],
                "long_horizon_updates": updates, "strategy": strategy, "time_protocol": report["protocol"],
                "state_gradient_window_ms": args.state_gradient_window_ms,
                "deterministic_execution": report["environment"],
                "training_source_sha256": report["source_sha256"],
                "parent_long_horizon_updates": report["parent_long_horizon_updates"],
                "cumulative_long_horizon_updates": saved.get("cumulative_long_horizon_updates",
                                                             saved.get("long_horizon_updates", 0)) + updates,
                "seed": args.seed,
                **({"initialization": model.initialization} if hasattr(model, "initialization") else {})}

    for strategy in args.strategies:
        model = fresh()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=options.weight_decay)
        steps = []
        validations = []
        last_validation = last_validation_update = last_validation_state = None
        best_value = target_score(baseline, args.target_window_ms) if args.schedule == "full" else selection_score(baseline)
        best_update = 0
        target_best_value = target_score(baseline, args.target_window_ms) if args.schedule == "full" else None
        target_best_update = 0
        if args.schedule == "full":
            save_checkpoint(run / f"{strategy}_best.pt", payload(model, optimizer, strategy, 0))
            save_checkpoint(run / f"{strategy}_target_best.pt", payload(model, optimizer, strategy, 0))
        for index, item in enumerate(plan):
            set_seed(args.seed + index)
            started = time.perf_counter()
            history, target = batch_tensors(data, scaler, device, data["train"][item["batch_index"]],
                                             item["sample"], item["end_ms"])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            observed = perturb_history(history, options.history_noise)
            closure_parts = {}
            if strategy == "closure" and item["end_ms"] == 2000:
                anchor_step = (250, 500)[index % 2]
                prediction, anchor = rollout_with_anchor(model, observed, data["coords"], data["adjacency"],
                                                         target.shape[1], anchor_step)
                closure, closure_parts = memory_closure_loss(model, anchor, history, target, anchor_step)
                closure_parts["anchor_ms"] = 500 + 2 * anchor_step
            else:
                if args.state_gradient_window_ms is None:
                    prediction = model.rollout(observed, data["coords"], data["adjacency"], target.shape[1],
                                               checkpoint_steps=True)
                else:
                    prediction = rollout_state_gradient_windows(model, observed, data["coords"], data["adjacency"],
                                                                target.shape[1], args.state_gradient_window_ms)
                closure = prediction.new_zeros(())
            selected = loss_nodes(target, options.loss_nodes) if args.state_gradient_window_ms is not None else None
            input_fingerprints = ({"history": tensor_sha256(history), "noisy_history": tensor_sha256(observed),
                                   "target_train_502_to_end": tensor_sha256(target), "loss_mask": tensor_sha256(selected)}
                                  if args.state_gradient_window_ms is not None else None)
            loss = adaptation_loss(prediction, history, target, data["adjacency"], scaler, options,
                                   "plain" if strategy in ("closure", "late_nrmse") else strategy,
                                   selected_nodes=selected)
            if strategy == "late_nrmse" and item["end_ms"] == 2000:
                loss = late_nrmse_loss(prediction, target) + .1 * loss
            loss = loss + args.closure_weight * closure
            if not bool(torch.isfinite(loss)):
                report.update(status="failed_nonfinite_loss", failed_strategy=strategy, failed_update=index + 1)
                save(run / "report.json", report)
                return 1
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), options.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            row = {"update": index + 1, **item, "loss": float(loss.detach()),
                   "gradient_norm": float(norm), "seconds_including_data": time.perf_counter() - started,
                   "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9, **closure_parts}
            if input_fingerprints is not None:
                row["input_logical_sha256"] = input_fingerprints
                row["state_gradient_window_ms"] = args.state_gradient_window_ms
                row["input_seed"] = args.seed + index
            row["late_activation"] = (bool(((target[:, 499:-1, :, 0] < threshold_of(scaler)) &
                                            (target[:, 500:, :, 0] >= threshold_of(scaler))).any())
                                      if item["end_ms"] == 2000 else None)
            steps.append(row)
            save(run / "progress.json", {"strategy": strategy, **row, "updates_per_strategy": args.updates})
            save(run / f"{strategy}_steps.json", steps)
            save_checkpoint(run / f"{strategy}_last.pt", payload(model, optimizer, strategy, len(steps)))
            print(f"TRAIN {strategy} {index+1}/{args.updates} end={item['end_ms']}ms "
                  f"loss={row['loss']:.6f} grad={row['gradient_norm']:.3g} seconds={row['seconds_including_data']:.2f}", flush=True)
            del history, target, prediction, loss, observed, closure
            if closure_parts:
                del anchor
            if args.val_every and ((index + 1) % args.val_every == 0 or index + 1 == len(plan)):
                validation = evaluate(model, data, scaler, device, cases)
                if args.state_gradient_window_ms is not None:
                    last_validation, last_validation_update = validation, index + 1
                    last_validation_state = model_sha256(model)
                save(run / f"{strategy}_val_{index+1:06d}.json", validation)
                guard = early_acceptable(validation, baseline)
                score = target_score(validation, args.target_window_ms) if args.schedule == "full" else selection_score(validation)
                if args.schedule == "full" and score < target_best_value:
                    target_best_value, target_best_update = score, index + 1
                    save_checkpoint(run / f"{strategy}_target_best.pt", payload(model, optimizer, strategy, len(steps)))
                if guard and score < best_value:
                    best_value, best_update = score, index + 1
                    save_checkpoint(run / f"{strategy}_best.pt", payload(model, optimizer, strategy, len(steps)))
                validations.append({"update": index + 1, "summary": validation["summary"],
                                    "early_guard_passed": guard, "target_score": score,
                                    "both_channels_below_target": target_score(validation, args.target_window_ms) <= args.target_nrmse,
                                    "target_best_update": target_best_update, "target_best_score": target_best_value,
                                    "best_update": best_update, "best_target_score": best_value})
                save(run / f"{strategy}_validation_history.json", validations)
                print(f"VALIDATION {strategy} update={index+1} target={100*score:.4f}% guard={guard} "
                      f"best_update={best_update} best_target={100*best_value:.4f}%", flush=True)
        destination = run / f"{strategy}_last.pt"
        save(run / f"{strategy}_steps.json", steps)
        torch.save(payload(model, optimizer, strategy, len(steps)), destination)
        reuse_validation = (args.state_gradient_window_ms is not None and last_validation_update == len(steps)
                            and last_validation_state == model_sha256(model))
        after = last_validation if reuse_validation else evaluate(model, data, scaler, device, cases)
        save(run / f"{strategy}_after_val.json", after)
        restored, _ = restore_model(torch.load(destination, map_location="cpu", weights_only=False), device)
        history, target = batch_tensors(data, scaler, device, first_path, cases[0][1])
        reload_check = reload_metrics(model, restored, history, data["coords"], data["adjacency"])
        save(run / f"{strategy}_reload_checks.json", reload_check)
        report["strategies"][strategy] = {"updates": len(steps), "steps": steps, "after": after,
            "selection_score": selection_score(after), "baseline_score": selection_score(baseline),
            "early_guard_passed": early_acceptable(after, baseline), "reload_passed": reload_check["passed"],
            "reload_checks": reload_check, "validations": validations,
            "after_validation_reused_from_update": last_validation_update if reuse_validation else None,
            "target_best_update": target_best_update, "target_best_score": target_best_value,
            "best_update": best_update, "best_target_score": best_value}
        save(run / "report.json", report)
        if not reload_check["passed"]:
            report["status"] = "failed_reload_check"
            save(run / "report.json", report)
            return 1
        if args.final_validation and args.schedule == "full":
            selected, _ = restore_model(torch.load(run / f"{strategy}_target_best.pt", map_location="cpu", weights_only=False), device)
            all_cases = [(path.name, sample) for path in data["val"] for sample in range(data["shape"][0])]
            final = evaluate(selected, data, scaler, device, all_cases)
            save(run / f"{strategy}_best_val_all.json", final)
            original = fresh()
            reference = evaluate(original, data, scaler, device, all_cases)
            save(run / "baseline_val_all.json", reference)
            passed = target_score(final, args.target_window_ms) <= args.target_nrmse
            report["strategies"][strategy]["full_validation"] = {
                "summary": final["summary"], "target_passed": passed,
                "early_guard_passed": early_acceptable(final, reference), "passed": passed}
            if args.test_after_selection or (args.test_on_pass and passed):
                test_cases = [(path.name, sample) for path in data["test"] for sample in range(data["shape"][0])]
                test = evaluate(selected, data, scaler, device, test_cases, split="test")
                save(run / f"{strategy}_best_test_all.json", test)
                report["strategies"][strategy]["test"] = {
                    "cases": test["cases"], "summary": test["summary"],
                    "target_passed": target_score(test, args.target_window_ms) <= args.target_nrmse}
            save(run / "report.json", report)
            del selected, original
        print(f"DONE {strategy} score={selection_score(after):.6f} "
              f"baseline={selection_score(baseline):.6f} guard={early_acceptable(after, baseline)}", flush=True)
        del model, optimizer, restored, history, target
        torch.cuda.empty_cache()
    report["status"] = "completed"
    save(run / "report.json", report)
    data["cache"].close()
    print("COMPLETED long-horizon pilot", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
