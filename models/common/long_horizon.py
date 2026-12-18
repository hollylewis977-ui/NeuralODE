# 长窗口（500–2000 ms）的公共函数：取数据、长窗口微调的几种损失、按窗口算指标、评估和选模分数。
"""Long-horizon adaptation with observed history fixed at 0--500 ms."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from configs.default_config import DT_MS, OBSERVED_END
from configs.metrics import crossing_metrics, threshold_of
from models.common.trainer import field_loss, loss_nodes

WINDOWS = ((500, 1000), (1000, 1500), (1500, 2000), (1000, 2000), (500, 2000))


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def batch_tensors(data, scaler, device, path, sample, end_ms=2000):
    end = int(end_ms / DT_MS)
    fields = scaler.encode(data["cache"].get(path).fields(sample, 0, end + 1))
    history = torch.from_numpy(fields[None, :OBSERVED_END + 1]).to(device)
    target = torch.from_numpy(fields[None, OBSERVED_END + 1:]).to(device)
    return history, target


def rollout_state_gradient_windows(model, history, coords, adjacency, steps, window_ms,
                                   checkpoint_steps=True):
    state, fields = model.initial_state(history), []
    for index in range(steps):
        if checkpoint_steps and model.training and torch.is_grad_enabled():
            state = checkpoint(model.advance, state, coords, adjacency, 2., None, use_reentrant=False)
        else:
            state = model.advance(state, coords, adjacency, 2., None)
        fields.append(model.field(state))
        if window_ms and (index + 1) * DT_MS % window_ms == 0 and index + 1 < steps:
            state = state.detach()
    return torch.stack(fields, dim=1)


def adaptation_loss(prediction, history, target, adjacency, scaler, options, strategy, selected_nodes=None):
    selected = loss_nodes(target, options.loss_nodes) if selected_nodes is None else selected_nodes
    if strategy == "plain" or prediction.shape[1] <= OBSERVED_END:
        return field_loss(prediction, history, target, adjacency, scaler, options, selected_nodes=selected)[0]
    early = field_loss(prediction[:, :OBSERVED_END], history, target[:, :OBSERVED_END],
                       adjacency, scaler, options, selected_nodes=selected)[0]
    late = field_loss(prediction[:, OBSERVED_END:], prediction[:, OBSERVED_END - 1:OBSERVED_END],
                      target[:, OBSERVED_END:], adjacency, scaler, options,
                      target_anchor=target[:, OBSERVED_END - 1:OBSERVED_END], selected_nodes=selected)[0]
    return .5 * (early + late)


def late_nrmse_loss(prediction, target):
    error = prediction[:, OBSERVED_END:] - target[:, OBSERVED_END:]
    return (error.square().mean(dim=(1, 2)) + 1e-12).sqrt().mean()


def rollout_with_anchor(model, history, coords, adjacency, steps, anchor_step):
    state, fields = model.initial_state(history), []
    for index in range(steps):
        if model.training and torch.is_grad_enabled():
            state = checkpoint(model.advance, state, coords, adjacency, 2., use_reentrant=False)
        else:
            state = model.advance(state, coords, adjacency, 2.)
        fields.append(model.field(state))
        if index + 1 == anchor_step:
            anchor = state
    return torch.stack(fields, dim=1), anchor


def memory_closure_loss(model, anchor, history, target, anchor_step):
    with torch.no_grad():
        teacher = model.initial_state(torch.cat((history, target[:, :anchor_step]), dim=1))
    local = (anchor[:, :model.node_count, 2:] - teacher[:, :model.node_count, 2:]).square().mean()
    regional = ((model.global_state(anchor) - model.global_state(teacher)).square().mean()
                if model.memory_mode != 'none' else local.new_zeros(()))
    return local + regional, {"local_memory_mse": float(local.detach()),
                              "regional_memory_mse": float(regional.detach())}


@torch.no_grad()
def rollout_reencoded(model, history, coords, adjacency, steps, refresh_steps, local_only=True):
    state, fields = model.initial_state(history), []
    for index in range(steps):
        state = model.advance(state, coords, adjacency, 2.)
        fields.append(model.field(state))
        if (index + 1) % refresh_steps == 0:
            prefix = torch.cat((history, torch.stack(fields, dim=1)), dim=1)
            encoded = model.initial_state(prefix)
            if local_only:
                state = state.clone()
                state[:, :model.node_count, 2:] = encoded[:, :model.node_count, 2:]
            else:
                state = encoded
    return torch.stack(fields, dim=1)


def select_validation_cases(data, count, seed):
    groups = {"late_activation": [], "no_late_activation": []}
    for path in data["val"]:
        batch = data["cache"].get(path)
        voltage = batch.array("u")
        for sample in range(batch.shape[0]):
            previous = voltage[sample, 750:1000]
            current = voltage[sample, 751:1001]
            active = bool(np.any((previous < -20) & (current >= -20)))
            group = "late_activation" if active else "no_late_activation"
            groups[group].append((path.name, sample))
    rng = np.random.default_rng(seed)
    shuffled = {key: [values[index] for index in rng.permutation(len(values))]
                for key, values in groups.items()}
    selected = shuffled["late_activation"][:count // 2] + shuffled["no_late_activation"][:count - count // 2]
    remaining = [item for values in shuffled.values() for item in values if item not in selected]
    selected += remaining[:count - len(selected)]
    return selected, {key: len(value) for key, value in groups.items()}


def window_metrics(initial, target, prediction, scaler, lower, upper):
    left, right = int((lower - 500) / DT_MS), int((upper - 500) / DT_MS)
    true, pred = target[left:right], prediction[left:right]
    error = pred.astype(np.float64) - true
    nrmse = np.sqrt(np.mean(error**2, axis=(0, 1)))
    true_initial = initial if left == 0 else target[left - 1]
    pred_initial = initial if left == 0 else prediction[left - 1]
    true_previous = np.concatenate((true_initial[None], true[:-1]))
    delta = np.abs(true - true_previous)
    activity = np.minimum(1., np.maximum(delta[..., 0] / .05, delta[..., 1] / .02))
    front = np.sqrt(np.einsum("tnc,tn->c", error**2, activity) / (activity.sum() + 1e-12))
    threshold = threshold_of(scaler)
    true_v = np.concatenate((true_initial[None, :, 0], true[..., 0]))
    pred_v = np.concatenate((pred_initial[None, :, 0], pred[..., 0]))
    up = lambda values: (values[:-1] < threshold) & (values[1:] >= threshold)
    down = lambda values: (values[:-1] >= threshold) & (values[1:] < threshold)
    true_up, pred_up = up(true_v), up(pred_v)
    true_valid, pred_valid = true_up.any(0), pred_up.any(0)
    matched = true_valid & pred_valid
    timing = np.abs(true_up.argmax(0)[matched] - pred_up.argmax(0)[matched]) * DT_MS
    return {"v_nrmse": float(nrmse[0]), "ca_nrmse": float(nrmse[1]),
            "v_rmse_mv": float(nrmse[0] * scaler.scale[0]), "ca_rmse_nm": float(nrmse[1] * scaler.scale[1] * 1e6),
            "front_v_nrmse": float(front[0]), "front_ca_nrmse": float(front[1]),
            "active_fraction": float((activity > 0).mean()),
            "activation": crossing_metrics(true_up, pred_up),
            "deactivation": crossing_metrics(down(true_v), down(pred_v)),
            "first_true_nodes": int(true_valid.sum()), "first_matched_nodes": int(matched.sum()),
            "first_missed_nodes": int((true_valid & ~pred_valid).sum()),
            "false_nodes": int((~true_valid & pred_valid).sum()), "inactive_nodes": int((~true_valid).sum()),
            "timing_sum_ms": float(timing.sum()), "nonfinite_fraction": float((~np.isfinite(pred)).mean())}


def aggregate(items):
    result = {}
    for lower, upper in WINDOWS:
        key = f"{lower}-{upper}"
        rows = [item["windows"][key] for item in items]
        means = {name: float(np.mean([row[name] for row in rows])) for name in
                 ("v_nrmse", "ca_nrmse", "v_rmse_mv", "ca_rmse_nm", "front_v_nrmse", "front_ca_nrmse",
                  "active_fraction", "nonfinite_fraction")}
        for event in ("activation", "deactivation"):
            counts = {name: sum(row[event][name] for row in rows)
                      for name in ("true_events", "predicted_events", "matched_events", "missed_events", "false_events")}
            total = counts["true_events"] + counts["predicted_events"]
            counts["f1"] = 2 * counts["matched_events"] / total if total else None
            means[event] = counts
        true_count = sum(row["first_true_nodes"] for row in rows)
        inactive = sum(row["inactive_nodes"] for row in rows)
        matched = sum(row["first_matched_nodes"] for row in rows)
        means.update(first_miss_rate=sum(row["first_missed_nodes"] for row in rows) / true_count if true_count else None,
                     false_activation_rate=sum(row["false_nodes"] for row in rows) / inactive if inactive else None,
                     first_time_mae_ms=sum(row["timing_sum_ms"] for row in rows) / matched if matched else None)
        result[key] = means
    return result


@torch.no_grad()
def evaluate(model, data, scaler, device, cases, split="val", predictor=None, physical_scoring=False):
    model.eval()
    paths = {path.name: path for path in data[split]}
    items = []
    for name, sample in cases:
        history, target = batch_tensors(data, scaler, device, paths[name], sample)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        prediction = (model.rollout(history, data["coords"], data["adjacency"], 750) if predictor is None else
                      predictor(model, history, data["coords"], data["adjacency"], 750))
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        model_seconds = time.perf_counter() - started
        initial, truth, pred = history[0, -1].cpu().numpy(), target[0].cpu().numpy(), prediction[0].cpu().numpy()
        if physical_scoring:
            minimum = np.array([-100., 0.], dtype=np.float64)
            scale = np.array([150., .0012], dtype=np.float64)
            raw_truth = data['cache'].get(paths[name]).fields(sample, 251, 1001).astype(np.float64)
            raw_prediction = scaler.decode(pred).astype(np.float64)
            initial = (scaler.decode(initial).astype(np.float64) - minimum) / scale
            truth, pred = (raw_truth - minimum) / scale, (raw_prediction - minimum) / scale
        item = {"batch": name, "sample": sample, "model_seconds": model_seconds,
                "windows": {f"{lo}-{hi}": window_metrics(initial, truth, pred, scaler, lo, hi) for lo, hi in WINDOWS},
                "frame_nrmse": np.sqrt(np.mean((pred.astype(np.float64) - truth)**2, axis=1)).tolist(),
                "prediction_min_normalized": pred.min(axis=(0, 1)).tolist(),
                "prediction_max_normalized": pred.max(axis=(0, 1)).tolist(),
                "late_activation": bool(np.any((truth[499:-1, :, 0] < threshold_of(scaler)) &
                                                (truth[500:, :, 0] >= threshold_of(scaler))))}
        items.append(item)
        print(f"EVAL {name}/s{sample:02d} earlyV={100*item['windows']['500-1000']['v_nrmse']:.4f}% "
              f"lateV={100*item['windows']['1500-2000']['v_nrmse']:.4f}%", flush=True)
    result = {"split": split, "cases": len(items), "per_case": items, "summary": aggregate(items),
              "scoring": "physical_F32_prediction_raw_GT_F64_fixed_150mV_1200nM" if physical_scoring else "normalized_field"}
    result["model_seconds_mean"] = float(np.mean([item["model_seconds"] for item in items]))
    result["strata"] = {str(flag): {"cases": len(selected), "summary": aggregate(selected)}
                        for flag in (False, True) if (selected := [item for item in items if item["late_activation"] == flag])}
    return result


def selection_score(report):
    summary = report["summary"]
    field = lambda key: .5 * (summary[key]["v_nrmse"] + summary[key]["ca_nrmse"])
    late_f1 = summary["1500-2000"]["activation"]["f1"]
    return .5 * field("500-1000") + .25 * field("1000-1500") + .25 * field("1500-2000") + (
        .02 * (1 - late_f1) if late_f1 is not None else 0.)


@torch.no_grad()
def trajectory_consistency(actual, reference):
    error = actual - reference
    maximum = float(error.abs().max())
    rms = float(error.square().mean().sqrt())
    return {"max_abs_normalized": maximum, "rmse_normalized": rms,
            "maximum_absolute_tolerance": 1e-3, "rmse_tolerance": 1e-5,
            "passed": maximum <= 1e-3 and rms <= 1e-5}


@torch.no_grad()
def reload_metrics(model, restored, history, coords, adjacency):
    model.eval()
    restored.eval()
    same_state = all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
    actual = model.rollout(history, coords, adjacency, 750)
    repeat = model.rollout(history, coords, adjacency, 750)
    reloaded = restored.rollout(history, coords, adjacency, 750)
    repeat_error, reload_error = repeat - actual, reloaded - actual
    result = {"state_tensors_bitwise_equal": same_state, "config_equal": model.config() == restored.config(),
              "repeat_max_abs_normalized": float(repeat_error.abs().max()),
              "reload_max_abs_normalized": float(reload_error.abs().max()),
              "repeat_rmse_normalized": float(repeat_error.square().mean().sqrt()),
              "reload_rmse_normalized": float(reload_error.square().mean().sqrt()),
              "maximum_absolute_tolerance": 1e-3, "rmse_tolerance": 1e-5}
    result["passed"] = (same_state and result["config_equal"] and result["reload_max_abs_normalized"] <= 1e-3
                        and result["reload_rmse_normalized"] <= 1e-5)
    return result
