# 评估指标：V/Ca 的 NRMSE、波前误差、激活事件匹配，以及基础训练挑最优轮用的 validation_score。
import numpy as np
import torch

from configs.default_config import (ACTIVATION_MV, DT_MS, EVENT_TOLERANCE_MS, FORECAST_END, HORIZONS_MS,
                                    OBSERVED_END, WINDOWS_MS)


def fmt(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


def forecast_case(model, batch, sample, data, scaler, device, history_end, target_end, clamp=False):
    observed = torch.from_numpy(scaler.encode(batch.fields(sample, 0, history_end + 1))[None]).to(device)
    target = torch.from_numpy(scaler.encode(batch.fields(sample, history_end + 1, target_end + 1))[None]).to(device)
    prediction = model.rollout(observed, data["coords"], data["adjacency"], target_end - history_end, clamp=clamp)
    return observed, target, prediction


def forecast_tensors(model, batch, sample, data, scaler, device, clamp=False):
    return forecast_case(model, batch, sample, data, scaler, device, OBSERVED_END, FORECAST_END, clamp)


def threshold_of(scaler):
    return (ACTIVATION_MV - scaler.minimum[0]) / scaler.scale[0]


def measure_forecast(observed, target, prediction, scaler):
    persistence = observed[:, -1:].expand_as(target)
    rmse = (prediction - target).square().mean(dim=(0, 1, 2)).sqrt()
    persistence_rmse = (persistence - target).square().mean(dim=(0, 1, 2)).sqrt()
    previous = torch.cat((observed[:, -1:], target[:, :-1]), dim=1)
    change = (target - previous).abs()
    activity = torch.maximum(change[..., 0] / 0.05, change[..., 1] / 0.02).clamp(max=1.0)
    front_rmse = (((prediction - target).square() * activity[..., None]).sum(dim=(0, 1, 2)) / (activity.sum() + 1e-12)).sqrt()

    threshold = threshold_of(scaler)
    true_v = torch.cat((observed[:, -1:, :, 0], target[..., 0]), dim=1)
    pred_v = torch.cat((observed[:, -1:, :, 0], prediction[..., 0]), dim=1)
    true_cross = (true_v[:, :-1] < threshold) & (true_v[:, 1:] >= threshold)
    pred_cross = (pred_v[:, :-1] < threshold) & (pred_v[:, 1:] >= threshold)
    true_valid, pred_valid = true_cross.any(1)[0], pred_cross.any(1)[0]
    matched = true_valid & pred_valid
    true_index = true_cross.to(torch.int64).argmax(1)[0]
    pred_index = pred_cross.to(torch.int64).argmax(1)[0]
    values = torch.cat((rmse, front_rmse, persistence_rmse)).cpu().numpy()

    horizon_v, horizon_ca = {}, {}
    for milliseconds in HORIZONS_MS:
        step = int(round(milliseconds / DT_MS))
        if step <= target.shape[1]:
            frame = (prediction[:, step - 1] - target[:, step - 1]).square().mean(dim=(0, 1)).sqrt()
            horizon_v[f"{milliseconds:g}"], horizon_ca[f"{milliseconds:g}"] = float(frame[0]), float(frame[1])
    return {
        "v_nrmse": float(values[0]), "ca_nrmse": float(values[1]),
        "front_v_nrmse": float(values[2]), "front_ca_nrmse": float(values[3]),
        "persistence_v_nrmse": float(values[4]), "persistence_ca_nrmse": float(values[5]),
        "v_rmse_mv": float(values[0] * scaler.scale[0]), "ca_rmse_mm": float(values[1] * scaler.scale[1]),
        "horizon_v_nrmse": horizon_v, "horizon_ca_nrmse": horizon_ca,
        "outside_range_fraction": float(((prediction < 0) | (prediction > 1)).float().mean()),
        "negative_ca_fraction": float((prediction[..., 1] < 0).float().mean()),
        "nonfinite_fraction": float((~torch.isfinite(prediction)).float().mean()),
        "true_activated_nodes": int(true_valid.sum()), "predicted_activated_nodes": int(pred_valid.sum()),
        "matched_activated_nodes": int(matched.sum()), "false_activated_nodes": int((~true_valid & pred_valid).sum()),
        "true_repeated_activation_nodes": int((true_cross.sum(1)[0] > 1).sum()),
        "predicted_repeated_activation_nodes": int((pred_cross.sum(1)[0] > 1).sum()),
        "timing_error_sum_steps": float((pred_index[matched] - true_index[matched]).abs().sum()),
        "node_count": target.shape[2],
    }


def event_rates(true_count, matched, false_count, inactive, timing_sum):
    return {
        "activation_miss_rate": None if true_count == 0 else (true_count - matched) / true_count,
        "false_activation_rate": None if inactive == 0 else false_count / inactive,
        "activation_time_mae_ms": None if matched == 0 else timing_sum * DT_MS / matched,
    }


def aggregate_metrics(items):
    names = ("v_nrmse", "ca_nrmse", "front_v_nrmse", "front_ca_nrmse", "persistence_v_nrmse", "persistence_ca_nrmse",
             "v_rmse_mv", "ca_rmse_mm", "outside_range_fraction", "negative_ca_fraction", "nonfinite_fraction")
    result = {name: float(np.mean([item[name] for item in items])) for name in names}
    for name in ("horizon_v_nrmse", "horizon_ca_nrmse"):
        keys = sorted({key for item in items for key in item[name]}, key=float)
        result[name] = {key: float(np.mean([item[name][key] for item in items if key in item[name]])) for key in keys}
    true_count = sum(item["true_activated_nodes"] for item in items)
    matched = sum(item["matched_activated_nodes"] for item in items)
    false_count = sum(item["false_activated_nodes"] for item in items)
    inactive = sum(item["node_count"] - item["true_activated_nodes"] for item in items)
    result.update({
        "cases": len(items), "true_activated_nodes": true_count,
        "predicted_activated_nodes": sum(item["predicted_activated_nodes"] for item in items),
        "true_repeated_activation_nodes": sum(item["true_repeated_activation_nodes"] for item in items),
        "predicted_repeated_activation_nodes": sum(item["predicted_repeated_activation_nodes"] for item in items),
    })
    result.update(event_rates(true_count, matched, false_count, inactive, sum(item["timing_error_sum_steps"] for item in items)))
    return result


def validation_score(validation):
    names = ("v_nrmse", "ca_nrmse", "front_v_nrmse", "front_ca_nrmse", "activation_miss_rate", "false_activation_rate")
    return sum(validation[name] for name in names if validation[name] is not None)


def match_events(truth, prediction, tolerance_ms):
    """Ordered one-to-one matching: maximize matches, then minimize timing error."""
    truth, prediction = list(truth), list(prediction)
    previous = [(0, 0.0)] * (len(prediction) + 1)
    for actual in truth:
        current = [(0, 0.0)]
        for j, predicted in enumerate(prediction, 1):
            candidates = [previous[j], current[j - 1]]
            distance = abs(predicted - actual)
            if distance <= tolerance_ms:
                matched, error = previous[j - 1]
                candidates.append((matched + 1, error + distance))
            current.append(min(candidates, key=lambda pair: (-pair[0], pair[1])))
        previous = current
    return previous[-1]


def crossing_metrics(truth, prediction, tolerance_ms=EVENT_TOLERANCE_MS, dt_ms=DT_MS):
    """Event counts and F1 for boolean crossing masks [steps, nodes]."""
    true_count, pred_count = truth.sum(0), prediction.sum(0)
    matched, timing = 0, 0.0
    single = (true_count == 1) & (pred_count == 1)
    if single.any():
        distance = np.abs(truth[:, single].argmax(0) - prediction[:, single].argmax(0)) * dt_ms
        valid = distance <= tolerance_ms
        matched += int(valid.sum())
        timing += float(distance[valid].sum())
    for node in np.flatnonzero((true_count > 0) & (pred_count > 0) & ~single):
        count, error = match_events(np.flatnonzero(truth[:, node]) * dt_ms, np.flatnonzero(prediction[:, node]) * dt_ms, tolerance_ms)
        matched, timing = matched + count, timing + error
    true_total, pred_total = int(true_count.sum()), int(pred_count.sum())
    return {
        "true_events": true_total, "predicted_events": pred_total, "matched_events": matched,
        "missed_events": true_total - matched, "false_events": pred_total - matched,
        "recall": matched / true_total if true_total else None,
        "precision": matched / pred_total if pred_total else None,
        "f1": 2 * matched / (true_total + pred_total) if true_total + pred_total else None,
        "matched_time_mae_ms": timing / matched if matched else None,
        "true_repeated_nodes": int((true_count > 1).sum()), "predicted_repeated_nodes": int((pred_count > 1).sum()),
    }


def trajectory_metrics(initial, target, prediction, scaler, anchor_ms=500.0):
    """Per-frame RMSE, window RMSE against holding the anchor, activation/deactivation events, front errors."""
    initial, target, prediction = map(np.asarray, (initial, target, prediction))
    finite = np.isfinite(prediction)
    result = {"nonfinite_fraction": float((~finite).mean()), "anchor_ms": anchor_ms,
              "event_tolerance_ms": EVENT_TOLERANCE_MS, "event_threshold_mv": ACTIVATION_MV}
    if not finite.all():
        return {**result, "failed_forecast": True}
    error = prediction.astype(np.float64) - target
    physical_scale = np.asarray(scaler.scale) * [1.0, 1e6]
    times = anchor_ms + np.arange(1, len(target) + 1) * DT_MS
    result["frame_times_ms"] = times.tolist()
    result["frame_rmse_mv_nm"] = (np.sqrt(np.mean(error**2, axis=1)) * physical_scale).tolist()
    result["outside_fraction_by_channel"] = ((prediction < 0) | (prediction > 1)).mean(axis=(0, 1)).tolist()
    result["negative_ca_fraction"] = float((prediction[..., 1] < 0).mean())
    result["saturated_fraction_by_channel"] = ((prediction <= 0) | (prediction >= 1)).mean(axis=(0, 1)).tolist()
    result["normalized_min"] = prediction.min(axis=(0, 1)).tolist()
    result["normalized_max"] = prediction.max(axis=(0, 1)).tolist()

    previous = np.concatenate((initial[None], target[:-1]))
    change = np.abs(target - previous)
    activity = np.minimum(1.0, np.maximum(change[..., 0] / 0.05, change[..., 1] / 0.02))
    weighted = np.einsum("tnc,tn->tc", error**2, activity)
    mass = activity.sum(axis=1, dtype=np.float64)

    def front_error(selected):
        denominator = mass[selected].sum()
        return [None, None] if denominator == 0 else (np.sqrt(weighted[selected].sum(axis=0) / denominator) * physical_scale).tolist()

    result["windows"], result["front"] = {}, {}
    for lower, upper in WINDOWS_MS:
        selected = (times > lower) & (times <= upper)
        if not selected.any():
            continue
        rmse = np.sqrt(np.mean(error[selected]**2, axis=(0, 1)))
        hold_rmse = np.sqrt(np.mean((initial[None] - target[selected]).astype(np.float64)**2, axis=(0, 1)))
        result["windows"][f"{lower}-{upper}"] = {
            "rmse_mv_nm": (rmse * physical_scale).tolist(), "nrmse": rmse.tolist(),
            "hold_rmse_mv_nm": (hold_rmse * physical_scale).tolist(),
            "skill_vs_hold": (1.0 - rmse / np.maximum(hold_rmse, 1e-12)).tolist(),
        }
        result["front"][f"{lower}-{upper}"] = {"rmse_mv_nm": front_error(selected),
                                              "active_fraction": float((activity[selected] > 0).mean())}
    result["horizon_front_rmse_mv_nm"] = {f"{h:g}": front_error(times == anchor_ms + h) for h in HORIZONS_MS}

    threshold = threshold_of(scaler)
    true_v = np.concatenate((initial[None, :, 0], target[..., 0]), axis=0)
    pred_v = np.concatenate((initial[None, :, 0], prediction[..., 0]), axis=0)
    up = lambda v: (v[:-1] < threshold) & (v[1:] >= threshold)
    down = lambda v: (v[:-1] >= threshold) & (v[1:] < threshold)
    result["activation"] = crossing_metrics(up(true_v), up(pred_v))
    result["deactivation"] = crossing_metrics(down(true_v), down(pred_v))
    true_cross, pred_cross = up(true_v), up(pred_v)
    true_valid, pred_valid = true_cross.any(0), pred_cross.any(0)
    matched = true_valid & pred_valid
    timing = np.abs(true_cross.argmax(0)[matched] - pred_cross.argmax(0)[matched]) * DT_MS
    result["first_activation"] = {
        "true_nodes": int(true_valid.sum()), "predicted_nodes": int(pred_valid.sum()), "matched_nodes": int(matched.sum()),
        "missed_nodes": int((true_valid & ~pred_valid).sum()), "false_nodes": int((~true_valid & pred_valid).sum()),
        "time_median_ms": float(np.median(timing)) if timing.size else None,
        "time_mae_ms": float(timing.mean()) if timing.size else None,
    }
    return result


def split_cases(data, split, count, seed):
    if split == "val" and count:
        rng = np.random.default_rng(seed + 1000)
        return [(data["val"][i % len(data["val"])], int(rng.integers(data["cache"].get(data["val"][i % len(data["val"])]).shape[0])))
                for i in range(count)]
    cases = [(path, sample) for path in data[split] for sample in range(data["cache"].get(path).shape[0])]
    return cases[:count] if count else cases


def case_report(observed, target, predicted, scaler):
    initial, truth, prediction = observed[0, -1].cpu().numpy(), target[0].cpu().numpy(), predicted[0].cpu().numpy()
    return measure_forecast(observed, target, predicted, scaler), trajectory_metrics(initial, truth, prediction, scaler)
