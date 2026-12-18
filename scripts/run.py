# 基础入口，AR 和 Pure ODE 共用：--mode 选 inspect/init/train/verify/evaluate/rollout。
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.default_config import DT_MS, FORECAST_END, OBSERVED_END, POLICY, parse_args
from models.AR.ar_ode import GraphMemoryODE
from configs.data_loader import Scaler, load_data, save_json, set_seed, sha256
from configs.metrics import aggregate_metrics, case_report, fmt, forecast_case, forecast_tensors, measure_forecast, split_cases
from models.common.trainer import field_loss, fresh_model, load_checkpoint, train


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def inspect(data, device):
    samples = sum(data["cache"].get(path).shape[0] for path in data["files"])
    print(f"files: {len(data['files'])}, samples: {samples}, batch shape [samples,time,nodes]: {data['shape']}")
    print(f"split: {len(data['train'])} train / {len(data['val'])} val / {len(data['test'])} test")
    print(f"protocol: observe 0-500 ms, integrate 502-1000 ms; device: {device}")


def init_from_ar(args, data, device):
    """Copy AR weights into the continuous model without any optimization."""
    reference, scaler, _ = load_checkpoint(args.ar_checkpoint, device)
    model = GraphMemoryODE(reference.config(), step_ms=args.ode_step_ms).to(device)
    model.backbone.load_state_dict(reference.state_dict(), strict=True)
    model.backbone.history_steps = args.history_steps
    initialization = {"source_ar_checkpoint": str(args.ar_checkpoint.resolve()),
                      "source_ar_sha256": sha256(args.ar_checkpoint), "optimization_updates": 0}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": model.model_type, "model_config": model.config(), "model_state_dict": model.state_dict(),
                "normalization": scaler.state_dict(), "policy": dict(POLICY), "initialization": initialization},
               args.output_dir / "initialized.pt")
    print(f"saved: {args.output_dir / 'initialized.pt'} ({sum(p.numel() for p in model.parameters()):,} parameters)")


def init_direct(args, data, device):
    """Save fresh direct-ODE parameters without optimization or pretrained input."""
    model, scaler = fresh_model(args, data, device), Scaler()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "initialized.pt").exists():
        print("Initialization already exists; choose a new output directory")
        return 1
    torch.save({"model_type": model.model_type, "model_config": model.config(), "model_state_dict": model.state_dict(),
                "normalization": scaler.state_dict(), "policy": dict(POLICY), "initialization": model.initialization},
               args.output_dir / "initialized.pt")
    print(f"saved: {args.output_dir / 'initialized.pt'} ({sum(p.numel() for p in model.parameters()):,} parameters)")


def init(args, data, device):
    return (init_direct if args.family == "direct" else init_from_ar)(args, data, device)


class HiddenFuture:
    """Batch proxy that returns NaN for every frame after the observation window."""

    def __init__(self, batch, nodes):
        self.batch, self.nodes = batch, nodes

    def fields(self, sample, start, stop):
        if start > OBSERVED_END:
            return np.full((stop - start, self.nodes, 2), np.nan, dtype=np.float32)
        return self.batch.fields(sample, start, stop)


def verify(args, data, device):
    """Implementation checks on one real case: exact anchor, finite forecast, save/reload, no future leakage,
    sensitivity to the observed voltage, half-step refinement and optionally finite gradients."""
    model, scaler, _ = load_checkpoint(args.checkpoint, device)
    path, sample = split_cases(data, args.split, 1, args.seed)[0]
    batch = data["cache"].get(path)
    target_end = OBSERVED_END + args.horizon_ms // 2
    times = [2.0 * k for k in range(1, args.horizon_ms // 2 + 1)]
    started = time.monotonic()
    with torch.no_grad():
        observed, target, predicted = forecast_case(model, batch, sample, data, scaler, device, OBSERVED_END, target_end)
        anchor_error = float((model.field(model.initial_state(observed)) - observed[:, -1]).abs().max())
        refined = model.forecast(observed, data["coords"], data["adjacency"], times, step_ms=model.step_ms / 2)
        refinement = (predicted - refined).square().mean((0, 1, 2)).sqrt().cpu().numpy()
        reloaded = load_checkpoint(args.checkpoint, device)[0].forecast(observed, data["coords"], data["adjacency"], times)
        reload_error = float((predicted - reloaded).abs().max())
        _, hidden_target, guarded = forecast_case(model, HiddenFuture(batch, data["nodes"]), sample, data, scaler, device,
                                                  OBSERVED_END, target_end)
        masking_error = float((predicted - guarded).abs().max())
        changed = observed.clone()
        changed[:, -1, :512, 0] += 0.02
        response = model.forecast(changed, data["coords"], data["adjacency"], [2.0])
        positive_control = float((response[:, 0] - predicted[:, 0]).abs().max())
        metrics = measure_forecast(observed, target, predicted, scaler)
    checks = {"exact_observed_anchor": anchor_error == 0,
              "finite_short_forecast": bool(torch.isfinite(predicted).all()),
              "reload_equal": reload_error <= 1e-6,
              "future_labels_masked": bool(torch.isnan(hidden_target).all()) and masking_error <= 1e-6,
              "observed_voltage_affects_forecast": positive_control > 1e-4}
    report = {"case": f"{path.stem}/sample{sample:02d}", "split": args.split, "model": model.config(), "nodes": data["nodes"],
              "observed_ms": [0, OBSERVED_END * DT_MS], "predicted_ms": [OBSERVED_END * DT_MS + DT_MS, target_end * DT_MS],
              "checks": checks, "anchor_max_error": anchor_error, "reload_max_error": reload_error,
              "future_mask_max_error": masking_error, "positive_control_max_change": positive_control,
              "refinement_rmse_mv_nm": (refinement * np.array([scaler.scale[0], scaler.scale[1] * 1e6])).tolist(),
              "metrics": metrics, "checkpoint_sha256": sha256(args.checkpoint)}
    if args.backward_ms:
        train_batch = data["cache"].get(data["train"][0])
        history = torch.from_numpy(scaler.encode(train_batch.fields(0, 0, OBSERVED_END + 1))[None]).to(device)
        truth = torch.from_numpy(scaler.encode(train_batch.fields(0, OBSERVED_END + 1, OBSERVED_END + 1 + args.backward_ms // 2))[None]).to(device)
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        model.train()
        forecast = model.rollout(history, data["coords"], data["adjacency"], truth.shape[1], checkpoint_steps=True)
        loss, parts = field_loss(forecast, history, truth, data["adjacency"], scaler, args)
        loss.backward()
        checks["finite_gradients"] = all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                        for p in model.parameters())
        checks["model_state_unchanged"] = all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
        report["backward_check"] = {"horizon_ms": args.backward_ms, "losses": parts}
        model.zero_grad(set_to_none=True)
        model.eval()
    report["seconds"] = time.monotonic() - started
    report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.output_dir / "verification.json", report)
    print(json.dumps({key: report[key] for key in ("case", "checks", "refinement_rmse_mv_nm", "seconds")}, indent=2))
    sys.exit(0 if all(checks.values()) else 1)


@torch.no_grad()
def evaluate(args, data, device):
    """Field errors and events per case for the ODE checkpoint and optionally the AR baseline on the same cases."""
    model, scaler, policy = load_checkpoint(args.checkpoint, device)
    reference = load_checkpoint(args.ar_checkpoint, device) if args.ar_checkpoint else None
    cases = split_cases(data, args.split, args.cases, args.seed)
    report = {"status": "running", "split": args.split, "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_sha256": sha256(args.checkpoint), "model": model.config(), "policy": policy,
              "normalization": scaler.state_dict(), "observed_ms": [0, OBSERVED_END * DT_MS],
              "predicted_ms": [OBSERVED_END * DT_MS + DT_MS, FORECAST_END * DT_MS], "per_case": []}
    baseline = {"status": "running", "checkpoint": str(args.ar_checkpoint.resolve()), "policy": reference[2], "per_case": []} if reference else None
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, (path, sample) in enumerate(cases, 1):
        batch = data["cache"].get(path)
        observed, target, predicted = forecast_tensors(model, batch, sample, data, scaler, device)
        metrics, trajectory = case_report(observed, target, predicted, scaler)
        report["per_case"].append({"batch": path.name, "sample": sample, **metrics, "trajectory": trajectory})
        line = f"{index}/{len(cases)} {path.stem}/sample{sample:02d} V={metrics['v_rmse_mv']:.3f}mV Ca={metrics['ca_rmse_mm']*1e6:.3f}nM activation F1={fmt(trajectory['activation']['f1'], 4)}"
        if reference:
            ar_model, _, ar_policy = reference
            ar_prediction = ar_model.rollout(observed, data["coords"], data["adjacency"], FORECAST_END - OBSERVED_END,
                                             clamp=ar_policy["feedback_clamp"])
            ar_metrics, ar_trajectory = case_report(observed, target, ar_prediction, scaler)
            baseline["per_case"].append({"batch": path.name, "sample": sample, **ar_metrics, "trajectory": ar_trajectory})
            line += f" | AR V={ar_metrics['v_rmse_mv']:.3f}mV F1={fmt(ar_trajectory['activation']['f1'], 4)}"
            save_json(args.output_dir / "ar_metrics.json", baseline)
        save_json(args.output_dir / "metrics.json", report)
        print(line, flush=True)
    report.update(status="completed", summary=aggregate_metrics(report["per_case"]), elapsed_seconds=time.monotonic() - started)
    save_json(args.output_dir / "metrics.json", report)
    if baseline:
        baseline.update(status="completed", summary=aggregate_metrics(baseline["per_case"]))
        save_json(args.output_dir / "ar_metrics.json", baseline)
    print(json.dumps({key: report["summary"][key] for key in ("cases", "v_rmse_mv", "ca_rmse_mm", "activation_miss_rate")}, indent=2))


@torch.no_grad()
def rollout(args, data, device):
    """Export one case as rollout_selected.npz (every 2 ms, first frame = observed 500 ms) for plot_results.py."""
    model, scaler, _ = load_checkpoint(args.checkpoint, device)
    path = data[args.split][args.batch_index]
    batch = data["cache"].get(path)
    observed, target, predicted = forecast_tensors(model, batch, args.sample, data, scaler, device)
    predictions = {"pred": predicted}
    if args.ar_checkpoint:
        ar_model, _, ar_policy = load_checkpoint(args.ar_checkpoint, device)
        predictions["ar"] = ar_model.rollout(observed, data["coords"], data["adjacency"], FORECAST_END - OBSERVED_END,
                                             clamp=ar_policy["feedback_clamp"])
    times = np.arange(OBSERVED_END, FORECAST_END + 1) * DT_MS
    truth = scaler.decode(torch.cat((observed[:, -1:], target), dim=1)[0].cpu().numpy())
    case_dir = args.output_dir / "predictions" / f"{path.stem}_sample{args.sample:02d}"
    case_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, frames in predictions.items():
        decoded = scaler.decode(torch.cat((observed[:, -1:], frames), dim=1)[0].cpu().numpy())
        np.savez(case_dir / ("rollout_selected.npz" if name == "pred" else "rollout_ar.npz"), times_ms=times,
                 coords=data["coords_physical"], true_v=truth[..., 0], pred_v=decoded[..., 0],
                 true_ca=truth[..., 1], pred_ca=decoded[..., 1])
        rmse = np.sqrt(np.mean((decoded[1:] - truth[1:]).astype(np.float64) ** 2, axis=(0, 1)))
        summary[name] = {"v_rmse_mv": float(rmse[0]), "ca_rmse_nm": float(rmse[1] * 1e6)}
    save_json(case_dir / "metadata.json", {"checkpoint": str(args.checkpoint.resolve()), "case": f"{path.stem}/sample{args.sample:02d}",
                                           "times_ms": [float(times[0]), float(times[-1])], "window_rmse": summary})
    print(f"saved: {case_dir}")
    print(json.dumps(summary, indent=2))


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        print("Project execution requires a Slurm allocation on server 254", file=sys.stderr)
        return 1
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    data = load_data(args.data_dir, device, args.train_batches, args.val_batches, cache_size=max(3, args.batch_size + 1))
    inspect(data, device)
    modes = {"init": init, "train": train, "verify": verify, "evaluate": evaluate, "rollout": rollout}
    code = None
    if args.mode in modes:
        code = modes[args.mode](args, data, device)
    data["cache"].close()
    return code


if __name__ == "__main__":
    sys.exit(main())
