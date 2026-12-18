# 自由窗口预测入口：给定 0–500 ms 观测，输出任意指定时刻的 V/Ca。
"""Query a Pure checkpoint at absolute times after observing0--500ms."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from configs.data_loader import load_data, save_json, sha256
from configs.default_config import DT_MS, OBSERVED_END
from models.common.trainer import load_checkpoint


def requested_times(start_ms, end_ms, output_step_ms, explicit=None):
    if explicit is not None:
        return np.asarray(explicit, dtype=np.float64)
    return np.concatenate((np.arange(start_ms, end_ms, output_step_ms), [end_ms]))


def observed_history(batch, sample, scaler, device):
    fields = scaler.encode(batch.fields(sample, 0, OBSERVED_END + 1))
    return torch.from_numpy(fields[None]).to(device)


@torch.no_grad()
def predict_at_times(model, history, coords, adjacency, absolute_times_ms):
    times, inverse = np.unique(absolute_times_ms, return_inverse=True)
    offsets = (times - OBSERVED_END * DT_MS).tolist()
    prediction = model.forecast(history, coords, adjacency, offsets)
    return prediction[:, torch.as_tensor(inverse, device=prediction.device)]


@torch.no_grad()
def predict_from_state(model, state, coords, adjacency, absolute_times_ms, last_time_ms):
    times, inverse = np.unique(absolute_times_ms, return_inverse=True)
    fields = []
    for time_ms in times:
        state = model.advance(state, coords, adjacency, float(time_ms - last_time_ms))
        fields.append(model.field(state).clone())
        last_time_ms = float(time_ms)
    prediction = torch.stack(fields, dim=1)
    return prediction[:, torch.as_tensor(inverse, device=prediction.device)], state, last_time_ms


def truth_at_times(batch, sample, absolute_times_ms):
    positions = np.asarray(absolute_times_ms) / DT_MS
    lower, upper = np.floor(positions).astype(int), np.ceil(positions).astype(int)
    first, last = int(lower.min()), int(upper.max())
    values = batch.fields(sample, first, last + 1)
    fraction = (positions - lower).astype(np.float32)[:, None, None]
    return (1 - fraction) * values[lower - first] + fraction * values[upper - first]


def main(argv=None):
    if not os.environ.get("SLURM_JOB_ID"):
        print("Project execution requires a Slurm allocation on server254", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--start-ms", type=float)
    parser.add_argument("--end-ms", type=float, default=2000.)
    parser.add_argument("--output-step-ms", type=float, default=2.)
    parser.add_argument("--times-ms", type=float, nargs="+")
    parser.add_argument("--state-in", type=Path)
    parser.add_argument("--state-out", type=Path)
    parser.add_argument("--include-truth", action="store_true", help="Export stored2ms truth/interpolation for plotting after prediction")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    checkpoint_hash = sha256(args.checkpoint)
    model, scaler, policy = load_checkpoint(args.checkpoint, device)
    model.eval()
    data = load_data(args.data_dir, device)
    path = data[args.split][args.batch_index]
    batch = data["cache"].get(path)
    case = {"split": args.split, "batch": path.name, "sample": args.sample}
    restored, state_in_hash, source_checks = None, None, None
    last_time_ms = OBSERVED_END * DT_MS
    if args.state_in is not None:
        state_in_hash = sha256(args.state_in)
        restored = torch.load(args.state_in, map_location=device, weights_only=False)
        source_checks = {"checkpoint_sha256_matches": restored["checkpoint_sha256"] == checkpoint_hash,
                         "case_matches": restored["case"] == case,
                         "normalization_matches": restored["normalization"] == scaler.state_dict()}
        if not all(source_checks.values()):
            print(json.dumps({"status": "failed_state_source", "checks": source_checks}), flush=True)
            data["cache"].close()
            return 1
        last_time_ms = restored["last_time_ms"]
        history = None
    else:
        history = observed_history(batch, args.sample, scaler, device)
    start_ms = args.start_ms if args.start_ms is not None else (last_time_ms + DT_MS if restored is not None else 1000.)
    times = requested_times(start_ms, args.end_ms, args.output_step_ms, args.times_ms)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    stateful = args.state_in is not None or args.state_out is not None
    if stateful:
        with torch.no_grad():
            state = restored["state"] if restored is not None else model.initial_state(history)
            prediction, state, last_time_ms = predict_from_state(
                model, state, data["coords"], data["adjacency"], times, last_time_ms)
    else:
        prediction = predict_at_times(model, history, data["coords"], data["adjacency"], times)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model_seconds = time.perf_counter() - started
    state_output = None
    if args.state_out is not None:
        cpu_state = (tuple(value.detach().cpu() for value in state) if isinstance(state, tuple)
                     else state.detach().cpu())
        args.state_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": cpu_state, "last_time_ms": last_time_ms,
                    "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
                    "case": case, "normalization": scaler.state_dict(),
                    "observed_ms": [0, OBSERVED_END * DT_MS]}, args.state_out)
        state_output = {"path": str(args.state_out.resolve()), "sha256": sha256(args.state_out),
                        "last_time_ms": last_time_ms}
    physical = scaler.decode(prediction[0].cpu().numpy())
    arrays = {"times_ms": times, "coords": data["coords_physical"],
              "pred_v": physical[..., 0], "pred_ca": physical[..., 1]}
    if args.include_truth:
        truth = truth_at_times(batch, args.sample, times)
        arrays.update(true_v=truth[..., 0], true_ca=truth[..., 1])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_dir / "forecast_selected.npz", **arrays)
    checkpoint_hash_after = sha256(args.checkpoint)
    metadata = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash_after,
                "checkpoint_sha256_before_prediction": checkpoint_hash,
                "checkpoint_file_unchanged": checkpoint_hash_after == checkpoint_hash, "model_weight_updates": 0,
                "state_in": {"path": str(args.state_in.resolve()), "sha256": state_in_hash,
                             "last_time_ms": restored["last_time_ms"]} if restored is not None else None,
                "state_out": state_output, "state_source_checks": source_checks,
                "history_encoded_this_call": restored is None,
                "job_id": os.environ["SLURM_JOB_ID"], "split": args.split, "batch": path.name, "sample": args.sample,
                "observed_ms": [0, OBSERVED_END * DT_MS], "requested_times_ms": times.tolist(),
                "nodes": data["nodes"], "model": model.config(), "policy": policy,
                "normalization": scaler.state_dict(), "output_units": {"voltage": "mV", "calcium": "mM"},
                "truth_exported_after_prediction": args.include_truth,
                "truth_sampling": "Linear interpolation of stored2ms frames" if args.include_truth else None,
                "finite_prediction": bool(np.isfinite(physical).all()),
                "prediction_ranges_per_query": [
                    {"time_ms": float(value), "v_min_mv": float(physical[index, :, 0].min()),
                     "v_max_mv": float(physical[index, :, 0].max()),
                     "ca_min_mm": float(physical[index, :, 1].min()),
                     "ca_max_mm": float(physical[index, :, 1].max())}
                    for index, value in enumerate(times)],
                "model_seconds": model_seconds, "timing_includes_history_encoding_and_integration": restored is None,
                "timing_includes_integration": True,
                "timing_includes_io_scoring_and_cpu_transfer": False, "warmup_repeats": 0,
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    save_json(args.output_dir / "forecast_metadata.json", metadata)
    data["cache"].close()
    print(json.dumps({"output_dir": str(args.output_dir), "queries": len(times), "model_seconds": model_seconds,
                      "observed_ms": metadata["observed_ms"], "truth_exported": args.include_truth,
                      "finite_prediction": metadata["finite_prediction"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
