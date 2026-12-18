# 用 CRN 物理方程生成教师轨迹和独立参考解的试验入口（主线不调用）。
"""Generate CRN teachers and independent references through server254 Slurm."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def reference_overlap(prefix, observed):
    import numpy as np

    rounded = prefix.astype(np.float16).astype(np.float32)
    scale = np.array([150., .0012])
    error = (rounded.astype(np.float64) - observed) / scale
    per_frame = np.sqrt(np.mean(error ** 2, axis=1))
    rms = np.sqrt(np.mean(error ** 2, axis=(0, 1)))
    maximum = np.max(np.abs(error), axis=(0, 1))
    raw_error = (prefix.astype(np.float64) - observed) / scale
    checks = {"initial_visible_quantized_bitwise_equal": bool(np.array_equal(rounded[0], observed[0])),
        "both_quantized_nrmse_below_registered_upper": bool(np.max(rms) < .0001),
        "every_frame_quantized_nrmse_below_registered_upper": bool(np.max(per_frame) < .0001),
        "both_maximum_normalized_absolute_within_tolerance": bool(np.max(maximum) <= .001)}
    return {"checks": checks, "frames": len(prefix), "end_ms": (len(prefix) - 1) * 2,
        "quantized_nrmse_V_Ca": rms.tolist(), "quantized_frame_nrmse_V_Ca": per_frame.tolist(),
        "maximum_normalized_absolute_V_Ca": maximum.tolist(),
        "quantized_equal_value_fraction_V_Ca": np.mean(rounded == observed, axis=(0, 1)).tolist(),
        "raw_float32_to_saved_float16_nrmse_V_Ca": np.sqrt(np.mean(raw_error ** 2, axis=(0, 1))).tolist()}


def reference_preflight(args, batch, generator, neighbors, coordinates):
    import hashlib
    import numpy as np
    from configs.data_loader import save_json, sha256

    started = time.perf_counter()
    records = freeze_reference_predictions(args)
    initial = batch.array("full_init")
    state = np.array(initial[args.sample].reshape(-1, 21), copy=True)
    initial_hash = hashlib.sha256(state.tobytes()).hexdigest()
    model = generator.Courtemanche1998()
    source = Path(__file__).resolve().parents[3] / "code/DATASET/total_generator_normalize_v10.py"
    dt = args.reference_step_ms
    steps = int(round(args.reference_end_ms / dt))
    overlap_step = int(round(min(args.reference_end_ms, 2000) / dt))
    sample_steps, log_steps, snapshot_steps = (int(round(interval / dt)) for interval in (2, 100, 500))
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if args.reference_predictions is not None:
        arguments["reference_predictions"] = [str(path) for path in args.reference_predictions]
    report = {"status": "reference_preflight_running", "job_id": os.environ["SLURM_JOB_ID"],
        "case": [args.batch, args.sample], "role": "independent_reference_generation_only",
        "arguments": arguments, "input_forecasts": records,
        "initial_member": {"dtype": str(initial.dtype), "shape": list(initial.shape),
            "sample_sha256": initial_hash, "state_dtype": str(state.dtype), "state_shape": list(state.shape)},
        "graph_sha256": sha256(args.graph), "parameters_sha256": hashlib.sha256(model.params.tobytes()).hexdigest(),
        "parameter_dtype": str(model.params.dtype), "variables": model.var_names,
        "source_sha256": {str(Path(__file__).resolve()): sha256(Path(__file__).resolve()), str(source): sha256(source),
            str(Path(__file__).resolve().parents[2] / "configs/data_loader.py"):
                sha256(Path(__file__).resolve().parents[2] / "configs/data_loader.py")},
        "protocol": {"query_full_init_read": True, "full_init_supplied_to_predictor": False,
            "predictor_or_model_updates": 0, "reference_ms": [0, args.reference_end_ms], "step_ms": dt, "save_step_ms": 2,
            "operator": "original float32 V diffusion D=.08, clip[-100,50], then ionic RK4",
            "scoring": "simulation cast to original float16, then compare saved V/Ca; fixed150mV/1200nM",
            "quantized_field_and_each_frame_nrmse_strict_upper": .0001, "maximum_normalized_absolute_tolerance": .001,
            "overlap_comparison_ms": [0, min(args.reference_end_ms, 2000)],
            "continuation": "same unquantized full21 state; no reset from stored/quantized2000ms fields",
            "truth_read_timing": "overlap prefix hashed before comparing stored data; for3000ms, stored0-2000 is read before final reference artifact; forecasts fixed before any reference comparison",
            "budget": {"cpus": 32, "host_memory_GB": 16, "slurm_minutes": 3 if args.reference_end_ms <= 100 else 25},
            "scope": "one synthetic reference and fixed-model diagnosis; not90test or indefinite-horizon accuracy"},
        "environment": {"numpy": np.__version__, "numba": generator.numba.__version__,
            "numba_threads": generator.numba.get_num_threads()}}
    report["checks"] = {"graph_coordinates_match": bool(np.array_equal(coordinates, batch.array("x_uni")[args.sample])),
                        "forecast_sources_admitted_before_reference": all(row["passed"] for row in records)}
    save_json(args.output_dir / "report.json", report)
    if not all(report["checks"].values()):
        report.update(status="reference_failed_source", reference_passed=False)
        del initial
        batch.close()
        save_json(args.output_dir / "report.json", report)
        return 1
    fields = [state[:, [0, 18]].copy()]
    finite = bool(np.isfinite(state).all())
    artifact = args.output_dir / ("reference_preflight.npz" if args.reference_end_ms == 10 else "reference_trajectory.npz")
    state_key = "state10" if args.reference_end_ms == 10 else "state_end"
    frozen_hash = None
    for step in range(steps):
        voltage = state[:, 0].copy()
        state[:, 0] = voltage + .08 * generator.compute_laplacian(voltage, neighbors) * dt
        state[:, 0] = np.clip(state[:, 0], -100., 50.)
        state = generator.step_cells(state, model.params, dt)
        finite &= bool(np.isfinite(state).all())
        if not finite:
            report.update(status="reference_failed_nonfinite", reference_passed=False,
                failed_step=step + 1, failed_time_ms=(step + 1) * dt, seconds_total=time.perf_counter() - started)
            del initial
            batch.close()
            save_json(args.output_dir / "report.json", report)
            return 1
        if (step + 1) % sample_steps == 0:
            fields.append(state[:, [0, 18]].copy())
        if step + 1 == overlap_step:
            prefix = np.stack(fields)
            prefix_hash = hashlib.sha256(prefix.tobytes()).hexdigest()
            report.update(status="reference_overlap_frozen", overlap_prefix={"sha256": prefix_hash,
                "frames": len(prefix), "end_ms": (len(prefix) - 1) * 2, "comparison_truth_read_before_prefix_hash": False})
            if overlap_step == steps:
                np.savez(artifact, field=prefix, times_ms=np.arange(len(prefix)) * 2, **{state_key: state})
                frozen_hash = sha256(artifact)
                report["artifact"] = {"path": str(artifact), "sha256": frozen_hash,
                    "bytes": artifact.stat().st_size, "comparison_truth_read_before_freeze": False,
                    "field_units": ["mV", "mM"], "state_end_ms": args.reference_end_ms}
            save_json(args.output_dir / "report.json", report)
            observed = batch.fields(args.sample, 0, len(prefix))
            overlap = reference_overlap(prefix, observed)
            report["overlap"] = overlap
            report["checks"].update(overlap["checks"])
            report.update(status="reference_continuing" if all(report["checks"].values()) else "reference_failed_overlap")
            save_json(args.output_dir / "report.json", report)
            print("REFERENCE_OVERLAP", json.dumps({"frames": len(prefix), "end_ms": overlap["end_ms"],
                "nrmse_V_Ca": overlap["quantized_nrmse_V_Ca"], "checks": report["checks"]}), flush=True)
            del prefix, observed
            if not all(report["checks"].values()):
                if frozen_hash is None:
                    np.savez(artifact, field=np.stack(fields), times_ms=np.arange(len(fields)) * 2, **{state_key: state})
                    report["artifact"] = {"path": str(artifact), "sha256": sha256(artifact),
                        "bytes": artifact.stat().st_size, "state_end_ms": (step + 1) * dt}
                report.update(reference_passed=False, seconds_total=time.perf_counter() - started)
                del initial
                batch.close()
                save_json(args.output_dir / "report.json", report)
                return 1
        if (step + 1) % snapshot_steps == 0:
            report.setdefault("state_snapshot_domains", {})[str(int(round((step + 1) * dt)))] = {
                "minimum_concentration": float(state[:, [16, 17, 18, 19, 20]].min()),
                "minimum_gate": float(state[:, 1:16].min()), "maximum_gate": float(state[:, 1:16].max()),
                "v_min_mv": float(state[:, 0].min()), "v_max_mv": float(state[:, 0].max()),
                "ca_min_mm": float(state[:, 18].min()), "ca_max_mm": float(state[:, 18].max())}
            save_json(args.output_dir / "report.json", report)
        if (step + 1) % log_steps == 0:
            print("REFERENCE_STEP", (step + 1) * dt, time.perf_counter() - started, flush=True)
    fields = np.stack(fields)
    if frozen_hash is None:
        np.savez(artifact, field=fields, times_ms=np.arange(len(fields)) * 2, **{state_key: state})
        frozen_hash = sha256(artifact)
        report["artifact"] = {"path": str(artifact), "sha256": frozen_hash, "bytes": artifact.stat().st_size,
            "stored_overlap_truth_read_before_final_freeze": True, "field_units": ["mV", "mM"],
            "state_end_ms": args.reference_end_ms}
    report["checks"].update(all_complete_endpoints_finite=finite, artifact_unchanged=sha256(artifact) == frozen_hash,
        overlap_prefix_unchanged_after_continuation=hashlib.sha256(fields[:report["overlap_prefix"]["frames"]].tobytes()).hexdigest() == prefix_hash)
    report.update(status="reference_frozen", reference_passed=bool(all(report["checks"].values())),
        nodes=len(state), frames=len(fields), checked_complete_endpoints_including_initial=steps + 1,
        seconds_reference_including_overlap=time.perf_counter() - started)
    save_json(args.output_dir / "report.json", report)
    score_integrity = (score_reference_forecasts(args, batch, fields, records, report)
                       if records and report["reference_passed"] else not records)
    report["checks"].update(artifact_unchanged_after_scoring=sha256(artifact) == frozen_hash,
        overlap_prefix_unchanged_after_scoring=hashlib.sha256(fields[:report["overlap_prefix"]["frames"]].tobytes()).hexdigest() == prefix_hash)
    report["reference_passed"] = bool(all(report["checks"].values()))
    passed = report["reference_passed"] and score_integrity
    report.update(status=("reference_preflight_completed" if args.reference_end_ms == 10 else "reference_completed")
        if passed else "reference_failed_integrity", passed=bool(passed), score_integrity=bool(score_integrity),
        seconds_total=time.perf_counter() - started)
    del initial
    batch.close()
    save_json(args.output_dir / "report.json", report)
    print("REFERENCE_RESULT", json.dumps({key: report[key] for key in
        ("status", "reference_passed", "score_integrity", "frames", "checked_complete_endpoints_including_initial", "seconds_total")}), flush=True)
    return 0 if report["passed"] else 1


def compiled_map_preflight(args):
    import hashlib
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(args.output_dir / "torch-cache")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    project = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project / "NeuralODE"))
    import numpy as np
    import torch
    from configs.data_loader import NpzBatch, save_json, sha256
    from models.physics.crn_physics import CRNPhysics, norm_scales, CONCENTRATION_FLOOR
    from finetune_physics import load_physical_graph

    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    reference_path = args.map_reference / "report.json"
    reference = json.loads(reference_path.read_text())
    reference_hash = sha256(reference_path)
    versions = project / "archive/方法研究/无标签物理约束/源码版本"
    producer_sources = {}
    for name, digest in reference["source_sha256"].items():
        original = Path(name)
        resolved = original if original.exists() and sha256(original) == digest else versions / (digest + original.suffix)
        producer_sources[name] = {"resolved_path": str(resolved), "sha256": digest,
                                  "matched": resolved.exists() and sha256(resolved) == digest}
    artifact = reference["artifacts"]["dt002"]
    raw_path = next(Path(name) for name in reference["inputs"] if Path(name).name == "replay_state500.npz")
    frozen_crn_path = versions / "dcb1913613bac53e474b795666550aec2f51500eed0446852bcf5281e5f9b216.py"
    source_paths = [Path(__file__).resolve()] + [(Path(__file__).resolve().parents[2] / name) for name in
        ("models/physics/crn_physics.py", "models/physics/finetune_physics.py", "configs/data_loader.py")]
    report = {"status": "source_checks_running", "job_id": os.environ["SLURM_JOB_ID"], "case": [args.batch, args.sample],
        "math_contract": "fixed_current_frozen_numba_dt002_physical_map_compiler_preflight",
        "A16_continuous_resolution_failed_retained": True, "not_historical_source": True, "not_accuracy_certification": True,
        "observed_end_ms": 500, "query_full_init_read": False, "query_future_truth_read": False,
        "source_sha256": {str(path): sha256(path) for path in source_paths}, "producer_sources": producer_sources,
        "reference_report": {"path": str(reference_path), "sha256": reference_hash}, "reference_artifact": artifact,
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device), "torch_threads": torch.get_num_threads(),
            "torch_cache_dir": os.environ["TORCHINDUCTOR_CACHE_DIR"], "compile_threads": os.environ["TORCHINDUCTOR_COMPILE_THREADS"]},
        "compile_options": {"fullgraph": True, "dynamic": False, "mode": "default", "autocast": False},
        "protocol": {"dt_ms": .02, "steps_per_loop": 1000, "saved_ms": [502, 520, 2],
            "operator": "unchanged weighted physical_lap D=.08 in float32; original V clip; ionic stages float64 and endpoint float32",
            "monitoring": "GPU cumulative finite/concentration/gate/clip every full step including initial; exp-tail sampled every2ms; CPU scalars only after timed loop",
            "timing_scope": "full physical loop including monitoring and GPU sample clones/stack; no learned h/H, NN or learned closure",
            "cold_scope": "compile wrapper construction, first trace/codegen and first ionic execution; prior eager validation/CUDA initialization separate",
            "pair_projection": "200000 physical steps for two0-2000ms arms; cold compile plus60s IO/scoring reserve; estimate only, no full run launched"},
        "checks": {}, "eligible": False}
    rows = []
    def publish(status):
        report.update(status=status, seconds_total=time.perf_counter() - started)
        save_json(args.output_dir / "report.json", report)
        if rows:
            with (args.output_dir / "compiled_map_checks.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        print("COMPILED_MAP_STAGE", status, report["seconds_total"], flush=True)
    publish("source_checks_running")
    checks = {"reference_completed": reference["status"] == "completed" and all(reference["checks"].values()),
        "case": reference["case"] == [args.batch, args.sample] == ["batch_012.npz", 7],
        "reference_artifact_sha": sha256(artifact["path"]) == artifact["sha256"],
        "reference_inputs_sha": all(sha256(path) == digest for path, digest in reference["inputs"].items()),
        "producer_source_versions": all(item["matched"] for item in producer_sources.values()),
        "graph_sha": sha256(args.graph) == reference["inputs"][str(args.graph)],
        "dictionary_sha": sha256(args.dictionary) == reference["inputs"][str(args.dictionary)],
        "frozen_dcb_sha": sha256(frozen_crn_path) == frozen_crn_path.stem}
    report["checks"]["sources"] = checks
    if not all(checks.values()):
        publish("failed_sources"); return 1
    with np.load(artifact["path"]) as stored:
        initial, times, expected = stored["state_initial"].copy(), stored["times_ms"].copy(), stored["state_dt002"].copy()
    batch = NpzBatch(args.data_dir / args.batch)
    actual500 = batch.fields(args.sample, 250, 251)[0]
    with np.load(raw_path) as stored: rebuilt = stored["state_500"].copy()
    rebuilt[:, [0, 18]] = actual500
    with np.load(args.graph) as stored: coords = stored["coords"].copy()
    initial_checks = {"initial_bytes": hashlib.sha256(initial.tobytes()).hexdigest() == reference["initial_sha256"],
        "independent_raw_actual500": bool(np.array_equal(initial, rebuilt)), "times": bool(np.array_equal(times, np.arange(502, 521, 2))),
        "coords": bool(np.array_equal(coords, batch.array("x_uni")[args.sample])),
        "initial_finite": bool(np.isfinite(initial).all()), "endpoint_dtype": initial.dtype == np.float32}
    batch.close(); report["checks"]["initial"] = initial_checks
    if not all(initial_checks.values()):
        publish("failed_initial"); return 1
    physics = CRNPhysics().to(device)
    q500 = torch.from_numpy(initial).to(device)
    lap = load_physical_graph(args.graph, device)
    coefficient = torch.ones(len(initial), device=device, dtype=torch.float32)
    scale = norm_scales(device)
    expected = torch.from_numpy(expected).to(device)
    spec = importlib.util.spec_from_file_location("frozen_crn_dcb_compile_audit", frozen_crn_path)
    old_module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old_module; spec.loader.exec_module(old_module)
    old_physics = old_module.CRNPhysics().to(device)
    with torch.no_grad():
        voltage = (q500[:, :1] + .02 * torch.sparse.mm(lap, q500[:, :1])).clamp(-100., 50.)
        physical = torch.cat((voltage, q500[:, 1:]), -1)
        ionic, factor = physical.double(), coefficient.double()
        first = old_physics(ionic, factor); second = old_physics(ionic + .01 * first, factor)
        third = old_physics(ionic + .01 * second, factor); fourth = old_physics(ionic + .02 * third, factor)
        old_next = (ionic + (.02 / 6.) * (first + 2. * second + 2. * third + fourth)).float()
        refactor = {"old_none_equals_unit_rhs": torch.equal(old_physics(ionic), first),
            "default_rhs_unchanged": torch.equal(old_physics(ionic), physics(ionic)),
            "ionic_next_values_equal": torch.equal(old_next, physics.ionic_step(physical, .02, coefficient))}
    report["checks"]["refactor"] = refactor
    if not all(refactor.values()):
        publish("failed_refactor"); return 1

    def run_loop(ionic_step, label):
        q, samples, exponent_samples = q500.clone(), [], []
        finite = torch.isfinite(q).all()
        concentration_min = q[:, [16, 17, 18, 19, 20]].amin()
        gate_min, gate_max = q[:, 1:16].amin(), q[:, 1:16].amax()
        clip_nodes = torch.zeros((), dtype=torch.int64, device=device)
        torch.cuda.synchronize(device); tick = time.perf_counter()
        for step in range(1000):
            voltage = q[:, :1]
            preclip = voltage + .02 * torch.sparse.mm(lap, voltage)
            clip_nodes = clip_nodes + (preclip.lt(-100.) | preclip.gt(50.)).sum()
            q = ionic_step(torch.cat((preclip.clamp(-100., 50.), q[:, 1:]), -1), .02, coefficient)
            finite = finite & torch.isfinite(q).all()
            concentration_min = torch.minimum(concentration_min, q[:, [16, 17, 18, 19, 20]].amin())
            gate_min, gate_max = torch.minimum(gate_min, q[:, 1:16].amin()), torch.maximum(gate_max, q[:, 1:16].amax())
            if (step + 1) % 100 == 0:
                samples.append(q.clone())
                exponent_samples.append(physics.domain_statistics(q.double(), coefficient.double()))
                print("COMPILED_MAP_PROGRESS", label, 500 + (step + 1) * .02, flush=True)
        samples = torch.stack(samples)
        torch.cuda.synchronize(device); elapsed = time.perf_counter() - tick
        statistics = {"loop_seconds": elapsed, "seconds_per_step": elapsed / 1000., "full_endpoints_checked": 1001,
            "all_full_endpoints_finite": bool(finite), "minimum_concentration": float(concentration_min),
            "gate_min_max": [float(gate_min), float(gate_max)], "clip_node_steps": int(clip_nodes),
            "clip_node_step_fraction": int(clip_nodes) / (1000 * len(initial)),
            "domain_samples": [{"time_ms": float(times[index]), **{key: float(value) for key, value in sample.items()}}
                               for index, sample in enumerate(exponent_samples)]}
        statistics["domain_passed"] = bool(finite and concentration_min > CONCENTRATION_FLOOR and gate_min >= -1e-5 and gate_max <= 1. + 1e-5)
        return samples, statistics

    with torch.no_grad():
        eager, eager_stats = run_loop(physics.ionic_step, "eager")
        report["eager"] = eager_stats; publish("eager_completed")
        if not eager_stats["domain_passed"]:
            publish("failed_eager_domain"); return 1
        torch.cuda.synchronize(device); tick = time.perf_counter()
        compiled_step = torch.compile(physics.ionic_step, fullgraph=True, dynamic=False)
        cold_output = compiled_step(physical, .02, coefficient)
        torch.cuda.synchronize(device)
        cold_seconds = time.perf_counter() - tick
        report["cold_compile_seconds"] = cold_seconds; report["cold_output_finite"] = bool(torch.isfinite(cold_output).all())
        publish("cold_compile_completed")
        compiled, compiled_stats = run_loop(compiled_step, "compiled")
    report["compiled"] = compiled_stats
    def compare(label, actual, wanted):
        difference = (actual.double() - wanted.double()) / scale
        rms = difference.square().mean((0, 1)).sqrt(); maximum = difference.abs().amax((0, 1))
        for index in range(21):
            rows.append({"comparison": label, "component_index": index, "nodes": len(initial), "frames": 10,
                "first_frame_ms": 502, "last_frame_ms": 520, "normalization_scale": float(scale[index]),
                "rmse_normalized": float(rms[index]), "max_abs_normalized": float(maximum[index]),
                "rmse_upper": 1e-4, "maximum_upper": .001, "passed": bool(rms[index] <= 1e-4 and maximum[index] <= .001)})
        return bool(torch.isfinite(difference).all() and (rms <= 1e-4).all() and (maximum <= .001).all())
    numerical = {"eager_vs_numba": compare("eager_vs_numba", eager, expected),
        "compiled_vs_numba": compare("compiled_vs_numba", compiled, expected),
        "compiled_vs_eager": compare("compiled_vs_eager", compiled, eager), "compiled_domain": compiled_stats["domain_passed"],
        "cold_output_finite": report["cold_output_finite"]}
    report["checks"]["numerical"] = numerical
    output = args.output_dir / "compiled_map20ms.npz"
    np.savez(output, times_ms=times, eager=eager.cpu().numpy(), compiled=compiled.cpu().numpy())
    report["artifact"] = {"path": str(output), "sha256": sha256(output), "field_units": "full21 physical CRN state"}
    unchanged = {"reference_report": sha256(reference_path) == reference_hash, "reference_artifact": sha256(artifact["path"]) == artifact["sha256"],
        "inputs": all(sha256(path) == digest for path, digest in reference["inputs"].items()),
        "sources": all(sha256(path) == digest for path, digest in report["source_sha256"].items()),
        "producer_versions": all(sha256(item["resolved_path"]) == item["sha256"] for item in producer_sources.values())}
    report["checks"]["unchanged"] = unchanged
    projected = cold_seconds + 200000 * compiled_stats["seconds_per_step"] + 60.
    passed = all(numerical.values()) and all(unchanged.values())
    report.update(projected_pair_seconds=projected, pair_physical_steps=200000, io_scoring_reserve_seconds=60.,
        eligible=bool(passed and projected < 900.), numerical_passed=passed,
        speedup_full_loop=eager_stats["loop_seconds"] / compiled_stats["loop_seconds"], timed_runs_per_backend=1,
        eligibility_scope="pure physical map baseline only; excludes learned h/H/NN/closure and is not hybrid or student speed; long pair not launched")
    publish("completed" if passed else "failed_numerical_or_source")
    return 0 if passed else 1


def compiled_physical_phase(q, start_ms, end_ms, label, *, lap, ionic_step, coefficient, physics, report, state_capture=None):
    import torch
    from models.physics.crn_physics import CONCENTRATION_FLOOR

    device = q.device
    steps = round((end_ms - start_ms) / .02)
    fields = [q[:, [0, 18]].clone()] if start_ms == 0 else []
    snapshots = {500: q.detach().cpu()} if start_ms == 500 else {}
    finite = torch.isfinite(q).all(); minimum = q[:, [16, 17, 18, 19, 20]].amin()
    gate_min, gate_max = q[:, 1:16].amin(), q[:, 1:16].amax()
    clips = torch.zeros((), dtype=torch.int64, device=device)
    exponent_samples = []
    if state_capture is not None:
        state_capture["sampled_state"] = [q.index_select(0, state_capture["nodes"]).clone()]
        state_capture["times_ms"] = [start_ms]
        state_capture["full_state"] = {start_ms: q.clone()} if start_ms in state_capture["full_times_ms"] else {}
    torch.cuda.synchronize(device); phase_started = time.perf_counter()
    for step in range(steps):
        voltage = q[:, :1]; preclip = voltage + .02 * torch.sparse.mm(lap, voltage)
        clips = clips + (preclip.lt(-100.) | preclip.gt(50.)).sum()
        q = ionic_step(torch.cat((preclip.clamp(-100., 50.), q[:, 1:]), -1), .02, coefficient)
        finite = finite & torch.isfinite(q).all()
        minimum = torch.minimum(minimum, q[:, [16, 17, 18, 19, 20]].amin())
        gate_min, gate_max = torch.minimum(gate_min, q[:, 1:16].amin()), torch.maximum(gate_max, q[:, 1:16].amax())
        if (step + 1) % 100 == 0:
            fields.append(q[:, [0, 18]].clone())
            exponent_samples.append(physics.domain_statistics(q.double(), coefficient.double()))
            if state_capture is not None:
                sample_time = start_ms + (step + 1) * .02
                state_capture["sampled_state"].append(q.index_select(0, state_capture["nodes"]).clone())
                state_capture["times_ms"].append(sample_time)
                if sample_time in state_capture["full_times_ms"]:
                    state_capture["full_state"][sample_time] = q.clone()
        if (step + 1) % 5000 == 0:
            torch.cuda.synchronize(device)
            print("COMPILED_PAIR_PROGRESS", label, start_ms + (step + 1) * .02, time.perf_counter() - phase_started, flush=True)
            if not bool(finite and minimum > CONCENTRATION_FLOOR and gate_min >= -1e-5 and gate_max <= 1. + 1e-5):
                report["phase_failure"] = {"label": label, "detected_at_ms": start_ms + (step + 1) * .02,
                    "all_endpoints_finite": bool(finite), "minimum_concentration": float(minimum),
                    "gate_min_max": [float(gate_min), float(gate_max)], "clip_node_steps": int(clips)}
                return None
        absolute = start_ms + (step + 1) * .02
        if absolute in (500., 1000., 1500., 2000.): snapshots[int(absolute)] = q.detach().cpu()
    fields = torch.stack(fields); torch.cuda.synchronize(device)
    stats = {"seconds_full_loop": time.perf_counter() - phase_started, "full_endpoints_checked": steps + 1,
        "all_endpoints_finite": bool(finite), "minimum_concentration": float(minimum), "gate_min_max": [float(gate_min), float(gate_max)],
        "clip_node_steps": int(clips), "clip_node_step_fraction": int(clips) / (steps * len(q)),
        "maximum_sampled_exp_tail_fraction": max(float(item["exponent_above_60_fraction"]) for item in exponent_samples),
        "maximum_sampled_exponent": max(float(item["maximum_exponent"]) for item in exponent_samples)}
    stats["domain_passed"] = bool(finite and minimum > CONCENTRATION_FLOOR and gate_min >= -1e-5 and gate_max <= 1. + 1e-5)
    return q, fields, snapshots, stats


def replay_past_q500(observed_phys, dictionary, lap, physics, ionic_step, *, initial_visible="raw0", state_capture=None):
    import numpy as np
    import torch
    from scipy.spatial import cKDTree
    from models.physics.crn_physics import CONCENTRATION_FLOOR

    visible_scale = np.array([150., .0012])
    distances, nearest = cKDTree(dictionary["observed_keys"] / visible_scale).query(observed_phys[0] / visible_scale)
    raw0 = np.array(dictionary["full_state"][nearest], dtype=np.float32, copy=True)
    initial = raw0.copy()
    if initial_visible == "point0":
        initial[:, [0, 18]] = observed_phys[0]
    hidden = [index for index in range(21) if index not in (0, 18)]
    quality = {"initial_visible": initial_visible, "observed_ms": [0, 500], "query_hidden_read": False,
        "query_future_read": False, "dictionary_keys": len(dictionary["observed_keys"]),
        "maximum_key_distance": float(distances.max()), "checks": {
            "exact_key_match": bool(np.all(distances == 0.)),
            "raw_rounds_to_observed0": bool(np.array_equal(raw0[:, [0, 18]].astype(np.float16).astype(np.float32), observed_phys[0])),
            "initial_hidden19_matches_raw0": bool(np.array_equal(initial[:, hidden], raw0[:, hidden]))}}
    with torch.no_grad():
        observed = torch.from_numpy(observed_phys).to(lap.device)
        scale = torch.tensor(visible_scale, dtype=torch.float64, device=lap.device)
        coefficient = torch.ones(len(initial), dtype=torch.float32, device=lap.device)
        result = compiled_physical_phase(torch.from_numpy(initial).to(lap.device), 0, 500, initial_visible + "_past",
            lap=lap, ionic_step=ionic_step, coefficient=coefficient, physics=physics, report=quality, state_capture=state_capture)
        if result is None:
            quality.update(passed=False)
            return None, None, None, quality
        before, fields, _, stats = result
        error = (fields.double() - observed.double()) / scale
        window, frame500 = error.square().mean((0, 1)).sqrt(), error[-1].square().mean(0).sqrt()
        state = before.clone()
        state[:, [0, 18]] = observed[-1]
        quality.update(past={**stats, "frames": len(fields), "window0_500_nrmse_V_Ca": window.cpu().tolist(),
            "frame500_nrmse_V_Ca": frame500.cpu().tolist(), "strict_upper_nrmse": .01},
            reset500={"visible_jump_nrmse_V_Ca": frame500.cpu().tolist(),
                "maximum_visible_jump_normalized_V_Ca": error[-1].abs().amax(0).cpu().tolist(),
                "minimum_concentration": float(state[:, [16, 17, 18, 19, 20]].amin())})
        quality["checks"].update(domain=stats["domain_passed"], past_both_below1pct=bool((window < .01).all()),
            frame500_both_below1pct=bool((frame500 < .01).all()),
            hidden19_preserved_at500=bool(torch.equal(before[:, hidden], state[:, hidden])),
            actual500_visible=bool(torch.equal(state[:, [0, 18]], observed[-1])),
            reset_state_domain=bool(torch.isfinite(state).all() and (state[:, [16, 17, 18, 19, 20]] > CONCENTRATION_FLOOR).all()
                and (state[:, 1:16] >= -1e-5).all() and (state[:, 1:16] <= 1. + 1e-5).all()))
        quality["passed"] = all(quality["checks"].values())
    return before, state, fields, quality


def past_initialization_only(args):
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(args.torch_cache_dir or args.output_dir / "torch-cache")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    import numpy as np
    import torch
    from configs.data_loader import NpzBatch, save_json, sha256
    from models.physics.crn_physics import CRNPhysics
    from models.physics.finetune_physics import load_physical_graph

    started = time.perf_counter()
    torch.set_num_threads(4); torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    batch_path = args.data_dir / args.batch
    batch = NpzBatch(batch_path)
    observed = batch.fields(args.sample, 0, 251)
    with np.load(args.dictionary) as stored:
        dictionary = {key: stored[key].copy() for key in ("observed_keys", "full_state")}
    with np.load(args.graph) as stored:
        coordinates = stored["coords"].copy()
    index = sorted(args.data_dir.glob("batch_*.npz")).index(batch_path)
    sources = [Path(__file__).resolve()] + [Path(__file__).resolve().parents[2] / name for name in
        ("models/physics/crn_physics.py", "models/physics/finetune_physics.py", "configs/data_loader.py")]
    report = {"status": "initializing", "job_id": os.environ["SLURM_JOB_ID"], "case": [args.batch, args.sample],
        "split": "train" if index < 20 else "val" if index < 22 else "test",
        "observed_ms": [0, 500], "query_full_init_read": False, "query_future_truth_read": False,
        "dictionary_sha256": sha256(args.dictionary), "graph_sha256": sha256(args.graph),
        "source_sha256": {str(path): sha256(path) for path in sources},
        "checks": {"coordinates": bool(np.array_equal(coordinates, batch.array("x_uni")[args.sample]))},
        "protocol": {"operator": "fixed dt.02 F32 diffusion/clip then CRN ionic RK4; no observation forcing between0 and500",
            "reset500": "actual500 V/Ca only; retain all19 evolved hidden states",
            "normalization_mV_mM": [150., .0012], "normalization_checkpoint_used": False,
            "future_model_or_NN_updates": 0, "loop_timing_includes_first_compile": True,
            "scope": "past compatibility and software interface, not hidden-state truth or future accuracy"},
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(),
            "torch_cache_dir": os.environ["TORCHINDUCTOR_CACHE_DIR"]}}
    physics = CRNPhysics().to(device)
    lap = load_physical_graph(args.graph, device)
    ionic_step = torch.compile(physics.ionic_step, fullgraph=True, dynamic=False)
    nodes_file = getattr(args, "past_state_nodes_file", None)
    state_capture = None
    if nodes_file is not None:
        with np.load(nodes_file) as stored:
            nodes = stored["nodes"].copy()
        state_capture = {"nodes": torch.from_numpy(nodes).to(device), "full_times_ms": (0, 2, 100, 102, 300, 302, 498, 500)}
    before, state, fields, quality = replay_past_q500(observed, dictionary, lap, physics, ionic_step,
        initial_visible=args.initial_visible, state_capture=state_capture)
    report["initialization"] = quality
    report["checks"]["past_initialization"] = quality["passed"]
    if before is not None:
        if state_capture is None:
            artifact = args.output_dir / "past_state500.npz"
            np.savez(artifact, field=fields.cpu().numpy(), times_ms=np.arange(0, 501, 2),
                state500_before_visible_reset=before.cpu().numpy(), state500=state.cpu().numpy())
        else:
            artifact = args.output_dir / "past_state_samples.npz"
            sampled = torch.stack(state_capture["sampled_state"]).cpu().numpy()
            anchor_times = state_capture["full_times_ms"]
            full_state = torch.stack([state_capture["full_state"][time] for time in anchor_times]).cpu().numpy()
            np.savez(artifact, sampled_state=sampled, times_ms=np.asarray(state_capture["times_ms"], dtype=np.int64),
                nodes=nodes, node_coords=coordinates[nodes], full_state_times_ms=np.asarray(anchor_times, dtype=np.int64),
                full_state=full_state, state500_after_visible_reset=state.cpu().numpy())
            report["state_capture"] = {"nodes_file": str(nodes_file), "nodes_sha256": sha256(nodes_file),
                "sampled_state_shape": list(sampled.shape), "full_state_shape": list(full_state.shape),
                "full_state_times_ms": list(anchor_times), "state_units": "V=mV; gates=dimensionless; concentrations=mM",
                "full_state_and_samples_before_visible_reset": True, "reset500_stored_separately": True,
                "full_observed_V_Ca_trajectory_saved": False}
        report["artifact"] = {"path": str(artifact), "sha256": sha256(artifact)}
    batch.close()
    report.update(status="completed" if all(report["checks"].values()) else "failed_past_initialization",
        seconds_total=time.perf_counter() - started)
    save_json(args.output_dir / "report.json", report)
    print("PAST_INITIALIZATION_RESULT", json.dumps(report), flush=True)
    return 0 if report["status"] == "completed" else 1


def compiled_initialization_pair(args):
    preflight_path = args.preflight_dir / "report.json"
    preflight = json.loads(preflight_path.read_text())
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = preflight["environment"]["torch_cache_dir"]
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    project = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project / "NeuralODE"))
    import numpy as np
    import torch
    from scipy.spatial import cKDTree
    from torch._dynamo.utils import counters
    from configs.data_loader import NpzBatch, Scaler, save_json, sha256
    from models.physics.crn_physics import CRNPhysics
    from models.common.long_horizon import WINDOWS, window_metrics, aggregate
    from finetune_physics import load_physical_graph

    started = time.perf_counter()
    torch.set_num_threads(4); torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    reference_path = args.map_reference / "report.json"
    reference = json.loads(reference_path.read_text())
    preflight_hash, reference_hash = sha256(preflight_path), sha256(reference_path)
    raw_path = next(Path(name) for name in reference["inputs"] if Path(name).name == "replay_state500.npz")
    old_report_path = raw_path.parent / "report.json"
    old_report = json.loads(old_report_path.read_text())
    old_artifact = old_report["artifact"]
    versions = project / "archive/方法研究/无标签物理约束/源码版本"
    def resolve_sources(records):
        resolved = {}
        for name, digest in records.items():
            original = Path(name)
            path = original if original.exists() and sha256(original) == digest else versions / (digest + original.suffix)
            resolved[name] = {"path": str(path), "sha256": digest, "matched": path.exists() and sha256(path) == digest}
        return resolved
    admitted_sources = resolve_sources(preflight["source_sha256"])
    reference_sources = resolve_sources(reference["source_sha256"])
    source_paths = [Path(__file__).resolve()] + [(Path(__file__).resolve().parents[2] / name) for name in
        ("models/physics/crn_physics.py", "models/physics/finetune_physics.py", "configs/data_loader.py", "models/common/long_horizon.py", "configs/metrics.py", "configs/default_config.py")]
    case = [args.batch, args.sample]
    report = {"status": "sources_running", "job_id": os.environ["SLURM_JOB_ID"], "case": case, "split": "train",
        "math_contract": "fixed_compiled_dt002_physical_map_raw0_vs_point0_same500_reset",
        "A16_continuous_resolution_failed_retained": True, "not_historical_source": True, "not_accuracy_certification": True,
        "observed_ms": [0, 500], "query_full_init_read": False, "query_future_truth_read_before_both_freezes": False,
        "source_sha256": {str(path): sha256(path) for path in source_paths}, "admitted_source_versions": admitted_sources,
        "reference_source_versions": reference_sources,
        "preflight": {"path": str(preflight_path), "sha256": preflight_hash, "imported_cold_compile_seconds": preflight["cold_compile_seconds"]},
        "reference_report": {"path": str(reference_path), "sha256": reference_hash},
        "old_B": {"report_path": str(old_report_path), "report_sha256": sha256(old_report_path), "artifact": old_artifact,
            "role": "external historical trajectory comparison only; never reused as this run's point0 arm"},
        "protocol": {"dt_ms": .02, "arm_order": ["raw0", "point0"], "only_changed": "initial visible V/Ca raw training template versus FP16 representative; same19",
            "matching": "one shared nearest-key lookup from actual0ms, fixed train-only52 dictionary",
            "past_gate": "each arm all251 observed frames and frame500 both NRMSE<.01, fixed150mV/.0012mM",
            "reset500": "same actual500 V/Ca, retain each arm's19 evolved physical hidden states",
            "future": "750 autonomous frames502:2:2000, no future correction; both predictions frozen before future GT scoring",
            "monitoring": "GPU cumulative full-step endpoints including initial; exp-tail every2ms; scalar sync only progress100ms/phase ends",
            "learned_h_H_or_NN_in_loop": False, "scope": "physical teacher baseline; no Pure updates or hybrid/student speed claim",
            "development_exposure": "train012/s07 previously selected/audited from train future metadata/scores",
            "budget_seconds": 900}, "checks": {}, "arms": {}}
    def publish(status):
        report.update(status=status, actual_wall_seconds=time.perf_counter() - started)
        save_json(args.output_dir / "report.json", report)
        print("COMPILED_PAIR_STAGE", status, report["actual_wall_seconds"], flush=True)
    checks = {"preflight_completed": preflight["status"] == "completed" and preflight["eligible"] and preflight["numerical_passed"],
        "preflight_checks": all(all(group.values()) for group in preflight["checks"].values()),
        "registered_preflight_sha": preflight_hash == "cf9cd3985e482cf42c512f61aeb95d97761fed8443a1e4894d7d6ac2a7c6c8ba",
        "case": case == preflight["case"] == reference["case"] == old_report["case"] == ["batch_012.npz", 7],
        "reference_completed": reference["status"] == "completed" and all(reference["checks"].values()),
        "same_reference_report": reference_hash == preflight["reference_report"]["sha256"],
        "admitted_sources": all(item["matched"] for item in admitted_sources.values()),
        "reference_sources": all(item["matched"] for item in reference_sources.values()),
        "reference_inputs": all(sha256(path) == digest for path, digest in reference["inputs"].items()),
        "reference_artifacts": all(sha256(item["path"]) == item["sha256"] for item in reference["artifacts"].values()),
        "reference_stage_reports": all(sha256(item["path"]) == item["sha256"] for item in reference["stage_reports"].values()),
        "graph": sha256(args.graph) == reference["inputs"][str(args.graph)] == old_report["graph_sha256"],
        "dictionary": sha256(args.dictionary) == reference["inputs"][str(args.dictionary)] == old_report["dictionary_sha256"],
        "old_B_report": sha256(old_report_path) == reference["inputs"][str(old_report_path)] and old_report["status"] == "completed" and old_report["arguments"]["past_mode"] == "replay",
        "old_B_artifact": sha256(old_artifact["path"]) == old_artifact["sha256"],
        "same_CRN_implementation": sha256((Path(__file__).resolve().parents[2] / "models/physics/crn_physics.py")) == "68976e3ea1b39295d265106128ac268d928b99fd723e10c2a3b74ee761d12473"}
    report["checks"]["sources"] = checks; publish("sources_checked")
    if not all(checks.values()):
        publish("failed_sources"); return 1
    batch = NpzBatch(args.data_dir / args.batch)
    observed = batch.fields(args.sample, 0, 251)
    with np.load(args.dictionary) as stored: keys, full = stored["observed_keys"].copy(), stored["full_state"].copy()
    visible_scale = np.array([150., .0012])
    distances, nearest = cKDTree(keys / visible_scale).query(observed[0] / visible_scale)
    raw0 = np.array(full[nearest], dtype=np.float32, copy=True)
    point0 = raw0.copy(); point0[:, [0, 18]] = observed[0]
    hidden = [index for index in range(21) if index not in (0, 18)]
    with np.load(args.graph) as stored: coords = stored["coords"].copy()
    initial_checks = {"train_split": args.data_dir.joinpath(args.batch) in sorted(args.data_dir.glob("batch_*.npz"))[:20],
        "keys52": len(keys) == 52 and len(np.unique(keys, axis=0)) == 52, "exact_key_match": bool(np.all(distances == 0.)),
        "raw_rounds_to_observed0": bool(np.array_equal(raw0[:, [0, 18]].astype(np.float16).astype(np.float32), observed[0])),
        "same19": bool(np.array_equal(raw0[:, hidden], point0[:, hidden])),
        "coords": bool(np.array_equal(coords, batch.array("x_uni")[args.sample])),
        "normalization": old_report["normalization"] == Scaler().state_dict()}
    report["checks"]["initialization"] = initial_checks
    report["initialization"] = {"dictionary_keys": len(keys), "max_key_distance": float(distances.max()), "query_hidden_read": False}
    if not all(initial_checks.values()):
        batch.close(); publish("failed_initialization"); return 1
    physics = CRNPhysics().to(device); lap = load_physical_graph(args.graph, device)
    coefficient = torch.ones(len(raw0), dtype=torch.float32, device=device)
    observed_gpu = torch.from_numpy(observed).to(device)
    scale_gpu = torch.tensor(visible_scale, dtype=torch.float64, device=device)
    cache_before = dict(counters["inductor"])
    with torch.no_grad():
        warm_q = torch.from_numpy(raw0).to(device)
        warm_v = (warm_q[:, :1] + .02 * torch.sparse.mm(lap, warm_q[:, :1])).clamp(-100., 50.)
        physical = torch.cat((warm_v, warm_q[:, 1:]), -1)
        torch.cuda.synchronize(device); tick = time.perf_counter()
        ionic_step = torch.compile(physics.ionic_step, fullgraph=True, dynamic=False)
        first_output = ionic_step(physical, .02, coefficient)
        torch.cuda.synchronize(device); first_seconds = time.perf_counter() - tick
    cache_after = dict(counters["inductor"])
    cache_delta = {key: int(cache_after.get(key, 0) - cache_before.get(key, 0)) for key in set(cache_before) | set(cache_after)}
    report["cache"] = {"path": os.environ["TORCHINDUCTOR_CACHE_DIR"], "first_call_seconds": first_seconds,
        "inductor_counter_delta": cache_delta, "fxgraph_hit_observed": cache_delta.get("fxgraph_cache_hit", 0) > 0,
        "interpretation": "positive counter proves FX graph cache hit only; directory/latency do not establish all cache-layer reuse"}
    if not bool(torch.isfinite(first_output).all()):
        batch.close(); publish("failed_first_compiled_call"); return 1

    def run_phase(q, start_ms, end_ms, label):
        return compiled_physical_phase(q, start_ms, end_ms, label, lap=lap, ionic_step=ionic_step,
            coefficient=coefficient, physics=physics, report=report)

    states500, past_files = {}, {}
    with torch.no_grad():
        for arm, initial in (("raw0", raw0), ("point0", point0)):
            result = run_phase(torch.from_numpy(initial.copy()).to(device), 0, 500, arm + "_past")
            if result is None:
                batch.close(); publish("failed_past_domain"); return 1
            q, fields, snapshots, stats = result
            error = (fields.double() - observed_gpu.double()) / scale_gpu
            window, frame500 = error.square().mean((0, 1)).sqrt(), error[-1].square().mean(0).sqrt()
            passed = stats["domain_passed"] and bool((window < .01).all() and (frame500 < .01).all())
            path = args.output_dir / (arm + "_past.npz")
            io_started = time.perf_counter()
            np.savez(path, field=fields.cpu().numpy(), times_ms=np.arange(0, 501, 2), state500_before_visible_reset=q.cpu().numpy())
            past_files[arm] = {"path": str(path), "sha256": sha256(path), "seconds_transfer_write_hash": time.perf_counter() - io_started}
            report["arms"][arm] = {"past": {**stats, "frames": 251, "window0_500_nrmse_V_Ca": window.cpu().tolist(),
                "frame500_nrmse_V_Ca": frame500.cpu().tolist(), "passed": passed, "artifact": past_files[arm]}}
            states500[arm] = q.detach().clone()
            publish(arm + "_past_frozen")
            if not passed:
                batch.close(); publish("failed_past_observation_gate"); return 1
        prediction_files = {}
        for arm in ("raw0", "point0"):
            q = states500[arm].clone(); q[:, [0, 18]] = observed_gpu[-1]
            result = run_phase(q, 500, 2000, arm + "_future")
            if result is None:
                batch.close(); publish("failed_future_domain"); return 1
            q, fields, snapshots, stats = result
            if not stats["domain_passed"]:
                batch.close(); publish("failed_future_domain"); return 1
            path = args.output_dir / (arm + "_teacher.npz")
            io_started = time.perf_counter()
            np.savez(path, field=fields.cpu().numpy(), times_ms=np.arange(502, 2001, 2),
                state_times_ms=np.array([500, 1000, 1500, 2000]), state=np.stack([snapshots[t].numpy() for t in (500, 1000, 1500, 2000)]))
            prediction_files[arm] = {"path": str(path), "sha256": sha256(path), "seconds_transfer_write_hash": time.perf_counter() - io_started}
            report["arms"][arm]["future"] = {**stats, "frames": 750, "artifact": prediction_files[arm]}
            publish(arm + "_future_frozen")
    report["both_predictions_frozen_before_future_truth"] = True
    report["predictions"] = prediction_files
    publish("both_predictions_frozen")
    scoring_started = time.perf_counter()
    truth = batch.fields(args.sample, 251, 1001); batch.close()
    report["future_truth_read_after_both_freezes"] = True
    scaler = Scaler.from_state_dict(old_report["normalization"])
    target, anchor = scaler.encode(truth), scaler.encode(observed[-1])
    metric_rows = []
    teacher_gates = {}
    for arm in ("raw0", "point0"):
        with np.load(prediction_files[arm]["path"]) as stored:
            field = stored["field"]
        prediction = scaler.encode(field)
        item = {"batch": args.batch, "sample": args.sample,
            "windows": {f"{lo}-{hi}": window_metrics(anchor, target, prediction, scaler, lo, hi) for lo, hi in WINDOWS}}
        summary = aggregate([item]); report["arms"][arm]["evaluation"] = {"per_case": [item], "summary": summary}
        near, late = summary["500-1000"], summary["1000-2000"]
        f1 = late["activation"]["f1"]
        checks = {"near_both_below1pct": near["v_nrmse"] < .01 and near["ca_nrmse"] < .01,
            "late_both_below1pct": late["v_nrmse"] < .01 and late["ca_nrmse"] < .01,
            "late_true_event_coverage": late["activation"]["true_events"] > 0,
            "late_f1_at_least95pct": f1 is not None and f1 >= .95}
        teacher_gates[arm] = {"checks": checks, "passed": all(checks.values()), "no_event_f1_is_success": False}
        for lo, hi in WINDOWS:
            row = summary[f"{lo}-{hi}"]
            metric_rows.append({"arm": arm, "batch": args.batch, "sample": args.sample, "split": "train", "cases": 1, "nodes": len(raw0),
                "window_ms": f"{lo}-{hi}", "first_frame_ms": lo + 2, "last_frame_ms": hi, "frames": (hi-lo)//2,
                "v_denominator_mv": 150., "ca_denominator_nm": 1200., "v_nrmse_pct": 100*row["v_nrmse"], "ca_nrmse_pct": 100*row["ca_nrmse"],
                "front_v_nrmse_pct": 100*row["front_v_nrmse"], "front_ca_nrmse_pct": 100*row["front_ca_nrmse"],
                **{"activation_" + key: row["activation"][key] for key in ("true_events", "predicted_events", "matched_events", "missed_events", "false_events", "f1")},
                **{key: row[key] for key in ("first_miss_rate", "false_activation_rate", "first_time_mae_ms")}})
    with (args.output_dir / "teacher_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0])); writer.writeheader(); writer.writerows(metric_rows)
    with np.load(prediction_files["point0"]["path"]) as stored: center_field, center_times = stored["field"], stored["times_ms"]
    with np.load(old_artifact["path"]) as stored: old_field, old_times = stored["field"], stored["times_ms"]
    difference = (center_field.astype(np.float64) - old_field) / visible_scale
    per_frame_rms = np.sqrt(np.mean(difference**2, axis=1)); per_frame_max = np.max(np.abs(difference), axis=1)
    external_rows = [{"time_ms": int(center_times[index]), "nodes": len(raw0), "v_rms_normalized": float(per_frame_rms[index, 0]),
        "ca_rms_normalized": float(per_frame_rms[index, 1]), "v_max_normalized": float(per_frame_max[index, 0]),
        "ca_max_normalized": float(per_frame_max[index, 1]), "v_denominator_mv": 150., "ca_denominator_mm": .0012} for index in range(len(center_times))]
    with (args.output_dir / "center_vs_oldB_frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(external_rows[0])); writer.writeheader(); writer.writerows(external_rows)
    report["old_B"]["comparison"] = {"same_times": bool(np.array_equal(center_times, old_times)),
        "full_window_rms_normalized_V_Ca": np.sqrt(np.mean(difference**2, axis=(0,1))).tolist(),
        "full_window_max_normalized_V_Ca": np.max(np.abs(difference), axis=(0,1)).tolist(), "is_this_run_center": False}
    report["teacher_quality_gate"] = teacher_gates
    report["seconds_scoring_and_external_comparison"] = time.perf_counter() - scoring_started
    report["seconds_all_physical_loops"] = sum(report["arms"][arm][phase]["seconds_full_loop"] for arm in ("raw0", "point0") for phase in ("past", "future"))
    report["seconds_all_transfer_write_hash"] = sum(item["seconds_transfer_write_hash"] for item in [*past_files.values(), *prediction_files.values()])
    final_checks = {"preflight_unchanged": sha256(preflight_path) == preflight_hash, "reference_unchanged": sha256(reference_path) == reference_hash,
        "input_evidence_unchanged": all(sha256(path) == digest for path, digest in reference["inputs"].items()),
        "old_B_unchanged": sha256(old_report_path) == report["old_B"]["report_sha256"] and sha256(old_artifact["path"]) == old_artifact["sha256"],
        "generated_artifacts_unchanged": all(sha256(item["path"]) == item["sha256"] for item in [*past_files.values(), *prediction_files.values()]),
        "sources_unchanged": all(sha256(path) == digest for path, digest in report["source_sha256"].items()),
        "admitted_source_versions_unchanged": all(sha256(item["path"]) == item["sha256"] for item in [*admitted_sources.values(), *reference_sources.values()]),
        "ten_metric_rows": len(metric_rows) == 10, "old_B_time_axis": bool(np.array_equal(center_times, old_times)),
        "external_comparison_finite": bool(np.isfinite(difference).all())}
    report["checks"]["final"] = final_checks
    report["execution_and_quality_are_separate"] = True
    publish("completed" if all(final_checks.values()) else "failed_integrity")
    return 0 if report["status"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--sample", type=int, required=True)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--normalization-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--past-mode", choices=("observed", "replay"), default="observed")
    parser.add_argument("--observer-run", type=Path)
    parser.add_argument("--reference-preflight", action="store_true")
    parser.add_argument("--reference-end-ms", type=int, default=10)
    parser.add_argument("--reference-step-ms", type=float, default=.02)
    parser.add_argument("--reference-predictions", type=Path, nargs="+")
    parser.add_argument("--compiled-map-preflight", action="store_true")
    parser.add_argument("--map-reference", type=Path)
    parser.add_argument("--compiled-initialization-pair", action="store_true")
    parser.add_argument("--preflight-dir", type=Path)
    parser.add_argument("--initialize-past-only", action="store_true")
    parser.add_argument("--initial-visible", choices=("raw0", "point0"), default="raw0")
    parser.add_argument("--torch-cache-dir", type=Path)
    parser.add_argument("--past-state-nodes-file", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        print("Submit through Slurm on server254", flush=True)
        return 1
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.initialize_past_only:
        return past_initialization_only(args)
    if args.compiled_map_preflight:
        return compiled_map_preflight(args)
    if args.compiled_initialization_pair:
        return compiled_initialization_pair(args)
    os.environ["NUMBA_NUM_THREADS"] = "32"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output_dir / "numba-cache"))
    project = Path(__file__).resolve().parents[3]
    source = project / "code/DATASET/total_generator_normalize_v10.py"
    spec = importlib.util.spec_from_file_location("q500_reference_generator", source)
    generator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generator
    spec.loader.exec_module(generator)
    import numpy as np
    import torch
    from numba import njit, prange
    from numba.typed import List
    from scipy.spatial import cKDTree
    sys.path.insert(0, str(project / "NeuralODE"))
    from configs.data_loader import NpzBatch, Scaler, save_json, sha256
    from configs.default_config import ACTIVATION_MV, DT_MS, EVENT_TOLERANCE_MS
    from models.physics.crn_physics import CRNPhysics, norm_scales
    from models.common.long_horizon import WINDOWS, aggregate, window_metrics
    from finetune_physics import observed_companion_initial
    torch.set_num_threads(4)
    with np.load(args.graph) as stored:
        neighbors = List([np.asarray(row, dtype=np.int64) for row in stored["neighbors"]])
        coordinates = stored["coords"].copy()
    batch_path = args.data_dir / args.batch
    batch_index = sorted(args.data_dir.glob("batch_*.npz")).index(batch_path)
    split = "train" if batch_index < 20 else "val" if batch_index < 22 else "test"
    batch = NpzBatch(batch_path)
    if args.reference_preflight:
        return reference_preflight(args, batch, generator, neighbors, coordinates)
    saved = torch.load(args.normalization_checkpoint, map_location="cpu", weights_only=False)
    scaler = Scaler.from_state_dict(saved["normalization"])
    with np.load(args.dictionary) as stored:
        dictionary = {key: stored[key].copy() for key in ("observed_keys", "full_state")}
    observed = batch.fields(args.sample, 0, 251)
    visible_scale = np.array([150., .0012])
    distances, nearest = cKDTree(dictionary["observed_keys"] / visible_scale).query(observed[0] / visible_scale)
    state = np.array(dictionary["full_state"][nearest], dtype=np.float32, copy=True)
    state[:, [0, 18]] = observed[0]
    model = generator.Courtemanche1998()
    nodes = torch.linspace(0, len(state) - 1, 128).long()
    selected = nodes.numpy()
    applicable = {"graph_coordinates_match": bool(np.array_equal(coordinates, batch.array("x_uni")[args.sample])),
                  "all_initial_keys_within_1e_minus5": bool(np.max(distances) <= 1e-5)}
    source_paths = [Path(__file__).resolve(), source] + [(Path(__file__).resolve().parents[2] / name) for name in
        ("models/physics/finetune_physics.py", "models/physics/crn_physics.py", "models/common/long_horizon.py", "models/common/trainer.py",
         "models/Pure_ODE/pure_ode.py", "models/common/integrators.py", "configs/data_loader.py", "configs/metrics.py", "configs/default_config.py")]
    report = {"status": "observed_interval_state_estimation", "job_id": os.environ["SLURM_JOB_ID"],
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "source_sha256": {str(path): sha256(path) for path in source_paths},
        "dictionary_sha256": sha256(args.dictionary), "graph_sha256": sha256(args.graph),
        "normalization_checkpoint_sha256": sha256(args.normalization_checkpoint), "normalization": scaler.state_dict(),
        "case": [args.batch, args.sample], "split": split, "nodes": len(state), "dictionary_keys": len(dictionary["full_state"]),
        "initial_key_max_normalized_distance": float(np.max(distances)), "applicability_checks": applicable,
        "selection_boundary": "Caller fixes case before generation; entry does not select cases. Activity-based selection from prior train future metadata is development exposure; exact selection source belongs to caller registration.",
        "protocol": {"observations_for_prediction_ms": [0, 500], "query_full_init_read": False, "past_mode": args.past_mode,
            "q0_policy": "train dictionary hidden19 and actual observed0ms V/Ca in both past modes",
            "future_truth_used_for_prediction": False, "future_truth_read_for_scoring": False,
            "observer": "original Numba RHS, .02ms RK4 with interpolated observed V/Ca forced at every stage; float32 state writes",
            "point_observer": "canonical observed_companion_initial, CPU eager .1ms/double, fixed128 nodes",
            "future": "original .02ms float32 generator: D=.08 V diffusion, clip[-100,50], ionic RK4; no observation correction after500ms",
            "finite_scope": "initial plus every complete .02ms observer/future step endpoint, all nodes/all21 states; not RK4 internal stages",
            "bridge_maximum_component_scaled_rmse": .005, "visible_max_abs_scaled_tolerance": 1e-6,
            "teacher_windows_ms": [[500, 1000], [1000, 2000]], "teacher_field_nrmse_strict_upper": .01,
            "late_activation_micro_f1_minimum": .95, "no_events_f1": "None / not assessed; coverage gate does not pass",
            "budget": {"cpus": 32, "host_memory_GB": 16, "slurm_minutes": 15},
            "model_weight_updates": 0, "automatic_retry_or_threshold_change": False,
            "scope": "known-CRN synthetic teacher candidate with train dictionary prior; not clinical state identification, fully unsupervised learning, PureNN or indefinite-horizon accuracy",
            "future_training_boundary": "using generated future targets is additional teacher supervision; generation cost must be reported separately"},
        "full_graph_q500_boundary": "All-node q500 is driven by the same observed V/Ca. Its hidden-state truth has not been established; selected128 cross-method agreement does not certify full-graph hidden accuracy. Forced visible fields are inputs, not reconstruction evidence.",
        "metrics_definition": {"denominator_V_mV_Ca_mM": [150., .0012], "event_threshold_mV": ACTIVATION_MV,
            "event_tolerance_ms": EVENT_TOLERANCE_MS, "sample_step_ms": DT_MS,
            "aggregation": "canonical long_horizon.window_metrics/aggregate, single case"},
        "environment": {"numpy": np.__version__, "torch": torch.__version__, "numba": generator.numba.__version__,
            "numba_threads": generator.numba.get_num_threads(), "torch_threads": torch.get_num_threads(),
            "numba_cache_dir": os.environ["NUMBA_CACHE_DIR"]}}
    save_json(args.output_dir / "report.json", report)
    if not all(applicable.values()):
        report["status"] = "failed_graph_or_dictionary_applicability"
        save_json(args.output_dir / "report.json", report)
        batch.close()
        return 1
    if args.past_mode == "observed":
        history = torch.from_numpy(scaler.encode(observed)[None])
        point_q500, point_quality = observed_companion_initial(dictionary, history, scaler, CRNPhysics(), nodes, .1)
        report["point_observer"] = point_quality
        print("POINT_OBSERVER", json.dumps(point_quality), flush=True)
    reaction = generator.compute_rhs_numba

    @njit(parallel=True, fastmath=True, cache=True)
    def observed_step(current, params, first, last, fraction, dt):
        for node in prange(current.shape[0]):
            start = current[node].copy()
            change = last[node] - first[node]
            first_field = first[node] + change * fraction
            middle_field = first[node] + change * (fraction + .005)
            last_field = first[node] + change * (fraction + .01)
            start[0], start[18] = first_field[0], first_field[1]
            k1 = reaction(start, params)
            middle = start + .5 * dt * k1
            middle[0], middle[18] = middle_field[0], middle_field[1]
            k2 = reaction(middle, params)
            middle = start + .5 * dt * k2
            middle[0], middle[18] = middle_field[0], middle_field[1]
            k3 = reaction(middle, params)
            end = start + dt * k3
            end[0], end[18] = last_field[0], last_field[1]
            k4 = reaction(end, params)
            current[node] = start + dt / 6. * (k1 + 2 * k2 + 2 * k3 + k4)
            current[node, 0], current[node, 18] = last_field[0], last_field[1]
        return current

    def pde_step(current):
        voltage = current[:, 0].copy()
        current[:, 0] = np.clip(voltage + .08 * generator.compute_laplacian(voltage, neighbors) * .02, -100., 50.)
        return generator.step_cells(current, model.params, .02)

    if args.past_mode == "observed":
        observed_step(state.copy(), model.params, observed[0], observed[1], 0., .02)
    generator.compute_laplacian(state[:, 0], neighbors)
    generator.step_cells(state.copy(), model.params, .02)
    all_full_steps_finite = bool(np.isfinite(state).all())
    hidden = [index for index in range(21) if index not in (0, 18)]
    if args.past_mode == "observed":
        observer_started = time.perf_counter()
        for frame in range(250):
            for substep in range(100):
                state = observed_step(state, model.params, observed[frame], observed[frame + 1], substep / 100., .02)
                all_full_steps_finite &= bool(np.isfinite(state).all())
            if (frame + 1) % 50 == 0:
                print("OBSERVER", (frame + 1) * 2, time.perf_counter() - observer_started, flush=True)
        difference = (state[selected].astype(np.float64) - point_q500.numpy()) / norm_scales().numpy()
        bridge_rmse = np.sqrt(np.mean(difference ** 2, axis=0))[hidden]
        visible_error = (state[:, [0, 18]].astype(np.float64) - observed[-1]) / visible_scale
        bridge = {"nodes": selected.tolist(), "hidden_indices": hidden, "component_scaled_rmse": bridge_rmse.tolist(),
            "mean_component_scaled_rmse": float(bridge_rmse.mean()), "maximum_component_scaled_rmse": float(bridge_rmse.max()),
            "maximum_threshold": .005, "point_visible_max_abs_scaled": float(np.max(np.abs(difference[:, [0, 18]]))),
            "forced_visible_max_abs_scaled": float(np.max(np.abs(visible_error))), "visible_tolerance": 1e-6,
            "passed": bool(point_quality["passed"] and np.isfinite(difference).all() and bridge_rmse.max() <= .005
                and np.max(np.abs(difference[:, [0, 18]])) <= 1e-6 and np.max(np.abs(visible_error)) <= 1e-6)}
        report["selected_q500_bridge"] = bridge
        report["full_graph_observer"] = {"seconds_excluding_first_compile": time.perf_counter() - observer_started,
            "all_complete_step_endpoints_finite": all_full_steps_finite, "checked_endpoints_including_initial": 25001,
            "minimum_concentration": float(state[:, [16, 17, 18, 19, 20]].min()),
            "positive_concentrations": bool((state[:, [16, 17, 18, 19, 20]] > 0).all())}
        print("Q500_BRIDGE", json.dumps(bridge), flush=True)
        past_entry_passed = bool(all_full_steps_finite and bridge["passed"])
        if not past_entry_passed:
            report.update(status="failed_q500_bridge", seconds_total=time.perf_counter() - started)
            save_json(args.output_dir / "report.json", report)
            batch.close()
            return 1
    else:
        reference_report = args.observer_run / "report.json"
        observer_source = json.loads(reference_report.read_text(encoding="utf-8"))
        observer_artifact = args.observer_run / "teacher_trajectory.npz"
        source_checks = {"completed": observer_source["status"] == "completed",
            "same_case": tuple(observer_source["case"]) == (args.batch, args.sample),
            "observed_past_mode": observer_source["protocol"].get("past_mode", "observed") == "observed",
            "same_graph": observer_source["graph_sha256"] == sha256(args.graph),
            "same_dictionary": observer_source["dictionary_sha256"] == sha256(args.dictionary),
            "same_normalization": observer_source["normalization"] == scaler.state_dict(),
            "same_normalization_source": observer_source["normalization_checkpoint_sha256"] == sha256(args.normalization_checkpoint),
            "same_original_rhs_source": observer_source["source_sha256"][str(source)] == sha256(source),
            "artifact_hash_matches": observer_source["artifact"]["sha256"] == sha256(observer_artifact),
            "artifact_unchanged_after_scoring": observer_source["checks"]["frozen_npz_unchanged_after_scoring"],
            "observer_entry_passed": observer_source["selected_q500_bridge"]["passed"]}
        report["observer_reference"] = {"report_path": str(reference_report), "report_sha256": sha256(reference_report),
            "artifact_path": str(observer_artifact), "artifact_sha256": observer_source["artifact"]["sha256"],
            "source_sha256": observer_source["source_sha256"], "checks": source_checks,
            "original_teacher_gate_unchanged": observer_source["teacher_quality_gate"],
            "npz_members_read": ["state_times_ms[0]", "state[0]"], "future_field_member_read": False}
        report["protocol"].update(observer="not used; original float32 full-PDE replay0-500ms from identical q0",
            point_observer="not run in replay mode", bridge_maximum_component_scaled_rmse=None,
            past_entry="same-source A reference,251-frame and500ms replay V/Ca NRMSE<.01,all complete steps finite",
            observer_reference_scores_are_prior_development_exposure=True,
            ablation_scope="one-case past-processing effect; does not separate interpolation, forcing and error amplification, or establish clinical identifiability/hH capacity")
        report["full_graph_q500_boundary"] = "Replay q500 uses the same dictionary hidden q0 and actual observed0ms fields, then autonomous original PDE. No intermediate observation forcing. Hidden truth is not established; A/B hidden differences are diagnostic, not reconstruction error."
        if not all(source_checks.values()):
            report["status"] = "failed_observer_reference"
            save_json(args.output_dir / "report.json", report)
            batch.close()
            return 1
        reader = NpzBatch(observer_artifact)
        observer_q500 = np.array(reader.array("state")[0], copy=True)
        source_checks.update(state500_time_matches=int(reader.array("state_times_ms")[0]) == 500,
            finite_state500=bool(np.isfinite(observer_q500).all()),
            actual500_field_matches=bool(np.max(np.abs((observer_q500[:, [0, 18]] - observed[-1]) / visible_scale)) <= 1e-6))
        reader.close()
        if not all(source_checks.values()):
            report["status"] = "failed_observer_state500_reference"
            save_json(args.output_dir / "report.json", report)
            batch.close()
            return 1
        replay_started = time.perf_counter()
        difference = (state[:, [0, 18]].astype(np.float64) - observed[0]) / visible_scale
        observation_errors = [np.mean(difference ** 2, axis=0)]
        for step in range(25000):
            state = pde_step(state)
            all_full_steps_finite &= bool(np.isfinite(state).all())
            if (step + 1) % 100 == 0:
                difference = (state[:, [0, 18]].astype(np.float64) - observed[(step + 1) // 100]) / visible_scale
                observation_errors.append(np.mean(difference ** 2, axis=0))
            if (step + 1) % 5000 == 0:
                print("REPLAY", (step + 1) * .02, time.perf_counter() - replay_started, flush=True)
        window_nrmse = np.sqrt(np.mean(observation_errors, axis=0))
        frame500_nrmse = np.sqrt(np.mean(difference ** 2, axis=0))
        past_entry_passed = bool(all_full_steps_finite and np.all(window_nrmse < .01)
            and np.all(frame500_nrmse < .01) and len(observation_errors) == 251)
        raw_state_path = args.output_dir / "replay_state500.npz"
        np.savez(raw_state_path, state_500=state, time_ms=np.array(500.))
        report["replay_past"] = {"seconds": time.perf_counter() - replay_started,
            "all_complete_step_endpoints_finite": all_full_steps_finite, "checked_endpoints_including_initial": 25001,
            "window0_500_nrmse_V_Ca": window_nrmse.tolist(), "frame500_nrmse_V_Ca": frame500_nrmse.tolist(),
            "frames": len(observation_errors), "strict_upper_nrmse": .01, "passed": past_entry_passed,
            "state500_before_visible_reset": {"path": str(raw_state_path), "sha256": sha256(raw_state_path)},
            "bridge005_applicable": False}
        if not past_entry_passed:
            report.update(status="failed_replay_past_reference", seconds_total=time.perf_counter() - started)
            save_json(args.output_dir / "report.json", report)
            batch.close()
            return 1
        hidden_difference = (state.astype(np.float64) - observer_q500.astype(np.float64)) / norm_scales().numpy()
        hidden_rmse = np.sqrt(np.mean(hidden_difference ** 2, axis=0))[hidden]
        common_rhs, domain = {}, {}
        for name, q500 in (("observed_A", observer_q500), ("replay_B", state)):
            common = q500.copy()
            common[:, [0, 18]] = observed[-1]
            domain[name] = {"positive_concentrations": bool((common[:, [16, 17, 18, 19, 20]] > 0).all()),
                            "minimum_concentration": float(common[:, [16, 17, 18, 19, 20]].min())}
            common_rhs[name] = np.stack([reaction(value, model.params) for value in common])[:, [0, 18]].astype(np.float64)
        rhs_difference = (common_rhs["replay_B"] - common_rhs["observed_A"]) / visible_scale
        report["past_processing_comparison"] = {"nodes": len(state), "hidden_indices": hidden,
            "component_scaled_rmse_B_minus_A": hidden_rmse.tolist(), "mean_component_scaled_rmse": float(hidden_rmse.mean()),
            "maximum_component_scaled_rmse": float(hidden_rmse.max()), "common_actual500_rhs_domain": domain,
            "visible_rhs_scaled_rms_V_Ca_per_ms": np.sqrt(np.mean(rhs_difference ** 2, axis=0)).tolist(),
            "visible_rhs_max_abs_scaled_V_Ca_per_ms": np.max(np.abs(rhs_difference), axis=0).tolist(),
            "finite": bool(np.isfinite(hidden_difference).all() and np.isfinite(rhs_difference).all()),
            "rhs_scope": "original Numba ionic reaction at identical full actual500 V/Ca; V diffusion cancels in the difference, Ca has no diffusion",
            "scope": "A/B hidden-state difference, not error against hidden truth; no.005 threshold applies"}
        if not report["past_processing_comparison"]["finite"] or not all(row["positive_concentrations"] for row in domain.values()):
            report["status"] = "failed_replay_comparison_domain_or_numerics"
            save_json(args.output_dir / "report.json", report)
            batch.close()
            return 1
        print("REPLAY_PAST", json.dumps(report["replay_past"]), flush=True)
        print("PAST_PROCESSING_COMPARISON", json.dumps(report["past_processing_comparison"]), flush=True)
    state[:, [0, 18]] = observed[-1]
    reset_finite = bool(np.isfinite(state).all())
    all_full_steps_finite &= reset_finite
    snapshots = {500: state.copy()}
    fields = np.empty((750, len(state), 2), dtype=np.float32)
    report["status"] = "autonomous_future_prediction"
    save_json(args.output_dir / "report.json", report)
    future_started = time.perf_counter()
    for step in range(25000, 100000):
        state = pde_step(state)
        all_full_steps_finite &= bool(np.isfinite(state).all())
        if (step + 1) % 100 == 0:
            fields[(step + 1 - 25000) // 100 - 1] = state[:, [0, 18]]
        if (step + 1) % 25000 == 0:
            snapshots[int((step + 1) * .02)] = state.copy()
        if (step + 1) % 5000 == 0:
            print("PREDICT", (step + 1) * .02, time.perf_counter() - future_started, flush=True)
    report["prediction"] = {"seconds": time.perf_counter() - future_started,
        "all_complete_step_endpoints_finite": all_full_steps_finite, "checked_endpoints_including_initial": 100001,
        "reset500_state_finite": reset_finite, "frames": len(fields),
        "domain_at_saved_snapshots": {str(t): {"minimum_concentration": float(q[:, [16, 17, 18, 19, 20]].min()),
            "positive_concentrations": bool((q[:, [16, 17, 18, 19, 20]] > 0).all()),
            "minimum_gate": float(q[:, 1:16].min()), "maximum_gate": float(q[:, 1:16].max())}
            for t, q in snapshots.items()}}
    if not all_full_steps_finite:
        report.update(status="failed_nonfinite_prediction", seconds_total=time.perf_counter() - started)
        save_json(args.output_dir / "report.json", report)
        batch.close()
        return 1
    artifact = args.output_dir / "teacher_trajectory.npz"
    np.savez(artifact, field=fields, times_ms=np.arange(502, 2001, 2), state_times_ms=np.array([500, 1000, 1500, 2000]),
             state=np.stack([snapshots[t] for t in (500, 1000, 1500, 2000)]))
    frozen_hash = sha256(artifact)
    report.update(status="predictions_frozen", artifact={"path": str(artifact), "sha256": frozen_hash,
        "bytes": artifact.stat().st_size, "compression": "np.savez uncompressed", "field_units": ["mV", "mM"],
        "state_variables": model.var_names, "future_truth_read_before_freeze": False},
        seconds_through_freeze=time.perf_counter() - started)
    save_json(args.output_dir / "report.json", report)
    print("PREDICTIONS_FROZEN", frozen_hash, flush=True)
    batch.close()
    scoring_started = time.perf_counter()
    batch = NpzBatch(batch_path)
    target = scaler.encode(batch.fields(args.sample, 251, 1001))
    initial, prediction = scaler.encode(observed[-1]), scaler.encode(fields)
    item = {"batch": args.batch, "sample": args.sample,
        "windows": {f"{lo}-{hi}": window_metrics(initial, target, prediction, scaler, lo, hi) for lo, hi in WINDOWS}}
    summary = aggregate([item])
    report["protocol"]["future_truth_read_for_scoring"] = True
    report["evaluation"] = {"cases": 1, "split": split, "per_case": [item], "summary": summary}
    near, late = summary["500-1000"], summary["1000-2000"]
    f1 = late["activation"]["f1"]
    quality_checks = {"near_both_below1pct": bool(near["v_nrmse"] < .01 and near["ca_nrmse"] < .01),
        "late_both_below1pct": bool(late["v_nrmse"] < .01 and late["ca_nrmse"] < .01),
        "late_true_event_coverage": late["activation"]["true_events"] > 0,
        "late_activation_micro_f1_at_least95pct": bool(f1 is not None and f1 >= .95)}
    report["teacher_quality_gate"] = {"checks": quality_checks, "passed": all(quality_checks.values()),
        "late_activation_f1": f1, "late_event_assessment": "not_assessed_no_events" if f1 is None else "assessed",
        "scope": "one synthetic case; execution completion and teacher quality are separate"}
    rows = [{"batch": args.batch, "sample": args.sample, "split": split, "nodes": len(state), "cases": 1, "past_mode": args.past_mode,
        "window_ms": f"{lo}-{hi}", "first_frame_ms": lo + 2, "last_frame_ms": hi, "frames": (hi - lo) // 2,
        "denominator_V_mV": 150., "denominator_Ca_mM": .0012,
        **{name: summary[f"{lo}-{hi}"][name] for name in ("v_nrmse", "ca_nrmse", "v_rmse_mv", "ca_rmse_nm",
            "front_v_nrmse", "front_ca_nrmse", "first_miss_rate", "false_activation_rate", "first_time_mae_ms", "nonfinite_fraction")},
        **{"activation_" + name: summary[f"{lo}-{hi}"]["activation"][name] for name in
            ("true_events", "predicted_events", "matched_events", "missed_events", "false_events", "f1")}}
        for lo, hi in WINDOWS]
    with (args.output_dir / "teacher_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    unchanged = sha256(artifact) == frozen_hash
    finite_metrics = all(np.isfinite(value) for row in rows for value in row.values() if isinstance(value, (int, float)))
    report["checks"] = {"all_full_steps_finite": all_full_steps_finite,
        "frozen_npz_unchanged_after_scoring": unchanged, "finite_metrics": finite_metrics, "window_coverage": len(rows) == 5,
        "query_full_init_read": False}
    report["checks"].update({"q500_bridge_passed": bridge["passed"]} if args.past_mode == "observed" else
                            {"replay_past_entry_passed": past_entry_passed})
    completed = bool(all_full_steps_finite and past_entry_passed and unchanged and finite_metrics and len(rows) == 5)
    report.update(status="completed" if completed else "failed_scoring_integrity", scoring_seconds=time.perf_counter() - scoring_started,
        seconds_total=time.perf_counter() - started,
        interpretation="Past handling and entry gates are explicit by mode; hidden truth is unverified. Teacher quality is separate from execution, NN performance and clinical validity.")
    save_json(args.output_dir / "report.json", report)
    batch.close()
    print("RESULT", json.dumps({"status": report["status"], "teacher_quality_gate": report["teacher_quality_gate"],
        "seconds_total": report["seconds_total"]}), flush=True)
    return 0 if completed else 1


def freeze_reference_predictions(args):
    """Bind pre-existing forecasts to their metadata and actual parent weights."""
    from configs.data_loader import Scaler, sha256

    files = sorted(args.data_dir.glob("batch_*.npz"))
    batch_index = files.index(args.data_dir / args.batch)
    expected_split = "train" if batch_index < 20 else "val" if batch_index < 22 else "test"
    records = []
    for directory in args.reference_predictions or []:
        prediction_path = directory / "forecast_selected.npz"
        metadata_path = directory / "forecast_metadata.json"
        manifest_path = directory / "source.sha256"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checkpoint = Path(metadata["checkpoint"])
        checkpoint_hash = sha256(checkpoint)
        checks = {"same_case": [metadata["batch"], metadata["sample"]] == [args.batch, args.sample],
            "same_split": metadata["split"] == expected_split,
            "observed_0_500": metadata["observed_ms"] == [0, 500],
            "no_truth_exported": not metadata["truth_exported_after_prediction"],
            "checkpoint_hash_matches": checkpoint_hash == metadata["checkpoint_sha256"],
            "canonical_normalization": metadata["normalization"] == Scaler().state_dict()}
        records.append({"directory": str(directory), "prediction_path": str(prediction_path),
            "prediction_sha256": sha256(prediction_path), "metadata_path": str(metadata_path),
            "metadata_sha256": sha256(metadata_path), "source_manifest_path": str(manifest_path),
            "source_manifest_sha256": sha256(manifest_path), "checkpoint": str(checkpoint),
            "checkpoint_sha256": metadata["checkpoint_sha256"], "checkpoint_sha256_at_freeze": checkpoint_hash,
            "observed_ms": metadata["observed_ms"], "case": [metadata["batch"], metadata["sample"]],
            "split": metadata["split"], "model_type": metadata["model"]["model_type"],
            "memory_mode": metadata["model"]["memory_mode"], "normalization": metadata["normalization"],
            "finite_prediction": metadata["finite_prediction"], "model_seconds": metadata["model_seconds"],
            "checks": checks, "passed": all(checks.values())})
    return records


def score_reference_forecasts(args, batch, fields, records, report):
    """Score fixed forecasts; reference validity and prediction integrity stay separate."""
    import numpy as np
    from configs.data_loader import Scaler, sha256
    from models.common import long_horizon as lh

    source_paths = [(Path(__file__).resolve().parents[2] / name) for name in
                    ("models/common/long_horizon.py", "configs/metrics.py", "configs/default_config.py")]
    report["source_sha256"].update({str(path): sha256(path) for path in source_paths})
    end_ms = int(args.reference_end_ms)
    extra = [(lower, min(lower + 500, end_ms)) for lower in range(2000, end_ms, 500)]
    windows = tuple(dict.fromkeys((*lh.WINDOWS, *extra, (2000, end_ms), (500, end_ms))))
    lh.WINDOWS = windows
    evaluation = {"role": "fixed_model_open_horizon_diagnostic", "cases": 1,
        "reference_artifact": dict(report["artifact"]), "reference_quantization": "float32 -> float16 -> float32",
        "windows_ms": [list(window) for window in windows],
        "window_configuration": "models.common.long_horizon.WINDOWS in this CPU scoring process only; source unchanged",
        "observed_ms": [0, 500], "source_selection": "parents fixed before reference generation; no accuracy-based selection",
        "denominator_V_mV_Ca_nM": [150., 1200.], "models": [],
        "checks": {"reference_hash_matches_before_scoring": sha256(report["artifact"]["path"]) == report["artifact"]["sha256"]}}
    report["model_evaluation"] = evaluation
    actual500 = batch.fields(args.sample, 250, 251)[0]
    target_physical = fields[251:].astype(np.float16).astype(np.float32)
    evaluation["checks"]["quantized_reference_fields_finite"] = bool(np.isfinite(target_physical).all())
    rows = []
    for record in records:
        paths = {"prediction": Path(record["prediction_path"]), "metadata": Path(record["metadata_path"]),
                 "checkpoint": Path(record["checkpoint"]), "source_manifest": Path(record["source_manifest_path"])}
        frozen = {"prediction": record["prediction_sha256"], "metadata": record["metadata_sha256"],
                  "checkpoint": record["checkpoint_sha256_at_freeze"], "source_manifest": record["source_manifest_sha256"]}
        checks = {"source_admitted": record["passed"],
                  **{name + "_hash_matches_before_scoring": sha256(path) == frozen[name] for name, path in paths.items()}}
        with np.load(paths["prediction"]) as stored:
            physical = np.stack((stored["pred_v"], stored["pred_ca"]), axis=-1)
            checks.update(prediction_times_match=bool(np.array_equal(stored["times_ms"], np.arange(502, end_ms + 1, 2))),
                no_truth_fields=not bool({"true_v", "true_ca"} & set(stored.files)))
        finite = bool(np.isfinite(physical).all())
        checks.update(finite_prediction=finite, finite_metadata_matches_array=record["finite_prediction"] == finite)
        model_name = f"{record['memory_mode']}_{record['checkpoint_sha256'][:8]}"
        model_record = {"model": model_name, "source": record, "checks": checks,
            "nonfinite_fraction": float((~np.isfinite(physical)).mean()), "summary": {}, "per_case": []}
        if all(checks.values()) and evaluation["checks"]["quantized_reference_fields_finite"]:
            scaler = Scaler.from_state_dict(record["normalization"])
            initial, target, prediction = scaler.encode(actual500), scaler.encode(target_physical), scaler.encode(physical)
            item = {"batch": args.batch, "sample": args.sample,
                "windows": {f"{lo}-{hi}": lh.window_metrics(initial, target, prediction, scaler, lo, hi) for lo, hi in windows},
                "frame_nrmse": np.sqrt(np.mean((prediction.astype(np.float64) - target) ** 2, axis=1)).tolist()}
            model_record.update(summary=lh.aggregate([item]), per_case=[item])
        for lo, hi in windows:
            key = f"{lo}-{hi}"
            row = {"model": model_name, "memory_mode": record["memory_mode"],
                "checkpoint_sha256": record["checkpoint_sha256"], "split": record["split"],
                "batch": args.batch, "sample": args.sample, "cases": 1, "nodes_per_case": len(actual500),
                "window_ms": key, "first_forecast_frame_ms": lo + 2, "last_forecast_frame_ms": hi,
                "frames_per_case": (hi - lo) // 2, "v_denominator_mv": 150., "ca_denominator_nm": 1200.,
                **{name: None for name in ("v_nrmse_pct", "ca_nrmse_pct", "front_v_nrmse_pct", "front_ca_nrmse_pct",
                    "active_fraction", "nonfinite_fraction", "activation_true_events", "activation_predicted_events",
                    "activation_matched_events", "activation_missed_events", "activation_false_events", "activation_micro_f1",
                    "first_miss_rate", "false_activation_rate", "first_time_mae_ms", "matched_event_time_mae_ms")}}
            if model_record["summary"]:
                summary = model_record["summary"][key]
                row.update(v_nrmse_pct=100 * summary["v_nrmse"], ca_nrmse_pct=100 * summary["ca_nrmse"],
                    front_v_nrmse_pct=100 * summary["front_v_nrmse"], front_ca_nrmse_pct=100 * summary["front_ca_nrmse"],
                    **{name: summary[name] for name in ("active_fraction", "nonfinite_fraction", "first_miss_rate",
                        "false_activation_rate", "first_time_mae_ms")},
                    **{"activation_" + name: summary["activation"][name] for name in
                        ("true_events", "predicted_events", "matched_events", "missed_events", "false_events")},
                    activation_micro_f1=summary["activation"]["f1"],
                    matched_event_time_mae_ms=model_record["per_case"][0]["windows"][key]["activation"]["matched_time_mae_ms"])
            else:
                left, right = (lo - 500) // 2, (hi - 500) // 2
                row["nonfinite_fraction"] = float((~np.isfinite(physical[left:right])).mean())
            rows.append(row)
        checks.update({name + "_hash_matches_after_scoring": sha256(path) == frozen[name] for name, path in paths.items()})
        model_record["passed"] = bool(all(checks.values()))
        evaluation["models"].append(model_record)
    evaluation["checks"]["reference_hash_matches_after_scoring"] = sha256(report["artifact"]["path"]) == report["artifact"]["sha256"]
    evaluation.update(rows=len(rows), passed=bool(all(evaluation["checks"].values()) and all(model["passed"] for model in evaluation["models"])),
        interpretation="Source/time/finite integrity only; single-case errors and events diagnose extrapolation, not accuracy acceptance")
    evaluation["status"] = "completed" if evaluation["passed"] else "failed_score_integrity"
    with (args.output_dir / "open_horizon_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return evaluation["passed"]


if __name__ == "__main__":
    sys.exit(main())
