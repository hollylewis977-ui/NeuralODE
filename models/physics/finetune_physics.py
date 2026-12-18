# 物理约束微调的试验入口（主线不调用）。
"""Time-label holdout experiment with retained local/global memory and CRN lift."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.checkpoint import checkpoint
from configs.data_loader import Scaler, load_data, save_json, set_seed, sha256
from configs.default_config import parse_args as training_args
from models.physics.crn_physics import (CRNPhysics, PhysicalStateReadout, CoupledCRNStep, norm_scales,
                                        CONCENTRATION_FLOOR, anchor_loss, ionic_anchor, load_physical_graph,
                                        physical_terms)
from models.common.long_horizon import evaluate, reload_metrics
from models.common.trainer import field_loss, loss_nodes, perturb_history, restore_model


TRAIN_CASES = [("batch_000.npz", sample) for sample in (0, 5, 10, 15)]
VAL_CASES = [("batch_020.npz", 0), ("batch_020.npz", 7),
             ("batch_021.npz", 14), ("batch_021.npz", 21)]


def labeled_case(data, scaler, name, sample, device):
    batch = data["cache"].get(next(path for path in data["files"] if path.name == name))
    fields = torch.from_numpy(scaler.encode(batch.fields(sample, 0, 501))[None]).to(device)
    return fields[:, :251], fields[:, 251:]


def case_history(data, scaler, name, sample, device):
    batch = data["cache"].get(next(path for path in data["files"] if path.name == name))
    return torch.from_numpy(scaler.encode(batch.fields(sample, 0, 251))[None]).to(device)


def cohort_cases(data, split, count, seed, default):
    if count is None:
        return list(default)
    candidates = [(path.name, sample) for path in sorted(data[split], key=lambda path: path.name)
                  for sample in range(data["cache"].get(path).shape[0])]
    selected = np.random.default_rng(seed).choice(len(candidates), size=count, replace=False)
    return [candidates[int(index)] for index in selected]


def roll_states(model, history, data, end_ms, anchors, checkpoint_steps):
    state, fields, states = model.initial_state(history), [], {}
    if 500 in anchors:
        states[500] = state
    for step in range(1, int((end_ms - 500) / 2) + 1):
        state = (checkpoint(model.advance, state, data["coords"], data["adjacency"], 2.,
                            use_reentrant=False) if checkpoint_steps else
                 model.advance(state, data["coords"], data["adjacency"], 2.))
        absolute = 500 + 2 * step
        if absolute <= 1000:
            fields.append(model.field(state))
        if absolute in anchors:
            states[absolute] = state
    return torch.stack(fields, dim=1), states


def observed_physical_anchor(args, name, sample, device):
    if args.observer_reference is None:
        return None
    filename = f"{name[:-4].replace('_', '')}_s{sample:02d}.npz"
    with np.load(args.observer_reference / filename) as stored:
        return torch.as_tensor(stored["state_500"], device=device)


@torch.no_grad()
def observed_companion_initial(dictionary, history, scaler, crn, nodes, dt_ms, compiled_step=None):
    started = time.perf_counter()
    observed = history[0, :251].index_select(1, nodes).double()
    scale = observed.new_tensor(scaler.scale)
    minimum = observed.new_tensor(scaler.minimum)
    observed = observed * scale + minimum
    tree = cKDTree(dictionary["observed_keys"] / scaler.scale)
    distances, nearest = tree.query(observed[0].cpu().numpy() / scaler.scale)
    q = torch.as_tensor(dictionary["full_state"][nearest], device=history.device, dtype=torch.float64)
    q = torch.cat((observed[0, :, :1], q[:, 1:18], observed[0, :, 1:2], q[:, 19:]), dim=-1)
    stepper = crn.companion_step if compiled_step is None else compiled_step
    substeps = round(2. / dt_ms)
    for frame in range(1, 251):
        first, last = observed[frame - 1], observed[frame]
        for substep in range(1, substeps + 1):
            field = first + (last - first) * (substep / substeps)
            q = stepper(q, field, dt_ms)
    hidden_concentrations = q[:, [16, 17, 19, 20]]
    quality = {"observed_ms": [0, 500], "stored_step_ms": 2., "substep_ms": dt_ms,
        "nodes": len(nodes), "initialization": "train-only0ms dictionary then observed V/Ca forcing",
        "initial_key_max_normalized_distance": float(np.max(distances)),
        "initial_key_mean_normalized_distance": float(np.mean(distances)),
        "finite_state": bool(torch.isfinite(q).all()),
        "hidden_concentration_min": float(hidden_concentrations.min()),
        "hidden_concentration_below_floor_fraction": float(
            (hidden_concentrations < CONCENTRATION_FLOOR).to(q.dtype).mean()),
        "gate_min": float(q[:, 1:16].min()), "gate_max": float(q[:, 1:16].max()),
        "future_target_read": False, "forcing_interpolation": "piecewise linear stored2ms V/Ca",
        "seconds_including_first_compile": time.perf_counter() - started}
    quality["passed"] = bool(quality["finite_state"] and quality["initial_key_max_normalized_distance"] <= 1e-5
                              and quality["hidden_concentration_below_floor_fraction"] == 0.
                              and quality["gate_min"] >= -1e-8 and quality["gate_max"] <= 1. + 1e-8)
    quality["scope"] = "template/domain applicability at500ms; not hidden-state reconstruction or future accuracy"
    return q, quality


def companion_initialization(args, dictionary, history, scaler, crn, nodes, name, sample, compiled_step=None):
    if args.companion_initialization == "observed":
        q, quality = observed_companion_initial(dictionary, history, scaler, crn, nodes,
                                               args.companion_dt_ms, compiled_step)
        return q, True, quality
    reference = observed_physical_anchor(args, name, sample, history.device)
    return reference, False, {"initialization": "train-only observed-interval CRN reference",
                              "observed_ms": [0, 500], "future_target_read": False}


def companion_rollout(model, crn, history, initial_physical, data, nodes, end_ms,
                      anchors, dt_ms, checkpoint_steps, compiled_step=None, initial_is_selected=False):
    state, fields, states = model.initial_state(history), [], {}
    q = initial_physical if initial_is_selected else initial_physical.index_select(0, nodes)
    q = q.to(device=state.device, dtype=torch.float64)
    scale = q.new_tensor([150., .0012])
    minimum = q.new_tensor([-100., 0.])
    visible = model.field(state)[0].index_select(0, nodes).to(q.dtype) * scale + minimum
    q = torch.cat((visible[:, :1], q[:, 1:18], visible[:, 1:2], q[:, 19:]), dim=-1)
    substeps = round(2. / dt_ms)
    stepper = crn.companion_step if compiled_step is None else compiled_step

    def advance_block(current, physical):
        following = model.advance(current, data["coords"], data["adjacency"], 2.)
        first = model.field(current)[0].index_select(0, nodes).to(physical.dtype) * scale + minimum
        last = model.field(following)[0].index_select(0, nodes).to(physical.dtype) * scale + minimum
        for substep in range(1, substeps + 1):
            field = first + (last - first) * (substep / substeps)
            physical = stepper(physical, field, dt_ms)
        return following, physical

    if 500 in anchors:
        states[500] = (state, q)
    for step in range(1, int((end_ms - 500) / 2) + 1):
        state, q = (checkpoint(advance_block, state, q, use_reentrant=False)
                    if checkpoint_steps else advance_block(state, q))
        absolute = 500 + 2 * step
        if absolute <= 1000:
            fields.append(model.field(state))
        if absolute in anchors:
            states[absolute] = (state, q)
    return torch.stack(fields, dim=1), states


def companion_terms(model, crn, state, q, data, nodes):
    scale = q.new_tensor([150., .0012])
    tangent = model.field(model.rhs(state, data["coords"], data["adjacency"]))[0]
    actual = tangent.index_select(0, nodes).to(q.dtype) * scale
    reaction = crn(q)[:, [0, 18]]
    voltage = model.field(state)[0, :, :1].to(q.dtype) * 150. - 100.
    diffusion = torch.sparse.mm(data["physical_laplacian"].to(voltage.dtype), voltage)
    selected_diffusion = diffusion.index_select(0, nodes)
    spatial = torch.cat((selected_diffusion, torch.zeros_like(selected_diffusion)), dim=-1)
    residual = (actual - reaction - spatial) / scale
    loss = torch.nn.functional.smooth_l1_loss(10. * residual, torch.zeros_like(residual), beta=1.)
    domain = crn.domain_loss(q)
    absolute = residual.detach().abs().flatten()
    stats = {name: float(value.detach()) for name, value in crn.domain_statistics(q).items()}
    stats.update(scaled_residual_rms=float(residual.detach().square().mean().sqrt()),
                 scaled_residual_max=float(absolute.max()),
                 scaled_residual_p95=float(torch.quantile(absolute, .95)),
                 finite_fraction=float(torch.isfinite(residual.detach()).to(q.dtype).mean()),
                 q_finite_fraction=float(torch.isfinite(q.detach()).to(q.dtype).mean()))
    return loss, domain, stats, residual


def short_validation(model, data, scaler, device, cases=VAL_CASES):
    model.eval()
    rows = []
    with torch.no_grad():
        for name, sample in cases:
            history, target = labeled_case(data, scaler, name, sample, device)
            prediction = model.rollout(history, data["coords"], data["adjacency"], 250)
            error = prediction.double() - target.double()
            values = error.square().mean((0, 1, 2)).sqrt().cpu().tolist()
            rows.append({"batch": name, "sample": sample, "v_nrmse": values[0], "ca_nrmse": values[1]})
    means = {key: float(np.mean([row[key] for row in rows])) for key in ("v_nrmse", "ca_nrmse")}
    return {"cases": len(rows), "window_ms": [502, 1000], "per_case": rows, "summary": means}


def payload(saved, model, head, optimizer, args, update, arm):
    return {**saved, "model_config": model.config(), "model_state_dict": model.state_dict(),
            "physics_head_state_dict": head.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "physics_trial": {"parent_sha256": sha256(args.checkpoint), "label_end_ms": 1000,
                              "physics_end_ms": max(args.anchors_ms), "updates": update, "arm": arm,
                              "initial_dictionary_sha256": sha256(args.dictionary)}}


def new_model(saved, dictionary, device):
    model, _ = restore_model(saved, device)
    model.rhs_checkpoint = False
    model.checkpoint_interval = 1
    head = PhysicalStateReadout(model, dictionary["full_state"])
    return model, head


def reference_checks(args, dictionary, device):
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output_dir / "numba-cache"))
    source = Path(__file__).resolve().parents[3] / "code/DATASET/total_generator_normalize_v10.py"
    spec = importlib.util.spec_from_file_location("physical_reference_generator", source)
    generator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generator
    spec.loader.exec_module(generator)
    reference = generator.Courtemanche1998()
    if args.graph is None:
        grid = generator.PhaseSquareMapper(reference.var_names, aspect_ratio=.85, pv_r=7.).create_grid()
        neighbors = generator.build_neighbor_map(grid, [(40, 40), (80, 40), (40, 80), (80, 80)], 7., k_search=24)
        np.savez(args.output_dir / "generator_graph.npz", neighbors=np.stack(list(neighbors)), coords=grid)
    values = np.asarray(dictionary["full_state"], dtype=np.float64)
    special = np.repeat(values.mean(0)[None], 13, axis=0)
    special[:, 0] = [-90., -80., -60., -47.13, -40.14, -14.1, 3.3328, 19.9, -10., 7.9, 5., 30., 50.]
    values = np.concatenate((values, special))
    expected = np.stack([generator.compute_rhs_numba(value, reference.params) for value in values])
    crn = CRNPhysics().to(device)
    state = torch.tensor(values, device=device, dtype=torch.float64, requires_grad=True)
    actual = crn(state)
    scaled = (actual.detach().cpu().numpy() - expected) / norm_scales().numpy()
    gradient_state = state[:len(dictionary["full_state"])].detach().requires_grad_(True)
    direction = torch.randn_like(gradient_state) * norm_scales(device) * .01
    loss = (crn(gradient_state) / norm_scales(device)).square().mean()
    gradient = torch.autograd.grad(loss, gradient_state)[0]
    analytic = float((gradient * direction).sum())
    epsilon = 1e-5
    plus = (crn(gradient_state + epsilon * direction) / norm_scales(device)).square().mean()
    minus = (crn(gradient_state - epsilon * direction) / norm_scales(device)).square().mean()
    numerical = float(((plus - minus) / (2 * epsilon)).detach())
    relative = abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-12)
    result = {"states": len(values), "reference_sha256": sha256(source),
              "max_abs_scaled_rhs_error": float(np.max(np.abs(scaled))),
              "rms_scaled_rhs_error": float(np.sqrt(np.mean(scaled ** 2))),
              "rhs_directional_analytic": analytic, "rhs_directional_finite_difference": numerical,
              "rhs_directional_relative_error": relative,
              "passed": bool(np.isfinite(scaled).all() and np.max(np.abs(scaled)) < 1e-6 and relative < 1e-3)}
    save_json(args.output_dir / "rhs_checks.json", result)
    print("RHS_CHECK", json.dumps(result), flush=True)
    return result


def chain_checks(saved, dictionary, data, scaler, args, device):
    model, head = new_model(saved, dictionary, device)
    model.double().eval()
    head.double()
    head.head[-1].weight.data.normal_(0, .001)
    history, _ = labeled_case(data, scaler, *TRAIN_CASES[0], device)
    history = history.double()
    check_data = {**data, "coords": data["coords"].double(), "adjacency": data["adjacency"].double(),
                  "physical_laplacian": data["physical_laplacian"].double()}
    with torch.no_grad():
        state = model.initial_state(history)
    nodes = torch.arange(0, data["nodes"], max(1, data["nodes"] // 16), device=device)[:16]
    crn = CRNPhysics().to(device)
    def objective():
        advanced = model.advance(state, check_data["coords"], check_data["adjacency"], 2.)
        residual, domain, _ = physical_terms(model, head, crn, advanced, check_data, nodes)
        return residual + domain
    loss = objective()
    parameters = [model.field_head[-1].bias, head.head[-1].weight]
    gradients = torch.autograd.grad(loss, parameters)
    rows = []
    for name, parameter, gradient in zip(("ode", "readout"), parameters, gradients):
        direction = torch.randn_like(parameter)
        direction /= direction.norm()
        analytic = float((gradient * direction).sum())
        original = parameter.detach().clone()
        epsilon = 1e-5
        with torch.no_grad():
            parameter.copy_(original + epsilon * direction)
        plus = float(objective().detach())
        with torch.no_grad():
            parameter.copy_(original - epsilon * direction)
        minus = float(objective().detach())
        with torch.no_grad():
            parameter.copy_(original)
        numerical = (plus - minus) / (2 * epsilon)
        relative = abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-10)
        rows.append({"parameter": name, "analytic": analytic, "finite_difference": numerical,
                     "relative_error": relative, "passed": bool(np.isfinite(relative) and relative < .01)})
    result = {"checks": rows, "passed": all(row["passed"] for row in rows)}
    save_json(args.output_dir / "chain_checks.json", result)
    print("CHAIN_CHECK", json.dumps(result), flush=True)
    return result


def run_preflight(saved, dictionary, data, scaler, args, device):
    model, head = new_model(saved, dictionary, device)
    crn = CRNPhysics().to(device)
    history, target = labeled_case(data, scaler, *TRAIN_CASES[0], device)
    nodes = torch.linspace(0, data["nodes"] - 1, args.physics_nodes, device=device).long()
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": args.lr},
                                  {"params": head.parameters(), "lr": args.head_lr}])
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    prediction, states = roll_states(model, history, data, 1500, [1500], True)
    data_loss = (prediction - target).square().mean()
    physics_loss, domain_loss, statistics = physical_terms(model, head, crn, states[1500], data, nodes)
    reference = ionic_anchor(dictionary, history, scaler)
    initial_loss = anchor_loss(model, head, history, reference, nodes, gate_loss=args.gate_anchor_loss)
    loss = data_loss + args.anchor_weight * initial_loss + args.physics_weight * physics_loss + domain_loss
    physical_gradients = torch.autograd.grad(physics_loss,
        (model.field_head[-1].weight, head.head[-1].weight), retain_graph=True)
    physical_norms = [float(value.detach().norm()) for value in physical_gradients]
    loss.backward()
    model_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    head_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
    optimizer.step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    torch.save(payload(saved, model, head, optimizer, args, 1, "preflight"), args.output_dir / "preflight.pt")
    model.eval()
    with torch.no_grad():
        expected = model.forecast(history, data["coords"], data["adjacency"], [500., 1000.])
        saved_again = torch.load(args.output_dir / "preflight.pt", map_location="cpu", weights_only=False)
        restored, restored_head = new_model(saved_again, dictionary, device)
        restored_head.load_state_dict(saved_again["physics_head_state_dict"])
        restored.eval()
        actual = restored.forecast(history, data["coords"], data["adjacency"], [500., 1000.])
        maximum = float((expected - actual).abs().max())
        rms = float((expected.double() - actual.double()).square().mean().sqrt())
        anchor = model.initial_state(history)
        physical_expected = head(anchor, model)
        physical_actual = restored_head(anchor, restored)
        head_difference = (physical_expected.double() - physical_actual.double()) / norm_scales(device)
        head_maximum = float(head_difference.abs().max())
        head_rms = float(head_difference.square().mean().sqrt())
        head_equal = all(torch.equal(value, restored_head.state_dict()[name])
                         for name, value in head.state_dict().items())
    result = {"data_loss": float(data_loss.detach()), "physics_loss": float(physics_loss.detach()),
              "anchor0_loss": float(initial_loss.detach()), "domain_loss": float(domain_loss.detach()),
              "model_gradient_norm": model_norm, "head_gradient_norm": head_norm,
              "seconds": seconds, "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
              "reload_max_abs_normalized": maximum, "reload_rms_normalized": rms,
              "head_reload_max_abs_scaled": head_maximum, "head_reload_rms_scaled": head_rms,
              "head_state_tensors_bitwise_equal": head_equal,
              "physics_only_gradient_norms_ode_head": physical_norms, "statistics": statistics,
              "training_max_label_ms": 1000, "physics_anchor_ms": 1500,
              "passed": bool(np.isfinite(float(loss.detach())) and model_norm > 0 and head_norm > 0
                             and min(physical_norms) > 0 and maximum <= 1e-3 and rms <= 1e-5
                             and head_equal and head_maximum <= 1e-7 and head_rms <= 1e-8)}
    save_json(args.output_dir / "real_input_checks.json", result)
    print("REAL_CHECK", json.dumps(result), flush=True)
    return result


def run_companion_preflight(saved, dictionary, data, scaler, args, device):
    crn = CRNPhysics().to(device)
    case = data.get("companion_train_cases", TRAIN_CASES)[0]
    history, target = labeled_case(data, scaler, *case, device)
    nodes = torch.linspace(0, data["nodes"] - 1, args.physics_nodes, device=device).long()
    stepper = (torch.compile(crn.companion_step, fullgraph=True, dynamic=False)
               if args.compile_companion else crn.companion_step)
    reference, initial_is_selected, quality = companion_initialization(
        args, dictionary, history, scaler, crn, nodes, *case, stepper)
    reference = (reference if initial_is_selected else reference.index_select(0, nodes)).double()
    reference.requires_grad_(True)
    save_json(args.output_dir / "companion_initialization.json", {"case": case, **quality})
    print("COMPANION_INITIALIZATION", json.dumps({"case": case, **quality}), flush=True)
    if args.companion_initialization == "observed" and not quality["passed"]:
        return {"passed": False, "initialization": quality, "failed_stage": "initialization"}
    q = reference
    field = q[:, [0, 18]].detach().clone().requires_grad_(True)
    started = time.perf_counter()
    compiled = stepper(q, field, args.companion_dt_ms)
    eager = crn.companion_step(q, field, args.companion_dt_ms)
    losses = [((value / norm_scales(device)).square().mean()) for value in (compiled, eager)]
    compiled_grad = torch.autograd.grad(losses[0], (q, field))
    eager_grad = torch.autograd.grad(losses[1], (q, field))
    differences = [float((left - right).abs().max()) for left, right in zip(compiled_grad, eager_grad)]
    result = {"initialization": quality, "case": case,
              "compile_warmup_seconds": time.perf_counter() - started,
              "compiled_eager_scaled_max": float(((compiled - eager) / norm_scales(device)).detach().abs().max()),
              "compiled_eager_gradient_max": differences}
    result["compiled_passed"] = result["compiled_eager_scaled_max"] <= 1e-8 and max(differences) <= 1e-6
    print("COMPANION_COMPILE", json.dumps(result), flush=True)
    model, _ = new_model(saved, dictionary, device)
    model.double().eval()
    check_data = {**data, "coords": data["coords"].double(), "adjacency": data["adjacency"].double()}
    parameter = model.field_head[-1].bias
    original = parameter.detach().clone()
    direction = parameter.new_tensor([.6, .8])
    with torch.no_grad():
        fixed_state = model.initial_state(history.double())
        fixed_physical = reference.double()
        first_field = model.field(fixed_state)[0].index_select(0, nodes) * fixed_physical.new_tensor([150., .0012])
        first_field = first_field + fixed_physical.new_tensor([-100., 0.])
        fixed_physical = torch.cat((first_field[:, :1], fixed_physical[:, 1:18],
                                    first_field[:, 1:2], fixed_physical[:, 19:]), dim=-1)
    def objective():
        advanced = model.advance(fixed_state, check_data["coords"], check_data["adjacency"], 2.)
        last_field = model.field(advanced)[0].index_select(0, nodes) * first_field.new_tensor([150., .0012])
        last_field = last_field + first_field.new_tensor([-100., 0.])
        physical_state = fixed_physical
        substeps = round(2. / args.companion_dt_ms)
        for sub in range(1, substeps + 1):
            physical_state = crn.companion_step(physical_state, first_field + sub / substeps * (last_field - first_field),
                                                args.companion_dt_ms)
        physical, domain, _, _ = companion_terms(model, crn, advanced, physical_state, check_data, nodes)
        return physical + domain
    analytic = float((torch.autograd.grad(objective(), parameter)[0] * direction).sum())
    epsilon = 1e-5
    with torch.no_grad():
        parameter.copy_(original + epsilon * direction)
    plus = float(objective().detach())
    with torch.no_grad():
        parameter.copy_(original - epsilon * direction)
    minus = float(objective().detach())
    numerical = (plus - minus) / (2 * epsilon)
    relative = abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-10)
    result["coupled_local_fd"] = {"analytic": analytic, "finite_difference": numerical,
                                   "relative_error": relative, "passed": bool(np.isfinite(relative) and relative < .01)}
    print("COMPANION_COUPLED_FD", json.dumps(result["coupled_local_fd"]), flush=True)
    del model
    torch.cuda.empty_cache()
    model, _ = new_model(saved, dictionary, device)
    with torch.no_grad():
        model.eval()
        state = model.initial_state(history)
        forcing = [model.field(state)[0].index_select(0, nodes).double()]
        for _ in range(750):
            state = model.advance(state, data["coords"], data["adjacency"], 2.)
            forcing.append(model.field(state)[0].index_select(0, nodes).double())
        forcing = torch.stack(forcing) * forcing[0].new_tensor([150., .0012]) + forcing[0].new_tensor([-100., 0.])
        np.savez(args.output_dir / "predicted_forcing.npz", field=forcing.cpu().numpy(),
                 initial_physical=reference.detach().cpu().numpy(), nodes=nodes.cpu().numpy())
    del forcing, state
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    prediction, states = companion_rollout(model, crn, history, reference, data, nodes, 2000,
                                          [500, *args.anchors_ms], args.companion_dt_ms, True, stepper,
                                          initial_is_selected=True)
    terms = [companion_terms(model, crn, *states[t], data, nodes) for t in args.anchors_ms]
    physics = torch.stack([item[0] for item in terms]).mean()
    domain = torch.stack([item[1] for item in terms]).mean()
    supervised = (prediction - target).square().mean()
    loss = supervised + args.physics_weight * physics + domain
    hidden_indices = [index for index in range(21) if index not in (0, 18)]
    np.savez(args.output_dir / "parent_companion_anchors.npz", times_ms=np.array([500, *args.anchors_ms]),
             q=np.stack([states[t][1].detach().cpu().numpy() for t in [500, *args.anchors_ms]]))
    states[500][1].retain_grad()
    result["forward_statistics"] = [item[2] for item in terms]
    save_json(args.output_dir / "companion_real_checks.json", result)
    loss.backward()
    gradient_norms = [float(model.field_head[-1].weight.grad.norm()), float(states[500][1].grad.norm())]
    result["constraint_q0_hidden_gradient_norm"] = float(states[500][1].grad[:, hidden_indices].norm())
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    optimizer.step()
    torch.cuda.synchronize()
    result.update(seconds=time.perf_counter() - started, peak_allocated_gb=torch.cuda.max_memory_allocated() / 1e9,
                  supervised_loss=float(supervised.detach()), physics_loss=float(physics.detach()),
                  domain_loss=float(domain.detach()), model_gradient_norm=gradient_norm,
                  total_field_head_and_constraint_q0_gradient_norms=gradient_norms, statistics=[item[2] for item in terms])
    torch.save({**saved, "model_config": model.config(), "model_state_dict": model.state_dict(),
                "companion_dt_ms": args.companion_dt_ms}, args.output_dir / "preflight.pt")
    del prediction, states, terms, loss, physics, domain, supervised
    model.eval()
    with torch.no_grad():
        restored, _ = restore_model(torch.load(args.output_dir / "preflight.pt", map_location="cpu", weights_only=False), device)
        restored.eval()
        expected, q_expected = companion_rollout(model, crn, history, reference, data, nodes, 2000,
                                                  [1000, 1500, 2000], args.companion_dt_ms, False, stepper,
                                                  initial_is_selected=True)
        actual, q_actual = companion_rollout(restored, crn, history, reference, data, nodes, 2000,
                                              [1000, 1500, 2000], args.companion_dt_ms, False, stepper,
                                              initial_is_selected=True)
        difference = expected.double() - actual.double()
        result["reload_max_abs_normalized"] = float(difference.abs().max())
        result["reload_rms_normalized"] = float(difference.square().mean().sqrt())
        q_difference = torch.stack([(q_expected[t][1] - q_actual[t][1]) / norm_scales(device) for t in q_expected])
        result["q_reload_max_abs_scaled"] = float(q_difference.abs().max())
        result["q_reload_rms_scaled"] = float(q_difference.square().mean().sqrt())
    result["passed"] = bool(result["compiled_passed"] and result["coupled_local_fd"]["passed"]
                            and np.isfinite(result["physics_loss"]) and min(gradient_norms) > 0
                            and result["constraint_q0_hidden_gradient_norm"] > 0 and gradient_norm > 0
                            and result["reload_max_abs_normalized"] <= 1e-3 and result["reload_rms_normalized"] <= 1e-5
                            and result["q_reload_max_abs_scaled"] <= 1e-3 and result["q_reload_rms_scaled"] <= 1e-5)
    save_json(args.output_dir / "companion_real_checks.json", result)
    print("COMPANION_REAL_CHECK", json.dumps(result), flush=True)
    return result


def calibration_check(model, head, cached):
    indices = [index for index in range(21) if index not in (0, 18)]
    rows, errors = [], []
    with torch.no_grad():
        for case_index, (history, initial, reference, states, observed_reference) in enumerate(cached):
            for absolute, state, target in ((0, initial, reference), (500, states[500], observed_reference)):
                if target is None:
                    continue
                prediction = head(state, model)[0]
                difference = (prediction - target) / norm_scales(prediction.device, prediction.dtype)
                rmse = difference.square().mean(0).sqrt()[indices]
                values = rmse.cpu().tolist()
                errors.extend(values)
                rows.append({"case": TRAIN_CASES[case_index], "time_ms": absolute,
                             "crn_variable_indices": indices, "scaled_component_rmse": values})
    mean, maximum = float(np.mean(errors)), max(errors)
    coverage = {(*row["case"], row["time_ms"]) for row in rows}
    expected = {(*case, absolute) for case in TRAIN_CASES for absolute in (0, 500)}
    return {"mean_component_rmse": mean, "maximum_component_rmse": maximum,
            "coverage_complete": coverage == expected,
            "passed": coverage == expected and mean <= .05 and maximum <= .10, "rows": rows,
            "scope": "all nodes of permitted train0/500ms references, not forecast holdout"}


def warm_head(saved, dictionary, data, scaler, args, device):
    model, head = new_model(saved, dictionary, device)
    model.eval().requires_grad_(False)
    crn = CRNPhysics().to(device)
    nodes = torch.linspace(0, data["nodes"] - 1, args.physics_nodes, device=device).long()
    calibration_nodes = torch.linspace(0, data["nodes"] - 1, args.calibration_nodes, device=device).long()
    cached = []
    with torch.no_grad():
        for name, sample in TRAIN_CASES:
            history, _ = labeled_case(data, scaler, name, sample, device)
            _, states = roll_states(model, history, data, 1000, [500, 750, 1000], False)
            cached.append((history, model.initial_state(history[:, :1]),
                           ionic_anchor(dictionary, history, scaler), states,
                           observed_physical_anchor(args, name, sample, device)))
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr if args.warm_lr is None else args.warm_lr)
    rows = []
    for index in range(args.head_warmup):
        history, initial, reference, states, observed_reference = cached[index % len(cached)]
        optimizer.zero_grad(set_to_none=True)
        initial_loss = anchor_loss(model, head, history, reference, calibration_nodes, initial, args.gate_anchor_loss)
        observed_loss = (anchor_loss(model, head, history, observed_reference, calibration_nodes,
                                     states[500], args.gate_anchor_loss)
                         if observed_reference is not None else initial_loss.new_zeros(()))
        terms = [physical_terms(model, head, crn, state, data, nodes)
                 for absolute, state in states.items() if absolute > 500]
        physical = torch.stack([item[0] for item in terms]).mean()
        domain = torch.stack([item[1] for item in terms]).mean()
        loss = initial_loss + observed_loss + .1 * physical + domain
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
        optimizer.step()
        row = {"update": index + 1, "anchor0": float(initial_loss.detach()),
               "anchor500": float(observed_loss.detach()),
               "physics_500_1000": float(physical.detach()), "gradient_norm": norm}
        rows.append(row)
        print("HEAD_WARMUP", json.dumps(row), flush=True)
        if (index + 1) % 32 == 0 or index + 1 == args.head_warmup:
            calibrated = calibration_check(model, head, cached)
            save_json(args.output_dir / "head_calibration.json", calibrated)
            print("HEAD_CALIBRATION", index + 1, calibrated["mean_component_rmse"],
                  calibrated["maximum_component_rmse"], calibrated["passed"], flush=True)
            if args.require_calibration and calibrated["passed"]:
                break
    torch.save(head.state_dict(), args.output_dir / "shared_head.pt")
    save_json(args.output_dir / "head_warmup.json", {"rows": rows,
        "ode_frozen": True, "physics_anchor_ms": [750, 1000],
        "auxiliary_initial_state_labels": "train-only0ms template dictionary; no query full_init",
        "observed_physical_state_reference": str(args.observer_reference),
        "no_future_labels_after_ms": 1000})
    result = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    del model, head, cached, optimizer, loss, terms, physical, domain
    torch.cuda.empty_cache()
    return result, calibrated


def run_training(saved, dictionary, data, scaler, args, device, report):
    head_state, calibrated = warm_head(saved, dictionary, data, scaler, args, device)
    report["head_calibration"] = calibrated
    if args.require_calibration and not calibrated["passed"]:
        report["status"] = "failed_readout_calibration"
        save_json(args.output_dir / "report.json", report)
        return report
    baseline, _ = new_model(saved, dictionary, device)
    baseline.eval()
    report["baseline_short_validation"] = short_validation(baseline, data, scaler, device)
    del baseline
    torch.cuda.empty_cache()
    report.update(status="training", arms={}, holdout_truth_unsealed=False,
        selection_rule="near-window validation only; primary comparison is preregistered fixed final update",
        compute_budget_note="same cases/updates/labeled frames; physics arm additionally integrates to2000 and computes residuals")
    save_json(args.output_dir / "report.json", report)
    options = training_args(["--model", "pure", "--loss-nodes", "1024"])
    for name, value in saved.get("training_options", {}).items():
        setattr(options, name, value)
    options.loss_nodes = 1024
    nodes = torch.linspace(0, data["nodes"] - 1, args.physics_nodes, device=device).long()
    calibration_nodes = torch.linspace(0, data["nodes"] - 1, args.calibration_nodes, device=device).long()
    for arm in ("data", "physics"):
        set_seed(args.seed)
        model, head = new_model(saved, dictionary, device)
        head.load_state_dict(head_state)
        crn = CRNPhysics().to(device)
        optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": args.lr},
                                      {"params": head.parameters(), "lr": args.head_lr}],
                                      weight_decay=options.weight_decay)
        initial_short = short_validation(model, data, scaler, device)
        best = max(initial_short["summary"].values())
        best_update = 0
        torch.save(payload(saved, model, head, optimizer, args, 0, arm), args.output_dir / f"{arm}_near_best.pt")
        rows = []
        for index in range(args.updates):
            set_seed(args.seed + index)
            name, sample = TRAIN_CASES[index % len(TRAIN_CASES)]
            history, target = labeled_case(data, scaler, name, sample, device)
            reference = ionic_anchor(dictionary, history, scaler)
            observed_reference = observed_physical_anchor(args, name, sample, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            observed = perturb_history(history, options.history_noise)
            end = max(args.anchors_ms) if arm == "physics" else 1000
            prediction, states = roll_states(model, observed, data, end, [500, *args.anchors_ms], True)
            supervised, _ = field_loss(prediction, history, target, data["adjacency"], scaler, options)
            initial_loss = anchor_loss(model, head, history, reference, calibration_nodes,
                                       gate_loss=args.gate_anchor_loss)
            observed_loss = (anchor_loss(model, head, history, observed_reference, calibration_nodes,
                                         states[500], args.gate_anchor_loss)
                             if observed_reference is not None else initial_loss.new_zeros(()))
            terms = ([physical_terms(model, head, crn, state, data, nodes)
                      for absolute, state in states.items() if absolute > 1000]
                     if arm == "physics" else [])
            physics = torch.stack([item[0] for item in terms]).mean() if terms else supervised.new_zeros(())
            domain = torch.stack([item[1] for item in terms]).mean() if terms else supervised.new_zeros(())
            loss = (supervised + args.anchor_weight * (initial_loss + observed_loss)
                    + args.physics_weight * physics + domain)
            if not bool(torch.isfinite(loss)):
                report.update(status="failed_nonfinite", failed_arm=arm, failed_update=index + 1)
                save_json(args.output_dir / "report.json", report)
                return report
            loss.backward()
            model_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            head_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
            optimizer.step()
            torch.cuda.synchronize()
            row = {"update": index + 1, "batch": name, "sample": sample,
                   "supervised_loss": float(supervised.detach()), "anchor0_loss": float(initial_loss.detach()),
                   "anchor500_loss": float(observed_loss.detach()),
                   "physics_loss": float(physics.detach()), "domain_loss": float(domain.detach()),
                   "model_gradient_norm": model_norm, "head_gradient_norm": head_norm,
                   "seconds": time.perf_counter() - started,
                   "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "physics_statistics": [item[2] for item in terms]}
            rows.append(row)
            temporary = args.output_dir / f"{arm}_last.pt.tmp"
            torch.save(payload(saved, model, head, optimizer, args, index + 1, arm), temporary)
            temporary.replace(args.output_dir / f"{arm}_last.pt")
            print("TRAIN", arm, json.dumps(row), flush=True)
            del prediction, states, terms, loss, physics, domain, supervised, initial_loss, observed_loss
            del history, target, reference, observed_reference
            if (index + 1) % 4 == 0 or index + 1 == args.updates:
                short = short_validation(model, data, scaler, device)
                score = max(short["summary"].values())
                if score < best:
                    best, best_update = score, index + 1
                    torch.save(payload(saved, model, head, optimizer, args, index + 1, arm),
                               args.output_dir / f"{arm}_near_best.pt")
                save_json(args.output_dir / f"{arm}_short_{index + 1:03d}.json", short)
                print("NEAR_VALIDATION", arm, index + 1, json.dumps(short["summary"]), flush=True)
            report["arms"][arm] = {"steps": rows, "near_best_update": best_update, "near_best_score": best}
            save_json(args.output_dir / "report.json", report)
        del model, head, optimizer, crn
        torch.cuda.empty_cache()
    report.update(status="fixed_models_evaluating", holdout_truth_unsealed=True)
    save_json(args.output_dir / "report.json", report)
    models = [("parent", args.checkpoint)] + [(f"{arm}_{selection}", args.output_dir / f"{arm}_{selection}.pt")
                                             for arm in ("data", "physics") for selection in ("last", "near_best")]
    for name, path in models:
        current = torch.load(path, map_location="cpu", weights_only=False)
        model, _ = restore_model(current, device)
        result = evaluate(model, data, scaler, device, VAL_CASES)
        save_json(args.output_dir / f"{name}_holdout.json", result)
        report.setdefault("holdout", {})[name] = {"checkpoint_sha256": sha256(path),
            "cases": result["cases"], "summary": result["summary"],
            "model_seconds_mean": result["model_seconds_mean"]}
        save_json(args.output_dir / "report.json", report)
        del model, result, current
        torch.cuda.empty_cache()
    physical = report["holdout"]["physics_last"]["summary"]["1000-2000"]
    near = report["holdout"]["physics_last"]["summary"]["500-1000"]
    parent_near = report["holdout"]["parent"]["summary"]["500-1000"]
    report["accuracy_checks"] = {
        "late_both_case_mean_below_10pct": bool(physical["v_nrmse"] < .1 and physical["ca_nrmse"] < .1),
        "near_both_within_5pct_relative_of_parent": bool(
            near["v_nrmse"] <= 1.05 * parent_near["v_nrmse"]
            and near["ca_nrmse"] <= 1.05 * parent_near["ca_nrmse"]),
        "scope": "four validation cases, exploratory, not90test or indefinite-time verification"}
    report["status"] = "completed"
    return report


def run_companion_training(saved, dictionary, data, scaler, args, device, report):
    near_times, future_times = [750, 1000], list(args.anchors_ms)
    arms = ("near_physics", "future_physics")
    train_cases, val_cases = report["train_cases"], report["validation_cases"]
    options = training_args(["--model", "pure", "--loss-nodes", "1024"])
    for name, value in saved.get("training_options", {}).items():
        setattr(options, name, value)
    options.loss_nodes, options.history_noise = 1024, 0.
    nodes = torch.linspace(0, data["nodes"] - 1, args.physics_nodes, device=device).long()
    crn = CRNPhysics().to(device)
    stepper = (torch.compile(crn.companion_step, fullgraph=True, dynamic=False)
               if args.compile_companion else crn.companion_step)
    initial_cache, initial_rows = {}, []
    for name, sample in train_cases:
        history = case_history(data, scaler, name, sample, device)
        reference, selected, quality = companion_initialization(
            args, dictionary, history, scaler, crn, nodes, name, sample, stepper)
        initial_cache[(name, sample)] = (reference, selected)
        initial_rows.append({"case": [name, sample], **quality})
        print("COMPANION_INITIALIZATION", json.dumps(initial_rows[-1]), flush=True)
        if args.companion_initialization == "observed" and not quality["passed"]:
            save_json(args.output_dir / "companion_initialization.json", {"cases": initial_rows, "passed": False})
            report.update(status="failed_initialization", failed_case=[name, sample],
                          initialization_checks=initial_rows, holdout_truth_unsealed=False)
            save_json(args.output_dir / "report.json", report)
            return report
    del history
    initialization = {"mode": args.companion_initialization, "cases": initial_rows,
                      "cached_once_per_case": True, "observed_ms": [0, 500], "future_target_read": False}
    save_json(args.output_dir / "companion_initialization.json", initialization)
    q_source = ("train-only0ms dictionary, then observed0-500ms V/Ca forcing"
                if args.companion_initialization == "observed" else
                "train-only CRN observed-interval reference")
    report.update(status="training", arms={}, holdout_truth_unsealed=False,
        selection_rule="near-window validation only; primary comparison is fixed final update",
        companion_protocol={"history_noise": 0., "readout_head_used": False,
            "q500_source": q_source + "; no validation/test hidden inputs",
            "initialization": args.companion_initialization,
            "q_in_deployed_predictor": False, "companion_dt_ms": args.companion_dt_ms,
            "near_physics_ms": near_times, "future_physics_ms": future_times,
            "physics_weight_per_window": args.physics_weight, "residual_time_scale_ms": 10.,
            "loss": "smooth L1 beta1; near and future means added without diluting near term",
            "q_gradient": "full causal gradient; non-reentrant checkpoint; no detach",
            "updates_per_arm": args.updates},
        compute_budget_note="same cases/updates/labels and near physics; future arm adds long rollout, future residual and domain terms",
        initialization_checks=initialization,
        comparison_scope="dynamic-q/history-noise0 with declared initialization/cohort; no single-factor attribution against earlier cohorts or initialization")
    save_json(args.output_dir / "report.json", report)
    for arm in arms:
        set_seed(args.seed)
        model, _ = restore_model(saved, device)
        model.rhs_checkpoint, model.checkpoint_interval = False, 1
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=options.weight_decay)

        def save_current(filename, update):
            current = {**saved, "model_config": model.config(), "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "training_options": {**saved.get("training_options", {}), "history_noise": 0., "loss_nodes": 1024},
                "companion_trial": {"parent_sha256": report["parent_sha256"], "label_end_ms": 1000,
                    "companion_dt_ms": args.companion_dt_ms, "arm": arm, "updates": update,
                    "history_noise": 0., "physics_weight": args.physics_weight,
                    "near_physics_ms": near_times, "future_physics_ms": future_times if arm == "future_physics" else [],
                    "q500_reference": str(args.observer_reference),
                    "initialization": args.companion_initialization,
                    "train_cases": train_cases, "validation_cases": val_cases,
                    "deployed_predictor_requires_q": False}}
            temporary = args.output_dir / f"{filename}.tmp"
            torch.save(current, temporary)
            temporary.replace(args.output_dir / filename)

        initial_short = short_validation(model, data, scaler, device, cases=val_cases)
        report.setdefault("baseline_short_validation", initial_short)
        best, best_update = max(initial_short["summary"].values()), 0
        save_current(f"{arm}_near_best.pt", 0)
        rows = []
        anchors = near_times + (future_times if arm == "future_physics" else [])
        for index in range(args.updates):
            set_seed(args.seed + index)
            name, sample = train_cases[index % len(train_cases)]
            history, target = labeled_case(data, scaler, name, sample, device)
            reference, initial_is_selected = initial_cache[(name, sample)]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            prediction, states = companion_rollout(model, crn, history, reference, data, nodes,
                max(anchors), anchors, args.companion_dt_ms, True, stepper,
                initial_is_selected=initial_is_selected)
            supervised, _ = field_loss(prediction, history, target, data["adjacency"], scaler, options)
            near_terms = [companion_terms(model, crn, *states[t], data, nodes) for t in near_times]
            future_terms = ([companion_terms(model, crn, *states[t], data, nodes) for t in future_times]
                            if arm == "future_physics" else [])
            near_physics = torch.stack([item[0] for item in near_terms]).mean()
            near_domain = torch.stack([item[1] for item in near_terms]).mean()
            future_physics = (torch.stack([item[0] for item in future_terms]).mean()
                              if future_terms else supervised.new_zeros(()))
            future_domain = (torch.stack([item[1] for item in future_terms]).mean()
                             if future_terms else supervised.new_zeros(()))
            loss = (supervised + args.physics_weight * (near_physics + future_physics)
                    + near_domain + future_domain)
            if not bool(torch.isfinite(loss)):
                report.update(status="failed_nonfinite", failed_arm=arm, failed_update=index + 1)
                save_json(args.output_dir / "report.json", report)
                return report
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            optimizer.step()
            torch.cuda.synchronize()
            row = {"update": index + 1, "batch": name, "sample": sample,
                "supervised_loss": float(supervised.detach()), "near_physics_loss": float(near_physics.detach()),
                "future_physics_loss": float(future_physics.detach()), "near_domain_loss": float(near_domain.detach()),
                "future_domain_loss": float(future_domain.detach()), "model_gradient_norm": norm,
                "seconds_including_first_compile": time.perf_counter() - started,
                "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                "physics_statistics": [{"time_ms": t, **item[2]} for t, item in
                    zip(anchors, near_terms + future_terms)]}
            rows.append(row)
            save_current(f"{arm}_last.pt", index + 1)
            print("COMPANION_TRAIN", arm, json.dumps(row), flush=True)
            del prediction, states, near_terms, future_terms, loss, supervised, history, target, reference
            del near_physics, future_physics, near_domain, future_domain
            if (index + 1) % 4 == 0 or index + 1 == args.updates:
                short = short_validation(model, data, scaler, device, cases=val_cases)
                score = max(short["summary"].values())
                if score < best:
                    best, best_update = score, index + 1
                    save_current(f"{arm}_near_best.pt", index + 1)
                save_json(args.output_dir / f"{arm}_short_{index + 1:03d}.json", short)
                print("COMPANION_NEAR_VALIDATION", arm, index + 1, json.dumps(short["summary"]), flush=True)
            report["arms"][arm] = {"steps": rows, "near_best_update": best_update, "near_best_score": best}
            save_json(args.output_dir / "report.json", report)
        del model, optimizer
        torch.cuda.empty_cache()
    report.update(status="fixed_models_evaluating", holdout_truth_unsealed=True)
    save_json(args.output_dir / "report.json", report)
    models = [("parent", args.checkpoint)] + [(f"{arm}_{selection}", args.output_dir / f"{arm}_{selection}.pt")
                                             for arm in arms for selection in ("last", "near_best")]
    for name, path in models:
        current = torch.load(path, map_location="cpu", weights_only=False)
        model, _ = restore_model(current, device)
        result = evaluate(model, data, scaler, device, val_cases)
        save_json(args.output_dir / f"{name}_holdout.json", result)
        report.setdefault("holdout", {})[name] = {"checkpoint_sha256": sha256(path),
            "cases": result["cases"], "summary": result["summary"],
            "model_seconds_mean": result["model_seconds_mean"]}
        save_json(args.output_dir / "report.json", report)
        del model, result, current
        torch.cuda.empty_cache()
    parent_near = report["holdout"]["parent"]["summary"]["500-1000"]
    report["accuracy_checks"] = {}
    for arm in arms:
        summary = report["holdout"][f"{arm}_last"]["summary"]
        late, near = summary["1000-2000"], summary["500-1000"]
        report["accuracy_checks"][arm] = {
            "late_both_case_mean_below_10pct": bool(late["v_nrmse"] < .1 and late["ca_nrmse"] < .1),
            "near_both_within_5pct_relative_of_parent": bool(
                near["v_nrmse"] <= 1.05 * parent_near["v_nrmse"]
                and near["ca_nrmse"] <= 1.05 * parent_near["ca_nrmse"]),
            "scope": f"fixed final update, {len(val_cases)} validation cases; not90test or indefinite-time verification"}
    report["status"] = "completed"
    return report


def load_teacher_pool(args, data, scaler, device):
    members = {(path.name, sample) for path in data["train"]
               for sample in range(data["cache"].get(path).shape[0])}
    targets, records = {}, []
    for directory in args.teacher_dirs:
        report_path, artifact = directory / "report.json", directory / "teacher_trajectory.npz"
        source = json.loads(report_path.read_text(encoding="utf-8"))
        case = tuple(source["case"])
        row = {"directory": str(directory), "case": case, "report_sha256": sha256(report_path),
               "source_status": source["status"], "source_sha256": source["source_sha256"]}
        if source["status"] != "completed":
            row.update(passed=False, role="not_admitted")
            records.append(row)
            continue
        row.update(source_teacher_gate=source["teacher_quality_gate"], generation_seconds=source["seconds_total"],
                   generation_cpu_threads=source["environment"]["numba_threads"])
        near, late = (source["evaluation"]["summary"][window] for window in ("500-1000", "1000-2000"))
        events, f1 = late["activation"], late["activation"]["f1"]
        positive = events["true_events"] > 0 and f1 is not None and f1 >= .95
        quiet = events["true_events"] == 0 and events["predicted_events"] == 0
        role = "positive" if positive else "negative_control" if quiet else "not_admitted"
        initialization_mode = source["protocol"].get("past_mode", "observed")
        if initialization_mode == "replay":
            replay, reference = source["replay_past"], source["observer_reference"]
            initialization_checks = {"replay_past_passed": replay["passed"],
                "all_replay_steps_finite": replay["all_complete_step_endpoints_finite"],
                "replay_complete_endpoints": replay["checked_endpoints_including_initial"] == 25001,
                "replay_observation_frames": replay["frames"] == 251,
                "replay_window_both_below1pct": max(replay["window0_500_nrmse_V_Ca"]) < .01,
                "replay_frame500_both_below1pct": max(replay["frame500_nrmse_V_Ca"]) < .01,
                "observer_reference_checks": all(reference["checks"].values())}
            row.update(observer_original_teacher_gate=reference["original_teacher_gate_unchanged"],
                initialization_boundary="replay from dictionary hidden q0 and actual0ms fields, then actual500ms visible reset; no .005 bridge claim; observed A gate is preserved")
        else:
            observer = source.get("full_graph_observer", source.get("observed_interval_observer"))
            observer_finite = observer.get("all_complete_step_endpoints_finite", observer.get("all_full_step_endpoints_finite"))
            bridge = source["selected_q500_bridge"]
            initialization_checks = {"q500_bridge": bridge["passed"] and bridge["maximum_component_scaled_rmse"] <= .005,
                                     "all_observer_steps_finite": observer_finite}
        prediction = source["prediction"]
        prediction_finite = prediction.get("all_complete_step_endpoints_finite", prediction.get("all_full_step_endpoints_finite"))
        checks = {"train_member": case in members, "role_admitted": positive or quiet,
            "near_both_below1pct": near["v_nrmse"] < .01 and near["ca_nrmse"] < .01,
            "late_both_below1pct": late["v_nrmse"] < .01 and late["ca_nrmse"] < .01,
            "source_gate_preserved": source["teacher_quality_gate"]["passed"] if positive else not source["teacher_quality_gate"]["passed"],
            "all_future_steps_finite": prediction_finite,
            "source_npz_unchanged": source["checks"]["frozen_npz_unchanged_after_scoring"],
            "future_truth_not_in_predictor": not source["protocol"]["future_truth_used_for_prediction"],
            "query_full_init_not_read": not source["protocol"]["query_full_init_read"],
            "frozen_before_future_truth": not source["artifact"]["future_truth_read_before_freeze"],
            "normalization_matches": source["normalization"] == scaler.state_dict(),
            "dictionary_matches": source["dictionary_sha256"] == sha256(args.dictionary),
            "graph_matches": source["graph_sha256"] == sha256(args.graph),
            "npz_hash_matches": sha256(artifact) == source["artifact"]["sha256"]}
        checks.update(initialization_checks)
        row.update(role=role, checks=checks, npz_sha256=source["artifact"]["sha256"],
            initialization_mode=initialization_mode, initialization_checks=initialization_checks,
            late_activation=events, near_nrmse={key: near[key] for key in ("v_nrmse", "ca_nrmse")},
            late_nrmse={key: late[key] for key in ("v_nrmse", "ca_nrmse")},
            middle_nrmse={key: source["evaluation"]["summary"]["1000-1500"][key] for key in ("v_nrmse", "ca_nrmse")},
            registered_field_gate_margin=.01 - max(near["v_nrmse"], near["ca_nrmse"], late["v_nrmse"], late["ca_nrmse"]),
            graph_sha256=source["graph_sha256"], dictionary_sha256=source["dictionary_sha256"],
            selection_source=source.get("selection_boundary", "caller registration; train future development exposure"))
        if all(checks.values()):
            with np.load(artifact) as stored:
                field = stored["field"]
                checks.update(times_ms_match=bool(np.array_equal(stored["times_ms"], np.arange(502, 2001, 2))),
                    state_times_ms_match=bool(np.array_equal(stored["state_times_ms"], [500, 1000, 1500, 2000])),
                    finite_teacher_fields=bool(np.isfinite(field).all()), finite_saved_states=bool(np.isfinite(stored["state"]).all()))
            if all(checks.values()):
                targets[case] = torch.from_numpy(scaler.encode(field[249:])[None]).to(device)
        row["passed"] = bool(all(checks.values()))
        records.append(row)
    cases = [tuple(row["case"]) for row in records]
    checks = {"all_cases_admitted": all(row["passed"] for row in records),
              "at_least_one_positive": any(row["passed"] and row["role"] == "positive" for row in records),
              "distinct_cases": len(set(cases)) == len(cases)}
    return targets, {"cases": cases, "records": records, "checks": checks, "passed": all(checks.values()),
        "generation_cpu_seconds_complete_sources": sum(row["generation_seconds"] * row["generation_cpu_threads"]
                                                        for row in records if row["source_status"] == "completed"),
        "boundary": "known-equation targets and train dictionary prior; observed/replay initialization gates are distinct; case selection/teacher admission used train future metadata and scores; quiet source gate remains false; <1% field gates cover500-1000 and1000-2000, not every subwindow"}


def teacher_options(saved):
    options = training_args(["--model", "pure", "--loss-nodes", "1024"])
    for name, value in saved.get("training_options", {}).items():
        setattr(options, name, value)
    options.loss_nodes, options.history_noise = 1024, 0.
    return options


def teacher_loss(model, history, near_target, teacher, data, scaler, options):
    selected = loss_nodes(near_target, options.loss_nodes)
    prediction = model.rollout(history, data["coords"], data["adjacency"],
                               250 if teacher is None else 750, checkpoint_steps=True)
    near, _ = field_loss(prediction[:, :250], history, near_target, data["adjacency"], scaler, options,
                         selected_nodes=selected)
    future = (field_loss(prediction[:, 250:], prediction[:, 249:250], teacher[:, 1:], data["adjacency"],
                        scaler, options, target_anchor=teacher[:, :1], selected_nodes=selected)[0]
              if teacher is not None else near.new_zeros(()))
    return near + future, {"near_loss": float(near.detach()), "teacher_loss": float(future.detach()),
        "finite_prediction": bool(torch.isfinite(prediction).all())}


def save_teacher_checkpoint(path, saved, model, optimizer, options, report, arm, update, shadow=False):
    current = {**saved, "model_config": model.config(), "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_options": {**saved.get("training_options", {}), "history_noise": options.history_noise,
                             "loss_nodes": options.loss_nodes},
        "teacher_trial": {"parent_sha256": report["parent_sha256"], "arm": arm, "updates": update,
            "shadow_only": shadow, "protocol": report["teacher_protocol"], "teacher_pool": report["teacher_pool"],
            "train_cases": report["train_cases"], "validation_cases": report["validation_cases"]}}
    temporary = path.with_suffix(".tmp")
    torch.save(current, temporary)
    temporary.replace(path)


def run_teacher_preflight(saved, targets, data, scaler, args, device, report):
    case = next(tuple(row["case"]) for row in report["teacher_pool"]["records"] if row["role"] == "positive")
    set_seed(args.seed)
    model, _ = restore_model(saved, device)
    model.rhs_checkpoint, model.checkpoint_interval = False, 1
    options = teacher_options(saved)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=options.weight_decay)
    history, target = labeled_case(data, scaler, *case, device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loss, terms = teacher_loss(model, history, target, targets[case], data, scaler, options)
    if not bool(torch.isfinite(loss)) or not terms["finite_prediction"]:
        report.update(status="failed_teacher_preflight_loss", preflight={"case": case, **terms})
        return report
    loss.backward()
    finite_gradients = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
    if not finite_gradients:
        report.update(status="failed_teacher_preflight_gradient", preflight={"case": case, **terms, "finite_gradients": False})
        return report
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), options.grad_clip, error_if_nonfinite=True))
    optimizer.step()
    torch.cuda.synchronize()
    elapsed, peak = time.perf_counter() - started, torch.cuda.max_memory_allocated() / 1e9
    path = args.output_dir / "teacher_shadow_preflight.pt"
    save_teacher_checkpoint(path, saved, model, optimizer, options, report, "teacher", 1, shadow=True)
    del loss
    restored, _ = restore_model(torch.load(path, map_location="cpu", weights_only=False), device)
    checks = reload_metrics(model, restored, history, data["coords"], data["adjacency"])
    finite_weights = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    passed = checks["passed"] and finite_weights and norm > 0 and sha256(args.checkpoint) == report["parent_sha256"]
    report.update(status="completed" if passed else "failed_teacher_preflight_reload",
        preflight={"case": case, **terms, "finite_gradients": finite_gradients, "finite_weights": finite_weights,
            "gradient_norm": norm, "seconds_one_update": elapsed, "peak_allocated_gb": peak,
            "reload": checks, "shadow_sha256": sha256(path), "shadow_discard_for_training": True,
            "real_gt_end_ms": 1000, "real_future_truth_read": False, "passed": bool(passed),
            "total_seconds_including_reload": time.perf_counter() - started})
    save_json(args.output_dir / "teacher_preflight.json", report["preflight"])
    print("TEACHER_PREFLIGHT", json.dumps(report["preflight"]), flush=True)
    return report


def run_teacher_training(saved, targets, data, scaler, args, device, report):
    options = teacher_options(saved)
    train_cases, val_cases = [tuple(case) for case in report["train_cases"]], report["validation_cases"]
    arms = ("near_only", "teacher")
    report.update(status="training", arms={}, holdout_truth_unsealed=False,
        selection_rule="near validation only every4 updates including update0; primary comparison fixed last",
        compute_budget_note="same cases/updates/optimizer/near loss; teacher adds500-frame rollout/backward and target generation cost")
    for arm in arms:
        set_seed(args.seed)
        model, _ = restore_model(saved, device)
        model.rhs_checkpoint, model.checkpoint_interval = False, 1
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=options.weight_decay)

        def save_current(filename, update):
            save_teacher_checkpoint(args.output_dir / filename, saved, model, optimizer, options, report, arm, update)

        initial = short_validation(model, data, scaler, device, cases=val_cases)
        report.setdefault("baseline_short_validation", initial)
        best, best_update = max(initial["summary"].values()), 0
        save_current(f"{arm}_near_best.pt", 0)
        rows = []
        for index in range(args.updates):
            set_seed(args.seed + index)
            case = train_cases[index % len(train_cases)]
            history, target = labeled_case(data, scaler, *case, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            loss, terms = teacher_loss(model, history, target, targets[case] if arm == "teacher" else None,
                                       data, scaler, options)
            if not bool(torch.isfinite(loss)) or not terms["finite_prediction"]:
                report.update(status="failed_teacher_loss", failed_arm=arm, failed_update=index + 1)
                return report
            loss.backward()
            finite_gradients = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)
            if not finite_gradients:
                report.update(status="failed_teacher_gradient", failed_arm=arm, failed_update=index + 1)
                return report
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), options.grad_clip, error_if_nonfinite=True))
            optimizer.step()
            torch.cuda.synchronize()
            row = {"update": index + 1, "case": case, **terms, "gradient_norm": norm,
                   "seconds": time.perf_counter() - started, "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9}
            rows.append(row)
            save_current(f"{arm}_last.pt", index + 1)
            print("TEACHER_TRAIN", arm, json.dumps(row), flush=True)
            del loss, history, target
            if (index + 1) % 4 == 0 or index + 1 == args.updates:
                short = short_validation(model, data, scaler, device, cases=val_cases)
                score = max(short["summary"].values())
                if score < best:
                    best, best_update = score, index + 1
                    save_current(f"{arm}_near_best.pt", index + 1)
                save_json(args.output_dir / f"{arm}_short_{index + 1:03d}.json", short)
            report["arms"][arm] = {"steps": rows, "near_best_update": best_update, "near_best_score": best}
            save_json(args.output_dir / "report.json", report)
        del model, optimizer
        torch.cuda.empty_cache()
    models = [("parent", args.checkpoint)] + [(f"{arm}_{selection}", args.output_dir / f"{arm}_{selection}.pt")
                                             for arm in arms for selection in ("last", "near_best")]
    report["fixed_checkpoint_sha256"] = {name: sha256(path) for name, path in models}
    sources_frozen = report["fixed_checkpoint_sha256"]["parent"] == report["parent_sha256"] and all(sha256(Path(row["directory"]) / "report.json") == row["report_sha256"]
        and sha256(Path(row["directory"]) / "teacher_trajectory.npz") == row["npz_sha256"] for row in report["teacher_pool"]["records"])
    if not sources_frozen:
        report["status"] = "failed_teacher_source_changed"
        return report
    report.update(status="fixed_models_evaluating", holdout_truth_unsealed=True, teacher_sources_unchanged=True)
    save_json(args.output_dir / "report.json", report)
    for name, path in models:
        current = torch.load(path, map_location="cpu", weights_only=False)
        model, _ = restore_model(current, device)
        result = evaluate(model, data, scaler, device, val_cases)
        save_json(args.output_dir / f"{name}_holdout.json", result)
        report.setdefault("holdout", {})[name] = {"checkpoint_sha256": sha256(path), "cases": result["cases"],
            "summary": result["summary"], "model_seconds_mean": result["model_seconds_mean"]}
        save_json(args.output_dir / "report.json", report)
        del model, result, current
        torch.cuda.empty_cache()
    parent_near = report["holdout"]["parent"]["summary"]["500-1000"]
    report["accuracy_checks"] = {}
    for arm in arms:
        near, late = (report["holdout"][f"{arm}_last"]["summary"][window] for window in ("500-1000", "1000-2000"))
        report["accuracy_checks"][arm] = {"late_both_case_mean_below10pct": late["v_nrmse"] < .1 and late["ca_nrmse"] < .1,
            "near_both_within5pct_relative_parent": near["v_nrmse"] <= 1.05 * parent_near["v_nrmse"] and near["ca_nrmse"] <= 1.05 * parent_near["ca_nrmse"],
            "scope": "fixed final update,12val diagnostic; not90test, clinical identification or indefinite-horizon verification"}
    report["status"] = "completed"
    return report


def run_coupled_preflight(saved, data, scaler, args, device, *, fixed_generator_map=False):
    import csv
    import hashlib

    started = time.perf_counter()
    case = ["batch_012.npz", 7]
    parent_hash = sha256(args.checkpoint)
    reference_path, past_path = args.coupled_reference / "report.json", args.observer_reference / "report.json"
    reference, past = json.loads(reference_path.read_text()), json.loads(past_path.read_text())
    reference_hash, past_hash = sha256(reference_path), sha256(past_path)
    raw_path = args.observer_reference / "replay_state500.npz"
    model, _ = restore_model(saved, device)
    model.eval()
    model.rhs_checkpoint, model.checkpoint_interval = False, 1
    mode = model.memory_mode
    parents = {"multi": "d17208abbbe89444788c2466926525c0c84a9a1f3b1daa9df1929ef2ae64ad81",
               "none": "56bbf1831e77220847581cfd24bf0fee0713c5e96cd463becec3741ea98134f4"}
    crn = CRNPhysics().to(device)
    stepper = CoupledCRNStep(crn)
    head = torch.nn.Linear(2 + model.width + model.memory_dim, 1).to(device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    rows = []
    source_files = [Path(__file__).resolve()] + [(Path(__file__).resolve().parents[2] / name) for name in
        ("models/physics/crn_physics.py", "models/Pure_ODE/pure_ode.py", "models/common/trainer.py", "models/common/integrators.py", "configs/data_loader.py")]
    report = {"status": "running", "job_id": os.environ["SLURM_JOB_ID"], "case": case, "split": "train",
        "parent_sha256": parent_hash, "memory_mode": mode, "normalization": scaler.state_dict(), "observed_ms": [0, 500], "training_label_end_ms": 2000,
        "query_full_init_read": False, "future_truth_read": False, "shadow_cannot_be_training_parent": True,
        "arguments": {key: str(getattr(args, key)) for key in
            ("checkpoint", "data_dir", "dictionary", "graph", "observer_reference", "coupled_reference", "output_dir")},
        "source_sha256": {str(path): sha256(path) for path in source_files},
        "reference_report": {"path": str(reference_path), "sha256": reference_hash},
        "past_report": {"path": str(past_path), "sha256": past_hash, "source_sha256": past["source_sha256"]},
        "checks": {}, "protocol": {"physics_ms": [500, 520], "steps_ms": [.02, .01], "block_ms": .1,
            "operator": "physical V diffusion/clip, fixed gCaL ionic RK4, learned h/H Euler; visible NN tangent discarded",
            "q_source": "train52 template+actual0 then PDE replay0-500; actual500 V/Ca reset, no query hidden oracle",
            "development_exposure": "case and replay teacher were previously selected/audited using train future metadata/scores",
            "finite_domain_scope": "initial and .1ms block endpoints; exp-tail and last-substep preclip sampled every2ms; not all RK4 stages",
            "gradient_scope": "train502-520 supervised software check; encoded500 is a leaf, no backward through observation encoder",
            "budget": {"gpu": "single5090", "cpus": 4, "host_memory_GB": 64, "minutes": 15}}}

    def publish(status=None):
        if status is not None:
            report["status"] = status
        report["seconds_total"] = time.perf_counter() - started
        save_json(args.output_dir / "report.json", report)
        if rows:
            with (args.output_dir / "coupled_checks.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print("COUPLED_STAGE", report["status"], report["seconds_total"], flush=True)

    def gate(stage, checks):
        report["checks"][stage] = checks
        passed = all(checks.values())
        publish(stage if passed else "failed_" + stage)
        return passed

    if fixed_generator_map:
        report.update(math_contract="fixed_current_frozen_numba_dt002_plus_bounded_gCaL",
            A16_continuous_resolution_failed_retained=True, not_historical_source=True, not_accuracy_certification=True,
            weaker_estimand="fixed discrete map conformance, not a resolved continuous CRN trajectory",
            completion_scope="fixed-map component software chain only; descriptive20ms scores do not certify a teacher or accuracy")
        report["protocol"]["steps_ms"] = [.02]
    if not gate("reference_entry", {"completed": reference["status"] == "completed", "reference_checks": all(reference["checks"].values())}):
        return report
    if fixed_generator_map:
        certificate_path = args.coupled_reference / "resolution_certificate.json"
        certificate_hash = sha256(certificate_path)
        certificate = json.loads(certificate_path.read_text())
        report["resolution_context"] = {"path": str(certificate_path), "sha256": certificate_hash, "status": certificate["status"],
            "scope": certificate["scope"], "argument": certificate["argument"], "peaks": certificate["peaks"],
            "coarse_fine_assessment_this_mode": "not run in A17; A16 resolution FAILED and retained"}
        if not gate("resolution_certificate_source", {"fixed_certificate_sha": certificate_hash == "ff00b9b299a6737a4e339e0eda5e57c582680644271f9de44d6d4fdea881506e",
            "certified_incompatibility": certificate["status"] == "certified_incompatibility", "certificate_checks": all(certificate["checks"].values()),
            "same_reference_report": certificate["reference_report_sha256"] == reference_hash,
            "same_source_artifacts": certificate["source_artifacts"] == reference["artifacts"]}):
            return report
    artifacts = {key: Path(record["path"]) for key, record in reference["artifacts"].items()}
    paths = {path.name: path for path in data["train"]}
    batch = data["cache"].get(paths[case[0]])
    actual500 = batch.fields(case[1], 250, 251)[0]
    with np.load(raw_path) as stored:
        rebuilt_initial = stored["state_500"].copy()
    rebuilt_initial[:, [0, 18]] = actual500
    with np.load(args.graph) as stored:
        graph_coords = stored["coords"]
    sources = {"reference_artifact_sha": all(sha256(path) == reference["artifacts"][key]["sha256"] for key, path in artifacts.items()),
        "reference_stage_report_sha": all(sha256(record["path"]) == record["sha256"] for record in reference["stage_reports"].values()),
        "reference_inputs_sha": all(sha256(path) == digest for path, digest in reference["inputs"].items()),
        "reference_source_sha": all(sha256(path) == digest for path, digest in reference["source_sha256"].items()),
        "reference_case": reference["case"] == case, "past_case": past["case"] == case and past["status"] == "completed",
        "past_state_sha": sha256(raw_path) == past["replay_past"]["state500_before_visible_reset"]["sha256"] == reference["inputs"][str(raw_path)],
        "past_report_sha": past_hash == reference["inputs"][str(past_path)], "past_entry": past["replay_past"]["passed"],
        "graph_sha": sha256(args.graph) == past["graph_sha256"] == reference["inputs"][str(args.graph)],
        "dictionary_sha": sha256(args.dictionary) == past["dictionary_sha256"] == reference["inputs"][str(args.dictionary)],
        "normalization": scaler.state_dict() == past["normalization"] == Scaler().state_dict(),
        "coordinates": bool(np.array_equal(graph_coords, data["coords_physical"]) and np.array_equal(graph_coords, batch.array("x_uni")[case[1]])),
        "formal_parent": parent_hash == parents.get(mode), "pure_memory_semantics": model.model_type == "pure_graph_ode_v1",
        "initial_byte_sha": hashlib.sha256(rebuilt_initial.tobytes()).hexdigest() == reference["initial_sha256"]}
    if not gate("sources", sources):
        return report
    with np.load(artifacts["dt002"]) as stored:
        initial = stored["state_initial"].copy()
        times = stored["times_ms"].copy()
        references = {.02: torch.from_numpy(stored["state_dt002"].copy()).to(device)}
    with np.load(artifacts["dt001"]) as stored:
        fine_times = stored["times_ms"].copy()
        if not fixed_generator_map:
            references[.01] = torch.from_numpy(stored["state_dt001"].copy()).to(device)
    if not gate("reference_arrays", {"initial_matches": bool(np.array_equal(initial, rebuilt_initial)),
        "times": bool(np.array_equal(times, np.arange(502, 521, 2)) and np.array_equal(times, fine_times)),
        "finite": bool(np.isfinite(initial).all() and all(torch.isfinite(value).all() for value in references.values()))}):
        return report
    history = case_history(data, scaler, *case, device)
    with torch.no_grad():
        s500 = model.initial_state(history).detach()
    q500 = torch.from_numpy(initial).to(device)
    lap = load_physical_graph(args.graph, device)
    scales = norm_scales(device)
    report["norm_scales21"] = scales.cpu().tolist()
    if not gate("initial_states", {"finite": bool(torch.isfinite(s500).all() and torch.isfinite(q500).all()),
        "concentrations": bool((q500[:, [16, 17, 18, 19, 20]] > CONCENTRATION_FLOOR).all()),
        "gates": bool((q500[:, 1:16] >= -1e-5).all() and (q500[:, 1:16] <= 1. + 1e-5).all()),
        "observed500_field": torch.equal(model.field(s500)[0], torch.from_numpy(scaler.encode(actual500)).to(device))}):
        return report

    def compare(stage, actual, expected, scale, rms_limit, max_limit, labels=None):
        difference = (actual.detach().double().to(device) - expected.detach().double().to(device)) / scale
        flattened = difference.reshape(-1, difference.shape[-1])
        rms, maximum = flattened.square().mean(0).sqrt(), flattened.abs().amax(0)
        for index in range(len(rms)):
            rows.append({"stage": stage, "component": labels[index] if labels else str(index), "case": "batch012/s07", "split": "train",
                "graph_nodes": data["nodes"], "compared_values": len(flattened), "normalization_scale": float(scale[index]) if torch.is_tensor(scale) else float(scale),
                "rmse_normalized": float(rms[index]), "max_abs_normalized": float(maximum[index]),
                "rmse_upper": rms_limit, "maximum_upper": max_limit, "passed": bool(rms[index] <= rms_limit and maximum[index] <= max_limit)})
        return bool(torch.isfinite(difference).all() and (rms <= rms_limit).all() and (maximum <= max_limit).all())

    def hidden_compare(stage, first, second, rms_limit, max_limit):
        fine = compare(stage + "/h", first[..., :model.node_count, 2:].reshape(-1, 1), second[..., :model.node_count, 2:].reshape(-1, 1), 1., rms_limit, max_limit)
        regional = (compare(stage + "/H", first[..., model.node_count:, :model.memory_dim].reshape(-1, 1), second[..., model.node_count:, :model.memory_dim].reshape(-1, 1),
                            1., rms_limit, max_limit) if mode != "none" else True)
        return fine and regional

    def component_payload(state, q, at_ms, shadow=False):
        return {"model_config": model.config(), "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "closure_head_state_dict": {key: value.detach().cpu() for key, value in head.state_dict().items()},
            "state": state.detach().cpu(), "q": q.detach().cpu(), "time_ms": at_ms,
            "case": case, "normalization": scaler.state_dict(), "observed_ms": [0, 500], "parent_sha256": parent_hash, "shadow_only": shadow}

    def evolve(state, q, dt, label, start_ms=500, end_ms=520, gradients=False, save_midpoint=False):
        rollout_started = time.perf_counter()
        samples, states, domain, finite_blocks = [], [], [], 0
        substeps = round(.1 / dt)
        def block(current, physical):
            for substep in range(substeps):
                if substep == substeps - 1:
                    v = physical.detach()[:, :1]
                    preclip = v + dt * torch.sparse.mm(lap.to(dtype=v.dtype), v)
                    clip = torch.stack(((preclip.lt(-100.) | preclip.gt(50.)).float().mean(), preclip.min(), preclip.max()))
                current, physical, factor = stepper(model, current, physical, data["coords"], data["adjacency"], lap, dt, head)
            return current, physical, factor, clip
        for index in range(round((end_ms - start_ms) / .1)):
            state, q, factor, clip = (checkpoint(block, state, q, use_reentrant=False) if gradients else block(state, q))
            finite = bool(torch.isfinite(state).all() and torch.isfinite(q).all())
            concentrations = q[:, [16, 17, 18, 19, 20]]
            domain_ok = bool((concentrations > CONCENTRATION_FLOOR).all() and (q[:, 1:16] >= -1e-5).all() and (q[:, 1:16] <= 1. + 1e-5).all())
            if not finite or not domain_ok:
                report["rollout_failure"] = {"label": label, "time_ms": start_ms + (index + 1) * .1, "finite": finite, "physical_domain": domain_ok}
                publish("failed_rollout_domain")
                return None
            finite_blocks += 1
            if (index + 1) % 20 == 0:
                absolute = start_ms + (index + 1) / 10
                samples.append(q if gradients else q.detach().cpu())
                if not gradients:
                    states.append(state.detach().cpu())
                statistics = {key: float(value.detach()) for key, value in crn.domain_statistics(q.double(), factor.double()).items()}
                domain.append({"time_ms": absolute, **statistics, "gate_min": float(q[:, 1:16].min().detach()),
                    "gate_max": float(q[:, 1:16].max().detach()), "sampled_last_step_preclip_fraction": float(clip[0]),
                    "sampled_last_step_preclip_min_max_mv": [float(clip[1]), float(clip[2])],
                    "factor_min_max": [float(factor.min().detach()), float(factor.max().detach())]})
                print("COUPLED_FORWARD", label, absolute, flush=True)
                if save_midpoint and absolute == 510:
                    midpoint_path = args.output_dir / "active_state510.pt"
                    torch.save(component_payload(state, q, 510), midpoint_path)
                    report["state510"] = {"path": str(midpoint_path), "sha256": sha256(midpoint_path)}
        report.setdefault("rollouts", {})[label] = {"dt_ms": dt, "finite_block_endpoints": finite_blocks,
            "time_ms": [start_ms, end_ms], "domain_samples": domain,
            "seconds_including_checks_and_sample_copies": time.perf_counter() - rollout_started}
        return {"state": state, "q": q, "samples": torch.stack(samples),
                "states": torch.stack(states) if states else None}

    with torch.no_grad():
        single_s, single_q, _ = stepper(model, s500, q500, data["coords"], data["adjacency"], lap, .02, head)
        voltage = (q500[:, :1] + .02 * torch.sparse.mm(lap, q500[:, :1])).clamp(-100., 50.)
        ionic = torch.cat((voltage, q500[:, 1:]), -1).double()
        first = crn(ionic); second = crn(ionic + .01 * first); third = crn(ionic + .01 * second); fourth = crn(ionic + .02 * third)
        port = (ionic + (.02 / 6.) * (first + 2 * second + 2 * third + fourth)).float()
        changed = s500.clone(); changed[:, :model.node_count, 2:] += .01
        if mode != "none":
            changed[:, model.node_count:, :model.memory_dim] += .01
        _, perturbed_q, _ = stepper(model, changed, q500, data["coords"], data["adjacency"], lap, .02, head)
    if not gate("zero_single_step", {"same_port": torch.equal(single_q, port), "hidden_independence": torch.equal(single_q, perturbed_q)}):
        return report
    zero = {}
    with torch.no_grad():
        for dt in ((.02,) if fixed_generator_map else (.02, .01)):
            zero[dt] = evolve(s500, q500, dt, "zero" + str(dt))
            if zero[dt] is None:
                return report
            if not gate("numba" + str(dt), {"all21": compare("port_vs_numba" + str(dt), zero[dt]["samples"], references[dt], scales, 1e-4, .001)}):
                return report
        if not fixed_generator_map:
            resolution = {"physical21": compare("coarse_fine_q", zero[.02]["samples"], zero[.01]["samples"], scales, .001, .01),
                "learned_h_H": hidden_compare("coarse_fine", zero[.02]["states"], zero[.01]["states"], 1e-4, .001)}
    if not fixed_generator_map and not gate("resolution", resolution):
        return report
    with torch.no_grad():
        head.weight.copy_(1e-3 * torch.sin(torch.arange(head.in_features, device=device)).unsqueeze(0)); head.bias.zero_()
        active = evolve(s500, q500, .02, "active", save_midpoint=True)
        if active is None:
            return report
        feedback = ((active["samples"][..., [0, 18]] - zero[.02]["samples"][..., [0, 18]]).double() / scales.cpu()[[0, 18]]).square().mean().sqrt()
    if not gate("physical_feedback", {"nonzero": float(feedback) > 1e-10}):
        return report
    report["physical_feedback_rms_normalized"] = float(feedback)
    midpoint = torch.load(args.output_dir / "active_state510.pt", map_location=device, weights_only=False)
    if not gate("midpoint_sources", {"file_sha": sha256(args.output_dir / "active_state510.pt") == report["state510"]["sha256"],
        "case_time": midpoint["case"] == case and midpoint["time_ms"] == 510,
        "normalization": midpoint["normalization"] == scaler.state_dict(), "parent_sha": midpoint["parent_sha256"] == parent_hash,
        "model_tensors_equal": all(torch.equal(midpoint["model_state_dict"][key], value) for key, value in model.state_dict().items()),
        "head_tensors_equal": all(torch.equal(midpoint["closure_head_state_dict"][key], value) for key, value in head.state_dict().items()),
        "state_values_equal": torch.equal(midpoint["state"].cpu(), active["states"][4]),
        "q_values_equal": torch.equal(midpoint["q"].cpu(), active["samples"][4])}):
        return report
    with torch.no_grad():
        resumed = evolve(midpoint["state"], midpoint["q"], .02, "resumed", start_ms=510)
    if resumed is None:
        return report
    if not gate("resume", {"physical21": compare("resume_q", resumed["samples"], active["samples"][5:], scales, 1e-5, .001),
        "hidden": hidden_compare("resume", resumed["states"], active["states"][5:], 1e-5, .001)}):
        return report
    with torch.no_grad():
        current, pure = s500, []
        for _ in range(10):
            current = model.advance(current, data["coords"], data["adjacency"], 2.)
            pure.append(scaler.decode(model.field(current)[0].cpu().numpy()))
    prediction_path = args.output_dir / "coupled_predictions.npz"
    predictions = {"pure": np.stack(pure), "zero": zero[.02]["samples"].numpy()[..., [0, 18]], "active": active["samples"].numpy()[..., [0, 18]]}
    physical_arrays = {"zero_q_dt002": zero[.02]["samples"].numpy()}
    if .01 in zero:
        physical_arrays["zero_q_dt001"] = zero[.01]["samples"].numpy()
    physical_arrays["active_q"] = active["samples"].numpy()
    np.savez(prediction_path, times_ms=times, **predictions, **physical_arrays)
    prediction_hash = sha256(prediction_path)
    report["predictions"] = {"path": str(prediction_path), "sha256": prediction_hash, "truth_read_before_freeze": False}
    publish("predictions_frozen")
    if not gate("frozen_predictions", {"all_fields_finite": all(np.isfinite(values).all() for values in predictions.values())}):
        return report
    truth = batch.fields(case[1], 251, 261)
    report["future_truth_read"] = True
    report["descriptive_nrmse_V_Ca"] = {name: np.sqrt(np.mean(((values.astype(np.float64) - truth) / np.array([150., .0012])) ** 2, axis=(0, 1))).tolist() for name, values in predictions.items()}
    target = torch.from_numpy(truth).to(device)
    local = evolve(s500, q500, .02, "local_autograd", end_ms=502, gradients=True)
    if local is None:
        return report
    objective = (local["q"][:, [0, 18]].double() / scales[[0, 18]]).mean()
    analytic = float(torch.autograd.grad(objective, head.bias)[0])
    numerical_values = []
    for delta in (.01, -.01):
        with torch.no_grad():
            head.bias.fill_(delta)
            local_fd = evolve(s500, q500, .02, "local_fd" + str(delta), end_ms=502)
            if local_fd is None:
                return report
            numerical_values.append(float((local_fd["q"][:, [0, 18]].double() / scales[[0, 18]]).mean()))
    with torch.no_grad():
        head.bias.zero_()
    numerical = (numerical_values[0] - numerical_values[1]) / .02
    report["head_bias_fd"] = {"epsilon": .01, "analytic": analytic, "numerical": numerical, "absolute_error": abs(analytic - numerical)}
    if not gate("finite_difference", {"finite": bool(np.isfinite([analytic, numerical]).all()), "nonzero": analytic != 0. and numerical != 0.,
        "agreement": abs(analytic - numerical) <= 1e-8 + .05 * max(abs(analytic), abs(numerical))}):
        return report
    model.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    leaf = s500.detach().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats(device)
    train_started = time.perf_counter()
    training = evolve(leaf, q500, .02, "backward20ms", gradients=True)
    if training is None:
        return report
    loss = ((training["samples"][..., [0, 18]].double() - target.double()) / scales[[0, 18]]).square().mean()
    if not gate("supervised_loss", {"finite": bool(torch.isfinite(loss))}):
        return report
    loss.backward()
    torch.cuda.synchronize(device)
    def gradient(value):
        return {"present": value is not None, "finite": value is not None and bool(torch.isfinite(value).all()),
                "norm": float(value.norm()) if value is not None else None}
    gradients = {name: gradient(parameter.grad) for name, parameter in model.named_parameters()}
    report["gradients"] = {"model": gradients, "head": {name: gradient(parameter.grad) for name, parameter in head.named_parameters()},
        "initial_h": gradient(leaf.grad[:, :model.node_count, 2:] if leaf.grad is not None else None),
        "initial_H": gradient(leaf.grad[:, model.node_count:, :model.memory_dim] if leaf.grad is not None else None) if mode != "none" else "N/A"}
    report["backward"] = {"loss": float(loss.detach()), "seconds_forward_backward": time.perf_counter() - train_started,
        "peak_memory_GB": torch.cuda.max_memory_allocated(device) / 1e9, "history_encoder_in_graph": False}
    dynamic = [item for name, item in gradients.items() if name.startswith(("state_encoder", "hidden_head", "graph_layers"))]
    regional = [item for name, item in gradients.items() if name.startswith(("drive_net", "raw_tau", "raw_diffusion", "feedback_weight", "context_to_local"))]
    finite_nonzero = lambda item: item["finite"] and item["norm"] > 0.
    if not gate("gradients", {"all_present_finite": all(item["finite"] for item in gradients.values() if item["present"]),
        "dynamic_nonzero": any(map(finite_nonzero, dynamic)), "head_nonzero": all(map(finite_nonzero, report["gradients"]["head"].values())),
        "initial_h_nonzero": finite_nonzero(report["gradients"]["initial_h"]),
        "regional_nonzero": mode == "none" or any(map(finite_nonzero, regional)),
        "initial_H_nonzero": mode == "none" or finite_nonzero(report["gradients"]["initial_H"])}):
        return report
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": 1e-6}, {"params": head.parameters(), "lr": 1e-3}])
    optimizer.step()
    shadow_path = args.output_dir / "coupled_shadow.pt"
    torch.save(component_payload(training["state"], training["q"], 520, shadow=True), shadow_path)
    shadow = torch.load(shadow_path, map_location=device, weights_only=False)
    restored, _ = restore_model(shadow, device); restored.eval(); restored.rhs_checkpoint, restored.checkpoint_interval = False, 1
    restored_head = torch.nn.Linear(head.in_features, 1).to(device); restored_head.load_state_dict(shadow["closure_head_state_dict"])
    with torch.no_grad():
        expected_s, expected_q, _ = stepper(model, training["state"].detach(), training["q"].detach(), data["coords"], data["adjacency"], lap, .02, head)
        actual_s, actual_q, _ = stepper(restored, shadow["state"], shadow["q"], data["coords"], data["adjacency"], lap, .02, restored_head)
    report["shadow"] = {"path": str(shadow_path), "sha256": sha256(shadow_path), "updates": 1, "learning_rates_model_head": [1e-6, 1e-3],
        "state_origin": "pre-update20ms trajectory; updated weights only used for serialization check", "cannot_be_training_parent": True}
    if not gate("shadow_reload", {"q": compare("shadow_q", actual_q, expected_q, scales, 1e-5, .001),
        "hidden": hidden_compare("shadow", actual_s, expected_s, 1e-5, .001),
        "model_tensors_equal": all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items()),
        "head_tensors_equal": all(torch.equal(value, restored_head.state_dict()[key]) for key, value in head.state_dict().items()),
        "normalization": shadow["normalization"] == scaler.state_dict(), "case_time": shadow["case"] == case and shadow["time_ms"] == 520}):
        return report
    if fixed_generator_map and not gate("resolution_certificate_unchanged", {"sha256": sha256(certificate_path) == certificate_hash}):
        return report
    if not gate("frozen_sources", {"parent_unchanged": sha256(args.checkpoint) == parent_hash,
        "predictions_unchanged": sha256(prediction_path) == prediction_hash, "reference_report_unchanged": sha256(reference_path) == reference_hash,
        "reference_artifacts_unchanged": all(sha256(path) == reference["artifacts"][key]["sha256"] for key, path in artifacts.items()),
        "reference_stage_reports_unchanged": all(sha256(record["path"]) == record["sha256"] for record in reference["stage_reports"].values()),
        "past_report_unchanged": sha256(past_path) == past_hash,
        "source_files_unchanged": all(sha256(path) == digest for path, digest in report["source_sha256"].items())}):
        return report
    publish("completed")
    return report


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        print("Project execution requires server254 Slurm", file=sys.stderr)
        return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "train", "companion-preflight", "companion-train", "teacher-preflight", "teacher-train", "coupled-preflight", "generator-map-preflight"), default="preflight")
    parser.add_argument("--coupled-reference", type=Path)
    parser.add_argument("--teacher-dirs", type=Path, nargs="+")
    parser.add_argument("--companion-dt-ms", type=float, default=.1)
    parser.add_argument("--compile-companion", action="store_true")
    parser.add_argument("--companion-initialization", choices=("reference", "observed"), default="reference")
    parser.add_argument("--train-case-count", type=int)
    parser.add_argument("--val-case-count", type=int)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--observer-reference", type=Path)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--head-warmup", type=int, default=32)
    parser.add_argument("--warm-lr", type=float)
    parser.add_argument("--gate-anchor-loss", choices=("mse", "bce"), default="mse")
    parser.add_argument("--calibration-nodes", type=int, default=128)
    parser.add_argument("--require-calibration", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--physics-weight", type=float, default=.001)
    parser.add_argument("--anchor-weight", type=float, default=.01)
    parser.add_argument("--physics-nodes", type=int, default=128)
    parser.add_argument("--anchors-ms", type=int, nargs="+", default=[1250, 1500, 1750, 2000])
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    scaler = Scaler.from_state_dict(saved["normalization"])
    with np.load(args.dictionary) as stored:
        dictionary = {name: stored[name].copy() for name in ("observed_keys", "full_state")}
    data = load_data(args.data_dir, device)
    if args.mode in ("coupled-preflight", "generator-map-preflight"):
        report = run_coupled_preflight(saved, data, scaler, args, device, fixed_generator_map=args.mode == "generator-map-preflight")
        data["cache"].close()
        return 0 if report["status"] == "completed" else 1
    is_companion = args.mode in ("companion-preflight", "companion-train")
    is_teacher = args.mode in ("teacher-preflight", "teacher-train")
    train_cases = (cohort_cases(data, "train", args.train_case_count, 20261107, TRAIN_CASES)
                   if is_companion else list(TRAIN_CASES))
    val_cases = (cohort_cases(data, "val", args.val_case_count, 2026110701, VAL_CASES)
                 if is_companion else list(VAL_CASES))
    if is_teacher:
        val_cases = cohort_cases(data, "val", 12, 2026110701, VAL_CASES)
    data["companion_train_cases"] = train_cases
    report = {"status": "running", "job_id": os.environ["SLURM_JOB_ID"],
              "parent_sha256": sha256(args.checkpoint), "label_end_ms": 1000,
              "observed_ms": [0, 500], "future_truth_enters_prediction": False,
              "initial_dictionary_sha256": sha256(args.dictionary), "train_cases": train_cases,
              "validation_cases": val_cases, "arguments": {key: str(value) if isinstance(value, Path) else value
                                                            for key, value in vars(args).items()},
              "cohort_selection": {"companion_modes_only": True, "train_seed": 20261107, "val_seed": 2026110701,
                  "train_method": ("filename/sample-count metadata, uniform without replacement"
                                   if is_companion and args.train_case_count is not None else "legacy fixed cases"),
                  "val_method": ("filename/sample-count metadata, uniform without replacement"
                                 if is_companion and args.val_case_count is not None else "legacy fixed cases"),
                  "future_labels_used_for_case_selection": False,
                  "interpretation": "initialization/cohort is a joint mechanism; limited coverage/overfitting is a hypothesis"},
              "environment": {"torch": torch.__version__, "numpy": np.__version__,
                              "gpu": torch.cuda.get_device_name(), "torch_threads": torch.get_num_threads()},
              "source_sha256": {str(Path(__file__)): sha256(Path(__file__)),
                                "crn_physics.py": sha256((Path(__file__).resolve().parents[2] / "models/physics/crn_physics.py"))}}
    if is_teacher:
        report["arguments"]["teacher_dirs"] = [str(path) for path in args.teacher_dirs]
        targets, pool = load_teacher_pool(args, data, scaler, device)
        report.update(teacher_pool=pool, train_cases=pool["cases"], memory_mode=saved["model_config"]["memory_mode"],
            teacher_protocol={"real_gt_end_ms": 1000, "teacher_target_end_ms": 2000, "teacher_target_ms": [1002, 2000],
                "observed_ms": [0, 500], "checkpoint_selection_end_ms": 1000, "history_noise": 0., "loss_nodes": 1024,
                "loss": "same inherited near field_loss + teacher late field_loss",
                "late_loss_boundary": "history=pred1000, target_anchor=teacher1000; neither teacher anchor nor future enters dynamics",
                "near_and_teacher_weight": 1., "updates_per_arm": args.updates, "learning_rate": args.lr,
                "budget_minutes": 10 if args.mode == "teacher-preflight" else 45,
                "train_future_development_exposure": True, "teacher_supervision_is_additional": True,
                "test_run": False, "shadow_cannot_be_training_parent": True},
            cohort_selection={"train_method": "frozen admitted teacher cases; source metadata and train future scores used",
                "val_method": "filename/sample-count metadata, uniform without replacement", "val_seed": 2026110701,
                "train_future_development_exposure": True, "validation_future_used_for_selection": False})
        for relative in ("models/Pure_ODE/pure_ode.py", "models/common/trainer.py", "models/common/long_horizon.py", "models/common/integrators.py",
                         "configs/data_loader.py", "configs/metrics.py", "configs/default_config.py"):
            source = (Path(__file__).resolve().parents[2] / relative)
            report["source_sha256"][str(source)] = sha256(source)
        report["parent_is_not_shadow_preflight"] = not saved.get("teacher_trial", {}).get("shadow_only", False)
        save_json(args.output_dir / "report.json", report)
        if not pool["passed"] or not report["parent_is_not_shadow_preflight"]:
            report["status"] = "failed_teacher_pool_or_parent"
        elif args.mode == "teacher-preflight":
            report = run_teacher_preflight(saved, targets, data, scaler, args, device, report)
        else:
            report = run_teacher_training(saved, targets, data, scaler, args, device, report)
        data["cache"].close()
        save_json(args.output_dir / "report.json", report)
        return 0 if report["status"] == "completed" else 1
    if args.observer_reference is not None and not (is_companion and args.companion_initialization == "observed"):
        reference_report = json.loads((args.observer_reference / "report.json").read_text())
        report["observer_reference"] = {"maximum_time_ms": 500, "dtype": "float64 reference integration, float32 saved state",
            "report_sha256": sha256(args.observer_reference / "report.json"),
            "states_sha256": {f"{name}/s{sample:02d}": sha256(args.observer_reference /
                f"{name[:-4].replace('_', '')}_s{sample:02d}.npz") for name, sample in train_cases},
            "observation_frame500_nrmse_guard": .01,
            "observation_guard_passed": all(row["finite_state"] and max(row["frame500_nrmse"]) < .01
                                            for row in reference_report["cases"]),
            "scope": "known-CRN train-state auxiliary targets within observed interval; no future labels or validation full_init"}
        if not report["observer_reference"]["observation_guard_passed"]:
            report["status"] = "failed_observation_reference"
            save_json(args.output_dir / "report.json", report)
            print("OBSERVATION_REFERENCE_GUARD_FAILED", flush=True)
            return 1
    save_json(args.output_dir / "report.json", report)
    if args.mode in ("preflight", "companion-preflight"):
        rhs = reference_checks(args, dictionary, device)
        if not rhs["passed"]:
            report.update(status="failed_rhs", rhs=rhs)
            save_json(args.output_dir / "report.json", report)
            return 1
        if args.graph is None:
            args.graph = args.output_dir / "generator_graph.npz"
    data["physical_laplacian"] = load_physical_graph(args.graph, device)
    if args.mode == "companion-preflight":
        real = run_companion_preflight(saved, dictionary, data, scaler, args, device)
        report.update(status="completed" if real["passed"] else "failed_companion", rhs=rhs, real=real)
    elif args.mode == "preflight":
        chain = chain_checks(saved, dictionary, data, scaler, args, device)
        torch.cuda.empty_cache()
        if not chain["passed"]:
            report.update(status="failed_chain", chain=chain)
            save_json(args.output_dir / "report.json", report)
            return 1
        real = run_preflight(saved, dictionary, data, scaler, args, device)
        report.update(status="completed" if real["passed"] else "failed_real", rhs=rhs, chain=chain, real=real)
    elif args.mode == "companion-train":
        report = run_companion_training(saved, dictionary, data, scaler, args, device, report)
    else:
        report = run_training(saved, dictionary, data, scaler, args, device, report)
    data["cache"].close()
    save_json(args.output_dir / "report.json", report)
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
