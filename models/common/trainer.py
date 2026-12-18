# 基础训练：建模型、存取 checkpoint、训练损失 field_loss、验证，以及训练主循环 train。
import json
import math
import time

import numpy as np
import torch

from configs.default_config import DT_MS, OBSERVED_END, OPTION_NAMES, POLICY, SCHEDULE_NAMES
from models.AR.ar_ode import GraphMemoryODE, ReferenceOperator, SpatialMemoryODE
from models.AR.ar_ode import MODELS as AR_MODELS
from configs.data_loader import Scaler, save_json, set_seed, sha256
from models.common.graph_ode import coarse_geometry, graph_mean
from configs.metrics import aggregate_metrics, fmt, forecast_tensors, measure_forecast, threshold_of, validation_score
from models.Pure_ODE.pure_ode import MODELS as PURE_MODELS
from models.Pure_ODE.pure_ode import PureGraphODE

MODELS = {**AR_MODELS, **PURE_MODELS}


# ----------------------------------------------------------------------------- checkpoints

def build_model(config):
    return MODELS[config["model_type"]](**{key: value for key, value in config.items() if key != "model_type"})


def fresh_model(args, data, device):
    geometry = (coarse_geometry(data["coords_physical"], data["adjacency"], args.region_bins)
                if args.global_memory != "none" else None)
    model = PureGraphODE(node_count=data["nodes"], region_count=len(geometry["counts"]) if geometry else 0,
                         width=args.width, graph_layers=args.graph_layers, history_steps=args.history_steps,
                         step_ms=args.ode_step_ms, memory_mode=args.global_memory,
                         memory_dim=args.memory_dim, memory_constraint=args.memory_constraint,
                         solver=args.ode_solver, checkpoint_interval=args.ode_checkpoint_interval,
                         rhs_checkpoint=args.ode_rhs_checkpoint).to(device)
    if geometry is not None:
        model.set_geometry(geometry)
    model.initialization = {"kind": "scratch_direct_vector_field", "seed": args.seed,
                            "pretrained_weights": False, "ar_step_operator": False}
    return model


def restore_model(saved, device):
    model = build_model(saved["model_config"]).to(device)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    if saved.get("initialization") is not None:
        model.initialization = dict(saved["initialization"])
    return model, {**POLICY, **saved.get("policy", {})}


def load_checkpoint(path, device):
    saved = torch.load(path, map_location=device, weights_only=False)
    model, policy = restore_model(saved, device)
    model.eval()
    return model, Scaler.from_state_dict(saved["normalization"]), policy


def checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best, supervision_end, schedule, options):
    return {
        "format_version": 2, "model_type": model.model_type, "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
        "model_config": model.config(), "normalization": scaler.state_dict(), "epoch": epoch, "best_validation": best,
        "supervision_end_ms": supervision_end * DT_MS, "training_observation_end_ms": OBSERVED_END * DT_MS,
        "policy": dict(POLICY), "training_schedule": schedule, "training_options": options, "pca": None,
        **({"initialization": model.initialization} if hasattr(model, "initialization") else {}),
    }


# ----------------------------------------------------------------------------- training

def training_batch(data, scaler, rng, batch_size, rollout_steps, supervision_end, observed_end=OBSERVED_END):
    """Random history prefix ending at t0 <= 500 ms (half the time exactly 500 ms) and the following rollout_steps frames."""
    anchor_max = min(supervision_end - rollout_steps, observed_end)
    t0 = anchor_max if rng.random() < 0.5 else int(rng.integers(0, anchor_max + 1))
    histories, targets = [], []
    for _ in range(batch_size):
        batch = data["cache"].get(data["train"][int(rng.integers(len(data["train"])))])
        values = scaler.encode(batch.fields(int(rng.integers(batch.shape[0])), 0, t0 + rollout_steps + 1))
        histories.append(values[: t0 + 1])
        targets.append(values[t0 + 1 :])
    return np.stack(histories).astype(np.float32), np.stack(targets).astype(np.float32), t0


def epoch_rollouts(args, epoch, rng):
    cap = max(1, math.ceil(args.unroll_steps * min(1.0, (epoch + 1) / max(1, args.warmup_epochs))))
    lengths = [step for step in (args.mixed_unroll_steps or []) if step <= cap] or [cap]
    plan = np.resize(np.array(lengths, dtype=np.int64), args.steps_per_epoch)
    if len(lengths) > 1:
        rng.shuffle(plan)
    return plan


def perturb_history(history, noise_scale):
    if not noise_scale:
        return history
    noise = torch.randn_like(history) * noise_scale
    noise[:, -1] = 0
    return history + noise


def loss_nodes(target, count):
    nodes = target.shape[2]
    return slice(None) if count <= 0 or count >= nodes else torch.randperm(nodes, device=target.device)[:count]


def focused_loss(error, activity, horizon, dynamic_weight):
    base = error.mean(dim=(0, 2))
    event = (error * activity).sum(dim=(0, 2)) / (activity.sum(dim=(0, 2)) + 1e-12)
    return ((base + dynamic_weight * event) * horizon).sum() / horizon.sum()


def field_loss(prediction, history, target, adjacency, scaler, args, target_anchor=None, selected_nodes=None):
    """state + delta + spatial + activation + event + negative-Ca terms on a random node subset."""
    selected = loss_nodes(target, args.loss_nodes) if selected_nodes is None else selected_nodes
    pred, true = prediction[:, :, selected], target[:, :, selected]
    pred_previous = torch.cat((history[:, -1:, selected], pred[:, :-1]), dim=1)
    true_anchor = history[:, -1:] if target_anchor is None else target_anchor
    true_previous = torch.cat((true_anchor[:, :, selected], true[:, :-1]), dim=1)
    true_delta = true - true_previous
    activity = torch.maximum(true_delta[..., 0].abs() / 0.05, true_delta[..., 1].abs() / 0.02).clamp(max=1.0)
    horizon = torch.linspace(1.0, 2.0, target.shape[1], device=target.device, dtype=target.dtype)

    state = focused_loss((pred - true).square().mean(-1), activity, horizon, args.dynamic_weight)
    delta = focused_loss(((pred - pred_previous) - true_delta).square().mean(-1), activity, horizon, args.dynamic_weight)
    batch, steps, nodes, channels = prediction.shape
    pred_neighbor = graph_mean(prediction.reshape(batch * steps, nodes, channels), adjacency).reshape_as(prediction)
    true_neighbor = graph_mean(target.reshape(batch * steps, nodes, channels), adjacency).reshape_as(target)
    spatial_error = ((prediction - pred_neighbor)[:, :, selected] - (target - true_neighbor)[:, :, selected]).square().mean(-1)
    spatial = focused_loss(spatial_error, activity, horizon, args.dynamic_weight)

    threshold, temperature = threshold_of(scaler), 5.0 / scaler.scale[0]
    pred_active = torch.sigmoid((pred[..., 0] - threshold) / temperature)
    true_active = torch.sigmoid((true[..., 0] - threshold) / temperature)
    if args.activation_loss == "bce":
        activation_error = torch.nn.functional.binary_cross_entropy_with_logits(
            (pred[..., 0] - threshold) / temperature, true_active, reduction="none")
    else:
        activation_error = (pred_active - true_active).square()
    activation = (activation_error.mean(dim=(0, 2)) * horizon).sum() / horizon.sum()

    anchor_active = torch.sigmoid((history[:, -1:, selected, 0] - threshold) / temperature)
    true_anchor_active = (anchor_active if target_anchor is None else
                          torch.sigmoid((true_anchor[:, :, selected, 0] - threshold) / temperature))
    pred_change = torch.diff(torch.cat((anchor_active, pred_active), dim=1), dim=1)
    true_change = torch.diff(torch.cat((true_anchor_active, true_active), dim=1), dim=1)
    if getattr(args, "event_loss", "split") == "signed":
        event_error = (pred_change - true_change).square()
    else:
        event_error = ((torch.relu(pred_change) - torch.relu(true_change)).square()
                       + (torch.relu(-pred_change) - torch.relu(-true_change)).square())
    event = (event_error * horizon[None, :, None]).sum() / ((true_change.abs() * horizon[None, :, None]).sum() + 1.0)
    outside = args.negative_ca_weight * torch.relu(-pred[..., 1]).square().mean()

    total = (state + args.delta_weight * delta + args.spatial_weight * spatial
             + args.activation_weight * activation + outside + args.event_weight * event)
    parts = {"total": total, "state": state, "delta": delta, "spatial": spatial, "activation": activation,
             "range": outside, "event": event}
    return total, {name: float(value.detach()) for name, value in parts.items()}


@torch.no_grad()
def validate(model, data, scaler, device, cases, seed):
    model.eval()
    rng = np.random.default_rng(seed + 1000)
    items = []
    for index in range(cases):
        batch = data["cache"].get(data["val"][index % len(data["val"])])
        sample = int(rng.integers(batch.shape[0]))
        items.append(measure_forecast(*forecast_tensors(model, batch, sample, data, scaler, device), scaler))
    return aggregate_metrics(items)


def resolve_settings(args, saved, key, names):
    """A resumed run keeps the schedule/options stored in its checkpoint; otherwise the command line applies."""
    stored = (saved or {}).get(key) or {}
    if stored and key == "training_options":
        stored = {"activation_loss": "squared", **stored}
    if saved is not None and key == "training_options":
        stored = {"event_loss": "split", **stored}
    values = {name: stored.get(name, getattr(args, "event_loss", "split") if name == "event_loss"
                              else getattr(args, name)) for name in names}
    for name, value in values.items():
        setattr(args, name, value)
    return values


def start_graph_memory(args, data, device, saved, initial):
    source = saved or initial
    scaler = Scaler.from_state_dict(source["normalization"]) if source else Scaler()
    if source:
        model, _ = restore_model(source, device)
    else:
        config = ReferenceOperator(history_steps=args.history_steps, width=args.width, graph_layers=args.graph_layers).config()
        model = GraphMemoryODE(config, step_ms=args.ode_step_ms).to(device)
        model.initialization = {"kind": "scratch", "seed": args.seed, "pretrained_weights": False}
    if initial:
        model.backbone.history_steps = args.history_steps
        model.initialization = {"checkpoint": str(args.init_checkpoint.resolve()), "checkpoint_sha256": sha256(args.init_checkpoint),
                                "parent": initial.get("initialization"), "optimizer_reset": True}
    if args.global_memory != "none" and model.model_type != "spatial_memory_ode_v1":
        geometry = coarse_geometry(data["coords_physical"], data["adjacency"], args.region_bins)
        reference = model
        # Match the added branch's initialization across pretrained/scratch controls.
        set_seed(args.seed)
        model = SpatialMemoryODE(reference.backbone.config(), data["nodes"], len(geometry["counts"]),
                                 args.global_memory, args.memory_dim, args.memory_constraint, args.ode_step_ms).to(device)
        model.backbone.load_state_dict(reference.backbone.state_dict(), strict=True)
        model.raw_memory_tau.data.copy_(reference.raw_memory_tau.data)
        model.set_geometry(geometry)
        if hasattr(reference, "initialization"):
            model.initialization = reference.initialization
    return model, scaler


def start_direct(args, data, device, saved):
    scaler = Scaler.from_state_dict(saved["normalization"]) if saved else Scaler()
    return (restore_model(saved, device)[0] if saved else fresh_model(args, data, device)), scaler


def train(args, data, device):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    direct = args.family == "direct"
    if direct and not args.resume and any(args.output_dir.glob("*.pt")):
        print("Training weights already exist; resume explicitly or choose a new output directory")
        return 1
    initial = torch.load(args.init_checkpoint, map_location=device, weights_only=False) if args.init_checkpoint else None
    saved = torch.load(args.resume, map_location=device, weights_only=False) if args.resume else None
    supervision_end = int(round((saved["supervision_end_ms"] if saved else args.supervision_end_ms) / DT_MS))
    schedule = resolve_settings(args, saved, "training_schedule", SCHEDULE_NAMES)
    options = resolve_settings(args, saved, "training_options", OPTION_NAMES)
    model, scaler = (start_direct(args, data, device, saved) if direct
                     else start_graph_memory(args, data, device, saved, initial))
    if args.paired_seed:
        # Architecture initialization must not change the paired data/noise/node sampling streams.
        set_seed(args.seed)
    print(f"supervision ends at {supervision_end * DT_MS:g} ms | schedule {json.dumps(schedule)} | options {json.dumps(options)}")
    print(f"model config: {json.dumps(model.config(), sort_keys=True)} | parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, args.epochs), eta_min=args.lr * 0.05)
    start_epoch, best, log = 0, float("inf"), []
    if saved:
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        start_epoch, best = int(saved["epoch"]) + 1, float(saved.get("best_validation", best))
        log_path = args.output_dir / "training_log.json"
        log = json.loads(log_path.read_text(encoding="utf-8"))[:start_epoch] if log_path.exists() else []
        print(f"resumed from epoch {start_epoch}")
    else:
        torch.save(checkpoint_payload(model, optimizer, scheduler, scaler, -1, best, supervision_end, schedule, options),
                   args.output_dir / "initial.pt")

    rng = np.random.default_rng(args.seed)
    validation_seed = args.seed if args.validation_seed is None else args.validation_seed
    training_started = time.monotonic()
    total_updates = int(log[-1].get("total_updates", start_epoch * args.steps_per_epoch)) if log else start_epoch * args.steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        model.train()
        plan = epoch_rollouts(args, epoch, rng)
        totals = {name: 0.0 for name in ("total", "state", "delta", "spatial", "activation", "range", "event", "memory_penalty")}
        anchors, started = [], time.time()
        for rollout_steps in plan.tolist():
            history_np, target_np, t0 = training_batch(data, scaler, rng, args.batch_size, rollout_steps, supervision_end)
            anchors.append(t0)
            history = torch.from_numpy(history_np).to(device)
            target = torch.from_numpy(target_np).to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model.rollout(perturb_history(history, args.history_noise), data["coords"], data["adjacency"],
                                       target.shape[1], checkpoint_steps=args.checkpoint_steps)
            loss, parts = field_loss(prediction, history, target, data["adjacency"], scaler, args)
            parts["memory_penalty"] = 0.0
            if hasattr(model, "regularization"):
                penalty = model.regularization()
                loss = loss + args.lipschitz_weight * penalty
                parts["total"] = float(loss.detach())
                parts["memory_penalty"] = float(penalty.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            total_updates += 1
            for name in totals:
                totals[name] += parts[name]
        scheduler.step()
        lengths, counts = np.unique(plan, return_counts=True)
        record = {"epoch": epoch, "unroll_steps": int(lengths.max()), "unroll_steps_mean": float(plan.mean()),
                  "unroll_step_counts": {str(int(s)): int(c) for s, c in zip(lengths, counts)},
                  "t0_range_ms": [min(anchors) * DT_MS, max(anchors) * DT_MS], "seconds": time.time() - started,
                  "train": {name: value / args.steps_per_epoch for name, value in totals.items()}}
        record["total_updates"] = total_updates
        if getattr(model, "memory_mode", "none") != "none":
            raw_bound = model.feedback_bound().detach()
            record["raw_feedback_matrix_bound"] = raw_bound.cpu().tolist()
            effective = raw_bound / raw_bound.clamp_min(1.0) if model.memory_constraint == "hard" else raw_bound
            record["effective_feedback_matrix_bound"] = effective.cpu().tolist()
            record["memory_tau_ms"] = model.rates()[0].reciprocal().detach().cpu().tolist()
            record["memory_diffusion_per_ms"] = model.rates()[1].detach().cpu().tolist()
            record["memory_readout_norm"] = float(model.context_to_local.weight.detach().norm())
            record["memory_constraint"] = model.memory_constraint
        validation = None
        if args.val_cases and (epoch % args.val_every == 0 or epoch == args.epochs - 1):
            validation = validate(model, data, scaler, device, args.val_cases, validation_seed)
            record["validation_500_1000_ms"] = validation
            record["validation_score"] = validation_score(validation)
            if record["validation_score"] < best:
                best = record["validation_score"]
                torch.save(checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best, supervision_end, schedule, options),
                           args.output_dir / "best.pt")
        log.append(record)
        save_json(args.output_dir / "training_log.json", log)
        val_text = "" if validation is None else (f" | val score={record['validation_score']:.4f} V={validation['v_nrmse']:.4f}"
                                                  f" Ca={validation['ca_nrmse']:.4f} miss={fmt(validation['activation_miss_rate'])}")
        print(f"epoch {epoch:03d} | mix={json.dumps(record['unroll_step_counts'])} | loss={record['train']['total']:.6e}"
              f"{val_text} | {record['seconds']:.1f}s", flush=True)
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            torch.save(checkpoint_payload(model, optimizer, scheduler, scaler, epoch, best, supervision_end, schedule, options),
                       args.output_dir / "last.pt")
        if args.max_seconds and time.monotonic() - training_started >= args.max_seconds:
            print("Training time budget reached at epoch boundary", flush=True)
            break
