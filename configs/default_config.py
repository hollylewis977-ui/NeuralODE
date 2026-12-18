# 默认超参和命令行参数：三个 --model 的默认值都在这里，parse_args 把它们和命令行合成一份配置。
"""Defaults for the Neural ODE models; `parse_args` turns them plus the command line into one namespace."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "750sample" / "batch_v10" / "data"

DT_MS = 2.0
OBSERVED_END = 250    # 500 ms
FORECAST_END = 500    # 1000 ms
ACTIVATION_MV = -20.0
EVENT_TOLERANCE_MS = 20.0
HORIZONS_MS = (2.0, 20.0, 100.0, 250.0, 500.0)
WINDOWS_MS = ((500, 600), (600, 800), (800, 1000), (500, 1000))
POLICY = {"range_policy": "negative_ca", "feedback_clamp": False, "strict_validation": False}
SCHEDULE_NAMES = ("warmup_epochs", "unroll_steps", "mixed_unroll_steps")
OPTION_NAMES = ("history_noise", "event_weight", "negative_ca_weight", "activation_weight",
                "delta_weight", "spatial_weight", "dynamic_weight", "activation_loss", "event_loss", "lipschitz_weight")

COMMON = dict(
    mode="inspect", device="auto", seed=20260917, train_batches=20, val_batches=2, supervision_end_ms=1000.0,
    width=64, graph_layers=2, history_steps=16, ode_step_ms=1.0, ode_solver="rk4",
    ode_checkpoint_interval=1, ode_rhs_checkpoint=True,
    memory_dim=24, region_bins=12, memory_constraint="none", lipschitz_weight=0.001, max_seconds=0,
    batch_size=1, unroll_steps=250, mixed_unroll_steps=[8, 16, 64, 128, 250], loss_nodes=4096,
    lr=1e-4, weight_decay=1e-6, delta_weight=0.25, dynamic_weight=1.0, spatial_weight=0.5,
    activation_weight=0.02, activation_loss="bce", event_weight=0.2, event_loss="split", negative_ca_weight=0.01,
    history_noise=0.002, grad_clip=1.0, val_every=2, val_cases=4, save_every=1,
    split="val", cases=0, batch_index=0, sample=0, horizon_ms=16, backward_ms=0,
)

# family: graph_memory models are built from the AR operator, direct models learn the derivatives.
# paired_seed: reseed after building the model so every architecture sees the same data/noise streams.
MODELS = {
    "graph_memory_v1": dict(
        family="graph_memory", paired_seed=False, global_memory_choices=("none",), run_name="graph_memory_ode",
        description="Graph neural ODE: observe 0-500 ms, integrate V/Ca/memory to 1000 ms",
        defaults=dict(epochs=8, steps_per_epoch=5, warmup_epochs=2, global_memory="none")),
    "graph_memory": dict(
        family="graph_memory", paired_seed=True, global_memory_choices=("none", "spatial", "single", "multi"),
        run_name="graph_memory_ode",
        description="Graph neural ODE with optional regional memory: observe 0-500 ms, integrate to 1000 ms",
        defaults=dict(epochs=8, steps_per_epoch=5, warmup_epochs=2, global_memory="none")),
    "pure": dict(
        family="direct", paired_seed=True, global_memory_choices=("none", "multi"), run_name="pure_graph_ode",
        description="Direct vector-field neural ODE, trained from scratch without AR weights",
        defaults=dict(epochs=500, steps_per_epoch=200, warmup_epochs=8, global_memory="none")),
}


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--model", choices=tuple(MODELS), required=True)
    setting = MODELS[selector.parse_known_args(argv)[0].model]
    parser = argparse.ArgumentParser(description=setting["description"])
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--mode", choices=("inspect", "init", "train", "verify", "evaluate", "rollout"))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / setting["run_name"])
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-batches", type=int)
    parser.add_argument("--val-batches", type=int)
    parser.add_argument("--supervision-end-ms", type=float)

    if setting["family"] == "graph_memory":
        parser.add_argument("--ar-checkpoint", type=Path, help="reference_ar_v1 weights: source for init, baseline for evaluate/rollout")
        parser.add_argument("--init-checkpoint", type=Path, help="start training from these ODE weights with a fresh optimizer")
    parser.add_argument("--resume", type=Path, help="resume this model type only, including its optimizer")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--width", type=int)
    parser.add_argument("--graph-layers", type=int)
    parser.add_argument("--history-steps", type=int, help="history frames that keep gradients during training")
    parser.add_argument("--ode-step-ms", type=float)
    if setting["family"] == "direct":
        parser.add_argument("--ode-solver", choices=("rk4", "heun"), help="future-state integrator; checkpoint setting is preserved on resume")
        parser.add_argument("--ode-checkpoint-interval", type=int, help="number of output intervals per future checkpoint")
        parser.add_argument("--ode-rhs-checkpoint", action=argparse.BooleanOptionalAction, help="also checkpoint individual RHS calls")
    parser.add_argument("--global-memory", choices=setting["global_memory_choices"])
    parser.add_argument("--memory-dim", type=int)
    parser.add_argument("--region-bins", type=int)
    parser.add_argument("--memory-constraint",
                        choices=("none", "hard") if setting["family"] == "direct" else ("none", "soft", "hard"))
    parser.add_argument("--lipschitz-weight", type=float)
    parser.add_argument("--max-seconds", type=float, help="bounded training, including validation")

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int, help="random window updates per epoch, not a full pass over all training cases")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--unroll-steps", type=int)
    parser.add_argument("--mixed-unroll-steps", type=int, nargs="+")
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--loss-nodes", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--delta-weight", type=float)
    parser.add_argument("--dynamic-weight", type=float)
    parser.add_argument("--spatial-weight", type=float)
    parser.add_argument("--activation-weight", type=float)
    parser.add_argument("--activation-loss", choices=("squared", "bce"))
    parser.add_argument("--event-loss", choices=("split", "signed"))
    parser.add_argument("--event-weight", type=float)
    parser.add_argument("--negative-ca-weight", type=float)
    parser.add_argument("--history-noise", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--checkpoint-steps", action="store_true", help="recompute each 2 ms interval in backward to save memory")
    parser.add_argument("--val-every", type=int)
    parser.add_argument("--val-cases", type=int)
    parser.add_argument("--validation-seed", type=int)
    parser.add_argument("--save-every", type=int)

    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--cases", type=int, help="0 uses the whole split")
    parser.add_argument("--batch-index", type=int, help="rollout: file index inside --split")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--horizon-ms", type=int)
    parser.add_argument("--backward-ms", type=int, help="also check gradients over this horizon")
    parser.set_defaults(ar_checkpoint=None, init_checkpoint=None, family=setting["family"],
                        paired_seed=setting["paired_seed"])
    parser.set_defaults(**COMMON, **setting["defaults"])
    return parser.parse_args(argv)
