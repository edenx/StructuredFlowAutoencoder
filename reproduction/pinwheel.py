"""Train and evaluate continuous Pinwheel SFA for Table 1 and Figure 1.

From the repository root:
    python reproduction/pinwheel.py train --run exp/pinwheel-pilot --pilot
    python reproduction/pinwheel.py evaluate --run exp/pinwheel-pilot

Training without --pilot uses configs/pinwheel.yml. Use --posterior gaussian
or --posterior cnf for a controlled comparison. Evaluation uses CPU float64.
"""
import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import ot
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.dataloader_pinwheel import PINWHEEL
from src_sfa.Scheduler import WarmUpScheduler
from src_sfa.sfa import CNF, FlowMatchingLoss, GaussianPrior
from src_sfa.sfa_llk import LLK


def build_model(config):
    """Match PinWheelRunner's MLP, posterior architecture and loss settings."""
    data, flow = config["data"], config["flow"]
    x_dim, z_dim = data["size"], flow["z_dim"]
    field = LLK(x_dim, z_dim, model="mlp", hidden_features=[config["model"]["ngf"]] * 5)
    if flow["fix_z"]:
        posterior = GaussianPrior(x_dim, z_dim, freqs=flow["freqs"],
                                  hidden_features=[flow["ngf"]], fct=torch.nn.Tanh())
    else:
        posterior = CNF(x_dim, z_dim, freqs=flow["freqs"], hidden_features=[])
    prior = torch.distributions.Normal(torch.zeros(z_dim), torch.ones(z_dim))
    # The continuous runner relies on the loss constructor's sig_min default.
    return FlowMatchingLoss(field, posterior, prior, fixz=flow["fix_z"],
                            alpha=config["training"]["alpha"])


def read_config(args):
    config = yaml.safe_load((ROOT / "configs/pinwheel.yml").read_text())
    if args.pilot:
        overrides = yaml.safe_load((ROOT / "reproduction/configs/pinwheel_pilot.yml").read_text())
        for section, values in overrides.items():
            config[section].update(values)
    if args.posterior:
        config["flow"]["fix_z"] = args.posterior == "gaussian"
    return config


def dataset(path, count_per_class, classes):
    path.mkdir()
    return PINWHEEL(count_per_class, str(path), num_classes=classes, gen=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def train(args):
    config = read_config(args)
    data, training, optim = config["data"], config["training"], config["optim"]
    args.run.mkdir(parents=True, exist_ok=False)
    (args.run / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    environment = {pkg: version(pkg) for pkg in
                   ["torch", "torchdiffeq", "numpy", "POT", "PyYAML", "matplotlib", "pandas"]}
    write_json(args.run / "run.json", {
        "training_seed": args.seed, "data_seed": args.data_seed, "pilot": args.pilot,
        "python": platform.python_version(), "platform": platform.platform(),
        "device": "cpu", "dtype": "float64", "packages": environment,
    })
    np.random.seed(args.data_seed)
    classes = data["n_classes"]
    train_data = dataset(args.run / "train-data", data["samplesize"], classes)
    val_data = dataset(args.run / "validation-data", data["test_samplesize"], classes)
    batch_size = training["batch_size"]
    # Same loader options as the authors, including the partial validation batch drop.
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=True, drop_last=True)

    torch.manual_seed(args.seed)
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=optim["lr"],
                                  weight_decay=optim["weight_decay"])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["n_epochs"])
    scheduler = WarmUpScheduler(optimizer, cosine, warmup_steps=5, warmup_start_lr=1e-5,
                                len_loader=data["samplesize"] // batch_size)
    best_loss = float("inf")
    with (args.run / "history.csv").open("w") as history:
        history.write("epoch,train_loss,val_loss,learning_rate\n")
        for epoch in range(1, training["n_epochs"] + 1):
            model.train()
            total = 0.0
            lr = optimizer.param_groups[0]["lr"]
            for points, _ in train_loader:
                optimizer.zero_grad()
                loss = model(points.double())
                loss.backward()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
                optimizer.step()
                # The authors clip after the update, then clear gradients before the next.
                torch.nn.utils.clip_grad_norm_(model.parameters(), training["clipval"],
                                               error_if_nonfinite=True)
                total += loss.item() * len(points)
            model.eval()
            with torch.no_grad():
                val_loss = np.mean([model(points.double()).item() for points, _ in val_loader])
            if not np.isfinite(val_loss):
                raise FloatingPointError(f"Invalid validation loss at epoch {epoch}")
            train_loss = total / len(train_data)
            history.write(f"{epoch},{train_loss},{val_loss},{lr}\n")
            history.flush()
            if val_loss < best_loss:
                best_loss = val_loss
                temp = args.run / "best.tmp"
                torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                            "val_loss": float(val_loss)}, temp)
                temp.replace(args.run / "best.ckpt")
            print(f"Epoch {epoch}: train={train_loss:.5f}, validation={val_loss:.5f}", flush=True)
            scheduler.step()


def distances(real, generated):
    """Equal-mass empirical W1 with Euclidean cost, before and after repo scaling."""
    costs = ot.dist(real, generated, metric="euclidean")
    scale = float(costs.max()) * 0.1
    weights = np.full(len(real), 1 / len(real))
    raw = float(ot.emd2(weights, weights, costs))
    return {"raw_w1": raw, "repo_w1": raw / scale if scale else 0.0, "scale": scale}


def plot_samples(path, real, labels, generated, posterior):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True,
                             constrained_layout=True)
    axes[0].scatter(*real.T, c=labels, cmap="tab10", s=7)
    axes[0].set_title("Held-out Pinwheel by blade")
    points = axes[1].scatter(*generated.T, c=posterior.ravel(), cmap="hsv", s=7)
    axes[1].set_title("Generated SFA samples")
    fig.colorbar(points, ax=axes[1], label="Posterior draw z given generated x")
    for ax in axes:
        ax.set(xlabel="x1", aspect="equal")
    axes[0].set_ylabel("x2")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def load_evaluation_run(args):
    checkpoint = args.run / "best.ckpt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        return checkpoint, saved, json.loads((args.run / "run.json").read_text())

    # Select using Lightning's full-precision validation loss in each checkpoint.
    candidates = []
    for path in sorted(args.run.glob("best-checkpoint-*.ckpt")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        callback, = (c for c in state["callbacks"].values() if c.get("monitor") == "val_loss")
        candidates.append((float(callback["current_score"]), state["epoch"], path))
    if not candidates:
        raise FileNotFoundError(f"No continuous Pinwheel checkpoints found in {args.run}")
    score, epoch, checkpoint = min(candidates)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    weights = {k: v for k, v in state.items() if k.startswith(("vt.", "rt."))}
    # main.py serializes configs as namespaces. Only allow this one mapping tag.
    class ConfigLoader(yaml.SafeLoader):
        pass
    ConfigLoader.add_constructor("tag:yaml.org,2002:python/object:argparse.Namespace",
                                 ConfigLoader.construct_mapping)
    config = yaml.load((args.run / "config.yml").read_text(), Loader=ConfigLoader)
    return (checkpoint, {"config": config, "model": weights, "epoch": epoch, "val_loss": score},
            {"training_seed": args.training_seed, "data_seed": args.training_seed})


def evaluate(args):
    checkpoint, saved, run = load_evaluation_run(args)
    config = saved["config"]
    classes = config["data"]["n_classes"]
    count = args.batches * args.batch_size
    if count % classes:
        raise ValueError(f"Total evaluation points must be divisible by {classes} blades")
    if args.seed == run["data_seed"]:
        raise ValueError("Choose an evaluation seed distinct from the training data seed")
    output = args.output or args.run / f"eval-{args.seed}-{args.batches}x{args.batch_size}"
    model = build_model(config)
    model.load_state_dict(saved["model"])
    model.eval()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    batch_scores = []
    with TemporaryDirectory() as temp, torch.no_grad():
        held_out = dataset(Path(temp) / "held-out", count // classes, classes)
        loader = DataLoader(held_out, batch_size=args.batch_size, shuffle=True)
        reference = dataset(Path(temp) / "reference", count // classes, classes)
        reference_order = np.random.permutation(count).reshape(args.batches, args.batch_size)
        for (points, labels), indices in zip(loader, reference_order):
            # Generate from the standard normal prior. Re-encode the generated
            # observations for Figure 1g so its colors are posterior draws.
            z = model.prior.sample((len(points),))
            noise = torch.randn(len(points), config["data"]["size"])
            generated = model.vt.decode(noise, z)
            real = points.double().numpy()
            batch_scores.append(distances(real, generated.numpy()))
            # Match the original loader's float32 round-trip on both real batches.
            reference_points = reference.X[indices].astype(np.float32).astype(np.float64)
            batch_scores[-1]["real_vs_real"] = distances(real, reference_points)
            if len(batch_scores) == 1:
                first_batch = (real, labels.numpy(), generated)
        real, labels, generated = first_batch
        if model.fixz:
            posterior = model.rt.sample(generated)
        else:
            posterior = model.rt.decode(model.prior.sample((len(real),)), generated)
    result = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "epoch": saved["epoch"], "val_loss": saved["val_loss"],
        "training_seed": run["training_seed"], "data_seed": run["data_seed"],
        "posterior": "gaussian" if model.fixz else "cnf", "latent_prior": "standard_normal",
        "evaluation_seed": args.seed, "batch_size": args.batch_size,
        "n_batches": args.batches, "held_out_points": count, "generated_points": count,
        "mean_raw_w1": float(np.mean([b["raw_w1"] for b in batch_scores])),
        "mean_repo_w1": float(np.mean([b["repo_w1"] for b in batch_scores])),
        "real_vs_real_raw_w1": float(np.mean([b["real_vs_real"]["raw_w1"] for b in batch_scores])),
        "real_vs_real_repo_w1": float(np.mean([b["real_vs_real"]["repo_w1"] for b in batch_scores])),
        "checkpoint_name": checkpoint.name,
        "per_batch": batch_scores,
    }
    output.mkdir(parents=True, exist_ok=True)
    # Stage both outputs before publishing them, including on repeated evaluations.
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp)
        plot_samples(staged / "pinwheel.png", real, labels, generated.numpy(), posterior.numpy())
        write_json(staged / "metrics.json", result)
        for name in ("pinwheel.png", "metrics.json"):
            (staged / name).replace(output / name)
    print(f"Mean raw W1 = {result['mean_raw_w1']:.6f}, "
          f"mean repository-scaled W1 = {result['mean_repo_w1']:.6f}\n{output}")


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train a new continuous SFA")
    training.add_argument("--run", type=Path, required=True, help="new run directory")
    training.add_argument("--pilot", action="store_true", help="use two-epoch pilot settings")
    training.add_argument("--posterior", choices=["gaussian", "cnf"], help="override config")
    training.add_argument("--seed", type=int, default=123, help="model and optimization seed")
    training.add_argument("--data-seed", type=int, default=123, help="train/validation data seed")
    evaluation = commands.add_parser("evaluate", help="score the best validation checkpoint")
    evaluation.add_argument("--run", type=Path, required=True, help="completed run directory")
    evaluation.add_argument("--seed", type=int, default=1001)
    evaluation.add_argument("--training-seed", type=int, help="seed passed to the authors' main.py")
    evaluation.add_argument("--batch-size", type=positive, default=500)
    evaluation.add_argument("--batches", type=positive, default=20,
                            help="20 batches of 500 matches the released sampling runner")
    evaluation.add_argument("--output", type=Path, help="optional evaluation output directory")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    if args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
