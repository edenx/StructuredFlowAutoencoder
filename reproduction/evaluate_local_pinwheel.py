"""Run the continuous Pinwheel author's test_step on the saved validation CSV."""
import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

from pinwheel import ROOT, PINWHEEL, DataLoader, build_model, load_evaluation_run, torch

sys.path.insert(0, str(ROOT / "src_sfa"))
from runner_continuous import LightningModule
from pytorch_lightning import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "exp/logs/pinwheel_gaussian_seed123")
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    checkpoint, saved, _ = load_evaluation_run(Namespace(run=args.run, training_seed=123))
    config = saved["config"]
    network = build_model(config)
    network.load_state_dict(saved["model"])
    cfg = Namespace(**{k: Namespace(**v) for k, v in config.items() if isinstance(v, dict)})
    cfg.device = torch.device("cpu")
    cfg.model.cnn = False  # Route 2-D points to the author's Pinwheel W1 branch.
    model = LightningModule(network.vt, network.rt, network.prior, cfg, Namespace(config="pinwheel.yml"))
    data = PINWHEEL(cfg.data.test_samplesize, str(ROOT / "data_test"), gen=False,
                    num_classes=cfg.data.n_classes)
    if len(data.X) != len(data) or len(data) % 500:
        raise ValueError("CSV row count must match the config and form complete batches of 500.")
    torch.manual_seed(args.seed)
    loader = DataLoader(data, batch_size=500, shuffle=True)
    trainer = Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                      enable_progress_bar=False)
    metrics, = trainer.test(model, dataloaders=loader)
    print(json.dumps(dict(checkpoint=checkpoint.name, evaluation_seed=args.seed,
                          reference=str(ROOT / "data_test/pinwheel.csv"), points=len(data),
                          batches=len(loader), metrics=metrics), indent=2))


if __name__ == "__main__":
    main()
