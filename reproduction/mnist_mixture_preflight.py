"""Exercise one real MNIST batch through the mixture runner and loss."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src_sfa"), str(root)]
from runner_mixture import MNISTMixtureRunner, FlowMatchingLightningModule
from dataloader.dataloader_mnist import get_mnist
from utils import dict2namespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", required=True)
args = parser.parse_args()
cfg = dict2namespace(yaml.safe_load((root/"configs/mnist.yml").read_text()))
cfg.model.cnn = True
cfg.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(123)
np.random.seed(123)
train, _, sampler, _ = get_mnist(10, args.data, cfg.data.samplesize, cfg.data.test_samplesize)
images, _ = next(iter(torch.utils.data.DataLoader(train, batch_size=cfg.training.batch_size, sampler=sampler)))
with TemporaryDirectory() as folder:
    run_args = argparse.Namespace(log_path=folder)
    runner = MNISTMixtureRunner(run_args, cfg)
    module = FlowMatchingLightningModule(runner.vt, runner.Rt, runner.rt, runner.priorz,
                                         runner.embx, cfg, run_args).to(cfg.device)
    module.setup()
    loss = module.flow_matching_loss(images.to(device=cfg.device, dtype=torch.float64))
    assert torch.isfinite(loss)
    loss.backward()
    for network in (module.vt, module.Rt, module.rt):
        for param in network.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
    print(f"Device: {cfg.device} | batch: {len(images)} | components: {module.k}")
    print(f"First-batch loss: {loss.item():.6f} | finite gradients in all three networks")
