"""Check the released MNIST Gaussian-SFA architecture on one real digit batch."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--data", type=Path, default=Path("data"))
args = parser.parse_args()
root = args.project.resolve()
sys.path.insert(0, str(root))
from dataloader.dataloader_mnist import get_mnist
from src_sfa.sfa import GaussianPrior, FlowMatchingLoss
from src_sfa.sfa_llk import LLK

cfg = yaml.safe_load((root / "configs/mnist.yml").read_text())
flow, model, data = cfg["flow"], cfg["model"], cfg["data"]
assert flow["fix_z"] and model["type"] == "mlp"
torch.set_default_dtype(torch.float64)
torch.manual_seed(123)
np.random.seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train, test, train_sampler, test_sampler = get_mnist(
    data["n_classes"], str(args.data), data["samplesize"], data["test_samplesize"], download=True)
loader = torch.utils.data.DataLoader(train, batch_size=cfg["training"]["batch_size"], sampler=train_sampler)
x, y = next(iter(loader))
# Match MNISTRunner's actual layer widths (including its hard-coded image embedding).
vt = LLK(data["size"], flow["z_dim"], model="mlp", is_image=True, in_ch=data["channel"],
         freqs=model["freqs"], hidden_features=[flow["ngf"]] * 3, fct=torch.nn.SiLU(),
         hidden_dim=28*28)
rt = GaussianPrior(data["channel"] * data["size"]**2, flow["z_dim"],
                   hidden_features=[], freqs=flow["freqs"], fct=torch.nn.Tanh())
prior = torch.distributions.Normal(torch.zeros(flow["z_dim"]), torch.ones(flow["z_dim"]))
objective = FlowMatchingLoss(vt, rt, prior, fixz=True, alpha=cfg["training"]["alpha"]).to(device)
loss = objective(x.to(device=device, dtype=torch.float64))
loss.backward()
for module in (vt, rt):
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
assert torch.isfinite(loss)
print("Device:", device, "| Batch:", tuple(x.shape), "| Digits:", y.unique().tolist())
print("Sampled per epoch:", len(train_sampler), "training,", len(test_sampler), "validation")
print("First-batch loss:", loss.item(), "| Finite gradients in field and encoder")
