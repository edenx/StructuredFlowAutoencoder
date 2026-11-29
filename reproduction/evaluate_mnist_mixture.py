"""Score the saved MNIST categorical encoder on two stratified MNIST samples."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import torch
import yaml


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from dataloader.dataloader_mnist import get_mnist
    from src_sfa.sfa_discrete import CatNF_fixed
    from src_sfa.utils import soft_nmi

    cfg = yaml.safe_load((args.run/"config.yml").read_text().replace("!!python/object:argparse.Namespace", ""))
    flow, data = cfg["flow"], cfg["data"]
    torch.set_default_dtype(torch.float64)
    k = flow["pi_dim"]
    encoder = CatNF_fixed(data["channel"] * data["size"]**2, k, hidden_features=[],
                          temp=flow["beta"], freqs=flow["freqs"], fct=torch.nn.Tanh(), in_ch=data["channel"])
    checkpoint, = args.run.glob("best-checkpoint-*.ckpt")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    encoder.load_state_dict({key[3:]: value for key, value in saved["state_dict"].items() if key.startswith("Rt.")})
    encoder.eval()
    train, test, train_sampler, test_sampler = get_mnist(10, str(args.project/"data"), 300, 100)
    rows = []
    for name, dataset, sampler in [("test_1000", test, test_sampler), ("train_3000", train, train_sampler)]:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        x, y = next(iter(torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=len(sampler))))
        logits, _ = encoder.rsample(x.double().flatten(1), torch.tensor(0.))
        probs = torch.softmax(logits / flow["beta"], dim=-1)
        probs = (probs / probs.sum(-1, keepdim=True)).numpy()
        labels = y.numpy()
        pred = probs.argmax(axis=1)
        counts = np.zeros((10, k), dtype=int)
        np.add.at(counts, (labels, pred), 1)
        row = dict(split=name, n=len(labels), soft_nmi_repo=float(soft_nmi(probs, labels)),
                   nmi=float(normalized_mutual_info_score(labels, pred)),
                   ari=float(adjusted_rand_score(labels, pred)), used_components=int(np.unique(pred).size))
        print(name, row)
        rows.append(dict(row, digit_by_component=counts.tolist()))
    out = args.run / f"mnist_mixture_clustering_seed{args.seed}.json"
    out.write_text(json.dumps(dict(checkpoint=checkpoint.name, epoch=saved["epoch"], seed=args.seed, results=rows),
                              indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()
