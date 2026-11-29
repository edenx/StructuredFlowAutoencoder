"""Score the saved MNIST Gaussian encoder under the paper and released sampling protocols."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from vendi_score import vendi


def emnist_splits(project):
    from dataloader.dataloader_mnist import EMNIST, StratifiedSampler, transform
    from torchvision.datasets import EMNIST as TorchvisionEMNIST
    from torchvision.datasets.utils import download_url
    from tempfile import TemporaryDirectory
    import shutil
    import zipfile

    root = project / "data"
    raw = root / "EMNIST/raw"
    raw.mkdir(parents=True, exist_ok=True)
    names = [f"emnist-balanced-{split}-{kind}.gz" for split in ("test", "train")
             for kind in ("images-idx3-ubyte", "labels-idx1-ubyte")]
    missing = [name for name in names if not (raw / name).is_file()]
    if missing:
        with TemporaryDirectory() as tmp:
            download_url(TorchvisionEMNIST.url, tmp, filename="gzip.zip", md5=TorchvisionEMNIST.md5)
            with zipfile.ZipFile(Path(tmp) / "gzip.zip") as archive:
                for name in missing:
                    member, = [n for n in archive.namelist() if Path(n).name == name]
                    staged = raw / (name + ".part")
                    with archive.open(member) as src, staged.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    staged.replace(raw / name)
    for split, count in [("test", 50), ("train", 300)]:
        dataset = EMNIST(str(root), split="balanced", train=split == "train", transform=transform)
        sampler = StratifiedSampler(20, dataset, count, data="EMNIST", split="balanced")
        yield f"emnist_{split}_{20 * count}", dataset, sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--seed", default=1001, type=int)
    parser.add_argument("--compare-means", action="store_true", help="Also score posterior means on the same images")
    parser.add_argument("--density", action="store_true", help="Report mean posterior log density per image")
    parser.add_argument("--emnist", action="store_true", help="Evaluate digits and letters, labels 0 through 19")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from dataloader.dataloader_mnist import get_mnist
    from src_sfa.sfa import GaussianPrior

    config = yaml.safe_load((args.run / "config.yml").read_text().replace("!!python/object:argparse.Namespace", ""))
    flow, data = config["flow"], config["data"]
    assert flow["fix_z"] and data["n_classes"] == 10
    torch.set_default_dtype(torch.float64)
    encoder = GaussianPrior(data["size"]**2 * data["channel"], flow["z_dim"],
                            hidden_features=[], freqs=flow["freqs"], fct=torch.nn.Tanh())
    checkpoint, = args.run.glob("best-checkpoint-*.ckpt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict({k[3:]: v for k, v in saved["state_dict"].items() if k.startswith("rt.")})
    encoder.eval()
    if args.emnist:
        splits = emnist_splits(args.project)
    else:
        train, test, train_sampler, test_sampler = get_mnist(10, str(args.project/"data"), 300, 100)
        splits = [("test_1000", test, test_sampler), ("train_3000", train, train_sampler)]
    rows = []
    for split, dataset, sampler in splits:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        x, y = next(iter(torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=len(sampler))))
        with torch.no_grad():
            # The released plotting routine draws a prior batch before sampling the posterior.
            torch.distributions.Normal(torch.zeros(flow["z_dim"]), torch.ones(flow["z_dim"])).sample((len(y),))
            posterior = encoder(x.flatten(1).double())
            representations = {"draw": posterior.sample().numpy()}
            if args.compare_means:
                representations["mean"] = posterior.mean.numpy()
        for name, z in representations.items():
            clusters = KMeans(n_clusters=20 if args.emnist else 10, random_state=42, n_init="auto").fit_predict(z)
            row = dict(split=split, n=len(y), nmi=float(normalized_mutual_info_score(y, clusters)),
                       ari=float(adjusted_rand_score(y, clusters)), vendi=float(vendi.score_dual(z, normalize=True)))
            if args.density and name == "draw":
                row["mean_log_q"] = posterior.log_prob(torch.from_numpy(z)).sum(-1).mean().item()
                print(split, "mean_log_q", row["mean_log_q"])
            if args.compare_means:
                row["representation"] = name
            print(split, name if args.compare_means else "", {k: round(row[k], 4) for k in ("nmi", "ari", "vendi")})
            rows.append(row)
    suffix = "_paired" if args.compare_means else ""
    if args.emnist:
        suffix += "_emnist"
    if args.density:
        suffix += "_density"
    out = args.run / f"mnist_clustering_seed{args.seed}{suffix}.json"
    out.write_text(json.dumps(dict(checkpoint=checkpoint.name, epoch=saved["epoch"], seed=args.seed, results=rows),
                              indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    main()
