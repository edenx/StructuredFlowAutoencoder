"""Fit a clean MNIST linear classifier on frozen VAE posterior means."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from train_mnist_vae import VAE, atomic_save


@torch.inference_mode()
def features(model, dataset, device):
    vectors, labels = [], []
    for images, digits in DataLoader(dataset, batch_size=512):
        vectors.append(model.encode(images.to(device))[0].cpu().numpy())
        labels.append(digits.numpy())
    return np.concatenate(vectors), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VAE().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    fit_probe(model, device, args.project, args.run, checkpoint["split_file"], checkpoint["epoch"])


def fit_probe(model, device, project, run, split_file, epoch):
    split = torch.load(project / "exp" / split_file, weights_only=True)
    digits = MNIST(project / "data", train=True, transform=ToTensor(), download=True)
    train_x, train_y = features(model, Subset(digits, split["train"].tolist()), device)
    val_x, val_y = features(model, Subset(digits, split["validation"].tolist()), device)
    scores = {}
    best_score = -1
    for c in [0.01, 0.1, 1., 10.]:
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        probe.fit(train_x, train_y)
        scores[c] = probe.score(val_x, val_y)
        if scores[c] > best_score:
            best_score, best_c, best = scores[c], c, probe
    test = MNIST(project / "data_test", train=False, transform=ToTensor(), download=True)
    test_x, test_y = features(model, test, device)
    scaler, classifier = best.steps[0][1], best.steps[1][1]
    atomic_save({name: torch.tensor(arr) for name, arr in
                 dict(mean=scaler.mean_, scale=scaler.scale_, coef=classifier.coef_,
                      intercept=classifier.intercept_, classes=classifier.classes_).items()},
                run / "linear_probe.pt")
    result = dict(epoch=epoch, split=split_file, n_test=len(test_y),
                  validation_accuracy_by_C=scores, selected_C=best_c,
                  clean_test_accuracy=best.score(test_x, test_y))
    output = json.dumps(result, indent=2, allow_nan=False)
    (run / "linear_probe_clean.json").write_text(output + "\n")
    print(output)
    return result


if __name__ == "__main__":
    main()
