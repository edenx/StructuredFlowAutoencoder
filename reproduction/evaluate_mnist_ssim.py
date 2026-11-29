"""Posterior predictive SSIM for the saved Gaussian or mixture MNIST model."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure


def require_finite(values, stage, group):
    invalid = ~torch.isfinite(values)
    if invalid.any():
        count = invalid.sum().item()
        raise FloatingPointError(f"{group}: {stage} contains {count}/{values.numel()} nonfinite values")


@torch.no_grad()
def probe_decoder(field, noise, latent):
    """Repeat one failed reconstruction with identical noise and conditioning."""
    from torchdiffeq import odeint

    def velocity(t, state):
        return field(t, state, z=latent)

    times = noise.new_tensor([1., 0.])
    def summarize(value):
        finite = torch.isfinite(value)
        return dict(nonfinite=int((~finite).sum().item()),
                    max_abs_finite=value[finite].abs().max().item() if finite.any() else None)

    result = dict(noise=summarize(noise), latent=summarize(latent),
                  initial_velocity=summarize(velocity(times[0], noise)))
    for method, options in [("dopri5", {"max_num_steps": 2000}),
                            ("midpoint", {"step_size": 0.01}),
                            ("midpoint", {"step_size": 0.005})]:
        key = method + "_" + str(next(iter(options.values())))
        try:
            output = odeint(velocity, noise, times, method=method, options=options,
                            atol=1e-5, rtol=1e-5)[-1]
            result[key] = summarize(output)
        except (AssertionError, RuntimeError) as error:
            result[key] = dict(error=str(error))
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--seed", default=1001, type=int)
    parser.add_argument("--image-log-density", action="store_true",
                        help="Evaluate conditional log density on logit-transformed digits instead of SSIM")
    parser.add_argument("--probe-decoder", action="store_true",
                        help="Trace the first failed grid reconstruction, then stop")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from dataloader.dataloader_mnist import get_mnist, inv_transform
    from src_sfa.sfa import GaussianPrior
    from src_sfa.sfa_llk import LLK

    cfg = yaml.safe_load((args.run / "config.yml").read_text().replace("!!python/object:argparse.Namespace", ""))
    flow, data, model = cfg["flow"], cfg["data"], cfg["model"]
    assert flow["fix_z"] and model["type"] == "mlp" and data["size"] == 28
    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    field = LLK(28, flow["z_dim"], model="mlp", is_image=True, in_ch=1,
                freqs=model["freqs"], hidden_features=[flow["ngf"]]*3,
                fct=torch.nn.SiLU(), hidden_dim=28*28)
    checkpoint, = args.run.glob("best-checkpoint-*.ckpt")
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    mixture = any(key.startswith("Rt.") for key in saved["state_dict"])
    networks = [("vt.", field)]
    if mixture:
        from src_sfa.sfa_discrete import CatNF_fixed, GaussianMixtureComponent
        k = flow["pi_dim"]
        categorical = CatNF_fixed(784, k, hidden_features=[], temp=flow["beta"],
                                  freqs=flow["freqs"], fct=torch.nn.Tanh(), in_ch=1)
        encoder = GaussianMixtureComponent(k, flow["z_dim"], 784, hidden_features=[], hidden_dim=k,
                                          freqs=flow["freqs"], fct=torch.nn.Tanh(), in_ch=1)
        networks.append(("Rt.", categorical))
    else:
        encoder = GaussianPrior(784, flow["z_dim"], hidden_features=[], freqs=flow["freqs"])
    networks.append(("rt.", encoder))
    for prefix, net in networks:
        net.load_state_dict({k[len(prefix):]: v for k,v in saved["state_dict"].items() if k.startswith(prefix)})
        net.eval().to(device)

    def posterior_sample(batch, group="density batch"):
        x_flat = batch.flatten(1)
        t0 = torch.tensor(0., device=device)
        if mixture:
            logits, _ = categorical.rsample(x_flat, t0)
            require_finite(logits, "categorical logits", group)
            return encoder.sample(logits, x_flat)
        return encoder.sample(x_flat, t0)

    _, test, _, sampler = get_mnist(10, str(args.project/"data"), 300, 100)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x, y = next(iter(torch.utils.data.DataLoader(test, sampler=sampler, batch_size=1000)))
    if args.probe_decoder:
        for digit in range(10):
            batch = x[y == digit][:1].repeat(7, 1, 1, 1).to(device, dtype=torch.float64)
            z = posterior_sample(batch)
            noise = torch.randn_like(batch)
            generated = field.decode(noise, z)
            bad = (~torch.isfinite(generated)).flatten(1).any(1).nonzero().flatten()
            if len(bad):
                i = int(bad[0])
                report = dict(seed=args.seed, checkpoint=checkpoint.name, device=str(device),
                              digit=digit, draw=i, failed_draws=len(bad),
                              probe=probe_decoder(field, noise[i:i+1], z[i:i+1]))
                break
        else:
            report = dict(seed=args.seed, checkpoint=checkpoint.name, device=str(device),
                          outcome="All 70 grid draws decoded to finite values")
        out = args.run / f"mnist_decoder_probe_seed{args.seed}.json"
        out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(out.read_text(), out)
        return
    if args.image_log_density:
        values = []
        for batch in x.split(32):
            batch = batch.to(device, dtype=torch.float64)
            latent = posterior_sample(batch)
            values.append(field.log_prob(batch, latent).detach().cpu())
        per_image = torch.cat(values)
        if per_image.shape != (len(x),) or not torch.isfinite(per_image).all():
            raise ValueError("Expected one finite conditional log density per image")
        result = dict(seed=args.seed, checkpoint=checkpoint.name, epoch=saved["epoch"],
                      device=str(device), n=len(x), coordinates="logit-transformed MNIST",
                      test_1000_mean_log_p_x_given_z=per_image.mean().item())
        out = args.run / f"mnist_image_log_density_seed{args.seed}.json"
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2))
        print(out)
        return
    metric = StructuralSimilarityIndexMeasure().to(device)

    failures = []

    def score(batch, group):
        batch = batch.to(device, dtype=torch.float64)
        require_finite(batch, "input", group)
        z = posterior_sample(batch, group)
        require_finite(z, "latent draw", group)
        generated = field.decode(torch.randn_like(batch), z)
        require_finite(generated, "decoder output before inverse transform", group)
        real = inv_transform(batch).repeat(1, 3, 1, 1).float()
        pred = inv_transform(generated).repeat(1, 3, 1, 1).float()
        require_finite(real, "reference pixels", group)
        require_finite(pred, "reconstructed pixels", group)
        metric.reset()
        value = metric(real, pred)
        if not torch.isfinite(value):
            raise FloatingPointError(
                f"{group}: SSIM is nonfinite with finite pixels. "
                f"Reference range [{real.min().item()}, {real.max().item()}], "
                f"prediction range [{pred.min().item()}, {pred.max().item()}]"
            )
        return value.item()

    def checked_score(batch, group):
        try:
            return score(batch, group)
        except FloatingPointError as error:
            print(error, flush=True)
            failures.append(str(error))
            return None

    # First image of each digit, seven draws, following the released plotting routine.
    grid = [checked_score(x[y == digit][:1].repeat(7, 1, 1, 1), f"grid digit {digit}") for digit in range(10)]
    # Table 2 specifies 1000 images. Use one conditional reconstruction per image.
    batches = [(len(batch), checked_score(batch, f"test batch {i}")) for i, batch in enumerate(x.split(64))]
    test_mean = None
    if all(value is not None for _, value in batches):
        test_mean = sum(n * value for n, value in batches) / len(x)
    result = dict(seed=args.seed, checkpoint=checkpoint.name, epoch=saved["epoch"], device=str(device),
                  test_1000_ssim=test_mean, grid_10x7_ssim=None if None in grid else float(np.mean(grid)),
                  grid_ssim_by_digit=grid)
    suffix = ""
    if failures:
        result["errors"] = failures
        suffix = "_diagnostic"
    out = args.run / f"mnist_ssim_seed{args.seed}{suffix}.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    print(out)


if __name__ == "__main__":
    main()
