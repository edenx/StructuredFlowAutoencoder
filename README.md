# Structured Flow Autoencoder reproduction

We trained continuous and mixture SFA models on synthetic Pinwheel data and MNIST, then compared a conventional VAE and a Gaussian SFA on a shared MNIST split. This guide follows the experiments in the order we ran them and links the reported numbers to their evaluation records.

**Start with [SFA.ipynb](notebooks/SFA.ipynb) to see how we obtained the results.** It preserves the original successful Colab cells and their saved outputs. Markdown above each cell explains what it did. Six cells that ended in errors were removed. Setup actions from failed attempts that mattered later are recorded beside the dependent cells.

Use [SFA_review.ipynb](notebooks/SFA_review.ipynb) to inspect the archived tables or rerun selected experiments using the consolidated fork. Its default settings display results without training. The historical notebook uses timestamped Drive run names and temporary ZIP overlays. When reproducing a new run, point evaluation at the new checkpoint directory. For the original Colab environment, `MyDrive/AdvDeep/SFA-Colab` holds data and run outputs, and `/content` holds temporary code. The individual Bash blocks below are historical Colab cell bodies. In Colab they start with `%%bash`; in a Bash terminal omit that line.

## 1. Continuous Pinwheel on the Mac

The first two scores visible in Colab were calculated earlier on the Mac. Training used seed 123 and 1,000 epochs. The loader generated 10,000 points per blade for training and 1,000 per blade for validation. With five blades, that is 50,000 and 5,000 points. These commands show the corresponding training and evaluation invocations from the repository root. The Gaussian configuration from the original `exp/` directory is distributed under `reproduction/configs/` in the fork. Use a new run name if a training directory already exists.

```bash
mkdir -p data data_test
MPLBACKEND=Agg OMP_NUM_THREADS=1 .venv/bin/python src_sfa/main.py \
  --config pinwheel.yml --runner pinwheel --seed 123 --doc pinwheel_cnf_seed123
MPLBACKEND=Agg OMP_NUM_THREADS=1 .venv/bin/python src_sfa/main.py \
  --config ../reproduction/configs/pinwheel_gaussian.yml --runner pinwheel \
  --seed 123 --doc pinwheel_gaussian_seed123

for model in cnf gaussian; do
  .venv/bin/python reproduction/pinwheel.py evaluate \
    --run "exp/logs/pinwheel_${model}_seed123" --training-seed 123 --seed 1001
done
```

The reproduction evaluator generated 10,000 points and averaged per-batch normalized W1 across 20 batches of 500. Seed 1001 gave CNF **0.3467** and Gaussian **0.3436**. The PNG shows the first batch. [CNF evaluation](results/pinwheel/pinwheel_cnf_seed123/eval-1001-20x500/metrics.json) · [Gaussian evaluation](results/pinwheel/pinwheel_gaussian_seed123/eval-1001-20x500/metrics.json)

### Later check using the authors’ W1 code

We loaded the CNF checkpoint from epoch 773 through the corrected `--sample` route and obtained **0.3587** on fresh reference points. This check happened after the original notebook. The gap from the paper’s 0.024 remains unresolved. [Evaluation record](results/pinwheel/pinwheel_cnf_seed123/author_sample_seed1001.json) · [Changes to the authors’ code](docs/source-changes.md)

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 .venv/bin/python src_sfa/main.py \
  --config pinwheel.yml --runner pinwheel --doc pinwheel_cnf_seed123 \
  --checkpoint 'exp/logs/pinwheel_cnf_seed123/best-checkpoint-epoch=773-val_loss=1.65.ckpt' \
  --seed 1001 --sample --image_folder "cnf-check-$(date +%Y%m%d_%H%M%S)"
```

## 2. Pinwheel mixture on the Colab T4

We loaded the GPU-compatible source, ran a two-epoch smoke test, then trained for 500 epochs. The full run retained epoch 398. The archived reproduction evaluation using the mixture test sampler gave W1 **0.3714** at evaluation seed 1001. [Evaluation record](results/pinwheel/pinwheel_mixture_seed123_20261126_154438/eval-1001-20x500/metrics.json)

<details>
<summary>Prepare the runtime</summary>

```python
%pip install -q "pytorch-lightning>=2.4,<3" torchdiffeq
!unzip -oq "/content/drive/MyDrive/AdvDeep/pinwheel-mixture-t4.zip" -d /content/sfa-mixture
%cd /content/sfa-mixture
!mkdir -p data data_test
```

</details>

<details>
<summary>Verify training for two epochs</summary>

```bash
%%bash
set -eu
cd /content/sfa-mixture

project=/content/drive/MyDrive/AdvDeep/SFA-Colab
test -d "$project/exp/logs"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

run="pinwheel_mixture_t4_smoke_seed123_$(date -u +%Y%m%d_%H%M%S)"
MPLBACKEND=Agg OMP_NUM_THREADS=1 python -u src_sfa/main.py \
  --config pinwheel_mixture_two_epochs.yml \
  --runner pinwheel_mixture \
  --seed 123 \
  --exp "$project/exp" \
  --doc "$run"

ls -lh "$project/exp/logs/$run/"*.ckpt
```

</details>

<details>
<summary>Train the mixture model for 500 epochs</summary>

```bash
%%bash
set -eu
cd /content/sfa-mixture

project=/content/drive/MyDrive/AdvDeep/SFA-Colab
test -d "$project/exp/logs"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

run="pinwheel_mixture_seed123_$(date -u +%Y%m%d_%H%M%S)"
echo "Saving to $project/exp/logs/$run"

MPLBACKEND=Agg OMP_NUM_THREADS=1 python -u src_sfa/main.py \
  --config pinwheel_discrete.yml \
  --runner pinwheel_mixture \
  --seed 123 \
  --exp "$project/exp" \
  --doc "$run"

grep -F 'max_epochs=500' "$project/exp/logs/$run/stdout.txt"
ls -lh "$project/exp/logs/$run/"*.ckpt
```

</details>

To repeat the archived mixture evaluation from the fork with the downloaded run folder available:

```bash
python reproduction/evaluate_pinwheel_mixture.py "$run_directory" --sampler test_generate
python reproduction/evaluate_pinwheel_mixture.py "$run_directory" --sampler snapshot
```

Set `run_directory` to the full path of `pinwheel_mixture_seed123_20261126_154438`. Each sampler writes its own metrics directory.

## 3. Gaussian SFA on MNIST

We verified the loader, trained a pilot and ran 201 epochs. Evaluation used the saved epoch-185 checkpoint. Across five evaluation seeds, mean test hard NMI was **0.1745** and ARI was **0.0890**. At seed 1001 the 1,000-image SSIM was **0.2343** and mean conditional log density was **−729.69** in logit coordinates. EMNIST was a transfer evaluation of that same MNIST checkpoint. [Per-seed outputs](results/mnist/mnist_gaussian_seed123_20261126_172238)

<details>
<summary>Prepare MNIST and check the first batch</summary>

```python
%cd /content/drive/MyDrive/AdvDeep/SFA-Colab
%pip install -q torchdiffeq
!OMP_NUM_THREADS=1 python reproduction/mnist_preflight.py \
    --project . \
    --data /content/drive/MyDrive/AdvDeep/SFA-Colab/data
```

</details>

<details>
<summary>Install training dependencies</summary>

```python
%pip install -q "pytorch-lightning>=2.4,<3" torchdiffeq POT vendi-score
```

</details>

<details>
<summary>Train the pilot</summary>

```bash
%%bash
set -eu

project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
archive="/content/drive/MyDrive/AdvDeep/mnist-pilot-t4.zip"
work="/content/sfa-mnist-pilot"

unzip -oq "$archive" -d "$work"
cd "$work"
mkdir -p data data_test
cp -r "$project/data/MNIST" data/
cp -r "$project/data_test/MNIST" data_test/

python -c 'import torch; assert torch.cuda.is_available(), "Reconnect the GPU runtime"; print(torch.cuda.get_device_name(0))'

run="mnist_gaussian_pilot_seed123_$(date -u +%Y%m%d_%H%M%S)"
out="$project/exp/logs/$run"
echo "Saving run to $out"

MPLBACKEND=Agg OMP_NUM_THREADS=1 python -u src_sfa/main.py \
  --config mnist.yml \
  --runner mnist \
  --seed 123 \
  --exp "$project/exp" \
  --doc "$run"

grep -F 'max_epochs=2' "$out/stdout.txt"
ls -lh "$out/"*.ckpt "$out/samples/image_grid_epoch_0.png"
```

</details>

<details>
<summary>Train the full Gaussian model</summary>

```bash
%%bash
set -eu

project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
pilot="/content/sfa-mnist-pilot"
work=$(mktemp -d /content/sfa-mnist-full.XXXXXX)
cd "$work"

mkdir configs
cp "$project/configs/mnist.yml" configs/mnist.yml
ln -s "$pilot/data" data
ln -s "$pilot/data_test" data_test

python - <<'PY'
from pathlib import Path
import torch
import yaml

cfg = yaml.safe_load(Path("configs/mnist.yml").read_text())
assert cfg["training"]["n_epochs"] == 201, "Expected the original 201-epoch config"
assert cfg["flow"]["fix_z"] is True, "Expected the Gaussian posterior"
assert Path("data/MNIST").is_dir() and Path("data_test/MNIST").is_dir(), "MNIST data missing"
assert torch.cuda.is_available(), "Reconnect the GPU runtime"
print(f"Training Gaussian MNIST for 201 epochs on {torch.cuda.get_device_name(0)}")
PY

run="mnist_gaussian_seed123_$(date -u +%Y%m%d_%H%M%S)"
out="$project/exp/logs/$run"
echo "Saving to $out"

MPLBACKEND=Agg OMP_NUM_THREADS=1 python -u "$pilot/src_sfa/main.py" \
  --config mnist.yml \
  --runner mnist \
  --seed 123 \
  --exp "$project/exp" \
  --doc "$run"

grep -F 'max_epochs=201' "$out/stdout.txt"
ls -lh "$out/"*.ckpt
```

</details>

<details>
<summary>Evaluate clustering at seed 1001</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_gaussian.py" \
  --project "$project" \
  --run "$run" \
  --seed 1001
```

</details>

<details>
<summary>Repeat clustering at four more seeds</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

for seed in 1002 1003 1004 1005; do
  echo "Evaluation seed $seed"
  OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_gaussian.py" \
    --project "$project" --run "$run" --seed "$seed"
done
```

</details>

<details>
<summary>Pair posterior draws with posterior means</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

for seed in 1001 1002 1003 1004 1005; do
  echo "Evaluation seed $seed"
  OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_gaussian.py" \
    --project "$project" --run "$run" --seed "$seed" --compare-means
done
```

</details>

<details>
<summary>Measure posterior density</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_gaussian.py" \
  --project "$project" --run "$run" --seed 1001 --density
```

</details>

<details>
<summary>Measure reconstruction SSIM</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_ssim.py" \
  --project "$project" --run "$run" --seed 1001
```

</details>

<details>
<summary>Measure conditional image log density</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_ssim.py" \
  --project "$project" --run "$run" --seed 1001 --image-log-density
```

</details>

<details>
<summary>Evaluate EMNIST transfer</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_gaussian_seed123_20261126_172238"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_gaussian.py" \
  --project "$project" --run "$run" --seed 1001 --emnist
```

</details>

## 4. Mixture SFA on MNIST

The 201-epoch run retained epoch 176. Mean test hard NMI was **0.2979** and ARI was **0.1516** over the five evaluation seeds. Mixture SSIM was undefined because the decoder produced nonfinite pixels. The decoder probe records the failure and the density evaluation produced **−849.57**. [Per-seed outputs and diagnostics](results/mnist/mnist_mixture_seed123_20261126_185944)

<details>
<summary>Check the mixture model</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
work="/content/sfa-mnist-mixture-check"

unzip -oq "/content/drive/MyDrive/AdvDeep/mnist-mixture-check.zip" -d "$work"
cd "$work"

MPLBACKEND=Agg OMP_NUM_THREADS=1 python reproduction/mnist_mixture_preflight.py \
  --data "$project/data"
```

</details>

<details>
<summary>Run the two-epoch pilot</summary>

```bash
%%bash
set -eu

project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
work=$(mktemp -d /content/sfa-mnist-mixture-pilot.XXXXXX)
unzip -q "/content/drive/MyDrive/AdvDeep/mnist-mixture-pilot-t4.zip" -d "$work"
cd "$work"

ln -s "$project/data" data
ln -s "$project/data_test" data_test
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

run="mnist_mixture_pilot_seed123_$(date -u +%Y%m%d_%H%M%S)"
out="$project/exp/logs/$run"
echo "Saving to $out"

MPLBACKEND=Agg OMP_NUM_THREADS=1 python -u src_sfa/main.py \
  --config mnist.yml \
  --runner mnist_mixture \
  --seed 123 \
  --exp "$project/exp" \
  --doc "$run"

grep -F 'max_epochs=2' "$out/stdout.txt"
ls -lh "$out/"*.ckpt \
  "$out/samples/image_grid_epoch_0.png" \
  "$out/samples/postpi_grid_epoch_0.png"
```

</details>

<details>
<summary>Run the full model</summary>

```bash
%%bash
set -eu

project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
work=$(mktemp -d /content/sfa-mnist-mixture-full.XXXXXX)
unzip -q "/content/drive/MyDrive/AdvDeep/mnist-mixture-pilot-t4.zip" -d "$work"
cd "$work"

ln -s "$project/data" data
ln -s "$project/data_test" data_test

python - <<'PY'
from pathlib import Path
import torch
import yaml

path = Path("configs/mnist.yml")
cfg = yaml.safe_load(path.read_text())
assert cfg["training"]["n_epochs"] == 201
assert cfg["training"].pop("trainer_epochs") == 2
assert torch.cuda.is_available(), "Reconnect the T4 runtime"
path.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Training MNIST Mixture-SFA for 201 epochs on {torch.cuda.get_device_name(0)}")
PY

run="mnist_mixture_seed123_$(date -u +%Y%m%d_%H%M%S)"
out="$project/exp/logs/$run"
echo "Saving to $out"

MPLBACKEND=Agg OMP_NUM_THREADS=1 python -u src_sfa/main.py \
  --config mnist.yml \
  --runner mnist_mixture \
  --seed 123 \
  --exp "$project/exp" \
  --doc "$run"

grep -F 'max_epochs=201' "$out/stdout.txt"
ls -lh "$out/"*.ckpt
```

</details>

<details>
<summary>Check the metric dependency</summary>

```python
%pip install -q torchmetrics
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure
print("Dependency ready")
```

</details>

<details>
<summary>Evaluate mixture assignments</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_mixture_seed123_20261126_185944"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_mixture.py" \
  --project "$project" --run "$run" --seed 1001
```

</details>

<details>
<summary>Repeat across evaluation seeds</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_mixture_seed123_20261126_185944"

for seed in 1002 1003 1004 1005; do
  echo "Evaluation seed $seed"
  OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_mixture.py" \
    --project "$project" --run "$run" --seed "$seed"
done
```

</details>

<details>
<summary>Record the missing SSIM and affected batches</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_mixture_seed123_20261126_185944"
script="$project/reproduction/evaluate_mnist_ssim.py"

if ! grep -q 'def checked_score' "$script"; then
  echo "Colab still sees the older evaluator. Check the filename and replace it on Drive."
  exit 1
fi

OMP_NUM_THREADS=1 python "$script" \
  --project "$project" --run "$run" --seed 1001
```

</details>

<details>
<summary>Probe the failed decoder draw</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_mixture_seed123_20261126_185944"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_ssim.py" \
  --project "$project" --run "$run" --seed 1001 --probe-decoder
```

</details>

<details>
<summary>Measure conditional image log density</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_mixture_seed123_20261126_185944"

OMP_NUM_THREADS=1 python "$project/reproduction/evaluate_mnist_ssim.py" \
  --project "$project" \
  --run "$run" \
  --seed 1001 \
  --image-log-density
```

</details>

## 5. Matched-split VAE and Gaussian SFA

For this course extension the VAE created a fixed 55,000/5,000 train/validation split. Gaussian SFA reused its indices. We selected linear-probe regularization on validation data and evaluated on 10,000 test digits. Clean accuracy was **93.14%** for the VAE and **61.14%** for SFA. At noise standard deviation 0.5 the accuracies were **28.33%** and **21.93%**. [Full comparison](results/mnist/matched_noise_comparison.csv)

<details>
<summary>Create the shared split and train the VAE</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"

OMP_NUM_THREADS=1 python -u "$project/reproduction/train_mnist_vae.py" \
  --project "$project" \
  --seed 123 \
  --epochs 201
```

</details>

<details>
<summary>Select the archived VAE and fit its probe</summary>

```python
from pathlib import Path
import subprocess
import sys
import torch

project = Path("/content/drive/MyDrive/AdvDeep/SFA-Colab")
matches = []
for path in sorted((project / "exp/logs").glob("mnist_vae_seed123_*/best.pt")):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["epoch"] == 196 and round(ckpt["validation_loss"], 4) == 101.2434:
        matches.append(path.parent)

if len(matches) != 1:
    raise RuntimeError(f"Expected one matching epoch-196 checkpoint. Found: {matches}")

print("Evaluating:", matches[0], flush=True)
subprocess.run([
    sys.executable, str(project / "reproduction/evaluate_vae_probe.py"),
    "--project", str(project), "--run", str(matches[0]),
], check=True)
```

</details>

<details>
<summary>Evaluate the VAE under input noise</summary>

```bash
%%bash
set -eu
project="/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$project/exp/logs/mnist_vae_seed123_ffa1o9dz"

OMP_NUM_THREADS=1 python -u "$project/reproduction/evaluate_vae_noise.py" \
  --project "$project" --run "$run" --seed 1001
```

</details>

<details>
<summary>Train Gaussian SFA on the same split</summary>

```bash
%%bash
set -eu
cd "/content/drive/MyDrive/AdvDeep/SFA-Colab"

unzip -o mnist-sfa-matched.zip
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1

PYTHONPATH="$PWD/src_sfa:$PWD" python - <<'PY'
import torch
from runner_continuous import MNISTRunner, LightningModule

assert torch.cuda.is_available(), "PyTorch cannot access the GPU."
print("MNIST runner loaded on", torch.cuda.get_device_name(0), flush=True)
PY

python -u reproduction/train_mnist_sfa_split.py --project "$PWD"
```

</details>

<details>
<summary>Evaluate the matched SFA probe</summary>

```bash
%%bash
set -eu
cd "/content/drive/MyDrive/AdvDeep/SFA-Colab"
run="$PWD/exp/logs/mnist_sfa_matched_seed123_nknm3h7n"

python -m pip install -q "torchdiffeq==0.2.5"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  python -u reproduction/evaluate_sfa_probe.py \
    --project "$PWD" --run "$run"
```

</details>

For the original runtime reconnect, the annotated notebook gives the dependency installation before matched training and the probe ZIP extraction before evaluation. The gene-expression data search yielded no input files. Gene-expression and pendulum results are outside this completed workflow.

## Checkpoints and evaluation data

A checkpoint stores the weights learned at a particular training epoch. Each evaluation loads the checkpoint for its experiment. For example, the continuous Pinwheel CNF evaluation loads epoch 773 to generate new points, then compares them with a freshly drawn reference set using W1. The checkpoint inventory gives the filename and epoch for each reported model. Where a SHA-256 hash is available, it can be used to verify a downloaded file. [Checkpoint inventory](results/checkpoints.csv)

To locate a model, look up its experiment key in the run index and open `exp/logs/<run folder>/` in the archive. For the matched MNIST comparison, `exp/mnist_split_seed123.pt` contains the training and validation image indices used by both the VAE and Gaussian SFA. [Run index](results/runs.json) · [Shared project folder on Google Drive](https://drive.google.com/drive/folders/1Ey7W0SHHXS-eh3o26iO8G27hwLZ_RIWH?usp=sharing) · [Download SFA-Colab from Drive](https://drive.google.com/file/d/19G24iHpACupWIzT6VuhobhdckdXg1quZ/view?usp=sharing)

The repository includes the evaluation scripts, per-seed metrics, summary tables and selected figures. The linked archive holds the model weights, shared split, datasets and full training logs. [Results](results/) · [Changes to the authors’ code](docs/source-changes.md)
