# Structured Flow Autoencoder reproduction

We used the authors’ repository to study Pinwheel generation and MNIST representations. A separate course experiment compares a conventional VAE and Gaussian SFA on the same MNIST split. The notebook opens in review mode so teammates can inspect the completed work before choosing experiments to rerun.

## Start here

Open [the course notebook](notebooks/SFA.ipynb). For Colab before the branch is published, copy this repository folder to `MyDrive/AdvDeep/course-fork` and upload the notebook through **File → Upload notebook**. After publication, open it through Colab’s GitHub tab by selecting the fork and the `course-reproduction` branch. To review locally, open the notebook from this repository in a Python Jupyter environment with pandas, matplotlib and IPython.

Leave `TRAIN` and `EVALUATE` empty to display the archived results. To repeat an experiment, add its key to the relevant set in Section 1 and run the sections in order. The notebook prints the selected archive path. Existing Colab checkpoints belong under `MyDrive/AdvDeep/SFA-Colab/exp/logs`. For local reruns, set the environment variable `SFA_ARCHIVE` to the downloaded SFA-Colab folder before starting Jupyter. For a fresh matched comparison, train the VAE first to create the saved 55,000/5,000 split.

| Folder | Contents |
|---|---|
| notebooks/ | One ordered notebook for review, training and evaluation |
| src_sfa/, models/, dataloader/, configs/ | Authors’ implementation and configurations, with the documented course changes |
| reproduction/ | Course training and evaluation scripts, including the VAE and matched-split comparison |
| results/pinwheel/ | Metrics, configuration snapshots and representative figures |
| results/mnist/ | Summary tables and per-run evaluation records |
| docs/ | Source changes and original README |

The [run index](results/runs.json) maps notebook keys to historical checkpoint directories. The [checkpoint inventory](results/checkpoints.csv) records available identifiers. Keep trained weights, split tensors, raw datasets, TensorBoard logs and full training archives on Drive. Commit compact evidence such as per-seed JSON, comparison tables and selected figures. Teammates can review every archived section without downloading checkpoints.

## Interpreting the results

* The corrected authors’ CNF sampling route gave normalized W1 **0.3587** on 10,000 fresh reference points. The earlier reproduction evaluator gave **0.3467**. The published numerical target remains unresolved. [Authors’ route result](results/pinwheel/pinwheel_cnf_seed123/author_sample_seed1001.json)
* The mixture MNIST checkpoint had higher hard NMI and ARI than the Gaussian checkpoint across the five reported evaluation seeds. The mixture SSIM remained undefined because decoding produced nonfinite values. [MNIST summary](results/mnist/summary.csv)
* On the matched 10,000-digit test set the VAE probe reached **93.14%** clean accuracy and Gaussian SFA reached **61.14%**. The VAE retained higher absolute accuracy at all tested noise levels. [Noise comparison](results/mnist/matched_noise_comparison.csv)

See [source changes](docs/source-changes.md) and the [original project instructions](docs/UPSTREAM_README.md). Archived outputs came from several historical runs. The consolidated notebook brings their procedures into one checkout. A complete rerun of all training stages on this branch is pending.
