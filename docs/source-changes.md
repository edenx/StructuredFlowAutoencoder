# Differences from the released implementation

The fork starts at upstream commit `05e89071f6bae502eedfd3464fad4e8f75f506c1`. From the repository root, use `git diff 05e8907 HEAD -- src_sfa models configs dataloader` for the exact changes. The training counts, seeds and evaluation sample sizes for the completed analyses appear in the notebook and saved run records.

| Source file | Course change and reason |
|---|---|
| src_sfa/main.py | Accept an explicit checkpoint for continuous Pinwheel sampling so an evaluation can target the recorded model. |
| src_sfa/runner_continuous.py | Route Pinwheel samples to the existing W1 branch, use the supplied checkpoint and put fresh evaluation CSVs in the sample directory. Fix the undefined CNF sampling length. Place the Pinwheel prior on the training device and copy scatter coordinates to CPU for Matplotlib. Align SSIM with the image device and convert scalar scores for aggregation. Use a single-GPU strategy where applicable and defer gene-data imports for MNIST and Pinwheel. |
| src_sfa/sfa_llk.py | Size the plain MLP input from the actual time embedding, latent embedding and flattened observation width. The released dimensions disagreed for 2-D observations. |
| src_sfa/sfa.py | Use explicit MLP imports and put scalar time on the observation device before the Fourier transform. |
| src_sfa/runner_mixture.py | Use the installed Lightning namespace and single-GPU strategy, align sample and plot tensors with their devices, enable gradients for the likelihood trace in validation and use the categorical dimension for the mixture embedding. An optional trainer epoch override supported historical pilots. |
| models/nn.py | Allocate one-hot labels on the same device as their input. |

The synthetic Pinwheel generator and released YAML files are inherited from upstream. The conventional VAE, linear probes, noise study, matched split and auxiliary evaluation scripts are course additions. The repository’s Pinwheel W1 branch uses Euclidean costs normalized within each batch before optimal transport.

The original working notebook included environment recovery, pilot runs and temporary ZIP overlays. The course notebook uses one setup and full-run sections. The downloaded SFA-Colab archive remains the source of checkpoints, logs and historical evaluation records.
