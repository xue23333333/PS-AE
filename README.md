# PS-AE

**Learning with persistent heat kernels on landmark vertices and edges**

The persistent spectral autoencoder (PS-AE) compares heat diffusion before and after encoding. A common set of landmark vertices and oriented edges identifies which entries of the two heat kernels to compare. The vertex term is denoted by Q₀ and the edge term by Q₁.

![PS-AE loss, landmark construction, vertex and edge heat kernels, and PBMC label transfer](figures/overview.png)

## Reproduce the analyses

The CPU checks use the numerical examples and experiment tables in this repository. They require no network access after installation, no training data and no model weights. From the repository root, run

```bash
python -m pip install -r requirements.txt
python verify.py --resample --figures
```

For just the numerical and statistical checks, run `python verify.py`. Each run first checks [39 input files](analysis_inputs.sha256) against their SHA-256 digests. With PyTorch installed, add `--loss` to exercise both loss implementations and print the gradient diagnostic. Training is a separate step with experiment-specific dependencies.

| Directory | Contents |
| --- | --- |
| [PS-AE](psae) | PyTorch loss modules, landmark settings, a usage example and numerical checks |
| [Numerical examples](experiments/mathematical) | Figure 2, including the square-to-rhombus deformation and 2,500 subsampling draws |
| [PBMC alignment](experiments/single_cell) | Figure 3, RNA–ATAC training and label transfer, 800 retained runs and seven cell-type breakdowns |
| [CDRP image generation](experiments/cdrp) | Figure 4, VAE and diffusion training, sampling, 276,900 query ranks and paired compound analyses |
| [Figure sources](figures) | Plotting commands, inputs and panel coverage for Figures 1–4 |

## What the two studies measure

**PBMC.** After mapping ATAC codes to the RNA space, five RNA neighbors vote on each ATAC cell's label. On the full dataset, mean cell-type matching increased from 38.85% with Q₀ to 49.41% with Q₀ + Q₁. The alignment PH error also increased. The [paired comparisons](experiments/single_cell/data/paired_changes.csv) describe variability over training seeds on the same cells.

**CDRP.** A gene expression profile conditions the generation of a five-channel U2OS cell image. Its features query a gallery of 96 compounds. At guidance scale 3, mean Inception top-5 retrieval was 11.92% with Q₀ and 12.25% with Q₀ + Q₁. The [paired difference](experiments/cdrp/data/paired.csv) was +0.33 percentage points (95% compound bootstrap interval −1.47 to +2.11).

## Data and checkpoints

* The PBMC workflow uses processed matrices from [scTopoGAN](https://github.com/AkashCiel/scTopoGAN). The [input checksums](experiments/single_cell/inputs.sha256) identify the reference files.
* The image workflow uses [BBBC047](https://bbbc.broadinstitute.org/BBBC047) and [Rosetta](https://broad.io/rosetta/). See the [CDRP input specification](experiments/cdrp) for the prepared arrays, split indices and required [MorphDiff](https://github.com/biomap-research/MorphDiff) dependency.

This repository contains analysis tables, plotting inputs and portable training scripts. The original assay matrices, image crops, expression arrays and trained checkpoints are omitted. Figures 1f and 4a require external image archives. The CPU checks verify archived results. Full GPU retraining with the portable scripts remains unverified.

Third-party notices are included with the [loss modules](psae), [single-cell workflow](experiments/single_cell/notices) and [image workflow](experiments/cdrp/training/LICENSE-TopoAE.txt). The source datasets retain their providers' terms.
