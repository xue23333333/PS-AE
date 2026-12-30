# PBMC RNA–ATAC alignment (Figure 3)

## Verify the reported summaries on a CPU

From the repository root, run `python experiments/single_cell/verify.py` with NumPy, pandas and SciPy installed. No checkpoints or cell-level data are needed.

* `data/runs.csv` contains the 800 retained fits. Keys are cohort, method, encoder seed (ae) and GAN seed (gan). The configuration digests refer to the original study runs. CTM and SCTM are percentages. PH measures distortion during the ATAC-to-RNA alignment. LISI measures mixing by assay.
* `data/recall_runs.csv` contains counts and recall percentages for seven cell types in each fit. The script reconstructs CTM from these counts. SCTM, PH and LISI are archived measurements. Recomputing them from individual predictions or embeddings requires the corresponding cell-level artifacts.
* The remaining tables give the checks for the figure and manuscript. `selected_runs.csv` identifies the four displays in panel a by absolute deviation from each method's unrounded mean CTM. `ae_means.csv` averages the ten GAN fits within each encoder seed. `metrics.csv` gives means and sample standard deviations across ten such means. `by_type.csv` reports recall by type and the contribution to the CTM change. `paired_changes.csv` compares Q0+Q1 with Q0 for matched encoder seeds.

The full set has 10,412 cells per assay. The partial set has 7,349 per assay, with 5,249 shared. For full PBMC the estimated CTM change is +10.56 percentage points (paired 95% t interval 1.66 to 19.46). PH error increases by 38.14 (30.82 to 45.46). Each interval measures training variability on fixed cells. Full and partial cells overlap. A pilot on partial PBMC informed the edge weight, so this comparison is exploratory.

## Train a new run

Obtain the processed 10x Genomics Multiome PBMC matrices (`pbmc_granulocyte_sorted_10k`, version 1.0.0) from the [scTopoGAN repository](https://github.com/AkashCiel/scTopoGAN). See [scTopoGAN](https://doi.org/10.1093/bioadv/vbad171) and [Topological Autoencoders](https://proceedings.mlr.press/v119/moor20a.html). The original upstream commit was not recorded here. `inputs.sha256` identifies the seven local reference CSV files by byte content. Line endings can affect these hashes. Use the folder containing `RNA_PCA.csv`, `ATAC_LSI.csv`, `annotations.csv`, `Partial_RNA.csv`, `Partial_ATAC.csv` and the two `annotations_Partial_*.csv` files. The reader checks the dimensions, overlap and alignment of annotation indices.

The training adapter requires PyTorch with CUDA, scikit-learn and harmonypy with `compute_lisi` in addition to the analysis dependencies. Run from the repository root, for example:

```bash
python -m experiments.single_cell.train --data "/path/to/Data/PBMC Multiome" \
    --cohort Full --method Q0+Q1 --ae-seed 0 --output rerun/full_q01_0.csv
```

One invocation fits an encoder pair and runs all ten GAN seeds. It writes a new CSV of aggregate metrics only. For the full grid, use the unique cohort, method and ae combinations in `data/runs.csv`, with separate output paths. Both cohorts use methods AE, TopoAE, Q0 and Q0+Q1. The usual encoder seeds are 0–9. Partial Q0+Q1 replaces seed 8 with 10 after the original ATAC eigensolver failure. Only nine seeds are shared for this paired comparison. The descriptive summaries still use all ten.

The adapter consolidates the study's training and evaluation paths for a fresh run. It omits the original scheduler, checkpoint caches, ancillary plots and unrelated experimental branches. It is not a bitwise replay of the historical jobs. The archived tables are the source for the reported estimates. Re-running the full grid and comparing outputs across environments remain separate checks.

### Protocol

Both modalities use 50 input coordinates, two hidden layers of 32 units and an eight-dimensional code. Each AE uses a random 80/20 split (random state 42), up to 200 epochs, batches of 64 and Adam with learning rates 0.0005 for RNA and 0.00005 for ATAC. The best validation weights are restored upon early stopping. Otherwise the final weights are used. The TopoAE coefficient is 2 for RNA and 0.08 for ATAC. PS-AE uses 1 and 0.04, a landmark fraction of 0.20 and edge weight 0 or 10.

All cells are embedded for alignment, including the AE validation cells. The GAN fits the unpaired mapping from ATAC to RNA over 500 epochs with batches of 128. A uniform five-neighbor vote in eight-dimensional RNA space yields the type and subtype predictions. The PH score compares normalized lengths of edges selected by a minimum spanning tree in either ATAC space, before and after GAN mapping. Each shuffled batch of at most 256 cells has equal weight. During TopoAE training the analogous sum is divided by batch size. LISI uses the modality label and perplexity 30.

The code adapts the scTopoGAN and TopoAE implementations. Their respective [MIT](notices/scTopoGAN.txt) and [BSD-3-Clause](notices/TopoAE.txt) notices are included. Dataset access follows the upstream terms. No cell identifiers, original assay matrices, per-cell predictions or trained weights are bundled here.
