# CDRP · Fig. 4

This experiment conditions a latent diffusion model on a gene expression profile,
generates a five-channel single-cell image and asks whether its features retrieve
the compound that supplied the profile. The retrieval target is compound identity.
The gallery contains real cells from all 96 test compounds.

## Reproduce the numerical results

Run from `experiments/cdrp` with Python, NumPy and pandas. These checks use the
released tables only and require neither weights nor a GPU.

```bash
python verify.py
python paired_test.py
```

* `verify.py` checks the indices and recomputes retrieval rates from 276,900
  ranks, the 300 evaluation rows, 100 summaries, paired intervals and the
  guidance curves. FID and KID are aggregated from archived run values.
  The optional image check is skipped when the example crops are absent.
* `paired_test.py` checks 60 paired contrasts using compound resampling
  (20,000 bootstrap draws), 100,000 paired sign flips and Holm correction
  across 20 comparisons within each protocol. Seeds are averaged before
  resampling compounds. The resampling seed is 20261215.

At guidance 3 with real profiles, Inception top-5 was 12.25% for Q0+Q1
and 11.92% for Q0. The paired difference was +0.33 percentage points
(95% bootstrap interval −1.47 to +2.11). No contrast survived the
within-protocol adjustment.

## Split and files

All tables are in `data/`. The train/test indices preserve the original
zero-based array order (`write_idx`), compound identifier (`k_bs13`),
plate, well, metadata row, profile fingerprint and pairing verdict.
The compound split is reproduced by sampling 96 of the sorted 960
non-control IDs with Python's `random.Random(0).sample`. The historical
match used the first 13 characters of `broad_sample` and the expression
table's `BROAD_CPD_ID`. Four duplicate training matches took the last
record in file order. Dose and exposure time were not matched separately.
Of the training crops, 98,141 had a matched profile, 5,520 were assigned
the mean negative-control profile and 120 were vehicle controls.

| Files | Contents |
| --- | --- |
| `train_index.csv.gz`, `test_index.csv.gz` | 103,781 training rows (864 compounds and DMSO) and 11,520 test rows (96 compounds × 120 cells) |
| `gallery.csv`, `queries.csv`, `shuffle.csv` | Gallery, 960 fixed query rows and the compound permutation used for the shuffled control |
| `regularization.csv`, `model_metadata.csv` | Branch settings, seed, model and index hashes, hardware and optimization metadata |
| `ranks.csv.gz`, `per_compound.csv.gz` | One-based ranks keyed by test row and the 27,900 compound-level results |
| `runs.csv`, `summary.csv` | Per-seed metrics and means with sample SD over three seeds |
| `paired.csv`, `stats.csv`, `differences_vs_Q0.csv` | Paired intervals, tests and scale-dependent contrasts |
| `panel_a.csv`, `panel_g_legend.csv` | Figure metadata |

The split separates compounds. Plate and scaffold overlap and interim
monitoring on test data limit claims of independent validation. The original
queries include 37 rows without an eligible profile. Sampling preserves all
960 rows in order, and scoring retains 923 rows from 93 compounds.

For each feature space, average real-cell embeddings by gallery compound
and rank those centroids by cosine similarity to each generated image.
`inc1` and `inc5` use Inception-v3. `lat1` and `lat5` use the same 20k
Base VAE (seed 0) across branches. Rates are percentages averaged over
queries within each compound, then equally over compounds. KID is scaled
by 1,000. The four arms are Base, TopoAE, Q0 and Q0+Q1, with seeds 0–2.
Real conditioning uses 23 guidance scales (1 to 12 in steps of 0.5).
Null and shuffled controls use scale 3.

## Training and pixel-level evaluation

The scripts under `training/` are portable adaptations of the research code.
The table checks above have been run. The GPU workflow below has not been
retrained or validated end to end with this port. This release omits
checkpoints, crops, expression arrays and the upstream crop preparation
pipeline. The indices alone cannot regenerate the input pixels.

Consult [BBBC047](https://bbbc.broadinstitute.org/BBBC047) and
[Rosetta](https://broad.io/rosetta/) for source data. Supply prepared,
row-aligned arrays under `$CDRP_WORK/morphdata_v3/` for both splits.

* `train_img_5c.npy`, `test_img_5c.npy` — uint8, shape (N,128,128,5).
  Channel order is Hoechst, ERSyto, ERSytoBleed, Ph_golgi and Mito.
  Stored intensities are divided by 16 and clipped to 8 bits during
  preparation. The loader maps these stored values to [−1,1].
* `train_gene.npy`, `test_gene.npy` — float32, shape (N,977).
  The sampling script checks the first 16 hexadecimal characters of the
  archived MD5 fingerprint of each query profile's raw bytes.

Use a CUDA environment with PyTorch (archived runs used 2.5.1+cu124),
torchvision, NumPy, pandas, LPIPS, pytorch-fid and the dependencies of
[MorphDiff](https://github.com/biomap-research/MorphDiff). Set
`MORPHDIFF_ROOT` to the directory containing its `ldm` package. This port
imports the encoder, decoder, U-Net and DDIM implementation externally.
The TopoAE control is adapted from
[topological-autoencoders](https://github.com/BorgwardtLab/topological-autoencoders)
under the [included license](training/LICENSE-TopoAE.txt).
Use only trusted checkpoints. LPIPS and Inception may require external weights.

Example commands for one branch and seed, from this directory in Bash
with a fresh working directory and the prepared arrays already in place.

```bash
export CDRP_WORK="$PWD/run"
export PYTHONPATH="$PWD/../..:${MORPHDIFF_ROOT:?set MORPHDIFF_ROOT}:${PYTHONPATH:-}"
python training/train_vae.py --arm base --seed 0 --data npy5c \
  --img-path "$CDRP_WORK/morphdata_v3/train_img_5c.npy" \
  --total-steps 20000 --batch 16 --amp bf16 --out "$CDRP_WORK/line1_runs/base_s0"

python training/ft_monitor.py --name ft_q0q1_a1_normx --run-name q0q1_s0 \
  --reg-arm q0q1 --alpha-q1 1 --base-ckpt "$CDRP_WORK/line1_runs/base_s0/checkpoints/step020000.pt" \
  --out-root "$CDRP_WORK/ft" --total-steps 5000 --batch 16 --tp-batch 64 \
  --landmark-ratio 0.75 --amp bf16

vae="$CDRP_WORK/ft/runs/q0q1_s0/checkpoints/step025000.pt"
python training/evaluate.py export --arm q0q1 --seed 0 --vae "$vae"
python training/s2_train_v3.py --arm q0q1_s0 --seed 0 --exp q0q1_s0 \
  --stop_step 30000 --max_steps 50000 --eval_at 15000,30000

ck="$CDRP_WORK/line1_runs/stage2_v2/q0q1_s0/ckpt_step030000.pt"
python training/evaluate.py sample --arm q0q1 --seed 0 --vae "$vae" \
  --diffusion "$ck" --cfg 3 --condition real --images "$CDRP_WORK/sample.npy"
python training/evaluate.py score --arm q0q1 --seed 0 --images "$CDRP_WORK/sample.npy"
```

Reuse the 20k checkpoint and optimizer state across the four 5k branches
within each seed. The fine-tuning loop keeps its internal sampling seed at
0. Set `--run-name` and downstream tags consistently. The legacy `--name`
key is superseded by `--run-name` for output naming. Use
`--reg-arm q0 --alpha-q1 0 --no-reg` for Base, `--reg-arm tpae --alpha-q1 0`
for TopoAE and `--reg-arm q0 --alpha-q1 0` for Q0. Sample from the 30k
EMA checkpoint with 50 DDIM steps. Give each sample file a distinct name
and retain the fixed query order for scoring.
