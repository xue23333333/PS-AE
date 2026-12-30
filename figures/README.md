# Figure sources

Run `python verify.py --figures` at the repository root for a CPU check and four PNG previews. The scripts read the supplied tables and projections offline. Each writes `preview.png` next to its source. To export individual panels, run the corresponding command below.

| Figure | Command from repository root | Panels available from this checkout |
| --- | --- | --- |
| 1. Landmark heat kernels and study design | `python figures/fig1/draw_fig1.py --panels` | a–e |
| 2. Support, reduction and subsampling | `python experiments/mathematical/draw_fig2.py --panels` | a–e |
| 3. PBMC alignment | `python figures/fig3/draw_fig3.py --panels` | a–f |
| 4. CDRP retrieval | `python figures/fig4/draw_fig4.py --panels` | b–g |

The default full export includes PDF and SVG. Rasterized layers, such as dense point clouds, remain rasterized in vector files. Fonts may vary with the local Matplotlib installation.

* **Figure 1** uses illustrative geometry, example kernels, aggregated PBMC displays and two-dimensional projections. The overview in the main README shows panels a–e. Panel f additionally needs the original `figures/fig1/data/train_cell.npz` and `figures/fig1/data/cdrp.npz` example archives.
* **Figure 2** uses [coordinates, reference kernels, and draw-level values](../experiments/mathematical/data). See the [numerical reproduction instructions](../experiments/mathematical).
* **Figure 3** uses [run and cell-type tables](../experiments/single_cell/data) and saved display coordinates in `fig3/panel_a.csv.gz`. The selected runs minimize the absolute deviation from the corresponding method's unrounded mean cell-type matching rate. The script reuses these coordinates rather than fitting a new projection.
* **Figure 4** uses [CDRP scores and paired comparisons](../experiments/cdrp/data). Panel a requires the original `experiments/cdrp/data/examples.npz` archive of real and generated cell crops. The verification script checks its digest if present.

The three external image archives are omitted. When they are unavailable the scripts skip the corresponding panels and preserve the original panel letters.
