# Numerical examples (Figure 2)

From the repository root, run

```bash
python experiments/mathematical/reproduce.py --resample
python experiments/mathematical/draw_fig2.py --preview
```

The first command compares the numerical examples against the CSV files in [data](data). Omitting `--resample` reuses the stored draws for the last example. The second command checks the plotting inputs and writes a PNG. Both run on CPU.

### Four landmarks

The first four rows of `square.csv`, `rhombus.csv` and `shifted_B.csv` are the landmarks. The remaining eight are axial points. All distances use three coordinates. Five quantiles of input minimum spanning tree edge lengths give the same threshold here. The shared edge operator uses the four sides of the square.

* `panel_b.csv` records the thresholds, geometry, independently rebuilt complex and edge loss. `edge_X.csv`, `edge_Z.csv` and `edge_B.csv` store the corresponding edge heat kernels.
* `angle.csv` records 181 configurations from 45° to 90°. The vertex and edge discrepancies use the squared Frobenius norm of the reference heat kernel plus 1e-8 in the denominator. At 60° the diagonal BD enters the independently rebuilt complex and two triangles fill the loop. The four common sides alone cannot detect that change.

### Reduction and sampling

* `edge_reduction.csv` compares exact elimination with two regularized scalar examples at 2,001 points.
* `vertex_draws.csv` contains 500 draws without replacement from 512 non-landmarks at each of five subset sizes. Six landmarks remain fixed. The table records Frobenius errors against the full reduction using either population-adjusted time or a common time. The regeneration uses one NumPy PCG64 stream seeded with 20261220, in ascending subset size. `vertex_sampling.csv` contains the means and their standard errors.

These calculations use double precision on small examples. Training uses the [experiment-specific PyTorch implementations](../../psae).
