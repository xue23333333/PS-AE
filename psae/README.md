# Persistent spectral regularization

The two experiment modules expose the same public class name for historical
compatibility. Both implement the vertex term and the optional edge term.
Use the module that corresponds to the experiment.

| Experiment | Module | Landmark fraction | Edge coefficient in the combined model |
|---|---|---:|---:|
| PBMC, RNA or ATAC | `psae.ps_loss` | 0.20 | 10 |
| CDRP, single-cell images | `psae.image_loss` | 0.75 | 1 |

Set `alpha_q1=0` for the vertex-only model. Disable the entire regularizer
for the unregularized baseline. The constructor default of 1 for the edge
coefficient is **not** the combined PBMC setting.

## Example

Run from the repository root with PyTorch installed.

```python
import torch
from psae.ps_loss import PersistentQ0HeatKernelLoss

torch.manual_seed(8)
x = torch.randn(64, 50)
z = torch.randn(64, 8, requires_grad=True)  # replace with encoder(x) in training
regularizer = PersistentQ0HeatKernelLoss(
    landmark_ratio=0.20, alpha_q1=10.0, require_cuda=False
)
loss, details = regularizer(x, z, return_details=True)
loss.backward()
print(loss.item(), details["loss_q0"], details["loss_q1"])
print(details["q1_valid_mask"], details["landmark_indices"])
```

Use the same sample order for `x` and `z`. Each tensor has shape
`[batch, ...]`, with at least three samples. Features are flattened internally.
The archived constructor defaults to CUDA. For GPU use, move the loss module
and both inputs to the same device. To repeat a particular comparison, pass
the same unique, in-range landmark rows as `landmark_indices` to both calls.

## Computation and training conventions

The input supplies the fixed reference. The two spaces are separately
normalized by RMS pairwise distance. Five input minimum spanning tree length
quantiles (0.1, 0.3, 0.5, 0.7, 0.9) define the thresholds. Both branches
share a random landmark subset. The defaults use sigmoid temperature 0.05,
heat time 1, the component solver and matrix heat kernels. The edge support
and filled triangles are determined from the input only. The edge loss averages
over thresholds containing a landmark edge. It contributes zero if none do.
The relative cutoff for the numerical pseudoinverse defaults to 1e-5.

The returned scalar is `loss_q0 + alpha_q1 * loss_q1`. Apply the external
regularization multiplier once, outside the module. The diagnostics are
detached. The PBMC runs used external multipliers 1 for RNA and 0.04 for ATAC.
The image runs used per-image channel standardization for this loss, posterior
samples and a queue of up to three detached preceding batches alongside the
16 current samples. The queue and gradient-based calibration of the external
coefficient belong to the training loop. Neither is performed by this module.

## Checks and numerical limits

Run `python -B -m psae.check_loss` for two small CPU fixtures. The checks
cover zero discrepancy for identical geometry, contribution of the edge
term, fixed landmarks, finite latent gradients, detached reference inputs
and agreement between the two ordinary execution paths.

The script also reports the largest coordinatewise deviation from the
gradient identity `g(10) = g(0) + 10 * (g(1) - g(0))` at fixed inputs
and landmarks, where `g(a)` is the latent gradient at edge coefficient
`a`. On CPU with PyTorch 2.14.0 and float32, the deviation was about
1.7e-6 for seed 8 and 146 for seed 931. Both versions gave the same
results on these inputs. This diagnostic illustrates that finite gradients
can be numerically sensitive. It does not establish how often this occurred
in the training runs. The historical computation is preserved. Changing
the solver or introducing ridge stabilization changes the numerical
comparison and should be reported separately.

## Provenance

- `ps_loss.py` contains the loss class extracted from the PBMC Full
  experiment's modified `src/models/approx_based.py` in the
  [scTopoGAN](https://github.com/AkashCiel/scTopoGAN) workflow.
  The archived parent file has SHA-256
  `a3ce5596399a273c18f1814a2f2f030ea8d49323ffd4ccbe350886681d59eeda`.
  The extracted class matches the archived class at the Python syntax-tree
  level. Unrelated dependencies were removed and comments translated.
  It retains the historical `critical_ratio` alias and startup message.
  The scTopoGAN license is included in [LICENSE-scTopoGAN.txt](LICENSE-scTopoGAN.txt).
- `image_loss.py` is the image workflow's archived
  `ps_loss_new_20261013.py`, source SHA-256
  `6f10d2f06d09a18d98078aca2caa243a7554504534fd054212c4e31fda23ade9`,
  with comments translated and source line endings normalized.
  This variant adds detached diagnostics and retries failed component
  pseudoinverses with increasing diagonal jitter. The implementation does
  not indicate whether this fallback was triggered in any historical run.
  Separate source files retain the per-experiment behavior for inspection.

These are loss modules. Their provenance does not establish the identity
of every historical job's environment, configuration or checkpoint.
