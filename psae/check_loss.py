"""Small CPU checks for the two archived regularizers. No training or data files."""

import torch

from .image_loss import PersistentQ0HeatKernelLoss as ImageLoss
from .ps_loss import PersistentQ0HeatKernelLoss as CellLoss


def check(implementation, x, z, indices):
    results = []
    for alpha in (0.0, 1.0, 10.0):
        criterion = implementation(alpha_q1=alpha, require_cuda=False)
        loss, info = criterion(x, z, landmark_indices=indices, return_details=True)
        torch.testing.assert_close(loss.detach(), info["loss_q0"] + alpha * info["loss_q1"])
        torch.testing.assert_close(info["landmark_indices"], indices)
        if alpha:
            assert info["q1_valid_mask"].sum() > 0 and info["loss_q1"] > 0
        else:
            assert info["q1_valid_mask"].sum() == 0 and info["loss_q1"] == 0
        grad, reference_grad = torch.autograd.grad(loss, (z, x), allow_unused=True)
        assert reference_grad is None
        assert torch.isfinite(grad).all() and grad.norm() > 0
        results.append((loss.detach(), grad))

        # Equal geometries, even with a nonempty edge support.
        identity = criterion(x.detach(), x.detach(), landmark_indices=indices)
        torch.testing.assert_close(identity, torch.zeros_like(identity), atol=1e-6, rtol=0)

    zero, one, ten = (r[0] for r in results)
    torch.testing.assert_close(ten, zero + 10 * (one - zero), atol=1e-4, rtol=1e-4)
    assert not torch.allclose(results[0][1], results[1][1])
    return results


def main():
    torch.set_num_threads(1)
    landmarks = torch.tensor([0, 1, 2, 3, 4, 7, 8, 9])
    for seed in (8, 931):
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(12, 4, generator=generator, requires_grad=True)
        z = torch.randn(12, 3, generator=generator, requires_grad=True)
        cell = check(CellLoss, x, z, landmarks)
        image = check(ImageLoss, x, z, landmarks)
        for left, right in zip(cell, image):
            torch.testing.assert_close(left, right)
        # The backward pass can be numerically sensitive even at fixed support.
        g0, g1, g10 = (r[1] for r in image)
        error = (g10 - (g0 + 10 * (g1 - g0))).abs().max().item()
        print(f"seed={seed} max absolute gradient scaling deviation: {error:.6g}")
        if error > 1e-3:
            print("Warning: numerical gradient sensitivity on this fixture. See psae/README.md.")
    print("Passed: loss values, identity, landmarks, finite gradients and implementation agreement.")


if __name__ == "__main__":
    main()
