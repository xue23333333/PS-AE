"""Five-channel VAE objective with per-channel LPIPS, KL and adaptive adversarial terms."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def adopt_weight(weight, global_step, threshold=0, value=0.0):
    if global_step < threshold:
        weight = value
    return weight


def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def vanilla_d_loss(logits_real, logits_fake):
    d_loss = 0.5 * (
        torch.mean(torch.nn.functional.softplus(-logits_real))
        + torch.mean(torch.nn.functional.softplus(logits_fake))
    )
    return d_loss


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class NLayerDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d):
        super().__init__()
        layers = []
        channels = input_nc
        for level in range(n_layers):
            width = min(ndf * 2 ** level, 512)
            if level:
                layers.append(norm_layer(channels))
            layers.extend([nn.Conv2d(channels, width, 4, stride=2, padding=2),
                           nn.LeakyReLU(.2, inplace=True)])
            channels = width
        width = min(ndf * 2 ** n_layers, 512)
        layers.extend([norm_layer(channels), nn.Conv2d(channels, width, 4, stride=1, padding=2),
                       nn.Conv2d(width, 1, 4, stride=1, padding=2)])
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PerceptualLoss(nn.Module):

    def __init__(self, backend="vgg", device="cuda"):
        super().__init__()
        import lpips as lpips_pkg
        self.net = lpips_pkg.LPIPS(net=backend, verbose=False, spatial=False).to(device).eval()
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x, y):
        C = x.shape[1]
        if C == 3:
            d = self.net(x.contiguous(), y.contiguous())
            return d.reshape(-1, 1, 1, 1)
        total = 0.0
        for c in range(C):
            total = total + self.net(x[:, c:c + 1].repeat(1, 3, 1, 1).contiguous(),
                                     y[:, c:c + 1].repeat(1, 3, 1, 1).contiguous())
        return (total / C).reshape(-1, 1, 1, 1)


class VAELoss(nn.Module):

    def __init__(self, disc_start, disc_in_channels, logvar_init=0.0, kl_weight=1.0,
                 pixelloss_weight=1.0, disc_num_layers=3, disc_factor=1.0, disc_weight=1.0,
                 perceptual_weight=1.0, disc_loss="hinge", disc_norm="batch",
                 perceptual_backend="vgg", device="cuda"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.kl_weight = kl_weight
        self.pixel_weight = pixelloss_weight
        self.perceptual_weight = perceptual_weight
        self.perceptual_loss = PerceptualLoss(perceptual_backend, device)
        self.logvar = nn.Parameter(torch.ones(size=()) * logvar_init)

        norm_layer = nn.BatchNorm2d if disc_norm == "batch" else nn.InstanceNorm2d
        self.discriminator = NLayerDiscriminator(
            input_nc=disc_in_channels, n_layers=disc_num_layers, norm_layer=norm_layer
        ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        self.disc_loss = hinge_d_loss if disc_loss == "hinge" else vanilla_d_loss
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]
        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        return d_weight * self.discriminator_weight

    def forward(self, inputs, reconstructions, posteriors, optimizer_idx, global_step,
                last_layer=None, split="train", return_parts=False):
        rec_loss = torch.abs(inputs.contiguous() - reconstructions.contiguous())
        p_loss = None
        if self.perceptual_weight > 0:
            p_loss = self.perceptual_loss(inputs, reconstructions)
            rec_loss = rec_loss + self.perceptual_weight * p_loss

        nll_loss = rec_loss / torch.exp(self.logvar) + self.logvar
        nll_loss = torch.sum(nll_loss) / nll_loss.shape[0]
        rec_mean = torch.sum(rec_loss) / rec_loss.shape[0]
        kl_loss = posteriors.kl()
        kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]

        if optimizer_idx == 0:
            logits_fake = self.discriminator(reconstructions.contiguous())
            g_loss = -torch.mean(logits_fake)
            if self.disc_factor > 0.0:
                try:
                    d_weight = self.calculate_adaptive_weight(nll_loss, g_loss, last_layer=last_layer)
                except RuntimeError:
                    d_weight = torch.tensor(0.0, device=inputs.device)
            else:
                d_weight = torch.tensor(0.0, device=inputs.device)

            disc_factor = adopt_weight(self.disc_factor, global_step,
                                       threshold=self.discriminator_iter_start)
            loss = nll_loss + self.kl_weight * kl_loss + d_weight * disc_factor * g_loss
            log = {
                "total_loss": loss.detach(), "logvar": self.logvar.detach(),
                "kl_loss": kl_loss.detach(), "nll_loss": nll_loss.detach(),
                "rec_loss": rec_mean.detach(),
                "d_weight": d_weight.detach() if torch.is_tensor(d_weight) else d_weight,
                "disc_factor": torch.tensor(float(disc_factor)),
                "g_loss": g_loss.detach().mean(),
            }
            if return_parts:
                log["_nll"] = nll_loss
                log["_kl"] = kl_loss
                log["_gloss"] = g_loss
                log["_dweight"] = d_weight
                log["_discfactor"] = disc_factor
            return loss, log

        if optimizer_idx == 1:
            logits_real = self.discriminator(inputs.contiguous().detach())
            logits_fake = self.discriminator(reconstructions.contiguous().detach())
            disc_factor = adopt_weight(self.disc_factor, global_step,
                                       threshold=self.discriminator_iter_start)
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)
            log = {"disc_loss": d_loss.clone().detach().mean(),
                   "logits_real": logits_real.detach().mean(),
                   "logits_fake": logits_fake.detach().mean()}
            return d_loss, log

        raise ValueError(f"optimizer_idx must be 0 or 1, got {optimizer_idx}")


def scaled_lr(base_lr, batch_size, accum, ngpu=1):
    return accum * ngpu * batch_size * base_lr
