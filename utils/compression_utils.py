import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torchmetrics.image import StructuralSimilarityIndexMeasure


#  Global unstructured pruning

def apply_pruning(model, amount=0.3):
    """Apply global unstructured L1 pruning.
    Args:
        amount: Fraction of weights to zero out (0.0–1.0).
    """
    params_to_prune = []
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            params_to_prune.append((module, "weight"))
    
    prune.global_unstructured(
        params_to_prune, pruning_method=prune.L1Unstructured, amount=amount,
    )
    return model


def get_sparsity(model):
    """Return the fraction of zero-valued parameters in the model."""
    total = zeros = 0
    for p in model.parameters():
        total += p.numel()
        zeros += int((p == 0).sum())
    return zeros / total if total > 0 else 0.0


def make_pruning_permanent(model):
    """Remove pruning reparametrisation hooks, making masks permanent."""
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            try:
                prune.remove(module, "weight")
            except ValueError:
                pass
    return model


def binary_search_pruning(model, eval_fn, auroc_threshold,
                           l=0.0, h=1.0, tol=0.01):
    """Binary search for the highest pruning rate that keeps AUROC ≥ threshold.
    """
    best_rate = l
    best_auroc = 0.0

    while h - l > tol:
        m = l + (h-l) / 2

        candidate = copy.deepcopy(model)
        apply_pruning(candidate, amount=m)
        make_pruning_permanent(candidate)

        auroc = eval_fn(candidate)
        print(f"  rate={m:.3f}  AUROC={auroc:.4f}")

        if auroc >= auroc_threshold:
            best_rate = m
            best_auroc = auroc
            l = m            # try more aggressive pruning
        else:
            h = m            # back off

        del candidate

    return best_rate, best_auroc


#  Knowledge Distillation

class LightweightVAE(nn.Module):
    """Lightweight convolutional VAE student for knowledge distillation. Adapts to any square input size via ``nn.AdaptiveAvgPool2d`` in the encoder and ``F.interpolate`` in the decoder.
    """

    def __init__(self, input_size=224, in_channels=3, z_dim=256):
        super().__init__()
        self.z_dim = z_dim
        self.input_size = input_size

        # Encoder: 5× stride-2 conv blocks + global avg pool → 256-d
        self.encoder = nn.Sequential(
            self._enc_block(in_channels, 32),    # /2
            self._enc_block(32, 64),             # /4
            self._enc_block(64, 128),            # /8
            self._enc_block(128, 256),           # /16
            self._enc_block(256, 256),           # /32
            nn.AdaptiveAvgPool2d(1),             # → [B, 256, 1, 1]
        )
        self.fc_mu = nn.Linear(256, z_dim)
        self.fc_logvar = nn.Linear(256, z_dim)

        # Decoder: linear → 256×7×7 → 5× ConvTranspose2d
        self._dec_spatial = 7
        self.dec_proj = nn.Sequential(
            nn.Linear(z_dim, 256 * self._dec_spatial ** 2),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            self._dec_block(256, 128),           # 7 → 14
            self._dec_block(128, 64),            # 14 → 28
            self._dec_block(64, 32),             # 28 → 56
            self._dec_block(32, 16),             # 56 → 112
            nn.ConvTranspose2d(16, in_channels, 4, 2, 1),   # 112 → 224
        )

    # -- helpers --
    @staticmethod
    def _enc_block(ci, co):
        return nn.Sequential(
            nn.Conv2d(ci, co, 4, 2, 1), nn.BatchNorm2d(co), nn.GELU(),
        )

    @staticmethod
    def _dec_block(ci, co):
        return nn.Sequential(
            nn.ConvTranspose2d(ci, co, 4, 2, 1), nn.BatchNorm2d(co), nn.GELU(),
        )

    # -- forward --
    def encode(self, x):
        h = self.encoder(x).view(x.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z):
        x = self.dec_proj(z).reshape(-1, 256, self._dec_spatial, self._dec_spatial)
        x = self.decoder(x)
        if x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bilinear",
                              align_corners=False)
        return torch.sigmoid(x)

    def reparameterize(self, mu, logvar):
        if self.training:
            return mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        return mu

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class LightweightModelWrapper(nn.Module):
    """Wraps :class:`LightweightVAE` with SSIM + L1 + KL loss.
    """

    def __init__(self, input_size=224, in_channels=3, z_dim=256,
                 recon_weight=1000.0, beta=0.5, l1_weight=100.0):
        super().__init__()
        self.vae = LightweightVAE(input_size, in_channels, z_dim)
        self.recon_weight = recon_weight
        self.l1_weight = l1_weight
        self.beta = beta
        self.ssim_loss = StructuralSimilarityIndexMeasure(data_range=1.0)

    def forward(self, x):
        recon, mu, logvar = self.vae(x)
        B = x.size(0)

        ssim_val = self.ssim_loss(recon, x)
        ssim_l = (1 - ssim_val) * self.recon_weight
        l1_l = F.l1_loss(recon, x) * self.l1_weight
        recon_loss = ssim_l + l1_l
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / B
        loss = recon_loss + self.beta * kl_loss

        return {
            "loss": loss, "recon": recon, "recon_loss": recon_loss,
            "kl_loss": kl_loss, "mu": mu, "logvar": logvar,
        }


def distill_knowledge(teacher, student_wrapper, train_loader, device,
                      epochs=50, lr=1e-3, alpha=0.3,
                      recon_distill_weight=100.0, latent_distill_weight=1.0,
                      print_every=10, patience=30,
                      val_loader=None, eval_fn=None, eval_every=10):
    """Train *student_wrapper* to mimic *teacher* via knowledge distillation.

    Args:
        teacher:  Pretrained teacher ``ModelWrapper`` (frozen during KD).
        student_wrapper:  Student ``LightweightModelWrapper`` to train.
        train_loader:  Training ``DataLoader``.
        device:  ``'cuda'``, ``'mps'``, or ``'cpu'``.
        epochs:  Maximum number of distillation epochs.
        lr:  Student learning rate.
        alpha:  Balance (0 = pure distillation, 1 = pure self-training).
        recon_distill_weight:  Weight for reconstruction matching.
        latent_distill_weight:  Weight for latent-μ matching.
        print_every:  Print frequency.
        patience:  Early-stopping patience in epochs.
        val_loader:  Validation ``DataLoader`` for AUROC evaluation.
        eval_fn:  Callable ``(model, loader, device) to float`` returning AUROC.
        eval_every:  Evaluate AUROC every *n* epochs.

    Returns:
        ``(student_wrapper, history)`` where *history* is a list of dicts.
    """
    teacher.eval()
    teacher.to(device)
    for p in teacher.parameters():
        p.requires_grad = False

    student_wrapper.train()
    student_wrapper.to(device)

    optimizer = torch.optim.AdamW(
        student_wrapper.parameters(), lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_auroc = 0.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        student_wrapper.train()
        ep_loss = ep_student = ep_distill = 0.0
        n = 0

        for images, _ in train_loader:
            images = images.to(device)

            # Teacher (no grad)
            with torch.no_grad():
                t_res = teacher(images)
                t_recon = t_res["recon"]
                t_mu = t_res["mu"]

            # Student
            s_res = student_wrapper(images)
            student_loss = s_res["loss"]
            s_recon = s_res["recon"]
            s_mu = s_res["mu"]

            # Distillation losses
            recon_match = F.mse_loss(s_recon, t_recon) * recon_distill_weight
            latent_match = F.mse_loss(s_mu, t_mu) * latent_distill_weight
            distill_loss = recon_match + latent_match

            loss = alpha * student_loss + (1 - alpha) * distill_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_wrapper.parameters(), 1.0)
            optimizer.step()

            ep_loss += loss.item()
            ep_student += student_loss.item()
            ep_distill += distill_loss.item()
            n += 1

        scheduler.step()
        avg_l, avg_s, avg_d = ep_loss / n, ep_student / n, ep_distill / n
        history.append({"epoch": epoch, "loss": avg_l,
                        "student": avg_s, "distill": avg_d})

        if epoch % print_every == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  |  Loss {avg_l:.4f}  |  "
                  f"Student {avg_s:.4f}  |  Distill {avg_d:.4f}")

        # Early stopping based on AUROC
        if val_loader is not None and eval_fn is not None and epoch % eval_every == 0:
            auroc = eval_fn(student_wrapper, val_loader, device)
            print(f"    → AUROC: {auroc:.4f}  (best: {best_auroc:.4f})")
            if auroc > best_auroc:
                best_auroc = auroc
                best_state = copy.deepcopy(student_wrapper.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += eval_every
            if epochs_no_improve >= patience:
                print(f"  Early stop at epoch {epoch}. Best AUROC: {best_auroc:.4f}")
                break

    if best_state is not None:
        student_wrapper.load_state_dict(best_state)
    return student_wrapper, history
