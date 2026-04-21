"""
ViT-VAE: Vision Transformer VAE for Anomaly Detection with residual connections and skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure
from transformers import ViTModel

class ResUpsampleBlock(nn.Module):
    """Residual block with 2× bilinear upsampling.

    Bilinear upsample + conv avoids the checkerboard artifacts that
    ConvTranspose2d is prone to, while the residual connection ensures
    smooth gradient flow for deeper decoders.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip_conv = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        x = self.up(x)
        residual = self.skip_conv(x)
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + residual)

# ---------------------------------------------------------------------------
#  ViT-VAE
# ---------------------------------------------------------------------------

class ViTVAE(nn.Module):
    """
    ViT-VAE with pretrained ViT encoder and residual decoder
    """

    def __init__(self, img_size=224, in_channels=3, z_dim=384, skip_connections=False):
        super().__init__()

        self.img_size = img_size
        self.in_channels = in_channels
        self.z_dim = z_dim
        self.patch_grid = img_size // 16 # 14 for 224
        self.skip_connections = skip_connections

        # Encoder
        self.vit = ViTModel.from_pretrained(
            "WinKawaks/vit-small-patch16-224",
            add_pooling_layer=False,
        )
        vit_hidden = 384
        self.vit_hidden = vit_hidden

        # ImageNet normalisation buffers
        self.register_buffer(
            "vit_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "vit_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # Spatial projection: 1×1 conv to expand channels, then pool to 7×7
        self.enc_conv = nn.Sequential(
            nn.Conv2d(vit_hidden, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.GELU(),
        )
        self.enc_pool = nn.AdaptiveAvgPool2d(7)  # [B, 512, 7, 7]
        flat_dim = 512 * 7 * 7  # 25088

        self.fc_mu = nn.Linear(flat_dim, z_dim)
        self.fc_logvar = nn.Linear(flat_dim, z_dim)

        # Decoder
        dec_spatial = 7
        dec_ch = 512
        self.dec_proj = nn.Sequential(
            nn.Linear(z_dim, dec_ch * dec_spatial * dec_spatial),
            nn.GELU(),
        )
        self.dec_start_ch = dec_ch
        self.dec_spatial = dec_spatial

        # 5× ResUpsampleBlock: 7 → 14 → 28 → 56 → 112 → 224
        # When skip_connections=True, encoder features are concatenated
        # before blocks 0 and 1, adding 512 channels to each.
        skip_ch = 512 if skip_connections else 0
        self.decoder_blocks = nn.ModuleList([
            ResUpsampleBlock(512 + skip_ch, 512),   # 7→14
            ResUpsampleBlock(512 + skip_ch, 256),   # 14→28
            ResUpsampleBlock(256, 128),              # 28→56
            ResUpsampleBlock(128, 64),               # 56→112
            ResUpsampleBlock(64, 32),                # 112→224
        ])
        self.final_conv = nn.Conv2d(32, in_channels, kernel_size=3, padding=1)

    # -----------------------------------------------------------------
    def encode(self, x):
        """Returns (mu, logvar), both [B, z_dim]."""
        # ViT forward pass — use last hidden state, drop CLS token
        x_norm = (x - self.vit_mean) / self.vit_std
        outputs = self.vit(pixel_values=x_norm)
        features = outputs.last_hidden_state[:, 1:, :]  # [B, 196, 384]

        # Reshape patch tokens to spatial grid
        B = features.size(0)
        features = features.permute(0, 2, 1).reshape(B, self.vit_hidden, self.patch_grid, self.patch_grid)

        features_14 = self.enc_conv(features)            # [B, 512, 14, 14]
        features_7 = self.enc_pool(features_14)            # [B, 512, 7, 7]

        if self.skip_connections:
            self._skip_features = [features_7, features_14]

        features = features_7.reshape(B, -1)
        mu = self.fc_mu(features)
        logvar = torch.clamp(self.fc_logvar(features), -10, 10)
        return mu, logvar

    def decode(self, z):
        """z: [B, z_dim] → [B, C, 224, 224]."""
        x = self.dec_proj(z)
        x = x.reshape(-1, self.dec_start_ch, self.dec_spatial, self.dec_spatial)
        for i, block in enumerate(self.decoder_blocks):
            if self.skip_connections and hasattr(self, '_skip_features') and i < 2:
                x = torch.cat([x, self._skip_features[i]], dim=1)
            x = block(x)
        x = self.final_conv(x)
        return torch.sigmoid(x)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


class ModelWrapper(nn.Module):

    def __init__(
        self,
        img_size=224,
        in_channels=3,
        z_dim=384,
        recon_weight=1000.0,
        beta=0.5,
        l1_weight=100.0,
        skip_connections=False,
    ):
        super().__init__()

        self.vae = ViTVAE(
            img_size=img_size,
            in_channels=in_channels,
            z_dim=z_dim,
            skip_connections=skip_connections,
        )
        self.recon_weight = recon_weight
        self.l1_weight = l1_weight
        self.beta = beta

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)

    # Forward

    def forward(self, x):
        recon, mu, logvar = self.vae(x)
        B = x.size(0)

        # SSIM
        ssim_loss = (1.0 - self.ssim(recon, x)) * self.recon_weight

        # L1
        l1_loss = F.l1_loss(recon, x) * self.l1_weight

        recon_loss = ssim_loss + l1_loss

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / B

        loss = recon_loss + self.beta * kl_loss

        return {
            "loss": loss,
            "recon": recon,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "mu": mu,
            "logvar": logvar,
        }
