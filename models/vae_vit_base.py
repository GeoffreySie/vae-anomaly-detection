"""
ViT-VAE Base: Vision Transformer encoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure
from transformers import ViTModel


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False, upsample=False):
        '''
        Convolutional block with optional down/upsample
        '''
        super(ConvBlock, self).__init__()
        self.upsample = upsample
        self.downsample = downsample
        self.conv_layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.upsample_layer = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        out = self.conv_layer(x)
        if self.downsample:
            out = F.avg_pool2d(out, kernel_size=2, stride=2)
        if self.upsample:
            out = self.upsample_layer(out)
        return out


class ViTVAE(nn.Module):

    def __init__(self, img_size=224, in_channels=3, z_dim=128, skip_connections=False):
        super().__init__()

        self.img_size = img_size
        self.in_channels = in_channels
        self.z_dim = z_dim
        self.patch_grid = img_size // 16  # 14 for 224
        self.skip_connections = skip_connections

        self.vit = ViTModel.from_pretrained(
            "WinKawaks/vit-small-patch16-224",
            add_pooling_layer=False,
        )
        vit_hidden = 384
        self.vit_hidden = vit_hidden

        # Ref: Normalisation solution generated with Claude
        self.register_buffer(
            "vit_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "vit_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        # EndRef

        self.enc_blocks = nn.ModuleList([
            ConvBlock(vit_hidden, 512),                # [B, 384, 14, 14] → [B, 512, 14, 14]
            ConvBlock(512, 512, downsample=True),      # [B, 512, 14, 14] → [B, 512, 7, 7]
        ])
        flat_dim = 512 * 7 * 7

        self.fc_mu = nn.Linear(flat_dim, z_dim)
        self.fc_logvar = nn.Linear(flat_dim, z_dim)

        # ---------- DECODER (ConvBlock instead of ResUpsampleBlock) ----------
        dec_spatial = 7
        dec_ch = 512
        self.dec_proj = nn.Sequential(
            nn.Linear(z_dim, dec_ch * dec_spatial * dec_spatial),
            nn.GELU(),
        )
        self.dec_start_ch = dec_ch
        self.dec_spatial = dec_spatial

        # 5x ConvBlock with upsample: 7 -> 14 -> 28 -> 56 -> 112 -> 224
        # When skip_connections=True, decoder blocks 0 and 1 receive concatenated
        # encoder features, doubling their input channels.
        skip0_ch = 512 if skip_connections else 0  # from enc_blocks[1] output (7×7)
        skip1_ch = 512 if skip_connections else 0  # from enc_blocks[0] output (14×14)
        self.decoder_blocks = nn.ModuleList([
            ConvBlock(512 + skip0_ch, 512, upsample=True),   # 7->14
            ConvBlock(512 + skip1_ch, 256, upsample=True),   # 14->28
            ConvBlock(256, 128, upsample=True),   # 28->56
            ConvBlock(128, 64,  upsample=True),   # 56->112
            ConvBlock(64,  32,  upsample=True),   # 112->224
        ])
        self.final_conv = nn.Conv2d(32, in_channels, kernel_size=3, padding=1)

    def encode(self, x):
        """Returns (mu, logvar)"""
        # Ref: Normalisation solution generated with Claude
        x_norm = (x - self.vit_mean) / self.vit_std
        # EndRef
        outputs = self.vit(pixel_values=x_norm)
        x = outputs.last_hidden_state[:, 1:, :]  # Drop cls token as this is not needed

        B = x.size(0)
        x = x.permute(0, 2, 1).reshape(B, self.vit_hidden, self.patch_grid, self.patch_grid)

        enc0 = self.enc_blocks[0](x)        # [B, 512, 14, 14]
        enc1 = self.enc_blocks[1](enc0)      # [B, 512, 7, 7]

        # Skip connection implementation inspired by https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/
        # Store encoder features for skip connections
        if self.skip_connections:
            self._skip_features = [enc1, enc0]  # [7×7, 14×14]

        flat = enc1.reshape(enc1.size(0), -1)
        mu = self.fc_mu(flat)
        logvar = torch.clamp(self.fc_logvar(flat), -10, 10) # Preventing overly large ViT outputs from causing NaN errors in the reparameterisation trick
        return mu, logvar

    def decode(self, z):
        """z: [B, z_dim] -> [B, C, 224, 224]."""
        x = self.dec_proj(z)
        x = x.reshape(-1, self.dec_start_ch, self.dec_spatial, self.dec_spatial)
        for i, block in enumerate(self.decoder_blocks):
            if self.skip_connections and i < 2 and hasattr(self, '_skip_features'):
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
    """
    Wraps ViT-VAE Base with configurable training loss = recon_loss  +  beta * KL

    loss_type: 'ssim+l1' (default), 'mse', 'mae', 'ssim', 'ssim+mse', 'ssim+mae'
    """

    def __init__(
        self,
        img_size=224,
        in_channels=3,
        z_dim=128,
        recon_weight=1000.0,
        beta=0.5,
        l1_weight=100.0,
        skip_connections=False,
        loss_type='ssim+l1',
    ):
        super().__init__()

        self.vae = ViTVAE(
            img_size=img_size,
            in_channels=in_channels,
            z_dim=z_dim,
            skip_connections=skip_connections,
        )
        self.loss_type = loss_type.lower()
        self.recon_weight = recon_weight
        self.l1_weight = l1_weight
        self.beta = beta

        if 'ssim' in self.loss_type:
            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)

    def forward(self, x):
        recon, mu, logvar = self.vae(x)
        B = x.size(0)

        if self.loss_type == 'mse':
            recon_loss = F.mse_loss(recon, x, reduction='mean') * self.recon_weight
        elif self.loss_type == 'mae':
            recon_loss = F.l1_loss(recon, x, reduction='mean') * self.recon_weight
        elif self.loss_type == 'ssim':
            recon_loss = (1.0 - self.ssim(recon, x)) * self.recon_weight
        elif self.loss_type == 'ssim+mse':
            ssim_loss = (1.0 - self.ssim(recon, x)) * self.recon_weight
            mse_loss = F.mse_loss(recon, x, reduction='mean') * self.l1_weight
            recon_loss = ssim_loss + mse_loss
        else:  # default: ssim+l1
            ssim_loss = (1.0 - self.ssim(recon, x)) * self.recon_weight
            l1_loss = F.l1_loss(recon, x) * self.l1_weight
            recon_loss = ssim_loss + l1_loss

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
