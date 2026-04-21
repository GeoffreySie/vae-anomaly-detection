"""
VAE-Res: CNN VAE with Residual Upsampling Decoder
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchmetrics.image import StructuralSimilarityIndexMeasure


class ConvBlock(nn.Module):
    """Convolutional block with optional downsample (encoder only)."""

    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        self.downsample = downsample
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.conv(x)
        if self.downsample:
            x = F.avg_pool2d(x, 2)
        return x


class ResUpsampleBlock(nn.Module):
    """Residual block with 2× bilinear upsampling."""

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


class VAERes(nn.Module):
    """CNN encoder + ResUpsampleBlock decoder."""

    def __init__(self, input_size, start_dim, z_dim, in_channels):
        super().__init__()

        self.num_layers = math.floor(math.log2(input_size / 4))
        self.start_dim = start_dim
        self.z_dim = z_dim

        # Encoder
        self.encoder_layers = nn.ModuleList()
        current_channels = in_channels
        enc_sd = start_dim
        for _ in range(self.num_layers):
            self.encoder_layers.append(ConvBlock(current_channels, enc_sd, downsample=True))
            current_channels = enc_sd
            enc_sd *= 2

        # Determine encoder output shape
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            for layer in self.encoder_layers:
                dummy = layer(dummy)

        self.enc_out_shape = dummy.shape  # (1, C, H, W)
        C, H, W = self.enc_out_shape[1:]
        self.dense_dims = C * H * W

        self.fc_mu = nn.Linear(self.dense_dims, z_dim)
        self.fc_logvar = nn.Linear(self.dense_dims, z_dim)

        # decoder
        self.dec_proj = nn.Sequential(
            nn.Linear(z_dim, self.dense_dims),
            nn.GELU(),
        )

        # Build decoder: mirror encoder channel progression in reverse
        # encoder channels: start_dim, start_dim*2, ..., current_channels
        # decoder: current_channels → ... → start_dim
        dec_channels = current_channels
        self.decoder_blocks = nn.ModuleList()
        for i in range(self.num_layers):
            out_ch = dec_channels // 2
            self.decoder_blocks.append(ResUpsampleBlock(dec_channels, out_ch))
            dec_channels = out_ch

        self.final_conv = nn.Sequential(
            nn.Conv2d(dec_channels, in_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        for layer in self.encoder_layers:
            x = layer(x)
        x = x.reshape(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar

    def decode(self, z):
        x = self.dec_proj(z)
        x = x.reshape(x.size(0), *self.enc_out_shape[1:])
        for block in self.decoder_blocks:
            x = block(x)
        return self.final_conv(x)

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

    def __init__(self, img_size=224, start_dim=32, z_dim=20, in_channels=1,
                 loss_type='mse', recon_weight=1000.0, beta=1.0, l1_weight=100.0):
        super().__init__()
        self.vae = VAERes(img_size, start_dim=start_dim, z_dim=z_dim, in_channels=in_channels)

        self.loss_type = loss_type.lower()
        self.recon_weight = recon_weight
        self.l1_weight = l1_weight
        self.beta = beta

        if 'ssim' in self.loss_type:
            self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)

    def forward(self, x):
        recon, mu, logvar = self.vae(x)
        batch_size = x.size(0)

        if self.loss_type == 'mse':
            recon_loss = F.mse_loss(recon, x, reduction='mean') * self.recon_weight
        elif self.loss_type == 'mae':
            recon_loss = F.l1_loss(recon, x, reduction='mean') * self.recon_weight
        elif self.loss_type == 'ssim':
            recon_loss = (1 - self.ssim_metric(recon, x)) * self.recon_weight
        elif self.loss_type == 'ssim+mse':
            ssim_loss = (1 - self.ssim_metric(recon, x)) * self.recon_weight
            mse_loss = F.mse_loss(recon, x, reduction='mean') * self.l1_weight
            recon_loss = ssim_loss + mse_loss
        else:
            ssim_loss = (1 - self.ssim_metric(recon, x)) * self.recon_weight
            mae_loss = F.l1_loss(recon, x) * self.l1_weight
            recon_loss = ssim_loss + mae_loss

        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        loss = recon_loss + self.beta * kl_loss

        return {'loss': loss, 'recon': recon, 'recon_loss': recon_loss, 'kl_loss': kl_loss, 'mu': mu, 'logvar': logvar}
