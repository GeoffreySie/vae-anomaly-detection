import math

import torch; torch.manual_seed(42)
import torch.nn as nn
import torch.nn.functional as fun

from torchmetrics.image import StructuralSimilarityIndexMeasure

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
            nn.GELU())
        
        self.upsample_layer = nn.Upsample(scale_factor=2, mode='nearest')
    
    def forward(self, x):
        out = self.conv_layer(x)

        if self.downsample: out =fun.avg_pool2d(out, kernel_size=2, stride=2)
        if self.upsample: out = self.upsample_layer(out)

        return out


class VAE(nn.Module):
    def __init__(self, input_size, start_dim, z_dim, in_channels, skip_connections=False):
        '''
        VAE model structure that uses encoder to map latent space and decoder to generate new values
        '''
        super(VAE, self).__init__()

        # Gets the number of layers needed to reduce input size to 4 x 4
        self.num_layers = math.floor(math.log2(input_size / 4)) # 28->14->7, requires 2 layers of downsampling

        self.start_dim=start_dim
        self.z_dim = z_dim
        self.skip_connections = skip_connections

        '''
        Encoder
        '''
        self.encoder_layers = nn.ModuleList()
        enc_sd = self.start_dim
        current_channels = in_channels
        for l in range(self.num_layers):
            self.encoder_layers.append(ConvBlock(current_channels, enc_sd, downsample=True))
            current_channels = enc_sd
            enc_sd *= 2
        
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            for layer in self.encoder_layers:
                dummy = layer(dummy)

        self.enc_out_shape = dummy.shape # (1, C, H, W)
        C, H, W = self.enc_out_shape[1:]
        self.dense_dims = C * H * W

        # Letent mu and LogVar
        self.mu = nn.Linear(self.dense_dims, z_dim)
        self.logvar = nn.Linear(self.dense_dims, z_dim)

        # Expand Z back to flattened volume
        self.decoder_input = nn.Sequential(
            nn.Linear(z_dim, self.dense_dims),
            nn.GELU()
        )
        self.decoder_layers = nn.ModuleList()
        dec_sd = current_channels

        for l in range(self.num_layers):
            # Skip connection implementation inspired by https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/
            # When skip_connections=True, each decoder layer receives concatenated
            # encoder features from the matching layer, doubling input channels.
            in_ch = dec_sd * 2 if skip_connections else dec_sd
            self.decoder_layers.append(ConvBlock(in_ch, dec_sd//2, upsample=True))
            dec_sd = dec_sd // 2
        
        self.final_layer = nn.Sequential(
            nn.Conv2d(dec_sd, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
    def encode(self, x):
        enc_features = []
        for enc_layer in self.encoder_layers:
            x = enc_layer(x)
            enc_features.append(x)
        if self.skip_connections:
            self._skip_features = enc_features
        x = x.view(x.size(0), -1) # Flattens 
        return self.mu(x), self.logvar(x)
    
    def decode(self, z):
        x = self.decoder_input(z)
        x = x.view(x.size(0), *self.enc_out_shape[1:]) # Unflatten
        for i, dec_layer in enumerate(self.decoder_layers):
            if self.skip_connections and hasattr(self, '_skip_features'):
                # Match decoder layer i with encoder layer (num_layers - 1 - i)
                skip = self._skip_features[self.num_layers - 1 - i]
                x = torch.cat([x, skip], dim=1)
            x = dec_layer(x)
        return self.final_layer(x)
    
    def forward(self, x):
        mu,log_var = self.encode(x)
        z = self.sampling(mu, log_var)
        recon = self.decode(z)
        return recon, mu, log_var
    
    def sampling(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)
        
class ModelWrapper(nn.Module):
    def __init__(self, img_size=224, start_dim=32, z_dim=20, in_channels=1,
                 loss_type='mse', recon_weight=1000.0, beta=1.0, l1_weight=100.0,
                 skip_connections=False):
        super(ModelWrapper, self).__init__()
        self.vae = VAE(img_size, start_dim=start_dim, z_dim=z_dim, in_channels=in_channels,
                       skip_connections=skip_connections)

        self.loss_type = loss_type.lower()
        self.recon_weight = recon_weight
        self.l1_weight = l1_weight
        self.beta = beta

        if 'ssim' in self.loss_type:
            self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)

    def forward(self, x):
        recon, mu, logvar = self.vae(x)

        batch_size = x.size(0)

        '''
        Loss Calculation - Reconstruction Loss + KL Divergence
        Reconstruction loss is selected via loss_type: 'mse', 'mae', 'ssim', 'ssim+mse', or 'ssim+mae'
        '''
        if self.loss_type == 'mse':
            recon_loss = fun.mse_loss(recon, x, reduction='mean') * self.recon_weight
        elif self.loss_type == 'mae':
            recon_loss = fun.l1_loss(recon, x, reduction='mean') * self.recon_weight
        elif self.loss_type == 'ssim':
            recon_loss = (1 - self.ssim_metric(recon, x)) * self.recon_weight
        elif self.loss_type == 'ssim+mse':
            ssim_loss = (1 - self.ssim_metric(recon, x)) * self.recon_weight
            mse_loss = fun.mse_loss(recon, x, reduction='mean') * self.l1_weight
            recon_loss = ssim_loss + mse_loss
        else:
            ssim_loss = (1 - self.ssim_metric(recon, x)) * self.recon_weight
            mae_loss = fun.l1_loss(recon, x, reduction='mean') * self.l1_weight
            recon_loss = ssim_loss + mae_loss

        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        loss = recon_loss + self.beta * kl_loss

        return {'loss': loss, 'recon': recon, 'recon_loss': recon_loss, 'kl_loss': kl_loss, 'mu': mu, 'logvar': logvar}
        

