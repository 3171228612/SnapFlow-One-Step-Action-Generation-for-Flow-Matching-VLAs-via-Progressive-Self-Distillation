"""
FlowConsist 1D U-Net for VLA action prediction.

Extends the base ConditionalUnet1D with two additional inputs:
  - s:  destination time step (for average velocity F_θ(x_t, s, t))
  - ω:  CFG scale (for built-in classifier-free guidance)

Following the FlowConsist paper: "we incorporate two additional two-layer
MLPs to embed the time step s and CFG scale ω"

Architecture:
  F_θ(x_t, t, s, ω, cond) → predicted velocity  [B, T, D]

The s and ω embeddings are concatenated with the global conditioning
before being fed into the base U-Net's conditioning pathway.
"""

import torch
import torch.nn as nn
import einops
from einops.layers.torch import Rearrange

from rsbm_core.models.conv1d_components import Downsample1d, Upsample1d, Conv1dBlock
from rsbm_core.models.positional_embedding import SinusoidalPosEmb


class ConditionalResidualBlock1D(nn.Module):
    """Residual block with FiLM conditioning (same as rsbm_core version)."""

    def __init__(self, in_channels, out_channels, cond_dim,
                 kernel_size=3, n_groups=8, cond_predict_scale=False):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
        ])
        cond_channels = out_channels * 2 if cond_predict_scale else out_channels
        self.cond_predict_scale = cond_predict_scale
        self.out_channels = out_channels
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, cond_channels),
            Rearrange('batch t -> batch t 1'),
        )
        self.residual_conv = (nn.Conv1d(in_channels, out_channels, 1)
                              if in_channels != out_channels else nn.Identity())

    def forward(self, x, cond):
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond)
        if self.cond_predict_scale:
            embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
            scale, bias = embed[:, 0], embed[:, 1]
            out = scale * out + bias
        else:
            out = out + embed
        out = self.blocks[1](out)
        out = out + self.residual_conv(x)
        return out


class FlowConsistUnet1D(nn.Module):
    """
    FlowConsist 1D U-Net with (t, s, ω) conditioning.

    Signature:
        forward(sample, t, s, omega, global_cond=None) → velocity [B, T, D]

    Where:
        sample:      x_t action trajectory      [B, T, D]
        t:           current time step           [B]
        s:           destination time step       [B]
        omega:       CFG scale                   [B]
        global_cond: vision features             [B, C]
    """

    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int = None,
        diffusion_step_embed_dim: int = 256,
        down_dims: list = [256, 512, 1024],
        kernel_size: int = 3,
        n_groups: int = 8,
        cond_predict_scale: bool = False,
    ):
        super().__init__()
        dsed = diffusion_step_embed_dim

        # ---- Time embeddings ---- #
        # Primary time encoder (for t — current time)
        self.t_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )

        # Secondary time encoder (for s — destination time)
        # "two-layer MLP" as per paper
        self.s_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed),
            nn.Mish(),
            nn.Linear(dsed, dsed),
        )

        # CFG scale encoder (for ω)
        # "two-layer MLP" as per paper
        self.omega_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed),
            nn.Mish(),
            nn.Linear(dsed, dsed),
        )

        # ---- Total conditioning dimension ---- #
        # cond_dim = dsed(t) + dsed(s) + dsed(ω) + global_cond_dim
        cond_dim = 3 * dsed
        if global_cond_dim is not None:
            cond_dim += global_cond_dim

        # ---- U-Net backbone ---- #
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]
        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]

        # Down blocks
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale),
                ConditionalResidualBlock1D(
                    dim_out, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))

        # Mid blocks
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups,
                cond_predict_scale=cond_predict_scale),
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups,
                cond_predict_scale=cond_predict_scale),
        ])

        # Up blocks
        self.up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_out * 2, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale),
                ConditionalResidualBlock1D(
                    dim_in, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))

        # Final conv
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv1d(start_dim, input_dim, 1),
        )

        # Log parameter count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"[FlowConsistUnet1D] Parameters: {n_params:,}")

    def forward(self, sample, t, s, omega,
                local_cond=None, global_cond=None, **kwargs):
        """
        Forward pass.

        Args:
            sample:      [B, T, D]  action trajectory
            t:           [B]        current time (rescaled to ~1000 internally)
            s:           [B]        destination time
            omega:       [B]        CFG scale
            global_cond: [B, C]     vision features (optional)

        Returns:
            output:      [B, T, D]  predicted velocity
        """
        # Rearrange: [B, T, D] → [B, D, T] for Conv1d
        x = einops.rearrange(sample, 'b h t -> b t h')

        # ---- Broadcast scalars to batch ---- #
        B = x.shape[0]
        device = x.device

        def ensure_batch(val):
            if not torch.is_tensor(val):
                val = torch.tensor([val], dtype=torch.float32, device=device)
            if val.dim() == 0:
                val = val.unsqueeze(0)
            return val.expand(B)

        t = ensure_batch(t)
        s = ensure_batch(s)
        omega = ensure_batch(omega)

        # ---- Compute embeddings ---- #
        # Rescale to [0, 1000] range for meaningful sinusoidal embedding
        t_emb = self.t_encoder(t * 1000.0)
        s_emb = self.s_encoder(s * 1000.0)
        omega_emb = self.omega_encoder(omega * 250.0)  # ω∈[1,4] → [250,1000]

        # Concatenate all conditioning
        global_feature = torch.cat([t_emb, s_emb, omega_emb], dim=-1)
        if global_cond is not None:
            global_feature = torch.cat([global_feature, global_cond], dim=-1)

        # ---- U-Net forward ---- #
        h = []
        for idx, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        for idx, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)

        # Rearrange back: [B, D, T] → [B, T, D]
        x = einops.rearrange(x, 'b t h -> b h t')
        return x
