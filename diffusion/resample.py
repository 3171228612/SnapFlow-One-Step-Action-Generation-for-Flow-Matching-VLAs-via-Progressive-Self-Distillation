"""
Time step sampling for FlowConsist training.

FlowConsist uses lognormal sampling for t:
  log(t) ~ N(mean, std)  →  t = exp(log_t)  →  clamp to [t_min, t_max]

This concentrates training on mid-range noise levels (around exp(-0.4) ≈ 0.67),
which is where the model needs the most training.
"""

import torch
import numpy as np


class FlowConsistTimeSampler:
    """
    Lognormal time sampler for FlowConsist.
    
    Samples (t, s) pairs where:
      - t ~ LogNormal(mean, std), clamped to [t_min, t_max]
      - s = t with probability ratio_s_eq_t  (Flow Matching mode)
      - s = 0 otherwise  (consistency mode, direct data mapping)
    """

    def __init__(
        self,
        t_min: float = 1e-4,
        t_max: float = 0.9999,
        lognorm_mean: float = -0.4,
        lognorm_std: float = 1.0,
        ratio_s_eq_t: float = 0.6,
    ):
        self.t_min = t_min
        self.t_max = t_max
        self.lognorm_mean = lognorm_mean
        self.lognorm_std = lognorm_std
        self.ratio_s_eq_t = ratio_s_eq_t

    def sample(self, batch_size, device):
        """
        Sample (t, s) pairs.
        
        Returns:
            t: [B] current time steps
            s: [B] destination time steps
        """
        # Sample t from lognormal
        log_t = (torch.randn(batch_size, device=device)
                 * self.lognorm_std + self.lognorm_mean)
        t = torch.exp(log_t).clamp(self.t_min, self.t_max)

        # Sample s: FM mode (s=t) or consistency mode (s=0)
        fm_mask = (torch.rand(batch_size, device=device) < self.ratio_s_eq_t)
        s = torch.where(fm_mask, t, torch.zeros_like(t))

        return t, s

    def sample_t_only(self, batch_size, device):
        """Sample only t (for alignment loss etc.)."""
        log_t = (torch.randn(batch_size, device=device)
                 * self.lognorm_std + self.lognorm_mean)
        t = torch.exp(log_t).clamp(self.t_min, self.t_max)
        return t


class UniformTimeSampler:
    """Simple uniform sampler for t ∈ [t_min, t_max]."""

    def __init__(self, t_min=1e-4, t_max=0.9999):
        self.t_min = t_min
        self.t_max = t_max

    def sample(self, batch_size, device):
        t = (torch.rand(batch_size, device=device)
             * (self.t_max - self.t_min) + self.t_min)
        return t
