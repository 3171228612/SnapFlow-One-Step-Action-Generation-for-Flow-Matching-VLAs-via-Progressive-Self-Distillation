"""
FlowConsist Diffusion for VLA (Vision-Language-Action).

Adapted from: "FlowConsist: Make Your Flow Consistent with Real Trajectory"
(Zhang et al., arXiv:2602.06346, Feb 2026)

Core idea:
  1. Flow Matching path: x_t = (1-t)*x0 + t*ε,  t∈[0,1]
  2. Trajectory consistency loss (Eq.7):  replace conditional velocity
     with model's self-predicted marginal velocity in the total derivative
  3. Marginal velocity alignment (Eq.11): train aux model G_φ to align
     fake-sample marginal velocity with real-data marginal velocity
  4. One-step sampling: x0 = x1 - 1·F_θ(x1, 0, 1)

Key notation:
  F_θ(x_t, s, t) — average velocity from time t to time s
  When s = t:  F_θ(x_t, t, t) = instantaneous marginal velocity u_θ
  When s = 0:  x0 = x_t - t·F_θ(x_t, 0, t)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mean_flat(tensor):
    """Take the mean over all non-batch dimensions."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until target_dims."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(f"input has {x.ndim} dims but target is {target_dims}")
    return x[(...,) + (None,) * dims_to_append]


class FlowConsistDiffusion:
    """
    FlowConsist diffusion for VLA action prediction.

    Implements the full FlowConsist training and sampling pipeline
    adapted for 1D action trajectory prediction.
    """

    def __init__(
        self,
        t_min: float = 1e-4,
        t_max: float = 0.9999,
        t_lognorm_mean: float = -0.4,
        t_lognorm_std: float = 1.0,
        ratio_s_eq_t: float = 0.6,
        alignment_ratio: float = 0.3,
        jvp_delta: float = 1e-3,
        cfg_omega_range: tuple = (1.0, 4.0),
        cfg_cond_drop: float = 0.1,
        cfg_interval: tuple = (0.0, 0.75),
        adaptive_weight_p: float = 1.0,
    ):
        self.t_min = t_min
        self.t_max = t_max
        self.t_lognorm_mean = t_lognorm_mean
        self.t_lognorm_std = t_lognorm_std
        self.ratio_s_eq_t = ratio_s_eq_t
        self.alignment_ratio = alignment_ratio
        self.jvp_delta = jvp_delta
        self.cfg_omega_min, self.cfg_omega_max = cfg_omega_range
        self.cfg_cond_drop = cfg_cond_drop
        self.cfg_t_min, self.cfg_t_max = cfg_interval
        self.adaptive_weight_p = adaptive_weight_p

    # ------------------------------------------------------------------ #
    #  Flow Matching path
    # ------------------------------------------------------------------ #

    def flow_path(self, x0, t, noise=None):
        """
        Construct x_t = (1 - t) * x0 + t * noise.

        Args:
            x0:    clean data [B, T, D]
            t:     time steps [B]
            noise: Gaussian noise [B, T, D] (sampled if None)

        Returns:
            x_t:   noisy sample [B, T, D]
            noise: the noise used
        """
        if noise is None:
            noise = torch.randn_like(x0)

        t_ = append_dims(t, x0.ndim)
        x_t = (1.0 - t_) * x0 + t_ * noise
        return x_t, noise

    def conditional_velocity(self, x0, noise):
        """
        Conditional velocity field of Flow Matching:
            v_t = ε - x0

        This is CONSTANT along the path (does not depend on t).
        """
        return noise - x0

    # ------------------------------------------------------------------ #
    #  Time & parameter sampling
    # ------------------------------------------------------------------ #

    def sample_t(self, batch_size, device):
        """
        Sample time steps from lognormal distribution.
        Returns t clamped to [t_min, t_max].
        """
        log_t = (torch.randn(batch_size, device=device)
                 * self.t_lognorm_std + self.t_lognorm_mean)
        t = torch.exp(log_t).clamp(self.t_min, self.t_max)
        return t

    def sample_s(self, t, device):
        """
        Sample destination time s:
          - With ratio_s_eq_t probability: s = t  (Flow Matching mode)
          - Otherwise: s = 0  (consistency mode, direct mapping to data)
        """
        B = t.shape[0]
        fm_mask = (torch.rand(B, device=device) < self.ratio_s_eq_t)
        s = torch.where(fm_mask, t, torch.zeros_like(t))
        return s

    def sample_omega(self, batch_size, device):
        """Sample CFG scale ω ~ Uniform[omega_min, omega_max]."""
        return (torch.rand(batch_size, device=device)
                * (self.cfg_omega_max - self.cfg_omega_min)
                + self.cfg_omega_min)

    # ------------------------------------------------------------------ #
    #  Loss weighting
    # ------------------------------------------------------------------ #

    def get_loss_weight(self, t, s):
        """
        Adaptive loss weighting based on time interval.
        w(s, t) = 1 / max(|t - s|, eps)^p   for consistency terms
        w = 1 for FM terms (s == t)
        """
        dt = (t - s).abs()
        is_fm = (dt < 1e-6)
        weight = torch.where(
            is_fm,
            torch.ones_like(dt),
            1.0 / (dt.clamp(min=1e-4) ** self.adaptive_weight_p)
        )
        return weight

    # ------------------------------------------------------------------ #
    #  Total derivative via finite differences
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def compute_total_derivative(self, model, x_t, s, t, v_direction,
                                  global_cond, omega):
        """
        Compute the total derivative of F_θ along velocity field v:

            ∂̃F_θ(v) = ∂F_θ/∂x_t · v + ∂F_θ/∂t

        Approximated via finite differences (stop-gradient by default).

        Args:
            model:       F_θ network
            x_t:         current state [B, T, D]
            s:           destination time [B]
            t:           current time [B]
            v_direction: velocity direction for JVP [B, T, D]
            global_cond: conditioning [B, C]
            omega:       CFG scale [B]
        """
        delta = self.jvp_delta

        # Step along velocity direction
        t_ = append_dims(t, x_t.ndim)
        x_t_plus = x_t + delta * v_direction
        t_plus = t + delta

        # Evaluate F_θ at perturbed and current points
        F_plus = model(x_t_plus, t_plus, s, omega, global_cond=global_cond)
        F_curr = model(x_t, t, s, omega, global_cond=global_cond)

        total_deriv = (F_plus - F_curr) / delta
        return total_deriv

    # ------------------------------------------------------------------ #
    #  CFG-enhanced velocity
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def compute_cfg_velocity(self, model, x_t, t, v_t, cond, null_cond, omega):
        """
        Compute CFG-enhanced conditional velocity:

            v^ω = v_t + (1 - 1/ω) * (F_θ(x_t,t,t|c,ω) - F_θ(x_t,t,t|∅,ω))

        Only applied when t ∈ cfg_interval.

        Args:
            model:     F_θ network
            x_t:       current state [B, T, D]
            t:         current time [B]
            v_t:       conditional velocity [B, T, D]
            cond:      conditioned features [B, C]
            null_cond: null (unconditioned) features [B, C]
            omega:     CFG scale [B]

        Returns:
            v_omega:   CFG-enhanced velocity [B, T, D]
            u_theta:   marginal velocity estimate (conditioned) [B, T, D]
        """
        # Marginal velocity with condition
        u_cond = model(x_t, t, t, omega, global_cond=cond)

        # Check if CFG should be applied based on time interval
        apply_cfg = ((t >= self.cfg_t_min) & (t <= self.cfg_t_max))
        apply_cfg_expanded = append_dims(apply_cfg.float(), x_t.ndim)

        # Marginal velocity without condition
        u_uncond = model(x_t, t, t, omega, global_cond=null_cond)

        # CFG enhancement
        omega_ = append_dims(omega, x_t.ndim)
        cfg_correction = (1.0 - 1.0 / omega_) * (u_cond - u_uncond)
        cfg_correction = cfg_correction * apply_cfg_expanded

        v_omega = v_t + cfg_correction
        return v_omega, u_cond

    # ------------------------------------------------------------------ #
    #  Training losses
    # ------------------------------------------------------------------ #

    def training_losses(self, model, aux_model, x_start, global_cond,
                        null_cond, noise=None):
        """
        Compute FlowConsist training losses for one batch.

        Splits batch into:
          - (1 - alignment_ratio) for trajectory consistency (Eq.7)
          - alignment_ratio for marginal velocity alignment (Eq.11)

        Args:
            model:      F_θ main network
            aux_model:  G_φ auxiliary network (for alignment)
            x_start:    clean actions [B, T, D]
            global_cond: vision conditioning [B, C]
            null_cond:  null conditioning [B, C] (goal-masked)
            noise:      optional pre-sampled noise

        Returns:
            dict of losses (all scalar tensors):
              - loss:             total loss
              - consistency_loss: trajectory consistency (Eq.7)
              - alignment_loss:   marginal velocity alignment (Eq.11)
              - aux_loss:         auxiliary model FM loss (Eq.10)
              - fm_loss:          flow matching term (for logging)
        """
        B = x_start.shape[0]
        device = x_start.device

        if noise is None:
            noise = torch.randn_like(x_start)

        # Sample time, destination, CFG scale
        t = self.sample_t(B, device)
        s = self.sample_s(t, device)
        omega = self.sample_omega(B, device)

        # Construct flow path
        x_t, noise_used = self.flow_path(x_start, t, noise)

        # Conditional velocity
        v_t = self.conditional_velocity(x_start, noise_used)

        # Split batch
        n_align = max(int(B * self.alignment_ratio), 1)
        n_consist = B - n_align

        # ============================================================ #
        #  Part 1: Trajectory Consistency Loss (Eq.7)
        # ============================================================ #
        x_t_c = x_t[:n_consist]
        t_c = t[:n_consist]
        s_c = s[:n_consist]
        v_t_c = v_t[:n_consist]
        omega_c = omega[:n_consist]
        cond_c = global_cond[:n_consist]
        null_cond_c = null_cond[:n_consist]

        # Compute CFG-enhanced velocity and marginal velocity estimate
        with torch.no_grad():
            v_omega_c, u_theta_c = self.compute_cfg_velocity(
                model, x_t_c, t_c, v_t_c, cond_c, null_cond_c, omega_c
            )

            # Total derivative along marginal velocity
            total_deriv_c = self.compute_total_derivative(
                model, x_t_c, s_c, t_c, u_theta_c, cond_c, omega_c
            )

            # Target (Eq.7): v^ω - (t - s) * total_derivative
            dt_c = append_dims(t_c - s_c, x_t_c.ndim)
            target_c = v_omega_c - dt_c * total_deriv_c

        # Prediction (WITH gradient)
        F_pred_c = model(x_t_c, t_c, s_c, omega_c, global_cond=cond_c)

        # Weighted MSE
        weight_c = self.get_loss_weight(t_c, s_c)
        weight_c = append_dims(weight_c, F_pred_c.ndim)
        consistency_loss = mean_flat(weight_c * (F_pred_c - target_c) ** 2).mean()

        # ============================================================ #
        #  Part 2: Marginal Velocity Alignment (Eq.11) + Aux (Eq.10)
        # ============================================================ #
        x_t_a = x_t[n_consist:]
        t_a = t[n_consist:]
        omega_a = omega[n_consist:]
        cond_a = global_cond[n_consist:]
        null_cond_a = null_cond[n_consist:]

        # Step 1: Predict clean sample (no grad through model)
        with torch.no_grad():
            F_0t = model(x_t_a, t_a, torch.zeros_like(t_a), omega_a,
                         global_cond=cond_a)
            x0_fake = x_t_a - append_dims(t_a, x_t_a.ndim) * F_0t
            x0_fake = x0_fake.clamp(-1, 1)

        # Step 2: Re-noise at random time t'
        noise_new = torch.randn_like(x0_fake)
        t_prime = self.sample_t(n_align, device)
        x_t_prime, _ = self.flow_path(x0_fake.detach(), t_prime, noise_new)

        # Step 3: Aux model loss (Eq.10) — train G_φ
        # Target: conditional velocity of the fake-data path
        v_target_aux = noise_new - x0_fake.detach()
        aux_pred = aux_model(x_t_prime, t_prime, t_a.detach(), omega_a,
                             global_cond=cond_a)
        aux_loss = mean_flat((aux_pred - v_target_aux.detach()) ** 2).mean()

        # Step 4: Alignment loss (Eq.11)
        with torch.no_grad():
            # Marginal velocity from real data at t'
            u_real = model(x_t_prime, t_prime, t_prime, omega_a,
                           global_cond=cond_a)
            # Marginal velocity from fake data at t'
            u_fake = aux_model(x_t_prime, t_prime, t_a, omega_a,
                               global_cond=cond_a)
            # Correction target
            align_target = u_real - u_fake

        # F_θ(x_t, 0, t) with gradient
        F_0t_pred = model(x_t_a, t_a, torch.zeros_like(t_a), omega_a,
                          global_cond=cond_a)
        alignment_loss = mean_flat((F_0t_pred - align_target.detach()) ** 2).mean()

        # ============================================================ #
        #  Combined loss
        # ============================================================ #
        total_loss = consistency_loss + alignment_loss + aux_loss

        return {
            "loss": total_loss,
            "consistency_loss": consistency_loss,
            "alignment_loss": alignment_loss,
            "aux_loss": aux_loss,
        }

    # ------------------------------------------------------------------ #
    #  Sampling
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def sample_1nfe(self, model, shape, global_cond, omega=2.0, device="cpu"):
        """
        One-step (1-NFE) sampling:
            x0 = x1 - 1 · F_θ(x1, 0, 1)

        Args:
            model:      F_θ network (eval mode)
            shape:      output shape [B, T, D]
            global_cond: vision conditioning [B, C]
            omega:      CFG scale (scalar or [B])
            device:     torch device

        Returns:
            x0: predicted clean actions [B, T, D]
        """
        B = shape[0]

        # Start from pure Gaussian noise
        x_1 = torch.randn(shape, device=device)

        # Time = 1 (fully noisy)
        t = torch.ones(B, device=device)
        s = torch.zeros(B, device=device)

        if not isinstance(omega, torch.Tensor):
            omega = torch.full((B,), omega, device=device)

        # One-step prediction
        F_pred = model(x_1, t, s, omega, global_cond=global_cond)
        x_0 = x_1 - F_pred  # t=1, so x0 = x1 - 1*F

        return x_0.clamp(-1, 1)

    @torch.no_grad()
    def sample_euler(self, model, shape, global_cond, omega=2.0,
                     n_steps=4, device="cpu"):
        """
        Multi-step Euler sampling along the predicted velocity field.

        Goes from t=1 (noise) to t=0 (data) in n_steps.

        Args:
            model:      F_θ network (eval mode)
            shape:      output shape [B, T, D]
            global_cond: vision conditioning [B, C]
            omega:      CFG scale
            n_steps:    number of Euler steps
            device:     torch device

        Returns:
            x_0: predicted clean actions [B, T, D]
        """
        B = shape[0]
        x = torch.randn(shape, device=device)

        if not isinstance(omega, torch.Tensor):
            omega = torch.full((B,), omega, device=device)

        # Time steps from 1 to 0
        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)

        for i in range(n_steps):
            t_curr = ts[i]
            t_next = ts[i + 1]
            dt = t_next - t_curr  # negative (going backward)

            t_batch = torch.full((B,), t_curr, device=device)

            # Predict instantaneous velocity at current t
            v = model(x, t_batch, t_batch, omega, global_cond=global_cond)

            # Euler step: x_{t+dt} = x_t + v * dt
            x = x + v * dt

        return x.clamp(-1, 1)

    @torch.no_grad()
    def sample_heun(self, model, shape, global_cond, omega=2.0,
                    n_steps=4, device="cpu"):
        """
        Multi-step Heun (2nd order) sampling.

        More accurate than Euler, uses predictor-corrector.

        Returns:
            x_0: predicted clean actions [B, T, D]
        """
        B = shape[0]
        x = torch.randn(shape, device=device)

        if not isinstance(omega, torch.Tensor):
            omega = torch.full((B,), omega, device=device)

        ts = torch.linspace(1.0, 0.0, n_steps + 1, device=device)

        for i in range(n_steps):
            t_curr = ts[i]
            t_next = ts[i + 1]
            dt = t_next - t_curr

            t_batch = torch.full((B,), t_curr, device=device)

            # Predictor: Euler step
            v1 = model(x, t_batch, t_batch, omega, global_cond=global_cond)
            x_pred = x + v1 * dt

            if i < n_steps - 1:
                # Corrector: evaluate at predicted point
                t_next_batch = torch.full((B,), t_next, device=device)
                v2 = model(x_pred, t_next_batch, t_next_batch, omega,
                           global_cond=global_cond)

                # Heun update: average of two velocities
                x = x + 0.5 * (v1 + v2) * dt
            else:
                # Last step: just Euler
                x = x_pred

        return x.clamp(-1, 1)
