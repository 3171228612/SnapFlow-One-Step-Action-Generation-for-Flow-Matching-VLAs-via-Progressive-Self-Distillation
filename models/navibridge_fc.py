"""
NaviBridge model wrapper for FlowConsist VLA.

Extends the original NaviBridge to support:
  - FlowConsistUnet1D as the velocity prediction network (F_θ)
  - Auxiliary velocity network (G_φ) for marginal velocity alignment
  - FlowConsist diffusion for 1-NFE action prediction

The main model and auxiliary model share the same architecture
but have separate weights.
"""

import os
import numpy as np
import yaml

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from rsbm_core.models.navibridge import (
    NaviBridge, DenseNetwork, StatesPredNet,
    PriorModel, Prior_HandCraft, normalize_data, unnormalize_data
)
from rsbm_core.models.navibridg_utils import NaviBridge_Encoder, replace_bn_with_gn

from .flowconsist_unet1d import FlowConsistUnet1D
from ..diffusion.flowconsist_diffusion import FlowConsistDiffusion


class NaviBridgeFC(nn.Module):
    """
    FlowConsist version of NaviBridge for VLA.

    Components:
        vision_encoder:  EfficientNet + self-attention (same as rsbm_core)
        velocity_net:    FlowConsistUnet1D  — main model F_θ
        aux_velocity_net: FlowConsistUnet1D — auxiliary model G_φ
        dist_pred_net:   distance prediction head (same as rsbm_core)
        states_pred_net: state/class prediction head (same as rsbm_core)
    """

    def __init__(self, vision_encoder, velocity_net, aux_velocity_net,
                 dist_pred_net, states_pred_net):
        super().__init__()

        self.vision_encoder = vision_encoder
        self.velocity_net = velocity_net        # F_θ
        self.aux_velocity_net = aux_velocity_net  # G_φ
        self.dist_pred_net = dist_pred_net
        self.states_pred_net = states_pred_net
        self.prior_model = None

    def forward(self, func_name, **kwargs):
        """Dispatch forward calls to sub-networks."""
        if func_name == "vision_encoder":
            return self.vision_encoder(
                kwargs["obs_img"], kwargs["goal_img"],
                input_goal_mask=kwargs["input_goal_mask"]
            )
        elif func_name == "velocity_net":
            return self.velocity_net(
                sample=kwargs["sample"],
                t=kwargs["t"],
                s=kwargs["s"],
                omega=kwargs["omega"],
                global_cond=kwargs["global_cond"]
            )
        elif func_name == "aux_velocity_net":
            return self.aux_velocity_net(
                sample=kwargs["sample"],
                t=kwargs["t"],
                s=kwargs["s"],
                omega=kwargs["omega"],
                global_cond=kwargs["global_cond"]
            )
        elif func_name == "dist_pred_net":
            return self.dist_pred_net(kwargs["obsgoal_cond"])
        elif func_name == "states_pred_net":
            return self.states_pred_net(kwargs["obsgoal_cond"])
        else:
            raise NotImplementedError(f"Unknown func_name: {func_name}")

    def get_main_params(self):
        """Parameters for the main training (everything except G_φ)."""
        params = []
        params += list(self.vision_encoder.parameters())
        params += list(self.velocity_net.parameters())
        params += list(self.dist_pred_net.parameters())
        params += list(self.states_pred_net.parameters())
        return params

    def get_aux_params(self):
        """Parameters for the auxiliary model G_φ."""
        return list(self.aux_velocity_net.parameters())


# ------------------------------------------------------------------ #
#  Factory functions
# ------------------------------------------------------------------ #

def create_model_fc(config, device):
    """
    Create a NaviBridgeFC model based on configuration.

    Returns:
        model:     NaviBridgeFC instance
        diffusion: FlowConsistDiffusion instance
    """
    # ---- Vision encoder (same as rsbm_core) ---- #
    if config["vision_encoder"] == "navibridge_encoder":
        vision_encoder = NaviBridge_Encoder(
            obs_encoding_size=config["encoding_size"],
            context_size=config["context_size"],
            mha_num_attention_heads=config["mha_num_attention_heads"],
            mha_num_attention_layers=config["mha_num_attention_layers"],
            mha_ff_dim_factor=config["mha_ff_dim_factor"],
        )
        vision_encoder = replace_bn_with_gn(vision_encoder)
    else:
        raise ValueError(f"Vision encoder {config['vision_encoder']} not supported")

    # ---- Velocity prediction network F_θ ---- #
    velocity_net = FlowConsistUnet1D(
        input_dim=config.get("action_dim", 2),
        global_cond_dim=config["encoding_size"],
        diffusion_step_embed_dim=config.get("diffusion_step_embed_dim", 256),
        down_dims=config["down_dims"],
        cond_predict_scale=config.get("cond_predict_scale", False),
    )

    # ---- Auxiliary velocity network G_φ (same architecture, separate weights) ---- #
    aux_velocity_net = FlowConsistUnet1D(
        input_dim=config.get("action_dim", 2),
        global_cond_dim=config["encoding_size"],
        diffusion_step_embed_dim=config.get("diffusion_step_embed_dim", 256),
        down_dims=config["down_dims"],
        cond_predict_scale=config.get("cond_predict_scale", False),
    )

    # ---- Distance & states prediction heads ---- #
    dist_pred_net = DenseNetwork(embedding_dim=config["encoding_size"])
    states_pred_net = StatesPredNet(
        embedding_dim=config["encoding_size"],
        class_num=config.get("class_num", 5),
        len_traj_pred=config.get("len_traj_pred", 8),
    )

    model = NaviBridgeFC(
        vision_encoder=vision_encoder,
        velocity_net=velocity_net,
        aux_velocity_net=aux_velocity_net,
        dist_pred_net=dist_pred_net,
        states_pred_net=states_pred_net,
    )

    # ---- Prior model (optional conditioning) ---- #
    if config.get("use_prior_cond", False):
        _set_prior_fc(model, config, device)
    else:
        model.prior_model = PriorModel(
            prior=None,
            len_traj_pred=config.get("len_traj_pred", 8),
            action_dim=config.get("action_dim", 2),
        )

    # ---- FlowConsist diffusion ---- #
    diffusion = FlowConsistDiffusion(
        t_min=config.get("t_min", 1e-4),
        t_max=config.get("t_max", 0.9999),
        t_lognorm_mean=config.get("t_lognorm_mean", -0.4),
        t_lognorm_std=config.get("t_lognorm_std", 1.0),
        ratio_s_eq_t=config.get("ratio_s_eq_t", 0.6),
        alignment_ratio=config.get("alignment_ratio", 0.3),
        jvp_delta=config.get("jvp_delta", 1e-3),
        cfg_omega_range=config.get("cfg_omega_range", [1.0, 4.0]),
        cfg_cond_drop=config.get("cfg_cond_drop", 0.1),
        cfg_interval=config.get("cfg_interval", [0.0, 0.75]),
        adaptive_weight_p=config.get("adaptive_weight_p", 1.0),
    )

    # Print parameter summary
    n_main = sum(p.numel() for p in model.get_main_params())
    n_aux = sum(p.numel() for p in model.get_aux_params())
    print(f"[NaviBridgeFC] Main params: {n_main:,}  |  Aux params: {n_aux:,}")
    print(f"[NaviBridgeFC] Total params: {n_main + n_aux:,}")

    return model, diffusion


def _set_prior_fc(model, config, device):
    """Set prior model for optional conditioning."""
    if config.get("prior_policy", "gaussian") == "handcraft":
        prior = Prior_HandCraft(
            class_num=config.get("class_num", 5),
            angle_ranges=config.get("angle_ranges"),
            min_std_angle=config.get("min_std_angle", 5.0),
            max_std_angle=config.get("max_std_angle", 20.0),
            min_std_length=config.get("min_std_length", 1.0),
            max_std_length=config.get("max_std_length", 5.0),
            len_traj_pred=config.get("len_traj_pred", 8),
        )
    else:
        prior = None

    model.prior_model = PriorModel(
        prior=prior,
        len_traj_pred=config.get("len_traj_pred", 8),
        action_dim=config.get("action_dim", 2),
    )


def get_optimizer_and_scheduler_fc(config, model):
    """
    Create optimizers and schedulers for FlowConsist training.

    Returns two optimizers:
      - main_optimizer: for F_θ, vision encoder, dist/states heads
      - aux_optimizer:  for G_φ
    """
    lr = float(config["lr"])
    betas = tuple(config.get("adam_betas", [0.9, 0.95]))

    # Main optimizer (F_θ + vision encoder + heads)
    main_optimizer = Adam(
        model.get_main_params(),
        lr=lr,
        betas=betas,
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    # Aux optimizer (G_φ) — typically same lr
    aux_optimizer = Adam(
        model.get_aux_params(),
        lr=lr,
        betas=betas,
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    # Scheduler for main optimizer
    main_scheduler = None
    if config.get("scheduler") == "cosine":
        main_scheduler = CosineAnnealingLR(
            main_optimizer, T_max=config["epochs"]
        )

    aux_scheduler = None
    if config.get("scheduler") == "cosine":
        aux_scheduler = CosineAnnealingLR(
            aux_optimizer, T_max=config["epochs"]
        )

    return main_optimizer, aux_optimizer, main_scheduler, aux_scheduler
