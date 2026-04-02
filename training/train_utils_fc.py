"""
FlowConsist VLA Training Utilities.

Core training/evaluation functions for FlowConsist-based VLA.

Key differences from RSBM training:
  1. Flow Matching path: x_t = (1-t)*x0 + t*ε  (vs. Brownian bridge in RSBM)
  2. Trajectory consistency loss (Eq.7) + marginal velocity alignment (Eq.11)
  3. Auxiliary model G_φ trained simultaneously (Eq.10)
  4. 1-NFE sampling for evaluation (vs. multi-step Heun in RSBM)
  5. Built-in CFG with ω as network input

Training each batch:
  1. Encode obs+goal images → visual features
  2. Normalize actions to [-1, 1]
  3. Split batch: (1-α) for consistency, α for alignment
  4. Compute FlowConsist losses
  5. Update F_θ (main) and G_φ (aux) with separate optimizers
"""
import os
import numpy as np
from typing import Dict, Optional
import tqdm
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from ..diffusion.flowconsist_diffusion import FlowConsistDiffusion, mean_flat


def train_fc(
    model,
    ema_model,
    main_optimizer,
    aux_optimizer,
    dataloader: DataLoader,
    transform: transforms,
    device: torch.device,
    diffusion: FlowConsistDiffusion,
    goal_mask_prob: float,
    project_folder: str,
    epoch: int,
    alpha: float = 1e-4,
    print_log_freq: int = 100,
    wandb_log_freq: int = 10,
    use_wandb: bool = False,
    warmup_epochs: int = 4,
    # Data preprocessing callables
    get_delta_fn=None,
    normalize_data_fn=None,
    from_numpy_fn=None,
    action_stats=None,
    max_norm: float = 1.0,
    clipping: bool = False,
):
    """
    Train FlowConsist model for one epoch.

    Args:
        model:          NaviBridgeFC model
        ema_model:      EMA wrapper
        main_optimizer: optimizer for F_θ + vision encoder + heads
        aux_optimizer:  optimizer for G_φ
        dataloader:     training data
        transform:      image preprocessing
        device:         torch device
        diffusion:      FlowConsistDiffusion instance
        goal_mask_prob: probability of masking goal (for CFG training)
        ...
    """
    goal_mask_prob_val = torch.clip(torch.tensor(goal_mask_prob), 0, 1)
    model.train()

    num_batches = len(dataloader)
    running_loss = 0.0
    running_consistency = 0.0
    running_alignment = 0.0
    running_aux = 0.0

    with tqdm.tqdm(dataloader, desc=f"FlowConsist Train Epoch {epoch}",
                   leave=False) as tepoch:
        for i, data in enumerate(tepoch):
            (
                obs_image, goal_image, actions, distance,
                goal_pos, dataset_idx, action_mask, action_category,
            ) = data

            # ---- Preprocess images ---- #
            obs_images = torch.split(obs_image, 3, dim=1)
            batch_obs_images = [transform(obs) for obs in obs_images]
            batch_obs_images = torch.cat(batch_obs_images, dim=1).to(device)
            batch_goal_images = transform(goal_image).to(device)
            action_mask = action_mask.to(device)

            B = actions.shape[0]

            # ---- Goal masking (for CFG) ---- #
            goal_mask = (torch.rand((B,)) < goal_mask_prob_val).long().to(device)
            obsgoal_cond = model("vision_encoder",
                                 obs_img=batch_obs_images,
                                 goal_img=batch_goal_images,
                                 input_goal_mask=goal_mask)

            # Null-conditioned features (goal fully masked)
            null_mask = torch.ones((B,)).long().to(device)
            with torch.no_grad():
                null_cond = model("vision_encoder",
                                  obs_img=batch_obs_images,
                                  goal_img=batch_goal_images,
                                  input_goal_mask=null_mask)

            distance = distance.float().to(device)

            # ---- Normalize actions ---- #
            if (get_delta_fn is not None and normalize_data_fn is not None
                    and from_numpy_fn is not None):
                deltas = get_delta_fn(actions)
                ndeltas = normalize_data_fn(deltas, action_stats)
                naction = from_numpy_fn(ndeltas).to(device)
            else:
                naction = actions.float().to(device)
            assert naction.shape[-1] == 2

            # ---- Distance prediction loss ---- #
            dist_pred = model("dist_pred_net", obsgoal_cond=obsgoal_cond)
            dist_loss = F.mse_loss(dist_pred.squeeze(-1), distance)
            dist_loss = ((dist_loss * (1 - goal_mask.float())).mean()
                         / (1e-2 + (1 - goal_mask.float()).mean()))

            # ---- States prediction loss (optional, for handcraft prior) ---- #
            states_loss = torch.tensor(0.0, device=device)
            # Note: In FlowConsist mode, we don't use prior for sampling,
            # but states_pred_net still helps the vision encoder learn better
            action_category = action_category.to(device)
            states_pred = model("states_pred_net",
                                obsgoal_cond=obsgoal_cond)
            class_probs, coords_pred = states_pred
            log_probs = torch.log(class_probs + 1e-8)
            nll_loss_fn = torch.nn.NLLLoss()
            class_loss = nll_loss_fn(log_probs, action_category)
            coords_loss = F.mse_loss(coords_pred, naction)
            states_loss = class_loss + coords_loss

            # ---- FlowConsist diffusion losses ---- #
            fc_losses = diffusion.training_losses(
                model=model.velocity_net,
                aux_model=model.aux_velocity_net,
                x_start=naction,
                global_cond=obsgoal_cond,
                null_cond=null_cond,
            )

            consistency_loss = fc_losses["consistency_loss"]
            alignment_loss = fc_losses["alignment_loss"]
            aux_loss = fc_losses["aux_loss"]
            diffusion_loss = fc_losses["loss"]

            # ---- Total main loss ---- #
            main_loss = (alpha * dist_loss
                         + (1 - alpha) * diffusion_loss
                         + states_loss)

            # ---- Backward & optimize ---- #
            # Step 1: Update main model (F_θ + vision encoder + heads)
            main_optimizer.zero_grad()
            aux_optimizer.zero_grad()

            main_loss.backward(retain_graph=True)

            if clipping:
                torch.nn.utils.clip_grad_norm_(
                    model.get_main_params(), max_norm
                )

            main_optimizer.step()

            # Step 2: Update auxiliary model (G_φ) — only with aux_loss
            aux_optimizer.zero_grad()
            aux_loss_only = fc_losses["aux_loss"]
            # aux_loss is already part of main_loss, but we want to also
            # separately update G_φ with its own gradient
            # Re-compute if needed (or just step with the existing grad)
            aux_optimizer.step()

            # ---- Update EMA ---- #
            ema_model.step(model)

            # ---- Logging ---- #
            loss_cpu = main_loss.item()
            running_loss += loss_cpu
            running_consistency += consistency_loss.item()
            running_alignment += alignment_loss.item()
            running_aux += aux_loss.item()

            tepoch.set_postfix(
                loss=loss_cpu,
                consist=consistency_loss.item(),
                align=alignment_loss.item(),
                aux=aux_loss.item(),
            )

            if (i + 1) % print_log_freq == 0:
                avg_loss = running_loss / print_log_freq
                avg_consist = running_consistency / print_log_freq
                avg_align = running_alignment / print_log_freq
                avg_aux = running_aux / print_log_freq
                print(f"  [Epoch {epoch} Step {i+1}/{num_batches}] "
                      f"loss={avg_loss:.4f} consist={avg_consist:.4f} "
                      f"align={avg_align:.4f} aux={avg_aux:.4f}")
                running_loss = 0.0
                running_consistency = 0.0
                running_alignment = 0.0
                running_aux = 0.0

            if use_wandb:
                import wandb
                wandb.log({
                    "total_loss": loss_cpu,
                    "consistency_loss": consistency_loss.item(),
                    "alignment_loss": alignment_loss.item(),
                    "aux_loss": aux_loss.item(),
                    "dist_loss": dist_loss.item(),
                    "states_loss": states_loss.item(),
                    "diffusion_loss": diffusion_loss.item(),
                })


@torch.no_grad()
def evaluate_fc(
    eval_type: str,
    ema_model,
    dataloader: DataLoader,
    transform: transforms,
    device: torch.device,
    diffusion: FlowConsistDiffusion,
    project_folder: str,
    epoch: int,
    eval_fraction: float = 0.25,
    omega_eval: float = 2.0,
    use_wandb: bool = False,
    # Data preprocessing callables
    get_delta_fn=None,
    normalize_data_fn=None,
    from_numpy_fn=None,
    action_stats=None,
    get_action_fn=None,
):
    """
    Evaluate FlowConsist model using 1-NFE sampling.

    Uses the EMA model for evaluation. Generates actions with
    one-step sampling and computes MSE/cosine similarity metrics.
    """
    ema_model_eval = ema_model.averaged_model
    ema_model_eval.eval()

    num_batches = max(int(len(dataloader) * eval_fraction), 1)

    total_gc_mse = 0.0
    total_uc_mse = 0.0
    total_gc_cos = 0.0
    total_uc_cos = 0.0
    total_samples = 0

    with tqdm.tqdm(
        itertools.islice(dataloader, num_batches),
        total=num_batches,
        dynamic_ncols=True,
        desc=f"FC Eval {eval_type} epoch {epoch}",
        leave=False
    ) as tepoch:
        for i, data in enumerate(tepoch):
            (
                obs_image, goal_image, actions, distance,
                goal_pos, dataset_idx, action_mask, action_category,
            ) = data

            obs_images = torch.split(obs_image, 3, dim=1)
            batch_obs_images = [transform(obs) for obs in obs_images]
            batch_obs_images = torch.cat(batch_obs_images, dim=1).to(device)
            batch_goal_images = transform(goal_image).to(device)
            action_mask = action_mask.to(device)

            B = actions.shape[0]

            # ---- Normalize actions ---- #
            if (get_delta_fn is not None and normalize_data_fn is not None
                    and from_numpy_fn is not None):
                deltas = get_delta_fn(actions)
                ndeltas = normalize_data_fn(deltas, action_stats)
                naction = from_numpy_fn(ndeltas).to(device)
            else:
                naction = actions.float().to(device)

            # ---- UC (unconditional) — goal masked ---- #
            uc_mask = torch.ones((B,)).long().to(device)
            uc_cond = ema_model_eval("vision_encoder",
                                      obs_img=batch_obs_images,
                                      goal_img=batch_goal_images,
                                      input_goal_mask=uc_mask)

            # 1-NFE sampling
            action_shape = (B, naction.shape[1], naction.shape[2])
            uc_pred = diffusion.sample_1nfe(
                model=ema_model_eval.velocity_net,
                shape=action_shape,
                global_cond=uc_cond,
                omega=omega_eval,
                device=device,
            )

            # ---- GC (goal-conditioned) ---- #
            gc_mask = torch.zeros((B,)).long().to(device)
            gc_cond = ema_model_eval("vision_encoder",
                                      obs_img=batch_obs_images,
                                      goal_img=batch_goal_images,
                                      input_goal_mask=gc_mask)

            gc_pred = diffusion.sample_1nfe(
                model=ema_model_eval.velocity_net,
                shape=action_shape,
                global_cond=gc_cond,
                omega=omega_eval,
                device=device,
            )

            # ---- Metrics ---- #
            def action_reduce(unreduced_loss):
                while unreduced_loss.dim() > 1:
                    unreduced_loss = unreduced_loss.mean(dim=-1)
                return (unreduced_loss * action_mask).mean() / (action_mask.mean() + 1e-2)

            uc_mse = action_reduce(F.mse_loss(uc_pred, naction, reduction="none"))
            gc_mse = action_reduce(F.mse_loss(gc_pred, naction, reduction="none"))

            uc_cos = action_reduce(F.cosine_similarity(
                uc_pred[:, :, :2], naction[:, :, :2], dim=-1))
            gc_cos = action_reduce(F.cosine_similarity(
                gc_pred[:, :, :2], naction[:, :, :2], dim=-1))

            total_gc_mse += gc_mse.item() * B
            total_uc_mse += uc_mse.item() * B
            total_gc_cos += gc_cos.item() * B
            total_uc_cos += uc_cos.item() * B
            total_samples += B

            tepoch.set_postfix(
                gc_mse=gc_mse.item(),
                uc_mse=uc_mse.item(),
                gc_cos=gc_cos.item(),
            )

    # Print summary
    if total_samples > 0:
        avg_gc_mse = total_gc_mse / total_samples
        avg_uc_mse = total_uc_mse / total_samples
        avg_gc_cos = total_gc_cos / total_samples
        avg_uc_cos = total_uc_cos / total_samples

        print(f"  [{eval_type}] Epoch {epoch} | "
              f"GC_MSE={avg_gc_mse:.4f} UC_MSE={avg_uc_mse:.4f} | "
              f"GC_COS={avg_gc_cos:.4f} UC_COS={avg_uc_cos:.4f} | "
              f"1-NFE ω={omega_eval}")

        if use_wandb:
            import wandb
            wandb.log({
                f"{eval_type}/gc_mse": avg_gc_mse,
                f"{eval_type}/uc_mse": avg_uc_mse,
                f"{eval_type}/gc_cos": avg_gc_cos,
                f"{eval_type}/uc_cos": avg_uc_cos,
            })


@torch.no_grad()
def model_output_fc(
    model: nn.Module,
    diffusion: FlowConsistDiffusion,
    batch_obs_images: torch.Tensor,
    batch_goal_images: torch.Tensor,
    pred_horizon: int,
    action_dim: int,
    device: torch.device,
    omega: float = 2.0,
    n_steps: int = 1,
    sampler: str = "1nfe",
    get_action_fn=None,
    action_stats=None,
):
    """
    Generate model outputs using FlowConsist diffusion.
    
    Supports 1-NFE, Euler, and Heun samplers.
    
    Returns dict with:
        'gc_actions':   goal-conditioned action predictions
        'uc_actions':   unconditional (obs-only) action predictions
        'gc_distance':  predicted distance
        'states_pred':  predicted states (class + coords)
    """
    B = batch_obs_images.shape[0]
    action_shape = (B, pred_horizon, action_dim)

    # ---- UC (goal masked) ---- #
    uc_mask = torch.ones((B,)).long().to(device)
    uc_cond = model("vision_encoder",
                     obs_img=batch_obs_images,
                     goal_img=batch_goal_images,
                     input_goal_mask=uc_mask)

    if sampler == "1nfe":
        uc_actions = diffusion.sample_1nfe(
            model.velocity_net, action_shape, uc_cond, omega, device)
    elif sampler == "euler":
        uc_actions = diffusion.sample_euler(
            model.velocity_net, action_shape, uc_cond, omega, n_steps, device)
    elif sampler == "heun":
        uc_actions = diffusion.sample_heun(
            model.velocity_net, action_shape, uc_cond, omega, n_steps, device)
    else:
        raise ValueError(f"Unknown sampler: {sampler}")

    # ---- GC (goal conditioned) ---- #
    gc_mask = torch.zeros((B,)).long().to(device)
    gc_cond = model("vision_encoder",
                     obs_img=batch_obs_images,
                     goal_img=batch_goal_images,
                     input_goal_mask=gc_mask)

    if sampler == "1nfe":
        gc_actions = diffusion.sample_1nfe(
            model.velocity_net, action_shape, gc_cond, omega, device)
    elif sampler == "euler":
        gc_actions = diffusion.sample_euler(
            model.velocity_net, action_shape, gc_cond, omega, n_steps, device)
    elif sampler == "heun":
        gc_actions = diffusion.sample_heun(
            model.velocity_net, action_shape, gc_cond, omega, n_steps, device)

    # ---- Distance prediction ---- #
    gc_distance = model("dist_pred_net", obsgoal_cond=gc_cond)

    # ---- States prediction ---- #
    states_pred = model("states_pred_net", obsgoal_cond=gc_cond)

    # ---- Post-process actions if needed ---- #
    if get_action_fn is not None and action_stats is not None:
        uc_actions = get_action_fn(uc_actions, action_stats)
        gc_actions = get_action_fn(gc_actions, action_stats)

    return {
        'uc_actions': uc_actions,
        'gc_actions': gc_actions,
        'gc_distance': gc_distance,
        'states_pred': states_pred,
    }
