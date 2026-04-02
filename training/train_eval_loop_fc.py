"""
FlowConsist VLA Training and Evaluation Loop.

Top-level function that orchestrates multi-epoch training and evaluation.

Key features vs RSBM loop:
  - Dual optimizer (main for F_θ + vision, aux for G_φ)
  - 1-NFE evaluation (single-step action generation)
  - Checkpoint saving with proper numeric sorting
  - Warmup support for learning rate
"""
import os
import re
import numpy as np
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from .train_utils_fc import train_fc, evaluate_fc
from ..diffusion.flowconsist_diffusion import FlowConsistDiffusion


def train_eval_loop_fc(
    train_model: bool,
    model: nn.Module,
    main_optimizer,
    aux_optimizer,
    main_scheduler,
    aux_scheduler,
    diffusion: FlowConsistDiffusion,
    train_loader: DataLoader,
    test_dataloaders: Dict[str, DataLoader],
    transform: transforms,
    goal_mask_prob: float,
    epochs: int,
    device: torch.device,
    project_folder: str,
    print_log_freq: int = 100,
    wandb_log_freq: int = 10,
    current_epoch: int = 0,
    alpha: float = 1e-4,
    use_wandb: bool = False,
    eval_fraction: float = 0.25,
    eval_freq: int = 1,
    save_freq: int = 1,
    omega_eval: float = 2.0,
    warmup_epochs: int = 4,
    ema_model_cls=None,
    clipping: bool = False,
    max_norm: float = 1.0,
    # Data preprocessing
    get_delta_fn=None,
    normalize_data_fn=None,
    from_numpy_fn=None,
    action_stats=None,
    get_action_fn=None,
):
    """
    Full training and evaluation loop for FlowConsist VLA.

    Args:
        train_model:       whether to train (vs eval-only)
        model:             NaviBridgeFC model
        main_optimizer:    optimizer for F_θ + vision + heads
        aux_optimizer:     optimizer for G_φ
        main_scheduler:    LR scheduler for main optimizer
        aux_scheduler:     LR scheduler for aux optimizer
        diffusion:         FlowConsistDiffusion instance
        train_loader:      training DataLoader
        test_dataloaders:  dict of eval DataLoaders
        transform:         image preprocessing
        goal_mask_prob:    CFG training: probability of masking goal
        epochs:            number of training epochs
        device:            torch device
        project_folder:    checkpoint save directory
        ...
    """
    os.makedirs(project_folder, exist_ok=True)
    latest_path = os.path.join(project_folder, "latest.pth")

    # ---- Create EMA model ---- #
    if ema_model_cls is not None:
        ema_model = ema_model_cls(model=model, power=0.75)
    else:
        class SimpleEMA:
            def __init__(self, model):
                self.averaged_model = model
            def step(self, model):
                pass
        ema_model = SimpleEMA(model)

    print(f"=" * 60)
    print(f"  FlowConsist VLA Training")
    print(f"  Epochs: {current_epoch} → {current_epoch + epochs - 1}")
    print(f"  1-NFE evaluation with ω = {omega_eval}")
    print(f"  Goal mask prob: {goal_mask_prob}")
    print(f"  Device: {device}")
    print(f"=" * 60)

    for epoch in range(current_epoch, current_epoch + epochs):
        # ---- Training ---- #
        if train_model:
            print(f"\n{'─' * 40}")
            print(f"  Epoch {epoch}/{current_epoch + epochs - 1}")
            print(f"{'─' * 40}")

            train_fc(
                model=model,
                ema_model=ema_model,
                main_optimizer=main_optimizer,
                aux_optimizer=aux_optimizer,
                dataloader=train_loader,
                transform=transform,
                device=device,
                diffusion=diffusion,
                goal_mask_prob=goal_mask_prob,
                project_folder=project_folder,
                epoch=epoch,
                alpha=alpha,
                print_log_freq=print_log_freq,
                wandb_log_freq=wandb_log_freq,
                use_wandb=use_wandb,
                warmup_epochs=warmup_epochs,
                get_delta_fn=get_delta_fn,
                normalize_data_fn=normalize_data_fn,
                from_numpy_fn=from_numpy_fn,
                action_stats=action_stats,
                max_norm=max_norm,
                clipping=clipping,
            )

        # ---- Save checkpoints ---- #
        if (epoch + 1) % save_freq == 0:
            # Save with numeric naming (avoids sorted() string ordering issues)
            ckpt_name = f"model-{epoch:05d}.pth"  # zero-padded for correct sorting
            ckpt_path = os.path.join(project_folder, ckpt_name)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'main_optimizer_state_dict': main_optimizer.state_dict(),
                'aux_optimizer_state_dict': aux_optimizer.state_dict(),
                'main_scheduler_state_dict': (main_scheduler.state_dict()
                                               if main_scheduler else None),
                'aux_scheduler_state_dict': (aux_scheduler.state_dict()
                                              if aux_scheduler else None),
            }, ckpt_path)

            # Save EMA model
            ema_path = os.path.join(project_folder, f"ema-{epoch:05d}.pth")
            torch.save(ema_model.averaged_model.state_dict(), ema_path)

            # Save latest (for easy resume)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'main_optimizer_state_dict': main_optimizer.state_dict(),
                'aux_optimizer_state_dict': aux_optimizer.state_dict(),
                'main_scheduler_state_dict': (main_scheduler.state_dict()
                                               if main_scheduler else None),
                'aux_scheduler_state_dict': (aux_scheduler.state_dict()
                                              if aux_scheduler else None),
            }, latest_path)
            torch.save(ema_model.averaged_model.state_dict(),
                       os.path.join(project_folder, "ema_latest.pth"))

            print(f"  ✓ Saved checkpoint: {ckpt_name}")

        # ---- Evaluation ---- #
        if (epoch + 1) % eval_freq == 0:
            for dataset_type, loader in test_dataloaders.items():
                evaluate_fc(
                    eval_type=dataset_type,
                    ema_model=ema_model,
                    dataloader=loader,
                    transform=transform,
                    device=device,
                    diffusion=diffusion,
                    project_folder=project_folder,
                    epoch=epoch,
                    eval_fraction=eval_fraction,
                    omega_eval=omega_eval,
                    use_wandb=use_wandb,
                    get_delta_fn=get_delta_fn,
                    normalize_data_fn=normalize_data_fn,
                    from_numpy_fn=from_numpy_fn,
                    action_stats=action_stats,
                    get_action_fn=get_action_fn,
                )

        # ---- Step schedulers ---- #
        if main_scheduler is not None:
            main_scheduler.step()
        if aux_scheduler is not None:
            aux_scheduler.step()

    print(f"\n{'=' * 60}")
    print(f"  FlowConsist VLA TRAINING FINISHED")
    print(f"{'=' * 60}")


def resume_from_checkpoint(model, main_optimizer, aux_optimizer,
                           main_scheduler, aux_scheduler,
                           project_folder, device):
    """
    Resume training from the latest checkpoint.

    Uses numeric sorting to find the latest checkpoint correctly.
    """
    latest_path = os.path.join(project_folder, "latest.pth")
    if not os.path.exists(latest_path):
        # Try to find the latest numbered checkpoint
        ckpt_files = [f for f in os.listdir(project_folder)
                      if f.startswith("model-") and f.endswith(".pth")]
        if not ckpt_files:
            print("No checkpoint found. Starting from scratch.")
            return 0

        # Sort by numeric value, not string order!
        def extract_epoch(fname):
            match = re.search(r'model-(\d+)', fname)
            return int(match.group(1)) if match else -1

        ckpt_files.sort(key=extract_epoch)
        latest_path = os.path.join(project_folder, ckpt_files[-1])

    print(f"Resuming from: {latest_path}")
    checkpoint = torch.load(latest_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    main_optimizer.load_state_dict(checkpoint['main_optimizer_state_dict'])
    aux_optimizer.load_state_dict(checkpoint['aux_optimizer_state_dict'])

    if main_scheduler and checkpoint.get('main_scheduler_state_dict'):
        main_scheduler.load_state_dict(checkpoint['main_scheduler_state_dict'])
    if aux_scheduler and checkpoint.get('aux_scheduler_state_dict'):
        aux_scheduler.load_state_dict(checkpoint['aux_scheduler_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    print(f"Resumed from epoch {checkpoint['epoch']}, starting at {start_epoch}")
    return start_epoch
