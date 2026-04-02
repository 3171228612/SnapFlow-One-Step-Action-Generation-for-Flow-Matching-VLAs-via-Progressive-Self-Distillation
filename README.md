# FlowConsist Core (Code-Only Release)

Minimal implementation of **FlowConsist-style one-step action generation** for VLA training.

This folder is a lightweight, code-only package intended for reproduction/integration, containing:
- flow-consistency diffusion core
- training/evaluation loop
- default YAML config

No datasets, checkpoints, or large assets are included.

---

## What is included

```text
flowconsist_core/
├─ diffusion/
│  ├─ flowconsist_diffusion.py   # core losses + 1-NFE sampling
│  ├─ resample.py                # lognormal/uniform time samplers
│  └─ __init__.py
├─ training/
│  ├─ train_utils_fc.py          # per-epoch train/eval utilities
│  ├─ train_eval_loop_fc.py      # outer train/eval loop + checkpoint resume
│  └─ __init__.py
├─ flowconsist_vla.yaml          # default training config
└─ __init__.py
```

---

## Core design

- **Flow path**: \(x_t=(1-t)x_0+t\epsilon\), \(t\in[0,1]\)
- **Trajectory consistency** + **marginal velocity alignment**
- **Dual optimization**:
  - main network \(F_\theta\)
  - auxiliary network \(G_\phi\)
- **1-NFE inference** (single-step action generation)
- Built-in **CFG support** (\(\omega\) as model input)

---

## Quick usage

### 1) Import package

```python
from flowconsist_core.diffusion import FlowConsistDiffusion
from flowconsist_core.training import train_eval_loop_fc
```

### 2) Build diffusion object

```python
diffusion = FlowConsistDiffusion(
    t_min=1e-4,
    t_max=0.9999,
    t_lognorm_mean=-0.4,
    t_lognorm_std=1.0,
    ratio_s_eq_t=0.6,
    alignment_ratio=0.3,
    jvp_delta=1e-3,
)
```

### 3) Run training loop

```python
train_eval_loop_fc(
    train_model=True,
    model=model,
    main_optimizer=main_optimizer,
    aux_optimizer=aux_optimizer,
    main_scheduler=main_scheduler,
    aux_scheduler=aux_scheduler,
    diffusion=diffusion,
    train_loader=train_loader,
    test_dataloaders=test_dataloaders,
    transform=transform,
    goal_mask_prob=0.5,
    epochs=80,
    device=device,
    project_folder="./outputs/flowconsist_vla",
)
```

---

## Config

Default config file: `flowconsist_vla.yaml`

Important fields:
- training: `batch_size`, `epochs`, `lr`, `scheduler`, `warmup_epochs`
- consistency: `ratio_s_eq_t`, `alignment_ratio`, `jvp_delta`
- guidance: `cfg_omega_range`, `cfg_cond_drop`, `cfg_interval`
- logging/eval: `print_log_freq`, `eval_freq`, `save_freq`

---

## Notes for release

This is a **minimal code release** for core method reproduction.
If you open-source this folder directly, it is ready to upload as-is.

Recommended to add in your main repo (optional):
- environment file (`requirements.txt` or `environment.yml`)
- data preparation script/docs
- checkpoint loading example

---

## Citation

If this code helps your research, please cite your SnapFlow/FlowConsist paper accordingly.
