"""
FlowConsist VLA — One-Shot Action Prediction via Flow Consistency.

Adapted from:
  "FlowConsist: Make Your Flow Consistent with Real Trajectory"
  (Zhang et al., arXiv:2602.06346, Feb 2026)

Architecture:
  Flow Matching path:   x_t = (1-t)*x₀ + t*ε,  t ∈ [0,1]
  Average velocity:     F_θ(x_t, s, t) — velocity from t to s
  1-NFE generation:     x₀ = x₁ - F_θ(x₁, 0, 1)

Training:
  1. Trajectory consistency (Eq.7):  replace conditional velocity with
     model's self-predicted marginal velocity in the total derivative
  2. Marginal velocity alignment (Eq.11):  train aux model G_φ to
     correct accumulated errors along the trajectory
  3. Built-in CFG:  ω as network input for controllable guidance

Usage:
  from flowconsist_core.models.navibridge_fc import create_model_fc
  from flowconsist_core.training.train_eval_loop_fc import train_eval_loop_fc
"""

__version__ = "1.0.0"
