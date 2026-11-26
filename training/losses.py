import torch
import torch.nn.functional as F


def compute_losses(model, states: torch.Tensor, target_pi: torch.Tensor, target_z: torch.Tensor):
    """
    Pertes AlphaZero, partagées par l'entraînement RL et l'entraînement supervisé.
    - Policy : cross-entropy entre la distribution cible pi (B, NUM_ACTIONS) et les logits.
    - Value  : MSE entre la valeur prédite (B, 1) et la cible z (B, 1).
    Renvoie (policy_loss, value_loss, policy_logits).
    """
    policy_logits, values = model(states)
    value_loss = F.mse_loss(values, target_z)
    log_probs = F.log_softmax(policy_logits, dim=-1)
    policy_loss = -(target_pi * log_probs).sum(dim=-1).mean()
    return policy_loss, value_loss, policy_logits


def policy_top1_accuracy(policy_logits: torch.Tensor, target_pi: torch.Tensor) -> float:
    """Proportion d'exemples où l'argmax des logits coïncide avec l'argmax de la cible."""
    return (policy_logits.argmax(dim=-1) == target_pi.argmax(dim=-1)).float().mean().item()
