import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from environment.board_encoder import NUM_PLANES, NUM_ACTIONS


class ResidualBlock(nn.Module):
    """
    Bloc résiduel (ResNet) standard pour stabiliser et approfondir l'apprentissage.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class ChessNet(nn.Module):
    """
    Réseau de neurones Policy-Value pour le jeu d'échecs.
    - Entrée : Tenseur de forme (B, NUM_PLANES, 8, 8)
    - Sortie 1 (Policy) : Logits sur l'espace d'actions (B, NUM_ACTIONS)
    - Sortie 2 (Value) : Estimation de la position entre -1.0 et +1.0 (B, 1),
      du point de vue du joueur au trait.
    """
    def __init__(self, in_channels: int = NUM_PLANES, num_actions: int = NUM_ACTIONS,
                 num_blocks: int = 8, hidden_dim: int = 128):
        super().__init__()
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim

        # 1. Convolution initiale
        self.conv_in = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(hidden_dim)

        # 2. Tour résiduelle
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])

        # 3. Tête Policy
        self.policy_conv = nn.Conv2d(hidden_dim, 32, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * 8 * 8, num_actions)

        # 4. Tête Value
        self.value_conv = nn.Conv2d(hidden_dim, 8, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc1 = nn.Linear(8 * 8 * 8, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        out = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.res_blocks:
            out = block(out)

        p = F.relu(self.policy_bn(self.policy_conv(out)))
        p = p.view(p.size(0), -1)
        policy_logits = self.policy_fc(p)

        v = F.relu(self.value_bn(self.value_conv(out)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value


# --------------------------------------------------------------------------
# Sauvegarde / chargement des poids, compatibles entre tous les scripts
# --------------------------------------------------------------------------

_COMPILE_PREFIX = "_orig_mod."


def clean_state_dict(state_dict: dict) -> dict:
    """Retire le préfixe '_orig_mod.' ajouté par torch.compile (anciens checkpoints)."""
    return {k.removeprefix(_COMPILE_PREFIX): v for k, v in state_dict.items()}


def infer_arch(state_dict: dict) -> dict:
    """Architecture (num_blocks, hidden_dim) d'un state_dict de ChessNet, déduite de la forme des poids."""
    sd = clean_state_dict(state_dict)
    hidden_dim = sd["conv_in.weight"].shape[0]
    num_blocks = len({k.split(".")[1] for k in sd if k.startswith("res_blocks.")})
    return {"num_blocks": num_blocks, "hidden_dim": hidden_dim}


def read_state_dict(path: str, device=None) -> dict:
    """state_dict d'un fichier de poids (simple ou checkpoint complet {"model": ...}), sans préfixe compile."""
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = obj["model"]
    return clean_state_dict(obj)


def save_weights(net: nn.Module, path: str):
    """Sauvegarde les poids (sans préfixe torch.compile) dans `path`."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    # Si on reçoit par erreur un module compilé, on sauvegarde le module d'origine
    net = getattr(net, "_orig_mod", net)
    torch.save(net.state_dict(), path)


def load_weights(net: nn.Module, path: str, device=None):
    """
    Charge dans `net` :
    - un state_dict simple (avec ou sans préfixe '_orig_mod.'),
    - ou un checkpoint complet {"model": state_dict, "optimizer": ..., ...}.
    Lève une RuntimeError explicite si l'architecture ne correspond pas.
    """
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = obj["model"]
    net = getattr(net, "_orig_mod", net)
    try:
        net.load_state_dict(clean_state_dict(obj))
    except RuntimeError as e:
        raise RuntimeError(
            f"Checkpoint '{path}' incompatible avec l'architecture actuelle "
            f"(ancien encodage ou autre taille de réseau ?). Réentraîner le modèle.\n{e}"
        ) from e
