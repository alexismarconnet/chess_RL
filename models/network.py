import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from environment.board_encoder import NUM_PLANES, NUM_MOVE_PLANES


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
    Réseau de neurones Policy-Value (format v2, entrée vue du joueur au trait).
    - Entrée : tenseur (B, NUM_PLANES, 8, 8)
    - Policy : logits (B, NUM_ACTIONS), dans l'ordre plan * 64 + case (voir environment/board_encoder.py).
      Tête convolutive : conv 3x3 puis conv 1x1 vers 73 plans de coups (comme AlphaZero / Leela) ;
      presque tous les paramètres restent dans le tronc résiduel.
    - Value : estimation dans [-1, 1] (B, 1), du point de vue du joueur au trait.
    """
    def __init__(self, in_channels: int = NUM_PLANES, num_blocks: int = 8, hidden_dim: int = 128,
                 value_planes: int = 32, value_hidden: int = 128):
        super().__init__()
        self.num_blocks = num_blocks
        self.hidden_dim = hidden_dim

        # 1. Convolution initiale
        self.conv_in = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(hidden_dim)

        # 2. Tour résiduelle
        self.res_blocks = nn.ModuleList([ResidualBlock(hidden_dim) for _ in range(num_blocks)])

        # 3. Tête Policy (convolutive)
        self.policy_conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False)
        self.policy_bn1 = nn.BatchNorm2d(hidden_dim)
        self.policy_conv2 = nn.Conv2d(hidden_dim, NUM_MOVE_PLANES, kernel_size=1)

        # 4. Tête Value
        self.value_conv = nn.Conv2d(hidden_dim, value_planes, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_planes)
        self.value_fc1 = nn.Linear(value_planes * 64, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def forward(self, x: torch.Tensor):
        out = F.relu(self.bn_in(self.conv_in(x)))
        for block in self.res_blocks:
            out = block(out)

        p = F.relu(self.policy_bn1(self.policy_conv1(out)))
        policy_logits = self.policy_conv2(p).flatten(1)            # (B, 73 * 64) : plan * 64 + case

        v = F.relu(self.value_bn(self.value_conv(out))).flatten(1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))
        return policy_logits, value


def param_groups(net: nn.Module, weight_decay: float):
    """Groupes de paramètres pour AdamW : pas de weight decay sur les BatchNorm ni sur les biais."""
    decay, no_decay = [], []
    for name, param in getattr(net, "_orig_mod", net).named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 else decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


# --------------------------------------------------------------------------
# Sauvegarde / chargement des poids, compatibles entre tous les scripts
# --------------------------------------------------------------------------

_COMPILE_PREFIX = "_orig_mod."


def clean_state_dict(state_dict: dict) -> dict:
    """Retire le préfixe '_orig_mod.' ajouté par torch.compile (anciens checkpoints)."""
    return {k.removeprefix(_COMPILE_PREFIX): v for k, v in state_dict.items()}


class LegacyModelError(RuntimeError):
    """Poids d'un ancien format de réseau (encodage v1), illisibles par ce code."""


def check_format(state_dict: dict, path: str = None):
    """Lève LegacyModelError si `state_dict` n'est pas un ChessNet au format actuel (v2)."""
    sd = clean_state_dict(state_dict)
    where = f" '{path}'" if path else ""
    if "policy_conv2.weight" not in sd or sd["conv_in.weight"].shape[1] != NUM_PLANES:
        raise LegacyModelError(
            f"Modèle{where} au format v1 (ancien encodage, tête policy dense) : il ne peut pas être utilisé avec "
            f"ce code. Pour l'évaluer, utilisez la copie du code v1 (dossier ~/chess_RL_v1).")


def infer_arch(state_dict: dict) -> dict:
    """Architecture (num_blocks, hidden_dim) d'un state_dict de ChessNet v2, déduite de la forme des poids."""
    sd = clean_state_dict(state_dict)
    check_format(sd)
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
    tmp = path + ".tmp"            # écriture puis renommage : une interruption ne laisse jamais un fichier tronqué
    torch.save(net.state_dict(), tmp)
    os.replace(tmp, path)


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
    check_format(obj, path)
    try:
        net.load_state_dict(clean_state_dict(obj))
    except RuntimeError as e:
        raise RuntimeError(
            f"Checkpoint '{path}' incompatible avec l'architecture actuelle "
            f"(ancien encodage ou autre taille de réseau ?). Réentraîner le modèle.\n{e}"
        ) from e
