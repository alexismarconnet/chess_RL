import chess
import numpy as np
from .board_encoder import board_to_tensor, action_to_move, get_legal_action_mask

# Valeurs réduites utilisées pour le shaping des captures (récompense intermédiaire)
MATERIAL_VALUES = {
    chess.PAWN: 0.01,
    chess.KNIGHT: 0.03,
    chess.BISHOP: 0.03,
    chess.ROOK: 0.05,
    chess.QUEEN: 0.09,
    chess.KING: 0.0,
}

# Valeurs classiques en pions (cible de valeur z pour les nulles / parties tronquées)
PAWN_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

# Correspondance terminaison python-chess -> libellé de résultat
_DRAW_LABELS = {
    chess.Termination.STALEMATE: "draw_stalemate",
    chess.Termination.THREEFOLD_REPETITION: "draw_repetition",
    chess.Termination.FIVEFOLD_REPETITION: "draw_repetition",
    chess.Termination.INSUFFICIENT_MATERIAL: "draw_insufficient",
    chess.Termination.FIFTY_MOVES: "draw_50moves",
    chess.Termination.SEVENTYFIVE_MOVES: "draw_50moves",
}


def get_outcome(board: chess.Board):
    """
    Résultat de la partie, ou None si elle continue.
    Mat, pat, matériel insuffisant, quintuple répétition et règle des 75 coups (règles automatiques),
    plus deux nulles considérées comme réclamées d'office :
    - triple répétition EFFECTIVE (la position actuelle est apparue 3 fois) ;
    - règle des 50 coups (100 demi-coups sans prise ni coup de pion).
    On n'utilise PAS `outcome(claim_draw=True)` : python-chess y déclare nulle dès qu'un joueur
    POURRAIT répéter au coup suivant, ce qui coupait les parties bien trop tôt.
    """
    outcome = board.outcome()
    if outcome is not None:
        return outcome
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


def material_diff_pawns(board: chess.Board, color: chess.Color) -> float:
    """Différence de matériel (en pions) du point de vue de `color`."""
    diff = 0
    for piece in board.piece_map().values():
        val = PAWN_VALUES[piece.piece_type]
        diff += val if piece.color == color else -val
    return float(diff)


class ChessEnvironment:
    """
    Environnement d'échecs standardisé pour l'Apprentissage par Renforcement.

    Fin de partie : voir `get_outcome` (mat, pat, matériel insuffisant, triple répétition
    effective, règle des 50 coups).

    Convention de récompense : toute récompense renvoyée par `step` est exprimée du point de vue
    du joueur QUI VIENT DE JOUER le coup.
    """
    def __init__(self, use_material_rewards: bool = False):
        self.board = chess.Board()
        self.use_material_rewards = use_material_rewards

    def reset(self) -> np.ndarray:
        """Remet l'échiquier à zéro et retourne l'état initial (tenseur)."""
        self.board.reset()
        return board_to_tensor(self.board)

    def get_state(self) -> np.ndarray:
        """Retourne l'état actuel sous forme de tenseur."""
        return board_to_tensor(self.board)

    def get_legal_mask(self) -> np.ndarray:
        """Retourne le masque des coups légaux pour l'état actuel."""
        return get_legal_action_mask(self.board)

    def get_legal_moves(self):
        """Retourne la liste des objets chess.Move légaux."""
        return list(self.board.legal_moves)

    def is_game_over(self) -> bool:
        return get_outcome(self.board) is not None

    def step(self, action_or_move):
        """
        Exécute une action (indice entier ou chess.Move) et retourne
        (next_state_tensor, reward, done, info).

        Récompense (point de vue du joueur qui vient de jouer) :
        - victoire : +1.0 (un joueur ne peut gagner que sur son propre coup) ;
        - nulle : 0.0 ;
        - sinon : 0.0, ou, si `use_material_rewards`, + valeur réduite de la pièce capturée
          et une légère pénalité de -0.001 par coup.
        info["result"] ∈ {white_win, black_win, draw_stalemate, draw_repetition,
                          draw_insufficient, draw_50moves, draw} quand done est vrai.
        """
        if self.is_game_over():
            raise ValueError("La partie est terminée : appeler reset() avant de rejouer.")

        if isinstance(action_or_move, chess.Move):
            move = action_or_move
        else:
            move = action_to_move(action_or_move, self.board)

        if move is None or move not in self.board.legal_moves:
            raise ValueError(f"Action / coup illégal tenté : {action_or_move}")

        reward = 0.0
        if self.use_material_rewards:
            reward -= 0.001
            if self.board.is_capture(move):
                if self.board.is_en_passant(move):
                    reward += MATERIAL_VALUES[chess.PAWN]
                else:
                    captured = self.board.piece_at(move.to_square)
                    reward += MATERIAL_VALUES[captured.piece_type]

        mover = self.board.turn
        self.board.push(move)

        outcome = get_outcome(self.board)
        done = outcome is not None
        info = {}

        if done:
            if outcome.winner is not None:
                reward = 1.0 if outcome.winner == mover else -1.0
                info["result"] = "white_win" if outcome.winner == chess.WHITE else "black_win"
            else:
                reward = 0.0
                info["result"] = _DRAW_LABELS.get(outcome.termination, "draw")

        return self.get_state(), float(reward), done, info

    def render(self):
        """Affiche l'échiquier dans le terminal."""
        print("\n" + str(self.board) + "\n")
