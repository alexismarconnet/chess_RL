import chess
import numpy as np

# Mappage des types de pièces pour les 12 premiers canaux
PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

# Nombre de plans du tenseur d'entrée et taille de l'espace d'actions.
# Ce sont les SEULES définitions de ces tailles dans le projet : tout le reste doit les importer.
NUM_PLANES = 17
NUM_ACTIONS = 4288

# Sous-promotions : 2 couleurs x 8 colonnes de départ x 3 directions x 3 pièces = 144 indices
# (placés après les 4096 indices "case de départ x case d'arrivée").
_UNDERPROMO_BASE = 4096
_UNDERPROMO_PER_COLOR = 72
_UNDERPROMO_INDEX = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """
    Convertit un objet chess.Board en un tenseur 3D (NUM_PLANES, 8, 8) de type float32.
    - Canaux 0 à 5   : Pièces blanches [Pion, Cavalier, Fou, Tour, Dame, Roi]
    - Canaux 6 à 11  : Pièces noires [Pion, Cavalier, Fou, Tour, Dame, Roi]
    - Canal 12       : Tour de jeu (1.0 si c'est aux Blancs, 0.0 si c'est aux Noirs)
    - Canal 13       : Droits de roque (0.25 par droit restant)
    - Canal 14       : Case de prise en passant (1.0 sur la case si une prise en passant est légale)
    - Canal 15       : Compteur des 50 coups (halfmove_clock / 100, plafonné à 1.0)
    - Canal 16       : Répétition (1.0 si la position est déjà apparue au moins une fois)
    """
    tensor = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)

    # Canaux de pièces (0 à 11)
    for sq, piece in board.piece_map().items():
        piece_idx = PIECE_TYPES.index(piece.piece_type)
        channel = piece_idx if piece.color == chess.WHITE else 6 + piece_idx
        tensor[channel, chess.square_rank(sq), chess.square_file(sq)] = 1.0

    # Canal du tour (12)
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    # Canal des droits de roque (13)
    castling_val = 0.0
    for color in (chess.WHITE, chess.BLACK):
        if board.has_kingside_castling_rights(color):
            castling_val += 0.25
        if board.has_queenside_castling_rights(color):
            castling_val += 0.25
    tensor[13, :, :] = castling_val

    # Canal en passant (14) : uniquement si la prise est réellement légale
    if board.ep_square is not None and board.has_legal_en_passant():
        tensor[14, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0

    # Canal du compteur des 50 coups (15)
    tensor[15, :, :] = min(board.halfmove_clock, 100) / 100.0

    # Canal de répétition (16)
    if board.is_repetition(2):
        tensor[16, :, :] = 1.0

    return tensor


def position_key(board: chess.Board) -> str:
    """
    Clé de cache d'une position : FEN + indicateur de répétition
    (le FEN ne contient pas l'historique, alors que le canal 16 en dépend).
    """
    return f"{board.fen()}|{int(board.is_repetition(2))}"


def move_to_action(move: chess.Move) -> int:
    """
    Encode un chess.Move en un indice d'action unique dans [0, NUM_ACTIONS).
    - Coups normaux et promotions en dame : from_square * 64 + to_square (0..4095)
    - Sous-promotions (cavalier, fou, tour) :
      4096 + couleur*72 + (colonne_départ*3 + direction)*3 + pièce
      où direction = colonne_arrivée - colonne_départ + 1 (0 = prise à gauche, 1 = poussée, 2 = prise à droite)
      et couleur = 0 si le pion promeut sur la 8e rangée (Blancs), 1 sur la 1re (Noirs).
    """
    from_sq = move.from_square
    to_sq = move.to_square

    if move.promotion is None or move.promotion == chess.QUEEN:
        return from_sq * 64 + to_sq

    if move.promotion not in _UNDERPROMO_INDEX:
        raise ValueError(f"Type de promotion inattendu : {move}")

    from_file = chess.square_file(from_sq)
    direction = chess.square_file(to_sq) - from_file + 1
    color_offset = 0 if chess.square_rank(to_sq) == 7 else _UNDERPROMO_PER_COLOR
    return _UNDERPROMO_BASE + color_offset + (from_file * 3 + direction) * 3 + _UNDERPROMO_INDEX[move.promotion]


def legal_action_map(board: chess.Board) -> dict:
    """
    Renvoie le dictionnaire {indice d'action: chess.Move} des coups légaux de la position.
    """
    return {move_to_action(m): m for m in board.legal_moves}


def action_to_move(action: int, board: chess.Board):
    """
    Décode un indice d'action en chess.Move légal pour la position actuelle.
    Renvoie None si l'action ne correspond à aucun coup légal (aucun repli silencieux).
    """
    return legal_action_map(board).get(int(action))


def get_legal_action_mask(board: chess.Board) -> np.ndarray:
    """
    Renvoie un masque float32 de taille NUM_ACTIONS où 1.0 indique un coup légal.
    """
    mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for act in legal_action_map(board):
        mask[act] = 1.0
    return mask
