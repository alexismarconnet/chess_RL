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


# Encodage compact d'une position (17 entiers) : exactement l'information du tenseur d'entrée.
#   [0:12]  bitboards des pièces (Blancs P N B R Q K, puis Noirs), en int64 (bits = cases a1..h8)
#   [12]    trait (1 = Blancs)          [13] nombre de droits de roque restants (0..4)
#   [14]    case de prise en passant légale, ou -1
#   [15]    compteur des 50 coups       [16] répétition (1 si la position est déjà apparue)
# Sert à transmettre les positions entre processus (environ 140 octets au lieu de 4,4 Ko).
COMPACT_SIZE = 17
_SHIFTS = np.arange(64, dtype=np.int64)


def encode_position(board: chess.Board):
    """
    Renvoie (clé, encodage compact) d'une position.
    La clé contient tout ce dont dépendent l'entrée du réseau ET les coups légaux
    (pièces, trait, droits de roque exacts, prise en passant légale, compteur des 50 coups,
    répétition) : deux positions de même clé ont le même tenseur et les mêmes coups légaux.
    """
    rep = board.is_repetition(2)
    ep = board.ep_square if (board.ep_square is not None and board.has_legal_en_passant()) else -1
    castling = (board.has_kingside_castling_rights(chess.WHITE) + board.has_queenside_castling_rights(chess.WHITE)
                + board.has_kingside_castling_rights(chess.BLACK) + board.has_queenside_castling_rights(chess.BLACK))
    masks = [board.pieces_mask(pt, color) for color in (chess.WHITE, chess.BLACK) for pt in PIECE_TYPES]
    compact = np.empty(COMPACT_SIZE, dtype=np.int64)
    compact[:12] = np.array(masks, dtype=np.uint64).view(np.int64)
    compact[12] = int(board.turn == chess.WHITE)
    compact[13] = castling
    compact[14] = ep
    compact[15] = board.halfmove_clock
    compact[16] = int(rep)
    key = (board._transposition_key(), board.halfmove_clock, rep)
    return key, compact


def decode_compact(compact: np.ndarray) -> np.ndarray:
    """Encodage(s) compact(s) (N, 17) ou (17,) -> tenseur(s) float32 (N, 17, 8, 8) ou (17, 8, 8)."""
    single = compact.ndim == 1
    c = np.atleast_2d(compact)
    n = c.shape[0]
    out = np.zeros((n, NUM_PLANES, 64), dtype=np.float32)
    out[:, :12] = (c[:, :12, None] >> _SHIFTS) & 1
    out[:, 12] = c[:, 12:13]
    out[:, 13] = c[:, 13:14] * 0.25
    rows = np.flatnonzero(c[:, 14] >= 0)
    out[rows, 14, c[rows, 14]] = 1.0
    out[:, 15] = (np.minimum(c[:, 15], 100) / 100.0)[:, None]
    out[:, 16] = c[:, 16:17]
    out = out.reshape(n, NUM_PLANES, 8, 8)
    return out[0] if single else out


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
    (Construit à partir des bitboards via l'encodage compact.)
    """
    return decode_compact(encode_position(board)[1])


def position_key(board: chess.Board):
    """Clé de cache d'une position (voir encode_position)."""
    return encode_position(board)[0]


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
