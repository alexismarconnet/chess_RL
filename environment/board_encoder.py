"""
Encodage des positions et des coups (version 2).

Tout est exprimé du point de vue du JOUEUR AU TRAIT : quand les Noirs jouent, l'échiquier est retourné
verticalement (rangée 1 <-> rangée 8) et les couleurs échangées. Le réseau voit donc toujours « mes pièces »
en bas, et un même motif a la même représentation pour les deux camps.

Entrée du réseau : tenseur (NUM_PLANES = 22, 8, 8), indice [plan, rangée relative, colonne] :
  0-5   mes pièces (P N B R Q K)           6-11  pièces adverses (P N B R Q K)
  12    couleur (1 si je joue les Noirs)
  13-16 droits de roque : mon petit, mon grand, petit adverse, grand adverse
  17    case de prise en passant (si la prise est légale)
  18    compteur des 50 coups / 100 (plafonné à 1)
  19    position déjà apparue au moins 1 fois    20  au moins 2 fois
  21    plan de 1 (repère des bords pour les convolutions)

Coups : format « 8x8x73 » d'AlphaZero, relatif au joueur au trait, indice = plan * 64 + case de départ relative :
  plans 0-55  : 8 directions x 7 distances (direction * 7 + distance - 1), promotion en dame comprise
  plans 56-63 : 8 sauts de cavalier
  plans 64-72 : sous-promotions, 3 pièces (cavalier, fou, tour) x 3 directions (prise à gauche, poussée, prise à droite)
"""
import chess
import numpy as np

ENCODING_VERSION = 2

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

# Seules définitions de ces tailles dans le projet : tout le reste doit les importer.
NUM_PLANES = 22
NUM_MOVE_PLANES = 73
NUM_ACTIONS = NUM_MOVE_PLANES * 64   # 4672

# Directions des coups « de dame » (colonne, rangée), dans l'ordre des plans
QUEEN_DIRECTIONS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT_JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
_QUEEN_INDEX = {d: i for i, d in enumerate(QUEEN_DIRECTIONS)}
_KNIGHT_INDEX = {d: i for i, d in enumerate(KNIGHT_JUMPS)}
_UNDERPROMO_INDEX = {p: i for i, p in enumerate(UNDERPROMOTIONS)}

# Encodage compact d'une position (17 entiers int64) : toute l'information de l'entrée du réseau,
# en coordonnées ABSOLUES (le retournement est fait au décodage).
#   [0:12] bitboards (Blancs P N B R Q K, puis Noirs)   [12] trait (1 = Blancs)
#   [13]   droits de roque (bits : 1 petit Blancs, 2 grand Blancs, 4 petit Noirs, 8 grand Noirs)
#   [14]   case de prise en passant légale, ou -1        [15] compteur des 50 coups
#   [16]   répétitions antérieures de la position (0, 1, ou 2 pour « 2 et plus »)
# Sert à transmettre et stocker les positions (environ 140 octets au lieu de 7,7 Ko).
COMPACT_SIZE = 17
_SHIFTS = np.arange(64, dtype=np.int64)


def encode_position(board: chess.Board):
    """
    Renvoie (clé, encodage compact) d'une position.
    La clé contient tout ce dont dépendent l'entrée du réseau ET les coups légaux : deux positions
    de même clé ont le même tenseur et les mêmes coups légaux (cache d'évaluation du MCTS).
    """
    rep = 2 if board.is_repetition(3) else (1 if board.is_repetition(2) else 0)
    ep = board.ep_square if (board.ep_square is not None and board.has_legal_en_passant()) else -1
    castling = (board.has_kingside_castling_rights(chess.WHITE) | board.has_queenside_castling_rights(chess.WHITE) << 1
                | board.has_kingside_castling_rights(chess.BLACK) << 2
                | board.has_queenside_castling_rights(chess.BLACK) << 3)
    masks = [board.pieces_mask(pt, color) for color in (chess.WHITE, chess.BLACK) for pt in PIECE_TYPES]
    compact = np.empty(COMPACT_SIZE, dtype=np.int64)
    compact[:12] = np.array(masks, dtype=np.uint64).view(np.int64)
    compact[12] = int(board.turn == chess.WHITE)
    compact[13] = castling
    compact[14] = ep
    compact[15] = board.halfmove_clock
    compact[16] = rep
    key = (board._transposition_key(), board.halfmove_clock, rep)
    return key, compact


def decode_compact(compact: np.ndarray) -> np.ndarray:
    """Encodage(s) compact(s) (N, 17) ou (17,) -> tenseur(s) float32 (N, 22, 8, 8) ou (22, 8, 8), vus du joueur au trait."""
    single = compact.ndim == 1
    c = np.atleast_2d(compact)
    n = c.shape[0]
    black = c[:, 12] == 0
    bits = ((c[:, :12, None] >> _SHIFTS) & 1).astype(np.float32)        # (n, 12, 64), Blancs puis Noirs
    out = np.zeros((n, NUM_PLANES, 64), dtype=np.float32)
    out[:, 0:12] = bits
    out[black, 0:6] = bits[black, 6:12]
    out[black, 6:12] = bits[black, 0:6]
    out[:, 12] = black[:, None]
    castle = [(c[:, 13] >> i) & 1 for i in range(4)]                    # petit B, grand B, petit N, grand N
    for plane, (white_bit, black_bit) in zip(range(13, 17), ((0, 2), (1, 3), (2, 0), (3, 1))):
        out[:, plane] = np.where(black, castle[black_bit], castle[white_bit])[:, None]
    rows = np.flatnonzero(c[:, 14] >= 0)
    out[rows, 17, c[rows, 14]] = 1.0
    out[:, 18] = (np.minimum(c[:, 15], 100) / 100.0)[:, None]
    out[:, 19] = (c[:, 16] >= 1)[:, None]
    out[:, 20] = (c[:, 16] >= 2)[:, None]
    out[:, 21] = 1.0
    out = out.reshape(n, NUM_PLANES, 8, 8)
    out[black] = out[black][:, :, ::-1, :]                               # Noirs au trait : rangées retournées
    return out[0] if single else out


_CASTLING_ROOKS = (chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)   # bits 0 à 3 de compact[13]


def compact_to_board(compact: np.ndarray) -> chess.Board:
    """
    Position (chess.Board) d'un encodage compact (17,) : pièces, trait, roques, prise en passant, compteur des
    50 coups. L'historique n'est pas reconstruit (le nombre de répétitions compact[16] est perdu) : les coups
    légaux sont exacts, mais encode_position(compact_to_board(c)) a 0 répétition.
    """
    c = np.asarray(compact, dtype=np.int64)
    masks = c[:12].view(np.uint64)
    board = chess.Board(None)
    for i, mask in enumerate(masks.tolist()):
        color = chess.WHITE if i < 6 else chess.BLACK
        piece = chess.Piece(PIECE_TYPES[i % 6], color)
        for sq in chess.scan_forward(mask):
            board.set_piece_at(sq, piece)
    board.turn = bool(c[12])
    board.castling_rights = sum(rook for bit, rook in enumerate(_CASTLING_ROOKS) if (int(c[13]) >> bit) & 1)
    board.ep_square = int(c[14]) if c[14] >= 0 else None
    board.halfmove_clock = int(c[15])
    return board


def mirror_compact(compact: np.ndarray) -> np.ndarray:
    """
    Encodage(s) compact(s) (N, 17) ou (17,) de la position miroir : couleurs échangées et rangées retournées
    (même position vue de l'autre camp). decode_compact du miroir = decode_compact de l'original, sauf le plan
    couleur (12).
    """
    c = np.array(compact, dtype=np.int64, copy=True)
    single = c.ndim == 1
    c = np.atleast_2d(c)
    flipped = np.ascontiguousarray(c[:, :12]).view(np.uint64).byteswap().view(np.int64)   # rangée r -> 7 - r
    out = c.copy()
    out[:, 0:6], out[:, 6:12] = flipped[:, 6:12], flipped[:, 0:6]
    out[:, 12] = 1 - c[:, 12]
    out[:, 13] = ((c[:, 13] & 3) << 2) | ((c[:, 13] >> 2) & 3)
    out[:, 14] = np.where(c[:, 14] >= 0, c[:, 14] ^ 56, -1)
    return out[0] if single else out


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """Tenseur (22, 8, 8) float32 de la position, vu du joueur au trait (voir le docstring du module)."""
    return decode_compact(encode_position(board)[1])


def position_key(board: chess.Board):
    """Clé de cache d'une position (voir encode_position)."""
    return encode_position(board)[0]


def _move_plane(from_sq: int, to_sq: int, promotion) -> int:
    """Plan (0..72) d'un coup en coordonnées relatives au joueur, ou -1 si aucun coup ne peut aller de from_sq à to_sq."""
    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
    if promotion is not None and promotion != chess.QUEEN:
        if promotion not in _UNDERPROMO_INDEX or dr != 1 or abs(df) > 1:
            return -1
        return 64 + _UNDERPROMO_INDEX[promotion] * 3 + (df + 1)
    if (df, dr) in _KNIGHT_INDEX:
        return 56 + _KNIGHT_INDEX[(df, dr)]
    dist = max(abs(df), abs(dr))
    if dist == 0 or (df != 0 and dr != 0 and abs(df) != abs(dr)):
        return -1
    direction = ((df > 0) - (df < 0), (dr > 0) - (dr < 0))
    return _QUEEN_INDEX[direction] * 7 + dist - 1


# Table précalculée (case de départ relative * 64 + case d'arrivée relative) -> indice d'action, -1 si impossible :
# move_to_action est appelé pour chaque coup légal de chaque nœud développé du MCTS.
_ACTION_TABLE = [(-1 if (pl := _move_plane(f, t, None)) < 0 else pl * 64 + f) for f in range(64) for t in range(64)]


def move_to_action(move: chess.Move, turn: bool) -> int:
    """
    Indice d'action (0..4671) du coup `move` joué par `turn` (chess.WHITE / chess.BLACK).
    Les cases sont d'abord ramenées au point de vue du joueur (miroir vertical pour les Noirs).
    """
    from_sq, to_sq = move.from_square, move.to_square
    if turn == chess.BLACK:
        from_sq ^= 56
        to_sq ^= 56
    promotion = move.promotion
    if promotion is not None and promotion != chess.QUEEN:
        plane = _move_plane(from_sq, to_sq, promotion)
        if plane < 0:
            raise ValueError(f"Sous-promotion inattendue : {move}")
        return plane * 64 + from_sq
    action = _ACTION_TABLE[from_sq * 64 + to_sq]
    if action < 0:
        raise ValueError(f"Coup impossible à encoder : {move}")
    return action


def legal_action_map(board: chess.Board) -> dict:
    """{indice d'action: chess.Move} des coups légaux de la position (point de vue du joueur au trait)."""
    return {move_to_action(m, board.turn): m for m in board.legal_moves}


def action_to_move(action: int, board: chess.Board):
    """Coup légal correspondant à `action` dans `board`, ou None (aucun repli silencieux)."""
    return legal_action_map(board).get(int(action))


def get_legal_action_mask(board: chess.Board) -> np.ndarray:
    """Masque float32 de taille NUM_ACTIONS : 1.0 pour les coups légaux."""
    mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
    for act in legal_action_map(board):
        mask[act] = 1.0
    return mask
