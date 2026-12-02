import os
import tkinter as tk
from tkinter import messagebox
import chess
from PIL import Image, ImageTk
from environment import ChessEnvironment, get_outcome

ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "pieces")

PIECE_FILES = {
    'P': 'w_pawn.png', 'N': 'w_knight.png', 'B': 'w_bishop.png', 'R': 'w_rook.png', 'Q': 'w_queen.png', 'K': 'w_king.png',
    'p': 'b_pawn.png', 'n': 'b_knight.png', 'b': 'b_bishop.png', 'r': 'b_rook.png', 'q': 'b_queen.png', 'k': 'b_king.png'
}

PROMOTION_CHOICES = [
    ("Dame", chess.QUEEN), ("Tour", chess.ROOK), ("Fou", chess.BISHOP), ("Cavalier", chess.KNIGHT),
]


class BoardView:
    """
    Échiquier Tkinter commun aux interfaces (dessin, sélection à la souris, choix de promotion).
    Les sous-classes peuvent surcharger :
    - `can_human_play()` : le clic est-il autorisé maintenant ?
    - `on_move_played(done, info)` : appelé après chaque coup joué (humain ou IA).
    - `status_text()` : texte du bandeau supérieur.
    """
    LIGHT = "#f0d9b5"
    DARK = "#b58863"
    SELECTED = "#7b9c3f"
    DOT = "#4a6b22"
    BG = "#2c3e50"

    def __init__(self, root: tk.Tk, title: str, geometry: str = "600x700"):
        self.root = root
        self.root.title(title)
        self.root.geometry(geometry)
        self.root.minsize(420, 480)

        self.env = ChessEnvironment()
        self.env.reset()

        self.selected_sq = None
        self.legal_destinations = []
        self._promotion_open = False
        self.raw_images = {}
        self.loaded_photos = {}
        self._load_piece_images()
        self._create_widgets()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _load_piece_images(self):
        for symbol, filename in PIECE_FILES.items():
            path = os.path.join(ASSETS_DIR, filename)
            if os.path.exists(path):
                try:
                    self.raw_images[symbol] = Image.open(path).convert("RGBA")
                except Exception as e:
                    print(f"Erreur chargement image {filename}: {e}")

    def _create_widgets(self):
        self.root.config(bg="#f8f9fa")
        self.info_label = tk.Label(self.root, text="", font=("Segoe UI", 16, "bold"), fg="#2c3e50", bg="#f8f9fa")
        self.info_label.pack(side=tk.TOP, fill=tk.X, pady=10)

        footer = tk.Frame(self.root, bg="#f8f9fa")
        footer.pack(side=tk.BOTTOM, fill=tk.X, pady=10)
        tk.Button(
            footer, text="Nouvelle Partie", font=("Segoe UI", 12, "bold"),
            bg="#3498db", fg="white", relief=tk.FLAT, padx=15, pady=8,
            command=self.reset_game,
        ).pack()

        frame = tk.Frame(self.root, bg=self.BG)
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        self.canvas = tk.Canvas(frame, bg=self.BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw_board())
        self.canvas.bind("<Button-1>", self._on_canvas_click)

    # ------------------------------------------------------------------
    # Points d'extension
    # ------------------------------------------------------------------
    def can_human_play(self) -> bool:
        return not self.env.is_game_over()

    def on_move_played(self, done: bool, info: dict):
        if done:
            messagebox.showinfo("Fin de partie", f"Résultat : {info.get('result', 'terminée')}")

    def status_text(self) -> str:
        board = self.env.board
        outcome = get_outcome(board)
        if outcome is not None:
            # board.result() renverrait "*" pour une triple répétition ou la règle des 50 coups,
            # que get_outcome (règles du projet) considère comme des nulles effectives.
            return f"Partie terminée : {outcome.result()}"
        text = "Tour : Blancs (♔)" if board.turn == chess.WHITE else "Tour : Noirs (♚)"
        if board.is_check():
            text += " — ÉCHEC !"
        return text

    # ------------------------------------------------------------------
    # Dessin
    # ------------------------------------------------------------------
    def _geometry(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        cell = max(40, min(w, h) // 8)
        return cell, (w - cell * 8) // 2, (h - cell * 8) // 2

    def draw_board(self):
        self.canvas.delete("all")
        cell, start_x, start_y = self._geometry()
        board = self.env.board
        self.loaded_photos.clear()

        for r in range(8):
            for c in range(8):
                sq = chess.square(c, 7 - r)
                x1, y1 = start_x + c * cell, start_y + r * cell
                x2, y2 = x1 + cell, y1 + cell

                color = self.LIGHT if (r + c) % 2 == 0 else self.DARK
                if sq == self.selected_sq:
                    color = self.SELECTED
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")

                piece = board.piece_at(sq)
                if piece:
                    self._draw_piece(piece, x1, y1, x2, y2, cell)
                if sq in self.legal_destinations:
                    dot = cell // 6
                    cx, cy = x1 + cell // 2, y1 + cell // 2
                    self.canvas.create_oval(cx - dot, cy - dot, cx + dot, cy + dot, fill=self.DOT, outline="")

        self.info_label.config(text=self.status_text())

    def _draw_piece(self, piece, x1, y1, x2, y2, cell):
        symbol = piece.symbol()
        cx, cy = x1 + cell // 2, y1 + cell // 2
        if symbol in self.raw_images:
            size = int(cell * 0.82)
            photo = ImageTk.PhotoImage(self.raw_images[symbol].resize((size, size), Image.Resampling.LANCZOS))
            self.loaded_photos[(x1, y1)] = photo  # référence conservée (garbage collector)
            self.canvas.create_image(cx, cy, image=photo, anchor=tk.CENTER)
            return
        # Repli : badge avec la lettre de la pièce
        pad = int(cell * 0.15)
        is_w = piece.color == chess.WHITE
        self.canvas.create_oval(x1 + pad + 2, y1 + pad + 2, x2 - pad + 2, y2 - pad + 2, fill="#000000", outline="")
        self.canvas.create_oval(x1 + pad, y1 + pad, x2 - pad, y2 - pad,
                                fill="#ffffff" if is_w else "#2f3640", outline="#dcdde1" if is_w else "#718093", width=2)
        self.canvas.create_text(cx, cy, text=symbol, font=("Segoe UI", int(cell * 0.38), "bold"),
                                fill="#2f3640" if is_w else "#f5f6fa")

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def _on_canvas_click(self, event):
        if self._promotion_open or not self.can_human_play():
            return
        cell, start_x, start_y = self._geometry()
        if not (start_x <= event.x < start_x + cell * 8 and start_y <= event.y < start_y + cell * 8):
            return
        clicked_sq = chess.square((event.x - start_x) // cell, 7 - (event.y - start_y) // cell)
        board = self.env.board

        if self.selected_sq is not None:
            candidates = [m for m in board.legal_moves
                          if m.from_square == self.selected_sq and m.to_square == clicked_sq]
            self.selected_sq, self.legal_destinations = None, []
            if candidates:
                move = candidates[0]
                if len(candidates) > 1:  # promotion : demander la pièce
                    piece_type = self.ask_promotion()
                    move = next((m for m in candidates if m.promotion == piece_type), None)
                    if move is None:
                        self.draw_board()
                        return
                self.play_move(move)
                return

        piece = board.piece_at(clicked_sq)
        if piece and piece.color == board.turn:
            self.selected_sq = clicked_sq
            self.legal_destinations = [m.to_square for m in board.legal_moves if m.from_square == clicked_sq]
        self.draw_board()

    def ask_promotion(self):
        """Boîte modale de choix de la pièce de promotion. Renvoie un type de pièce ou None."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Promotion")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        choice = {"piece": None}

        tk.Label(dialog, text="Promouvoir en :", font=("Segoe UI", 12)).pack(padx=20, pady=(12, 6))
        for label, piece_type in PROMOTION_CHOICES:
            def pick(pt=piece_type):
                choice["piece"] = pt
                dialog.destroy()
            tk.Button(dialog, text=label, width=14, command=pick).pack(padx=20, pady=2)
        tk.Frame(dialog, height=10).pack()

        # La fenêtre doit être affichée avant de la rendre modale : sinon grab_set lève
        # "grab failed: window not viewable" (fréquent sous WSLg, où l'affichage est asynchrone).
        # On réessaie sans bloquer (wait_visibility pourrait attendre indéfiniment) ; en attendant,
        # _promotion_open empêche les clics sur l'échiquier.
        def try_grab(attempts_left=20):
            if not dialog.winfo_exists():
                return
            try:
                dialog.grab_set()
                dialog.focus_set()
            except tk.TclError:
                if attempts_left > 0:
                    dialog.after(50, try_grab, attempts_left - 1)

        self._promotion_open = True
        try_grab()
        self.root.wait_window(dialog)
        self._promotion_open = False
        return choice["piece"]

    def play_move(self, move: chess.Move):
        _, _, done, info = self.env.step(move)
        self.draw_board()
        self.on_move_played(done, info)

    def reset_game(self):
        self.env.reset()
        self.selected_sq = None
        self.legal_destinations = []
        self.draw_board()
