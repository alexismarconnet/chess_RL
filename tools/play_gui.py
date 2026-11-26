import tkinter as tk
from tools.board_view import BoardView


class ChessGUI(BoardView):
    """Échiquier local humain contre humain (les deux camps se jouent à la souris)."""
    def __init__(self, root: tk.Tk):
        super().__init__(root, title="Chess RL - Humain contre Humain", geometry="600x700")


def main():
    root = tk.Tk()
    ChessGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
