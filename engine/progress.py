"""
Indicateur de progression sans dépendance, pour les phases de jeu (self-play, matchs).

    bar = Progress("Self-play it. 3", total=128)
    bar(done, evals)      # appelé souvent par le moteur ; l'affichage est limité dans le temps
    bar.close()

- Dans un terminal : une seule ligne mise à jour sur place (au plus toutes les 0,5 s), effacée à la fin
  pour laisser la place au résumé de la phase.
- Sortie redirigée (`| tee`, fichier) : une ligne normale au plus toutes les 30 s, plus une ligne finale,
  pour que le journal reste lisible (aucun retour chariot).
Comme les parties d'une phase démarrent ensemble, les premières ne finissent qu'après plusieurs
minutes : le nombre d'évaluations du réseau, qui augmente en continu, montre que le calcul avance.
"""
import sys
import time

BAR_WIDTH = 20


def format_duration(seconds: float) -> str:
    """Durée lisible : « 45 s », « 12 min », « 2 h 05 »."""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d}"


class Progress:
    def __init__(self, label: str, total: int, extra=None, stream=None, interval: float = None, unit: str = "parties"):
        """
        - `extra(done)` : texte optionnel ajouté en fin de ligne (ex : avancement du run complet).
        - `unit` : ce que compte `done` (« parties », « Mo », « pas »...).
        - `interval` : délai minimal entre deux affichages (défaut : 0,5 s en terminal, 30 s sinon).
        """
        self.label = label
        self.total = max(1, total)
        self.extra = extra
        self.unit = unit
        self.stream = stream if stream is not None else sys.stdout
        try:
            self.tty = self.stream.isatty()
        except (AttributeError, ValueError):
            self.tty = False
        self.interval = interval if interval is not None else (0.5 if self.tty else 30.0)
        self.start = time.monotonic()
        self.last_draw = self.start
        self.done = 0
        self.evals = 0
        self.closed = False

    def line(self) -> str:
        elapsed = time.monotonic() - self.start
        filled = round(BAR_WIDTH * self.done / self.total)
        parts = [f"{self.label}  [{'█' * filled}{'░' * (BAR_WIDTH - filled)}]  {self.done}/{self.total} {self.unit}",
                 format_duration(elapsed)]
        if self.evals:
            parts.append(f"{self.evals:,} éval. ({self.evals / max(elapsed, 1e-9):,.0f}/s)".replace(",", " "))
        if self.done >= max(1, self.total // 10) and self.done < self.total:
            parts.append(f"reste ~{format_duration(elapsed * (self.total - self.done) / self.done)}")
        if self.extra is not None:
            text = self.extra(self.done)
            if text:
                parts.append(text)
        return " | ".join(parts)

    def _write(self, text: str, final: bool = False):
        try:
            if self.tty:
                self.stream.write("\r" + text + "\x1b[K")
            else:
                self.stream.write(text + "\n")
            self.stream.flush()
        except (OSError, ValueError):
            pass

    def __call__(self, done: int, evals: int = 0):
        if self.closed:
            return
        self.done = min(done, self.total)
        self.evals = evals
        now = time.monotonic()
        if now - self.last_draw >= self.interval:
            self.last_draw = now
            self._write(self.line())

    def close(self):
        """Fin de phase : efface la ligne (terminal) ou écrit une ligne finale (sortie redirigée)."""
        if self.closed:
            return
        self.closed = True
        if self.tty:
            try:
                self.stream.write("\r\x1b[K")
                self.stream.flush()
            except (OSError, ValueError):
                pass
        else:
            self._write(self.line())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
