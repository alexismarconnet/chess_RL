"""
Évaluation par le réseau des demandes du moteur (côté processus principal, utilise torch).
Les positions arrivent sous forme compacte (environment.board_encoder.encode_position) et sont
décodées directement sur le GPU ; on ne renvoie que les logits des coups légaux.
"""
import numpy as np
import torch
from environment.board_encoder import NUM_PLANES
from engine.packing import pack_items, unpack_results

_SHIFTS_CACHE = {}


def decode_compact_torch(compact, device) -> torch.Tensor:
    """
    (N, 17) int64 (numpy ou tenseur) -> tenseur float32 (N, NUM_PLANES, 8, 8) sur `device`,
    identique à environment.board_encoder.decode_compact. Aucune synchronisation GPU.
    """
    device = torch.device(device)
    c = torch.as_tensor(compact).to(device, non_blocking=True)
    n = c.shape[0]
    shifts = _SHIFTS_CACHE.get(device)
    if shifts is None:
        shifts = _SHIFTS_CACHE[device] = torch.arange(64, dtype=torch.int64, device=device)
    black = (c[:, 12] == 0)
    bits = ((c[:, :12, None] >> shifts) & 1).float()                       # (n, 12, 64), Blancs puis Noirs
    swapped = torch.cat([bits[:, 6:12], bits[:, 0:6]], dim=1)
    out = torch.empty((n, NUM_PLANES, 64), dtype=torch.float32, device=device)
    out[:, 0:12] = torch.where(black[:, None, None], swapped, bits)
    out[:, 12] = black.float()[:, None]
    castle = [((c[:, 13] >> i) & 1) for i in range(4)]                     # petit B, grand B, petit N, grand N
    for plane, (white_bit, black_bit) in zip(range(13, 17), ((0, 2), (1, 3), (2, 0), (3, 1))):
        out[:, plane] = torch.where(black, castle[black_bit], castle[white_bit]).float()[:, None]
    out[:, 17] = (shifts[None, :] == c[:, 14:15]).float()                 # ep = -1 : aucune case
    out[:, 18] = (torch.clamp(c[:, 15], max=100).double() / 100.0).float()[:, None]
    out[:, 19] = (c[:, 16:17] >= 1).float()
    out[:, 20] = (c[:, 16:17] >= 2).float()
    out[:, 21] = 1.0
    out = out.view(n, NUM_PLANES, 8, 8)
    # Noirs au trait : rangées retournées (identique à environment.board_encoder.decode_compact)
    return torch.where(black[:, None, None, None], out.flip(2), out)


class FastInference:
    """
    Inférence rapide (mode fp16) d'un ChessNet figé :
    - BatchNorm fusionnées dans les convolutions (moitié moins d'opérations) ;
    - poids en fp16 ;
    - sur GPU, réseau capturé en CUDA Graphs par taille de lot (lot complété jusqu'à 32, 64, 128... 2048),
      ce qui remplace ~60 lancements d'opérations par un seul (gros gain sous WSL2).
    Les valeurs diffèrent du réseau fp32 d'origine au niveau de l'arrondi fp16 uniquement.
    """
    BUCKETS = (32, 64, 128, 256, 512, 1024, 2048)

    def __init__(self, net, device):
        net = getattr(net, "_orig_mod", net)
        self.device = torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        def fold(conv, bn):
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = conv.weight * scale[:, None, None, None]
            b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
            b = (b - bn.running_mean) * scale + bn.bias
            return w.detach().to(self.device, dtype), b.detach().to(self.device, dtype)

        with torch.no_grad():
            self.conv_in = fold(net.conv_in, net.bn_in)
            self.blocks = [(fold(blk.conv1, blk.bn1), fold(blk.conv2, blk.bn2)) for blk in net.res_blocks]
            self.policy_conv1 = fold(net.policy_conv1, net.policy_bn1)
            self.value_conv = fold(net.value_conv, net.value_bn)
            lin = lambda m: (m.weight.detach().to(self.device, dtype), m.bias.detach().to(self.device, dtype))  # noqa
            self.policy_conv2 = lin(net.policy_conv2)
            self.value_fc1 = lin(net.value_fc1)
            self.value_fc2 = lin(net.value_fc2)
        self.dtype = dtype
        self.graphs = {}

    def _forward(self, x):
        F = torch.nn.functional
        out = F.relu(F.conv2d(x, *self.conv_in, padding=1))
        for (w1, b1), (w2, b2) in self.blocks:
            y = F.relu(F.conv2d(out, w1, b1, padding=1))
            out = F.relu(F.conv2d(y, w2, b2, padding=1) + out)
        p = F.relu(F.conv2d(out, *self.policy_conv1, padding=1))
        logits = F.conv2d(p, *self.policy_conv2).flatten(1)
        v = F.relu(F.conv2d(out, *self.value_conv)).flatten(1)
        v = F.relu(F.linear(v, *self.value_fc1))
        return logits, torch.tanh(F.linear(v, *self.value_fc2))

    def _graph(self, size):
        g = self.graphs.get(size)
        if g is None:
            static_in = torch.zeros((size, NUM_PLANES, 8, 8), dtype=self.dtype, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self._forward(static_in)
            g = self.graphs[size] = (graph, static_in, static_out)
        return g

    @torch.no_grad()
    def __call__(self, states):
        n = states.shape[0]
        if self.device.type != "cuda" or n > self.BUCKETS[-1]:
            return self._forward(states.to(self.dtype))
        size = next(b for b in self.BUCKETS if b >= n)
        graph, static_in, (static_logits, static_values) = self._graph(size)
        static_in[:n].copy_(states)
        graph.replay()
        # Les sorties statiques sont réécrites au prochain replay : on renvoie des copies
        return static_logits[:n].clone(), static_values[:n].clone()


@torch.no_grad()
def launch_packed(model, device, compacts: np.ndarray, actions: np.ndarray, lengths: np.ndarray,
                  fp16: bool = False):
    """
    Lance (sans attendre la fin du calcul GPU) l'évaluation d'un lot empaqueté :
    compacts (M, 17), actions = indices légaux concaténés, lengths (M,).
    `model` : un module torch, ou un FastInference. Renvoie un « ticket » pour finish_packed.
    """
    device = torch.device(device)
    pin = device.type == "cuda"
    rows_np = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
    host = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64)) for x in (compacts, rows_np, actions)]
    if pin:
        host = [h.pin_memory() for h in host]
    c, rows, cols = (h.to(device, non_blocking=pin) for h in host)
    states = decode_compact_torch(c, device)
    if isinstance(model, FastInference):
        logits, values = model(states)
    elif fp16 and device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            logits, values = model(states)
    else:
        logits, values = model(states)
    legal = logits[rows, cols].float()
    values = values.float().view(-1)
    event = None
    if device.type == "cuda":
        event = torch.cuda.Event()
        event.record()
    return legal, values, event


def ticket_ready(ticket) -> bool:
    """Le calcul GPU lancé par launch_packed est-il terminé ?"""
    event = ticket[2]
    return event is None or event.query()


def finish_packed(ticket):
    """Attend la fin du calcul et renvoie (logits légaux concaténés float32, valeurs float32)."""
    legal, values, _ = ticket
    return legal.cpu().numpy(), values.cpu().numpy()


def evaluate_packed(model, device, compacts, actions, lengths, fp16: bool = False):
    """Évaluation complète (lancement + attente) d'un lot empaqueté."""
    return finish_packed(launch_packed(model, device, compacts, actions, lengths, fp16=fp16))


@torch.no_grad()
def evaluate_items(model, device, items, fp16: bool = False):
    """
    items : [(clé, encodage compact, indices des coups légaux)]
    Renvoie [(logits float32 des coups légaux, valeur float)] dans le même ordre, en un seul appel réseau.
    """
    if not items:
        return []
    compacts, actions, lengths = pack_items(items)
    legal, values = evaluate_packed(model, device, compacts, actions, lengths, fp16=fp16)
    return unpack_results(legal, values, lengths)

