"""Neural recommenders (SPEC U-17 .. U-21): a two-tower model and SASRec.

**Two-tower** (Covington et al. 2016; Yi et al. 2019). Two small networks map a user and
an item to 64 numbers each; the score is their cosine. The item tower reads the item id
and the item file's columns (as the content vector of U-12), so an item with no events
still gets a real vector. The user tower reads the user id, the user file's columns and
the average of the user's history items, so a new user or an anonymous list of items is
scored too (the id is dropped at random in training so the other inputs carry weight).
Training: for each liked (user, item) pair, the item must beat every other item in the
batch (in-batch sampled softmax), with the log-popularity correction so popular items are
not over-punished for appearing as negatives often.

**SASRec** (Kang & McAuley 2018) with the loss of gSASRec (Petrov & Macdonald 2023). A
causal transformer reads a user's items in time order and, at every position, predicts the
next item. The original SASRec trained with one random negative and binary cross-entropy,
which makes it over-confident about popular items; gSASRec showed that a softmax over all
items, or many negatives with a calibrated loss (gBCE), fixes that. Here the loss is a full
softmax over the catalogue when it has up to 50,000 items, else gBCE with 256 negatives.
Recommending = the prediction after the last item of the history.

Both run on PyTorch, on a GPU when the Ray task has one (H-2), and are saved as NumPy
weights plus a CPU copy of the network, so they score on any machine.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from .models import RecModel, torch_device


CPU_MINUTES, GPU_MINUTES = 10.0, 60.0


def _deadline(max_minutes, dev: str) -> float:
    """U-20: training stops after the epoch that passes the budget (default 10 minutes on
    a CPU, 60 on a GPU); max_minutes=0 means no limit."""
    m = (CPU_MINUTES if dev == "cpu" else GPU_MINUTES) if max_minutes is None else float(max_minutes)
    return float("inf") if m <= 0 else time.perf_counter() + 60.0 * m


@dataclass
class SideInfo:
    """Feature columns aligned to item and user codes (zero rows = not described)."""
    items: Optional[np.ndarray] = None   # n_items x d, float32
    users: Optional[np.ndarray] = None   # n_users x d, float32


def _sparse_rows(H: sp.csr_matrix, rows: np.ndarray, device):
    """Rows of a CSR matrix as a torch sparse COO tensor."""
    import torch

    import warnings

    sub = H[rows].tocoo()
    idx = torch.as_tensor(np.vstack([sub.row, sub.col]), dtype=torch.long)
    with warnings.catch_warnings():  # "sparse tensor support is in beta"
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_coo_tensor(idx, torch.as_tensor(sub.data, dtype=torch.float32),
                                       (len(rows), H.shape[1])).to(device)


class TwoTower(RecModel):
    name = "two_tower"
    uses_side = True
    defaults = {"dim": 64, "epochs": 3, "batch_size": 1024, "lr": 0.003, "temperature": 0.05,
                "id_dropout": 0.5, "weight_decay": 1e-6, "max_minutes": None}

    def _build(self, n_users, n_items, d_item, d_user, torch):
        nn = torch.nn
        d = int(self.params["dim"])

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.item_id = nn.Embedding(n_items, d)
                self.hist_id = nn.Embedding(n_items, d)
                self.user_id = nn.Embedding(n_users, d)
                self.item_feat = nn.Linear(d_item, d) if d_item else None
                self.hist_feat = nn.Linear(d_item, d) if d_item else None
                self.user_feat = nn.Linear(d_user, d) if d_user else None
                self.item_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
                self.user_mlp = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                for e in (self.item_id, self.hist_id, self.user_id):
                    nn.init.normal_(e.weight, std=0.05)

            def items(self, idx, feats, id_mask):
                v = self.item_id(idx) * id_mask[:, None]
                if self.item_feat is not None:
                    v = v + self.item_feat(feats)
                v = v + self.item_mlp(v)
                return nn.functional.normalize(v, dim=-1)

            def users(self, uid_vec, ufeat, hist_id_mean, hist_feat_mean):
                h = hist_id_mean
                if self.hist_feat is not None and hist_feat_mean is not None:
                    h = h + self.hist_feat(hist_feat_mean)
                f = self.user_feat(ufeat) if (self.user_feat is not None and ufeat is not None) \
                    else torch.zeros_like(h)
                return nn.functional.normalize(self.user_mlp(torch.cat([uid_vec, f, h], dim=-1)), dim=-1)

        return Net()

    def _fit(self, X, times, device, seed) -> None:
        import torch

        dev = torch_device(device)
        self.device_used = "gpu" if dev == "cuda" else "cpu"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        side = self._side or SideInfo()
        n_users, n_items = X.shape
        IF = side.items.astype(np.float32) if side.items is not None else None
        UF = side.users.astype(np.float32) if side.users is not None else None
        net = self._build(n_users, n_items, 0 if IF is None else IF.shape[1], 0 if UF is None else UF.shape[1],
                          torch).to(dev)
        self.UF = UF
        self.handles_cold_items = IF is not None
        opt = torch.optim.AdamW(net.parameters(), lr=float(self.params["lr"]),
                                weight_decay=float(self.params["weight_decay"]))
        IF_t = torch.as_tensor(IF, device=dev) if IF is not None else None
        UF_t = torch.as_tensor(UF, device=dev) if UF is not None else None
        Xb = (X > 0).astype(np.float32).tocsr()
        coo = Xb.tocoo()
        pu, pi = coo.row.astype(np.int64), coo.col.astype(np.int64)
        counts = np.asarray(Xb.sum(axis=1)).ravel()
        self.has_user = counts > 0
        pop = np.asarray(Xb.sum(axis=0)).ravel() + 1.0
        logq = torch.as_tensor(np.log(pop / pop.sum()), dtype=torch.float32, device=dev)
        has = torch.as_tensor(pop > 1.0, dtype=torch.float32, device=dev)
        tau = float(self.params["temperature"])
        bs = int(self.params["batch_size"])
        drop = float(self.params["id_dropout"])
        deadline = _deadline(self.params["max_minutes"], dev)
        self.epochs_run = 0
        for _ in range(int(self.params["epochs"])):
            if time.perf_counter() > deadline:
                break
            self.epochs_run += 1
            order = rng.permutation(len(pu))
            for s in range(0, len(order), bs):
                b = order[s:s + bs]
                u = torch.as_tensor(pu[b], device=dev)
                i = torch.as_tensor(pi[b], device=dev)
                Hs = _sparse_rows(Xb, pu[b], dev)
                hist_sum = torch.sparse.mm(Hs, net.hist_id.weight) - net.hist_id(i)  # leave the target out
                n = torch.as_tensor(np.maximum(counts[pu[b]] - 1, 1), dtype=torch.float32, device=dev)[:, None]
                hf = None
                if IF_t is not None:
                    hf = (torch.sparse.mm(Hs, IF_t) - IF_t[i]) / n
                # id and user-file features are dropped together, so the history alone
                # (a new user, an anonymous list of items) also learns to carry the score
                keep = (torch.rand(len(b), device=dev) > drop).float()[:, None]
                uv = net.users(net.user_id(u) * keep, UF_t[u] * keep if UF_t is not None else None,
                               hist_sum / n, hf)
                iv = net.items(i, IF_t[i] if IF_t is not None else None, torch.ones(len(b), device=dev))
                logits = uv @ iv.T / tau - logq[i][None, :]
                # the same item can appear twice in a batch: do not count it as its own negative
                same = (i[:, None] == i[None, :]) & ~torch.eye(len(b), dtype=torch.bool, device=dev)
                logits = logits.masked_fill(same, -1e9)
                loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(b), device=dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
            hook = getattr(self, "_on_epoch", None)  # benchmarks: score after each epoch
            if hook is not None:
                self._finish(net, n_items, IF, has, torch)
                hook(self)
                net.to(dev).train()
        self._finish(net, n_items, IF, has, torch)

    def _finish(self, net, n_items, IF, has, torch) -> None:
        net = net.cpu().eval()
        with torch.no_grad():
            mask = has.cpu()  # items with no training events have untrained ids: features only
            self.V = net.items(torch.arange(n_items), torch.as_tensor(IF) if IF is not None else None, mask).numpy()
            self.hist_id = net.hist_id.weight.numpy().copy()
            self.user_id = net.user_id.weight.numpy().copy()
        self.net = net
        self.IF = IF

    def user_vectors(self, H: sp.csr_matrix, users: Optional[np.ndarray]) -> np.ndarray:
        import torch

        users = np.full(H.shape[0], -1) if users is None else np.asarray(users)
        Hb = (H > 0).astype(np.float32).tocsr()
        n = np.maximum(np.asarray(Hb.sum(axis=1)).ravel(), 1)[:, None].astype(np.float32)
        with torch.no_grad():
            hist = torch.as_tensor(np.asarray(Hb @ self.hist_id) / n)
            hf = torch.as_tensor(np.asarray(Hb @ self.IF) / n) if self.IF is not None else None
            known = users >= 0
            if self.recent < 1:  # users without recent events have no trained vector
                known &= self.has_user[users]
            uid = np.zeros((H.shape[0], self.hist_id.shape[1]), np.float32)
            uid[known] = self.user_id[users[known]]
            uf = None
            if self.UF is not None:
                uf = np.zeros((H.shape[0], self.UF.shape[1]), np.float32)
                uf[known] = self.UF[users[known]]
                uf = torch.as_tensor(uf)
            return self.net.users(torch.as_tensor(uid), uf, hist, hf).numpy()

    def score(self, H, users=None, **_) -> np.ndarray:
        return self.user_vectors(H, users) @ self.V.T

    def item_vectors(self):
        return self.V


def _blocks(kind: str, d: int, heads: int, n: int, dropout: float, max_len: int, torch):
    """Transformer blocks over a (batch, length, d) sequence with a causal mask.

    - classic: the pre-norm encoder layer of SASRec (attention + GELU feed-forward).
    - ligr (eSASRec, U-28): pre-norm attention and SwiGLU feed-forward, each added back
      through a learned sigmoid gate: h = h + F(norm(h)) * sigmoid(h W).
    - hstu (Zhai et al. 2024, U-29): pointwise attention, silu(QK' + relative position
      bias) / n instead of a softmax, and the output gated by a fourth projection U.
    """
    nn = torch.nn
    F = torch.nn.functional

    class Classic(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, n, enable_nested_tensor=False)

        def forward(self, x, causal):
            return self.enc(x, mask=causal)

    class LiGR(nn.Module):
        def __init__(self):
            super().__init__()
            hid = int(8 * d / 3)
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
            self.g1, self.g2 = nn.Linear(d, d), nn.Linear(d, d)
            self.up, self.down = nn.Linear(d, 2 * hid), nn.Linear(hid, d)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, causal):
            h = self.n1(x)
            a = self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
            x = x + self.drop(a) * torch.sigmoid(self.g1(x))
            u, v = self.up(self.n2(x)).chunk(2, dim=-1)
            return x + self.drop(self.down(F.silu(u) * v)) * torch.sigmoid(self.g2(x))

    class HSTU(nn.Module):
        def __init__(self):
            super().__init__()
            self.heads = heads
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(d, d)
            self.rab = nn.Parameter(torch.zeros(heads, max_len))  # bias per relative distance
            self.drop = nn.Dropout(dropout)

        def forward(self, x, causal):
            B, L, _ = x.shape
            u, v, q, k = F.silu(self.f1(self.n1(x))).chunk(4, dim=-1)
            sh = lambda t: t.view(B, L, self.heads, d // self.heads).transpose(1, 2)  # noqa: E731
            q, k, v = sh(q), sh(k), sh(v)
            dist = (torch.arange(L, device=x.device)[:, None] - torch.arange(L, device=x.device)[None, :])
            bias = self.rab[:, dist.clamp(0, self.rab.shape[1] - 1)]
            w = F.silu(q @ k.transpose(-1, -2) / math.sqrt(d // self.heads) + bias[None]) / L
            w = w.masked_fill(causal[None, None], 0.0)
            y = (self.drop(w) @ v).transpose(1, 2).reshape(B, L, d)
            return x + self.drop(self.f2(self.n2(y) * u))

    block = {"classic": None, "ligr": LiGR, "hstu": HSTU}[kind]
    if block is None:
        return Classic()

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([block() for _ in range(n)])

        def forward(self, x, causal):
            for layer in self.layers:
                x = layer(x, causal)
            return x

    return Stack()


class SASRec(RecModel):
    name = "sasrec"
    uses_order = True
    defaults = {"dim": 64, "blocks": 2, "heads": 2, "max_len": 200, "dropout": 0.2, "epochs": 200,
                "batch_size": 128, "lr": 0.001, "layers": "ligr", "loss": "auto", "negatives": 256,
                "inbatch_share": 0.5, "gbce_t": 0.75, "full_softmax_max_items": 50_000, "max_minutes": None}
    LOSSES = ("auto", "softmax", "mixed", "sampled", "gbce")
    LAYERS = ("ligr", "classic", "hstu")
    LARGE_CATALOGUE_LOSS = "mixed"

    def _build(self, n_items, torch):
        nn = torch.nn
        d, L = int(self.params["dim"]), int(self.params["max_len"])
        p = self.params
        if p["layers"] not in self.LAYERS:
            raise ValueError(f"{self.name} layers must be one of {self.LAYERS}")

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.item = nn.Embedding(n_items + 1, d, padding_idx=0)  # 0 = padding
                self.pos = nn.Embedding(L, d)
                self.enc = _blocks(p["layers"], d, int(p["heads"]), int(p["blocks"]), float(p["dropout"]), L, torch)
                self.norm = nn.LayerNorm(d)
                self.drop = nn.Dropout(float(p["dropout"]))
                nn.init.normal_(self.item.weight, std=0.05)

            def forward(self, seq):
                n = seq.shape[1]
                # positions count back from the latest item, so padding never shifts them
                x = (self.item(seq) * math.sqrt(d) + self.pos.weight[-n:][None]) * (seq > 0)[..., None]
                causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=seq.device), 1)
                # causal mask only (as in SASRec): left padding is zeros, and a key-padding
                # mask would leave all-padding rows with nothing to attend to (NaN)
                h = self.enc(self.drop(x), causal)
                return self.norm(h)

        return Net()

    @staticmethod
    def sequences_from(X: sp.csr_matrix, times: Optional[sp.csr_matrix]) -> list[np.ndarray]:
        """Each user's liked items in time order (item code + 1; 0 is padding)."""
        X = X.tocsr()
        X.sort_indices()
        T = None
        if times is not None:
            T = times.tocsr()
            T.sort_indices()
        seqs = []
        for u in range(X.shape[0]):
            a, b = X.indptr[u], X.indptr[u + 1]
            items = X.indices[a:b]
            if T is not None and len(items):
                ta, tb = T.indptr[u], T.indptr[u + 1]
                if tb - ta == len(items) and np.array_equal(T.indices[ta:tb], items):
                    t = T.data[ta:tb]
                else:
                    t = np.asarray(T[u, items].todense()).ravel()
                items = items[np.argsort(t, kind="stable")]
            seqs.append(items.astype(np.int64) + 1)
        return seqs

    def _pad(self, seqs, L):
        L = max(1, min(L, max((len(s) for s in seqs), default=1)))  # no wider than the batch needs
        out = np.zeros((len(seqs), L), dtype=np.int64)
        for r, s in enumerate(seqs):
            s = s[-L:]
            if len(s):
                out[r, -len(s):] = s
        return out

    def _fit(self, X, times, device, seed) -> None:
        import torch

        if self.params["loss"] not in self.LOSSES:
            raise ValueError(f"{self.name} loss must be one of {self.LOSSES}")
        dev = torch_device(device)
        self.device_used = "gpu" if dev == "cuda" else "cpu"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        n_items = X.shape[1]
        L = int(self.params["max_len"])
        self.seqs = self.sequences_from(X, times)
        loss = self.params["loss"]
        if loss == "auto":
            loss = "softmax" if n_items <= int(self.params["full_softmax_max_items"]) else self.LARGE_CATALOGUE_LOSS
        self.loss_used = loss
        train = [s for s in self.seqs if len(s) >= 2]
        net = self._build(n_items, torch).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=float(self.params["lr"]))
        k = int(self.params["negatives"])
        alpha = k / max(n_items - 1, 1)
        t = float(self.params["gbce_t"])
        beta = alpha * (t * (1 - 1 / alpha) + 1 / alpha)  # gSASRec calibration
        bs = int(self.params["batch_size"])
        deadline = _deadline(self.params["max_minutes"], dev)
        self.epochs_run = 0
        for _ in range(int(self.params["epochs"])):
            if time.perf_counter() > deadline:
                break
            self.epochs_run += 1
            order = rng.permutation(len(train))
            for s0 in range(0, len(order), bs):
                batch = [train[j][-(L + 1):] for j in order[s0:s0 + bs]]
                full = torch.as_tensor(self._pad(batch, L + 1), device=dev)
                if full.shape[1] < 2:
                    continue
                inp, tgt = full[:, :-1], full[:, 1:]
                h = net(inp)
                valid = (tgt > 0) & (inp > 0)
                hv, tv = h[valid], tgt[valid]
                if loss == "softmax":
                    logits = hv @ net.item.weight[1:].T
                    out = torch.nn.functional.cross_entropy(logits, tv - 1)
                elif loss == "mixed":
                    # eSASRec: sampled softmax, negatives shared by the batch: part uniform,
                    # part other positions' targets (in-batch, so popular items appear more)
                    kb = min(int(k * float(self.params["inbatch_share"])), len(tv))
                    negs = torch.cat([torch.as_tensor(rng.integers(1, n_items + 1, k - kb), device=dev),
                                      tv[torch.as_tensor(rng.permutation(len(tv))[:kb], device=dev)]])
                    neg_s = hv @ net.item(negs).T
                    neg_s = neg_s.masked_fill(negs[None, :] == tv[:, None], -1e9)
                    pos_s = (hv * net.item(tv)).sum(-1)
                    logits = torch.cat([pos_s[:, None], neg_s], 1)
                    out = torch.nn.functional.cross_entropy(logits, torch.zeros(len(tv), dtype=torch.long, device=dev))
                else:
                    neg = torch.as_tensor(rng.integers(1, n_items + 1, (len(tv), k)), device=dev)
                    pos_s = (hv * net.item(tv)).sum(-1)
                    neg_s = torch.einsum("nd,nkd->nk", hv, net.item(neg))
                    neg_s = neg_s.masked_fill(neg == tv[:, None], -1e9)
                    if loss == "sampled":
                        logits = torch.cat([pos_s[:, None], neg_s], 1)
                        out = torch.nn.functional.cross_entropy(logits, torch.zeros(len(tv), dtype=torch.long, device=dev))
                    else:  # gBCE: -log sigmoid(s+)^beta - sum log(1 - sigmoid(s-))
                        ls = torch.nn.functional.logsigmoid
                        out = -(beta * ls(pos_s) + ls(-neg_s).sum(1)).mean()
                opt.zero_grad()
                out.backward()
                opt.step()
            hook = getattr(self, "_on_epoch", None)  # benchmarks: score after each epoch
            if hook is not None:
                self.net = net.eval()
                hook(self)
                net.train()
        self.net = net.cpu().eval()

    def score(self, H, users=None, sequences: Optional[list] = None, **_) -> np.ndarray:
        import torch

        H = H.tocsr()
        users = np.full(H.shape[0], -1) if users is None else np.asarray(users)
        seqs = []
        for r in range(H.shape[0]):
            if sequences is not None and sequences[r] is not None:
                seqs.append(np.asarray(sequences[r], dtype=np.int64) + 1)
            elif users[r] >= 0 and users[r] < len(self.seqs) and len(self.seqs[users[r]]):
                seqs.append(self.seqs[users[r]])
            else:  # no known order: the history as given
                seqs.append(H.indices[H.indptr[r]:H.indptr[r + 1]].astype(np.int64) + 1)
        L = int(self.params["max_len"])
        out = np.zeros((H.shape[0], H.shape[1]), dtype=np.float32)
        with torch.no_grad():
            E = self.net.item.weight[1:]
            for s in range(0, len(seqs), 256):
                batch = seqs[s:s + 256]
                pad = torch.as_tensor(self._pad(batch, L))
                empty = (pad > 0).sum(1) == 0
                h = self.net(pad)[:, -1]
                sc = (h @ E.T).numpy()
                sc[empty.numpy()] = 0.0
                out[s:s + len(batch)] = sc
        return out

    def item_vectors(self):
        return self.net.item.weight[1:].detach().numpy()


def build_side(content, user_features, user_ids, n_users: int, n_items: int, dim: int = 64,
               seed: int = 0) -> SideInfo:
    """Dense feature matrices for the two-tower model: item content vectors (TF-IDF is
    reduced to ``dim`` columns by SVD) and user file features aligned to user codes."""
    items = None
    if content is not None:
        V = content.vectors
        if sp.issparse(V):
            from sklearn.decomposition import TruncatedSVD

            k = max(2, min(dim, V.shape[1] - 1, V.shape[0] - 1))
            items = TruncatedSVD(k, random_state=seed).fit_transform(V).astype(np.float32)
            norms = np.linalg.norm(items, axis=1, keepdims=True)
            items = items / np.maximum(norms, 1e-9)
        else:
            items = np.asarray(V, dtype=np.float32)
    users = None
    if user_features is not None and user_features.M.shape[1]:
        users = np.zeros((n_users, user_features.M.shape[1]), np.float32)
        for code, uid in enumerate(user_ids):
            r = user_features.row_of.get(str(uid))
            if r is not None:
                users[code] = user_features.M[r]
    return SideInfo(items=items, users=users)


class HSTU(SASRec):
    """U-29: SASRec's training with HSTU blocks (Zhai et al. 2024, "Actions speak louder than
    words"): pointwise attention without a softmax and a gated output. Opt-in (not in auto
    mode): it is built for very long histories and large catalogues on GPUs."""
    name = "hstu"
    defaults = {**SASRec.defaults, "layers": "hstu", "dim": 64, "heads": 2, "blocks": 2}
