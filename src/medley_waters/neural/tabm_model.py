"""TabM: an efficient ensemble of MLPs (SPEC M-3).

TabM (Gorishniy et al., ICLR 2025; Apache-2.0) is one network that holds ``k`` MLPs
sharing most weights (BatchEnsemble style). All k are trained at once, each on its own
loss, and the prediction is their average. It is among the strongest trained deep
tabular models, and unlike the in-context foundation models it scales linearly with rows.

Training: AdamW, a held-out slice of the training rows (15%) for early stopping on the
ensemble's validation loss, the best epoch's weights restored, and a wall-clock budget so
a CPU run stays bounded.
"""
from __future__ import annotations

import io
import time
from typing import Any, Optional

import numpy as np

from .common import device_on_load, torch_device, torch_threads


class TabMModel:
    """scikit-learn style TabM. ``task`` is regression, binary, multiclass or multilabel;
    y is floats, class codes, or a 0/1 matrix accordingly."""

    def __init__(self, k: int = 32, n_blocks: int = 3, d_block: Optional[int] = None,
                 dropout: float = 0.1, learning_rate: float = 2e-3, weight_decay: float = 3e-4,
                 batch_size: Optional[int] = None, max_epochs: int = 200, patience: int = 16,
                 val_fraction: float = 0.15, time_limit: Optional[float] = None,
                 device: str = "cpu", random_state: int = 0, task: Optional[str] = None):
        self.k = k
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.time_limit = time_limit
        self.device = device
        self.random_state = random_state
        self.task = task
        self._net = None
        self._blob: Optional[bytes] = None

    # ---- sizes that depend on the data and the device --------------------------------
    def _width(self, on_gpu: bool) -> int:
        return int(self.d_block) if self.d_block else (512 if on_gpu else 256)

    def _batch(self, n: int) -> int:
        if self.batch_size:
            return int(self.batch_size)
        return 256 if n <= 50_000 else 512 if n <= 200_000 else 1024

    def _budget(self, on_gpu: bool) -> float:
        # SPEC M-3: seconds per fit; 5 minutes on a CPU, 30 on a GPU
        return float(self.time_limit) if self.time_limit else (1800.0 if on_gpu else 300.0)

    def _build(self, n_features: int, n_out: int, on_gpu: bool):
        from tabm import TabM

        self.arch_ = {"n_num_features": n_features, "d_out": n_out, "k": self.k,
                      "n_blocks": self.n_blocks, "d_block": self._width(on_gpu),
                      "dropout": self.dropout}
        return TabM.make(**self.arch_)

    # ---- targets and losses ---------------------------------------------------------
    def _targets(self, y):
        y = np.asarray(y)
        if self.task == "regression":
            y = y.astype("float64").ravel()
            self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() or 1.0)
            return ((y - self.y_mean_) / self.y_std_).astype("float32"), 1
        if self.task == "multilabel":
            t = y.astype("float32").reshape(len(y), -1)
            return t, t.shape[1]
        t = y.astype("int64").ravel()
        self.classes_ = np.arange(max(int(t.max()) + 1, 2))
        return t, len(self.classes_)

    def _member_loss(self, out, target):
        """Mean loss of the k members, each scored on its own prediction."""
        import torch.nn.functional as F

        k = out.shape[1]
        if self.task == "regression":
            return F.mse_loss(out[..., 0], target[:, None].expand(-1, k))
        if self.task == "multilabel":
            return F.binary_cross_entropy_with_logits(
                out, target[:, None, :].expand(-1, k, -1))
        return F.cross_entropy(out.flatten(0, 1), target.repeat_interleave(k))

    def _ensemble_loss(self, out, target) -> float:
        """Validation loss of the averaged prediction (what the user gets)."""
        import torch
        import torch.nn.functional as F

        if self.task == "regression":
            return float(F.mse_loss(out[..., 0].mean(1), target))
        if self.task == "multilabel":
            p = torch.sigmoid(out).mean(1).clamp(1e-7, 1 - 1e-7)
            return float(F.binary_cross_entropy(p, target))
        p = torch.softmax(out, dim=-1).mean(1).clamp_min(1e-7)
        return float(F.nll_loss(p.log(), target))

    # ---- fit / predict --------------------------------------------------------------
    def fit(self, X, y):
        import torch

        torch.set_num_threads(torch_threads())
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        dev = torch_device(self.device)
        on_gpu = dev.type == "cuda"
        X = np.nan_to_num(np.asarray(X, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        target, n_out = self._targets(y)
        n = len(X)

        # Early-stopping slice, stratified by class where possible
        n_val = int(round(n * self.val_fraction)) if n >= 60 else 0
        order = rng.permutation(n)
        if n_val and self.task in ("binary", "multiclass"):
            from sklearn.model_selection import train_test_split

            try:
                tr, va = train_test_split(np.arange(n), test_size=n_val, stratify=target,
                                          random_state=self.random_state)
            except ValueError:
                tr, va = order[n_val:], order[:n_val]
        else:
            tr, va = order[n_val:], order[:n_val]

        net = self._build(X.shape[1], n_out, on_gpu).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)
        Xt = torch.as_tensor(X, device=dev)
        Yt = torch.as_tensor(target, device=dev)
        bs = self._batch(len(tr))
        budget, start = self._budget(on_gpu), time.monotonic()
        best, best_state, bad, epochs = np.inf, None, 0, 0
        self.stopped_by_ = "max_epochs"
        for _ in range(self.max_epochs):
            net.train()
            perm = torch.as_tensor(rng.permutation(tr), device=dev)
            for s in range(0, len(perm), bs):
                idx = perm[s:s + bs]
                if len(idx) < 2:  # BatchNorm-free, but a 1-row batch adds only noise
                    continue
                loss = self._member_loss(net(Xt[idx]), Yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            epochs += 1
            if n_val:
                score = self._ensemble_loss(self._forward(net, Xt[torch.as_tensor(va, device=dev)]),
                                            Yt[torch.as_tensor(va, device=dev)])
                if score < best - 1e-6:
                    best, bad = score, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        self.stopped_by_ = "early_stopping"
                        break
            if time.monotonic() - start > budget:
                self.stopped_by_ = "time_limit"
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.epochs_ = epochs
        self.best_val_loss_ = None if not np.isfinite(best) else float(best)
        net.eval()
        self._net = net
        self._blob = None
        return self

    def _forward(self, net, Xt):
        import torch

        net.eval()
        outs = []
        with torch.inference_mode():
            for s in range(0, len(Xt), 4096):
                outs.append(net(Xt[s:s + 4096]))
        return torch.cat(outs)

    def _ensure_loaded(self):
        if self._net is not None:
            return
        if self._blob is None:
            raise RuntimeError("TabMModel is not fitted")
        import torch
        from tabm import TabM

        self.device = device_on_load(self.device)
        net = TabM.make(**self.arch_)
        net.load_state_dict(torch.load(io.BytesIO(self._blob), map_location="cpu"))
        self._net = net.to(torch_device(self.device)).eval()

    def _raw(self, X):
        import torch

        self._ensure_loaded()
        torch.set_num_threads(torch_threads())
        dev = next(self._net.parameters()).device
        X = np.nan_to_num(np.asarray(X, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        return self._forward(self._net, torch.as_tensor(X, device=dev))

    def predict_proba(self, X) -> np.ndarray:
        import torch

        out = self._raw(X)
        if self.task == "multilabel":
            return torch.sigmoid(out).mean(1).cpu().numpy().astype("float64")
        return torch.softmax(out, dim=-1).mean(1).cpu().numpy().astype("float64")

    def predict(self, X) -> np.ndarray:
        if self.task == "regression":
            z = self._raw(X)[..., 0].mean(1).cpu().numpy().astype("float64")
            return z * self.y_std_ + self.y_mean_
        p = self.predict_proba(X)
        if self.task == "multilabel":
            return (p >= 0.5).astype(int)
        return p.argmax(axis=1)

    # ---- pickling: weights travel as a state dict, not as live torch objects ---------
    def __getstate__(self):
        state = self.__dict__.copy()
        if self._net is not None:
            import torch

            buf = io.BytesIO()
            torch.save({k: v.cpu() for k, v in self._net.state_dict().items()}, buf)
            state["_blob"] = buf.getvalue()
        state["_net"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
