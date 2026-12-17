"""Model A (threshold rule, logistic, RF), B (GCN), C (RF + GCN embeddings)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected, subgraph
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

torch.set_num_threads(4)


# ---------- A: threshold rule ----------
class ThresholdRule:
    """One feature, one cut-off. Feature picked by AUC on the fit period."""
    def fit(self, X, y, names):
        aucs = np.array([roc_auc_score(y, X[:, j]) for j in range(X.shape[1])])
        j = int(np.argmax(np.abs(aucs - 0.5)))
        self.j, self.name, self.sign, self.auc = j, names[j], (1 if aucs[j] >= 0.5 else -1), aucs[j]
        return self

    def score(self, X):
        return self.sign * X[:, self.j]


def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=42))


def make_rf(max_features, seed=42):
    return RandomForestClassifier(n_estimators=300, max_features=max_features,
                                  class_weight="balanced_subsample", min_samples_leaf=1,
                                  n_jobs=-1, random_state=seed)


# ---------- B: GCN ----------
class _SymSpMM(torch.autograd.Function):
    """y = A @ m for a symmetric scipy CSR matrix A (so the backward pass is A @ grad)."""
    @staticmethod
    def forward(ctx, A, m):
        ctx.A = A
        return torch.from_numpy(A @ m.detach().numpy())

    @staticmethod
    def backward(ctx, g):
        return None, torch.from_numpy(ctx.A @ g.numpy())


class GCNLayer(torch.nn.Module):
    """H' = D^-1/2 (A+I) D^-1/2 H W  (Kipf & Welling), with a pre-normalised sparse A."""
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = torch.nn.Linear(d_in, d_out, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(d_out))

    def forward(self, x, A):
        return _SymSpMM.apply(A, self.lin(x)) + self.bias


class GCN(torch.nn.Module):
    def __init__(self, d_in, hidden=100):
        super().__init__()
        self.c1 = GCNLayer(d_in, hidden)
        self.c2 = GCNLayer(hidden, 2)

    def embed(self, x, A):
        return F.relu(self.c1(x, A))

    def forward(self, x, A):
        return self.c2(self.embed(x, A), A)


def graph_for(nodes_mask, edge_index):
    """Normalised, undirected adjacency (with self-loops) on the given nodes only, relabelled
    0..k-1 in node order. Nodes outside the mask are dropped, so they cannot pass messages."""
    n = int(nodes_mask.sum())
    ei, _ = subgraph(torch.as_tensor(nodes_mask), edge_index, relabel_nodes=True)
    ei = to_undirected(ei)
    loops = torch.arange(n)
    ei = torch.cat([ei, torch.stack([loops, loops])], 1)
    deg = torch.zeros(n).scatter_add_(0, ei[0], torch.ones(ei.shape[1]))
    w = deg[ei[0]].rsqrt() * deg[ei[1]].rsqrt()
    import scipy.sparse as sp
    return sp.csr_matrix((w.numpy().astype(np.float32), (ei[0].numpy(), ei[1].numpy())), shape=(n, n))


def train_gcn(x, edge_index, train_nodes, y, seed, epochs, lr=0.005,
              val_nodes=None, eval_every=20, w_illicit=0.7):
    """Train on labelled nodes in `train_nodes`, using only edges among `train_nodes`.
    With val_nodes, keeps the weights of the epoch with the best validation PR-AUC
    (validation nodes scored on the graph of the validation steps only)."""
    import copy
    torch.manual_seed(seed); np.random.seed(seed)
    n = x.shape[0]
    tmask = np.zeros(n, bool); tmask[train_nodes] = True
    A_tr = graph_for(tmask, edge_index)
    tr_sorted = np.where(tmask)[0]
    x_tr = x[tr_sorted]
    lab = torch.as_tensor(np.where(y[tr_sorted] >= 0)[0])
    yt = torch.as_tensor(y[tr_sorted], dtype=torch.long)
    m = GCN(x.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=5e-4)
    wt = torch.tensor([1 - w_illicit, w_illicit])
    hist, best = [], (-1, None, 0)
    if val_nodes is not None:
        vmask = np.zeros(n, bool); vmask[val_nodes] = True
        A_va = graph_for(vmask, edge_index)
        va_sorted = np.where(vmask)[0]
        x_va, y_va = x[va_sorted], y[va_sorted]
        vlab = y_va >= 0
    for ep in range(1, epochs + 1):
        m.train(); opt.zero_grad()
        out = m(x_tr, A_tr)
        loss = F.cross_entropy(out[lab], yt[lab], weight=wt)
        loss.backward(); opt.step()
        if val_nodes is not None and ep % eval_every == 0:
            m.eval()
            with torch.no_grad():
                p = torch.softmax(m(x_va, A_va), 1)[:, 1].numpy()
            ap = average_precision_score(y_va[vlab], p[vlab]); hist.append((ep, ap))
            if ap > best[0]:
                best = (ap, copy.deepcopy(m.state_dict()), ep)
    if best[1] is not None:
        m.load_state_dict(best[1])
    return m, hist


def gcn_scores(m, x, edge_index, nodes):
    """Probability + hidden-layer embedding (full-length arrays, NaN outside `nodes`),
    computed on the graph of `nodes` only."""
    mask = np.zeros(x.shape[0], bool); mask[nodes] = True
    A = graph_for(mask, edge_index); idx = np.where(mask)[0]
    m.eval()
    with torch.no_grad():
        h_sub = m.embed(x[idx], A)
        p_sub = torch.softmax(m.c2(h_sub, A), 1)[:, 1].numpy()
    p = np.full(x.shape[0], np.nan, np.float32); p[idx] = p_sub
    h = np.full((x.shape[0], h_sub.shape[1]), np.nan, np.float32); h[idx] = h_sub.numpy()
    return p, h
