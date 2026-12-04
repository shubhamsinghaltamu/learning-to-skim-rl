"""Reader (LSTM classifier), jump policy, value baseline and batched skimming episodes.

MDP (one review = one episode)
  state   s_t = [h_t, lambda, pos_t / len]   (h_t: LSTM state after the words read so far)
  actions a_t in {0..K} = skip a_t words and read the next chunk of R words,
          a_t = K+1      = stop and classify
  reward  only at the end: +1 if correct else -1, minus lambda * (words read / len)
Transitions are deterministic. The episode also ends when the reading position
passes the end of the review, or (LSTM-Jump reproduction only) after N jumps.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence


class Reader(nn.Module):
    def __init__(self, vocab_size, emb_dim=100, hid=128, dropout=0.2, n_classes=2):
        super().__init__()
        self.hid = hid
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(emb_dim, hid, batch_first=True)
        self.head = nn.Linear(hid, n_classes)

    def encode(self, x, lengths, state=None):
        """Run the LSTM over x[:, :lengths] (lengths >= 1). Returns (h, c) after the last valid token."""
        e = self.drop(self.emb(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, c) = self.lstm(packed, state)
        return h, c

    def forward(self, x, lengths):
        h, _ = self.encode(x, lengths)
        return self.head(self.drop(h[-1]))


def mlp(inp, out, hid=128):
    return nn.Sequential(nn.Linear(inp, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, out))


class JumpPolicy(nn.Module):
    """pi(a | h, lambda, progress) and V(h, lambda, progress). Inputs are detached from the reader."""

    def __init__(self, hid=128, K=40):
        super().__init__()
        self.K = K
        self.pi = mlp(hid + 2, K + 2)
        self.v = mlp(hid + 2, 1)

    def dist(self, feat):
        return torch.distributions.Categorical(logits=self.pi(feat))

    def value(self, feat):
        return self.v(feat).squeeze(-1)


def run_episodes(reader, policy, x, L, lam, R=20, max_jumps=None, greedy=False, need_grad=True):
    """Batched skimming episodes.

    x: (B, T) token ids, L: (B,) lengths, lam: (B,) reading cost given to the policy.
    Returns logits (B, 2), words read (B,), and a dict of the policy decisions
    (features, actions, log-probs, episode index) for the policy-gradient update.
    Reading positions of every episode are also returned for visualisation.
    """
    B, T = x.shape
    dev = x.device
    K = policy.K
    H = reader.hid
    h = torch.zeros(1, B, H, device=dev)
    c = torch.zeros(1, B, H, device=dev)
    pos = torch.zeros(B, dtype=torch.long, device=dev)
    nread = torch.zeros(B, dtype=torch.long, device=dev)
    njumps = torch.zeros(B, dtype=torch.long, device=dev)
    active = torch.ones(B, dtype=torch.bool, device=dev)
    ar = torch.arange(R, device=dev)
    feats, acts, logps, eps = [], [], [], []
    spans = [[] for _ in range(B)]  # (start, end) of every chunk that was read

    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        while active.any():
            idx = active.nonzero(as_tuple=True)[0]
            p = pos[idx]
            clen = torch.clamp(L[idx] - p, max=R)
            cols = torch.clamp(p.unsqueeze(1) + ar, max=T - 1)
            tok = torch.gather(x[idx], 1, cols)
            h_new, c_new = reader.encode(tok, clen, (h[:, idx], c[:, idx]))
            h = h.index_copy(1, idx, h_new)
            c = c.index_copy(1, idx, c_new)
            for i, s, n in zip(idx.tolist(), p.tolist(), clen.tolist()):
                spans[i].append((s, s + n))
            nread[idx] += clen
            pos[idx] = p + clen

            done = pos[idx] >= L[idx]
            if max_jumps is not None:
                done = done | (njumps[idx] >= max_jumps)
            active[idx[done]] = False
            d = idx[~done]
            if len(d) == 0:
                continue
            with torch.no_grad():
                feat = torch.cat([h[-1, d].detach(), lam[d].unsqueeze(1),
                                  (pos[d].float() / L[d].float()).unsqueeze(1)], dim=1)
                dist = policy.dist(feat)
                a = dist.probs.argmax(-1) if greedy else dist.sample()
                feats.append(feat)
                acts.append(a)
                logps.append(dist.log_prob(a))
                eps.append(d)
            stop = a == K + 1
            active[d[stop]] = False
            go = d[~stop]
            pos[go] = pos[go] + a[~stop]
            njumps[go] += 1
            active[go[pos[go] >= L[go]]] = False

        logits = reader.head(reader.drop(h[-1]))

    dec = None
    if feats:
        dec = {"feat": torch.cat(feats), "act": torch.cat(acts), "logp": torch.cat(logps), "ep": torch.cat(eps)}
    return logits, nread, dec, spans


@torch.no_grad()
def evaluate_skim(reader, policy, X, L, y, lam_value, R=20, max_jumps=None, batch=1000):
    """Greedy evaluation. Returns per-review correctness and fraction read."""
    reader.eval()
    correct, frac = [], []
    for i in range(0, len(X), batch):
        xb, lb, yb = X[i:i + batch], L[i:i + batch], y[i:i + batch]
        lam = torch.full((len(xb),), float(lam_value))
        logits, nread, _, _ = run_episodes(reader, policy, xb, lb, lam, R, max_jumps, greedy=True, need_grad=False)
        correct.append((logits.argmax(-1) == yb).float())
        frac.append(nread.float() / lb.float())
    return torch.cat(correct), torch.cat(frac)


@torch.no_grad()
def evaluate_full(reader, X, L, y, prefix=None, batch=1000):
    """Evaluate a reader that reads every word (or only the first `prefix` words)."""
    reader.eval()
    correct, frac = [], []
    for i in range(0, len(X), batch):
        xb, lb, yb = X[i:i + batch], L[i:i + batch], y[i:i + batch]
        lr = lb if prefix is None else torch.clamp(lb, max=prefix)
        logits = reader(xb, lr)
        correct.append((logits.argmax(-1) == yb).float())
        frac.append(lr.float() / lb.float())
    return torch.cat(correct), torch.cat(frac)
