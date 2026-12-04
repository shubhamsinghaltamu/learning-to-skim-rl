"""Load a trained model from a run directory (no training needed).

Supervised runs (full_s*, prefix*_s*) contain reader.pt; RL runs contain model.pt
with the reader and the jump policy. Weights are stored in float16 to keep the
repository small and are converted back to float32 on load.
"""
import json
import os

import torch

from .agent import JumpPolicy, Reader


def load_run(run_dir, vocab_size=20000):
    """Returns (reader, policy or None, config dict)."""
    res = json.load(open(os.path.join(run_dir, "result.json")))
    reader = Reader(vocab_size)
    if os.path.exists(os.path.join(run_dir, "model.pt")):
        sd = torch.load(os.path.join(run_dir, "model.pt"), weights_only=True)
        args = res["args"]
        policy = JumpPolicy(reader.hid, args["K"])
        reader.load_state_dict(sd["reader"])
        policy.load_state_dict(sd["policy"])
        policy.eval()
        cfg = {"kind": "rl", "R": args["R"], "K": args["K"], "max_jumps": args["max_jumps"],
               "cond": res["cond"], "lam": res["lam"], "name": res["method"]}
    else:
        reader.load_state_dict(torch.load(os.path.join(run_dir, "reader.pt"), weights_only=True))
        policy = None
        name = res["method"]
        cfg = {"kind": "supervised", "prefix": int(name[6:]) if name.startswith("prefix") else None, "name": name}
    reader.eval()
    return reader, policy, cfg
