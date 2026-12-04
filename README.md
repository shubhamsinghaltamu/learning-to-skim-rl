# Learning to Skim Movie Reviews with Reinforcement Learning

CSCE 642 (Deep RL) course project, Texas A&M, Fall 2026: Sanjit Sahu and Shubham Singhal.

We reimplement **LSTM-Jump** (Yu, Lee & Le, ACL 2017) from scratch on IMDB. We then train a
**budget-conditioned skimming agent**: one policy that receives a reading cost λ as input, so
that a single model can be run at different speed–accuracy trade-offs. We compare it with
five separately trained fixed-λ agents, with first-N-words LSTMs and with a full-reading LSTM.

* Report: [`report/report.pdf`](report/report.pdf) (LaTeX source in [`report/report_latex/`](report/report_latex/))
* Video presentation: https://youtu.be/ZA33bAeFS1U
* Results tables: [`results/tables.md`](results/tables.md)
* Figures: [`report/report_latex/figures/`](report/report_latex/figures/)

## Main results (IMDB test set, 2 seeds)
| Method | Accuracy | Words read |
|---|---|---|
| LSTM reading everything | 82.5% | 100% |
| LSTM-Jump reproduction (REINFORCE) | 83.1% | 70% |
| Fixed-λ agent, λ = 0.1 (PPO) | 82.3% | 55% |
| Fixed-λ agent, λ = 1.0 (PPO) | 77.8% | 29% |
| One λ-conditioned agent (PPO, 3× training), λ = 0 → 1 | 83.0% → 82.0% | 43% → 38% |

At equal reading, every learned skimming agent beats the first-N-words LSTMs. With enough training,
the single conditioned agent beats the fixed agents on their own objective for λ ≤ 0.5, but it covers
a much narrower range of reading budgets than the five separately trained agents.

## The MDP in one paragraph
Each review (truncated to 400 words) is one episode. The agent reads a chunk of R = 20 words with an
LSTM. It then chooses to skip k ∈ {0,…,40} words and read the next chunk, or to stop. The state is
[LSTM hidden state, λ, fraction of the review passed]. Transitions are deterministic. The only reward
comes at the end: +1 for a correct prediction and −1 otherwise, minus λ × (fraction of words read).

## Using the trained models (no training needed)
All 26 trained models are included in `runs/` (weights stored in float16, about 4 MB each).
```bash
pip install -r requirements.txt

# Which words does the agent read? Works on any text (needs only data/vocab.json, included).
python3 -m skimrl.demo --text "The plot made no sense and the acting was painfully bad. Skip it." --lam 0 1.0

# The same on an IMDB test review (downloads the dataset on first use, about 30 MB)
python3 -m skimrl.demo --test_index 7 --lam 0 1.0
python3 -m skimrl.demo --run runs/reinforce_lam0_N10_s0 --test_index 7     # LSTM-Jump reproduction

# Re-score saved models on the full test set (about 5-20 s per model on a laptop CPU)
python3 -m skimrl.evaluate --run runs/full_s0 runs/prefix100_s0 runs/ppo_lam0.25_s0 runs/ppo_cond_long_s0 --lam 0 0.25 1.0

# Rebuild every table and figure of the report from the saved outputs
python3 -m skimrl.analyze
```
The evaluation reproduces the numbers in `runs/*/result.json` to within 0.02 accuracy points
(the small difference comes from storing the weights in float16).

| Run directory | Model |
|---|---|
| `full_s{0,1}` | LSTM reading every word |
| `prefix{50,100,200}_s{0,1}` | LSTM reading only the first N words |
| `reinforce_lam0_N10_s{0,1}` | LSTM-Jump reproduction (REINFORCE, λ = 0, at most 10 jumps) |
| `ppo_lam{0,0.1,0.25,0.5,1.0}_s{0,1}` | fixed-λ agents (PPO) |
| `ppo_cond_s{0,1}` | λ-conditioned agent (PPO) |
| `ppo_cond_long_s{0,1}` | λ-conditioned agent (PPO, 3× training): the best conditioned model |
| `reinforce_cond_s{0,1}` | λ-conditioned agent (REINFORCE) |

## Setup
```bash
pip install -r requirements.txt     # Python >= 3.10, CPU is enough
```
The IMDB data (original 25k/25k split) are downloaded on first use into `data/` from a public GitHub
mirror (`laxmimerit/IMDB-Movie-Reviews-Large-Dataset-50k`).

## Running
Everything in the report (2 seeds) is reproduced by:
```bash
bash scripts/run_all.sh 2        # 2 = number of parallel jobs; ~1.5 h on 2 CPU cores
```
Individual steps:
```bash
# 1. pretrain the full-reading LSTM reader (also the initial reader for every RL agent)
python3 -m skimrl.train_supervised --seed 0
# 2. first-N-words baselines (fine-tuned from the reader)
python3 -m skimrl.train_supervised --seed 0 --prefix 100 --epochs 1 --lr 3e-4 --init runs/full_s0/reader.pt
# 3. RL agents
python3 -m skimrl.train_rl --seed 0 --algo ppo --lam cond --epochs 1.5            # λ-conditioned (PPO)
python3 -m skimrl.train_rl --seed 0 --algo reinforce --lam cond --epochs 1.5      # λ-conditioned (REINFORCE)
python3 -m skimrl.train_rl --seed 0 --algo ppo --lam cond --epochs 4.5 --name ppo_cond_long  # 3x training
python3 -m skimrl.train_rl --seed 0 --algo ppo --lam 0.25 --epochs 1.5            # fixed-λ agent
python3 -m skimrl.train_rl --seed 0 --algo reinforce --lam 0 --max_jumps 10 --epochs 1.5  # LSTM-Jump reproduction
# 4. tables, statistics, figures
python3 -m skimrl.analyze
```
Each run writes `runs/<name>_s<seed>/result.json` (metrics, learning curves, reading traces),
`test_outputs.pt` (per-review correctness and fraction read, used for bootstrap CIs) and the model weights
(`reader.pt` or `model.pt`). Retraining overwrites the saved models in `runs/`.

## Code layout
| File | Contents |
|---|---|
| `skimrl/data.py` | download, tokenisation, vocabulary, train/val/test tensors |
| `skimrl/agent.py` | LSTM reader, policy/value networks, batched skimming episodes, evaluation |
| `skimrl/train_supervised.py` | full-reading and first-N-words LSTMs |
| `skimrl/train_rl.py` | REINFORCE with learned baseline and PPO, fixed or conditioned λ |
| `skimrl/analyze.py` | tables, bootstrap CIs, paired comparisons, hypervolume, figures (written to `report/report_latex/figures/`) |
| `skimrl/saved.py` | loads a trained model from a run directory |
| `skimrl/evaluate.py` | evaluates saved models on the test set (no training) |
| `skimrl/demo.py` | shows which words a saved agent reads in a review (no training) |
| `scripts/run_all.sh` | runs every experiment |

## References
The model, MDP and algorithms follow the papers cited in the report (Yu et al. 2017; Williams 1992;
Schulman et al. 2017). Dataset: Maas et al. (2011), via the GitHub mirror above.
