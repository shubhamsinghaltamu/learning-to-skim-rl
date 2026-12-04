## Table: test accuracy and fraction read (mean ± std over seeds; 95% bootstrap CI of accuracy)

| Method | λ | Accuracy (%) | 95% CI | Fraction read (%) | Objective 2acc−1−λf |
|---|---|---|---|---|---|
| LSTM, reads everything | – | 82.5 ± 0.4 | [82.1, 82.9] | 100.0 ± 0.0 | – |
| LSTM, first 50 words | – | 74.5 ± 0.7 | [74.1, 75.0] | 32.3 ± 0.0 | – |
| LSTM, first 100 words | – | 78.6 ± 0.3 | [78.2, 79.1] | 58.7 ± 0.0 | – |
| LSTM, first 200 words | – | 83.4 ± 0.9 | [83.0, 83.8] | 86.2 ± 0.0 | – |
| LSTM-Jump reproduction (REINFORCE, N=10) | 0 | 83.1 ± 1.7 | [82.7, 83.5] | 69.7 ± 0.2 | 0.662 ± 0.033 |
| Fixed-λ agent (PPO) | 0 | 82.2 ± 0.9 | [81.8, 82.6] | 61.5 ± 2.2 | 0.645 ± 0.017 |
| Fixed-λ agent (PPO) | 0.1 | 82.3 ± 0.1 | [81.9, 82.6] | 55.0 ± 0.6 | 0.590 ± 0.002 |
| Fixed-λ agent (PPO) | 0.25 | 82.2 ± 0.0 | [81.8, 82.6] | 51.1 ± 0.8 | 0.516 ± 0.003 |
| Fixed-λ agent (PPO) | 0.5 | 79.5 ± 1.4 | [79.1, 79.9] | 45.2 ± 11.2 | 0.365 ± 0.028 |
| Fixed-λ agent (PPO) | 1.0 | 77.8 ± 0.2 | [77.4, 78.2] | 28.7 ± 2.1 | 0.270 ± 0.018 |
| Conditioned agent (PPO) | 0.0 | 80.9 ± 0.5 | [80.5, 81.3] | 40.6 ± 0.5 | 0.617 ± 0.011 |
| Conditioned agent (PPO) | 0.05 | 80.8 ± 0.5 | [80.4, 81.2] | 40.5 ± 0.7 | 0.595 ± 0.010 |
| Conditioned agent (PPO) | 0.1 | 80.7 ± 0.5 | [80.3, 81.1] | 40.3 ± 0.8 | 0.574 ± 0.009 |
| Conditioned agent (PPO) | 0.15 | 80.7 ± 0.6 | [80.3, 81.1] | 40.2 ± 0.8 | 0.553 ± 0.010 |
| Conditioned agent (PPO) | 0.25 | 80.6 ± 0.5 | [80.2, 81.0] | 39.9 ± 1.1 | 0.512 ± 0.008 |
| Conditioned agent (PPO) | 0.35 | 80.6 ± 0.5 | [80.1, 81.0] | 39.7 ± 1.3 | 0.473 ± 0.006 |
| Conditioned agent (PPO) | 0.5 | 80.5 ± 0.6 | [80.1, 80.9] | 39.3 ± 1.7 | 0.413 ± 0.004 |
| Conditioned agent (PPO) | 0.75 | 80.4 ± 0.7 | [80.0, 80.8] | 38.8 ± 2.2 | 0.317 ± 0.002 |
| Conditioned agent (PPO) | 1.0 | 80.3 ± 0.7 | [79.8, 80.7] | 38.4 ± 2.8 | 0.221 ± 0.014 |
| Conditioned agent (PPO) [out of range] | 1.5 | 80.2 ± 0.9 | [79.8, 80.6] | 38.1 ± 3.6 | 0.032 ± 0.036 |
| Conditioned agent (PPO) [out of range] | 2.0 | 80.0 ± 1.2 | [79.5, 80.4] | 38.1 ± 4.3 | -0.164 ± 0.063 |
| Conditioned agent (PPO) [out of range] | 3.0 | 80.0 ± 1.1 | [79.6, 80.4] | 38.9 ± 5.0 | -0.567 ± 0.128 |
| Conditioned agent (REINFORCE) | 0.0 | 77.3 ± 0.2 | [76.9, 77.7] | 33.7 ± 5.7 | 0.546 ± 0.004 |
| Conditioned agent (REINFORCE) | 0.05 | 77.3 ± 0.2 | [76.9, 77.7] | 33.7 ± 5.7 | 0.529 ± 0.002 |
| Conditioned agent (REINFORCE) | 0.1 | 77.3 ± 0.3 | [76.9, 77.8] | 33.7 ± 5.7 | 0.513 ± 0.000 |
| Conditioned agent (REINFORCE) | 0.15 | 77.3 ± 0.3 | [76.9, 77.7] | 33.7 ± 5.8 | 0.495 ± 0.003 |
| Conditioned agent (REINFORCE) | 0.25 | 77.3 ± 0.3 | [76.9, 77.7] | 33.8 ± 5.9 | 0.462 ± 0.009 |
| Conditioned agent (REINFORCE) | 0.35 | 77.3 ± 0.2 | [76.9, 77.7] | 33.8 ± 6.0 | 0.428 ± 0.016 |
| Conditioned agent (REINFORCE) | 0.5 | 77.2 ± 0.1 | [76.8, 77.6] | 33.9 ± 6.1 | 0.375 ± 0.028 |
| Conditioned agent (REINFORCE) | 0.75 | 77.3 ± 0.3 | [76.8, 77.7] | 33.9 ± 6.3 | 0.291 ± 0.042 |
| Conditioned agent (REINFORCE) | 1.0 | 77.4 ± 0.2 | [76.9, 77.8] | 34.0 ± 6.3 | 0.207 ± 0.059 |
| Conditioned agent (REINFORCE) [out of range] | 1.5 | 77.3 ± 0.1 | [76.9, 77.7] | 34.0 ± 6.3 | 0.036 ± 0.092 |
| Conditioned agent (REINFORCE) [out of range] | 2.0 | 77.2 ± 0.2 | [76.7, 77.6] | 33.8 ± 5.9 | -0.133 ± 0.122 |
| Conditioned agent (REINFORCE) [out of range] | 3.0 | 77.2 ± 0.8 | [76.7, 77.6] | 33.1 ± 4.4 | -0.449 ± 0.147 |
| Conditioned agent (PPO, 3x training) | 0.0 | 83.0 ± 1.0 | [82.6, 83.4] | 43.4 ± 10.7 | 0.659 ± 0.020 |
| Conditioned agent (PPO, 3x training) | 0.05 | 82.9 ± 0.9 | [82.5, 83.2] | 43.1 ± 10.6 | 0.636 ± 0.013 |
| Conditioned agent (PPO, 3x training) | 0.1 | 82.8 ± 0.9 | [82.4, 83.2] | 42.8 ± 10.5 | 0.614 ± 0.008 |
| Conditioned agent (PPO, 3x training) | 0.15 | 82.8 ± 0.9 | [82.4, 83.2] | 42.5 ± 10.3 | 0.592 ± 0.003 |
| Conditioned agent (PPO, 3x training) | 0.25 | 82.7 ± 1.1 | [82.3, 83.1] | 41.9 ± 10.0 | 0.549 ± 0.003 |
| Conditioned agent (PPO, 3x training) | 0.35 | 82.5 ± 1.1 | [82.1, 82.9] | 41.3 ± 9.7 | 0.506 ± 0.013 |
| Conditioned agent (PPO, 3x training) | 0.5 | 82.4 ± 1.0 | [82.0, 82.8] | 40.5 ± 9.2 | 0.445 ± 0.026 |
| Conditioned agent (PPO, 3x training) | 0.75 | 82.2 ± 1.0 | [81.8, 82.7] | 39.4 ± 8.5 | 0.349 ± 0.043 |
| Conditioned agent (PPO, 3x training) | 1.0 | 82.0 ± 0.8 | [81.5, 82.3] | 38.3 ± 7.7 | 0.256 ± 0.060 |
| Conditioned agent (PPO, 3x training) [out of range] | 1.5 | 81.6 ± 0.7 | [81.2, 82.0] | 36.6 ± 6.1 | 0.083 ± 0.078 |
| Conditioned agent (PPO, 3x training) [out of range] | 2.0 | 81.4 ± 0.2 | [81.0, 81.8] | 35.5 ± 4.5 | -0.082 ± 0.086 |
| Conditioned agent (PPO, 3x training) [out of range] | 3.0 | 81.2 ± 0.2 | [80.8, 81.6] | 34.6 ± 2.2 | -0.414 ± 0.069 |

## Table: conditioned minus fixed-λ agent at the same λ (per-review paired bootstrap 95% CI)

| Algo | λ | Δ objective | Δ accuracy (pts) | Δ fraction read (pts) | Welch p (seeds) |
|---|---|---|---|---|---|
| ppo | 0 | -0.027 [-0.034, -0.020] | -1.4 [-1.7, -1.0] | -20.9 [-21.0, -20.7] | 0.226 |
| ppo | 0.1 | -0.017 [-0.024, -0.009] | -1.6 [-1.9, -1.2] | -14.7 [-14.8, -14.5] | 0.213 |
| ppo | 0.25 | -0.004 [-0.011, +0.003] | -1.6 [-1.9, -1.2] | -11.1 [-11.3, -10.9] | 0.613 |
| ppo | 0.5 | +0.048 [+0.042, +0.055] | +0.9 [+0.6, +1.3] | -5.9 [-6.1, -5.7] | 0.239 |
| ppo | 1.0 | -0.049 [-0.056, -0.042] | +2.4 [+2.1, +2.8] | +9.7 [+9.6, +9.9] | 0.099 |
| reinforce | 0 | -0.099 [-0.106, -0.091] | -4.9 [-5.3, -4.6] | -27.8 [-27.9, -27.7] | 0.067 |
| reinforce | 0.1 | -0.077 [-0.085, -0.070] | -4.9 [-5.3, -4.5] | -21.3 [-21.4, -21.2] | 0.010 |
| reinforce | 0.25 | -0.054 [-0.062, -0.046] | -4.9 [-5.3, -4.5] | -17.3 [-17.4, -17.2] | 0.052 |
| reinforce | 0.5 | +0.010 [+0.004, +0.018] | -2.3 [-2.7, -2.0] | -11.3 [-11.5, -11.2] | 0.744 |
| reinforce | 1.0 | -0.063 [-0.069, -0.056] | -0.5 [-0.8, -0.1] | +5.3 [+5.1, +5.5] | 0.357 |
| ppo_long | 0 | +0.015 [+0.008, +0.021] | +0.7 [+0.4, +1.1] | -18.1 [-18.4, -17.9] | 0.515 |
| ppo_long | 0.1 | +0.024 [+0.016, +0.031] | +0.6 [+0.2, +0.9] | -12.2 [-12.4, -12.0] | 0.140 |
| ppo_long | 0.25 | +0.033 [+0.026, +0.040] | +0.5 [+0.2, +0.8] | -9.2 [-9.4, -9.0] | 0.007 |
| ppo_long | 0.5 | +0.080 [+0.074, +0.087] | +2.8 [+2.5, +3.2] | -4.7 [-4.9, -4.5] | 0.096 |
| ppo_long | 1.0 | -0.014 [-0.021, -0.007] | +4.1 [+3.8, +4.4] | +9.6 [+9.4, +9.8] | 0.803 |

## Table: hypervolume (dominated area in fraction-read/accuracy space, ref. point f=1, acc=0.5; x100)

| Method | Hypervolume (mean ± std over seeds) |
|---|---|
| First-N-words LSTMs | 37.94 ± 0.78 |
| 5 fixed-λ PPO agents | 44.39 ± 1.35 |
| One conditioned agent (PPO) | 38.00 ± 1.03 |
| One conditioned agent (REINFORCE) | 36.33 ± 2.86 |
| One conditioned agent (PPO, 3x training) | 40.56 ± 3.88 |

## Accuracy gap to first-N-words curve at the same fraction read (pts)

- lstm_jump: +2.52
- fixed_0: +3.10
- fixed_0.1: +4.18
- fixed_0.25: +4.73
- fixed_0.5: +2.98
- fixed_1.0: +3.29
- cond_ppo_0.0: +5.03
- cond_ppo_0.05: +4.94
- cond_ppo_0.1: +4.90
- cond_ppo_0.15: +4.89
- cond_ppo_0.25: +4.88
- cond_ppo_0.35: +4.88
- cond_ppo_0.5: +4.84
- cond_ppo_0.75: +4.84
- cond_ppo_1.0: +4.77
- cond_ppo_1.5: +4.73
- cond_ppo_2.0: +4.50
- cond_ppo_3.0: +4.41
- cond_reinforce_0.0: +2.54
- cond_reinforce_0.05: +2.53
- cond_reinforce_0.1: +2.56
- cond_reinforce_0.15: +2.53
- cond_reinforce_0.25: +2.54
- cond_reinforce_0.35: +2.53
- cond_reinforce_0.5: +2.43
- cond_reinforce_0.75: +2.49
- cond_reinforce_1.0: +2.55
- cond_reinforce_1.5: +2.49
- cond_reinforce_2.0: +2.39
- cond_reinforce_3.0: +2.49
- cond_ppo_long_0.0: +6.70
- cond_ppo_long_0.05: +6.66
- cond_ppo_long_0.1: +6.65
- cond_ppo_long_0.15: +6.65
- cond_ppo_long_0.25: +6.67
- cond_ppo_long_0.35: +6.57
- cond_ppo_long_0.5: +6.55
- cond_ppo_long_0.75: +6.59
- cond_ppo_long_1.0: +6.48
- cond_ppo_long_1.5: +6.41
- cond_ppo_long_2.0: +6.34
- cond_ppo_long_3.0: +6.26

## Spearman correlation between λ and fraction read (per seed)

- ppo: -0.993, -0.084
- reinforce: 0.434, -0.077
- ppo_long: -0.958, -1.000
