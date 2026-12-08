# Reinforcement Learning Projects

Four reinforcement learning agents built from scratch in Python. Each folder contains the code, the full run log, result plots, a results write-up, and the presentation.

| # | Project | Method | Highlights |
|---|---|---|---|
| 01 | [Mouse Maze](01-mouse-maze-monte-carlo/) | First-visit Monte Carlo with incremental-mean Q updates, ε-greedy with decay | 5×5 grid with walls and traps; the learned greedy policy reaches the cheese |
| 02 | [Snakes & Ladders](02-snakes-ladders-mc-control/) | First-visit Monte Carlo control (choose a 1–3 die or a 1–6 die each turn) | Learned policy averages **+1.83** reward over 1,000 test games vs **−1.28** for the best fixed strategy |
| 03 | [Snake with DQN](03-snake-dqn-architectures/) | Deep Q-Network (PyTorch): experience replay + target network | Controlled comparison of 4 architectures (Simple MLP, Deep MLP, Dueling MLP, CNN) |
| 04 | [Smart Thermostat](04-smart-thermostat-q-learning/) | Tabular Q-learning | Smart room temperature control: learns when to switch the heater on or off (3 states, 2 actions) |

## DQN architecture comparison (Snake, 10×10 board, 500 episodes each)

Same seed, same hyper-parameters; only the network changes.

| Architecture | Parameters | Mean apples (eval) | Max apples | Mean reward |
|---|---:|---:|---:|---:|
| Simple MLP | 243 | 18.2 | 39 | 159.4 |
| **Deep MLP** | 26,499 | **22.1** | **51** | **194.8** |
| Dueling MLP | 18,308 | 18.8 | 38 | 164.7 |
| CNN (raw grid) | 415,203 | 1.3 | 5 | 1.3 |
| Random play | 0 | 0.2 | – | −9.7 |

Finding: with 500 episodes, compact engineered features (11 inputs) beat learning from raw pixels. The CNN had ~1,700× more parameters than the simple MLP and had not converged yet.

## Run

```bash
pip install numpy matplotlib torch
python 01-mouse-maze-monte-carlo/maze_incremental_mean.py
python 02-snakes-ladders-mc-control/snakes_ladders_first_visit_mc.py
python 03-snake-dqn-architectures/snake_dqn_architectures.py   # ~17 min on CPU
```

`tools/` holds the python-pptx scripts that generate the presentation decks from the results.

## Tech stack

Python · NumPy · PyTorch · Matplotlib · Jupyter · python-pptx

---
Reinforcement Learning course, Helwan National University. Author: **Pola Atif**.
