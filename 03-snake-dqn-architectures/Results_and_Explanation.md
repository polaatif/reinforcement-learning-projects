# Assignment 4: Snake with DQN, four neural architectures

## How to run

```
pip install torch numpy matplotlib
python snake_dqn_architectures.py
```

One run trains all four networks (about 17 minutes on a laptop CPU, most of it the CNN) and writes `run_output.txt`, `results.csv` and the plots.

## Setup

- Game: Snake on a 10 x 10 board. The snake starts with length 3 in the middle, moving right.
- Actions (3, relative to the head): STRAIGHT, TURN RIGHT, TURN LEFT.
- Rewards: +10 for an apple, -10 for a crash, -0.1 for every other move. The episode is stopped after 100 moves without an apple.
- Algorithm: DQN with experience replay (50,000 moves, batch 64) and a target network (synced every 500 moves). gamma = 0.9, Adam lr = 0.001, epsilon from 1.0 down to 0.01 (x0.99 per episode).
- Every network gets the same seed, the same hyper-parameters and 500 training episodes. Only the network changes.

| Architecture | Input | Layers | Parameters |
|---|---|---|---|
| Simple MLP | 11 features | 11 -> 16 ReLU -> 3 | 243 |
| Deep MLP | 11 features | 11 -> 128 -> 128 -> 64 (ReLU) -> 3 | 26,499 |
| Dueling MLP | 11 features | 11 -> 128 ReLU, then V: 64 -> 1 and A: 64 -> 3, Q = V + A - mean(A) | 18,308 |
| CNN | 3 x 10 x 10 board image | Conv 3x3 (16) -> Conv 3x3 (32) -> Dense 128 -> 3 | 415,203 |

## Results (100 greedy test games, seed 123)

| Architecture | Train time | Reward, first 100 ep. | Reward, last 100 ep. | Avg apples | Best game | Avg reward |
|---|---|---|---|---|---|---|
| Simple MLP | 50 s | -10.03 | 127.94 | 18.22 | 39 | 159.42 |
| Deep MLP | 93 s | -2.53 | 141.30 | **22.07** | 51 | 194.75 |
| Dueling MLP | 93 s | -4.29 | 134.37 | 18.78 | 38 | 164.71 |
| CNN | 779 s | -10.43 | 1.59 | 1.32 | 5 | 1.31 |
| Random play | - | - | - | 0.22 | - | -9.69 |

## What the results say

The Deep MLP is the best network. It eats 22 apples per game on average, about 4 more than the Simple MLP, and its reward curve starts going up around episode 100, when the Simple MLP is still crashing almost every game. The Simple MLP still learns a good policy with only 243 weights. It just needs about 100 more episodes to get there.

The Dueling network learned as fast as the Deep MLP during training (the two curves are almost on top of each other until episode 400), but in the greedy test it scored 18.8, close to the Simple MLP.

The CNN is the interesting case. It has the most parameters and took 13 minutes to train, but after 500 episodes it eats only 1.3 apples per game. That is better than random (0.22) but far behind the MLPs. The reason is the input, not the network size. The MLPs get 11 features that already say "danger on the left" or "apple is up", while the CNN only sees pixels and has to work out walls, body and apple direction by itself. That needs many more episodes than 500.

The policy maps (`policy_maps.png`) show the same thing. For every apple position, the three MLPs send the snake towards the apple in a clean pattern (apple above -> turn left, apple below -> turn right, apple in front -> straight). The CNN's arrows are mostly right but noisy.

## Files

- `snake_dqn_architectures.py`: game, four networks, DQN agent, training, evaluation, plots
- `run_output.txt`: full console output of the run used for the slides
- `results.csv`: comparison table
- `reward_comparison.png`: cumulative reward per episode, all four networks (moving average)
- `reward_per_architecture.png`: raw cumulative reward per episode for each network
- `apples_comparison.png`: apples eaten per episode during training
- `evaluation_bar.png`: average apples in the greedy test
- `policy_maps.png`: learned policy of each network
- `Assignment4_Snake_DQN_Architectures.pptx`: presentation
