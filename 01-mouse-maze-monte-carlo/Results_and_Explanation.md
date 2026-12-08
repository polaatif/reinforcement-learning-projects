# Assignment 2: Mouse Maze with the Incremental Mean

## Files
- `maze_incremental_mean.py`: the game and the agent (run with `python maze_incremental_mean.py`)
- `run_output.txt`: full output of the run used for the slides
- `cumulative_reward.png`: reward per episode and episode length
- `Assignment2_Mouse_Maze_Incremental_Mean.pptx`: presentation

## Game
A 5×5 maze. The mouse starts on tile 0 (top-left) and has to reach the cheese on tile 24.
- **States:** 25 tiles, numbered `row × 5 + column`. 4 of them are walls, so 21 are real states.
- **Actions:** 0 LEFT, 1 DOWN, 2 RIGHT, 3 UP.
- **Transitions:** deterministic. A move into a wall or the edge keeps the mouse where it is.
- **Rewards:** −1 per step, −20 for a trap (ends the episode), +20 for the cheese (ends the episode).
- **Time limit:** an episode is cut after 50 steps.

## Method
The agent plays a complete episode with ε-greedy. Then it computes the return G from the end
of the episode with γ = 0.9. For the first visit of each (state, action) pair, it updates:

```
N(s,a) = N(s,a) + 1
Q(s,a) = Q(s,a) + (1 / N(s,a)) * (G - Q(s,a))
```

ε starts at 1.0, is multiplied by 0.998 after each episode, and stops at 0.05. Training ran
for 2000 episodes.

## Results
- The average reward went from **−41.33** in the first 100 episodes to **12.08** in the last
  100. The best possible reward is +13.
- The learned policy goes right along the top row and then down the right column. That is
  8 steps, the shortest path. It gets reward +13 and never touches a trap.
- Every move into a trap has a Q-value of exactly −20. Values get higher closer to the
  cheese: Q(19, DOWN) = +20.
- Here are three real updates of Q(0, RIGHT): −10.3434, then −13.1241, then −12.4475. This
  is the same as the plain average of the three returns, which shows the incremental formula
  is correct.

## Learning curve
- **Episodes 1–350:** ε is high and many pairs are still untried, so the mouse often wanders
  until the 50-step limit or steps on a trap.
- **Episodes 350–1000:** the returns of good actions add up. The reward climbs and the
  episodes get shorter.
- **Episodes 1000–2000:** the reward stays close to +13. The small dips come from the 5% of
  random actions that ε-greedy keeps.
