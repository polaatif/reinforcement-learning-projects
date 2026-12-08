# Assignment 3: Snakes & Ladders with First-Visit Monte Carlo Control

## Files
- `snakes_ladders_first_visit_mc.py`: the game and the agent (run with `python snakes_ladders_first_visit_mc.py`)
- `run_output.txt`: full output of the run used for the slides
- `cumulative_reward.png`: reward per game and number of turns per game
- `Assignment3_Snakes_Ladders_First_Visit_MC.pptx`: presentation

## Game
Snakes & Ladders on squares 0 to 24. Every game starts on square 0, and the player must
land exactly on square 24. Each turn the player decides which die to roll.
- **States:** the square the token is on. The token never stays on a ladder bottom (3, 9) or a
  snake head (14, 19, 22), and 24 is terminal, so 19 squares need a decision.
- **Actions:** 0 = SHORT die (faces 1–3), 1 = LONG die (faces 1–6).
- **Transitions:**
  - Next square = square + roll.
  - Ladders: 3 → 11 and 9 → 17.
  - Snakes: 14 → 4, 19 → 7 and 22 → 12.
  - A roll past 24 leaves the token where it is.
  - A game is cut after 50 turns.
- **Rewards:** −1 per turn, −5 for landing on a snake, +20 for landing exactly on 24.
- **Discount:** γ = 0.9, with the same rewards for the whole training.

## Method
1. Play a complete game with ε-greedy and store every (state, action, reward).
2. Compute G backwards from the end of the game: `G = r + 0.9 * G`.
3. Find the first time each (square, die) pair appears. Later appearances in the same game
   are ignored.
4. Add that first-visit return to the pair's list. Q(s,a) is the average of the list.
5. Policy improvement: in every visited square, the policy becomes the die with the higher Q.
   Ties are broken at random.
6. ε starts at 1.0, is multiplied by 0.998 after each game, and stops at 0.05. Training ran
   for 2000 games.

## Example with a repeated pair
The program prints one fixed game. The token reaches square 4 and rolls the LONG die, then a
snake on 14 sends it back to 4, and it rolls the LONG die again. The pair (4, LONG) appears at
t = 2 (G = 6.0830) and at t = 4 (G = 14.3000). First-visit uses only 6.0830, so 6 pairs are
updated. Every-visit would average both returns, giving 10.1915.

## Results
- The average reward went from **−6.51** in the first 100 games to **1.49** in the last 100.
  Games also got shorter, from about 19 turns to about 13.
- Learned policy:
  - SHORT on square 0, because it reaches the ladder on 3 with chance 1/3 (LONG: 1/6).
  - LONG through most of the middle of the board.
  - SHORT on 21 and 23, so it can land exactly on 24.
- Because the dice are random, the program also tests the policy in 1000 games:

| Policy | Average reward per game |
|---|---|
| learned policy | **+1.83** |
| always LONG | −1.28 |
| always SHORT | −18.16 |

- Q(0, SHORT) = −3.506 is the average of 1727 first-visit returns. The first three returns
  (7.7147, 9.683 and 2.914) came from lucky games, so the long-run average is much lower.
  It is still better than Q(0, LONG) = −4.901.
- A single game is mostly luck. The final greedy game in `run_output.txt` took 19 turns
  (reward −14), so the policy is judged by the 1000-game averages.

## Learning curve
- **Games 1–400:** ε is high and the die is chosen almost at random. The token often lands on
  snakes, and a game takes about 18–20 turns.
- **Games 400–1000:** the better die is chosen more often. The moving average climbs above 0
  and games get shorter.
- **Games 1000–2000:** the average reward is about +1.5 and a game takes about 13 turns. Single
  games still vary a lot because the dice stay random.
