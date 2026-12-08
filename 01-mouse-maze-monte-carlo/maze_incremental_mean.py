import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# STEP 1: CONFIGURATION
# ============================================================

SEED = 42
TRAINING_EPISODES = 2000
MAX_STEPS = 50

GAMMA = 0.9
INITIAL_EPSILON = 1.0
EPSILON_DECAY = 0.998
MIN_EPSILON = 0.05

# Rewards
STEP_REWARD = -1
TRAP_REWARD = -20
CHEESE_REWARD = 20

# Pair used to print a real incremental mean example: (state 0, RIGHT)
EXAMPLE_STATE = 0
EXAMPLE_ACTION = 2

ACTIONS = {
    0: "LEFT",
    1: "DOWN",
    2: "RIGHT",
    3: "UP"
}

ARROWS = {
    0: "<",
    1: "v",
    2: ">",
    3: "^"
}

# How each action changes (row, col)
MOVES = {
    0: (0, -1),
    1: (1, 0),
    2: (0, 1),
    3: (-1, 0)
}

# S = start, . = floor, # = wall, T = trap, G = cheese (goal)
LAYOUT = [
    "S....",
    ".##T.",
    "...#.",
    ".T...",
    "..#.G"
]


# ============================================================
# STEP 2: GAME ENVIRONMENT (MOUSE MAZE)
# ============================================================

class MouseMaze:

    def __init__(self, layout):

        self.layout = layout
        self.n_rows = len(layout)
        self.n_cols = len(layout[0])

        self.num_states = self.n_rows * self.n_cols
        self.num_actions = len(ACTIONS)

        # Find the start tile
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                if layout[r][c] == "S":
                    self.start_state = self.to_state(r, c)

        self.state = self.start_state
        self.steps = 0

    def to_state(self, row, col):
        return row * self.n_cols + col

    def to_row_col(self, state):
        return state // self.n_cols, state % self.n_cols

    def tile(self, state):
        row, col = self.to_row_col(state)
        return self.layout[row][col]

    # --------------------------------------------------------
    # Reset: mouse goes back to the start tile
    # --------------------------------------------------------

    def reset(self):

        self.state = self.start_state
        self.steps = 0

        return self.state

    # --------------------------------------------------------
    # Transition rules + reward function
    # --------------------------------------------------------

    def step(self, action):

        row, col = self.to_row_col(self.state)
        d_row, d_col = MOVES[action]

        new_row = row + d_row
        new_col = col + d_col

        # Moving outside the maze or into a wall -> stay in place
        if (
            new_row < 0 or new_row >= self.n_rows
            or new_col < 0 or new_col >= self.n_cols
            or self.layout[new_row][new_col] == "#"
        ):
            new_row, new_col = row, col

        next_state = self.to_state(new_row, new_col)
        tile = self.layout[new_row][new_col]

        self.steps += 1

        if tile == "G":
            reward = CHEESE_REWARD
            terminated = True
        elif tile == "T":
            reward = TRAP_REWARD
            terminated = True
        else:
            reward = STEP_REWARD
            terminated = False

        # Episode is cut if the mouse is lost for too long
        truncated = self.steps >= MAX_STEPS

        self.state = next_state

        return next_state, reward, terminated, truncated

    # --------------------------------------------------------
    # Print the maze with the mouse position
    # --------------------------------------------------------

    def render(self):

        for r in range(self.n_rows):
            line = ""
            for c in range(self.n_cols):
                if self.to_state(r, c) == self.state:
                    line += "M "
                else:
                    line += self.layout[r][c] + " "
            print(line)
        print()


# ============================================================
# STEP 3: INCREMENTAL MEAN AGENT
# ============================================================

class IncrementalMeanAgent:

    def __init__(self, env, seed=SEED):

        self.env = env
        self.num_states = env.num_states
        self.num_actions = env.num_actions

        self.gamma = GAMMA
        self.epsilon = INITIAL_EPSILON

        self.rng = np.random.default_rng(seed)

        # Action-value function Q(s,a) starts at zero
        self.Q = np.zeros(
            (self.num_states, self.num_actions)
        )

        # Visit counter N(s,a) starts at zero
        self.N = np.zeros(
            (self.num_states, self.num_actions), dtype=int
        )

        # Keep the first updates of the example pair to show them later
        self.example_updates = []

    # --------------------------------------------------------
    # Epsilon-greedy action selection
    # --------------------------------------------------------

    def choose_action(self, state, explore=True):

        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))

        # Greedy action with random tie-breaking
        best_value = np.max(self.Q[state])
        best_actions = np.flatnonzero(
            np.isclose(self.Q[state], best_value)
        )

        return int(self.rng.choice(best_actions))

    # --------------------------------------------------------
    # Generate one complete episode
    # --------------------------------------------------------

    def generate_episode(self, explore=True, show_steps=False):

        state = self.env.reset()
        episode = []
        done = False

        while not done:

            action = self.choose_action(state, explore)

            next_state, reward, terminated, truncated = (
                self.env.step(action)
            )

            done = terminated or truncated

            episode.append(
                (state, action, reward)
            )

            if show_steps:
                print(
                    f"Step {len(episode) - 1:02d}: "
                    f"state={state:2d} | "
                    f"action={ACTIONS[action]:5s} | "
                    f"reward={reward:3d} | "
                    f"next_state={next_state:2d} | "
                    f"done={done}"
                )

            state = next_state

        return episode

    # --------------------------------------------------------
    # Update Q with the incremental mean
    # --------------------------------------------------------

    def update(self, episode):

        # 1. Return G_t for every step, starting from the end
        G = 0.0
        returns = [0.0] * len(episode)

        for t in range(len(episode) - 1, -1, -1):
            reward = episode[t][2]
            G = reward + self.gamma * G
            returns[t] = G

        # 2. Eligible pairs = first visit of each (state, action)
        visited_pairs = set()

        for t, (state, action, _) in enumerate(episode):

            pair = (state, action)

            if pair in visited_pairs:
                continue

            visited_pairs.add(pair)

            G = returns[t]

            # 3. Incremental mean:
            #    N(s,a) = N(s,a) + 1
            #    Q(s,a) = Q(s,a) + (1 / N(s,a)) * (G - Q(s,a))
            old_q = self.Q[state, action]

            self.N[state, action] += 1
            n = self.N[state, action]

            self.Q[state, action] = old_q + (1 / n) * (G - old_q)

            # Save a few updates for the numerical example
            if (
                state == EXAMPLE_STATE
                and action == EXAMPLE_ACTION
                and len(self.example_updates) < 3
            ):
                self.example_updates.append(
                    (n, G, old_q, self.Q[state, action])
                )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    def train(self, num_episodes):

        print("\n" + "=" * 60)
        print("STEP 4: TRAINING WITH THE INCREMENTAL MEAN")
        print("=" * 60)

        episode_rewards = []
        episode_lengths = []

        for episode_number in range(1, num_episodes + 1):

            # Print the steps of the first episode only
            show = episode_number == 1

            if show:
                print(f"\nTraining episode {episode_number}")

            episode = self.generate_episode(
                explore=True,
                show_steps=show
            )

            self.update(episode)

            total_reward = sum(step[2] for step in episode)
            episode_rewards.append(total_reward)
            episode_lengths.append(len(episode))

            # Reduce exploration over time
            self.epsilon = max(
                MIN_EPSILON,
                self.epsilon * EPSILON_DECAY
            )

            if episode_number % 250 == 0 or episode_number == 1:
                print(
                    f"Episode {episode_number:4d}/{num_episodes} | "
                    f"epsilon={self.epsilon:.3f} | "
                    f"steps={len(episode):2d} | "
                    f"reward={total_reward}"
                )

        print("\nTraining finished!")

        return episode_rewards, episode_lengths


# ============================================================
# STEP 5: DISPLAY RESULTS
# ============================================================

def print_Q(env, Q, N):

    print("\nSTEP 5A: FINAL Q-VALUES")
    print("(walls are skipped, '-' = pair never visited)\n")

    print(
        f"{'State':>5} {'Tile':>4} "
        f"{'LEFT':>8} {'DOWN':>8} {'RIGHT':>8} {'UP':>8}"
    )

    for state in range(env.num_states):

        tile = env.tile(state)

        if tile == "#":
            continue

        line = f"{state:>5} {tile:>4} "

        for action in range(env.num_actions):
            if N[state, action] == 0:
                line += f"{'-':>8} "
            else:
                line += f"{Q[state, action]:>8.3f} "

        print(line)


def print_policy(env, Q, N):

    print("\nSTEP 5B: LEARNED POLICY")

    for r in range(env.n_rows):

        line = ""

        for c in range(env.n_cols):

            state = env.to_state(r, c)
            tile = env.tile(state)

            if tile in "#TG":
                line += tile + " "
            elif N[state].sum() == 0:
                line += "? "
            else:
                line += ARROWS[int(np.argmax(Q[state]))] + " "

        print(line)

    print("\nLegend: < LEFT | v DOWN | > RIGHT | ^ UP")
    print("        # wall | T trap | G cheese | ? never visited")


def print_numerical_example(agent):

    print("\nSTEP 5C: INCREMENTAL MEAN EXAMPLE FROM TRAINING")
    print(
        f"Pair (state {EXAMPLE_STATE}, {ACTIONS[EXAMPLE_ACTION]}), "
        f"first three updates:\n"
    )

    for n, G, old_q, new_q in agent.example_updates:
        print(
            f"n={n}: Q = {old_q:.4f} + (1/{n}) * "
            f"({G:.4f} - ({old_q:.4f})) = {new_q:.4f}"
        )


# ============================================================
# STEP 6: PLOT CUMULATIVE REWARD
# ============================================================

def plot_results(episode_rewards, episode_lengths, filename):

    window = 50

    moving_avg = np.convolve(
        episode_rewards,
        np.ones(window) / window,
        mode="valid"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].plot(episode_rewards, alpha=0.3, label="Reward per episode")
    axes[0].plot(
        range(window - 1, len(episode_rewards)),
        moving_avg,
        color="red",
        label=f"Moving average ({window} episodes)"
    )
    axes[0].axhline(13, color="green", linestyle="--",
                    label="Best possible (+13)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Cumulative reward")
    axes[0].set_title("Cumulative Reward per Episode")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(episode_lengths, alpha=0.5, color="purple")
    axes[1].axhline(8, color="green", linestyle="--",
                    label="Shortest path (8 steps)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Steps")
    axes[1].set_title("Episode Length")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    print(f"\nPlot saved to {filename}")
    plt.show()


# ============================================================
# STEP 7: PLAY THE FINAL GAME WITH THE LEARNED POLICY
# ============================================================

def play_final_game(env, agent):

    print("\n" + "=" * 60)
    print("STEP 7: FINAL GAME (GREEDY POLICY)")
    print("=" * 60)

    state = env.reset()
    env.render()

    total_reward = 0
    done = False

    while not done:

        action = agent.choose_action(state, explore=False)

        next_state, reward, terminated, truncated = env.step(action)

        done = terminated or truncated
        total_reward += reward

        print(
            f"state={state:2d} | action={ACTIONS[action]:5s} | "
            f"next_state={next_state:2d} | reward={reward}"
        )
        env.render()

        state = next_state

    if env.tile(state) == "G":
        print("SUCCESS! The mouse found the cheese.")
    else:
        print("The mouse did not reach the cheese.")

    print("Total reward:", total_reward)
    print("Steps:", env.steps)


# ============================================================
# STEP 8: RUN ALL STEPS
# ============================================================

def main():

    print("=" * 60)
    print("MOUSE MAZE - INCREMENTAL MEAN (MONTE CARLO)")
    print("=" * 60)

    print("\nSTEP 1: Creating environment")

    env = MouseMaze(LAYOUT)

    print("States:", env.num_states)
    print("Actions:", env.num_actions)
    print("Start state:", env.start_state)
    env.render()

    print("STEP 2-3: Creating agent (Q = 0, N = 0)")

    agent = IncrementalMeanAgent(env, seed=SEED)

    # STEP 4
    episode_rewards, episode_lengths = agent.train(
        TRAINING_EPISODES
    )

    # STEP 5
    print_Q(env, agent.Q, agent.N)
    print_policy(env, agent.Q, agent.N)
    print_numerical_example(agent)

    print("\nAverage reward, first 100 episodes:",
          round(np.mean(episode_rewards[:100]), 2))
    print("Average reward, last 100 episodes: ",
          round(np.mean(episode_rewards[-100:]), 2))

    # STEP 6
    plot_results(
        episode_rewards,
        episode_lengths,
        "cumulative_reward.png"
    )

    # STEP 7
    play_final_game(env, agent)


if __name__ == "__main__":
    main()
