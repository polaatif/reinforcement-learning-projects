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
TURN_REWARD = -1
SNAKE_REWARD = -5
FINISH_REWARD = 20

# The player chooses which die to roll
ACTIONS = {
    0: "SHORT",    # die with faces 1-3
    1: "LONG"      # die with faces 1-6
}

DICE = {
    0: [1, 2, 3],
    1: [1, 2, 3, 4, 5, 6]
}

LETTERS = {
    0: "S",
    1: "L"
}

# Board: squares 0 to 24, start on 0, finish exactly on 24
FINAL_SQUARE = 24

LADDERS = {
    3: 11,
    9: 17
}

SNAKES = {
    14: 4,
    19: 7,
    22: 12
}


# ============================================================
# STEP 2: GAME ENVIRONMENT (SNAKES AND LADDERS)
# ============================================================

class SnakesAndLadders:

    def __init__(self, seed=SEED):

        self.num_states = FINAL_SQUARE + 1
        self.num_actions = len(ACTIONS)

        self.start_state = 0
        self.rng = np.random.default_rng(seed)

        self.state = self.start_state
        self.steps = 0

    # Squares where the player can actually stand
    # (the bottom of a ladder or the head of a snake moves you away)
    def is_playable(self, square):
        return (
            square not in LADDERS
            and square not in SNAKES
            and square != FINAL_SQUARE
        )

    # --------------------------------------------------------
    # Reset: player goes back to square 0
    # --------------------------------------------------------

    def reset(self):

        self.state = self.start_state
        self.steps = 0

        return self.state

    # --------------------------------------------------------
    # Transition rules + reward function
    # --------------------------------------------------------

    def step(self, action, roll=None):

        # Roll the chosen die (a fixed roll can be given for the example)
        if roll is None:
            roll = int(self.rng.choice(DICE[action]))

        target = self.state + roll

        # Must land exactly on the final square, otherwise stay
        if target > FINAL_SQUARE:
            target = self.state

        reward = TURN_REWARD

        if target in LADDERS:
            target = LADDERS[target]

        elif target in SNAKES:
            target = SNAKES[target]
            reward = SNAKE_REWARD

        terminated = target == FINAL_SQUARE

        if terminated:
            reward = FINISH_REWARD

        self.steps += 1

        # Episode is cut if the game takes too long
        truncated = self.steps >= MAX_STEPS

        self.state = target

        return target, reward, terminated, truncated, roll

    # --------------------------------------------------------
    # Print the board as one line with the player position
    # --------------------------------------------------------

    def render(self):

        line = ""

        for square in range(self.num_states):
            if square == self.state:
                line += "[P]"
            elif square in LADDERS:
                line += " H "
            elif square in SNAKES:
                line += " ~ "
            else:
                line += f"{square:^3}"

        print(line)


# ============================================================
# STEP 3: FIRST-VISIT MONTE CARLO CONTROL AGENT
# ============================================================

class FirstVisitMonteCarlo:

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

        # Return list for every (state, action) pair
        self.returns = {
            (s, a): []
            for s in range(self.num_states)
            for a in range(self.num_actions)
        }

        # Random initial policy
        self.policy = self.rng.integers(
            0, self.num_actions, size=self.num_states
        )

    # --------------------------------------------------------
    # Epsilon-greedy: random action with probability epsilon,
    # otherwise the action of the current policy
    # --------------------------------------------------------

    def choose_action(self, state, explore=True):

        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.num_actions))

        return int(self.policy[state])

    # --------------------------------------------------------
    # Generate one complete episode and store (s, a, r)
    # --------------------------------------------------------

    def generate_episode(self, explore=True, show_steps=False):

        state = self.env.reset()
        episode = []
        done = False

        while not done:

            action = self.choose_action(state, explore)

            next_state, reward, terminated, truncated, roll = (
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
                    f"roll={roll} | "
                    f"reward={reward:3d} | "
                    f"next_state={next_state:2d} | "
                    f"done={done}"
                )

            state = next_state

        return episode

    # --------------------------------------------------------
    # First-visit update + policy improvement
    # --------------------------------------------------------

    def update(self, episode):

        # 1. Discounted return G_t, starting from the end of the episode
        G = 0.0
        G_list = [0.0] * len(episode)

        for t in range(len(episode) - 1, -1, -1):
            reward = episode[t][2]
            G = reward + self.gamma * G
            G_list[t] = G

        # 2. Find the first time each (state, action) pair appears
        first_visit = {}

        for t, (state, action, _) in enumerate(episode):
            pair = (state, action)
            if pair not in first_visit:
                first_visit[pair] = t

        # 3. Use only the first visit, later ones are ignored
        for pair, t in first_visit.items():

            state, action = pair

            self.returns[pair].append(G_list[t])

            # Q(s,a) = average of all first-visit returns
            self.Q[state, action] = np.mean(self.returns[pair])

        # 4. Policy improvement: greedy action in every visited state
        for state in set(s for s, _ in first_visit):

            best_value = np.max(self.Q[state])
            best_actions = np.flatnonzero(
                np.isclose(self.Q[state], best_value)
            )

            self.policy[state] = int(self.rng.choice(best_actions))

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    def train(self, num_episodes):

        print("\n" + "=" * 60)
        print("STEP 4: FIRST-VISIT MONTE CARLO TRAINING")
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
# STEP 5: NUMERICAL EXAMPLE (REPEATED PAIR)
# ============================================================

def first_visit_example(env):

    print("\n" + "=" * 60)
    print("STEP 5: FIRST-VISIT EXAMPLE WITH A REPEATED PAIR")
    print("=" * 60)

    # Fixed (action, roll) pairs: a snake sends the player back to
    # square 4, so the pair (4, LONG) appears twice in the same episode
    moves = [(0, 2), (1, 2), (1, 6), (1, 4), (1, 5), (1, 4), (0, 3)]

    state = env.reset()
    episode = []

    for action, roll in moves:
        next_state, reward, terminated, truncated, _ = env.step(action, roll)
        episode.append((state, action, reward, roll, next_state))
        state = next_state
        if terminated or truncated:
            break

    # Returns from the end
    G = 0.0
    G_list = [0.0] * len(episode)
    for t in range(len(episode) - 1, -1, -1):
        G = episode[t][2] + GAMMA * G
        G_list[t] = G

    print(f"\n{'t':>2} {'State':>5} {'Action':>6} {'Roll':>4} {'Next':>4} "
          f"{'Reward':>6} {'G':>9}  First visit?")

    seen = set()

    for t, (s, a, r, roll, s2) in enumerate(episode):

        pair = (s, a)

        if pair in seen:
            note = "No  -> ignored"
        else:
            note = "Yes -> used"
            seen.add(pair)

        print(f"{t:>2} {s:>5} {ACTIONS[a]:>6} {roll:>4} {s2:>4} {r:>6} "
              f"{G_list[t]:>9.4f}  {note}")


# ============================================================
# STEP 6: DISPLAY RESULTS
# ============================================================

def print_Q(env, agent):

    print("\nSTEP 6A: FINAL Q-VALUES")
    print("(only squares where the player can stand, '-' = never visited)\n")

    print(f"{'State':>5} {'SHORT':>8} {'LONG':>8}")

    for state in range(env.num_states):

        if not env.is_playable(state):
            continue

        line = f"{state:>5} "

        for action in range(env.num_actions):
            if len(agent.returns[(state, action)]) == 0:
                line += f"{'-':>8} "
            else:
                line += f"{agent.Q[state, action]:>8.3f} "

        print(line)


def print_policy(env, agent):

    print("\nSTEP 6B: LEARNED POLICY")

    squares = ""
    choices = ""

    for state in range(env.num_states):

        visits = sum(
            len(agent.returns[(state, a)])
            for a in range(env.num_actions)
        )

        squares += f"{state:>3}"

        if state == FINAL_SQUARE:
            choices += "  F"
        elif state in LADDERS:
            choices += "  H"
        elif state in SNAKES:
            choices += "  ~"
        elif visits == 0:
            choices += "  ?"
        else:
            choices += "  " + LETTERS[int(agent.policy[state])]

    print("square:" + squares)
    print("action:" + choices)

    print("\nLegend: S = SHORT die (1-3) | L = LONG die (1-6)")
    print("        H = ladder | ~ = snake | F = finish | ? never visited")


def print_q_average_example(agent):

    print("\nSTEP 6C: Q AS AN AVERAGE OF RETURNS")

    pair = (0, 0)
    first_three = agent.returns[pair][:3]

    print(f"First three first-visit returns of (state 0, SHORT): "
          f"{[round(g, 4) for g in first_three]}")
    print(f"Average of these three = {np.mean(first_three):.4f}")
    print(f"Final Q(0, SHORT) = average of "
          f"{len(agent.returns[pair])} returns = {agent.Q[pair]:.4f}")


# ============================================================
# STEP 7: PLOT CUMULATIVE REWARD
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
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Cumulative reward")
    axes[0].set_title("Cumulative Reward per Episode")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    length_avg = np.convolve(
        episode_lengths,
        np.ones(window) / window,
        mode="valid"
    )

    axes[1].plot(episode_lengths, alpha=0.3, color="purple",
                 label="Turns per episode")
    axes[1].plot(range(window - 1, len(episode_lengths)), length_avg,
                 color="black", label=f"Moving average ({window} episodes)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Turns")
    axes[1].set_title("Episode Length")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    print(f"\nPlot saved to {filename}")
    plt.show()


# ============================================================
# STEP 8: PLAY THE FINAL GAME WITH THE LEARNED POLICY
# ============================================================

def play_final_game(env, agent):

    print("\n" + "=" * 60)
    print("STEP 8: FINAL GAME (GREEDY POLICY)")
    print("=" * 60)

    state = env.reset()
    env.render()

    total_reward = 0
    done = False

    while not done:

        action = agent.choose_action(state, explore=False)

        next_state, reward, terminated, truncated, roll = env.step(action)

        done = terminated or truncated
        total_reward += reward

        print(
            f"state={state:2d} | action={ACTIONS[action]:5s} | "
            f"roll={roll} | next_state={next_state:2d} | reward={reward}"
        )
        env.render()

        state = next_state

    if state == FINAL_SQUARE:
        print("SUCCESS! The player reached square 24.")
    else:
        print("The player did not finish in time.")

    print("Total reward:", total_reward)
    print("Turns:", env.steps)


def compare_policies(env, agent, games=1000):

    # Dice are random, so one game is not enough to judge a policy
    print("\nAverage reward over", games, "test games:")

    tests = {
        "learned policy": lambda s: int(agent.policy[s]),
        "always SHORT": lambda s: 0,
        "always LONG": lambda s: 1
    }

    for name, rule in tests.items():

        total = 0

        for _ in range(games):
            state = env.reset()
            done = False
            while not done:
                state, reward, terminated, truncated, _ = env.step(rule(state))
                total += reward
                done = terminated or truncated

        print(f"  {name:<15} {total / games:7.2f}")


# ============================================================
# STEP 9: RUN ALL STEPS
# ============================================================

def main():

    print("=" * 60)
    print("SNAKES AND LADDERS - FIRST-VISIT MONTE CARLO CONTROL")
    print("=" * 60)

    print("\nSTEP 1: Creating environment")

    env = SnakesAndLadders(seed=SEED)

    print("States:", env.num_states)
    print("Actions:", env.num_actions)
    print("Start state:", env.start_state)
    env.render()

    print("\nSTEP 2-3: Creating agent (Q = 0, empty return lists)")

    agent = FirstVisitMonteCarlo(env, seed=SEED)

    # STEP 4
    episode_rewards, episode_lengths = agent.train(
        TRAINING_EPISODES
    )

    # STEP 5
    first_visit_example(env)

    # STEP 6
    print_Q(env, agent)
    print_policy(env, agent)
    print_q_average_example(agent)

    print("\nAverage reward, first 100 episodes:",
          round(np.mean(episode_rewards[:100]), 2))
    print("Average reward, last 100 episodes: ",
          round(np.mean(episode_rewards[-100:]), 2))

    # STEP 7
    plot_results(
        episode_rewards,
        episode_lengths,
        "cumulative_reward.png"
    )

    # STEP 8
    play_final_game(env, agent)
    compare_policies(env, agent)


if __name__ == "__main__":
    main()
