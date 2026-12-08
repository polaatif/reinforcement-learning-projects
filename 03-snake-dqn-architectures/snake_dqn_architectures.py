import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ============================================================
# STEP 1: CONFIGURATION
# ============================================================

SEED = 7
GRID = 10                 # the board is GRID x GRID
EPISODES = 500            # training episodes for every architecture
MAX_STEPS = 1000          # hard limit for one episode
HUNGER_LIMIT = 100        # episode ends if no apple is eaten for 100 moves

# Rewards
APPLE_REWARD = 10
CRASH_REWARD = -10
STEP_REWARD = -0.1

# DQN hyper-parameters (same values for all networks, so the
# comparison is only about the architecture)
GAMMA = 0.9
LEARNING_RATE = 0.001
BATCH_SIZE = 64
BUFFER_SIZE = 50000
WARMUP = 500              # start learning after 500 stored moves
TARGET_UPDATE = 500       # copy main -> target network every 500 moves
EPSILON_START = 1.0
EPSILON_DECAY = 0.99      # multiplied after every episode
EPSILON_MIN = 0.01

EVAL_GAMES = 100

# Directions on the board (row change, col change), clockwise order
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1)
}
DIR_NAMES = {UP: "UP", RIGHT: "RIGHT", DOWN: "DOWN", LEFT: "LEFT"}

# Actions are relative to where the snake is looking
ACTIONS = {
    0: "STRAIGHT",
    1: "TURN RIGHT",
    2: "TURN LEFT"
}


# ============================================================
# STEP 2: GAME ENVIRONMENT (SNAKE)
# ============================================================

class SnakeGame:

    def __init__(self, seed=SEED):

        self.size = GRID
        self.num_actions = len(ACTIONS)
        self.rng = random.Random(seed)
        self.reset()

    # --------------------------------------------------------
    # Reset: snake of length 3 in the middle, looking right
    # --------------------------------------------------------

    def reset(self):

        mid = self.size // 2
        self.snake = [(mid, mid), (mid, mid - 1), (mid, mid - 2)]  # head first
        self.direction = RIGHT
        self.score = 0
        self.steps = 0
        self.hunger = 0
        self.place_apple()

        return self.snake[0]

    def place_apple(self):

        free = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in self.snake
        ]
        self.apple = self.rng.choice(free)

    # New direction after taking a relative action
    def turn(self, action):

        if action == 1:
            return (self.direction + 1) % 4     # turn right
        if action == 2:
            return (self.direction - 1) % 4     # turn left
        return self.direction                   # straight

    # True if the cell is a wall or part of the snake body
    def is_danger(self, cell):

        r, c = cell
        if r < 0 or r >= self.size or c < 0 or c >= self.size:
            return True
        # the last tail piece moves away on the next step, so it is safe
        return cell in self.snake[:-1]

    # --------------------------------------------------------
    # Transition rules + reward function
    # --------------------------------------------------------

    def step(self, action):

        self.direction = self.turn(action)
        dr, dc = MOVES[self.direction]
        head = self.snake[0]
        new_head = (head[0] + dr, head[1] + dc)

        self.steps += 1
        self.hunger += 1

        # 1) crash into a wall or into itself -> game over
        if self.is_danger(new_head):
            return CRASH_REWARD, True, False

        self.snake.insert(0, new_head)

        # 2) apple -> snake grows (tail is not removed)
        if new_head == self.apple:
            self.score += 1
            self.hunger = 0
            reward = APPLE_REWARD

            if len(self.snake) == self.size * self.size:
                return reward, True, False      # board is full, perfect game
            self.place_apple()

        # 3) normal move -> tail follows the head
        else:
            self.snake.pop()
            reward = STEP_REWARD

        # episode is cut if the snake is looping without eating
        truncated = self.hunger >= HUNGER_LIMIT or self.steps >= MAX_STEPS

        return reward, False, truncated

    # --------------------------------------------------------
    # State 1: 11 numbers for the MLP networks
    # --------------------------------------------------------

    def get_features(self):

        head = self.snake[0]

        def next_cell(direction):
            dr, dc = MOVES[direction]
            return (head[0] + dr, head[1] + dc)

        straight = self.direction
        right = (self.direction + 1) % 4
        left = (self.direction - 1) % 4

        features = [
            # is there danger one step ahead?
            self.is_danger(next_cell(straight)),
            self.is_danger(next_cell(right)),
            self.is_danger(next_cell(left)),

            # where is the snake looking (one-hot)
            self.direction == UP,
            self.direction == RIGHT,
            self.direction == DOWN,
            self.direction == LEFT,

            # where is the apple compared to the head
            self.apple[0] < head[0],   # apple is up
            self.apple[1] > head[1],   # apple is right
            self.apple[0] > head[0],   # apple is down
            self.apple[1] < head[1],   # apple is left
        ]

        return np.array(features, dtype=np.float32)

    # --------------------------------------------------------
    # State 2: the board as a 3-channel image for the CNN
    # channel 0 = body, channel 1 = head, channel 2 = apple
    # --------------------------------------------------------

    def get_grid(self):

        board = np.zeros((3, self.size, self.size), dtype=np.float32)

        for r, c in self.snake[1:]:
            board[0, r, c] = 1.0

        hr, hc = self.snake[0]
        board[1, hr, hc] = 1.0

        board[2, self.apple[0], self.apple[1]] = 1.0

        return board

    # --------------------------------------------------------
    # Print the board in the terminal
    # --------------------------------------------------------

    def render(self):

        print("+" + "-" * (2 * self.size) + "+")

        for r in range(self.size):
            line = "|"
            for c in range(self.size):
                if (r, c) == self.snake[0]:
                    line += "H "
                elif (r, c) in self.snake:
                    line += "o "
                elif (r, c) == self.apple:
                    line += "A "
                else:
                    line += ". "
            print(line + "|")

        print("+" + "-" * (2 * self.size) + "+")


# ============================================================
# STEP 3: THE FOUR NEURAL NETWORK ARCHITECTURES
# All of them output 3 Q-values: Q(s,STRAIGHT), Q(s,RIGHT), Q(s,LEFT)
# ============================================================

# A) Simple MLP: one small hidden layer (like the network in Section 8)
class SimpleMLP(nn.Module):

    def __init__(self, n_inputs, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 16),
            nn.ReLU(),
            nn.Linear(16, n_actions)
        )

    def forward(self, x):
        return self.net(x)


# B) Deep MLP: three hidden layers
class DeepMLP(nn.Module):

    def __init__(self, n_inputs, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )

    def forward(self, x):
        return self.net(x)


# C) Dueling network: shared layer, then a Value stream V(s)
# and an Advantage stream A(s,a).  Q = V + (A - mean(A))
class DuelingMLP(nn.Module):

    def __init__(self, n_inputs, n_actions):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(n_inputs, 128),
            nn.ReLU()
        )
        self.value = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )

    def forward(self, x):
        h = self.shared(x)
        v = self.value(h)
        a = self.advantage(h)
        return v + a - a.mean(dim=1, keepdim=True)


# D) CNN: looks at the whole board as an image (3 x 10 x 10)
class ConvNet(nn.Module):

    def __init__(self, n_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * GRID * GRID, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        return self.fc(self.conv(x))


# name -> (how to build the network, which state it reads)
ARCHITECTURES = {
    "Simple MLP": (lambda: SimpleMLP(11, 3), "features"),
    "Deep MLP": (lambda: DeepMLP(11, 3), "features"),
    "Dueling MLP": (lambda: DuelingMLP(11, 3), "features"),
    "CNN": (lambda: ConvNet(3), "grid"),
}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================
# STEP 4: DQN AGENT (experience replay + target network)
# ============================================================

class DQNAgent:

    def __init__(self, build_network, state_type):

        self.state_type = state_type
        self.num_actions = len(ACTIONS)

        self.main_network = build_network()
        self.target_network = build_network()
        self.update_target_network()

        self.optimizer = optim.Adam(
            self.main_network.parameters(), lr=LEARNING_RATE
        )
        self.loss_fn = nn.MSELoss()

        self.replay_buffer = deque(maxlen=BUFFER_SIZE)
        self.epsilon = EPSILON_START
        self.gamma = GAMMA
        self.time_step = 0
        self.losses = []

    def get_state(self, game):

        if self.state_type == "features":
            return game.get_features()
        return game.get_grid()

    def q_values(self, state):

        with torch.no_grad():
            x = torch.tensor(state).unsqueeze(0)
            return self.main_network(x)[0].numpy()

    # epsilon-greedy: random action with probability epsilon,
    # otherwise the action with the highest Q-value
    def choose_action(self, state, explore=True):

        if explore and random.random() < self.epsilon:
            return random.randrange(self.num_actions)

        return int(np.argmax(self.q_values(state)))

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.append((state, action, reward, next_state, done))

    def update_target_network(self):
        self.target_network.load_state_dict(self.main_network.state_dict())

    # --------------------------------------------------------
    # One gradient step on a random mini-batch from the buffer
    # target  y = r                         if the episode ended
    #         y = r + gamma * max Q_target(s', a')  otherwise
    # loss    = mean (y - Q_main(s,a))^2
    # --------------------------------------------------------

    def train_step(self):

        if len(self.replay_buffer) < WARMUP:
            return

        batch = random.sample(self.replay_buffer, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states))
        actions = torch.tensor(actions).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        next_states = torch.tensor(np.array(next_states))
        dones = torch.tensor(dones, dtype=torch.float32)

        # Q(s,a) of the action that was actually taken
        q_pred = self.main_network(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            max_next_q = self.target_network(next_states).max(dim=1)[0]
            target = rewards + self.gamma * max_next_q * (1 - dones)

        loss = self.loss_fn(q_pred, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.losses.append(loss.item())

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    def train(self, game, num_episodes, name):

        print("\n" + "=" * 60)
        print(f"TRAINING: {name}")
        print("=" * 60)

        rewards_per_episode = []
        scores_per_episode = []
        start = time.time()

        for episode in range(1, num_episodes + 1):

            game.reset()
            state = self.get_state(game)
            total_reward = 0
            done = False

            while not done:

                action = self.choose_action(state)
                reward, terminated, truncated = game.step(action)
                next_state = self.get_state(game)

                # a cut episode is not a real ending, so we still bootstrap
                self.store_transition(state, action, reward, next_state, terminated)
                self.train_step()

                self.time_step += 1
                if self.time_step % TARGET_UPDATE == 0:
                    self.update_target_network()

                state = next_state
                total_reward += reward
                done = terminated or truncated

            rewards_per_episode.append(total_reward)
            scores_per_episode.append(game.score)

            self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

            if episode % 50 == 0 or episode == 1:
                print(
                    f"Episode {episode:4d}/{num_episodes} | "
                    f"epsilon={self.epsilon:.3f} | "
                    f"apples={game.score:2d} | "
                    f"reward={total_reward:7.1f} | "
                    f"avg apples (last 50)={np.mean(scores_per_episode[-50:]):5.2f}"
                )

        train_time = time.time() - start
        print(f"Training time: {train_time:.1f} s")

        return rewards_per_episode, scores_per_episode, train_time


# ============================================================
# STEP 5: NUMERICAL EXAMPLE OF ONE DQN UPDATE
# (same steps as the solved example in Section 8)
# ============================================================

def dqn_update_example(agent, game):

    print("\n" + "=" * 60)
    print("STEP 5: ONE DQN UPDATE BY HAND (Simple MLP, start state)")
    print("=" * 60)

    game.reset()
    s = agent.get_state(game)
    q_s = agent.q_values(s)
    a = int(np.argmax(q_s))

    r, terminated, _ = game.step(a)
    s2 = agent.get_state(game)

    with torch.no_grad():
        q_target_s2 = agent.target_network(torch.tensor(s2).unsqueeze(0))[0].numpy()

    y = r if terminated else r + GAMMA * q_target_s2.max()
    loss = 0.5 * (y - q_s[a]) ** 2

    print("State features:", s.astype(int).tolist())
    print("Q_main(s)      =", np.round(q_s, 3).tolist())
    print(f"Chosen action  = {ACTIONS[a]} (highest Q)")
    print(f"Reward r       = {r}")
    print("Q_target(s')   =", np.round(q_target_s2, 3).tolist())
    print(f"y = r + gamma * max Q_target(s') = {r} + {GAMMA} * "
          f"{q_target_s2.max():.3f} = {y:.3f}")
    print(f"L = 1/2 (y - Q)^2 = 1/2 ({y:.3f} - {q_s[a]:.3f})^2 = {loss:.4f}")

    return {
        "state": s.astype(int).tolist(),
        "q": q_s,
        "action": a,
        "reward": r,
        "q_next": q_target_s2,
        "y": y,
        "loss": loss,
    }


# ============================================================
# STEP 6: EVALUATION AND LEARNED POLICY
# ============================================================

def evaluate(agent, game, games=EVAL_GAMES):

    scores, rewards, lengths = [], [], []

    for _ in range(games):
        game.reset()
        state = agent.get_state(game)
        total = 0
        done = False

        while not done:
            action = agent.choose_action(state, explore=False)
            reward, terminated, truncated = game.step(action)
            state = agent.get_state(game)
            total += reward
            done = terminated or truncated

        scores.append(game.score)
        rewards.append(total)
        lengths.append(game.steps)

    return {
        "mean_apples": np.mean(scores),
        "max_apples": int(np.max(scores)),
        "mean_reward": np.mean(rewards),
        "mean_steps": np.mean(lengths),
    }


def random_baseline(game, games=EVAL_GAMES):

    scores, rewards = [], []

    for _ in range(games):
        game.reset()
        total = 0
        done = False
        while not done:
            reward, terminated, truncated = game.step(random.randrange(3))
            total += reward
            done = terminated or truncated
        scores.append(game.score)
        rewards.append(total)

    return np.mean(scores), np.mean(rewards)


# Show which way the snake moves for every possible apple position.
# The snake is fixed in the middle looking right.
def policy_map(agent, game, ax, title):

    game.reset()
    head = game.snake[0]
    arrow = {UP: (0, 0.35), RIGHT: (0.35, 0), DOWN: (0, -0.35), LEFT: (-0.35, 0)}

    for r in range(GRID):
        for c in range(GRID):
            if (r, c) in game.snake:
                continue
            game.apple = (r, c)
            action = agent.choose_action(agent.get_state(game), explore=False)
            new_dir = game.turn(action)
            dx, dy = arrow[new_dir]
            ax.arrow(c, GRID - 1 - r, dx, dy, head_width=0.18,
                     color="#2E6DB4", length_includes_head=True)

    for i, (r, c) in enumerate(game.snake):
        color = "#1E2A38" if i == 0 else "#7A8CA3"
        ax.add_patch(plt.Rectangle((c - 0.45, GRID - 1 - r - 0.45), 0.9, 0.9,
                                   color=color))

    ax.set_xlim(-0.6, GRID - 0.4)
    ax.set_ylim(-0.6, GRID - 0.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def play_final_game(agent, game, name):

    print("\n" + "=" * 60)
    print(f"STEP 6C: ONE GREEDY GAME WITH THE {name.upper()} AGENT")
    print("=" * 60)

    game.reset()
    state = agent.get_state(game)
    print("Start:")
    game.render()

    done = False
    shown = 0

    while not done:
        q = agent.q_values(state)
        action = int(np.argmax(q))
        reward, terminated, truncated = game.step(action)
        state = agent.get_state(game)
        done = terminated or truncated

        # print the first 5 moves in detail
        if shown < 5:
            print(f"Q={np.round(q, 2).tolist()} -> {ACTIONS[action]:10s} "
                  f"reward={reward}")
            shown += 1

    print("Final board:")
    game.render()
    print(f"Apples eaten: {game.score} | moves: {game.steps} | "
          f"{'crashed' if terminated else 'stopped (hunger/step limit)'}")


# ============================================================
# STEP 7: PLOTS
# ============================================================

COLORS = {
    "Simple MLP": "#2E6DB4",
    "Deep MLP": "#E07B00",
    "Dueling MLP": "#2E9E6A",
    "CNN": "#C0392B",
}


def moving_average(values, window=25):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_results(history, results, window=25):

    # 1) cumulative reward of every architecture on one chart
    plt.figure(figsize=(10, 5))
    for name, h in history.items():
        ma = moving_average(h["rewards"], window)
        plt.plot(range(window - 1, len(h["rewards"])), ma,
                 label=name, color=COLORS[name], linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel(f"Cumulative reward (moving avg, {window} ep.)")
    plt.title("Cumulative Reward per Episode - all architectures")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("reward_comparison.png", dpi=130)
    plt.close()

    # 2) raw reward per episode, one small chart per architecture
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (name, h) in zip(axes.flat, history.items()):
        ax.plot(h["rewards"], alpha=0.3, color=COLORS[name], label="per episode")
        ma = moving_average(h["rewards"], window)
        ax.plot(range(window - 1, len(h["rewards"])), ma, color="black",
                label=f"moving avg ({window})")
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Episode")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative reward")
    plt.tight_layout()
    plt.savefig("reward_per_architecture.png", dpi=130)
    plt.close()

    # 3) apples eaten per episode
    plt.figure(figsize=(10, 5))
    for name, h in history.items():
        ma = moving_average(h["scores"], window)
        plt.plot(range(window - 1, len(h["scores"])), ma,
                 label=name, color=COLORS[name], linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel(f"Apples eaten (moving avg, {window} ep.)")
    plt.title("Game Score during Training")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("apples_comparison.png", dpi=130)
    plt.close()

    # 4) greedy evaluation: bar chart
    names = list(results.keys())
    means = [results[n]["mean_apples"] for n in names]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(names, means, color=[COLORS[n] for n in names])
    for b, m in zip(bars, means):
        plt.text(b.get_x() + b.get_width() / 2, m + 0.3, f"{m:.1f}",
                 ha="center", fontsize=11)
    plt.ylabel(f"Average apples ({EVAL_GAMES} greedy games)")
    plt.title("Final Performance of the Learned Policies")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("evaluation_bar.png", dpi=130)
    plt.close()

    print("\nPlots saved: reward_comparison.png, reward_per_architecture.png, "
          "apples_comparison.png, evaluation_bar.png")


# ============================================================
# STEP 8: RUN EVERYTHING
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():

    print("=" * 60)
    print("SNAKE - DQN WITH FOUR NEURAL NETWORK ARCHITECTURES")
    print("=" * 60)

    torch.set_num_threads(1)   # small networks run faster on one thread

    game = SnakeGame(seed=SEED)
    print(f"\nBoard: {GRID} x {GRID} | Actions: {list(ACTIONS.values())}")
    print("Feature state (11 values):", game.get_features().astype(int).tolist())
    print("Grid state shape:", game.get_grid().shape)
    game.render()

    print("\nArchitectures:")
    for name, (build, state_type) in ARCHITECTURES.items():
        print(f"  {name:12s} input={state_type:8s} "
              f"parameters={count_parameters(build()):,}")

    history = {}
    agents = {}
    results = {}

    for name, (build, state_type) in ARCHITECTURES.items():

        # same seed for every network -> same apples, same random moves at start
        set_seed(SEED)
        game = SnakeGame(seed=SEED)
        agent = DQNAgent(build, state_type)

        rewards, scores, train_time = agent.train(game, EPISODES, name)

        history[name] = {"rewards": rewards, "scores": scores}
        agents[name] = agent

        eval_game = SnakeGame(seed=123)
        results[name] = evaluate(agent, eval_game)
        results[name]["train_time"] = train_time
        results[name]["params"] = count_parameters(agent.main_network)
        results[name]["last100_reward"] = np.mean(rewards[-100:])
        results[name]["first100_reward"] = np.mean(rewards[:100])

    # STEP 5
    dqn_update_example(agents["Simple MLP"], SnakeGame(seed=SEED))

    # STEP 6A: comparison table
    print("\n" + "=" * 60)
    print("STEP 6A: PERFORMANCE OF THE DIFFERENT ARCHITECTURES")
    print("=" * 60)

    set_seed(SEED)
    base_apples, base_reward = random_baseline(SnakeGame(seed=123))

    print(f"\n{'Architecture':12s} {'Params':>8s} {'Train(s)':>9s} "
          f"{'R first100':>11s} {'R last100':>10s} {'Eval apples':>12s} "
          f"{'Max':>4s} {'Eval R':>7s} {'Steps':>6s}")
    for name, res in results.items():
        print(f"{name:12s} {res['params']:8,d} {res['train_time']:9.1f} "
              f"{res['first100_reward']:11.2f} {res['last100_reward']:10.2f} "
              f"{res['mean_apples']:12.2f} {res['max_apples']:4d} "
              f"{res['mean_reward']:7.2f} {res['mean_steps']:6.1f}")
    print(f"{'Random play':12s} {'-':>8s} {'-':>9s} {'-':>11s} {'-':>10s} "
          f"{base_apples:12.2f} {'-':>4s} {base_reward:7.2f}")

    with open("results.csv", "w") as f:
        f.write("architecture,params,train_time_s,reward_first100,reward_last100,"
                "eval_mean_apples,eval_max_apples,eval_mean_reward,eval_mean_steps\n")
        for name, res in results.items():
            f.write(f"{name},{res['params']},{res['train_time']:.1f},"
                    f"{res['first100_reward']:.2f},{res['last100_reward']:.2f},"
                    f"{res['mean_apples']:.2f},{res['max_apples']},"
                    f"{res['mean_reward']:.2f},{res['mean_steps']:.1f}\n")
        f.write(f"Random play,0,0,,,{base_apples:.2f},,{base_reward:.2f},\n")

    # STEP 6B: learned policy maps + Q-values for one state
    print("\nSTEP 6B: Q-VALUES OF EVERY NETWORK FOR THE START STATE")
    sample = SnakeGame(seed=SEED)
    sample.reset()
    sample.apple = (2, 5)     # apple straight above the head
    for name, agent in agents.items():
        q = agent.q_values(agent.get_state(sample))
        print(f"  {name:12s} Q={np.round(q, 2).tolist()} -> "
              f"{ACTIONS[int(np.argmax(q))]}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (name, agent) in zip(axes, agents.items()):
        policy_map(agent, SnakeGame(seed=SEED), ax, name)
    fig.suptitle("Learned policy: first move of the snake for every apple position "
                 "(dark square = head, looking right)")
    plt.tight_layout()
    plt.savefig("policy_maps.png", dpi=130)
    plt.close()

    # STEP 6C: one game with the best network
    best = max(results, key=lambda n: results[n]["mean_apples"])
    print(f"\nBest architecture: {best}")
    play_final_game(agents[best], SnakeGame(seed=99), best)

    # STEP 7
    plot_results(history, results)

    np.save("training_history.npy", history, allow_pickle=True)


if __name__ == "__main__":
    main()
