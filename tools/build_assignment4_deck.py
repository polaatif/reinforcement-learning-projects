"""Builds the Assignment 4 deck (Snake, DQN with four neural architectures)
from the real program output, in the "neural" theme.

Run Assignment 4/snake_dqn_architectures.py first (it writes run_output.txt,
results.csv and the plots), then:  python build_assignment4_deck.py
"""

import csv
import os
import re
import sys

sys.path.insert(0, r"C:\Users\polaa\.claude\skills\pro-presentation")
import deckkit
deckkit.set_theme("neural")
from deckkit import *  # noqa  (after set_theme, so the neural colors are imported)

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(ROOT, "Assignment 4")

ARCHS = ["Simple MLP", "Deep MLP", "Dueling MLP", "CNN"]
# same colors as the matplotlib plots, so each network keeps one color everywhere
ARCH_COLOR = {"Simple MLP": "2E6DB4", "Deep MLP": "E07B00",
              "Dueling MLP": "2E9E6A", "CNN": "C0392B"}
ARCH_TINT = {"Simple MLP": "E3ECF7", "Deep MLP": "FCEBD6",
             "Dueling MLP": "E1F3EA", "CNN": "F8E1DE"}
APPLE = "C8423B"


# ------------------------------------------------------------------
# Read the numbers from the program output
# ------------------------------------------------------------------

def floats(s):
    return [float(v) for v in re.findall(r"-?\d+\.?\d*", s)]


def parse_output():
    txt = open(os.path.join(FOLDER, "run_output.txt"), encoding="utf-8").read()
    out = {}

    ex = txt.split("STEP 5:")[1].split("STEP 6A")[0]
    out["ex_state"] = [int(v) for v in floats(re.search(r"State features:\s*(\[.*?\])", ex).group(1))]
    out["ex_q"] = floats(re.search(r"Q_main\(s\)\s*=\s*(\[.*?\])", ex).group(1))
    out["ex_action"] = re.search(r"Chosen action\s*=\s*([A-Z ]+?) \(", ex).group(1)
    out["ex_r"] = float(re.search(r"Reward r\s*=\s*(-?[\d.]+)", ex).group(1))
    out["ex_qn"] = floats(re.search(r"Q_target\(s'\)\s*=\s*(\[.*?\])", ex).group(1))
    out["ex_y"] = float(re.search(r"^y = .* = (-?[\d.]+)\s*$", ex, re.M).group(1))
    out["ex_loss"] = float(re.search(r"^L = .* = (-?[\d.]+)\s*$", ex, re.M).group(1))

    out["q_start"] = {}
    blk = txt.split("STEP 6B")[1].split("Best architecture")[0]
    for name in ARCHS:
        mm = re.search(rf"{name}\s+Q=(\[.*?\]) -> ([A-Z ]+)", blk)
        out["q_start"][name] = (floats(mm.group(1)), mm.group(2).strip())

    out["best"] = re.search(r"Best architecture: (.+)", txt).group(1).strip()
    g = re.search(r"Apples eaten: (\d+) \| moves: (\d+) \| (.+)", txt)
    out["game_apples"], out["game_moves"], out["game_end"] = int(g.group(1)), int(g.group(2)), g.group(3)

    out["train_log"] = {}
    for part in txt.split("TRAINING: ")[1:]:
        name = part.split("\n")[0].strip()
        rows = re.findall(r"Episode\s+(\d+)/\d+ \| epsilon=([\d.]+) \| apples=\s*(\d+) \| "
                          r"reward=\s*(-?[\d.]+) \| avg apples \(last 50\)=\s*([\d.]+)", part)
        out["train_log"][name] = [(int(a), float(b), int(c), float(d), float(e)) for a, b, c, d, e in rows]

    rb = re.search(r"Random play\s+-\s+-\s+-\s+-\s+(-?[\d.]+)\s+-\s+(-?[\d.]+)", txt)
    out["random_apples"], out["random_reward"] = float(rb.group(1)), float(rb.group(2))
    return out


def read_results():
    res = {}
    with open(os.path.join(FOLDER, "results.csv")) as f:
        for row in csv.DictReader(f):
            if row["architecture"] in ARCHS:
                res[row["architecture"]] = {k: float(v) for k, v in row.items()
                                            if k != "architecture"}
    return res


def m(v, fmt=".2f"):
    """Number with a real minus sign for slide text."""
    return format(v, fmt).replace("-", "\u2212")


# ------------------------------------------------------------------
# Snake board (the deck's motif: rounded tiles)
# ------------------------------------------------------------------

def snake_board(slide, x, y, tile, snake, apple, n=10, gap=0.04, empty=None,
                labels=None, head=None):
    empty = empty or PANEL
    for r in range(n):
        for c in range(n):
            if (r, c) == snake[0]:
                fill = head or INK
            elif (r, c) in snake:
                fill = ACCENT
            elif (r, c) == apple:
                fill = APPLE
            else:
                fill = empty
            shp = panel(slide, x + c * (tile + gap), y + r * (tile + gap), tile, tile,
                        fill=fill, radius=0.18)
            if labels and (r, c) in labels:
                text(slide, x + c * (tile + gap), y + r * (tile + gap) + tile * 0.18,
                     tile, tile * 0.7, labels[(r, c)], size=max(9, int(tile * 22)),
                     bold=True, align="center", color=PAPER)
    return x + n * (tile + gap) - gap, y + n * (tile + gap) - gap


SNAKE = [(5, 5), (5, 4), (5, 3)]
APPLE_POS = (2, 7)


def legend(slide, x, y, color=None):
    text(slide, x, y, 6, 0.35, [[("\u25A0 ", {"color": INK}), ("head   ",),
                                 ("\u25A0 ", {"color": ACCENT}), ("body   ",),
                                 ("\u25A0 ", {"color": APPLE}), ("apple",)]],
         size=12, color=color or MUTED)


def source(slide, txt):
    text(slide, MARGIN, SLIDE_H - 0.45, 9, 0.3, txt, size=10, color=MUTED)


# ------------------------------------------------------------------
# Slides
# ------------------------------------------------------------------

def build():
    d = parse_output()
    res = read_results()
    best = d["best"]
    ranked = sorted(ARCHS, key=lambda a: -res[a]["eval_mean_apples"])
    worst = ranked[-1]
    prs = new_deck()

    # 1 Title ------------------------------------------------------
    s = title_slide(prs, "Reinforcement Learning \u2022 Assignment 4",
                    "Snake with Deep Q-Learning: One Game, Four Neural Networks",
                    "The same DQN agent learns to play Snake four times, each time with a "
                    "different network inside, and we compare what each one learned",
                    footer="Team members: ________________________________")
    snake_board(s, 8.75, 1.35, 0.36, [(4, 6), (4, 5), (4, 4), (5, 4), (6, 4)], (2, 6),
                empty="22385E", head=PAPER)

    # 2 Introduction -------------------------------------------------
    s = content_slide(prs, "Introduction",
                      "A snake learns to eat apples without crashing, from rewards only")
    bullets(s, MARGIN, CONTENT_TOP + 0.15, 6.6, 3.6, [
        [("Game: ", {"bold": True}), "classic Snake on a 10 \u00d7 10 board, written from scratch in Python"],
        [("Objective: ", {"bold": True}), "eat as many apples as possible; every apple makes the snake longer"],
        [("Agent: ", {"bold": True}), "a Deep Q-Network (DQN) that never sees the rules, only states and rewards"],
        [("Question: ", {"bold": True}), "does the network architecture change how well and how fast it learns?"],
    ], size=17, gap=14)
    stat(s, 7.75, CONTENT_TOP + 0.15, 2.4, "10\u00d710", "board cells")
    stat(s, 10.35, CONTENT_TOP + 0.15, 2.4, "3", "actions: straight, right, left")
    stat(s, 7.75, CONTENT_TOP + 2.3, 2.4, "4", "network architectures", color=KICKER)
    stat(s, 10.35, CONTENT_TOP + 2.3, 2.4, "500", "training episodes each")
    text(s, MARGIN, 6.25, 12, 0.5,
         "Same game, same algorithm, same hyper-parameters, same random seed: only the network changes.",
         size=15, italic=True, color=INK_SOFT)
    notes(s, "Our game is Snake. The agent is a Deep Q-Network. We trained it four times "
             "with four different neural networks and kept everything else identical, so any "
             "difference in the results comes from the architecture.")

    # 3 Game Description ---------------------------------------------
    s = content_slide(prs, "Game Description",
                      "Eat the apple, grow by one, and never hit a wall or your own body")
    snake_board(s, MARGIN, CONTENT_TOP + 0.1, 0.42, SNAKE, APPLE_POS)
    legend(s, MARGIN, CONTENT_TOP + 4.75)
    nx = 6.2
    numbered_note(s, nx, CONTENT_TOP + 0.15, 6.5, 1,
                  "The snake starts with 3 cells in the middle, moving right. One apple is on a random free cell.")
    numbered_note(s, nx, CONTENT_TOP + 1.15, 6.5, 2,
                  "Every move the head goes one cell forward and the body follows.")
    numbered_note(s, nx, CONTENT_TOP + 2.0, 6.5, 3,
                  "Eating the apple adds +1 to the score, the snake grows, a new apple appears.")
    numbered_note(s, nx, CONTENT_TOP + 3.0, 6.5, 4,
                  "Hitting a wall or its own body ends the game.")
    numbered_note(s, nx, CONTENT_TOP + 3.85, 6.5, 5,
                  "If it goes 100 moves without eating (looping), the episode is stopped.")
    notes(s, "These are the normal Snake rules. We added one extra rule: the hunger limit. "
             "Without it, an agent that learned to circle forever would never finish an episode.")

    # 4 Game Environment ---------------------------------------------
    s = content_slide(prs, "Game Environment",
                      "The agent acts; the game answers with a reward and the next state")
    panel(s, MARGIN, CONTENT_TOP + 0.4, 3.6, 2.6, fill=INK)
    text(s, MARGIN + 0.3, CONTENT_TOP + 0.6, 3.0, 0.4, "AGENT", size=12, bold=True,
         color=ACCENT, spacing=1.5)
    text(s, MARGIN + 0.3, CONTENT_TOP + 1.0, 3.0, 1.9,
         ["DQNAgent", "neural network \u2192 Q(s, a)", "\u03b5-greedy action choice",
          "replay buffer + target net"], size=14, color=ON_DARK, para_space=4)
    panel(s, 8.9, CONTENT_TOP + 0.4, 3.8, 2.6, fill=PANEL)
    text(s, 9.2, CONTENT_TOP + 0.6, 3.2, 0.4, "ENVIRONMENT", size=12, bold=True,
         color=KICKER, spacing=1.5)
    text(s, 9.2, CONTENT_TOP + 1.0, 3.3, 1.9,
         ["SnakeGame (10 \u00d7 10)", "reset() \u2192 new game", "step(action) \u2192 reward, done",
          "get_features() / get_grid()"], size=14, color=INK, para_space=4)
    arrow(s, 4.3, CONTENT_TOP + 1.1, 8.85, CONTENT_TOP + 1.1, color=INK, width=2.2)
    text(s, 4.5, CONTENT_TOP + 0.65, 4.2, 0.4, "action a\u209c  (STRAIGHT / RIGHT / LEFT)",
         size=13, bold=True, align="center")
    arrow(s, 8.85, CONTENT_TOP + 2.3, 4.3, CONTENT_TOP + 2.3, color=ACCENT, width=2.2)
    text(s, 4.5, CONTENT_TOP + 2.4, 4.2, 0.4, "reward r\u209c\u208a\u2081 , state s\u209c\u208a\u2081 , done",
         size=13, bold=True, align="center", color=KICKER)
    bullets(s, MARGIN, CONTENT_TOP + 3.45, 12, 1.6, [
        "One episode = one game: reset() \u2192 many step() calls \u2192 crash, hunger limit or 1000 moves",
        "The environment gives the state in two forms: 11 numbers (MLPs) or a 3 \u00d7 10 \u00d7 10 image (CNN)",
        "Every move is stored as (s, a, r, s', done) in the replay buffer for learning",
    ], size=16)
    notes(s, "This is the standard agent-environment loop. The environment is our SnakeGame "
             "class. The agent only sees the state and the reward; it never reads the game rules.")

    # 5 State Space --------------------------------------------------
    s = content_slide(prs, "State Space",
                      "Two views of the same board: 11 yes/no features, or the board as an image")
    feats = ["danger straight", "danger right", "danger left", "moving up", "moving right",
             "moving down", "moving left", "apple up", "apple right", "apple down", "apple left"]
    vec = [0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]
    rows = [["#", "Feature (MLP input)", "Value"]]
    for i, (f, v) in enumerate(zip(feats, vec)):
        rows.append([str(i + 1), f, str(v)])
    table(s, MARGIN, CONTENT_TOP, 4.3, rows, col_widths=[0.45, 2.95, 0.9], row_h=0.34,
          size=12, align=["center", "left", "center"],
          highlight={i + 1 for i, v in enumerate(vec) if v})
    snake_board(s, 5.35, CONTENT_TOP + 0.05, 0.27, SNAKE, APPLE_POS)
    legend(s, 5.35, CONTENT_TOP + 3.0)
    text(s, 5.35, CONTENT_TOP + 3.45, 3.1, 1.2,
         "Example state: head at (5,5) moving right, apple at (2,7) \u2192 up and to the right.",
         size=13, color=INK_SOFT)
    panel(s, 8.75, CONTENT_TOP, 4.0, 4.6, fill=PANEL)
    text(s, 9.0, CONTENT_TOP + 0.2, 3.5, 0.4, "CNN INPUT: 3 \u00d7 10 \u00d7 10", size=12,
         bold=True, color=KICKER, spacing=1)
    for i, (lab, col) in enumerate([("channel 0: body cells = 1", ACCENT),
                                    ("channel 1: head cell = 1", INK),
                                    ("channel 2: apple cell = 1", APPLE)]):
        panel(s, 9.0, CONTENT_TOP + 0.75 + i * 0.75, 0.5, 0.5, fill=col, radius=0.15)
        text(s, 9.65, CONTENT_TOP + 0.83 + i * 0.75, 3.0, 0.4, lab, size=14)
    text(s, 9.0, CONTENT_TOP + 3.1, 3.5, 1.4,
         "No hand-made features: the CNN must find walls, body and apple direction by itself.",
         size=13, color=INK_SOFT)
    notes(s, "The feature state has 2^11 combinations at most, but many are impossible. "
             "The image state has 300 numbers and a huge number of possible boards. The three MLPs "
             "read the features; the CNN reads the image.")

    # 6 Action Space -------------------------------------------------
    s = content_slide(prs, "Action Space",
                      "Three relative actions, so the snake can never reverse into itself")
    tile = 0.62
    bx, by = MARGIN + 0.4, CONTENT_TOP + 0.45
    small = [(2, 1), (2, 0)]
    for r in range(5):
        for c in range(4):
            fill = PANEL
            if (r, c) == (2, 1):
                fill = INK
            elif (r, c) == (2, 0):
                fill = ACCENT
            panel(s, bx + c * (tile + 0.05), by + r * (tile + 0.05), tile, tile, fill=fill, radius=0.18)
    hx, hy = bx + 1 * (tile + 0.05) + tile / 2, by + 2 * (tile + 0.05) + tile / 2
    arrow(s, hx + 0.3, hy, hx + 1.25, hy, color=ARCH_COLOR["Simple MLP"], width=3)
    arrow(s, hx, hy + 0.3, hx, hy + 1.25, color=ARCH_COLOR["Dueling MLP"], width=3)
    arrow(s, hx, hy - 0.3, hx, hy - 1.25, color=ARCH_COLOR["Deep MLP"], width=3)
    text(s, hx + 0.5, hy - 0.42, 1.4, 0.3, "0 STRAIGHT", size=11, bold=True, color=ARCH_COLOR["Simple MLP"])
    text(s, hx + 0.12, hy + 0.85, 1.3, 0.3, "1 RIGHT", size=11, bold=True, color=ARCH_COLOR["Dueling MLP"])
    text(s, hx + 0.12, hy - 1.1, 1.3, 0.3, "2 LEFT", size=11, bold=True, color=ARCH_COLOR["Deep MLP"])
    rows = [["Action", "Name", "New direction (snake moving right)"],
            ["0", "STRAIGHT", "keep direction \u2192 right"],
            ["1", "TURN RIGHT", "(direction + 1) mod 4 \u2192 down"],
            ["2", "TURN LEFT", "(direction \u2212 1) mod 4 \u2192 up"]]
    table(s, 5.6, CONTENT_TOP + 0.4, 7.1, rows, col_widths=[1.0, 1.8, 4.3], row_h=0.5, size=14,
          align=["center", "left", "left"])
    bullets(s, 5.6, CONTENT_TOP + 2.75, 7.1, 2.0, [
        "Same 3 actions in every state, so every network has exactly 3 outputs",
        "With absolute actions (up/down/left/right) one of the four would be a suicide move",
        "Directions are numbered clockwise: UP 0, RIGHT 1, DOWN 2, LEFT 3",
    ], size=15)
    notes(s, "We used relative actions. Turning right means clockwise from where the snake is "
             "looking. This removes the useless 'reverse' action and keeps the output layer at 3 neurons.")

    # 7 Transition Rules ---------------------------------------------
    s = content_slide(prs, "Transition Rules",
                      "step(action) moves the game forward in five fixed checks")
    steps = [
        ("Turn", "direction = turn(action)"),
        ("Move head", "new head = head + MOVES[direction]"),
        ("Crash?", "wall or body \u2192 reward \u221210, game over"),
        ("Apple?", "grow, score +1, reward +10, new apple"),
        ("Else", "tail follows, reward \u22120.1, hunger +1"),
    ]
    for i, (t, dsc) in enumerate(steps):
        x = MARGIN + i * 2.47
        circle(s, x, CONTENT_TOP + 0.3, 0.6, INK if i != 2 else BAD, str(i + 1), size=16)
        if i < 4:
            arrow(s, x + 0.68, CONTENT_TOP + 0.6, x + 2.4, CONTENT_TOP + 0.6, color=LINE, width=2)
        text(s, x, CONTENT_TOP + 1.05, 2.3, 0.4, t, size=16, bold=True)
        text(s, x, CONTENT_TOP + 1.45, 2.25, 1.0, dsc, size=13, color=INK_SOFT)
    code_block(s, MARGIN, CONTENT_TOP + 2.55, 7.4, 2.45, [
        "new_head = (head[0] + dr, head[1] + dc)",
        "if self.is_danger(new_head):",
        "    return CRASH_REWARD, True, False",
        "self.snake.insert(0, new_head)",
        "if new_head == self.apple:   # grow",
        "    reward = APPLE_REWARD",
        "else:",
        "    self.snake.pop()          # tail follows",
    ], highlight=(1, 2), size=12, title="SnakeGame.step()")
    panel(s, 8.3, CONTENT_TOP + 2.55, 4.4, 2.45, fill=ACCENT_TINT)
    text(s, 8.55, CONTENT_TOP + 2.75, 3.9, 2.1, [
        [("Deterministic moves. ", {"bold": True}),
         "The same state and action always give the same next state."],
        [("Random apples. ", {"bold": True}),
         "Only the new apple position is random, so s' after eating is stochastic."],
        [("Tail rule. ", {"bold": True}),
         "The last tail cell is safe because it moves away on the same step."]],
        size=13, para_space=6)
    notes(s, "The order matters: we check the crash before the apple, and the tail cell is not "
             "counted as danger because it moves away in the same step.")

    # 8 Reward Function ----------------------------------------------
    s = content_slide(prs, "Reward Function",
                      "Big reward for apples, big penalty for crashing, small cost per move")
    rows = [["Outcome", "Reward", "Why"],
            ["Eat an apple", "+10", "the goal of the game"],
            ["Crash (wall or body)", "\u221210", "game over must be avoided"],
            ["Any other move", "\u22120.1", "pushes the snake to go for the apple"],
            ["100 moves without eating", "stop", "no extra penalty; the \u22120.1 steps already add up to \u221210"]]
    table(s, MARGIN, CONTENT_TOP + 0.1, 7.6, rows, col_widths=[2.6, 1.1, 3.9], row_h=0.55, size=14,
          align=["left", "center", "left"],
          cell_fills={(1, 1): GOOD_TINT, (2, 1): BAD_TINT})
    ga, gm = d["game_apples"], d["game_moves"]
    crashed = d["game_end"].startswith("crashed")
    total = 10 * ga - 0.1 * (gm - ga - (1 if crashed else 0)) - (10 if crashed else 0)
    panel(s, 8.6, CONTENT_TOP + 0.1, 4.1, 3.6, fill=PANEL)
    text(s, 8.85, CONTENT_TOP + 0.3, 3.6, 0.35, f"EXAMPLE: ONE {best.upper()} GAME", size=12,
         bold=True, color=KICKER, spacing=1)
    text(s, 8.85, CONTENT_TOP + 0.75, 3.6, 2.8, [
        f"{ga} apples \u00d7 (+10) = +{10 * ga}",
        f"{gm - ga - (1 if crashed else 0)} normal moves \u00d7 (\u22120.1) = {m(-0.1 * (gm - ga - (1 if crashed else 0)), '.1f')}",
        ("1 crash \u00d7 (\u221210) = \u221210" if crashed else "no crash"),
        [("Cumulative reward = " + m(total, ".1f"), {"bold": True, "color": INK})]],
        size=15, color=INK_SOFT, para_space=8)
    text(s, MARGIN, CONTENT_TOP + 3.3, 7.6, 1.2,
         "Cumulative reward of an episode G = sum of all rewards in the game. This is the number "
         "recorded for every episode and plotted in the results.",
         size=15, color=INK_SOFT)
    source(s, "Example game: run_output.txt, step 6C (greedy play, seed 99)")
    notes(s, "The rewards are simple on purpose. The small step cost is important: without it "
             "the snake can survive by circling and never learns to chase the apple.")

    # 9 Selected RL Algorithm -----------------------------------------
    s = content_slide(prs, "Selected RL Algorithm",
                      "Deep Q-Network: a neural network replaces the Q-table")
    formula(s, MARGIN, CONTENT_TOP + 0.05, 7.4, 1.05,
            [("y = ", INK), ("r", APPLE), (" + ", INK), ("\u03b3", KICKER),
             (" max", INK), ("\u2090'", INK), (" Q", INK), ("target", ARCH_COLOR["Simple MLP"]),
             ("(s', a')", INK)], size=28)
    text(s, MARGIN, CONTENT_TOP + 1.2, 7.4, 0.4,
         "and y = r when the game is over (no future after a crash)", size=13, color=MUTED,
         align="center")
    numbered_note(s, MARGIN, CONTENT_TOP + 1.8, 7.4, 1,
                  [[("Q-network ", {"bold": True}), "takes the state and outputs Q(s,a) for all 3 actions at once."]],
                  size=15)
    numbered_note(s, MARGIN, CONTENT_TOP + 2.65, 7.4, 2,
                  [[("Experience replay ", {"bold": True}), "stores 50,000 moves; we learn from random batches of 64, which breaks the correlation between moves."]],
                  size=15)
    numbered_note(s, MARGIN, CONTENT_TOP + 3.7, 7.4, 3,
                  [[("Target network ", {"bold": True}), "is a frozen copy used for y; it is updated every 500 moves so the target does not move every step."]],
                  size=15)
    rows = [["Hyper-parameter", "Value"],
            ["discount \u03b3", "0.9"], ["learning rate (Adam)", "0.001"],
            ["batch size", "64"], ["replay buffer", "50,000"],
            ["warm-up before learning", "500 moves"], ["target update", "every 500 moves"],
            ["\u03b5 start \u2192 min", "1.0 \u2192 0.01"], ["\u03b5 decay", "\u00d7 0.99 per episode"],
            ["loss", "MSE"]]
    table(s, 8.45, CONTENT_TOP + 0.05, 4.25, rows, col_widths=[2.55, 1.7], row_h=0.42, size=13,
          align=["left", "center"])
    notes(s, "Q-learning with a table is impossible for the image state. DQN keeps the same "
             "Q-learning target, but a network predicts the Q-values. The replay buffer and the "
             "target network are the two tricks from Section 8 that make it stable.")

    # 10 Neural Network Architecture ---------------------------------
    s = content_slide(prs, "Neural Network Architecture",
                      "Four networks, same output: three Q-values, one per action")
    rows_y = CONTENT_TOP + 0.05
    specs = {
        "Simple MLP": [("Input", "11 features"), ("Dense", "16 \u00b7 ReLU", None, 0.75),
                       ("Output", "3 Q-values", INK)],
        "Deep MLP": [("Input", "11 features"), ("Dense", "128 \u00b7 ReLU"), ("Dense", "128 \u00b7 ReLU"),
                     ("Dense", "64 \u00b7 ReLU", None, 0.85), ("Output", "3 Q-values", INK)],
        "Dueling MLP": [("Input", "11 features"), ("Dense", "128 \u00b7 ReLU"),
                        ("V stream", "64 \u00b7 ReLU \u2192 1"), ("A stream", "64 \u00b7 ReLU \u2192 3"),
                        ("Q = V + A \u2212 mean A", "3 Q-values", INK)],
        "CNN": [("Input", "3 \u00d7 10 \u00d7 10"), ("Conv 3\u00d73", "16 \u00b7 ReLU"),
                ("Conv 3\u00d73", "32 \u00b7 ReLU"), ("Flatten", "3,200"),
                ("Dense", "128 \u00b7 ReLU"), ("Output", "3 Q-values", INK)],
    }
    for i, name in enumerate(ARCHS):
        y = rows_y + i * 1.18
        panel(s, MARGIN, y, 2.25, 0.98, fill=ARCH_TINT[name])
        text(s, MARGIN + 0.2, y + 0.13, 2.0, 0.4, name, size=15, bold=True, color=ARCH_COLOR[name])
        text(s, MARGIN + 0.2, y + 0.53, 2.0, 0.35, f"{int(res[name]['params']):,} parameters",
             size=12, color=INK_SOFT)
        layers = [(l[0], l[1], l[2] if len(l) > 2 else None, l[3] if len(l) > 3 else 1.0)
                  for l in specs[name]]
        width = 1.75 * len(layers) + 0.32 * (len(layers) - 1)
        layer_stack(s, 3.1, y, min(width, 9.65), layers, h=0.98, gap=0.32, size=12)
    notes(s, "All four networks end in a linear layer of 3 neurons, the Q-values. ReLU is used "
             "in every hidden layer. The Simple MLP is like the network in Section 8. The Dueling "
             "network splits into a value of the state and an advantage of each action. The CNN "
             "reads the raw board with two 3 by 3 convolution layers.")

    # 11 Learning Process (numbers) -----------------------------------
    s = content_slide(prs, "Learning Process",
                      "One real update: the target y pulls Q(s, a) towards it")
    q, qn = d["ex_q"], d["ex_qn"]
    a_idx = ["STRAIGHT", "TURN RIGHT", "TURN LEFT"].index(d["ex_action"])
    rows = [["", "STRAIGHT", "RIGHT", "LEFT"],
            ["Q_main(s)"] + [m(v) for v in q],
            ["Q_target(s')"] + [m(v) for v in qn]]
    cf = {(1, a_idx + 1): ACCENT_TINT, (2, 1 + max(range(3), key=lambda i: qn[i])): ACCENT_TINT}
    table(s, MARGIN, CONTENT_TOP + 0.05, 6.3, rows, col_widths=[1.8, 1.5, 1.5, 1.5], row_h=0.5,
          size=14, cell_fills=cf, align=["left", "center", "center", "center"])
    text(s, MARGIN, CONTENT_TOP + 1.75, 6.3, 0.9,
         f"Start state, Simple MLP after training. Highest Q \u2192 action {d['ex_action']}, "
         f"reward r = {m(d['ex_r'], '.1f')}.", size=14, color=INK_SOFT)
    numbered_note(s, MARGIN, CONTENT_TOP + 2.55, 6.3, 1,
                  [[("Target: ", {"bold": True}),
                    f"y = {m(d['ex_r'], '.1f')} + 0.9 \u00d7 {m(max(qn))} = {m(d['ex_y'], '.3f')}"]], size=15)
    numbered_note(s, MARGIN, CONTENT_TOP + 3.3, 6.3, 2,
                  [[("Loss: ", {"bold": True}),
                    f"L = \u00bd ({m(d['ex_y'], '.3f')} \u2212 {m(q[a_idx], '.3f')})\u00b2 = {m(d['ex_loss'], '.4f')}"]],
                  size=15)
    numbered_note(s, MARGIN, CONTENT_TOP + 4.05, 6.3, 3,
                  [[("Update: ", {"bold": True}),
                    "backpropagation + Adam change the weights to shrink L"]], size=15)
    code_block(s, 7.25, CONTENT_TOP + 0.05, 5.45, 4.75, [
        "batch = random.sample(buffer, 64)",
        "q_pred = main(states).gather(1, actions)",
        "",
        "with torch.no_grad():",
        "    max_next = target(next_states).max(1)[0]",
        "    y = rewards + gamma*max_next*(1 - dones)",
        "",
        "loss = MSELoss(q_pred, y)",
        "optimizer.zero_grad()",
        "loss.backward()",
        "optimizer.step()",
        "",
        "# every 500 moves: target <- main",
    ], highlight=(5, 7, 10), size=12, title="DQNAgent.train_step()")
    source(s, "Numbers: run_output.txt, step 5 (same steps as the Section 8 solved example)")
    notes(s, "This is the same calculation as the solved example in Section 8, but with real "
             "numbers from our trained network. The error is small because the network has "
             "already learned this state. In the code the whole batch of 64 is done at once.")

    # 12 Learning Process (training loop) ------------------------------
    s = content_slide(prs, "Learning Process",
                      "Each move: act, store, sample a batch, update; each episode: explore less")
    loop = [("Observe", "state s from the game"),
            ("Act", "\u03b5-greedy on Q(s, \u00b7)"),
            ("Store", "(s, a, r, s', done) in buffer"),
            ("Learn", "batch of 64 \u2192 one Adam step"),
            ("Sync", "target \u2190 main every 500 moves")]
    for i, (t, dsc) in enumerate(loop):
        x = MARGIN + i * 2.47
        panel(s, x, CONTENT_TOP + 0.1, 2.2, 1.45, fill=PANEL if i != 3 else ACCENT_TINT)
        circle(s, x + 0.15, CONTENT_TOP + 0.25, 0.45, INK, str(i + 1), size=13)
        text(s, x + 0.72, CONTENT_TOP + 0.3, 1.4, 0.4, t, size=16, bold=True)
        text(s, x + 0.15, CONTENT_TOP + 0.85, 1.95, 0.7, dsc, size=13, color=INK_SOFT)
        if i < 4:
            arrow(s, x + 2.22, CONTENT_TOP + 0.82, x + 2.45, CONTENT_TOP + 0.82, color=MUTED)
    eps = [1.0 * 0.99 ** e for e in (0, 50, 100, 200, 300, 459)]
    rows = [["Episode", "1", "50", "100", "200", "300", "460+"],
            ["\u03b5 (explore)"] + [f"{max(0.01, v):.2f}" for v in eps]]
    table(s, MARGIN, CONTENT_TOP + 2.05, 7.2, rows, col_widths=[1.5] + [0.95] * 6, row_h=0.5, size=14,
          align=["left"] + ["center"] * 6)
    text(s, MARGIN, CONTENT_TOP + 3.25, 7.2, 1.6,
         "At the start the snake moves almost at random and fills the buffer. After about 300 "
         "episodes it mostly uses what the network learned (\u03b5 < 0.05).",
         size=15, color=INK_SOFT)
    panel(s, 8.3, CONTENT_TOP + 2.05, 4.4, 2.75, fill=INK)
    text(s, 8.55, CONTENT_TOP + 2.25, 3.9, 0.4, "FAIR COMPARISON", size=12, bold=True,
         color=ACCENT, spacing=1.5)
    text(s, 8.55, CONTENT_TOP + 2.7, 3.95, 2.0, [
        "same seed \u2192 same apples and random moves",
        "same \u03b3, learning rate, batch, buffer",
        "same 500 episodes",
        "only the network is different"], size=14, color=ON_DARK, para_space=6)
    notes(s, "This loop runs for every move. Epsilon goes down after every episode, so the "
             "agent explores a lot at the start and exploits later.")

    # 13 Results: learned policy --------------------------------------
    s = content_slide(prs, "Results",
                      "The learned policy: every network steers the snake towards the apple")
    image(s, os.path.join(FOLDER, "policy_maps.png"), MARGIN, CONTENT_TOP + 0.05, w=12.1)
    rows = [["Apple straight above the head", "Q(STRAIGHT)", "Q(RIGHT)", "Q(LEFT)", "Action"]]
    for name in ARCHS:
        qq, act = d["q_start"][name]
        rows.append([name] + [m(v) for v in qq] + [act])
    table(s, MARGIN, CONTENT_TOP + 3.5, 8.2, rows, col_widths=[2.9, 1.3, 1.3, 1.3, 1.4], row_h=0.32,
          size=12, align=["left", "center", "center", "center", "center"])
    text(s, 9.1, CONTENT_TOP + 3.5, 3.6, 1.6,
         "Each arrow is the first move the snake picks if the apple were on that cell. "
         "Correct answer for the table state: TURN LEFT (= up).",
         size=13, color=INK_SOFT)
    source(s, "Figure: policy_maps.png  |  Q-values: run_output.txt, step 6B")
    notes(s, "This is how we display the learned policy. We freeze the snake in the middle, "
             "move the apple to every free cell, and draw the direction the network chooses. "
             "Apple above means turn left, below means turn right, in front means straight.")

    # 14 Results: performance table -----------------------------------
    s = content_slide(prs, "Results",
                      f"{best} scores best after training; {worst} is last")
    rows = [["Architecture", "Parameters", "Train time", "Avg apples", "Best game", "Avg reward"]]
    for name in ARCHS:
        r = res[name]
        rows.append([name, f"{int(r['params']):,}", f"{r['train_time_s']:.0f} s",
                     f"{r['eval_mean_apples']:.2f}", f"{int(r['eval_max_apples'])}",
                     m(r["eval_mean_reward"])])
    rows.append(["Random play", "\u2013", "\u2013", f"{d['random_apples']:.2f}", "\u2013",
                 m(d["random_reward"])])
    table(s, MARGIN, CONTENT_TOP + 0.05, 7.5, rows,
          col_widths=[1.9, 1.2, 1.1, 1.1, 1.0, 1.2], row_h=0.5, size=14,
          align=["left"] + ["center"] * 5, highlight={ARCHS.index(best) + 1})
    image(s, os.path.join(FOLDER, "evaluation_bar.png"), 8.3, CONTENT_TOP + 0.05, w=4.45)
    text(s, MARGIN, CONTENT_TOP + 3.75, 12, 1.0,
         f"Evaluation = {100} new games with \u03b5 = 0 (pure greedy policy) on a different seed. "
         "Random play is shown as the floor.", size=14, color=INK_SOFT)
    source(s, "Source: results.csv / run_output.txt, step 6A")
    notes(s, "This table is the main comparison. The trained policies are tested on 100 new "
             "games without exploration.")

    # 15 Performance Analysis ----------------------------------------
    s = content_slide(prs, "Performance Analysis",
                      "The MLPs climb from −10 to 130+; the CNN barely leaves the floor")
    image(s, os.path.join(FOLDER, "reward_comparison.png"), MARGIN, CONTENT_TOP + 0.0, w=7.6)
    tx = 8.55
    for i, name in enumerate(ranked):
        r = res[name]
        y = CONTENT_TOP + 0.05 + i * 1.18
        panel(s, tx, y, 4.15, 1.05, fill=ARCH_TINT[name])
        text(s, tx + 0.2, y + 0.1, 3.8, 0.35, name, size=14, bold=True, color=ARCH_COLOR[name])
        text(s, tx + 0.2, y + 0.47, 3.85, 0.55,
             f"first 100 ep.: {m(r['reward_first100'], '.1f')}  \u2192  last 100 ep.: {m(r['reward_last100'], '.1f')}",
             size=13, color=INK_SOFT)
    source(s, "Moving average over 25 episodes  |  reward_comparison.png")
    notes(s, "The curves are smoothed with a 25 episode moving average. All networks start near "
             "minus ten because the snake crashes fast at first.")

    # 16 Performance Analysis (2) ------------------------------------
    s = content_slide(prs, "Performance Analysis",
                      "Raw episodes are noisy because the apple positions are random")
    image(s, os.path.join(FOLDER, "reward_per_architecture.png"), MARGIN, CONTENT_TOP - 0.05, w=7.1)
    text(s, 8.0, CONTENT_TOP + 0.1, 4.7, 4.6, [
        [("Why noise: ", {"bold": True}),
         "one unlucky apple near the body can end a good game early."],
        [("Why we smooth: ", {"bold": True}),
         "the black line (25-episode average) shows the real trend."],
        [("Why we also test greedy: ", {"bold": True}),
         "training rewards still include \u03b5 exploration; the evaluation table does not."]],
        size=15, para_space=12)
    source(s, "reward_per_architecture.png")
    notes(s, "Each panel shows one architecture. The faint line is the cumulative reward of "
             "every single episode; the black line is the moving average.")

    # 17 Conclusion ---------------------------------------------------
    s = section_slide(prs, "Conclusion",
                      "Same algorithm, different network, different snake",
                      "", width=11.5)
    rb, rs, rc = res["Deep MLP"], res["Simple MLP"], res["CNN"]
    lessons = [
        ("Depth helped.", f"Deep MLP: {rb['eval_mean_apples']:.1f} apples per game vs "
                          f"{rs['eval_mean_apples']:.1f} for the 243-parameter Simple MLP, and it started learning ~100 episodes earlier."),
        ("Dueling learned as fast as Deep MLP", f"during training, but ended close to the Simple MLP "
                                                f"({res['Dueling MLP']['eval_mean_apples']:.1f} apples)."),
        ("Good input beats a big network.", f"The CNN has {int(rc['params']):,} parameters and "
                                           f"took {rc['train_time_s'] / 60:.0f} min, yet reached only "
                                           f"{rc['eval_mean_apples']:.1f} apples: from raw pixels it needs far more than 500 episodes."),
    ]
    for i, (b, t) in enumerate(lessons):
        y = 3.75 + i * 0.95
        circle(s, MARGIN + 0.1, y, 0.45, ACCENT, str(i + 1), size=14, color=INK)
        text(s, MARGIN + 0.75, y + 0.02, 11.3, 0.9,
             [[(b + " ", {"bold": True, "color": PAPER}), (t, {})]], size=16, color=ON_DARK)
    notes(s, "Our main lesson: the network matters. With good features a small or medium MLP "
             "learns Snake in a few hundred episodes. The CNN could learn the same thing from the "
             "image, but it needs much more data and time.")

    return prs, d, res


if __name__ == "__main__":
    prs, d, res = build()
    out = os.path.join(FOLDER, "Assignment4_Snake_DQN_Architectures.pptx")
    prs.save(out)
    print("saved", out)
