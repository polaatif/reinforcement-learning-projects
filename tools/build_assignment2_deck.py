"""Builds the Assignment 2 deck from the real program output.

Run the program first (they write run_output.txt and cumulative_reward.png),
then:  python build_assignment2_deck.py
"""

import os
import re
import sys

sys.path.insert(0, r"C:\Users\polaa\.claude\skills\pro-presentation")
from deckkit import *  # noqa

ROOT = os.path.dirname(os.path.abspath(__file__))

LAYOUT = [
    "S....",
    ".##T.",
    "...#.",
    ".T...",
    "..#.G",
]
ARROW = {"<": "\u2190", "v": "\u2193", ">": "\u2192", "^": "\u2191"}
ACTION_NAMES = ["LEFT", "DOWN", "RIGHT", "UP"]
GAMMA = 0.9


# ------------------------------------------------------------------
# Read the numbers from the program output
# ------------------------------------------------------------------

def parse_output(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    out = {"q": {}, "policy": []}

    for ln in lines:
        m = re.match(r"\s+(\d+)\s+([S.TG])\s+(.+)$", ln)
        if m and "Step" not in ln:
            vals = m.group(3).split()
            if len(vals) == 4:
                out["q"][int(m.group(1))] = [None if v == "-" else float(v) for v in vals]

    i = next(k for k, ln in enumerate(lines) if "LEARNED POLICY" in ln)
    out["policy"] = [lines[i + 1 + r].split() for r in range(5)]

    for ln in lines:
        if ln.startswith("Average reward, first 100"):
            out["avg_first"] = float(ln.split(":")[1])
        if ln.startswith("Average reward, last 100"):
            out["avg_last"] = float(ln.split(":")[1])
        if ln.startswith("Total reward:"):
            out["final_reward"] = int(ln.split(":")[1])
        if ln.startswith("Steps:"):
            out["final_steps"] = int(ln.split(":")[1])

    out["incremental"] = re.findall(
        r"n=(\d): Q = (-?[\d.]+) \+ \(1/\d\) \* \((-?[\d.]+) - \((-?[\d.]+)\)\) = (-?[\d.]+)",
        "\n".join(lines))

    out["fv_rows"] = re.findall(
        r"^\s*(\d+)\s+(\d+)\s+(LEFT|DOWN|RIGHT|UP)\s+(-?\d+)\s+(-?[\d.]+)\s+(Yes|No)",
        "\n".join(lines), re.M)

    m = re.search(r"of \(state 0, RIGHT\): \[([^\]]+)\]", "\n".join(lines))
    if m:
        out["first_three"] = [float(v) for v in m.group(1).split(",")]
        out["first_three_avg"] = float(re.search(r"Average of these three = (-?[\d.]+)",
                                                 "\n".join(lines)).group(1))
        m2 = re.search(r"average of (\d+) returns = (-?[\d.]+)", "\n".join(lines))
        out["final_q0r_n"], out["final_q0r"] = int(m2.group(1)), float(m2.group(2))
    return out


def m(v, fmt=".1f"):
    """Number with a real minus sign for slide text."""
    return format(v, fmt).replace("-", "−")


def sum_expr(vals, fmt=".4f"):
    """(a + b + c) written with proper signs: (−10.3 − 15.9 − 11.0)."""
    out = m(vals[0], fmt)
    for v in vals[1:]:
        out += (" − " if v < 0 else " + ") + format(abs(v), fmt)
    return f"({out})"


def greedy_path(policy):
    moves = {"<": (0, -1), "v": (1, 0), ">": (0, 1), "^": (-1, 0)}
    r, c, path = 0, 0, [(0, 0)]
    for _ in range(30):
        ch = policy[r][c]
        if ch not in moves:
            break
        dr, dc = moves[ch]
        r, c = r + dr, c + dc
        path.append((r, c))
        if LAYOUT[r][c] in "GT":
            break
    return path


def learned_path_returns():
    """Returns of the 8-step learned path, computed backwards."""
    rewards = [-1] * 7 + [20]
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + GAMMA * G
        out.append(G)
    return list(reversed(out)), rewards


# ------------------------------------------------------------------
# Shared game slides (same game in both assignments)
# ------------------------------------------------------------------

def tile_numbers(r, c, ch):
    if ch == "#":
        return ""
    return str(r * 5 + c)


def game_slides(prs, algo_name):

    # Introduction
    s = content_slide(prs, "Introduction",
                      "A mouse learns the shortest safe way to the cheese")
    bullets(s, MARGIN, CONTENT_TOP + 0.2, 6.6, 4.2, [
        [("Game: ", {"bold": True}), ("Mouse Maze, a 5 \u00d7 5 grid we wrote in Python",)],
        [("Objective: ", {"bold": True}), ("reach the cheese (G) in as few steps as possible "
                                           "without stepping on a trap (T)",)],
        [("Idea: ", {"bold": True}), (f"the mouse does not know the maze. It plays complete "
                                      f"episodes and learns Q(s,a) with {algo_name}",)],
        [("Result: ", {"bold": True}), ("after training it takes the shortest 8-step path",)],
    ], size=18, gap=14)
    board(s, 8.1, CONTENT_TOP + 0.05, 0.8, LAYOUT,
          labels=lambda r, c, ch: {"S": "M", "G": "G", "T": "T"}.get(ch, ""))
    text(s, 8.1, 6.25, 4.4, 0.4, "M = mouse (start)   T = trap   G = cheese   dark = wall",
         size=12, color=MUTED)
    notes(s, "Our game is Mouse Maze. The mouse starts in the top-left corner and has to "
             "reach the cheese in the bottom-right corner. There are walls it cannot pass "
             "and two traps that end the game. The agent starts with no knowledge and "
             f"learns only from the episodes it plays, using {algo_name}.")

    # Game description
    s = content_slide(prs, "Game Description",
                      "The mouse moves until it eats the cheese, hits a trap, or times out")
    steps = [
        ("Start", "Every episode starts on tile 0 (top-left)."),
        ("Move", "Each turn the mouse picks LEFT, DOWN, RIGHT or UP."),
        ("Walls", "Walking into a wall or the edge keeps it on the same tile."),
        ("End", "Cheese = win, trap = lose, or the episode is cut after 50 steps."),
    ]
    for i, (h, d) in enumerate(steps):
        x = MARGIN + i * 3.06
        panel(s, x, CONTENT_TOP + 0.35, 2.8, 2.6, fill=PANEL)
        circle(s, x + 0.25, CONTENT_TOP + 0.6, 0.55, ACCENT, str(i + 1), size=18, color=INK)
        text(s, x + 0.25, CONTENT_TOP + 1.35, 2.3, 0.4, h, size=20, bold=True)
        text(s, x + 0.25, CONTENT_TOP + 1.8, 2.35, 1.1, d, size=15, color=INK_SOFT)
    panel(s, MARGIN, 5.15, SLIDE_W - 2 * MARGIN, 1.05, fill=ACCENT_TINT)
    text(s, MARGIN + 0.3, 5.3, SLIDE_W - 2 * MARGIN - 0.6, 1.0, [
        [("Why this is a real decision problem: ", {"bold": True}),
         ("two routes have the same length, one passes next to a trap, and a wrong turn "
          "early on wastes steps. The mouse has to learn which action is best on every tile.",)]],
        size=16)
    notes(s, "The rules are simple. The mouse starts on tile 0 and moves one tile per turn. "
             "Walls and the edge of the maze block it, so it stays where it is. The episode "
             "ends when it reaches the cheese, steps on a trap, or after 50 steps.")

    # Game environment
    s = content_slide(prs, "Game Environment",
                      "The agent and the maze talk through actions, states and rewards")
    panel(s, 1.0, 2.45, 3.6, 2.4, fill=INK)
    text(s, 1.0, 2.75, 3.6, 0.5, "Agent", size=24, color=PAPER, bold=True, align="center")
    text(s, 1.0, 3.3, 3.6, 1.2, "the mouse\nchooses actions with\n\u03b5-greedy on Q(s,a)",
         size=15, color="C9D3DF", align="center")
    panel(s, 8.7, 2.45, 3.6, 2.4, fill=PANEL, line=LINE)
    text(s, 8.7, 2.75, 3.6, 0.5, "Environment", size=24, bold=True, align="center")
    text(s, 8.7, 3.3, 3.6, 1.2, "class MouseMaze\nreset()  step(action)\nrender()",
         size=15, color=INK_SOFT, align="center")
    arrow(s, 4.75, 3.05, 8.55, 3.05, color=ACCENT, width=3)
    text(s, 4.9, 2.55, 3.5, 0.4, "action  a\u209c", size=17, bold=True, align="center")
    arrow(s, 8.55, 4.3, 4.75, 4.3, color=INK_SOFT, width=3)
    text(s, 4.9, 4.4, 3.5, 0.4, "next state s\u209c\u208a\u2081, reward r\u209c\u208a\u2081",
         size=17, bold=True, align="center")
    bullets(s, MARGIN, 5.45, SLIDE_W - 2 * MARGIN, 1.4, [
        "step(action) returns next_state, reward, terminated, truncated, like a Gymnasium environment",
        "We did not use Gymnasium: the maze, rules and rewards are our own Python class",
    ], size=16, gap=8)
    notes(s, "This is the usual agent-environment loop. The agent sends an action, the "
             "environment answers with the next state and a reward. Our MouseMaze class "
             "has reset and step methods that work like Gymnasium, but we wrote it ourselves.")

    # State space
    s = content_slide(prs, "State Space",
                      "Each tile is a state: 25 numbers, 21 of them real states")
    board(s, MARGIN + 0.2, CONTENT_TOP + 0.05, 0.8, LAYOUT, labels=tile_numbers, size=16)
    rows = [["Tile", "States", "Meaning"],
            ["Start S", "0", "where every episode begins"],
            ["Floor", "1-7, 9-12, 14, 15, 17-23", "normal tiles"],
            ["Wall #", "6, 7, 13, 22", "blocked, never a state"],
            ["Trap T", "8, 16", "terminal, lose"],
            ["Cheese G", "24", "terminal, win"]]
    rows[2][1] = "1-5, 9-12, 14, 15, 17-21, 23"
    table(s, 6.0, CONTENT_TOP + 0.1, 6.7, rows, col_widths=[1.5, 2.8, 2.4], row_h=0.5,
          size=14, align=["left", "left", "left"])
    text(s, 6.0, 5.25, 6.7, 1.2,
         "state = row \u00d7 5 + column. Example: row 1, column 4 \u2192 state 9.",
         size=16, color=INK_SOFT)
    notes(s, "We number the tiles from 0 to 24, row by row, so state = row times 5 plus "
             "column. Walls can never be entered, so 21 states are real. Traps and "
             "the cheese are terminal states.")

    # Action space
    s = content_slide(prs, "Action Space",
                      "Four moves are available on every tile")
    acts = [("0", "LEFT", "\u2190", "column \u2212 1"), ("1", "DOWN", "\u2193", "row + 1"),
            ("2", "RIGHT", "\u2192", "column + 1"), ("3", "UP", "\u2191", "row \u2212 1")]
    for i, (idx, name, arr, eff) in enumerate(acts):
        x = MARGIN + i * 3.06
        panel(s, x, CONTENT_TOP + 0.35, 2.8, 2.9, fill=PANEL)
        text(s, x, CONTENT_TOP + 0.5, 2.8, 1.2, arr, size=60, bold=True, align="center",
             color=INK)
        text(s, x, CONTENT_TOP + 1.75, 2.8, 0.45, name, size=22, bold=True, align="center")
        text(s, x, CONTENT_TOP + 2.25, 2.8, 0.4, f"action {idx}  \u2022  {eff}", size=14,
             color=MUTED, align="center")
    text(s, MARGIN, 5.4, SLIDE_W - 2 * MARGIN, 1.2, [
        [("Same order as FrozenLake in the section code: ", {"bold": True}),
         ("0 = LEFT, 1 = DOWN, 2 = RIGHT, 3 = UP. All four actions are always allowed; "
          "a move into a wall simply does nothing except cost a step.",)]], size=16)
    notes(s, "The mouse has four actions, numbered like FrozenLake in our section code. "
             "Every action is allowed on every tile. If the move hits a wall or the edge, "
             "the mouse stays in place and still pays the step cost.")

    # Transition rules
    s = content_slide(prs, "Transition Rules",
                      "Moves are deterministic: same tile + same action = same result")
    rows = [["Situation", "Next state", "Reward", "Episode"],
            ["Move onto a floor tile", "the neighbour tile", "\u22121", "continues"],
            ["Move into a wall or edge", "same tile (no move)", "\u22121", "continues"],
            ["Move onto a trap T", "trap tile", "\u221220", "ends (lose)"],
            ["Move onto the cheese G", "cheese tile", "+20", "ends (win)"],
            ["50th step reached", "wherever it is", "as above", "cut (truncated)"]]
    table(s, MARGIN, CONTENT_TOP + 0.1, 7.4, rows, col_widths=[2.6, 2.1, 1.1, 1.6],
          row_h=0.55, size=14, align=["left", "left", "center", "left"],
          cell_fills={(3, 2): BAD_TINT, (4, 2): GOOD_TINT})
    mini = ["S....", ".##T."]
    board(s, 8.6, CONTENT_TOP + 0.2, 0.7, mini,
          labels=lambda r, c, ch: "T" if ch == "T" else ("" if ch == "#" else str(r * 5 + c)),
          size=15)
    text(s, 8.6, CONTENT_TOP + 1.85, 4.1, 2.6, [
        [("state 1 + DOWN", {"bold": True}), (" \u2192 wall below, stays on 1, reward \u22121",)],
        [("state 3 + DOWN", {"bold": True}), (" \u2192 trap 8, episode ends, reward \u221220",)],
        [("state 3 + RIGHT", {"bold": True}), (" \u2192 state 4, reward \u22121",)],
    ], size=15, para_space=10)
    notes(s, "The transition logic is in the step method. The new position is the old one "
             "plus the move. If that lands outside the grid or on a wall, the mouse stays. "
             "Landing on a trap or the cheese ends the episode, and after 50 steps we cut it.")

    # Reward function
    s = content_slide(prs, "Reward Function",
                      "Step costs favor short paths; a trap costs more than getting lost")
    stat(s, MARGIN, CONTENT_TOP + 0.25, 2.85, "\u22121", "every step (also wall bumps)")
    stat(s, MARGIN + 3.05, CONTENT_TOP + 0.25, 2.85, "\u221220", "stepping on a trap",
         color=BAD, tint=BAD_TINT)
    stat(s, MARGIN + 6.1, CONTENT_TOP + 0.25, 2.85, "+20", "reaching the cheese",
         color=GOOD, tint=GOOD_TINT)
    stat(s, MARGIN + 9.15, CONTENT_TOP + 0.25, 2.98, "+13", "best episode: 7 \u00d7 (\u22121) + 20",
         tint=ACCENT_TINT)
    panel(s, MARGIN, 4.3, SLIDE_W - 2 * MARGIN, 1.85, fill=PANEL)
    text(s, MARGIN + 0.3, 4.5, SLIDE_W - 2 * MARGIN - 0.6, 1.9, [
        [("Why \u221220 and not \u221210? ", {"bold": True}),
         ("With \u03b3 = 0.9, wandering forever costs at most "
          "\u22121 \u2212 0.9 \u2212 0.81 \u2212 \u2026 = \u221210. A first try with a "
          "trap of \u221210 made the trap exactly as bad as getting lost, so the mouse could "
          "not tell them apart. With \u221220 the trap is always the worst choice.",)],
        [("Discount factor: ", {"bold": True}),
         ("\u03b3 = 0.9 for the whole training, so the same cheese is worth more when it is "
          "reached sooner.",)]], size=16, para_space=10)
    notes(s, "Every step costs minus one, so shorter paths are better. The trap gives minus "
             "twenty and the cheese plus twenty. We tried minus ten for the trap first, but "
             "with gamma 0.9 wandering also adds up to about minus ten, so we made the trap "
             "worse. The best possible episode total is plus thirteen.")


# ------------------------------------------------------------------
# Shared result slides
# ------------------------------------------------------------------

def decor_board(slide, x, y, tile, path=None, policy=None):
    """Board on the dark title/closing slides (the deck's motif)."""
    def lab(r, c, ch):
        if ch in "TG":
            return ch
        if ch == "S" and not policy:
            return "M"
        if policy and (r, c) in (path or set()) and ch in ".S":
            return ARROW.get(policy[r][c], "")
        return ""
    board(slide, x, y, tile, LAYOUT, labels=lab, size=int(tile * 26),
          mark=set(path or []), mark_fill=ACCENT, wall_fill="4A5A70")


def closing_slide(prs, title, subtitle, data):
    s = section_slide(prs, "Conclusion", title, subtitle, width=7.3)
    decor_board(s, 8.75, 1.7, 0.78, path=greedy_path(data["policy"]), policy=data["policy"])
    return s


def results_slides(prs, data, folder, algo_name, q_note, phases):

    path = greedy_path(data["policy"])
    path_states = [r * 5 + c for r, c in path if LAYOUT[r][c] not in "G"]

    # Q-values
    s = content_slide(prs, "Results: Final Q-Values",
                      "On the learned path, the chosen action always has the highest Q-value")
    rows = [["State", "LEFT", "DOWN", "RIGHT", "UP", "Best"]]
    fills = {}
    for i, st in enumerate(path_states, start=1):
        q = data["q"][st]
        best = max(range(4), key=lambda a: -1e9 if q[a] is None else q[a])
        rows.append([str(st)] + ["-" if v is None else f"{v:.3f}" for v in q]
                    + [ACTION_NAMES[best]])
        fills[(i, best + 1)] = ACCENT_TINT
    table(s, MARGIN, CONTENT_TOP + 0.05, 7.6, rows,
          col_widths=[0.9, 1.3, 1.3, 1.3, 1.3, 1.5], row_h=0.47, size=14,
          cell_fills=fills, mono_cols=(1, 2, 3, 4))
    bullets(s, 8.7, CONTENT_TOP + 0.15, 4.0, 4.6, [
        "Values grow as the mouse gets closer to the cheese: state 19 DOWN is +20 (one step from the goal)",
        "Moves into a trap have exactly \u221220 (state 3 DOWN, state 9 LEFT)",
        q_note,
        "The full table for all 21 non-wall states is printed by the program",
    ], size=15, gap=10)
    notes(s, "This table shows the final Q-values for the states on the path the mouse "
             "follows. The highlighted cell is the best action. Values rise as the mouse "
             "gets closer to the cheese, and every move into a trap is exactly minus 20.")

    # Policy
    s = content_slide(prs, "Results: Learned Policy",
                      f"The greedy policy reaches the cheese in {data['final_steps']} steps with reward {data['final_reward']:+d}")

    def pol_label(r, c, ch):
        if ch in "#":
            return ""
        if ch in "TG":
            return ch
        return ARROW.get(data["policy"][r][c], "?")
    board(s, MARGIN + 0.2, CONTENT_TOP + 0.05, 0.8, LAYOUT, labels=pol_label, size=24,
          mark=set(path))
    bullets(s, 5.6, CONTENT_TOP + 0.2, 7.1, 4.4, [
        "Highlighted tiles: the path the mouse takes when it always picks the best action",
        "It goes right along the top row, then down the right column: 8 moves, the shortest possible",
        "Next to the trap (state 3) the arrow points right, away from danger",
        "Tiles off the path still have a sensible arrow, but they were visited less, so they are less reliable",
    ], size=17, gap=12)
    notes(s, "Each arrow is the action with the highest Q-value on that tile. Following the "
             "arrows from the start gives the highlighted path: four moves right and four "
             "down, which is the shortest route. The final test game took 8 steps and "
             f"scored {data['final_reward']}.")

    # Performance
    s = content_slide(prs, "Performance Analysis",
                      f"Average reward rose from {m(data['avg_first'])} to {m(data['avg_last'])} (best possible +13)")
    image(s, os.path.join(folder, "cumulative_reward.png"), MARGIN + 0.25, CONTENT_TOP - 0.05,
          w=11.6)
    a, b = phases
    cols = [
        (f"Episodes 1\u2013{a}", "\u03b5 is high and many pairs are untried, so episodes often hit the 50-step limit or a trap."),
        (f"Episodes {a}\u2013{b}", "Returns of good actions build up, the moving average climbs and episodes get shorter."),
        (f"Episodes {b}\u20132000", "Close to +13 every time. Dips are the 5% random moves that \u03b5-greedy keeps."),
    ]
    for i, (h, d) in enumerate(cols):
        x = MARGIN + i * 4.1
        text(s, x, 5.95, 3.85, 0.35, h, size=15, bold=True, color="B07A00")
        text(s, x, 6.28, 3.85, 0.9, d, size=13, color=INK_SOFT)
    notes(s, "The left plot is the total reward of each episode with a 50-episode moving "
             "average. The right plot is the episode length. Early on the mouse wanders and "
             "often hits the 50-step limit. Then it learns, the reward climbs to about 12 "
             "and episodes drop to around 8 steps. The small dips at the end come from "
             "the 5 percent of random actions.")


# ------------------------------------------------------------------
# Assignment 2: Incremental Mean
# ------------------------------------------------------------------

def build_assignment2():
    folder = os.path.join(ROOT, "Assignment 2")
    data = parse_output(os.path.join(folder, "run_output.txt"))
    prs = new_deck()
    name = "the Incremental Mean"

    s = title_slide(prs, "Reinforcement Learning \u2022 Assignment 2",
                    "Mouse Maze: Learning Action Values with the Incremental Mean",
                    "A grid game written in Python, solved with Monte Carlo episodes and "
                    "Q(s,a) \u2190 Q(s,a) + (1/N)(G \u2212 Q(s,a))",
                    footer="Team members: ________________________________")
    decor_board(s, 8.75, 1.7, 0.78)

    game_slides(prs, name)

    # Incremental mean method
    s = content_slide(prs, "Incremental Mean Method",
                      "Q is a running average of returns, updated one episode at a time")
    formula(s, MARGIN, CONTENT_TOP + 0.1, SLIDE_W - 2 * MARGIN, 1.3, [
        ("Q(s,a) \u2190 ", INK), ("Q(s,a)", INK_SOFT), (" + ", INK),
        ("1/N(s,a)", "B07A00"), (" \u00b7 ( ", INK), ("G", GOOD), (" \u2212 ", INK),
        ("Q(s,a)", INK_SOFT), (" )", INK)], size=32)
    parts = [("Q(s,a)", "old estimate: the average of the returns seen so far"),
             ("N(s,a)", "visit counter, +1 before each update, so 1/N gets smaller"),
             ("G", "return of the episode from that step: the new sample"),
             ("G \u2212 Q", "the error: how far the new sample is from the old average")]
    for i, (k, d) in enumerate(parts):
        x = MARGIN + (i % 2) * 6.15
        y = 3.55 + (i // 2) * 1.05
        text(s, x, y, 1.5, 0.5, k, size=20, bold=True, color="B07A00")
        text(s, x + 1.55, y + 0.04, 4.4, 0.9, d, size=15, color=INK_SOFT)
    text(s, MARGIN, 5.75, SLIDE_W - 2 * MARGIN, 1.0, [
        [("Why it works: ", {"bold": True}),
         ("Q\u2099 = (1/n)(G\u2099 + (n\u22121)Q\u2099\u208b\u2081) = Q\u2099\u208b\u2081 + (1/n)(G\u2099 \u2212 Q\u2099\u208b\u2081). "
          "Same result as sum / count, but we never store the sum or a list of returns.",)]],
        size=15)
    notes(s, "Instead of keeping all returns and dividing by the count, we update the "
             "average after each episode. The new estimate is the old one plus one over N "
             "times the error. With one over N this gives exactly the normal average.")

    # Return calculation
    G, rewards = learned_path_returns()
    s = content_slide(prs, "Return Calculation",
                      "G is computed backwards from the end: G\u209c = r\u209c\u208a\u2081 + 0.9 \u00b7 G\u209c\u208a\u2081")
    rows = [["t", "State", "Action", "Reward", "Calculation", "G\u209c"]]
    states = [0, 1, 2, 3, 4, 9, 14, 19]
    acts = ["RIGHT"] * 4 + ["DOWN"] * 4
    nxt = 0.0
    for t in range(7, -1, -1):
        calc = f"{rewards[t]} + 0.9 \u00d7 {nxt:.4f}"
        rows.insert(1, [str(t), str(states[t]), acts[t], f"{rewards[t]:+d}", calc, f"{G[t]:.4f}"])
        nxt = G[t]
    table(s, MARGIN, CONTENT_TOP + 0.05, 8.3, rows,
          col_widths=[0.6, 0.9, 1.2, 1.1, 3.0, 1.5], row_h=0.44, size=14,
          highlight={1}, mono_cols=(4, 5))
    text(s, 9.3, CONTENT_TOP + 0.2, 3.4, 3.8, [
        [("Episode: ", {"bold": True}), ("the learned 8-step path to the cheese.",)],
        [("Start at the end: ", {"bold": True}), ("G\u2087 = +20 because nothing comes after the cheese.",)],
        [("Each step back ", {"bold": True}), ("multiplies by 0.9 and adds the \u22121 step cost.",)],
        [("Eligible pairs: ", {"bold": True}), ("only the first visit of each (s,a) in an episode is used.",)],
    ], size=15, para_space=12)
    notes(s, "To get the return we start at the last step and go backwards. The last step "
             "gets plus 20. Each earlier step is its own reward plus 0.9 times the return "
             "after it. The start state gets 4.35 on this path.")

    # Numerical example (incremental mean)
    s = content_slide(prs, "Numerical Example",
                      "Three real updates of Q(0, RIGHT) taken from our training run")
    rows = [["n", "Old Q", "Return G", "Update: Q + (G \u2212 Q) / n", "New Q"]]
    for n, old, g, _, new in data["incremental"]:
        rows.append([n, old, g, f"{old} + ({g} \u2212 ({old})) / {n}", new])
    table(s, MARGIN, CONTENT_TOP + 0.1, SLIDE_W - 2 * MARGIN, rows,
          col_widths=[0.6, 1.7, 1.7, 6.1, 2.03], row_h=0.6, size=15, mono_cols=(1, 2, 3, 4))
    vals = [float(r[2]) for r in data["incremental"]]
    avg = sum(vals) / 3
    panel(s, MARGIN, 4.45, 5.9, 2.0, fill=ACCENT_TINT)
    text(s, MARGIN + 0.3, 4.65, 5.3, 1.7, [
        [("Check with a normal average", {"bold": True})],
        [(f"{sum_expr(vals)} / 3", {"font": MONO, "size": 14})],
        [(f"= {m(avg, '.4f')}", {"font": MONO, "size": 14})],
        [("Same as the incremental result, without storing a sum.",)]],
        size=16, para_space=6)
    panel(s, 6.75, 4.45, 5.98, 2.0, fill=PANEL)
    text(s, 7.05, 4.65, 5.4, 1.7, [
        [("Early returns are negative", {"bold": True})],
        [(f"In the first episodes the mouse wanders, so G is around \u221210 to \u221216. "
          f"After 2000 episodes Q(0, RIGHT) = {m(data['q'][0][2], '.3f')}, the best action at the start.",)]],
        size=15, para_space=6)
    notes(s, "These three lines come straight from the program output. Each new Q is the "
             "old Q plus the error divided by n. If we take the normal average of the three "
             "returns we get the same number, which shows the formula is correct.")

    # Action selection
    s = content_slide(prs, "Action Selection: Epsilon-Greedy",
                      "Explore a lot at first, then mostly follow the best Q-value")
    panel(s, MARGIN, CONTENT_TOP + 0.1, 5.9, 2.4, fill=PANEL)
    text(s, MARGIN + 0.3, CONTENT_TOP + 0.3, 5.3, 2.1, [
        [("Each step: draw x in [0, 1)", {"bold": True})],
        [("x < \u03b5  \u2192  random action (explore)",)],
        [("otherwise \u2192  argmax\u2090 Q(s,a), ties broken at random",)],
        [("After each episode: \u03b5 \u2190 max(0.05, \u03b5 \u00d7 0.998)",
          {"font": MONO, "size": 14})]], size=17, para_space=10)
    stat(s, 6.75, CONTENT_TOP + 0.1, 1.9, "1.0", "\u03b5 at episode 0")
    stat(s, 8.8, CONTENT_TOP + 0.1, 1.9, "0.37", "after 500")
    stat(s, 10.85, CONTENT_TOP + 0.1, 1.88, "0.05", "from ~1497 on", tint=ACCENT_TINT)
    text(s, MARGIN, 4.6, SLIDE_W - 2 * MARGIN, 1.8, [
        [("Worked check: ", {"bold": True}),
         ("0.998\u2075\u2070\u2070 = 0.368, and 0.998\u207f = 0.05 gives n = ln(0.05) / ln(0.998) \u2248 1497. "
          "The program prints \u03b5 = 0.368 at episode 500 and 0.050 at episode 1500.",)],
        [("Why keep 5%? ", {"bold": True}),
         ("Monte Carlo only learns about actions it tries, so some exploration never stops.",)]],
        size=16, para_space=10)
    notes(s, "We use epsilon-greedy. With probability epsilon the mouse picks a random "
             "action, otherwise the action with the highest Q. Epsilon starts at 1 and is "
             "multiplied by 0.998 after each episode until it reaches 0.05.")

    implementation_slides(prs, assignment=2)
    results_slides(prs, data, folder, name,
                   f"Q(0, RIGHT) = {m(data['q'][0][2], '.3f')} is the best value in the start state",
                   phases=(350, 1000))

    # Conclusion
    s = closing_slide(prs,
                      "The incremental mean turned random wandering into the shortest path",
                      f"Average reward went from {m(data['avg_first'])} to {m(data['avg_last'])}. "
                      "The greedy policy reaches the cheese in 8 steps (+13), avoids both traps, "
                      "and Q(s,a) is learned without storing any list of returns.", data)
    notes(s, "To sum up: we built our own maze game, defined states, actions, transitions "
             "and rewards, and learned Q with the incremental mean over 2000 episodes. The "
             "mouse now finds the shortest safe path. A limit is that 1/N gives old, "
             "exploratory episodes the same weight as new ones.")

    out = os.path.join(folder, "Assignment2_Mouse_Maze_Incremental_Mean.pptx")
    prs.save(out)
    return out


# ------------------------------------------------------------------
# Implementation slides (structure + core code)
# ------------------------------------------------------------------

def implementation_slides(prs, assignment):

    agent = "IncrementalMeanAgent" if assignment == 2 else "FirstVisitMonteCarlo"
    fname = "maze_incremental_mean.py" if assignment == 2 else "maze_first_visit_mc.py"

    s = content_slide(prs, "Implementation",
                      f"{fname} follows the STEP structure of our section code")
    parts = [
        ("STEP 1", "Configuration", "\u03b3, \u03b5, episodes, rewards, LAYOUT"),
        ("STEP 2", "MouseMaze", "reset(), step(), render(): the game"),
        ("STEP 3", agent, "Q = 0, " + ("N = 0" if assignment == 2 else "empty return lists")
         + ", \u03b5-greedy"),
        ("STEP 4", "train()", "generate_episode() then update(), 2000 times"),
        ("STEP 5+", "Results", "print Q and policy, plot rewards, play final game"),
    ]
    for i, (k, h, d) in enumerate(parts):
        y = CONTENT_TOP + 0.05 + i * 0.98
        panel(s, MARGIN, y, SLIDE_W - 2 * MARGIN, 0.82, fill=PANEL if i % 2 == 0 else PAPER,
              line=None if i % 2 == 0 else LINE)
        circle(s, MARGIN + 0.2, y + 0.16, 0.5, INK if i != 3 else ACCENT, str(i + 1), size=15,
               color=PAPER if i != 3 else INK)
        text(s, MARGIN + 0.95, y + 0.08, 1.3, 0.66, k, size=14, color=MUTED, bold=True,
             anchor="middle")
        text(s, MARGIN + 2.25, y + 0.08, 3.6, 0.66, h, size=19, bold=True, anchor="middle",
             font=FONT if h in ("Configuration", "Results") else MONO)
        text(s, MARGIN + 6.0, y + 0.08, 6.0, 0.66, d, size=16, color=INK_SOFT, anchor="middle")
    notes(s, "The code is split into steps like our section code. First the settings, then "
             "the MouseMaze class with reset and step, then the agent class, the training "
             "loop, and finally the functions that print and plot the results.")

    s = content_slide(prs, "Implementation: Core Update",
                      "update() turns one finished episode into new Q-values")
    if assignment == 2:
        lines = [
            "# 1. returns from the end of the episode",
            "G = 0.0",
            "for t in range(len(episode) - 1, -1, -1):",
            "    G = episode[t][2] + self.gamma * G",
            "    returns[t] = G",
            "",
            "# 2. eligible pairs = first visit only",
            "if pair in visited_pairs: continue",
            "",
            "# 3. incremental mean",
            "self.N[state, action] += 1",
            "n = self.N[state, action]",
            "self.Q[state, action] = old_q + (1 / n) * (G - old_q)",
        ]
        hl = (10, 12)
        notes_txt = [
            "Return G for every step, computed backwards with \u03b3 = 0.9.",
            "Each (s, a) is updated at most once per episode.",
            "N is increased first, then Q moves 1/N of the way toward G.",
        ]
    else:
        lines = [
            "# 1. returns from the end of the episode",
            "G = 0.0",
            "for t in range(len(episode) - 1, -1, -1):",
            "    G = episode[t][2] + self.gamma * G",
            "    G_list[t] = G",
            "",
            "# 2. first visit of every pair",
            "if pair not in first_visit: first_visit[pair] = t",
            "",
            "# 3. average of first-visit returns",
            "self.returns[pair].append(G_list[t])",
            "self.Q[state, action] = np.mean(self.returns[pair])",
            "# 4. greedy policy improvement",
        ]
        hl = (10, 11)
        notes_txt = [
            "Return G for every step, computed backwards with \u03b3 = 0.9.",
            "Only the first occurrence of each (s, a) in the episode is kept.",
            "Q is the mean of the list, then the policy is made greedy.",
        ]
    code_block(s, MARGIN, CONTENT_TOP + 0.05, 7.7, 3.95, lines, highlight=hl, size=13,
               title=f"{agent}.update()")
    for i, d in enumerate(notes_txt):
        numbered_note(s, 8.75, CONTENT_TOP + 0.3 + i * 1.45, 3.98, i + 1, d, size=15)
    notes(s, "This is the heart of the program. First we compute the return of every step "
             "backwards. Then we keep only the first visit of each pair. Then we update Q: "
             + ("with the incremental mean formula." if assignment == 2
                else "as the average of its list of returns, and we improve the policy."))


if __name__ == "__main__":
    print(build_assignment2())
