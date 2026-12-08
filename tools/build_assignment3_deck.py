"""Builds the Assignment 3 deck (Snakes and Ladders, First-Visit Monte Carlo)
from the real program output, in the "jungle" theme.

Run Assignment 3/snakes_ladders_first_visit_mc.py first (it writes
run_output.txt and cumulative_reward.png), then:  python build_assignment3_deck.py
"""

import os
import re
import sys

sys.path.insert(0, r"C:\Users\polaa\.claude\skills\pro-presentation")
import deckkit
deckkit.set_theme("jungle")
from deckkit import *  # noqa  (after set_theme, so the jungle colors are imported)

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(ROOT, "Assignment 3")

LADDERS = {3: 11, 9: 17}
SNAKES = {14: 4, 19: 7, 22: 12}
FINAL = 24
ACTION_NAMES = ["SHORT", "LONG"]
PLAYABLE = [s for s in range(FINAL) if s not in LADDERS and s not in SNAKES]


# ------------------------------------------------------------------
# Read the numbers from the program output
# ------------------------------------------------------------------

def parse_output(path):
    txt = open(path, encoding="utf-8").read()
    out = {"q": {}}

    q_block = txt.split("STEP 6A")[1].split("STEP 6B")[0]
    for st, a, b in re.findall(r"^\s+(\d+)\s+(-?[\d.]+|-)\s+(-?[\d.]+|-)\s*$", q_block, re.M):
        out["q"][int(st)] = [float(a), float(b)]

    pol = re.search(r"^action:(.+)$", txt, re.M).group(1).split()
    out["policy"] = {i: ch for i, ch in enumerate(pol)}

    out["avg_first"] = float(re.search(r"Average reward, first 100 episodes:\s*(-?[\d.]+)", txt).group(1))
    out["avg_last"] = float(re.search(r"Average reward, last 100 episodes:\s*(-?[\d.]+)", txt).group(1))

    out["fv_rows"] = re.findall(
        r"^\s*(\d+)\s+(\d+)\s+(SHORT|LONG)\s+(\d)\s+(\d+)\s+(-?\d+)\s+(-?[\d.]+)\s+(Yes|No)",
        txt, re.M)

    m = re.search(r"of \(state 0, SHORT\): \[([^\]]+)\]", txt)
    out["first_three"] = [float(v) for v in m.group(1).split(",")]
    out["first_three_avg"] = float(re.search(r"Average of these three = (-?[\d.]+)", txt).group(1))
    m2 = re.search(r"average of (\d+) returns = (-?[\d.]+)", txt)
    out["final_q0_n"], out["final_q0"] = int(m2.group(1)), float(m2.group(2))

    comp = {}
    for name in ("learned policy", "always SHORT", "always LONG"):
        comp[name] = float(re.search(rf"{name}\s+(-?[\d.]+)", txt).group(1))
    out["compare"] = comp

    out["final_reward"] = int(re.search(r"Total reward:\s*(-?\d+)", txt).group(1))
    out["final_turns"] = int(re.search(r"Turns:\s*(\d+)", txt).group(1))
    return out


def m(v, fmt=".1f"):
    """Number with a real minus sign for slide text."""
    return format(v, fmt).replace("-", "\u2212")


def sum_expr(vals, fmt=".4f"):
    out = m(vals[0], fmt)
    for v in vals[1:]:
        out += (" \u2212 " if v < 0 else " + ") + format(abs(v), fmt)
    return f"({out})"


# ------------------------------------------------------------------
# Board drawing (track of numbered circles, the deck's motif)
# ------------------------------------------------------------------

def draw_board(slide, x, y, d=0.62, gap=0.16, labels=None, dark=False, show_links=True):
    """labels: optional {square: text} to replace the square numbers."""

    def style(n):
        lab = str(n) if labels is None else labels.get(n, str(n))
        if n == 0:
            return GOOD_TINT, GOOD, lab, GOOD
        if n == FINAL:
            return ACCENT, INK, lab, None
        if n in LADDERS:
            return GOOD, PAPER, lab, None
        if n in SNAKES:
            return BAD, PAPER, lab, None
        return (PANEL if not dark else "E3ECE6"), INK_SOFT, lab, None

    def links(centres):
        # drawn behind the circles, centre to centre
        for a, b in LADDERS.items():
            (x1, y1), (x2, y2) = centres[a], centres[b]
            arrow(slide, x1, y1, x2, y2, color=GOOD, width=6)
        for a, b in SNAKES.items():
            (x1, y1), (x2, y2) = centres[a], centres[b]
            arrow(slide, x1, y1, x2, y2, color=BAD, width=4, dash=True)

    return track(slide, x, y, 5, 5, d, gap, style, under=links if show_links else None)


def board_legend(slide, x, y, color=None):
    color = color or MUTED
    text(slide, x, y, 5.2, 0.6, [
        [("\u25CF ", {"color": GOOD}), ("ladder bottom (climb)   ",),
         ("\u25CF ", {"color": BAD}), ("snake head (slide)   ",),
         ("\u25CF ", {"color": ACCENT}), ("finish 24",)]], size=12, color=color)


# ------------------------------------------------------------------
# Slides
# ------------------------------------------------------------------

def build():
    data = parse_output(os.path.join(FOLDER, "run_output.txt"))
    prs = new_deck()
    rows_raw = data["fv_rows"]

    # Title
    s = title_slide(prs, "Reinforcement Learning \u2022 Assignment 3",
                    "Snakes & Ladders: First-Visit Monte Carlo Control",
                    "The player chooses which die to roll. It learns from complete games, "
                    "averaging the first-visit returns of every square-and-die pair",
                    footer="Team members: ________________________________")
    draw_board(s, 8.55, 1.15, d=0.62, gap=0.16, dark=True)

    # Introduction
    s = content_slide(prs, "Introduction",
                      "A player learns which die to roll to finish the race safely and fast")
    bullets(s, MARGIN, CONTENT_TOP + 0.2, 6.5, 4.4, [
        [("Game: ", {"bold": True}), "Snakes & Ladders on 25 squares (0 to 24), written in Python"],
        [("Objective: ", {"bold": True}), "reach square 24 exactly, in as few turns as possible"],
        [("The twist: ", {"bold": True}), "every turn the player picks a SHORT die (1\u20133) or a LONG die (1\u20136)"],
        [("Idea: ", {"bold": True}), "the player does not know the board. It plays whole games and "
                                     "learns Q(s,a) with First-Visit Monte Carlo Control"],
    ], size=18, gap=14)
    draw_board(s, 8.4, CONTENT_TOP - 0.05, d=0.62, gap=0.16)
    board_legend(s, 7.95, 6.55)
    notes(s, "Our game for this assignment is Snakes and Ladders. The normal game is pure luck, "
             "so we added a decision: on every turn the player chooses a short die with faces "
             "1 to 3 or a long die with faces 1 to 6. The agent learns which die is better on "
             "every square, using First-Visit Monte Carlo Control.")

    # Game description
    s = content_slide(prs, "Game Description",
                      "Pick a die, roll, move; ladders lift you and snakes pull you back")
    steps = [
        ("Start", "Every game starts on square 0."),
        ("Choose", "Pick the SHORT die (1\u20133) or the LONG die (1\u20136), then roll it."),
        ("Move", "Ladders 3\u219211, 9\u219217 lift you. Snakes 14\u21924, 19\u21927, 22\u219212 pull you down."),
        ("Finish", "Land exactly on 24. A roll past 24 means you stay. Max 50 turns."),
    ]
    for i, (h, d) in enumerate(steps):
        x = MARGIN + i * 3.06
        panel(s, x, CONTENT_TOP + 0.35, 2.8, 2.75)
        circle(s, x + 0.25, CONTENT_TOP + 0.6, 0.55, ACCENT, str(i + 1), size=18, color=INK)
        text(s, x + 0.25, CONTENT_TOP + 1.35, 2.3, 0.4, h, size=20, bold=True, font=HEAD_FONT)
        text(s, x + 0.25, CONTENT_TOP + 1.8, 2.35, 1.25, d, size=15, color=INK_SOFT)
    panel(s, MARGIN, 5.2, SLIDE_W - 2 * MARGIN, 1.05, fill=ACCENT_TINT)
    text(s, MARGIN + 0.3, 5.35, SLIDE_W - 2 * MARGIN - 0.6, 0.9, [
        [("Why this needs learning: ", {"bold": True}),
         "the LONG die moves faster on average, but near snakes and near the end the SHORT "
         "die is often safer. The best choice depends on the square."]], size=16)
    notes(s, "Each turn the player chooses a die and rolls it. Landing on the bottom of a "
             "ladder moves you up; landing on a snake's head moves you down. You must land "
             "exactly on 24, otherwise you stay where you are. Games are cut after 50 turns.")

    # Game environment
    s = content_slide(prs, "Game Environment",
                      "The player picks the die; the environment rolls and moves")
    panel(s, 1.0, 2.45, 3.6, 2.4, fill=INK)
    text(s, 1.0, 2.75, 3.6, 0.5, "Agent", size=24, color=PAPER, bold=True, align="center",
         font=HEAD_FONT)
    text(s, 1.0, 3.3, 3.6, 1.2, "the player\nchooses SHORT or LONG\nwith \u03b5-greedy",
         size=15, color=ON_DARK, align="center")
    panel(s, 8.7, 2.45, 3.6, 2.4, fill=PANEL, line=LINE)
    text(s, 8.7, 2.75, 3.6, 0.5, "Environment", size=24, bold=True, align="center",
         font=HEAD_FONT)
    text(s, 8.7, 3.3, 3.6, 1.2, "class SnakesAndLadders\nreset()  step(action)\nrolls the die",
         size=15, color=INK_SOFT, align="center")
    arrow(s, 4.75, 3.05, 8.55, 3.05, color=ACCENT, width=3)
    text(s, 4.9, 2.55, 3.5, 0.4, "action a\u209c (which die)", size=17, bold=True, align="center")
    arrow(s, 8.55, 4.3, 4.75, 4.3, color=INK_SOFT, width=3)
    text(s, 4.9, 4.4, 3.5, 0.4, "new square s\u209c\u208a\u2081, reward r\u209c\u208a\u2081",
         size=17, bold=True, align="center")
    bullets(s, MARGIN, 5.45, SLIDE_W - 2 * MARGIN, 1.4, [
        "step(action) returns next_state, reward, terminated, truncated and the roll",
        "Stochastic: the same square and the same die can give different results, so the agent must average many games",
    ], size=16, gap=8)
    notes(s, "The agent only decides which die to roll. The environment rolls it, applies "
             "ladders and snakes, and returns the new square and the reward. Because of the "
             "dice, the same choice can lead to different outcomes, which is exactly what "
             "Monte Carlo averaging handles.")

    # State space
    s = content_slide(prs, "State Space",
                      "A state is the token's square: 19 squares need a decision")
    draw_board(s, MARGIN + 0.2, CONTENT_TOP + 0.0, d=0.62, gap=0.16, show_links=False)
    rows = [["Squares", "Type", "Is it a state?"],
            ["0", "start", "yes"],
            ["3, 9", "ladder bottom", "no, you climb at once"],
            ["14, 19, 22", "snake head", "no, you slide at once"],
            ["24", "finish", "terminal"],
            ["the other 18", "normal", "yes"]]
    table(s, 5.2, CONTENT_TOP + 0.1, 7.5, rows, col_widths=[2.0, 2.3, 3.2], row_h=0.5,
          size=14, align=["left", "left", "left"],
          cell_fills={(2, 1): GOOD_TINT, (3, 1): BAD_TINT, (4, 1): ACCENT_TINT})
    text(s, 5.2, 5.25, 7.5, 1.2,
         "State = square number (0\u201324). The token never stops on a ladder bottom or a "
         "snake head, so 19 squares (0 plus 18 normal ones) are real decision states.",
         size=16, color=INK_SOFT)
    notes(s, "The state is simply the square number. There are 25 squares, but the token "
             "never stays on a ladder bottom or a snake head, and 24 ends the game. That "
             "leaves 19 squares where the agent has to choose a die.")

    # Action space
    s = content_slide(prs, "Action Space",
                      "Two actions: a safe short die or a fast long die")
    for i, (idx, name, faces, avg) in enumerate([
            ("0", "SHORT", ["1", "2", "3"], "average move 2"),
            ("1", "LONG", ["1", "2", "3", "4", "5", "6"], "average move 3.5")]):
        x = MARGIN + i * 6.15
        panel(s, x, CONTENT_TOP + 0.3, 5.9, 3.0)
        text(s, x + 0.35, CONTENT_TOP + 0.5, 5.2, 0.6, name, size=32, bold=True, font=HEAD_FONT)
        text(s, x + 0.35, CONTENT_TOP + 1.15, 5.2, 0.4, f"action {idx}  \u2022  {avg}",
             size=15, color=MUTED)
        for k, f in enumerate(faces):
            circle(s, x + 0.35 + k * 0.85, CONTENT_TOP + 1.8, 0.7,
                   ACCENT if i == 0 else INK, f, size=20, color=INK if i == 0 else PAPER)
    text(s, MARGIN, 5.6, SLIDE_W - 2 * MARGIN, 1.0, [
        [("Trade-off: ", {"bold": True}),
         "LONG gets you there faster, but it can jump onto a snake or past 24. SHORT is "
         "slower but easier to control, for example to land exactly on a ladder or on 24."]],
        size=16)
    notes(s, "There are only two actions. Action 0 is the short die with faces 1 to 3, action "
             "1 is the long die with faces 1 to 6. The long die is faster on average, but it is "
             "harder to control, which makes the decision interesting.")

    # Transition rules
    s = content_slide(prs, "Transition Rules",
                      "Next square = square + roll, then ladders and snakes apply")
    rows = [["Situation", "Next square", "Reward", "Game"],
            ["Normal roll", "square + roll", "\u22121", "continues"],
            ["Land on 3 or 9", "climb to 11 or 17", "\u22121", "continues"],
            ["Land on 14, 19 or 22", "slide to 4, 7 or 12", "\u22125", "continues"],
            ["Roll past 24", "stay on the same square", "\u22121", "continues"],
            ["Land exactly on 24", "24", "+20", "ends (win)"],
            ["50th turn reached", "wherever it is", "as above", "cut (truncated)"]]
    table(s, MARGIN, CONTENT_TOP + 0.05, 7.6, rows, col_widths=[2.5, 2.5, 1.1, 1.5],
          row_h=0.52, size=14, align=["left", "left", "center", "left"],
          cell_fills={(3, 2): BAD_TINT, (5, 2): GOOD_TINT})
    panel(s, 8.55, CONTENT_TOP + 0.05, 4.18, 3.65)
    text(s, 8.8, CONTENT_TOP + 0.25, 3.7, 3.4, [
        [("Example: square 21", {"bold": True, "font": HEAD_FONT, "size": 18})],
        [("SHORT: ", {"bold": True}), "1 \u2192 22 snake \u2192 12, 2 \u2192 23, 3 \u2192 24 win"],
        [("LONG: ", {"bold": True}), "1 \u2192 snake, 2 \u2192 23, 3 \u2192 24 win, 4\u20136 \u2192 stay on 21"],
        [("So SHORT wins with chance 1/3, LONG only 1/6.",
          {"color": KICKER, "bold": True})]], size=15, para_space=10)
    notes(s, "The new square is the old square plus the roll. Then a ladder or a snake may "
             "move the token. Rolling past 24 means staying in place. For example, on square "
             "21 the short die finishes one time in three, the long die only one time in six.")

    # Reward function
    s = content_slide(prs, "Reward Function",
                      "Every turn costs a little, snakes cost more, finishing pays")
    stat(s, MARGIN, CONTENT_TOP + 0.25, 3.9, "\u22121", "every turn (also a roll past 24)")
    stat(s, MARGIN + 4.11, CONTENT_TOP + 0.25, 3.9, "\u22125", "landing on a snake head",
         color=BAD, tint=BAD_TINT)
    stat(s, MARGIN + 8.22, CONTENT_TOP + 0.25, 3.9, "+20", "landing exactly on 24",
         color=GOOD, tint=GOOD_TINT)
    panel(s, MARGIN, 4.3, SLIDE_W - 2 * MARGIN, 1.85)
    text(s, MARGIN + 0.3, 4.5, SLIDE_W - 2 * MARGIN - 0.6, 1.6, [
        [("Why these values? ", {"bold": True}),
         "\u22121 per turn makes short games better. A snake throws away several turns of "
         "progress, so it gets an extra penalty (\u22125). The +20 at the finish is the goal "
         "every return is built on."],
        [("Discount factor: ", {"bold": True}),
         "\u03b3 = 0.9, the same rewards and the same \u03b3 are used for all 2000 training games."]],
        size=16, para_space=10)
    notes(s, "Each turn costs minus one, so the agent wants to finish quickly. Landing on a "
             "snake costs minus five because you lose progress. Reaching 24 gives plus twenty. "
             "We use gamma 0.9 and keep the rewards the same during the whole training.")

    # Monte Carlo overview
    s = content_slide(prs, "Monte Carlo Overview",
                      "Monte Carlo learns from complete games, not from the dice odds")
    loop = [("Play", "a full game with \u03b5-greedy"),
            ("Compute", "the return G for every turn, from the end"),
            ("Update", "Q(s,a) = average of first-visit returns"),
            ("Improve", "policy(s) = argmax\u2090 Q(s,a)")]
    for i, (h, d) in enumerate(loop):
        x = MARGIN + i * 3.06
        panel(s, x, CONTENT_TOP + 0.3, 2.65, 2.2)
        circle(s, x + 0.25, CONTENT_TOP + 0.5, 0.5, ACCENT, str(i + 1), size=16, color=INK)
        text(s, x + 0.25, CONTENT_TOP + 1.15, 2.2, 0.4, h, size=20, bold=True, font=HEAD_FONT)
        text(s, x + 0.25, CONTENT_TOP + 1.6, 2.25, 0.9, d, size=14, color=INK_SOFT)
        if i < 3:
            arrow(s, x + 2.7, CONTENT_TOP + 1.4, x + 3.01, CONTENT_TOP + 1.4, color=ACCENT, width=2.5)
    bullets(s, MARGIN, 4.65, SLIDE_W - 2 * MARGIN, 2.0, [
        "No model needed: the agent never uses the dice probabilities, only the games it played",
        "Updates happen after the game ends, because G needs all the later rewards",
        "With random dice, one game says little; the average of many games is reliable",
    ], size=16, gap=8)
    notes(s, "Monte Carlo methods learn from experience. The player plays a whole game, then "
             "looks back at the rewards. The value of choosing a die on a square is the average "
             "return that followed it. Because the dice are random, averaging over many games "
             "is what makes the estimate reliable.")

    # Return calculation
    s = content_slide(prs, "Return Calculation",
                      "G is calculated backwards: G\u209c = r\u209c\u208a\u2081 + \u03b3 \u00b7 G\u209c\u208a\u2081 with \u03b3 = 0.9")
    rows = [["t", "Square", "Die", "Roll", "Next", "Reward", "Calculation", "G\u209c"]]
    for k, (t, st, a, roll, nxt, r, g, _) in enumerate(rows_raw):
        after = rows_raw[k + 1][6] if k + 1 < len(rows_raw) else "0"
        rows.append([t, st, a, roll, nxt, f"{int(r):+d}",
                     f"{int(r)} + 0.9 \u00d7 {float(after):.4f}", g])
    table(s, MARGIN, CONTENT_TOP + 0.0, 9.0, rows,
          col_widths=[0.45, 0.85, 0.95, 0.65, 0.7, 0.95, 2.95, 1.5], row_h=0.47, size=13,
          mono_cols=(6, 7), highlight={len(rows) - 1},
          cell_fills={(4, 5): BAD_TINT})
    text(s, 9.95, CONTENT_TOP + 0.15, 2.8, 4.6, [
        [("Example game: ", {"bold": True}), "7 turns, one snake (10 \u2192 14 \u2192 4) and one ladder (9 \u2192 17)."],
        [("Last turn: ", {"bold": True}), "G\u2086 = 20 + 0.9 \u00d7 0 = 20."],
        [("One back: ", {"bold": True}), "G\u2085 = \u22121 + 0.9 \u00d7 20 = 17."],
        [("Start: ", {"bold": True}), f"G\u2080 = {float(rows_raw[0][6]):.4f}."],
    ], size=15, para_space=12)
    notes(s, "We go backwards through the game. The last turn reaches 24, so its return is 20. "
             "The turn before is minus 1 plus 0.9 times 20, which is 17, and so on. The snake "
             "turn has reward minus 5, which lowers every return before it.")

    # First-visit MC
    s = content_slide(prs, "First-Visit Monte Carlo",
                      "Only the first time a pair appears in a game is used")
    code_block(s, MARGIN, CONTENT_TOP + 0.05, 6.6, 3.55, [
        "first_visit = {}",
        "for t, (state, action, _) in enumerate(episode):",
        "    pair = (state, action)",
        "    if pair not in first_visit:",
        "        first_visit[pair] = t",
        "",
        "for pair, t in first_visit.items():",
        "    self.returns[pair].append(G_list[t])",
        "    self.Q[pair] = np.mean(self.returns[pair])",
    ], highlight=(3, 4), size=14, title="FirstVisitMonteCarlo.update()")
    numbered_note(s, 7.6, CONTENT_TOP + 0.15, 5.1, 1,
                  "Scan the game from t = 0 and remember the first t of every (square, die).")
    numbered_note(s, 7.6, CONTENT_TOP + 1.25, 5.1, 2,
                  "A snake can send the token back, so pairs repeat; later repeats are ignored.")
    numbered_note(s, 7.6, CONTENT_TOP + 2.35, 5.1, 3,
                  "The first-visit return is added to the pair's list; Q is the list's average.")
    panel(s, MARGIN, 5.6, SLIDE_W - 2 * MARGIN, 1.05, fill=ACCENT_TINT)
    text(s, MARGIN + 0.3, 5.75, SLIDE_W - 2 * MARGIN - 0.6, 0.85, [
        [("First-visit vs every-visit: ", {"bold": True}),
         "every-visit MC would use all occurrences of a pair. First-visit gives one sample "
         "per pair per game, so the samples are independent and the average is unbiased."]],
        size=15)
    notes(s, "In first-visit Monte Carlo each square-and-die pair gives at most one sample per "
             "game: the return from its first occurrence. In our game snakes send the token "
             "back, so the same pair can happen again in one game. Those later occurrences "
             "are skipped. Every-visit Monte Carlo would count all of them.")

    # Numerical example
    s = content_slide(prs, "Numerical Example",
                      "The snake sends the token back, so (4, LONG) appears twice")
    rows = [["t", "Square", "Die", "Next", "G\u209c", "First visit?", "Used?"]]
    fills = {}
    for i, (t, st, a, roll, nxt, r, g, fv) in enumerate(rows_raw, start=1):
        rows.append([t, st, a, nxt, g, "Yes" if fv == "Yes" else "No (repeat of t = 2)",
                     "used" if fv == "Yes" else "ignored"])
        if st == "4" and a == "LONG":
            for c in range(7):
                fills[(i, c)] = GOOD_TINT if fv == "Yes" else BAD_TINT
    table(s, MARGIN, CONTENT_TOP + 0.05, 7.7, rows,
          col_widths=[0.5, 0.95, 0.95, 0.8, 1.2, 2.2, 1.1], row_h=0.5, size=14,
          cell_fills=fills, mono_cols=(4,))
    g_first = next(float(r[6]) for r in rows_raw if r[1] == "4" and r[2] == "LONG" and r[7] == "Yes")
    g_rep = next(float(r[6]) for r in rows_raw if r[1] == "4" and r[2] == "LONG" and r[7] == "No")
    used = sum(1 for r in rows_raw if r[7] == "Yes")
    panel(s, 8.55, CONTENT_TOP + 0.05, 4.18, 2.2, fill=GOOD_TINT)
    text(s, 8.85, CONTENT_TOP + 0.25, 3.6, 1.9, [
        [("First-visit sample", {"bold": True, "color": GOOD})],
        [(f"(4, LONG) gets G = {g_first:.4f}", {"font": MONO, "size": 15})],
        [f"from t = 2 only. {used} pairs are updated."]], size=15, para_space=6)
    panel(s, 8.55, 4.2, 4.18, 2.2)
    text(s, 8.85, 4.4, 3.6, 1.9, [
        [("Every-visit would instead use", {"bold": True})],
        [(f"({g_first:.4f} + {g_rep:.4f}) / 2", {"font": MONO, "size": 15})],
        [(f"= {(g_first + g_rep) / 2:.4f}", {"font": MONO, "size": 15})]], size=15, para_space=6)
    notes(s, "In this game the token reaches square 4 and the player rolls the long die. "
             "Later a snake on 14 sends it back to 4, and the player rolls the long die again. "
             f"First-visit uses only the first return, {g_first:.2f}, and ignores the second. "
             "Every-visit would average both.")

    # Q-value updates
    s = content_slide(prs, "Q-Value Updates",
                      "Q(s,a) is the average of all first-visit returns collected so far")
    formula(s, MARGIN, CONTENT_TOP + 0.05, 6.1, 1.25, [
        ("Q(s,a) = ", INK), ("sum(Returns(s,a))", GOOD), (" / ", INK), ("N(s,a)", KICKER)],
        size=26)
    ft = data["first_three"]
    rows = [["Game", "First-visit return G", "List so far", "Q = average"]]
    running = []
    for i, g in enumerate(ft, start=1):
        running.append(g)
        rows.append([str(i), f"{g:.4f}", f"{len(running)} value" + ("s" if i > 1 else ""),
                     f"{sum(running) / len(running):.4f}"])
    table(s, MARGIN, 3.35, 6.1, rows, col_widths=[1.1, 1.9, 1.5, 1.6], row_h=0.5, size=14,
          mono_cols=(1, 3), highlight={3})
    text(s, MARGIN, 5.6, 6.1, 0.9, f"Pair (0, SHORT), real numbers from the training run. "
         f"Check: {sum_expr(ft)} / 3 = {m(data['first_three_avg'], '.4f')}",
         size=14, color=INK_SOFT)
    stat(s, 7.3, CONTENT_TOP + 0.05, 5.43, m(data["final_q0"], ".3f"),
         f"final Q(0, SHORT), average of {data['final_q0_n']} returns", tint=ACCENT_TINT)
    bullets(s, 7.3, 4.05, 5.43, 2.8, [
        "Each pair keeps its own list: self.returns[(s, a)]",
        "The first three games were lucky; over 1727 games the average settled much lower",
        f"Q(0, LONG) = {m(data['q'][0][1], '.3f')}, so SHORT is the better first move",
    ], size=15, gap=8)
    notes(s, "We keep a list of returns for each pair, and Q is the average of the list. For "
             "square 0 with the short die, the first three games happened to be good. After "
             "many more games the average went down, but it is still higher than the long die "
             "on square 0.")

    # Policy improvement
    s = content_slide(prs, "Policy Improvement",
                      "After each game the policy is made greedy in Q")
    code_block(s, MARGIN, CONTENT_TOP + 0.05, 6.6, 2.3, [
        "# after the Q update, for every visited square",
        "best_value = np.max(self.Q[state])",
        "best_actions = np.flatnonzero(",
        "    np.isclose(self.Q[state], best_value))",
        "self.policy[state] = rng.choice(best_actions)",
    ], highlight=(4,), size=14, title="policy improvement")
    code_block(s, MARGIN, 4.35, 6.6, 1.95, [
        "if rng.random() < epsilon:",
        "    action = rng.integers(2)      # explore",
        "else:",
        "    action = self.policy[state]   # exploit",
    ], highlight=(0,), size=14, title="choose_action()")
    rows = [["Square", "Q: SHORT", "Q: LONG", "policy"]]
    fills = {}
    for i, st in enumerate([0, 12, 21, 23], start=1):
        q = data["q"][st]
        best = 0 if q[0] >= q[1] else 1
        rows.append([str(st), f"{q[0]:.2f}", f"{q[1]:.2f}", ACTION_NAMES[best]])
        fills[(i, best + 1)] = ACCENT_TINT
    table(s, 7.5, CONTENT_TOP + 0.05, 5.23, rows, col_widths=[1.1, 1.4, 1.4, 1.33],
          row_h=0.5, size=14, cell_fills=fills)
    bullets(s, 7.5, 4.55, 5.23, 2.3, [
        "\u03b5 starts at 1.0 and is multiplied by 0.998 each game, down to 0.05",
        "Ties (both Q = 0 at the start) are broken at random",
        "Better Q \u2192 better policy \u2192 better games \u2192 better Q",
    ], size=15, gap=8)
    notes(s, "After updating Q, every square visited in the game gets the die with the higher "
             "Q as its policy. When playing, the agent follows that policy, except with "
             "probability epsilon where it picks a random die. Epsilon decays from 1 to 0.05.")

    # Implementation
    s = content_slide(prs, "Implementation",
                      "The code follows our section's STEP structure")
    parts = [
        ("STEP 1", "Configuration", "\u03b3, \u03b5, rewards, DICE, LADDERS, SNAKES"),
        ("STEP 2", "SnakesAndLadders", "reset(), step(action), render(): the game"),
        ("STEP 3", "FirstVisitMonteCarlo", "Q = 0, empty return lists, \u03b5-greedy"),
        ("STEP 4", "train()", "generate_episode() then update(), 2000 games"),
        ("STEP 5+", "Results", "example, Q, policy, plot, final game, policy test"),
    ]
    for i, (k, h, d) in enumerate(parts):
        y = CONTENT_TOP + 0.05 + i * 0.98
        panel(s, MARGIN, y, SLIDE_W - 2 * MARGIN, 0.82, fill=PANEL if i % 2 == 0 else PAPER,
              line=None if i % 2 == 0 else LINE)
        circle(s, MARGIN + 0.2, y + 0.16, 0.5, INK if i != 3 else ACCENT, str(i + 1), size=15,
               color=PAPER if i != 3 else INK)
        text(s, MARGIN + 0.95, y + 0.08, 1.3, 0.66, k, size=14, color=MUTED, bold=True,
             anchor="middle")
        text(s, MARGIN + 2.25, y + 0.08, 3.9, 0.66, h, size=18, bold=True, anchor="middle",
             font=FONT if h in ("Configuration", "Results") else MONO)
        text(s, MARGIN + 6.3, y + 0.08, 5.8, 0.66, d, size=16, color=INK_SOFT, anchor="middle")
    notes(s, "The code is split into steps like our section code: settings, the "
             "SnakesAndLadders class, the agent class, the training loop, and the functions "
             "that print the example, the Q-table, the policy, the plot and a test of the "
             "learned policy.")

    s = content_slide(prs, "Implementation: Core Update",
                      "update() turns one finished game into new Q-values")
    code_block(s, MARGIN, CONTENT_TOP + 0.05, 7.7, 3.95, [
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
    ], highlight=(10, 11), size=13, title="FirstVisitMonteCarlo.update()")
    for i, d in enumerate([
            "Return G for every turn, computed backwards with \u03b3 = 0.9.",
            "Only the first occurrence of each (square, die) in the game is kept.",
            "Q is the mean of the list, then the policy is made greedy."]):
        numbered_note(s, 8.75, CONTENT_TOP + 0.3 + i * 1.45, 3.98, i + 1, d, size=15)
    notes(s, "This is the heart of the program. First we compute the return of every turn "
             "backwards. Then we keep only the first visit of each pair. Then Q becomes the "
             "average of its list of returns, and the policy is improved.")

    # Results: Q-values (two side-by-side tables)
    s = content_slide(prs, "Results: Final Q-Values",
                      "Final Q-values for all 19 decision squares")
    half = (len(PLAYABLE) + 1) // 2
    for col, chunk in enumerate([PLAYABLE[:half], PLAYABLE[half:]]):
        rows = [["Square", "SHORT", "LONG", "Best"]]
        fills = {}
        for i, st in enumerate(chunk, start=1):
            q = data["q"][st]
            best = 0 if q[0] >= q[1] else 1
            rows.append([str(st), f"{q[0]:.3f}", f"{q[1]:.3f}", ACTION_NAMES[best]])
            fills[(i, best + 1)] = ACCENT_TINT
        table(s, MARGIN + col * 4.45, CONTENT_TOP + 0.0, 4.2, rows,
              col_widths=[0.9, 1.1, 1.1, 1.1], row_h=0.44, size=13, cell_fills=fills,
              mono_cols=(1, 2))
    bullets(s, 9.6, CONTENT_TOP + 0.1, 3.13, 4.8, [
        "Values rise near the finish: square 23 is about +14",
        "Squares before snakes (10, 12, 13) have low values",
        "On 21 and 23 SHORT wins: it can land exactly on 24",
        "On most middle squares LONG wins: faster progress",
    ], size=15, gap=10)
    notes(s, "These are the final Q-values for every square where the player has to choose. "
             "The highlighted cell is the better die. Close to the finish the values are high, "
             "and there the short die is better because it lands exactly on 24 more often.")

    # Results: policy
    pol_labels = {}
    for sq in range(FINAL + 1):
        ch = data["policy"].get(sq, "")
        pol_labels[sq] = {"S": "S", "L": "L", "F": "24"}.get(ch, str(sq))
    s = content_slide(prs, "Results: Learned Policy",
                      f"The learned policy beats both fixed strategies over 1000 test games")
    draw_board(s, MARGIN + 0.2, CONTENT_TOP + 0.0, d=0.62, gap=0.16, labels=pol_labels)
    text(s, MARGIN + 0.2, 5.75, 4.2, 0.6, "S = roll SHORT, L = roll LONG on that square",
         size=13, color=MUTED)
    c = data["compare"]
    stat(s, 5.3, CONTENT_TOP + 0.05, 2.35, m(c["learned policy"], "+.2f"), "learned policy",
         tint=ACCENT_TINT, value_size=36)
    stat(s, 7.85, CONTENT_TOP + 0.05, 2.35, m(c["always LONG"], ".2f"), "always LONG",
         value_size=36)
    stat(s, 10.4, CONTENT_TOP + 0.05, 2.33, m(c["always SHORT"], ".2f"), "always SHORT",
         color=BAD, tint=BAD_TINT, value_size=36)
    text(s, 5.3, 3.85, 7.43, 0.4, "average reward per game, 1000 test games each", size=13,
         color=MUTED)
    bullets(s, 5.3, 4.35, 7.43, 2.4, [
        "SHORT on square 0: 1 in 3 chance to hit the ladder on 3 (LONG: 1 in 6)",
        "LONG through the middle of the board for faster progress",
        "SHORT on 21 and 23 to land exactly on 24",
        f"One test game is luck: our final greedy game took {data['final_turns']} turns ({m(data['final_reward'], 'd')})",
    ], size=15, gap=8)
    notes(s, "The letters on the board are the learned choice on each square. Because the "
             "dice are random, we tested the policy in 1000 games: it averages "
             f"{data['compare']['learned policy']:.2f}, better than always rolling the long die "
             f"({data['compare']['always LONG']:.2f}) and much better than always the short die.")

    # Performance analysis
    s = content_slide(prs, "Performance Analysis",
                      f"Average reward rose from {m(data['avg_first'])} to {m(data['avg_last'])} and games got shorter")
    image(s, os.path.join(FOLDER, "cumulative_reward.png"), MARGIN + 0.25, CONTENT_TOP - 0.05,
          w=11.6)
    cols = [
        ("Early games (1\u2013400)", "\u03b5 is high, the player rolls almost at random, often lands on snakes; about 18\u201320 turns per game."),
        ("Learning (400\u20131000)", "The moving average climbs above 0 and games shorten as the better die is chosen more often."),
        ("Late games (1000\u20132000)", "Average about +1.5 and 13 turns. The spread stays wide because the dice stay random."),
    ]
    for i, (h, d) in enumerate(cols):
        x = MARGIN + i * 4.1
        text(s, x, 5.95, 3.85, 0.35, h, size=15, bold=True, color=KICKER)
        text(s, x, 6.28, 3.85, 0.9, d, size=13, color=INK_SOFT)
    notes(s, "The left plot is the reward of each game with a 50-game moving average, the right "
             "one is the number of turns. The moving average rises and the number of turns "
             "drops from about 19 to about 13. Single games still vary a lot because of the "
             "dice, which is why we judge the policy by averages.")

    # Conclusion
    s = section_slide(prs, "Conclusion",
                      "First-Visit Monte Carlo found when to play safe and when to play fast",
                      f"Average reward went from {m(data['avg_first'])} to {m(data['avg_last'])}. "
                      f"Over 1000 test games the learned policy scores {m(c['learned policy'], '.2f')}, "
                      f"ahead of always LONG ({m(c['always LONG'], '.2f')}) and always SHORT "
                      f"({m(c['always SHORT'], '.2f')}).", width=7.3)
    draw_board(s, 8.55, 1.15, d=0.62, gap=0.16, labels=pol_labels, dark=True, show_links=False)
    notes(s, "To conclude: with first-visit Monte Carlo control the player learned from complete "
             "games only, without knowing the dice odds. It rolls the short die where control "
             "matters and the long die where speed matters, and it beats both fixed strategies. "
             "The limits are that Monte Carlo must wait for the end of each game and needs many "
             "games because of the randomness.")

    out = os.path.join(FOLDER, "Assignment3_Snakes_Ladders_First_Visit_MC.pptx")
    prs.save(out)
    return out


if __name__ == "__main__":
    print(build())
