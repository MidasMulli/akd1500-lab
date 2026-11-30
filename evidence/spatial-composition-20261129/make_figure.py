"""Draw spatial-composition.png from figure_data.json. Needs numpy-free matplotlib only."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "figure_data.json")))
BG, FG, GRID = "#0b1320", "#e6edf3", "#2a3a52"
CA, CB, CPART = "#3dd6e8", "#ff9f43", "#7ee787"   # A cyan, B orange, learned generic green
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG})

PORTRAIT = "--portrait" in sys.argv
fig = plt.figure(figsize=(5.4, 12.9) if PORTRAIT else (16, 7.2), facecolor=BG)
OUT = "spatial-composition-portrait.png" if PORTRAIT else "spatial-composition.png"
# axes rectangles for the three panels: landscape side by side, portrait stacked
R = ([0.04, 0.665, 0.92, 0.27], [0.04, 0.335, 0.92, 0.29], [0.04, 0.045, 0.92, 0.27]) if PORTRAIT else ([0.02, 0.06, 0.30, 0.78], [0.345, 0.06, 0.31, 0.78], [0.68, 0.06, 0.31, 0.78])

def kernel(ax, x0, y0, taps, color, style, size=0.34, label=None):
    """3x3 grid at (x0,y0) top-left; taps are (row,col)."""
    for r in range(3):
        for c in range(3):
            ax.add_patch(Rectangle((x0 + c*size, y0 - (r+1)*size), size, size,
                                   fill=False, ec=GRID, lw=0.8))
    for r, c in taps:
        xy = (x0 + c*size + 0.03, y0 - (r+1)*size + 0.03)
        if style == "learned":
            ax.add_patch(Rectangle(xy, size-0.06, size-0.06, fc=color, ec=color))
        elif style == "supplied":
            ax.add_patch(Rectangle(xy, size-0.06, size-0.06, fc="none", ec=color, lw=2.2, hatch="////"))
        else:  # intended, not reached
            ax.add_patch(Rectangle(xy, size-0.06, size-0.06, fc="none", ec=color, lw=1.6, ls=(0, (2, 2))))
    if label:
        ax.text(x0 + 1.5*size, y0 + 0.07, label, ha="center", va="bottom", fontsize=8.5, color=FG)

def setup(ax, xl, yl):
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.axis("off"); ax.set_facecolor(BG)

# ---------- panel 1: two learned part filters
ax = fig.add_axes(R[0]); setup(ax, (0, 5.2), (0, 7.4) if not PORTRAIT else (0, 7.4))
for i, (nm, col) in enumerate((("A", CA), ("B", CB))):
    taps = D["part_filters_learned"][nm]
    top = 6.7 - i*3.55
    ax.text(0.0, top + 0.45, f"Part {nm}: 9 learned taps", fontsize=11, color=col, fontweight="bold")
    for ch in range(4):
        t = [(r, c) for r, c, k in taps if k == ch]
        kernel(ax, 0.0 + ch*1.3, top, t, col, "learned", label=f"channel {ch}")
ax.text(0.0, 0.0, "Learned weights, read back from the chip.\nTaps shown as they sit in the scene.", fontsize=8.5, color="#9fb0c3", va="bottom")

# ---------- panel 2: supplied directional filter
ax = fig.add_axes(R[1]); setup(ax, (0, 5.6), (0, 7.4))
rf = D["relation_filters"]["supplied_directional_filter"]
ax.text(0.0, 7.15, "Supplied A-then-B filter, learning off", fontsize=11, color=FG, fontweight="bold")
kernel(ax, 0.0, 6.55, [tuple(t) for t in rf["A"]], CA, "supplied", label="A plane")
kernel(ax, 1.4, 6.55, [tuple(t) for t in rf["B"]], CB, "supplied", label="B plane")
ax.text(2.7, 6.0, "Hatched = weights the host supplied.\nNot learned.", fontsize=8.5, color="#9fb0c3", va="top")
# scene map
S, cell, ox, oy = D["scene_grid"], 0.22, 0.0, 0.25
for r in range(S):
    for c in range(S):
        ax.add_patch(Rectangle((ox + c*cell, oy + (S-1-r)*cell), cell, cell, fill=False, ec=GRID, lw=0.4))
def mark(r, c, col, filled=True):
    ax.add_patch(Rectangle((ox + c*cell + 0.02, oy + (S-1-r)*cell + 0.02), cell-0.04, cell-0.04, fc=col, ec=col))
lr, lc = D["lesson_A_position_row_col"]
mark(lr, lc, CA); mark(lr, lc+1, CB)
for r, c in D["held_out_A_positions_row_col"]:
    mark(r, c, CA); mark(r, c+1, CB)
ax.text(ox, oy + S*cell + 0.08, "16 x 16 scene: lesson (centre) and six held-out positions", fontsize=8.5, color=FG, va="bottom")
ax.text(ox + S*cell + 0.15, oy + 2.4, "7 of 7 positives\n(lesson + 6 held out)\n\n0 of 37 negatives\n(reversed, gaps,\nvertical, single\npart, blank)",
        fontsize=9.5, color=FG, va="center")

# ---------- panel 3: connection left after each attempt
ax = fig.add_axes(R[2]); setup(ax, (0, 5.4), (0, 7.4))
ax.text(0.0, 7.15, "Teaching the relation: connection left", fontsize=11, color=FG, fontweight="bold")
rows = [("attempt_1", "Attempt 1 (seed: A)"), ("attempt_2_mirror", "Attempt 2 (seed: B)")]
for i, (k, title) in enumerate(rows):
    top = 6.1 - i*3.1
    ax.text(0.0, top + 0.55, title, fontsize=9.5, color=FG, fontweight="bold")
    d = D["relation_filters"][k]
    for j, (state, lab, sty) in enumerate((("intended_after_lesson", "intended", "intended"), ("observed_after_lesson", "observed", "learned"))):
        x = 0.0 + j*2.7
        for pl, (nm, col) in enumerate((("A", CA), ("B", CB))):
            kernel(ax, x + pl*1.25, top, [tuple(t) for t in d[state][nm]], col, sty, size=0.3,
                   label=f"{lab} {nm}" if True else None)
ax.text(0.0, 0.05, "Dashed = intended A and B taps.\nFilled = taps present after the attempt.\nBoth attempts ended with one tap. B was\nnot captured. Post-lesson queries were not issued.", fontsize=8.5, color="#9fb0c3", va="bottom")

T = ((0.04, 0.955), (0.04, 0.63), (0.04, 0.32)) if PORTRAIT else ((0.02, 0.945), (0.345, 0.945), (0.68, 0.945))
fig.text(T[0][0], T[0][1], "Learned part filters", fontsize=14, color=FG, fontweight="bold", ha="left")
fig.text(T[1][0], T[1][1], "Supplied directional filter", fontsize=14, color=FG, fontweight="bold", ha="left")
fig.text(T[2][0], T[2][1], "Relation teaching attempts", fontsize=14, color=FG, fontweight="bold", ha="left")
FOOT = "Colours: A = cyan, B = orange in every panel. Tap positions are exact,\nas seen in the scene (rows from the top, columns from the left).\nSynthetic scenes. Counts and hashes: README.md in this folder."
if not PORTRAIT: FOOT = FOOT.replace("\n", " ")
fig.text(0.04 if PORTRAIT else 0.02, 0.012, FOOT, fontsize=8.5, color="#9fb0c3")
fig.savefig(os.path.join(HERE, OUT), dpi=(150 if PORTRAIT else 110), facecolor=BG)
print("ok")
