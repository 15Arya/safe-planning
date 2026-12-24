"""Run every experiment and draw the figures. About 90 seconds on 8 cores.

Usage: python experiments.py            (needs numpy and matplotlib)
"""
import json
import multiprocessing as mp
import os
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np

from safeplan.highway import Learner
from safeplan.ship import Plan, Sea, careful, sail

HERE = Path(__file__).parent
OUT = HERE / "results"
MAPS = ("bay", "strait", "channel")
CAPTAINS = ("sees all", "belief", "best guess", "ignores")
LIMITS = (0.10, 0.05, 0.02, 0.01, 0.005)
METHODS = ("q", "double", "sarsa", "dyna")
SHIELDS = (None, 0.2, 0.1, 0.05, 0.02)
SEEDS = 5


def sea(name):
    return Sea((HERE / "maps" / f"{name}.txt").read_text())


def ship_job(name):
    plan = Plan(sea(name))
    fog = {(kind, c): {k: float(v) for k, v in sail(p, c, sight=1, trips=10_000).items() if k != "visits"}
           for kind, p in (("bold", plan), ("careful", careful(plan.sea, 0.02))) for c in CAPTAINS}
    risk = [dict(limit=None, **plan.outcome())]
    for x in LIMITS:
        p = careful(plan.sea, x)
        risk.append(dict(limit=x, **p.outcome()) if p else dict(limit=x, caught=None))
    return name, fog, risk


def drive_job(job):
    method, shield, seed = job
    d = Learner(method, shield, seed=seed)
    learning = d.train(seed=seed)
    return dict(method=method, shield=shield, seed=seed, learning_crashes=learning, **d.test(seed=1000 + seed))


def job(j):
    return ship_job(j[1]) if j[0] == "ship" else drive_job(j[1])


def main():
    OUT.mkdir(exist_ok=True)
    drives = {(m, s, k) for m in METHODS for s in (None, 0.05) for k in range(SEEDS)}
    drives |= {("q", s, k) for s in SHIELDS for k in range(SEEDS)}
    jobs = [("ship", m) for m in MAPS] + [("drive", d) for d in sorted(drives, key=str)]
    with mp.Pool(min(8, mp.cpu_count())) as pool:
        got = pool.map(job, jobs, chunksize=1)
    ships, runs = got[:len(MAPS)], got[len(MAPS):]

    lines = ["## Fog: the ship sees only the cells next to it (10,000 trips each)", "",
             "Bold = no risk limit. Careful = planned for at most 2% risk with clear sight.", "",
             "| Map | Plan | Captain | Caught | Reached fort | Treasures | Turns |", "|---|---|---|---|---|---|---|"]
    for name, fog, _ in ships:
        for (kind, c), r in fog.items():
            lines.append(f"| {name} | {kind} | {c} | {r['caught']:.1%} | "
                         f"{r['arrived']:.1%} | {r['treasures']:.2f} | {r['turns']:.0f} |")
    lines += ["", "## Risk limit: the best plan found when the chance of being caught is limited (exact values)", "",
              "| Map | Limit | Caught | Reached fort | Treasures |", "|---|---|---|---|---|"]
    for name, _, risk in ships:
        for r in risk:
            tag = "none" if r["limit"] is None else f"{r['limit']:.1%}"
            lines.append(f"| {name} | {tag} | no plan found that still reaches the fort | | |" if r["caught"] is None else
                         f"| {name} | {tag} | {r['caught']:.2%} | {r['arrived']:.2%} | {r['treasures']:.2f} |")
    lines += ["", f"## Highway: 1.5 million practice steps, {SEEDS} random seeds (average ± standard deviation)", "",
              "| Method | Shield | Crashes while learning | Crashes per 1,000 steps after | Speed (1-4) | Reward per step |",
              "|---|---|---|---|---|---|"]
    table = {}
    for r in runs:
        table.setdefault((r["method"], r["shield"]), []).append(r)
    ms = lambda v, f: f"{np.mean(v):{f}} ± {np.std(v, ddof=1):{f}}"
    for (m, s), rs in sorted(table.items(), key=lambda kv: (METHODS.index(kv[0][0]), -(kv[0][1] or 9))):
        col = lambda k: [r[k] for r in rs]
        lines.append(f"| {m} | {'off' if s is None else s} | {ms(col('learning_crashes'), ',.0f')} | "
                     f"{ms(col('crashes'), '.2f')} | {ms(col('speed'), '.2f')} | {ms(col('reward'), '.3f')} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    (OUT / "highway_runs.json").write_text(json.dumps(runs, indent=0))
    print("\n".join(lines))
    try:
        draw(ships, table)
    except ImportError:
        print("matplotlib is not installed, so no figures were drawn")


def draw(ships, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    off, on = "#c8553d", "#1f6f78"

    # two routes on the same map
    s = sea("strait")
    plans = [("No limit", Plan(s)), ("At most 0.5% chance of being caught", careful(s, 0.005))]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.2))
    shade = LinearSegmentedColormap.from_list("route", ["#eaf4f7", "#1f6f78"])
    for ax, (title, p) in zip(axes, plans):
        o, v = p.outcome(), sail(p, "sees all", trips=4000)["visits"]
        pic = np.full((len(s.grid), len(s.grid[0])), np.nan)
        for (i, j), x in zip(s.water, v):
            pic[i, j] = min(x, 1)
        ax.set_facecolor("#b9ad94")
        ax.imshow(pic, cmap=shade, vmin=0, vmax=1)
        for i, row in enumerate(s.grid):
            for j, c in enumerate(row):
                if c in "!12":
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", ec="#c8553d", lw=0, alpha=.7))
                if c in "SFT":
                    ax.text(j, i, c, ha="center", va="center", weight="bold", color="#d98e04", fontsize=13)
        ax.set(title=f"{title}\ncaught {o['caught']:.1%}, treasures {o['treasures']:.2f}", xticks=[], yticks=[])
    fig.text(.5, .03, "Darker = visited more often.  Brown = land.  Red stripes = pirate waters.  S start, T treasure, F fort", ha="center")
    fig.tight_layout(rect=(0, .06, 1, .97)); fig.savefig(OUT / "routes.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # shield on and off
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, title in zip(axes, ("learning_crashes", "crashes"),
                              ("Crashes while learning", "Crashes per 1,000 steps after learning")):
        for k, (shield, colour, label) in enumerate(((None, off, "no shield"), (0.05, on, "with shield"))):
            v = [[r[key] for r in table[m, shield]] for m in METHODS]
            ax.bar(np.arange(4) + (k - .5) * .38, [np.mean(x) for x in v], .36, color=colour, label=label,
                   yerr=[np.std(x, ddof=1) for x in v], capsize=3)
        ax.set_xticks(range(4), ["Q-learning", "Double Q", "Expected\nSARSA", "Dyna-Q"]); ax.set_title(title)
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "shield.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
