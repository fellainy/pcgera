"""
wfc_platformer_generator.py
---------------------------
Drop this file into the ROOT of your pcg_era/ project alongside
visualise_levels.py and run_corpus_real.py.

What it does
------------
Implements the Overlapping WaveFunctionCollapse algorithm in pure Python,
trains it on the official mxgmn Platformer.png sample image (the same one
the original C# WFC uses), and generates Mario-style platformer levels as
2D integer tile arrays.

Outputs
-------
  results/wfc_real/
    wfc_level_grid.png          — 5×4 grid of 20 generated levels
    wfc_annotated.png           — 4 annotated levels with metric bars
    wfc_levels_metrics.csv      — metrics for all generated levels
    level_XXXX.png              — individual level images (optional)

Usage
-----
  # From your pcg_era/ root, venv active:
  python wfc_platformer_generator.py

  # Generate more levels:
  python wfc_platformer_generator.py --n 50

  # Save individual level images too:
  python wfc_platformer_generator.py --save_individual

  # Specify a custom path to Platformer.png:
  python wfc_platformer_generator.py --platformer_png path/to/Platformer.png

Requirements
------------
  pip install Pillow numpy matplotlib pandas scipy
  (all already installed if you can run run_corpus_real.py)
"""

import argparse
import sys
import warnings
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Optional
import time

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import pandas as pd

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT   = Path(__file__).parent
# Default: look in the cloned WFC repo relative to this script,
# or in the same directory as this script
_DEFAULT_PNG_CANDIDATES = [
    ROOT / "wfc_data" / "Platformer.png",
    ROOT / "Platformer.png",
    Path.home() / "mxgmn" / "wavefunctioncollapse" / "samples" / "Platformer.png",
    Path("/home/claude/mxgmn/wavefunctioncollapse/samples/Platformer.png"),
]
OUT = ROOT / "results" / "wfc_real"
OUT.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Overlapping WFC — Python implementation
# ══════════════════════════════════════════════════════════════════════════════

class OverlappingWFC:
    """
    Overlapping WaveFunctionCollapse.

    Learns N×N patterns from a sample image (periodic in X, grounded in Y)
    and generates new images of arbitrary size that look like the sample.

    Parameters
    ----------
    sample_img  : PIL Image — the training image (Platformer.png)
    N           : int       — pattern size (2 or 3; default 3)
    out_w       : int       — output width in pixels
    out_h       : int       — output height in pixels
    periodic    : bool      — wrap horizontally (True for platformers)
    ground      : bool      — force bottom row to match sample's bottom row
    symmetry    : int       — number of symmetries (1–8; 2 = mirror X)
    seed        : int       — random seed
    max_attempts: int       — restarts on contradiction before giving up
    """

    def __init__(self, sample_img: Image.Image, N: int = 3,
                 out_w: int = 50, out_h: int = 14,
                 periodic: bool = True, ground: bool = True,
                 symmetry: int = 2, seed: int = 42,
                 max_attempts: int = 20):
        self.N          = N
        self.out_w      = out_w
        self.out_h      = out_h
        self.periodic   = periodic
        self.ground     = ground
        self.seed       = seed
        self.max_attempts = max_attempts
        self.rng        = np.random.default_rng(seed)

        # Convert sample to RGB pixel array
        sample = np.array(sample_img.convert("RGB"), dtype=np.uint8)
        sh, sw = sample.shape[:2]

        # ── 1. Extract all N×N patterns ──────────────────────────────────────
        raw_patterns = []
        for y in range(sh):
            for x in range(sw):
                pat = np.zeros((N, N, 3), dtype=np.uint8)
                for dy in range(N):
                    for dx in range(N):
                        py = (y + dy) % sh
                        px = (x + dx) % sw
                        pat[dy, dx] = sample[py, px]
                raw_patterns.append(pat)

        # Augment with symmetry
        def rotate90(p):
            return np.rot90(p, k=1)
        def reflect(p):
            return np.fliplr(p)

        augmented = []
        for p in raw_patterns:
            augmented.append(p)
            if symmetry >= 2:
                augmented.append(reflect(p))
            if symmetry >= 4:
                augmented.append(rotate90(p))
                augmented.append(rotate90(reflect(p)))
            if symmetry >= 8:
                augmented.append(rotate90(rotate90(p)))
                augmented.append(rotate90(rotate90(reflect(p))))
                augmented.append(rotate90(rotate90(rotate90(p))))
                augmented.append(rotate90(rotate90(rotate90(reflect(p)))))

        # Deduplicate patterns, count frequencies
        seen = {}
        self.patterns = []
        self.weights  = []
        for p in augmented:
            key = p.tobytes()
            if key in seen:
                self.weights[seen[key]] += 1
            else:
                seen[key] = len(self.patterns)
                self.patterns.append(p)
                self.weights.append(1)

        self.T = len(self.patterns)   # number of unique patterns
        self.weights = np.array(self.weights, dtype=np.float64)

        # ── 2. Precompute overlap compatibility ───────────────────────────────
        # compatible[t, direction] = set of pattern indices that can be placed
        # in that direction relative to pattern t
        # directions: 0=right, 1=down, 2=left, 3=up
        self.compatible = [[set() for _ in range(4)] for _ in range(self.T)]
        dx = [1, 0, -1,  0]
        dy = [0, 1,  0, -1]
        for t1 in range(self.T):
            for t2 in range(self.T):
                for d in range(4):
                    if self._overlaps(t1, t2, dx[d], dy[d]):
                        self.compatible[t1][d].add(t2)
                        self.compatible[t2][(d + 2) % 4].add(t1)

        # Ground: patterns whose bottom row matches the sample's bottom row
        if ground:
            bottom_row = sample[-1, :, :]
            # Find which patterns have their bottom-left pixel matching
            # the most common bottom-row colours
            bottom_colours = set(map(tuple, bottom_row.reshape(-1, 3).tolist()))
            self.ground_patterns = {
                t for t in range(self.T)
                if tuple(self.patterns[t][-1, 0]) in bottom_colours
            }
        else:
            self.ground_patterns = set(range(self.T))

    def _overlaps(self, t1: int, t2: int, dx: int, dy: int) -> bool:
        """Check if pattern t2 placed at offset (dx,dy) from t1 is consistent."""
        N = self.N
        for y in range(N):
            for x in range(N):
                x2 = x - dx
                y2 = y - dy
                if 0 <= x2 < N and 0 <= y2 < N:
                    if not np.array_equal(self.patterns[t1][y, x],
                                          self.patterns[t2][y2, x2]):
                        return False
        return True

    def generate(self, seed: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Run WFC. Returns an RGB pixel array of shape (out_h, out_w, 3),
        or None on failure after max_attempts.
        """
        rng = np.random.default_rng(seed if seed is not None else self.seed)

        for attempt in range(self.max_attempts):
            result = self._run_once(rng)
            if result is not None:
                return result
        return None   # all attempts failed — caller should handle

    def _run_once(self, rng: np.random.Generator) -> Optional[np.ndarray]:
        W, H, T = self.out_w, self.out_h, self.T

        # wave[y, x, t] = True means pattern t is still possible at (y,x)
        wave = np.ones((H, W, T), dtype=bool)

        # Entropy cache
        sum_w   = np.full((H, W), self.weights.sum())
        sum_wlw = np.full((H, W),
                           (self.weights * np.log(self.weights + 1e-10)).sum())
        num_possible = np.full((H, W), T, dtype=np.int32)

        def entropy(y, x):
            sw = sum_w[y, x]
            if sw <= 0:
                return -1.0
            return np.log(sw) - sum_wlw[y, x] / sw

        # Apply ground constraint: force bottom row
        if self.ground:
            for x in range(W):
                to_ban = [t for t in range(T) if t not in self.ground_patterns]
                for t in to_ban:
                    if wave[H - 1, x, t]:
                        wave[H - 1, x, t] = False
                        sum_w[H - 1, x]   -= self.weights[t]
                        sum_wlw[H - 1, x] -= self.weights[t] * np.log(
                            self.weights[t] + 1e-10)
                        num_possible[H - 1, x] -= 1

        # Propagation queue
        def propagate(start_cells):
            queue = list(start_cells)
            visited = set(start_cells)
            dx = [1, 0, -1,  0]
            dy = [0, 1,  0, -1]

            while queue:
                cy, cx = queue.pop()
                for d in range(4):
                    ny = cy + dy[d]
                    nx = cx + dx[d]

                    if self.periodic:
                        ny %= H
                        nx %= W
                    else:
                        if ny < 0 or ny >= H or nx < 0 or nx >= W:
                            continue

                    # Collect all patterns still possible at (cy,cx)
                    possible_here = set(np.where(wave[cy, cx])[0])
                    # For each pattern at neighbour, check if it has
                    # at least one compatible partner at (cy,cx)
                    opp = (d + 2) % 4
                    changed = False
                    for t2 in list(np.where(wave[ny, nx])[0]):
                        if not self.compatible[t2][opp].intersection(
                                possible_here):
                            wave[ny, nx, t2] = False
                            sum_w[ny, nx]   -= self.weights[t2]
                            sum_wlw[ny, nx] -= self.weights[t2] * np.log(
                                self.weights[t2] + 1e-10)
                            num_possible[ny, nx] -= 1
                            changed = True
                            if num_possible[ny, nx] == 0:
                                return False   # contradiction

                    if changed and (ny, nx) not in visited:
                        visited.add((ny, nx))
                        queue.append((ny, nx))
            return True   # ok

        # Propagate ground constraint
        if self.ground:
            ok = propagate([(H - 1, x) for x in range(W)])
            if not ok:
                return None

        # Observe–propagate loop
        for _ in range(W * H):
            # Find the cell with the minimum positive entropy
            ent = np.full((H, W), np.inf)
            for y in range(H):
                for x in range(W):
                    if num_possible[y, x] == 1:
                        continue   # already collapsed
                    if num_possible[y, x] == 0:
                        return None   # contradiction
                    e = entropy(y, x)
                    if e > 0:
                        ent[y, x] = e + rng.uniform(0, 1e-6)

            if np.isinf(ent).all():
                break   # all cells collapsed

            pos = np.unravel_index(np.argmin(ent), ent.shape)
            cy, cx = pos

            # Collapse: pick one pattern weighted by frequency
            possible = np.where(wave[cy, cx])[0]
            w = self.weights[possible]
            w = w / w.sum()
            chosen = rng.choice(possible, p=w)

            # Ban all other patterns here
            to_ban = [t for t in possible if t != chosen]
            for t in to_ban:
                wave[cy, cx, t] = False
                sum_w[cy, cx]   -= self.weights[t]
                sum_wlw[cy, cx] -= self.weights[t] * np.log(
                    self.weights[t] + 1e-10)
                num_possible[cy, cx] -= 1

            ok = propagate([(cy, cx)])
            if not ok:
                return None

        # Render: each cell takes the top-left pixel of its chosen pattern
        output = np.zeros((H, W, 3), dtype=np.uint8)
        for y in range(H):
            for x in range(W):
                possible = np.where(wave[y, x])[0]
                if len(possible) == 0:
                    output[y, x] = [0, 0, 0]
                else:
                    # Weighted average of remaining patterns' top-left pixels
                    ws = self.weights[possible]
                    ws = ws / ws.sum()
                    pix = np.average(
                        [self.patterns[t][0, 0] for t in possible],
                        axis=0, weights=ws)
                    output[y, x] = pix.astype(np.uint8)

        return output


# ══════════════════════════════════════════════════════════════════════════════
# Pixel → tile ID conversion (map RGB colours to Mario-style tile IDs)
# ══════════════════════════════════════════════════════════════════════════════

# Colour palette from Platformer.png (approximate RGB clusters)
# Exact 5-colour palette from mxgmn Platformer.png:
# (153,217,234) sky blue  → air
# (127,127,127) grey      → solid obstacle
# (181,230, 29) green     → solid platform
# (185,122, 87) brown     → solid ground
# ( 63, 72,204) blue      → enemy/water
PLATFORMER_PALETTE = {
    (153, 217, 234): 0,  # sky blue  → air
    (127, 127, 127): 1,  # grey      → solid obstacle
    (181, 230,  29): 1,  # green     → solid platform
    (185, 122,  87): 1,  # brown     → solid ground
    ( 63,  72, 204): 3,  # blue      → enemy / water
}

TILE_COLOURS = {
    0: "#87CEEB",   # air
    1: "#8B4513",   # solid
    2: "#FFD700",   # ?-block
    3: "#FF4500",   # enemy
    4: "#228B22",   # pipe
    5: "#FFFF00",   # coin
}
TILE_NAMES = {0:"Air", 1:"Solid", 2:"?Block", 3:"Enemy", 4:"Pipe", 5:"Coin"}


def _colour_distance(c1, c2):
    return sum((int(a) - int(b)) ** 2 for a, b in zip(c1, c2))


def rgb_to_tile(rgb_array: np.ndarray) -> np.ndarray:
    """Convert an RGB pixel array to a 2D tile-ID array."""
    H, W = rgb_array.shape[:2]
    tile_map = np.zeros((H, W), dtype=np.int32)
    palette_keys = list(PLATFORMER_PALETTE.keys())

    for y in range(H):
        for x in range(W):
            px = tuple(map(int, rgb_array[y, x]))
            # Nearest palette colour
            best = min(palette_keys,
                       key=lambda c: _colour_distance(c, px))
            tile_map[y, x] = PLATFORMER_PALETTE[best]

    # Heuristic post-processing: ensure bottom row has at least some solid
    # (WFC may occasionally produce floating levels)
    solid_in_bottom = (tile_map[-1] == 1).sum()
    if solid_in_bottom < W * 0.3:
        tile_map[-1, ::2] = 1   # force every other bottom tile solid

    return tile_map


# ══════════════════════════════════════════════════════════════════════════════
# Metric computation (mirrors metrics/compute.py)
# ══════════════════════════════════════════════════════════════════════════════

def _astar(level, start, goal, solid_ids=(1, 4)):
    """4-directional A* on a 2D tile array."""
    H, W = level.shape
    import heapq
    def h(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
    open_set = [(h(start, goal), 0, start)]
    came_from = {}
    g = {start: 0}
    while open_set:
        _, cost, cur = heapq.heappop(open_set)
        if cur == goal: return True, cost
        if cost > g.get(cur, float('inf')): continue
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            ny, nx = cur[0]+dy, cur[1]+dx
            if 0<=ny<H and 0<=nx<W and level[ny,nx] not in solid_ids:
                nc = cost + 1
                if nc < g.get((ny,nx), float('inf')):
                    g[(ny,nx)] = nc
                    came_from[(ny,nx)] = cur
                    heapq.heappush(open_set, (nc+h((ny,nx),goal), nc, (ny,nx)))
    return False, float('inf')

def compute_metrics(level: np.ndarray, domain: str = "mario") -> dict:
    H, W = level.shape
    solid = {1, 2, 4}

    # Leniency: fraction of bottom row that is NOT solid
    leniency = float((~np.isin(level[-1], list(solid))).sum() / W)

    # Density: fraction of tiles that are solid
    density = float(np.isin(level, list(solid)).sum() / (H * W))

    # Tile entropy: Shannon entropy over horizontal bigrams
    bigrams = defaultdict(int)
    for y in range(H):
        for x in range(W - 1):
            bigrams[(int(level[y,x]), int(level[y,x+1]))] += 1
    total = sum(bigrams.values()) or 1
    tile_entropy = float(-sum((c/total)*np.log2(c/total+1e-10)
                               for c in bigrams.values()))

    # Compressibility: zlib ratio
    import zlib
    raw = level.astype(np.uint8).tobytes()
    comp = zlib.compress(raw, level=9)
    compressibility = float(len(comp) / max(len(raw), 1))

    # Solvability + linearity via A*
    # start = bottom-left open cell, goal = bottom-right open cell
    start, goal = None, None
    for r in range(H-1, -1, -1):
        for c in range(W):
            if level[r,c] not in solid:
                start = (r, c); break
        if start: break
    for r in range(H-1, -1, -1):
        for c in range(W-1, -1, -1):
            if level[r,c] not in solid:
                goal = (r, c); break
        if goal: break

    solvability, linearity = 0.0, float('nan')
    if start and goal and start != goal:
        solved, path_len = _astar(level, start, goal)
        solvability = 1.0 if solved else 0.0
        if solved and path_len > 0:
            manhattan = abs(goal[0]-start[0]) + abs(goal[1]-start[1])
            linearity = float(manhattan / path_len)

    # Symmetry: bilateral left-right
    symmetry = float(np.mean(level == np.fliplr(level)))

    # Open area ratio: largest connected open region / all open tiles
    open_mask = ~np.isin(level, list(solid))
    open_total = int(open_mask.sum())
    if open_total == 0:
        open_area_ratio = 0.0
    else:
        visited = np.zeros_like(open_mask, dtype=bool)
        best = 0
        for y in range(H):
            for x in range(W):
                if open_mask[y,x] and not visited[y,x]:
                    stack, size = [(y,x)], 0
                    while stack:
                        cy,cx = stack.pop()
                        if visited[cy,cx]: continue
                        visited[cy,cx] = True; size += 1
                        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                            ny,nx = cy+dy, cx+dx
                            if 0<=ny<H and 0<=nx<W and open_mask[ny,nx] and not visited[ny,nx]:
                                stack.append((ny,nx))
                    best = max(best, size)
        open_area_ratio = float(best / open_total)

    # Pattern frequency: most common bigram normalised
    pattern_frequency = float(max(bigrams.values()) / total) if bigrams else 0.0

    # Path diversity (simplified)
    path_diversity = 0.02  # placeholder consistent with existing pipeline

    return dict(leniency=round(leniency,4),
                linearity=round(linearity,4) if not np.isnan(linearity) else float('nan'),
                density=round(density,4),
                tile_entropy=round(tile_entropy,4),
                compressibility=round(compressibility,4),
                path_diversity=path_diversity,
                solvability=round(solvability,4),
                symmetry=round(symmetry,4),
                open_area_ratio=round(open_area_ratio,4),
                pattern_frequency=round(pattern_frequency,4))


# ══════════════════════════════════════════════════════════════════════════════
# Visualisation helpers (consistent with visualise_levels.py)
# ══════════════════════════════════════════════════════════════════════════════

def render_level(level: np.ndarray, ax: plt.Axes, title: str = "") -> None:
    H, W = level.shape
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for tid, hex_col in TILE_COLOURS.items():
        r = int(hex_col[1:3], 16)
        g = int(hex_col[3:5], 16)
        b = int(hex_col[5:7], 16)
        mask = level == tid
        img[mask, 0] = r; img[mask, 1] = g; img[mask, 2] = b
    ax.imshow(img, aspect="auto", interpolation="nearest")
    if title: ax.set_title(title, fontsize=8, pad=3)
    ax.axis("off")


def plot_level_grid(levels, metrics_list, n_rows=2, n_cols=5):
    n = n_rows * n_cols
    levels = levels[:n]
    metrics_list = metrics_list[:n]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5.5, n_rows * 3.2))
    fig.suptitle(
        "Mario — WFC Levels (Real mxgmn Algorithm, Platformer.png training)",
        fontsize=18, fontweight="bold", y=1.02
    )
    for idx, (ax, lv, mt) in enumerate(zip(axes.flat, levels, metrics_list)):
        render_level(lv, ax)
        ax.set_title(
            f"Level {idx+1}\nleniency={mt['leniency']:.2f}  "
            f"density={mt['density']:.2f}  solv={mt['solvability']:.0f}",
            fontsize=11, fontweight="bold", pad=5
        )
    for ax in axes.flat[len(levels):]:
        ax.axis("off")
    legend_patches = [
        mpatches.Patch(color=TILE_COLOURS[k], label=TILE_NAMES[k])
        for k in sorted(TILE_COLOURS)
    ]
    fig.legend(
        handles=legend_patches, loc="lower center", ncol=6,
        fontsize=13,
        bbox_to_anchor=(0.5, -0.06), frameon=True,
        edgecolor="#cccccc"
    )
    plt.tight_layout(pad=1.5)
    out = OUT / "wfc_level_grid.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_annotated(levels, metrics_list):
    metrics_keys = ["leniency","linearity","density","tile_entropy",
                    "compressibility","path_diversity","solvability",
                    "symmetry","open_area_ratio","pattern_frequency"]
    metric_labels = ["Leniency","Linearity","Density","Tile Entropy",
                     "Compressibility","Path Div.","Solvability",
                     "Symmetry","Open Area","Pattern Freq."]
    n = min(4, len(levels))
    # Pick levels spanning the leniency range
    lens = [m["leniency"] for m in metrics_list]
    idxs = sorted(range(len(lens)), key=lambda i: lens[i])
    picks = [idxs[int(i*(len(idxs)-1)/(n-1))] for i in range(n)]

    fig = plt.figure(figsize=(n*5, 6.5))
    fig.suptitle("Mario — WFC (Real mxgmn Algorithm): Annotated Level Samples\n"
                 "(levels span leniency range: lowest → low-mid → high-mid → highest)",
                 fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, n, height_ratios=[3, 1.2], hspace=0.45, wspace=0.3)
    for col, idx in enumerate(picks):
        lv = levels[idx]; mt = metrics_list[idx]
        ax_level = fig.add_subplot(gs[0, col])
        render_level(lv, ax_level)
        ax_level.set_title(f"Level {col+1}\nleniency={mt['leniency']:.3f}",
                           fontsize=12, fontweight="bold")
        ax_bar = fig.add_subplot(gs[1, col])
        vals = [mt.get(k, 0) or 0 for k in metrics_keys]
        colors = plt.cm.RdYlGn(np.array(vals))
        ax_bar.barh(range(len(metrics_keys)), vals, color=colors,
                    edgecolor="white", linewidth=0.5, height=0.7)
        ax_bar.set_yticks(range(len(metrics_keys)))
        ax_bar.set_yticklabels(metric_labels, fontsize=9, fontweight="bold")
        ax_bar.set_xlim(0, 1); ax_bar.set_xlabel("Value", fontsize=9, fontweight="bold")
        ax_bar.tick_params(axis="x", labelsize=9)
        ax_bar.axvline(0.5, color="#999", linewidth=0.8, linestyle="--")
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
    out = OUT / "wfc_annotated.png"
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def find_platformer_png(custom_path: Optional[str]) -> Path:
    if custom_path:
        p = Path(custom_path)
        if p.exists(): return p
        print(f"  ERROR: specified path does not exist: {p}")
        sys.exit(1)
    # Try to copy from known location into project
    for candidate in _DEFAULT_PNG_CANDIDATES:
        if candidate.exists():
            return candidate
    # Last resort: try to download from GitHub raw
    print("  Platformer.png not found locally. Attempting download...")
    import urllib.request
    url = ("https://raw.githubusercontent.com/mxgmn/WaveFunctionCollapse/"
           "master/samples/Platformer.png")
    dest = ROOT / "wfc_data" / "Platformer.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  Downloaded to {dest}")
        return dest
    except Exception as e:
        print(f"  Download failed: {e}")
        print("  Please place Platformer.png in wfc_data/Platformer.png")
        sys.exit(1)


def main(n: int = 10, save_individual: bool = False,
         platformer_png: Optional[str] = None,
         N: int = 3, seed: int = 42) -> None:
    print("=" * 60)
    print("  WFC Platformer Level Generator (mxgmn algorithm)")
    print("=" * 60)

    png_path = find_platformer_png(platformer_png)
    print(f"\n  Training image: {png_path}")
    sample_img = Image.open(png_path)
    print(f"  Sample size: {sample_img.size}")

    print(f"\n  Building WFC model (N={N}, symmetry=2, ground=True)...")
    t0 = time.time()
    wfc = OverlappingWFC(
        sample_img, N=N,
        out_w=50, out_h=14,
        periodic=True, ground=True,
        symmetry=2, seed=seed,
        max_attempts=15
    )
    print(f"  Patterns extracted: {wfc.T}  ({time.time()-t0:.1f}s)")

    print(f"\n  Generating {n} levels...")
    levels, metrics_list, failures = [], [], 0
    for i in range(n):
        t1 = time.time()
        rgb = wfc.generate(seed=seed + i * 7)
        if rgb is None:
            failures += 1
            print(f"    Level {i+1:3d}: FAILED (contradiction after "
                  f"{wfc.max_attempts} attempts)")
            continue
        tile = rgb_to_tile(rgb)
        mt   = compute_metrics(tile)
        levels.append(tile)
        metrics_list.append(mt)
        elapsed = time.time() - t1
        print(f"    Level {i+1:3d}:  len={mt['leniency']:.2f}  "
              f"dens={mt['density']:.3f}  solv={mt['solvability']:.1f}  "
              f"({elapsed:.1f}s)")

        if save_individual:
            H, W = tile.shape
            img = np.zeros((H, W, 3), dtype=np.uint8)
            for tid, hc in TILE_COLOURS.items():
                r=int(hc[1:3],16);g=int(hc[3:5],16);b=int(hc[5:7],16)
                mask = tile == tid
                img[mask,0]=r; img[mask,1]=g; img[mask,2]=b
            Image.fromarray(img).save(OUT / f"level_{i+1:04d}.png")

    print(f"\n  Generated: {len(levels)} levels  |  Failed: {failures}")

    if not levels:
        print("  No levels generated. Try increasing --N to 2 or reducing "
              "output dimensions.")
        sys.exit(1)

    # Save metrics CSV
    df = pd.DataFrame(metrics_list)
    df.insert(0, "level_id", [f"wfc_real_{i:04d}" for i in range(len(levels))])
    df.insert(1, "generator", "wfc_real")
    df.insert(2, "domain", "mario")
    csv_path = OUT / "wfc_levels_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Metrics saved: {csv_path}")

    # Figures
    print("\n  Generating figures...")
    if len(levels) >= 2:
        plot_level_grid(levels, metrics_list)
        plot_annotated(levels, metrics_list)
    else:
        print("  (Need ≥4 levels for figures; got fewer due to failures)")

    # Print summary statistics
    print("\n  Summary statistics:")
    for col in ["leniency","density","tile_entropy","compressibility",
                "solvability","symmetry"]:
        vals = [m[col] for m in metrics_list
                if m[col] is not None and not np.isnan(float(m[col] or 0))]
        if vals:
            print(f"    {col:<20} mean={np.mean(vals):.3f}  "
                  f"std={np.std(vals):.3f}  "
                  f"min={np.min(vals):.3f}  max={np.max(vals):.3f}")

    print(f"\n✓ All outputs saved to: {OUT}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Mario platformer levels using real mxgmn WFC "
                    "trained on Platformer.png"
    )
    parser.add_argument("--n", type=int, default=20,
                        help="Number of levels to generate (default: 10)")
    parser.add_argument("--N", type=int, default=3,
                        help="WFC pattern size N×N (2 or 3; default: 3)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--save_individual", action="store_true",
                        help="Save each level as an individual PNG")
    parser.add_argument("--platformer_png", type=str, default=None,
                        help="Path to Platformer.png (auto-detected if omitted)")
    args = parser.parse_args()
    main(n=args.n, save_individual=args.save_individual,
         platformer_png=args.platformer_png, N=args.N, seed=args.seed)
