#!/usr/bin/env python3
"""
Visualize COLMAP pairwise matches as side-by-side images with green lines.

Inputs
------
- --images_dir: Directory containing original images used by COLMAP (filenames must match database names).
- --database: Path to COLMAP database.db
- --pairs: Path to pairs_sfm.txt (each line: "imgA imgB")
- --out_dir: Output directory for visualizations
- [optional] --max_lines: Limit number of lines per pair for readability
- [optional] --use_inliers_only: If True, prefer geometric inliers (default True)

Notes
-----
- Works with COLMAP's schema (images, keypoints, two_view_matches, inlier_matches).
- Handles pair_id encoding (min(id1,id2) goes first) and swaps columns if needed.
- Draws green lines and small green circles connecting matched keypoints.

Example
-------
python colmap_draw_pair_matches.py \
  --images_dir /path/to/images \
  --database /path/to/database.db \
  --pairs /path/to/pairs_sfm.txt \
  --out_dir ./viz_pairs \
  --max_lines 400
"""
from __future__ import annotations
import argparse
import os
import sqlite3
from typing import Tuple, Optional

import numpy as np
import cv2


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def pair_id(i1: int, i2: int) -> Tuple[int, bool]:
    """Return COLMAP pair_id and whether (i1,i2) were swapped.

    In COLMAP DB, pairs are stored with (min_id, max_id) order using
    pair_id = min_id * 2**32 + max_id.
    """
    if i1 < i2:
        return i1 * (2 ** 32) + i2, False
    else:
        return i2 * (2 ** 32) + i1, True


def fetch_image_id(conn: sqlite3.Connection, name: str) -> Optional[int]:
    cur = conn.execute("SELECT image_id FROM images WHERE name = ?", (name,))
    row = cur.fetchone()
    if row is not None:
        return int(row[0])
    # Try basename match (in case pairs list has basenames only)
    base = os.path.basename(name)
    cur = conn.execute("SELECT image_id FROM images WHERE name LIKE ?", (f"%{base}",))
    row = cur.fetchone()
    return int(row[0]) if row is not None else None


def read_keypoints(conn: sqlite3.Connection, image_id: int) -> np.ndarray:
    cur = conn.execute("SELECT data FROM keypoints WHERE image_id = ?", (image_id,))
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"No keypoints found for image_id={image_id}")
    data = row[0]
    kps = np.frombuffer(data, dtype=np.float32)
    if kps.size % 4 != 0:
        # Some COLMAP versions store x,y only (rare). Fallback to 2.
        if kps.size % 2 != 0:
            raise RuntimeError("Unexpected keypoints blob size")
        kps = kps.reshape(-1, 2)
        return kps.astype(np.float32)
    kps = kps.reshape(-1, 4)  # x, y, s, a
    return kps[:, :2].copy()

def read_matches(
    conn: sqlite3.Connection,
    id1: int,
    id2: int,
    prefer_inliers: bool = True,
) -> Optional[np.ndarray]:
    """Return Nx2 array of (kp_idx_in_img1, kp_idx_in_img2).

    Standard COLMAP:
      - inliers  : table 'two_view_geometries' (data = inlier matches)
      - putative : table 'matches' (data = raw matches)
    Also supports alt schemas with 'inlier_matches' / 'two_view_matches' if present.
    """
    pid, swapped = pair_id(id1, id2)

    def table_exists(name: str) -> bool:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (name,),
        )
        return cur.fetchone() is not None

    def _fetch_exact(table: str) -> Optional[np.ndarray]:
        cur = conn.execute(f"SELECT data FROM {table} WHERE pair_id = ?", (pid,))
        row = cur.fetchone()
        if row is None:
            return None
        arr = np.frombuffer(row[0], dtype=np.uint32).reshape(-1, 2)
        if swapped:
            arr = arr[:, [1, 0]]
        return arr

    def fetch_inliers() -> Optional[np.ndarray]:
        # Standard COLMAP
        if table_exists("two_view_geometries"):
            return _fetch_exact("two_view_geometries")
        # Alternate naming (rare)
        if table_exists("inlier_matches"):
            return _fetch_exact("inlier_matches")
        return None

    def fetch_putative() -> Optional[np.ndarray]:
        # Standard COLMAP
        if table_exists("matches"):
            return _fetch_exact("matches")
        # Alternate naming (rare)
        if table_exists("two_view_matches"):
            return _fetch_exact("two_view_matches")
        return None

    if prefer_inliers:
        m = fetch_inliers()
        if m is not None:
            return m
    return fetch_putative()



def load_image(img_path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    return img


def concat_side_by_side(img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, int]:
    """Concatenate two images side-by-side without rescaling.
    Returns the concatenated image and the x-offset for img2.
    """
    h = max(img1.shape[0], img2.shape[0])
    w1 = img1.shape[1]
    w2 = img2.shape[1]

    canvas = np.zeros((h, w1 + w2, 3), dtype=np.uint8)
    canvas[: img1.shape[0], :w1] = img1
    canvas[: img2.shape[0], w1 : w1 + w2] = img2
    return canvas, w1


def draw_matches(
    img1: np.ndarray,
    img2: np.ndarray,
    kps1: np.ndarray,
    kps2: np.ndarray,
    matches: np.ndarray,
    max_lines: Optional[int] = None,
) -> np.ndarray:
    vis, x_off = concat_side_by_side(img1, img2)

    if max_lines is not None and matches.shape[0] > max_lines:
        idx = np.linspace(0, matches.shape[0] - 1, max_lines).astype(int)
        matches = matches[idx]

    # Draw lines & circles in green (BGR: 0,255,0)
    for m in matches:
        i, j = int(m[0]), int(m[1])
        if i < 0 or j < 0 or i >= len(kps1) or j >= len(kps2):
            continue
        p1 = tuple(np.round(kps1[i]).astype(int))
        p2 = tuple(np.round(kps2[j]).astype(int))
        p2_shifted = (int(p2[0] + x_off), int(p2[1]))
        cv2.line(vis, p1, p2_shifted, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(vis, p1, 3, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, p2_shifted, 3, (0, 255, 0), -1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description="Visualize COLMAP pair matches")
    # New: root directory auto-discovery. You can still override each path manually.
    ap.add_argument("--root", required=True, help="Root directory of the experiment (e.g., test_03)")
    ap.add_argument("--images_dir", required=False, help="(Optional) Directory with original images; defaults to <root>/1_images or best match under root")
    ap.add_argument("--database", required=False, help="(Optional) Path to COLMAP database.db; auto-discovered under root")
    ap.add_argument("--pairs", required=False, help="(Optional) Path to pairs_sfm.txt; auto-discovered under root")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--max_lines", type=int, default=None, help="Max number of lines per pair")
    ap.add_argument(
        "--use_inliers_only",
        action="store_true",
        help="Prefer geometric inlier matches (default True)",
    )
    ap.add_argument(
        "--no_inliers",
        action="store_true",
        help="If set, do NOT prefer inliers; use two_view_matches",
    )
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    # ---------- Auto-discovery helpers ----------
    def find_first_with_name(root: str, filename: str) -> Optional[str]:
        for dirpath, _, filenames in os.walk(root):
            if filename in filenames:
                return os.path.join(dirpath, filename)
        return None

    def find_images_dir(root: str) -> Optional[str]:
        # Prefer <root>/1_images if it exists and contains pngs
        cand = os.path.join(root, "1_images")
        if os.path.isdir(cand):
            has_png = any(f.lower().endswith(".png") for f in os.listdir(cand))
            if has_png:
                return cand
        # Otherwise search for a directory under root that contains pngs (and ignore pure-json dirs)
        best = None
        best_count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            pngs = [f for f in filenames if f.lower().endswith('.png')]
            jsons = [f for f in filenames if f.lower().endswith('.json')]
            if len(pngs) >= 1:  # at least one png
                # prefer dirs with more pngs and not only jsons
                if len(pngs) > best_count:
                    best = dirpath
                    best_count = len(pngs)
        return best

    # ---------- Resolve inputs from root ----------
    root = os.path.abspath(args.root)

    images_dir = args.images_dir or find_images_dir(root)
    if images_dir is None:
        raise FileNotFoundError(
            f"Could not auto-discover images_dir under {root}. Expected <root>/1_images with .png files or another folder containing .pngs."
        )

    database = args.database or find_first_with_name(root, "database.db")
    if database is None:
        raise FileNotFoundError(f"Could not find database.db under {root}")

    pairs_path = args.pairs or find_first_with_name(root, "pairs-sfm.txt")
    if pairs_path is None:
        raise FileNotFoundError(f"Could not find pairs-sfm.txt under {root}")

    print("[Resolved paths]")
    print(f"  images_dir: {images_dir}")
    print(f"  database  : {database}")
    print(f"  pairs     : {pairs_path}")

    prefer_inliers = not args.no_inliers

    conn = sqlite3.connect(database)

    # Load name->id map once for speed
    name_to_id = {}
    cur = conn.execute("SELECT image_id, name FROM images")
    for iid, nm in cur.fetchall():
        name_to_id[nm] = int(iid)

    with open(pairs_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    # Ensure we only process .png pairs
    def is_png_name(nm: str) -> bool:
        return nm.lower().endswith('.png')

    filtered_lines = []
    for line in lines:
        parts = line.split()
        if len(parts) != 2:
            print(f"[WARN] Bad line (skip): {line}")
            continue
        a_name, b_name = parts[0], parts[1]
        if not (is_png_name(a_name) and is_png_name(b_name)):
            print(f"[INFO] Skip non-png pair: {a_name} {b_name}")
            continue
        filtered_lines.append((a_name, b_name))

    lines = filtered_lines

    for a_name, b_name in lines:
        # Resolve image IDs
        id1 = name_to_id.get(a_name)
        if id1 is None:
            id1 = fetch_image_id(conn, a_name)
        id2 = name_to_id.get(b_name)
        if id2 is None:
            id2 = fetch_image_id(conn, b_name)

        if id1 is None or id2 is None:
            print(f"[WARN] Could not find image ids for pair: {a_name}, {b_name}")
            continue

        # Read keypoints & matches
        try:
            kps1 = read_keypoints(conn, id1)
            kps2 = read_keypoints(conn, id2)
        except Exception as e:
            print(f"[WARN] Keypoints missing for pair {a_name}, {b_name}: {e}")
            continue

        matches = read_matches(conn, id1, id2, prefer_inliers=prefer_inliers)
        if matches is None or len(matches) == 0:
            print(f"[INFO] No matches found for pair: {a_name} <-> {b_name}")
            continue

        # Load images (from resolved images_dir) and save output
        img1_path = os.path.join(images_dir, a_name)
        img2_path = os.path.join(images_dir, b_name)
        if not os.path.exists(img1_path):
            print(f"[WARN] Missing image file: {img1_path}")
            continue
        if not os.path.exists(img2_path):
            print(f"[WARN] Missing image file: {img2_path}")
            continue

        img1 = load_image(img1_path)
        img2 = load_image(img2_path)

        vis = draw_matches(img1, img2, kps1, kps2, matches, max_lines=args.max_lines)

        out_name = f"{os.path.splitext(os.path.basename(a_name))[0]}___{os.path.splitext(os.path.basename(b_name))[0]}.png"
        out_path = os.path.join(args.out_dir, out_name)
        ok = cv2.imencode(".png", vis)[1].tofile(out_path)
        if ok:
            print(f"[OK] Saved: {out_path}  (matches: {matches.shape[0]})")
        else:
            print(f"[ERR] Failed to save: {out_path}")

    conn.close()



if __name__ == "__main__":
    main()
