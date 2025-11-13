#!/usr/bin/env python3
"""
Copy images matched with a given image name from two pair-list text files.

Each txt file contains lines of the form:
    a.png b.png
    c.png d.png
meaning the two images on that line are a matched pair.

This script:
- Reads two txt files (pairs.txt, pairs2.txt style)
- Finds all images that are paired with a target image name (hardcoded below or via --image)
- Copies those matched images *and* the target image itself into two output subfolders
  named after each txt file (basename without extension) under --output_path.
- Images are located by recursively searching --root_path.

Example:
    python copy_matched_images_from_pairs.py \
      --pairs /data/pairs.txt \
      --pairs2 /data/pairs2.txt \
      --root_path /data/images_root \
      --output_path ./picked \
      --image a.png
"""

from __future__ import annotations
import argparse
import os
import sqlite3
from typing import Optional, Tuple, List

def find_first_with_name(root: str, filename: str, followlinks: bool = True) -> Optional[str]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=followlinks):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None

def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None

def unpack_pair_id(pair_id: int):
    i = pair_id // 2147483647
    j = pair_id % 2147483647
    return i, j


def from_db_to_text(root, out, no_inliers=False, min_count=0, only_png=True):
    #ap.add_argument("--root", required=True, help="Root directory of the experiment (e.g., test_03)")
    #ap.add_argument("--database", required=False, help="(Optional) Path to COLMAP database.db; auto-discovered under root if omitted")
    #ap.add_argument("--out", required=True, help="Output txt path (e.g., pair_counts.txt)")

    root = os.path.abspath(root)
    db_path = find_first_with_name(root, "database.db")
    if not db_path:
        raise FileNotFoundError(f"Could not find database.db under {root}")

    conn = sqlite3.connect(db_path)

    # Map: image_id -> name
    id_to_name = {}
    for iid, nm in conn.execute("SELECT image_id, name FROM images"):
        id_to_name[int(iid)] = str(nm)

    prefer_inliers = not no_inliers

    rows: List[Tuple[int, bytes]] = []
    if prefer_inliers and table_exists(conn, "two_view_geometries"):
        rows = list(conn.execute("SELECT pair_id, data FROM two_view_geometries"))
        source = "two_view_geometries (inliers)"
    elif table_exists(conn, "matches"):
        rows = list(conn.execute("SELECT pair_id, data FROM matches"))
        source = "matches (putative)"
    else:
        # Some non-standard dumps use alternate names; try them just in case
        tried = []
        if table_exists(conn, "inlier_matches"):
            rows = list(conn.execute("SELECT pair_id, data FROM inlier_matches")); source = "inlier_matches"; tried.append("inlier_matches")
        if not rows and table_exists(conn, "two_view_matches"):
            rows = list(conn.execute("SELECT pair_id, data FROM two_view_matches")); source = "two_view_matches"; tried.append("two_view_matches")
        if not rows:
            raise RuntimeError("No compatible matches table found (looked for two_view_geometries, matches, inlier_matches, two_view_matches).")

    # Build list of (nameA, nameB, count)
    results: List[Tuple[str, str, int]] = []
    for pid, blob in rows:
        if blob is None:
            continue
        # Each match is two uint32 indices -> 8 bytes
        count = (len(blob) // 4) // 2
        if count < min_count:
            continue
        i_min, i_max = unpack_pair_id(int(pid))
        a_name = id_to_name.get(i_min)
        b_name = id_to_name.get(i_max)
        if not a_name or not b_name:
            continue
        if only_png:
            if not (a_name.lower().endswith(".png") and b_name.lower().endswith(".png")):
                continue
        results.append((a_name, b_name, count))

    # Sort descending by count (optional but handy)
    results.sort(key=lambda t: t[2], reverse=True)

    # Write out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for a, b, c in results:
            f.write(f"{a} {b} {c}\n")

    print(f"[OK] Wrote {len(results)} pairs to {out}  (source: {source})")
    conn.close()



import argparse
import os
import shutil
from typing import Dict, List, Set, Tuple

# ---------------------------------------------
# Hardcoded default target image (can be overridden by --image)
IMAGE_NAME_DEFAULT = "a.png"
# ---------------------------------------------


def build_file_index(root: str, exts=(".png", ".jpg", ".jpeg")) -> Dict[str, List[str]]:
    """Walk root and index filenames (case-insensitive) -> list of full paths.
    If the same filename appears multiple times in different folders,
    we keep all candidates and copy the first by default.
    """
    idx: Dict[str, List[str]] = {}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            lower = fn.lower()
            if not lower.endswith(exts):
                continue
            idx.setdefault(lower, []).append(os.path.join(dirpath, fn))
    return idx


def parse_pairs_file(path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip().split("\n")[0]
            if not ln:
                continue
            parts = ln.split()
            #if len(parts) != 2:
            #    print(f"[WARN] skip bad line in {path}: {ln}")
            #    continue
            
            a, b = parts[0].strip(), parts[1].strip()
            pairs.append((a, b))
    return pairs

def parse_pairs_file2(path: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            #if len(parts) != 2:
            #    print(f"[WARN] skip bad line in {path}: {ln}")
            #    continue
            a, b = parts[0].strip(), parts[1].strip()
            pairs.append((a, b))
    return pairs


def collect_matches_for(target_name: str, pairs: List[Tuple[str, str]]) -> Set[str]:
    target_lower = target_name.lower()
    out: Set[str] = set()
    for a, b in pairs:
        a_l, b_l = a.lower(), b.lower()
        if a_l == target_lower:
            out.add(b)
        elif b_l == target_lower:
            out.add(a)
    return out


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def copy_one(filename: str, index: Dict[str, List[str]], out_dir: str) -> bool:
    key = filename.lower()
    paths = index.get(key, [])
    if not paths:
        print(f"[MISS] {filename} not found in index")
        return False
    src = paths[0]
    dst = os.path.join(out_dir, os.path.basename(src))
    ensure_dir(out_dir)
    shutil.copy2(src, dst)
    print(f"[COPY] {src} -> {dst}")
    return True


def main():
    ap = argparse.ArgumentParser(description="Copy matched images for a target image from two pair files")
    ap.add_argument("--pairs", required=True, help="Path to first pairs txt file")
    #ap.add_argument("--database", required=True, help="Path to db file(for second pairs)")
    ap.add_argument("--pairs2", required=True, help="Path to second pairs txt file")
    ap.add_argument("--image_path", required=True, help="Root folder containing original images (searched recursively)")
    ap.add_argument("--output_path", required=True, help="Output folder where two subfolders will be created")
    ap.add_argument("--image", default=IMAGE_NAME_DEFAULT, help="Target image filename (default: value hardcoded in script)")
    ap.add_argument("--copy_self", action="store_true", help="Also copy the target image itself into each output folder")
    args = ap.parse_args()

    root_path = os.path.dirname(args.image_path.rstrip("/"))
    
    target = next((os.path.join(dp, f) for dp,_,fs in os.walk(root_path) for f in fs if f == "pairs-sfm.txt"), None)
    shutil.copy(target, args.pairs)
    from_db_to_text(root_path, args.pairs2, no_inliers=False, min_count=0, only_png=True)

    target = args.image
    pairs1 = parse_pairs_file(args.pairs)
    pairs2 = parse_pairs_file(args.pairs2)

    # Build index of files under root (case-insensitive)
    print(f"[INDEX] Scanning {args.image_path} ...")
    index = build_file_index(args.image_path)
    print(f"[INDEX] Indexed {sum(len(v) for v in index.values())} files with supported extensions")

    # Collect matches for each file
    matches1 = collect_matches_for(target, pairs1)
    matches2 = collect_matches_for(target, pairs2)

    target_name = target.split(".")[0]

    # Prepare output subfolders (use txt basenames without extension)
    name1 = os.path.splitext(os.path.basename(args.pairs))[0]
    name2 = os.path.splitext(os.path.basename(args.pairs2))[0]
    out1 = os.path.join(args.output_path, target_name, name1)
    out2 = os.path.join(args.output_path, target_name, name2)
    ensure_dir(out1)
    ensure_dir(out2)

    shutil.copy(os.path.join(args.image_path, target), os.path.join(args.output_path, target_name, target))

    # Optionally copy the target image into both
    if args.copy_self:
        copy_one(target, index, out1)
        copy_one(target, index, out2)

    # Copy all matched images for each list
    miss1 = 0
    for fn in sorted(matches1):
        ok = copy_one(fn, index, out1)
        if not ok:
            miss1 += 1

    miss2 = 0
    for fn in sorted(matches2):
        ok = copy_one(fn, index, out2)
        if not ok:
            miss2 += 1

    print("\n[SUMMARY]")
    print(f"Target image : {target}")
    print(f"Pairs file 1 : {args.pairs} -> {len(matches1)} matches (missing {miss1})")
    print(f"Pairs file 2 : {args.pairs2} -> {len(matches2)} matches (missing {miss2})")
    print(f"Output dirs  : {out1}, {out2}")

# USAGE : python copy_match_images_from_pairs.py --pairs match_after_colmap.txt --pairs2 pairs-sfm.txt --root_path ../faviewlight_pipeline/src/output/test_05/1_images/ --output_path match_pairs --image frame_0000_theta_000_phi_p00.png
if __name__ == "__main__":
    main()
