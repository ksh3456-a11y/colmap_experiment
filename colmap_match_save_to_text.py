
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

# def unpack_pair_id(pid: int) -> Tuple[int, int]:
#     """Inverse of pair_id packing: returns (min_image_id, max_image_id)."""
#     i_min = pid >> 32
#     i_max = pid & 0xFFFFFFFF
#     return int(i_min), int(i_max)
def unpack_pair_id(pair_id: int):
    i = pair_id // 2147483647
    j = pair_id % 2147483647
    return i, j


def main():
    ap = argparse.ArgumentParser(description="Dump COLMAP pair match counts from database.db")
    ap.add_argument("--root", required=True, help="Root directory of the experiment (e.g., test_03)")
    ap.add_argument("--database", required=False, help="(Optional) Path to COLMAP database.db; auto-discovered under root if omitted")
    ap.add_argument("--out", required=True, help="Output txt path (e.g., pair_counts.txt)")
    ap.add_argument("--no_inliers", action="store_true", help="Do NOT prefer inliers; use putative matches from 'matches'")
    ap.add_argument("--min_count", type=int, default=0, help="Only dump pairs with at least this many matches")
    ap.add_argument("--only_png", action="store_true", help="Keep only pairs where both image names end with .png")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    #db_path = args.database or find_first_with_name(root, "colmap_after.db")
    db_path = args.database or find_first_with_name(root, "database.db")
    if not db_path:
        raise FileNotFoundError(f"Could not find database.db under {root}")

    conn = sqlite3.connect(db_path)

    # Map: image_id -> name
    id_to_name = {}
    for iid, nm in conn.execute("SELECT image_id, name FROM images"):
        id_to_name[int(iid)] = str(nm)

    prefer_inliers = not args.no_inliers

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
        if count < args.min_count:
            continue
        i_min, i_max = unpack_pair_id(int(pid))
        a_name = id_to_name.get(i_min)
        b_name = id_to_name.get(i_max)
        if not a_name or not b_name:
            continue
        if args.only_png:
            if not (a_name.lower().endswith(".png") and b_name.lower().endswith(".png")):
                continue
        results.append((a_name, b_name, count))

    # Sort descending by count (optional but handy)
    results.sort(key=lambda t: t[2], reverse=True)

    # Write out
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for a, b, c in results:
            f.write(f"{a} {b} {c}\n")

    print(f"[OK] Wrote {len(results)} pairs to {args.out}  (source: {source})")
    conn.close()

if __name__ == "__main__":
    main()