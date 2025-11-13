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
python colmap_match_visualize.py \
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
    콜멥 페어 아이디는 64비트 정수로 정의되며 앞의 32비트/뒤의 32비트를 두 이미지가 나눠서 씀. 
    페어에서 아이디 값이 큰 이미지가 앞의 것을 사용함. 이 64비트 인덱스 값을 계산하기 위한 함수
    """
    if i1 < i2:
        return i1 * (2 ** 32) + i2, False
    else:
        return i2 * (2 ** 32) + i1, True

# 이미지 파일 명(name)으로 colmap db에서 이미지 id를 찾아옴
def fetch_image_id(conn: sqlite3.Connection, name: str) -> Optional[int]:
    cur = conn.execute("SELECT image_id FROM images WHERE name = ?", (name,))
    row = cur.fetchone()
    if row is not None:
        return int(row[0])
    # 위의 1차 시도에서 찾을 수 없을 경우 부분 일치 시도(상대경로 혹은 절대경로가 섞인 경우를 대비)
    # Try basename match (in case pairs list has basenames only)
    base = os.path.basename(name)
    cur = conn.execute("SELECT image_id FROM images WHERE name LIKE ?", (f"%{base}",))
    row = cur.fetchone()
    return int(row[0]) if row is not None else None

#int 형태의 이미지 id값을 받아 db에서 해당 이미지의 keypoints blob(x y scale angle 이 정의된 데이터 덩어리)를 읽어옴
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
    kps = kps.reshape(-1, 6)  # x, y, s, a
    return kps[:, :2].copy()

#int 형태의 이미지 id값을 받아 db에서 해당 이미지의 keypoints blob(x y scale angle 이 정의된 데이터 덩어리)를 읽어옴
def read_keypoints2(conn: sqlite3.Connection, image_id: int) -> np.ndarray:
    cur = conn.execute("SELECT rows, cols, data FROM keypoints WHERE image_id=?", (image_id,))
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"No keypoints found for image_id={image_id}")
    rows, cols, data = row
    kps = np.frombuffer(data, dtype=np.float32).reshape(rows, cols)
    return kps[:, :2].copy()  # 항상 앞의 두 값이 (x,y)

# 두 이미지 id를 입력받아 매칭점을 반환. 출력형태는 array([12, 45], [7, 8], ...)로 [이미지1의 n번째 키포인트, 이미지2의 m번째 키포인트] 형태
# prefer_inliners = True 일 경우 RANSAC등을 활용한 매칭을 읽고, False일 경우 단순 feature descriptor 기반 매칭을 읽음
# def read_matches(conn: sqlite3.Connection, id1: int, id2: int, prefer_inliers: bool = True,) -> Optional[np.ndarray]:
#     pid, swapped = pair_id(id1, id2)

#     def _fetch(table: str) -> Optional[np.ndarray]:
#         cur = conn.execute(f"SELECT data FROM {table} WHERE pair_id = ?", (pid,))
#         row = cur.fetchone()
#         if row is None:
#             return None
#         arr = np.frombuffer(row[0], dtype=np.uint32).reshape(-1, 2)
#         # Stored w.r.t (min_id, max_id). If user requested (id1,id2) reversed, swap columns.
#         if swapped:
#             arr = arr[:, [1, 0]]
#         return arr

#     if prefer_inliers:
#         matches = _fetch("inlier_matches")
#         if matches is not None:
#             return matches
#     return _fetch("two_view_matches")

def read_descriptors(conn, image_id: int) -> np.ndarray:
    # COLMAP schema: descriptors(row-major uint8) with rows=dim, cols=num, data BLOB
    cur = conn.execute("SELECT rows, cols, data FROM descriptors WHERE image_id=?", (image_id,))
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"No descriptors for image_id={image_id}")
    r, c, blob = int(row[0]), int(row[1]), row[2]
    desc = np.frombuffer(blob, dtype=np.uint8).reshape((r, c), order="F")  # COLMAP stores column-major
    # convert to float32 for distance; also L2-normalize if using SIFT-like
    desc = desc.astype(np.float32)
    # If they are SIFT (uint8 0..255 hist bins), normalization helps
    eps = 1e-8
    norms = np.linalg.norm(desc, axis=0, keepdims=True) + eps
    desc = desc / norms
    return desc  # shape (dim, num_keypoints)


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
        #
        if row is None or row[0] is None:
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

    # for m in matches[:10]:
    #     i, j = int(m[0]), int(m[1])
    #     if i < 0 or j < 0 or i >= len(kps1) or j >= len(kps2):
    #         continue
    #     print(i, j , kps1.shape, kps2.shape)
    #     print("match indices:", i, j, "coords:", kps1[i], kps2[j])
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

# faview의 sfm 결과 디렉토리 경로로 설정
def dir_setting(input_path):
    image_path = os.path.join(input_path, "1_images")


def main():
    ap = argparse.ArgumentParser(description="Visualize COLMAP pair matches (DB-only)")
    # Root auto-discovery remains. You can still override manually.
    ap.add_argument("--root", required=True, help="Root directory of the experiment (e.g., test_03)")
    ap.add_argument("--images_dir", required=False, help="(Optional) Directory with original images; defaults to <root>/1_images or best match under root")
    ap.add_argument("--database", required=False, help="(Optional) Path to COLMAP database.db; auto-discovered under root")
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

    ap.add_argument("--topk_by_desc", type=int, default=None,
                help="(Optional) Keep top-K matches ranked by descriptor L2 distance (smaller=better)")
    ap.add_argument("--max_desc_dist", type=float, default=None,
                    help="(Optional) Keep matches with descriptor distance <= this threshold")
    ap.add_argument("--ransac", action="store_true",
                    help="If set, run geometric verification (RANSAC) and keep inliers only")
    ap.add_argument("--ransac_model", choices=["F", "H", "E"], default="F",
                    help="RANSAC model: F(fundamental, default), H(homography), E(essential, needs intrinsics)")
    ap.add_argument("--ransac_thresh", type=float, default=1.0,
                    help="RANSAC reprojection threshold in pixels (default: 1.0)")
    ap.add_argument("--ransac_conf", type=float, default=0.999,
                    help="RANSAC confidence (0~1, default: 0.999)")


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
        # Otherwise search for a directory under root that contains pngs
        best = None
        best_count = 0
        for dirpath, dirnames, filenames in os.walk(root):
            pngs = [f for f in filenames if f.lower().endswith('.png')]
            if len(pngs) >= 1:  # at least one png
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

    print("[Resolved paths]")
    print(f"  images_dir: {images_dir}")
    print(f"  database  : {database}")

    # prefer_inliers: default True unless --no_inliers passed
    prefer_inliers = not args.no_inliers

    conn = sqlite3.connect(database)

    # Load name<->id maps once for speed
    name_to_id: Dict[str, int] = {}
    id_to_name: Dict[int, str] = {}
    cur = conn.execute("SELECT image_id, name FROM images")
    for iid, nm in cur.fetchall():
        iid = int(iid)
        name_to_id[nm] = iid
        id_to_name[iid] = nm

    # ---------- Derive pairs directly from DB ----------
    def decode_pair_id(pair_id: int) -> tuple[int, int]:
        # COLMAP encodes pair_id via (i < j): pair_id = i * 2^32 + j
        i = pair_id // (2**32)
        j = pair_id % (2**32)
        return i, j

    pair_ids = set()

    if prefer_inliers:
        # Use geometrically verified pairs if available
        try:
            cur = conn.execute("SELECT pair_id FROM two_view_geometries WHERE data IS NOT NULL")
            pair_ids = {int(r[0]) for r in cur.fetchall()}
        except sqlite3.OperationalError:
            pair_ids = set()

        # Fallback to raw matches if no verified pairs exist
        if not pair_ids:
            try:
                cur = conn.execute("SELECT pair_id FROM matches")
                pair_ids = {int(r[0]) for r in cur.fetchall()}
            except sqlite3.OperationalError:
                pair_ids = set()
    else:
        # Use raw two-view matches
        try:
            cur = conn.execute("SELECT pair_id FROM matches")
            pair_ids = {int(r[0]) for r in cur.fetchall()}
        except sqlite3.OperationalError:
            pair_ids = set()

    if not pair_ids:
        print("[INFO] No pairs found in database tables (two_view_geometries / matches). Nothing to visualize.")
        conn.close()
        return

    # Build list of (nameA, nameB) filtered to .png only and that exist on disk
    pairs_names: list[tuple[str, str]] = []
    for pid in pair_ids:
        id1, id2 = decode_pair_id(pid)
        a_name = id_to_name.get(id1)
        b_name = id_to_name.get(id2)
        if a_name is None or b_name is None:
            # Should be rare but skip if images table inconsistent
            continue
        # keep .png-only pairs to match original behavior
        if not (a_name.lower().endswith(".png") and b_name.lower().endswith(".png")):
            continue
        pairs_names.append((a_name, b_name))

    if not pairs_names:
        print("[INFO] No .png pairs found in database. Nothing to visualize.")
        conn.close()
        return

    # ---------- Iterate pairs and visualize ----------
    for a_name, b_name in pairs_names:
        # Resolve image IDs
        id1 = name_to_id.get(a_name)
        id2 = name_to_id.get(b_name)
        if id1 is None or id2 is None:
            print(f"[WARN] Could not find image ids for pair: {a_name}, {b_name}")
            continue

        # Read keypoints & matches
        try:
            kps1 = read_keypoints2(conn, id1)
            kps2 = read_keypoints2(conn, id2)
        except Exception as e:
            print(f"[WARN] Keypoints missing for pair {a_name}, {b_name}: {e}")
            continue
        print(id1, id2, "idname")
        matches = read_matches(conn, id1, id2, prefer_inliers=prefer_inliers)
        if matches is None or len(matches) == 0:
            print(f"[INFO] No matches found for pair: {a_name} <-> {b_name}")
            continue

        # Load images (from resolved images_dir) and save output
        img1_path = os.path.join(images_dir, a_name)
        img2_path = os.path.join(images_dir, b_name)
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


        # if args.topk_by_desc is not None or args.max_desc_dist is not None:
        #     try:
        #         d1 = read_descriptors(conn, id1)  # (D, N1)
        #         d2 = read_descriptors(conn, id2)  # (D, N2)
        #         idx1 = matches[:, 0]
        #         idx2 = matches[:, 1]
        #         # 안전장치: 인덱스 범위 확인
        #         valid = (idx1 >= 0) & (idx1 < d1.shape[1]) & (idx2 >= 0) & (idx2 < d2.shape[1])
        #         if not np.all(valid):
        #             matches = matches[valid]
        #             idx1 = matches[:, 0]
        #             idx2 = matches[:, 1]
        #             if len(matches) == 0:
        #                 print(f"[INFO] All matches invalid after index check: {a_name} <-> {b_name}")
        #                 continue
        #         # L2 distance(작을수록 좋음)
        #         diffs = d1[:, idx1] - d2[:, idx2]   # (D, M)
        #         dists = np.sqrt(np.sum(diffs * diffs, axis=0))  # (M,)

        #         keep_mask = np.ones(len(matches), dtype=bool)
        #         if args.max_desc_dist is not None:
        #             keep_mask &= (dists <= args.max_desc_dist)
        #         if args.topk_by_desc is not None and args.topk_by_desc < keep_mask.sum():
        #             # top-K by smallest distance
        #             order = np.argsort(dists)
        #             top_idx = order[:args.topk_by_desc]
        #             mask_top = np.zeros(len(matches), dtype=bool)
        #             mask_top[top_idx] = True
        #             keep_mask &= mask_top

        #         matches = matches[keep_mask]
        #         dists = dists[keep_mask]
        #         if len(matches) == 0:
        #             print(f"[INFO] No matches after descriptor filtering: {a_name} <-> {b_name}")
        #             continue
        #     except Exception as e:
        #         print(f"[WARN] Descriptor-based filtering skipped for pair {a_name}, {b_name}: {e}")

        # # ---- (B) RANSAC geometric verification (optional) ----
        # if args.ransac:
        #     # 키포인트 좌표 추출
        #     # kps1/kps2는 (N,2) with (x,y) expected by draw_matches
        #     # 안전장치: 인덱스 범위 확인
            
        #     print(kps1.shape, matches.shape)
        #     pts1 = kps1[matches[:, 1], :2].astype(np.float32)
        #     pts2 = kps2[matches[:, 0], :2].astype(np.float32)

        #     model = args.ransac_model.upper()
        #     inlier_mask = None
        #     if model == "F":
        #         # 보편적: 에피폴라 제약, 왜곡 없는 2D-2D
        #         F, inliers = cv2.findFundamentalMat(
        #             pts1, pts2, method=cv2.FM_RANSAC,
        #             ransacReprojThreshold=args.ransac_thresh,
        #             confidence=args.ransac_conf
        #         )
        #         inlier_mask = (inliers.ravel() == 1) if inliers is not None else None
        #     elif model == "H":
        #         # 평면 장면/순수한 평면적 움직임에 적합
        #         H, inliers = cv2.findHomography(
        #             pts1, pts2, method=cv2.RANSAC,
        #             ransacReprojThreshold=args.ransac_thresh,
        #             confidence=args.ransac_conf
        #         )
        #         inlier_mask = (inliers.ravel() == 1) if inliers is not None else None
        #     elif model == "E":
        #         # Essential은 내재파라미터 필요. 없으면 F 권장.
        #         # 여긴 intrinsics가 없으니 일반적으로 F 사용을 권장.
        #         E, inliers = cv2.findEssentialMat(
        #             pts1, pts2, method=cv2.RANSAC,
        #             threshold=args.ransac_thresh,
        #             confidence=args.ransac_conf
        #         )
        #         inlier_mask = (inliers.ravel() == 1) if inliers is not None else None

        #     if inlier_mask is None:
        #         print(f"[INFO] RANSAC failed to find inliers: {a_name} <-> {b_name}")
        #         continue

        #     matches = matches[inlier_mask]
        #     if len(matches) == 0:
        #         print(f"[INFO] No inliers after RANSAC: {a_name} <-> {b_name}")
        #         continue