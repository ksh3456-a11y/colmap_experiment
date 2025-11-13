import sqlite3, numpy as np
import argparse
# def decode_pair_id(pair_id: int):
#     j = int(pair_id & 0xFFFFFFFF)
#     i = int(pair_id >> 32)
#     return i, j  # (id_small, id_large)

def decode_pair_id(pair_id: int):
    i = pair_id // 2147483647
    j = pair_id % 2147483647
    return i, j

def count_keypoints(conn, image_id: int) -> int:
    cur = conn.execute("SELECT rows FROM keypoints WHERE image_id=?", (image_id,))
    row = cur.fetchone()
    total = conn.execute("SELECT COUNT(*) FROM keypoints").fetchone()[0]
    print(f"[INFO] {image_id}'s Total keypoints rows in DB: {total}")
    return int(row[0]) if row else 0

def max_match_index(arr: bytes) -> int:
    m = np.frombuffer(arr, dtype=np.uint32).reshape(-1, 2)
    return int(m.max()) if m.size else -1

def audit_db(database: str, limit=50):
    conn = sqlite3.connect(database)
    id2name = dict(conn.execute("SELECT image_id, name FROM images").fetchall())

    bad = 0
    cur = conn.execute("SELECT pair_id, data FROM matches")
    for i, (pid, blob) in enumerate(cur):
        if i >= limit and limit > 0: break
        if blob is None: continue
        m = np.frombuffer(blob, dtype=np.uint32).reshape(-1, 2)
        if m.size == 0: continue
        id_small, id_large = decode_pair_id(pid)
        n_small = count_keypoints(conn, id_small)
        n_large = count_keypoints(conn, id_large)

        over0 = (m[:,0] >= n_small).sum()
        over1 = (m[:,1] >= n_large).sum()
        if over0 or over1:
            bad += 1
            print(f"[BAD] pair_id={pid} ({id2name.get(id_small)} , {id2name.get(id_large)}) "
                  f" n_small={n_small} n_large={n_large} "
                  f"max0={m[:,0].max()} max1={m[:,1].max()} "
                  f"over0={over0} over1={over1}")

    print(f"[DONE] Audited {i+1 if limit>0 else 'all'} pairs; bad={bad}")
    conn.close()

def main():
    ap = argparse.ArgumentParser(description="Check COLMAP database.db")
    ap.add_argument("--database", required=True, help="Path to COLMAP database.db")
    args = ap.parse_args()

    audit_db(args.database, limit=99999)

if __name__ == "__main__":
    main()

# 사용 예: audit_db("/path/to/database.db", limit=0)  # 전체 검사
