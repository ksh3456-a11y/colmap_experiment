import sqlite3
import argparse
from typing import List

def get_image_filenames(db_path: str) -> List[str]:
    """
    SQLite database.db에서 이미지 파일명을 읽어옵니다.
    
    Args:
        db_path (str): database.db 파일 경로
    
    Returns:
        List[str]: 이미지 파일명 리스트
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # COLMAP의 경우 images 테이블에 name 컬럼이 있음
    cursor.execute("SELECT name FROM images")
    rows = cursor.fetchall()
    
    conn.close()
    
    # 튜플에서 문자열만 추출
    filenames = [row[0] for row in rows]
    return filenames

def main():
    ap = argparse.ArgumentParser(description="Check COLMAP database.db")
    ap.add_argument("--database", required=True, help="Path to COLMAP database.db")
    args = ap.parse_args()

    print(get_image_filenames(args.database))

if __name__ == "__main__":
    main()