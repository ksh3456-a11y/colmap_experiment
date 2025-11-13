import argparse
import json
import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA

def visualize_camera_positions(json_path: Path, output_path: Path):
    """
    SFM JSON으로부터 카메라 extrinsic을 읽어와 2D상에 위치를 플롯합니다.
    
    Args:
        json_path (Path): SFM 결과 JSON 파일 경로
        output_path (Path): 저장할 PNG 파일 경로
    """
    # JSON 로드
    with open(json_path, "r") as f:
        data = json.load(f)
    
    frames = data["frames"]
    
    # 프레임 번호와 카메라 위치 추출
    positions = []
    frame_nums = []
    for fr in frames:
        file_path = fr["file_path"]
        # frame 번호 추출 (예: frame_0000_direction_0.png → 0)
        match = re.search(r"frame_(\d+)", file_path)
        if match:
            frame_num = int(match.group(1))
            frame_nums.append(frame_num)
        else:
            frame_nums.append(0)
        
        # extrinsic matrix에서 translation 부분 추출
        mat = np.array(fr["transform_matrix"])
        # 마지막 열이 translation (x,y,z)
        t = mat[:, 3]
        positions.append(t)
    
    positions = np.array(positions)
    frame_nums = np.array(frame_nums)
    
    # 색상 매핑 (min frame → 빨강, max frame → 파랑)
    min_f, max_f = frame_nums.min(), frame_nums.max()
    norm_frames = (frame_nums - min_f) / (max_f - min_f + 1e-8)
    colors = plt.cm.coolwarm(norm_frames)  # 빨강→파랑
    
    # PCA로 가장 직선에 가까운 평면 찾기
    pca = PCA(n_components=2)
    projected = pca.fit_transform(positions)
    
    # 플롯
    plt.figure(figsize=(8, 6))
    plt.scatter(projected[:, 0], projected[:, 1], c=colors, s=40)
    for i, fnum in enumerate(frame_nums):
        plt.text(projected[i, 0], projected[i, 1], str(fnum), fontsize=8)
    plt.title("Camera positions (projected to 2D)")
    plt.xlabel("PCA axis 1")
    plt.ylabel("PCA axis 2")
    sc = plt.scatter(projected[:, 0], projected[:, 1], c=colors, s=40)
    plt.colorbar(sc, label="Frame index")
    #plt.colorbar(plt.cm.ScalarMappable(cmap="coolwarm"), label="Frame index")
    plt.tight_layout()
    
    # 저장
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="Check COLMAP camera position")
    ap.add_argument("--jsonpath", required=True, help="Path to transforms.json")
    ap.add_argument("--out", required=True, help="Path to output image file(png)")
    args = ap.parse_args()

    visualize_camera_positions(args.jsonpath, args.out)

if __name__ == "__main__":
    main()