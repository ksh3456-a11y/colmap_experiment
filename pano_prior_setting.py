# 파노라마 카메라로 찍은 데이터가 가진 prior(사전정보)를 활용하여 3D공간상에 카메라를 배치하는 코드입니다. 동작구성은 다음과 같습니다.
# 1. 카메라의 포즈 집합으로부터 카메라의 포지션을 읽어낸 후 PCA 분석을 통해 카메라가 위치한 평면을 알아냄.
# 2. 평면에 수직한 벡터를 회전축으로 설정. 
# 3. 카메라의 up vector를 활용하여 법선벡터의 +/- 방향 수정.
# 4. 회전축을 사용하여 각 카메라의 위치에서 90도씩 회전하여 3개의 다른 카메라 생성.

import json
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np


def load_transforms_json(json_path: Path) -> List[Dict]:
    """Load frames from transforms.json."""
    with open(json_path, "r") as f:
        data = json.load(f)
    frames = data.get("frames", [])
    return frames


def extract_extrinsics(frames: List[Dict]) -> List[np.ndarray]:
    """Extract 4x4 transform matrices from frames as numpy arrays."""
    extrinsics = []
    for fr in frames:
        tm = fr.get("transform_matrix", None)
        if tm is None:
            continue
        M = np.array(tm, dtype=np.float64)
        if M.shape != (4, 4):
            raise ValueError(f"transform_matrix must be 4x4, got {M.shape}")
        extrinsics.append(M)
    return extrinsics

#extrinsic 매트릭스로부터 카메라 포지션 추출
def camera_positions_from_extrinsics(
    extrinsics: List[np.ndarray],
    is_camera_to_world: bool = True
) -> np.ndarray:
    positions = []
    for M in extrinsics:
        R = M[:3, :3]
        t = M[:3, 3]
        if is_camera_to_world:
            c = t
        else:
            # world-to-camera: x_cam = R x_world + t
            # camera center in world: c = -R^T t
            c = -R.T @ t
        positions.append(c)
    return np.vstack(positions)

# 중심점으로 부터의 벡터를 계산한 후 SVD로 평면 계산
def pca_plane(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    if points.shape[0] < 3:
        raise ValueError("At least 3 points are required to fit a plane.")
    centroid = points.mean(axis=0)
    X = points - centroid
    # SVD on covariance-equivalent: X^T X
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    # The normal is the singular vector associated with the smallest singular value.
    normal = Vt[-1, :]
    normal = normal / np.linalg.norm(normal)
    variance_along_normal = S[-1]**2 / (points.shape[0] - 1) if points.shape[0] > 1 else 0.0
    return normal, centroid, variance_along_normal


# transforms.json을 입력받아 pca분석 후 평면과 법선백턴 계산
# is_camera_to_world : NerfStudio의 포맷은 ray계산을 위해 camera_to_world 형태로 카메라 파라미터를 사용하므로 다른 경우 체크필요
def compute_camera_plane_from_json(
    json_path: Path,
    is_camera_to_world: bool = True
) -> Dict:
    frames = load_transforms_json(json_path)
    extrinsics = extract_extrinsics(frames)
    positions = camera_positions_from_extrinsics(extrinsics, is_camera_to_world=is_camera_to_world)
    plane_normal, plane_point, plane_variance = pca_plane(positions)

    return {"extrinsics": extrinsics,
        "positions": positions,
        "plane_normal": plane_normal,
        "plane_point": plane_point,
        "plane_variance": plane_variance,
    }


def main():
    ap = argparse.ArgumentParser(description="Set pano cameras using custom prior")
    ap.add_argument("--json", required=True, help="Path to transforms.json")
    args = ap.parse_args()

    data = compute_camera_plane_from_json(args.json)
    print("extrinsic:\n",data["extrinsic"])
    print("positions:\n",data["positions"])
    print("plane_normal:\n",data["plane_normal"])
    print("plane_point:\n",data["plane_point"])


    

if __name__ == "__main__":
    main()