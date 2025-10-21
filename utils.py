import json
from pathlib import Path
import pickle

def get_metadata_dict(metadata_path: Path) -> dict:
    """Đọc tệp metadata JSON và trả về dưới dạng từ điển."""
    if not metadata_path.exists():
        print(f"Cảnh báo: Tệp metadata không tồn tại tại {metadata_path}. Bỏ qua metadata.")
        return {}
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return metadata


def get_video_dict_from_faiss(file_path: Path) -> dict:
    """Đọc tệp faiss pkl và trả về từ điển video."""

    if not file_path.exists():
        print(f"Cảnh báo: Tệp faiss không tồn tại tại {file_path}. Bỏ qua video_dict.")
        return {}
    with open(file_path, "rb") as f:
        data = pickle.load(f)

    full_paths = list(data['id_to_path'].values())
    video_dict = {}
    for path in full_paths:
        p = Path(path)
        video_name = p.parent.name
        if video_name not in video_dict:
            video_dict[video_name] = []
        video_dict[video_name].append(p.stem)
    return video_dict