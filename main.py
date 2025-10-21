import time
import torch
from pathlib import Path
import pickle
from worker import transcribe_worker
import multiprocessing as mp
from tqdm import tqdm
import argparse
import json

def parse_args():
    parser = argparse.ArgumentParser(description="Lucifer Whisper Transcript Distributed Batch Processing")
    parser.add_argument(
        "--folder_paths",
        type=list(str),
        default=[],
        help="Danh sách các thư mục gốc chứa tệp video để xử lý.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/kaggle/working/lucifer-transcript-whisper-batch-1-2",
        help="Thư mục đầu ra để lưu trữ kết quả."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="turbo",
        help="Tên mô hình Whisper sử dụng để phiên âm."
    )
    parser.add_argument(
        "--language",
        type=str,
        default="vi",
        help="Ngôn ngữ của tệp âm thanh."
    )
    parser.add_argument(
        "--video_dict_frame_list",
        type=dict,
        default={},
        help="Từ điển ánh xạ tên video đến danh sách các frame."
    )
    parser.add_argument(
        "--metadata",
        type=dict,
        default={},
        help="Từ điển chứa siêu dữ liệu của video."
    )
    return parser.parse_args()

def main():
    args = parse_args()
    MODEL_NAME = args.model_name
    LANGUAGE = args.language
    OUTPUT_DIR = Path(args.output_dir)
    ROOT_DIRS = [Path(p) for p in args.folder_paths]
    video_dict = args.video_dict_frame_list
    metadata = args.metadata
    NUM_GPUS = torch.cuda.device_count()
    mp4_file_paths = []
    for dir in ROOT_DIRS:
        mp4_file_paths.extend(list(dir.rglob("*.mp4")))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if NUM_GPUS < 2:
        print(f"LỖI: Bạn cần ít nhất 2 GPU. Chỉ tìm thấy {NUM_GPUS} GPU.")
        print("Trên Kaggle, hãy chọn 'Accelerator: GPU T4 x2'")
        return

    print(f"Tìm thấy {NUM_GPUS} GPU. Bắt đầu hệ thống phân tán...")
    
    # Đặt phương thức khởi tạo tiến trình là 'spawn'
    # Rất quan trọng khi làm việc với CUDA
    mp.set_start_method("spawn", force=True)

    # 1. TẠO HÀNG ĐỢI
    task_queue = mp.JoinableQueue()
    results_queue = mp.Queue()
    processes = []

    # 2. TÌM TỆP VÀ ĐƯA VÀO HÀNG ĐỢI (PRODUCER)
    video_paths = mp4_file_paths.copy()
    num_files = len(video_paths)
    print(f"Tìm thấy {num_files} tệp video để xử lý.")
    
    if not video_paths:
        print(f"Không tìm thấy file audio trong thư mục {ROOT_DIRS}. Dừng lại.")
        return

    for video_path in video_paths:
        task_queue.put(video_path)

    # 3. THÊM TÍN HIỆU DỪNG VÀO HÀNG ĐỢI
    # Cần 1 tín hiệu "None" cho mỗi worker
    for _ in range(NUM_GPUS):
        task_queue.put(None)

    # 4. KHỞI TẠO VÀ CHẠY CÁC WORKER
    for gpu_id in range(NUM_GPUS):
        # Tạo tiến trình, gán worker và GPU ID
        p = mp.Process(target=transcribe_worker, args=(task_queue, results_queue, MODEL_NAME, gpu_id, OUTPUT_DIR, LANGUAGE, video_dict, metadata))
        p.start()
        processes.append(p)

    start_time = time.time()
    print("--- Tất cả worker đã khởi động. Đang chờ xử lý... ---")

    for _ in tqdm(range(num_files), desc="Đang xử lý video", unit="file"):
        results_queue.get()

    # 5. CHỜ HÀNG ĐỢI HOÀN TẤT
    # Main process sẽ bị khóa ở đây cho đến khi tất cả `task_done()` được gọi
    task_queue.join()

    # 6. CHỜ CÁC TIẾN TRÌNH KẾT THÚC
    for p in processes:
        p.join()
        
    end_time = time.time()
    print("--- TẤT CẢ TÁC VỤ ĐÃ HOÀN TẤT ---")
    print(f"Tổng thời gian xử lý {len(video_paths)} tệp: {end_time - start_time:.2f} giây")