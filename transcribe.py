import whisper
import ffmpeg
import numpy as np
from argparse import ArgumentParser
from pathlib import Path
import torch
import json
from tqdm import tqdm
import multiprocessing as mp
import time

LANGUAGE = "vi"  # Ngôn ngữ mặc định là tiếng Việt
MODEL_NAME = "turbo"  # Tên model Whisper mặc định



def convert_video2audio(video_path: str) -> np.ndarray:
    """
    Trích xuất audio (16kHz, mono, float32) từ video mp4 mà không tạo file trung gian.
    Trả về numpy array float32 sẵn sàng cho Whisper.
    """
    try:
        out, _ = (
            ffmpeg
            .input(video_path)
            .output(
                "pipe:", 
                format="f32le",        # float32 little-endian
                acodec="pcm_f32le",    # mã hóa PCM float
                ac=1,                  # mono
                ar="16000"             # sample rate 16kHz
            )
            .run(capture_stdout=True, capture_stderr=False, quiet=True)
        )
    except ffmpeg.Error as e:
        raise RuntimeError(f"❌ Lỗi ffmpeg khi xử lý {video_path}: {e.stderr.decode()}") from e

    # Đọc luồng audio thô thành mảng float32
    audio = np.frombuffer(out, np.float32).copy()
    return audio

def transcribe_video_to_frames(video_path: str, model, output_dir, video_dict=None, device=torch.device('cuda')):
    """
    Nhận video_path
    chạy Whisper, rồi ánh xạ transcript sang frame index (chia hết cho 7).
    
    Parameters:
        video_path: đường dẫn đến video
        model: whisper model (đã load sẵn)
        device: GPU hoặc CPU để chạy whisper   
        
    Returns:
        dict[int, str]: {frame_index: transcript_text}
    """
    
    video_name = Path(video_path).stem
    fps = metadata[video_name]['fps']
    audio = convert_video2audio(video_path)
    audio_tensor = torch.tensor(audio, device=device)
    result = model.transcribe(audio_tensor, language=LANGUAGE, verbose=False)
    text = result['text']
    segments = result.get("segments", [])

    frame_dict = {}

    for seg in segments:
        start_time = seg["start"]
        end_time = seg["end"]
        text = seg["text"].strip()

        # Chuyển thời gian sang frame index
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        # Chọn những frame chia hết cho 7 trong đoạn đó
        if video_dict:
            valid_frames = [
                f for f in video_dict[video_name]
                if start_frame <= int(f) <= end_frame
            ]
        else:
            valid_frames = [
                f for f in range(start_frame, end_frame + 1)
                if f % 7 == 0
            ]
        for f in valid_frames:
            frame_dict[f] = text
    with open(Path(output_dir) / f"{video_name}.json", "w", encoding="utf-8") as f:
        json.dump(frame_dict, f, ensure_ascii=False, indent=4)
    return text

def gpu_worker(device, task_queue, result_queue, output_dir):
    print(f"🚀 GPU worker started on {device}")
    model = whisper.load_model(MODEL_NAME, device=device)

    while True:
        try:
            video_path = task_queue.get(timeout=5)
        except Exception:
            print(f"[{device}] 💤 Queue empty, exiting.")
            break

        if video_path is None:
            break 
        try:
            text = transcribe_video_to_frames(video_path, model, output_dir, device)
            result_queue.put((video_path, text))
        except Exception as e:
            result_queue.put((video_path, f"[ERROR] {e}"))

    print(f"[{device}] 🏁 Worker stopped.")

def run_distributed(videos, devices, output_dir):
    manager = mp.Manager()
    task_queue = manager.Queue()
    result_queue = manager.Queue()

    # Đưa tất cả video vào queue
    for v in videos:
        task_queue.put(v)

    # Khởi tạo mỗi GPU là 1 process worker
    workers = []
    for dev in devices:
        p = mp.Process(target=gpu_worker, args=(dev, task_queue, result_queue, output_dir))
        p.start()
        workers.append(p)

    with tqdm(total=len(videos), desc="Transcribing videos", ncols=90) as pbar:
        completed = 0
        while completed < len(videos):
            video_path, text = result_queue.get()
            pbar.update(1)
            completed += 1
            if text.startswith("[ERROR]"):
                pbar.write(f"❌ {video_path}: {text}")
            else:
                pbar.write(f"✅ {video_path} done ({len(text)} chars)")

    # Đợi tất cả process xong
    for p in workers:
        p.join()  

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--video_paths", type=list, required=True, help="Đường dẫn thư mục chứa video mp4.")
    parser.add_argument("--output_dir", type=str, required=True, help="Đường dẫn thư mục lưu kết quả transcript.")
    parser.add_argument("--metadata_json", type=str, required=True, help="Đường dẫn file metadata json.")
    parser.add_argument("--devices", type=list, default="cuda:0", help="Danh sách thiết bị, ví dụ: 'cuda:0,cuda:1' hoặc 'cpu'.")
    args = parser.parse_args()  


    metadata_path = Path(args.metadata_json)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    video_paths = args.video_paths
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    devices = args.devices
    start = time.time()
    run_distributed(video_paths, devices, output_dir)
    print(f"\n⏱️ All done in {time.time() - start:.1f}s")


