import torch
import whisper
import ffmpeg
import numpy as np
import json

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

def save_dict(video_path, output_whisper, output_dir, video_dict=None, metadata=None):
    video_name = video_path.stem
    fps = metadata[video_name]['fps'] if metadata is not None else 30
    texts = output_whisper['text']
    segments = output_whisper.get('segments', [])
    frame_dict = {}
    for seg in segments:
        start_time = seg["start"]
        end_time = seg["end"]
        text = seg["text"].strip()
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)
        if video_dict is None:
            first_valid = start_frame + (-start_frame % 7)
            valid_frames = list(range(first_valid, end_frame, 7))
        else:
            valid_frames = [
                f for f in video_dict[video_name]
                if start_frame <= int(f) <= end_frame
            ]
        for f in valid_frames:
            frame_dict[f] = text
    with open(output_dir / f"{video_name}.json", "w", encoding="utf-8") as f:
        json.dump(frame_dict, f, ensure_ascii=False, indent=4)
    return texts

def transcribe_worker(task_queue, results_queue, model_name, gpu_id, output_dir, language='vi', video_dict=None, metadata=None):
    try:
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"
        print(f"[Worker {gpu_id}]: Đã ghim vào {device}. Đang tải model...")
        model = whisper.load_model(model_name, device=device)
        print(f"[Worker {gpu_id}]: Tải model thành công.")

        while True:
            video_path = task_queue.get()
            if video_path is None:
                print(f"[Worker {gpu_id}]: Nhận tín hiệu dừng. Kết thúc.")
                task_queue.task_done() # Báo xong tác vụ "None"
                break
            try:
                audio = convert_video2audio(video_path)
                result = model.transcribe(audio, language=language, fp16=True)
                text = save_dict(video_path, result, output_dir, video_dict, metadata)
            except Exception as e:
                print(f"[Worker {gpu_id}]: LỖI khi xử lý {video_path}: {e}")
            finally:
                results_queue.put(text) 
                task_queue.task_done()
    except Exception as e:
        print(f"[Worker {gpu_id}]: GẶP LỖI NGHIÊM TRỌNG: {e}")
        if 'video_path' in locals() and video_path is not None:
            results_queue.put(f"ERROR: {video_path}")
            task_queue.task_done()