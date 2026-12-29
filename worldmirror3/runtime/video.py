"""Uniform-FPS frame extraction from video files."""
import os
import json
import subprocess
import cv2
import numpy as np
from PIL import Image
from .config import MAX_VIDEO_SECONDS, MAX_VIEWS


def video_to_image_frames(input_video_path, save_directory=None, fps=2, *,
                          max_frames=MAX_VIEWS, max_seconds=MAX_VIDEO_SECONDS):
    """Extract frames from a video at a fixed frame rate and save them as JPEG.

    Supports regular video files, WebM and GIF, including incomplete files.

    Args:
        input_video_path: Path to the input video file.
        save_directory: Directory to save extracted frames.
        fps: Number of frames to extract per second.
        max_frames: Keep the first samples up to this limit.
        max_seconds: Ignore the tail at or after this timestamp.

    Returns:
        List of file paths to extracted frames.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be positive and finite')
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or not 1 <= max_frames <= MAX_VIEWS:
        raise ValueError(f'max_frames must be an integer within [1, {MAX_VIEWS}]')
    if not np.isfinite(max_seconds) or not 0 < max_seconds <= MAX_VIDEO_SECONDS:
        raise ValueError(f'max_seconds must be within (0, {MAX_VIDEO_SECONDS:g}]')
    extracted_frame_paths = []
    frame_indices = []
    source_fps = None

    if input_video_path.lower().endswith('.gif'):
        try:
            print(f"Processing GIF file using PIL: {input_video_path}")

            with Image.open(input_video_path) as gif_img:
                frame_duration_ms = gif_img.info.get('duration', 100)
                gif_frame_rate = 1000.0 / frame_duration_ms if frame_duration_ms > 0 else 10.0
                source_fps = gif_frame_rate

                print(
                    f"GIF properties: {gif_img.n_frames} frames, {gif_frame_rate:.2f} FPS, {frame_duration_ms}ms per frame")

                saved_count = 0
                elapsed_seconds = 0.0
                frame_times = []
                for current_frame_index in range(gif_img.n_frames):
                    if saved_count >= max_frames or elapsed_seconds >= max_seconds - 1e-8:
                        break
                    gif_img.seek(current_frame_index)
                    duration_ms = gif_img.info.get('duration', frame_duration_ms)
                    duration_seconds = max(float(duration_ms), 1.) / 1000.0
                    if elapsed_seconds + 1e-8 >= saved_count / fps:
                        rgb_frame = gif_img.convert('RGB')
                        frame_ndarray = np.array(rgb_frame)
                        frame_output_path = os.path.join(
                            save_directory, f"frame_{saved_count:06d}.jpg")
                        pil_image = Image.fromarray(frame_ndarray)
                        pil_image.save(frame_output_path, 'JPEG', quality=95)
                        extracted_frame_paths.append(frame_output_path)
                        frame_indices.append(current_frame_index)
                        frame_times.append(elapsed_seconds)
                        saved_count += 1
                    elapsed_seconds += duration_seconds

                if extracted_frame_paths:
                    print(
                        f"Successfully extracted {len(extracted_frame_paths)} frames from GIF using PIL")
                    _save_old_metadata(save_directory, frame_indices, source_fps,
                                       frame_times=frame_times, max_frames=max_frames,
                                       max_seconds=max_seconds)
                    return extracted_frame_paths

        except Exception as error:
            print(f"PIL GIF extraction error: {str(error)}, falling back to OpenCV")

    # FFmpeg decodes WebM more reliably than OpenCV; OpenCV remains the fallback.
    if input_video_path.lower().endswith('.webm'):
        try:
            print(f"Processing WebM file using FFmpeg: {input_video_path}")

            cap = cv2.VideoCapture(input_video_path)
            source_fps = cap.get(cv2.CAP_PROP_FPS) or fps
            if not np.isfinite(source_fps) or source_fps <= 0:
                source_fps = fps
            cap.release()

            output_frame_pattern = os.path.join(save_directory, "frame_%04d.jpg")

            ffmpeg_command = [
                "ffmpeg",
                "-i", input_video_path,
                "-t", str(max_seconds),
                "-vf", f"fps={fps}",
                "-frames:v", str(max_frames),
                "-q:v", "2",
                output_frame_pattern
            ]

            ffmpeg_process = subprocess.Popen(
                ffmpeg_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            ffmpeg_process.communicate()

            extracted_frame_paths = []
            for filename in sorted(os.listdir(save_directory)):
                if filename.startswith("frame_") and filename.endswith(".jpg"):
                    if len(extracted_frame_paths) >= max_frames:
                        break
                    full_frame_path = os.path.join(save_directory, filename)
                    extracted_frame_paths.append(full_frame_path)
                    # Estimate the source frame index from the 1-based output number.
                    try:
                        frame_num = int(filename.split("_")[1].split(".")[0])
                        frame_idx = int((frame_num - 1) * source_fps / fps)
                        frame_indices.append(frame_idx)
                    except (IndexError, ValueError):
                        frame_indices.append(len(frame_indices))

            if extracted_frame_paths:
                print(
                    f"Successfully extracted {len(extracted_frame_paths)} frames from WebM using FFmpeg")
                _save_old_metadata(save_directory, frame_indices, source_fps,
                                   max_frames=max_frames, max_seconds=max_seconds)
                return extracted_frame_paths

            print("FFmpeg extraction failed, falling back to OpenCV")
        except Exception as error:
            print(f"FFmpeg extraction error: {str(error)}, falling back to OpenCV")

    try:
        video_capture = cv2.VideoCapture(input_video_path)

        if input_video_path.lower().endswith('.webm'):
            video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'VP80'))

        source_fps = video_capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = fps
        extraction_interval = max(1., source_fps / fps)
        processed_frame_count = 0

        cv2.setLogLevel(0)

        source_frame_limit = int(np.ceil(max_seconds * source_fps - 1e-8))
        while processed_frame_count < source_frame_limit and len(extracted_frame_paths) < max_frames:
            read_success, current_frame = video_capture.read()
            if not read_success:
                break

            if processed_frame_count + 1e-8 >= len(extracted_frame_paths) * extraction_interval:
                try:
                    if current_frame is not None and current_frame.size > 0:
                        rgb_converted_frame = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
                        frame_output_path = os.path.join(
                            save_directory, f"frame_{len(extracted_frame_paths):06d}.jpg")
                        cv2.imwrite(frame_output_path, cv2.cvtColor(
                            rgb_converted_frame, cv2.COLOR_RGB2BGR))
                        extracted_frame_paths.append(frame_output_path)
                        frame_indices.append(processed_frame_count)
                except Exception as error:
                    print(f"Warning: Failed to process frame {processed_frame_count}: {str(error)}")

            processed_frame_count += 1

        video_capture.release()
        print(f"Extracted {len(extracted_frame_paths)} frames from video using OpenCV")

        if extracted_frame_paths:
            _save_old_metadata(save_directory, frame_indices, source_fps,
                               max_frames=max_frames, max_seconds=max_seconds)

    except Exception as error:
        print(f"Error extracting frames: {str(error)}")

    return extracted_frame_paths


def _save_old_metadata(save_directory, frame_indices, fps, *, frame_times=None,
                       max_frames=None, max_seconds=None):
    """Save frame metadata for uniform FPS-based sampling."""
    if not frame_indices or not fps:
        return

    try:
        meta = {
            "frame_indices": frame_indices,
            "frame_times": frame_times if frame_times is not None else [idx / fps for idx in frame_indices],
            "fps": fps,
            "algorithm": "uniform_fps_based"
        }
        if max_frames is not None:
            meta['max_frames'] = max_frames
        if max_seconds is not None:
            meta['max_seconds'] = max_seconds
            meta['tail_policy'] = 'truncate'
        metadata_path = os.path.join(save_directory, "frame_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(meta, f, indent=2)
    except Exception as e:
        print(f"Warning: Failed to save metadata: {e}")
