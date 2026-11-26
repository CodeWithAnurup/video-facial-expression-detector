"""Video trimming using bundled ffmpeg from imageio-ffmpeg."""
import subprocess
from pathlib import Path


def trim_video(input_path: str, output_path: str, start_s: float, end_s: float) -> str:
    """Trim video to [start_s, end_s] using bundled ffmpeg.

    Args:
        input_path: Path to the source video file.
        output_path: Path to write the trimmed output file.
        start_s: Start time in seconds (inclusive).
        end_s: End time in seconds (exclusive).

    Returns:
        output_path on success.

    Raises:
        RuntimeError: If ffmpeg exits with a non-zero return code.
    """
    import imageio_ffmpeg  # lazy import — not needed at module load time

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-ss", str(round(start_s, 3)),
        "-to", str(round(end_s, 3)),
        "-i", input_path,
        "-vf", "scale=-2:'min(720,ih)'",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "28",
        "-pix_fmt", "yuv420p",
        "-an",
        output_path,
    ]

    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
    except subprocess.CalledProcessError as _exc:
        raise RuntimeError(
            f"ffmpeg trimming failed (code {_exc.returncode}):\n"
            f"{(_exc.stderr or '')[-500:]}"
        ) from _exc
    return output_path
