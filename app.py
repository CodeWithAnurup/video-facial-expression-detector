"""Video Facial Expression Detector - Streamlit Application (Phase 1).

A CPU-optimized computer vision application detecting faces, calculating
Happy / Not-Happy emotional proportions, and streaming live analysis.
Architected to integrate Phase 2 multi-emotion breakdowns without rewrites.
"""

import base64
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import pandas as pd
import streamlit as st

from core.analyzer import FrameResult, analyze_video
from core.emotion_model import EmotionModel
from core.face_detector import FaceDetector
from core.utils import ensure_models_downloaded, get_video_metadata, resize_frame
from core.video_trim import trim_video


# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Video Facial Expression Detector",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading AI models into memory...")
def load_models() -> Tuple[FaceDetector, EmotionModel]:
    """Download and initialize FaceDetector and EmotionModel once.

    Cached via @st.cache_resource so models persist across app reruns.
    """
    yunet_path, ferplus_path = ensure_models_downloaded("models")
    detector = FaceDetector(yunet_path, conf_threshold=0.7, min_face_size=40)
    emotion_model = EmotionModel(ferplus_path)
    return detector, emotion_model


def render_sidebar() -> Tuple[int, float, float, bool]:
    """Render sidebar controls and parameters.

    Returns:
        Tuple of (analysis_fps, ema_alpha, conf_threshold, weighted_by_area).
    """
    st.sidebar.title("⚙️ Detection Controls")
    st.sidebar.markdown(
        "Configure video sampling frequency and face/emotion smoothing parameters."
    )

    analysis_fps = st.sidebar.slider(
        "Analysis FPS",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        help="Number of frames analysed per second of video. 5 FPS is optimal for real-time CPU speed.",
    )

    ema_alpha = st.sidebar.slider(
        "EMA Smoothing (Alpha)",
        min_value=0.1,
        max_value=1.0,
        value=0.4,
        step=0.05,
        help="Exponential moving average factor. 1.0 = raw fluctuations, 0.4 = balanced, 0.1 = heavy smoothing.",
    )

    conf_threshold = st.sidebar.slider(
        "Face Confidence Threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.70,
        step=0.05,
        help="OpenCV YuNet minimum score to accept a detected human face.",
    )

    weighted_by_area = st.sidebar.checkbox(
        "Weight Happy % by face area",
        value=False,
        help="When multiple faces appear, weigh individual happiness probabilities by bounding box area.",
    )

    st.sidebar.markdown("---")
    with st.sidebar.expander("History", expanded=False):
        history = st.session_state.get("history", [])
        if not history:
            st.caption("No saved analyses yet.")
        else:
            if st.button("Clear all history", key="clear_all_history", use_container_width=True):
                st.session_state.history = []
                st.session_state.current = None
                st.rerun()

            for idx, item in enumerate(history):
                avg_str = f"{item['avg_happy']:.1f}%" if item.get("avg_happy") is not None else "N/A"
                st.markdown(f"**{item['name']}**  \n*{item['time']}* — Happy: `{avg_str}`")
                col_v, col_d = st.columns(2)
                with col_v:
                    if st.button("View", key=f"view_hist_{idx}", use_container_width=True):
                        st.session_state.current = item
                        st.rerun()
                with col_d:
                    if st.button("Delete", key=f"del_hist_{idx}", use_container_width=True):
                        deleted = st.session_state.history.pop(idx)
                        if st.session_state.current == deleted:
                            st.session_state.current = None
                        st.rerun()
                st.markdown("---")

    with st.sidebar.expander("ℹ️ About & Phase 2 Architecture", expanded=False):
        st.markdown(
            """
            **Video Facial Expression Detector** (Phase 1)
            - **Detection:** OpenCV YuNet ONNX (CPU)
            - **Emotion Model:** Pre-trained FER+ ONNX (8 classes)
            - **Smoothing:** Exponential Moving Average (EMA)
            - **Phase 2 Hook:** Full probability vectors for *neutral, surprise, sadness, anger, disgust, fear, contempt* are computed and stored in the export DataFrame.
            """
        )

    return analysis_fps, ema_alpha, conf_threshold, weighted_by_area


def render_current_result(current: dict) -> None:
    """Render the currently active analysis result on the main page."""
    df = current["df"]
    st.markdown("---")
    st.header(f"📊 Video Analysis Summary: {current['name']}")
    st.caption(f"Analysed on {current['time']}")

    face_moments = df[df["face_count"] > 0]
    total_moments = len(df)
    total_face_moments = len(face_moments)

    if total_face_moments > 0:
        avg_happy = face_moments["happy_pct_raw"].mean()
        max_faces = int(df["face_count"].max())
        happy_moments_count = len(face_moments[face_moments["happy_pct_raw"] >= 50.0])
        pct_time_happy = (happy_moments_count / total_face_moments) * 100.0
        face_detected_rate = (total_face_moments / total_moments) * 100.0

        sum_c1, sum_c2, sum_c3, sum_c4 = st.columns(4)
        sum_c1.metric("Average Happy %", f"{avg_happy:.1f}%")
        sum_c2.metric("Max Faces Seen", f"{max_faces}")
        sum_c3.metric("% of Time Happy", f"{pct_time_happy:.1f}%", help="Share of face moments where Happy >= 50%")
        sum_c4.metric("Face Visibility Rate", f"{face_detected_rate:.1f}%", help="Share of moments with >= 1 human face")
    else:
        st.warning("⚠️ No human faces were detected in this video.")

    st.subheader("📈 Emotional Trajectory (Smoothed Happy %)")
    chart_df = df.dropna(subset=["happy_pct_smooth"])
    if not chart_df.empty:
        st.line_chart(
            chart_df.set_index("timestamp_sec")[["happy_pct_smooth"]],
            y="happy_pct_smooth",
            color="#22c55e",
            height=350,
        )
    else:
        st.info("No face frames available to chart.")

    st.subheader("📥 Export Dataset")
    st.caption(
        "Export complete moment-by-moment results including timestamps, raw & smoothed percentages, "
        "and full per-emotion probability vectors for Phase 2 integration."
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    base_name = Path(current["name"]).stem
    st.download_button(
        label="⬇️ Download Analysis as CSV",
        data=csv_bytes,
        file_name=f"{base_name}_facial_expression_analysis.csv",
        mime="text/csv",
        type="primary",
        key=f"dl_csv_{current['name']}_{current['time']}",
    )

    with st.expander("👀 View Raw Output Table", expanded=False):
        st.dataframe(df, use_container_width=True)


@st.cache_data(show_spinner=False)
def extract_preview_frame(video_path: str, t_sec: float, fps: float, total_frames: int) -> Tuple[Optional[str], Optional[str]]:
    """Extract a single frame at t_sec as a base64 data URI, cached by (video_path, round(t_sec, 1))."""
    import base64
    import subprocess
    import cv2

    if not os.path.exists(video_path):
        return None, "Video file not found on disk."

    fps_val = fps if (fps and fps > 0) else 25.0
    total = max(1, int(total_frames))
    frame_idx = max(0, min(int(t_sec * fps_val), total - 1))

    # 1. Try OpenCV seeking by frame number
    try:
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        cap.release()
        if ret and frame is not None and getattr(frame, "size", 0) > 0:
            disp, _ = resize_frame(frame, max_side=720)
            ok, buf = cv2.imencode(".jpg", disp)
            if ok and buf is not None and len(buf) > 0:
                b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
                return f"data:image/jpeg;base64,{b64}", None
    except Exception:
        pass

    # 2. Fall back to ffmpeg pipe
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-ss", str(round(t_sec, 3)),
            "-i", video_path,
            "-frames:v", "1",
            "-vf", "scale=-2:'min(720,ih)'",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-"
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        if proc.returncode == 0 and len(proc.stdout) > 0:
            b64 = base64.b64encode(proc.stdout).decode("utf-8")
            return f"data:image/jpeg;base64,{b64}", None
        err = proc.stderr.decode("utf-8", errors="ignore")[-200:]
    except Exception as exc:
        err = str(exc)

    return None, f"Seek failed ({err if 'err' in locals() else 'unknown error'})"


def main() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("current", None)
    st.session_state.setdefault("last_file_id", None)
    st.session_state.setdefault("original_path", None)
    st.session_state.setdefault("trimmed_path", None)
    st.session_state.setdefault("trimmed_size_mb", None)
    st.session_state.setdefault("analysis_source", None)
    st.session_state.setdefault("trim_applied", False)
    st.session_state.setdefault("applied_trim_range", None)

    st.title("🎥 Video Facial Expression Detector")
    st.caption(
        "Upload any video to analyse face count and real-time Happy % vs. Not-Happy % emotional distribution."
    )

    # Load models
    try:
        detector, emotion_model = load_models()
    except Exception as exc:
        st.error(
            f"❌ **Model Initialization Error:** Could not download or load required ONNX models.\n\n"
            f"Details: `{exc}`\n\n"
            "Please check internet access or ensure models exist in the `./models/` directory."
        )
        st.stop()

    # Sidebar inputs
    analysis_fps, ema_alpha, conf_threshold, weighted_by_area = render_sidebar()
    detector.set_conf_threshold(conf_threshold)

    # Custom styling for compact upload area, easier delete button, and responsive video display
    st.markdown(
        """
        <style>
        [data-testid="stImage"] img { max-height: 65vh; width: auto; max-width: 100%; object-fit: contain; display: block; margin: 0 auto; }
        .block-container { padding-top: 2rem; }
        [data-testid="stFileUploaderDropzone"] { min-height: 70px; padding: 0.6rem 1rem; }
        [data-testid="stFileUploaderDropzone"] svg { display: none; }
        [data-testid="stFileUploaderDeleteBtn"] button { transform: scale(1.4); margin: 6px; }
        [data-testid="stFileUploaderFile"] { padding: 0.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    SOFT_LIMIT_MB = 200

    # Video uploader
    st.subheader("📁 Step 1: Upload video")
    uploaded_file = st.file_uploader(
        "Upload a video file",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        help="Supported formats: MP4, MOV, AVI, MKV, WEBM",
        key="video_uploader",
    )

    if uploaded_file is not None:
        file_id = getattr(uploaded_file, "file_id", uploaded_file.name)
        if file_id != st.session_state.get("last_file_id"):
            # New file uploaded: reset trim and analysis state
            st.session_state["last_file_id"] = file_id
            st.session_state["file_name"] = uploaded_file.name
            st.session_state["current"] = None
            st.session_state["trim_applied"] = False
            st.session_state["applied_trim_range"] = None
            st.session_state["trimmed_size_mb"] = None
            st.session_state.pop("trim_range", None)
            st.session_state.pop("preview_t", None)

            # Clean up old temporary files
            old_orig = st.session_state.get("original_path")
            if old_orig and os.path.exists(old_orig):
                try:
                    os.remove(old_orig)
                except OSError:
                    pass
            old_trimmed = st.session_state.get("trimmed_path")
            if old_trimmed and os.path.exists(old_trimmed):
                try:
                    os.remove(old_trimmed)
                except OSError:
                    pass
            st.session_state["trimmed_path"] = None

            # Save uploaded file to disk ONCE
            suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
            _uf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            _uf.write(uploaded_file.getvalue())
            _uf.close()
            st.session_state["original_path"] = _uf.name
            st.session_state["analysis_source"] = _uf.name

    # If no video exists in session state, prompt user to upload
    orig_path = st.session_state.get("original_path")
    if not orig_path or not os.path.exists(orig_path):
        st.info("👆 Please upload a video file above to begin expression analysis.")
        if st.session_state.get("current") is not None:
            render_current_result(st.session_state["current"])
        return

    # Video size in MB
    orig_size_bytes = uploaded_file.size if uploaded_file is not None else os.path.getsize(orig_path)
    orig_size_mb = orig_size_bytes / (1024 * 1024)

    try:
        # Inspect video metadata
        try:
            meta = get_video_metadata(orig_path)
        except Exception as exc:
            st.error(
                f"❌ **Corrupted or Unsupported Video:** Failed to read video stream.\n\n"
                f"Error details: `{exc}`"
            )
            return

        duration_sec = meta["duration_sec"]
        total_frames = meta["total_frames"]
        fps = meta["fps"]
        width = meta["width"]
        height = meta["height"]

        # Alert for very long videos (> 10 minutes)
        if duration_sec > 600.0:
            st.warning(
                f"⚠️ **Long Video Notice:** The uploaded video is {duration_sec / 60.0:.1f} minutes long "
                f"({int(duration_sec)}s, {total_frames} frames). Processing on CPU may take several minutes. "
                "Consider setting a lower Analysis FPS in the sidebar if you desire faster throughput."
            )

        # Video metadata summary pills
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        col_m1.metric("Duration", f"{duration_sec:.1f}s")
        col_m2.metric("Size", f"{orig_size_mb:.0f} MB")
        col_m3.metric("Resolution", f"{width} × {height}")
        col_m4.metric("Video FPS", f"{fps:.1f}")
        est_moments = max(1, int(round(duration_sec * analysis_fps)))
        col_m5.metric("Est. Analysed Moments", f"~{est_moments}")

        # --- Step 2: Trim video (optional) ---
        st.subheader("✂️ Step 2: Trim video (optional)")
        st.caption("Skip trim: if untouched, the full video is used.")
        with st.container():
            if "trim_range" not in st.session_state or st.session_state["trim_range"] is None:
                st.session_state["trim_range"] = (0.0, float(duration_sec))

            trim_range = st.slider(
                "Select time range (seconds)",
                min_value=0.0,
                max_value=float(duration_sec),
                step=0.1,
                key="trim_range",
            )
            trim_start, trim_end = trim_range
            selected_len = trim_end - trim_start
            st.caption(f"Selected: **{selected_len:.1f}s** of {duration_sec:.1f}s")

            # Preview slider within selected range
            if selected_len >= 0.1:
                if "preview_t" not in st.session_state or st.session_state["preview_t"] is None:
                    st.session_state["preview_t"] = float(trim_start)
                elif st.session_state["preview_t"] < trim_start or st.session_state["preview_t"] > trim_end:
                    st.session_state["preview_t"] = float(trim_start)

                preview_t = st.slider(
                    "Preview time",
                    min_value=float(trim_start),
                    max_value=float(trim_end),
                    step=0.1,
                    key="preview_t",
                )
                # Ensure original_path exists on disk; re-save from uploaded_file if purged
                if not os.path.exists(orig_path) and uploaded_file is not None:
                    try:
                        with open(orig_path, "wb") as _rf:
                            _rf.write(uploaded_file.getvalue())
                    except OSError:
                        pass

                data_url, err_reason = extract_preview_frame(
                    orig_path,
                    round(preview_t, 1),
                    fps,
                    total_frames,
                )
                if data_url is not None:
                    st.image(data_url, caption=f"Preview at {preview_t:.1f}s")
                else:
                    st.warning(f"Preview unavailable: {err_reason}")

            trim_disabled = (trim_start >= trim_end) or (selected_len < 1.0)
            if trim_disabled:
                st.warning("⚠️ Selected length must be at least 1.0 second (start < end).")

            # Check if trim range changed after it was applied
            if st.session_state.get("trim_applied"):
                applied = st.session_state.get("applied_trim_range")
                if applied is not None and (trim_start, trim_end) != applied:
                    st.session_state["trim_applied"] = False
                    st.session_state["analysis_source"] = orig_path
                    st.session_state["trimmed_size_mb"] = None
                    st.info("Range changed, click Apply trim again")
                elif applied is not None:
                    trimmed_mb = st.session_state.get("trimmed_size_mb") or orig_size_mb
                    st.success(f"Trimmed: {applied[0]:.1f}s-{applied[1]:.1f}s, {trimmed_mb:.0f} MB")

            is_full_range = (trim_start <= 0.0 and trim_end >= duration_sec - 0.05)

            btn_col1, btn_col2, btn_col3 = st.columns(3)

            with btn_col1:
                apply_trim = st.button(
                    "✂️ Apply trim",
                    disabled=trim_disabled,
                    use_container_width=True,
                    key="btn_apply_trim",
                )
            with btn_col2:
                save_trim = st.button(
                    "💾 Save trimmed video",
                    disabled=trim_disabled,
                    use_container_width=True,
                    key="btn_save_trim",
                )
            with btn_col3:
                reset_trim = st.button(
                    "🔄 Reset trim",
                    use_container_width=True,
                    key="btn_reset_trim",
                )

            if reset_trim:
                st.session_state["trim_applied"] = False
                st.session_state["applied_trim_range"] = None
                st.session_state["trimmed_size_mb"] = None
                old_trimmed = st.session_state.get("trimmed_path")
                if old_trimmed and os.path.exists(old_trimmed):
                    try:
                        os.remove(old_trimmed)
                    except OSError:
                        pass
                st.session_state["trimmed_path"] = None
                st.session_state["analysis_source"] = orig_path
                st.session_state["trim_range"] = (0.0, float(duration_sec))
                st.session_state["preview_t"] = 0.0
                st.rerun()

            if apply_trim and not trim_disabled:
                if is_full_range:
                    st.session_state["trimmed_path"] = None
                    st.session_state["trimmed_size_mb"] = orig_size_mb
                    st.session_state["analysis_source"] = orig_path
                    st.session_state["trim_applied"] = True
                    st.session_state["applied_trim_range"] = (0.0, float(duration_sec))
                    st.rerun()
                else:
                    file_name = st.session_state.get("file_name", "video.mp4")
                    trimmed_suffix = Path(file_name).suffix.lower() or ".mp4"
                    Path("trimmed").mkdir(exist_ok=True)
                    _ts_trim = datetime.now().strftime("%Y%m%d_%H%M%S%f")
                    _trimmed_out = str(Path("trimmed") / f"_apply_{_ts_trim}{trimmed_suffix}")
                    with st.spinner("Trimming video..."):
                        try:
                            trim_video(orig_path, _trimmed_out, trim_start, trim_end)
                            # validate output
                            import cv2 as _cv2v
                            _ok = (
                                os.path.exists(_trimmed_out)
                                and os.path.getsize(_trimmed_out) > 0
                                and _cv2v.VideoCapture(_trimmed_out).isOpened()
                            )
                            if not _ok:
                                st.error("❌ Trim produced an invalid file. Using original video.")
                                st.session_state["trimmed_path"] = None
                                st.session_state["trimmed_size_mb"] = None
                                st.session_state["analysis_source"] = orig_path
                                st.session_state["trim_applied"] = False
                                st.session_state["applied_trim_range"] = None
                            else:
                                _old = st.session_state.get("trimmed_path")
                                if _old and _old != _trimmed_out and os.path.exists(_old):
                                    try:
                                        os.remove(_old)
                                    except OSError:
                                        pass
                                _trim_size_mb = os.path.getsize(_trimmed_out) / (1024 * 1024)
                                st.session_state["trimmed_path"] = _trimmed_out
                                st.session_state["trimmed_size_mb"] = _trim_size_mb
                                st.session_state["analysis_source"] = _trimmed_out
                                st.session_state["trim_applied"] = True
                                st.session_state["applied_trim_range"] = (trim_start, trim_end)
                                st.rerun()
                        except Exception as _trim_exc:
                            st.error(f"❌ Trim failed: {_trim_exc}")
                            st.session_state["trimmed_path"] = None
                            st.session_state["trimmed_size_mb"] = None
                            st.session_state["analysis_source"] = orig_path
                            st.session_state["trim_applied"] = False
                            st.session_state["applied_trim_range"] = None

            if save_trim and not trim_disabled:
                file_name = st.session_state.get("file_name", "video.mp4")
                trimmed_suffix = Path(file_name).suffix.lower() or ".mp4"
                _tf2 = tempfile.NamedTemporaryFile(delete=False, suffix=trimmed_suffix)
                _save_out = _tf2.name
                _tf2.close()
                with st.spinner("Trimming for download..."):
                    try:
                        trim_video(orig_path, _save_out, trim_start, trim_end)
                        with open(_save_out, "rb") as _fh:
                            _trim_bytes = _fh.read()
                        _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        _dl_name = f"{Path(file_name).stem}_trimmed_{_ts}.mp4"
                        st.download_button(
                            label="⬇️ Download trimmed video",
                            data=_trim_bytes,
                            file_name=_dl_name,
                            mime="video/mp4",
                            key=f"dl_trim_{_ts}",
                        )
                        Path("trimmed").mkdir(exist_ok=True)
                        _local_copy = str(Path("trimmed") / _dl_name)
                        Path(_save_out).replace(_local_copy)
                        st.caption(f"Saved locally: `{_local_copy}`")
                    except Exception as _save_exc:
                        st.error(f"❌ Trim/save failed: {_save_exc}")

        # Set analysis_source to original if no trim applied yet
        if not st.session_state.get("analysis_source"):
            st.session_state["analysis_source"] = orig_path

        # --- Step 3: Analyse ---
        st.subheader("🚀 Step 3: Analyse")

        # Compute current_size_mb = trimmed_size_mb if a trim was applied, else the original size
        if st.session_state.get("trim_applied") and st.session_state.get("trimmed_size_mb") is not None:
            current_size_mb = st.session_state["trimmed_size_mb"]
        else:
            current_size_mb = orig_size_mb

        if st.session_state.get("trim_applied") and st.session_state.get("applied_trim_range"):
            t_s, t_e = st.session_state["applied_trim_range"]
            st.caption(f"Source: trimmed {t_s:.1f}s-{t_e:.1f}s ({current_size_mb:.0f} MB)")
        else:
            st.caption(f"Source: full video ({duration_sec:.1f}s, {current_size_mb:.0f} MB)")

        is_over_limit = current_size_mb > SOFT_LIMIT_MB
        if is_over_limit:
            st.warning(
                f"The video to analyse is {current_size_mb:.0f} MB. Files over 200 MB may be slow or crash on low-memory machines. Trim it shorter, or proceed anyway."
            )

        btn_label = "Proceed anyway" if is_over_limit else "Proceed to analysis"
        start_button = st.button(
            btn_label,
            type="primary",
            use_container_width=True,
            disabled=trim_disabled,
        )

        if not start_button and st.session_state.get("current") is None:
            st.info("Click **Proceed to analysis** above to process the video.")
            return

        if start_button:
            # Layout placeholders for real-time live streaming
            status_container = st.empty()
            progress_bar = st.progress(0.0)

            col_video, col_stats = st.columns([1, 1.3])

            with col_video:
                st.subheader("Live Annotated Feed")
                video_placeholder = st.empty()

            with col_stats:
                st.subheader("Current Moment")
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                m_faces = metric_col1.empty()
                m_happy = metric_col2.empty()
                m_not_happy = metric_col3.empty()
                m_caption = st.empty()

                st.subheader("Live Happy % Over Time")
                chart_placeholder = st.empty()

            records = []
            chart_data = []
            start_time = time.time()
            frame_counter = 0

            status_container.info("⏳ Processing video frames...")

            # Run generator
            # --- Pre-analysis path validation ---
            def _validate_path(p):
                import cv2 as _cv2chk
                if not p or not os.path.exists(p) or os.path.getsize(p) == 0:
                    return False
                _cap = _cv2chk.VideoCapture(p)
                _opened = _cap.isOpened()
                if _opened:
                    _ok = _cap.get(_cv2chk.CAP_PROP_FRAME_COUNT) > 0
                    _cap.release()
                    return _ok
                _cap.release()
                return False

            _src = st.session_state.get("analysis_source") or orig_path
            print(f"[DEBUG] analysis_source={_src!r}  exists={os.path.exists(_src) if _src else False}")
            if not _validate_path(_src):
                print(f"[DEBUG] analysis_source invalid, falling back to original_path")
                _src = orig_path
                if not _validate_path(_src):
                    print("[DEBUG] original_path also invalid")
                    st.error("❌ Video file is missing or invalid. Please re-upload.")
                    return
                st.session_state["analysis_source"] = _src

            for result in analyze_video(
                video_path=_src,
                face_detector=detector,
                emotion_model=emotion_model,
                analysis_fps=analysis_fps,
                ema_alpha=ema_alpha,
                weighted_by_area=weighted_by_area,
            ):
                frame_counter += 1

                # Downscale for display only (longest side <= 720 px)
                display_frame, _ = resize_frame(result.annotated_frame_rgb, max_side=720)

                # Update live video preview via base64 data URI (bypasses Streamlit Cloud /media/ reverse-proxy 404)
                ok_live, buf_live = cv2.imencode(".jpg", cv2.cvtColor(display_frame, cv2.COLOR_RGB2BGR))
                if ok_live and buf_live is not None:
                    live_b64 = base64.b64encode(buf_live.tobytes()).decode("utf-8")
                    video_placeholder.image(
                        f"data:image/jpeg;base64,{live_b64}",
                        caption=f"Timestamp: {result.timestamp_sec:.2f}s | Frame {result.frame_idx}",
                    )
                else:
                    video_placeholder.image(
                        display_frame,
                        channels="RGB",
                        caption=f"Timestamp: {result.timestamp_sec:.2f}s | Frame {result.frame_idx}",
                    )

                # Update live metrics
                if result.face_count > 0 and result.happy_pct_smooth is not None:
                    m_faces.metric("Faces Now", f"{result.face_count}")
                    m_happy.metric("Happy %", f"{result.happy_pct_smooth:.1f}%")
                    not_happy_val = 100.0 - result.happy_pct_smooth
                    m_not_happy.metric("Not-Happy %", f"{not_happy_val:.1f}%")
                    m_caption.empty()
                else:
                    m_faces.metric("Faces Now", "0")
                    m_happy.metric("Happy %", "N/A")
                    m_not_happy.metric("Not-Happy %", "N/A")
                    m_caption.caption("No face detected")

                # Accumulate dataset row
                row = {
                    "timestamp_sec": round(result.timestamp_sec, 3),
                    "frame_idx": result.frame_idx,
                    "face_count": result.face_count,
                    "happy_pct_raw": (
                        round(result.happy_pct_raw, 2)
                        if result.happy_pct_raw is not None
                        else None
                    ),
                    "happy_pct_smooth": (
                        round(result.happy_pct_smooth, 2)
                        if result.happy_pct_smooth is not None
                        else None
                    ),
                    "not_happy_pct": (
                        round(result.not_happy_pct, 2)
                        if result.not_happy_pct is not None
                        else None
                    ),
                }

                # Phase 2 readiness: full emotion probabilities
                for emotion in emotion_model.EMOTIONS:
                    row[f"prob_{emotion}"] = round(
                        result.emotion_probs_avg.get(emotion, 0.0), 4
                    )

                records.append(row)

                # Collect chart points
                chart_data.append(
                    {
                        "Time (s)": round(result.timestamp_sec, 2),
                        "Happy % (Smoothed)": (
                            result.happy_pct_smooth
                            if result.happy_pct_smooth is not None
                            else None
                        ),
                    }
                )

                # Update progress
                progress_bar.progress(result.progress)

                # Periodically refresh chart (every 2 frames to keep UI responsive)
                if frame_counter % 2 == 0 and len(chart_data) > 0:
                    df_chart = pd.DataFrame(chart_data).dropna(subset=["Happy % (Smoothed)"])
                    if not df_chart.empty:
                        chart_placeholder.line_chart(
                            df_chart.set_index("Time (s)"),
                            y="Happy % (Smoothed)",
                            color="#22c55e",
                            height=250,
                        )

            progress_bar.progress(1.0)
            elapsed = time.time() - start_time
            status_container.success(
                f"✅ **Analysis Complete!** Processed {frame_counter} moments in {elapsed:.1f} seconds "
                f"({frame_counter / max(0.1, elapsed):.1f} analysis fps)."
            )

            # Store completed DataFrame and register in history
            df_final = pd.DataFrame(records)
            face_moments = df_final[df_final["face_count"] > 0]
            avg_happy = float(face_moments["happy_pct_raw"].mean()) if not face_moments.empty else None
            max_faces = int(df_final["face_count"].max()) if not df_final.empty else 0

            file_name = st.session_state.get("file_name", "video.mp4")
            if st.session_state.get("trim_applied") and st.session_state.get("applied_trim_range"):
                t_s, t_e = st.session_state["applied_trim_range"]
                hist_name = f"{file_name} (trimmed {t_s:.1f}s-{t_e:.1f}s)"
            else:
                hist_name = file_name

            current_dict = {
                "name": hist_name,
                "time": datetime.now().strftime("%d %b %Y, %H:%M"),
                "avg_happy": avg_happy,
                "max_faces": max_faces,
                "df": df_final,
            }
            st.session_state.history.insert(0, current_dict)
            st.session_state.history = st.session_state.history[:10]
            st.session_state.current = current_dict

        # --- Post-Processing Summary & Visualizations ---
        if st.session_state.current is not None:
            render_current_result(st.session_state.current)

    finally:
        # Do NOT delete original_path or trimmed_path here.
        # They must survive across Streamlit reruns so analysis_source stays valid.
        # Deletion happens only when a NEW video is uploaded (file_id changes).
        pass


if __name__ == "__main__":
    main()
