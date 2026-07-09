import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Video ML Explorer", page_icon="🎥", layout="wide")

st.title("🎥 Video ML Explorer")
st.write(
    "Upload a video and explore it frame-by-frame with classic computer-vision "
    "techniques: face detection, edge detection, and motion / scene-change analysis."
)


@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def sample_frame_indices(total_frames, num_samples):
    if total_frames <= 0:
        return []
    num_samples = min(num_samples, total_frames)
    return sorted(set(np.linspace(0, total_frames - 1, num_samples).astype(int).tolist()))


def analyze_face(frame_bgr, cascade):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    annotated = frame_bgr.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return annotated, len(faces)


def analyze_edges(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    annotated = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    edge_density = float(np.mean(edges > 0))
    return annotated, edge_density


def motion_score(prev_gray, gray):
    if prev_gray is None:
        return 0.0
    diff = cv2.absdiff(prev_gray, gray)
    return float(np.mean(diff))


with st.sidebar:
    st.header("Settings")
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    analysis_mode = st.selectbox(
        "Analysis mode",
        ["Face detection", "Edge detection", "Motion / scene change"],
    )
    num_samples = st.slider("Frames to sample", min_value=4, max_value=40, value=12)

if uploaded_file is None:
    st.info("Upload a video from the sidebar to get started.")
else:
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        video_path = tmp.name

    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps else 0

        meta_cols = st.columns(4)
        meta_cols[0].metric("Duration", f"{duration:.1f}s")
        meta_cols[1].metric("Resolution", f"{width}x{height}")
        meta_cols[2].metric("FPS", f"{fps:.1f}")
        meta_cols[3].metric("Total frames", f"{total_frames}")

        indices = sample_frame_indices(total_frames, num_samples)

        if not indices:
            st.error("Could not read any frames from this video.")
        else:
            cascade = load_face_cascade()
            rows = []
            frames_data = []
            prev_gray = None
            metric_name = "Faces detected" if analysis_mode == "Face detection" else (
                "Edge density" if analysis_mode == "Edge detection" else "Motion score"
            )

            progress = st.progress(0.0, text="Analyzing frames...")
            for i, idx in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if analysis_mode == "Face detection":
                    annotated, value = analyze_face(frame, cascade)
                elif analysis_mode == "Edge detection":
                    annotated, value = analyze_edges(frame)
                else:
                    annotated = frame
                    value = motion_score(prev_gray, gray)

                prev_gray = gray
                timestamp = idx / fps if fps else 0
                rows.append({"frame": idx, "time_s": round(timestamp, 2), metric_name: value})
                frames_data.append((idx, timestamp, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)))
                progress.progress((i + 1) / len(indices), text=f"Analyzing frame {i + 1}/{len(indices)}")

            progress.empty()

            df = pd.DataFrame(rows)

            st.subheader("Frame-by-frame results")
            cols = st.columns(4)
            for i, (idx, timestamp, img) in enumerate(frames_data):
                with cols[i % 4]:
                    st.image(img, caption=f"Frame {idx} @ {timestamp:.1f}s", use_container_width=True)

            st.subheader(f"{metric_name} over time")
            st.line_chart(df.set_index("time_s")[metric_name])

            st.download_button(
                "Download results as CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="video_analysis.csv",
                mime="text/csv",
            )
    finally:
        cap.release()
        os.unlink(video_path)
