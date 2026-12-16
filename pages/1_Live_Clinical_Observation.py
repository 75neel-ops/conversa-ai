"""Phase 1: consent-based live observation prototype.

This page reports only directly observable technical signals:
- approximate face detection count in camera frames
- audio energy level and activity
No emotion, personality, diagnosis, deception, or intent inference is performed.
Raw frames/audio are processed in memory and are not written to disk or a database.
"""

import threading
import time
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import (
    AudioProcessorBase,
    VideoProcessorBase,
    WebRtcMode,
    webrtc_streamer,
)


st.set_page_config(
    page_title="Live Clinical Observation | Conversa AI",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #090e1b; color: #edf3ff; }
    h1,h2,h3,p,label { color: #edf3ff; }
    [data-testid="stMetric"] { background:#111c30; border:1px solid #253653;
      padding:14px; border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Conversa AI")
st.subheader("Phase 1 · Live Clinical Observation")
st.caption("Patient-facing camera · Shared-room microphone · No session recording")

st.warning(
    "Research/prototype support only. This screen does not assess emotions, mental "
    "health conditions, truthfulness, personality, or risk. It provides limited "
    "technical observations for a qualified psychologist to interpret."
)

with st.expander("Privacy, consent and operating limits", expanded=True):
    st.markdown(
        """
        - Obtain informed, voluntary consent from **both** the patient and psychologist
          before starting camera or microphone access.
        - The browser streams live media to this Streamlit server for transient processing.
          This prototype does not save raw frames or audio to a file or database.
        - Do not enter names, diagnoses, case notes, or identifying details here.
        - Stop the stream immediately if either participant withdraws consent.
        - A face detector can miss people or detect incorrectly. A face count is not
          a measure of attention, engagement, honesty, or emotion.
        - Audio level is not a measure of stress, confidence, mood, or any diagnosis.
        """
    )

consent = st.checkbox(
    "Both participants have been informed and have explicitly agreed to live camera "
    "and microphone processing for this session.",
    key="clinical_observation_consent",
)

class PatientVideoProcessor(VideoProcessorBase):
    """Transient face-presence detection only; no identity or expression analysis."""

    def __init__(self):
        self.lock = threading.Lock()
        self.face_count = 0
        self.frames_processed = 0
        self.last_frame_time = None
        # Locate the Haar-cascade file safely across OpenCV wheel layouts.
        self.detector = None
        self.detector_status = "Not initialised"
        cascade_name = "haarcascade_frontalface_default.xml"
        cascade_paths = [
            Path(__file__).resolve().parent / cascade_name,
        ]
        try:
            cascade_paths.append(
                Path(cv2.data.haarcascades) / cascade_name
            )
        except AttributeError:
            pass
        cascade_paths.append(
            Path(cv2.__file__).resolve().parent / "data" / cascade_name
        )
        checked_paths = []
        for cascade_path in cascade_paths:
            try:
                checked_paths.append(f"{cascade_path} (exists={cascade_path.is_file()})")
                if cascade_path.is_file():
                    detector = cv2.CascadeClassifier(str(cascade_path))
                    if not detector.empty():
                        self.detector = detector
                        self.detector_status = f"Loaded: {cascade_path.name}"
                        break
                    self.detector_status = (
                        f"OpenCV found the file but rejected its contents: {cascade_path}"
                    )
            except Exception as exc:
                self.detector_status = (
                    f"OpenCV load error: {type(exc).__name__}: {exc}"
                )

        if self.detector is None and self.detector_status in (
            "Not initialised",
            "OpenCV found the file but rejected its contents",
        ):
            self.detector_status = (
                "Model file not found in checked locations. "
                + " | ".join(checked_paths)
            )

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = (
            self.detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
            )
            if self.detector is not None
            else ()
        )
        for (x, y, w, h) in faces:
            cv2.rectangle(image, (x, y), (x + w, y + h), (70, 170, 255), 2)

        with self.lock:
            self.face_count = int(len(faces))
            self.frames_processed += 1
            self.last_frame_time = time.time()

        return av.VideoFrame.from_ndarray(image, format="bgr24")


class RoomAudioProcessor(AudioProcessorBase):
    """Computes short-lived audio energy statistics; does not retain audio samples."""

    def __init__(self):
        self.lock = threading.Lock()
        self.level_dbfs = None
        self.frames_processed = 0
        self.last_activity_time = None

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        samples = frame.to_ndarray()
        values = samples.astype(np.float32, copy=False)
        if np.issubdtype(samples.dtype, np.integer):
            max_value = float(np.iinfo(samples.dtype).max)
            values = values / max_value

        rms = float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0
        dbfs = 20.0 * np.log10(max(rms, 1e-7))

        with self.lock:
            self.level_dbfs = round(float(dbfs), 1)
            self.frames_processed += 1
            if dbfs > -48.0:
                self.last_activity_time = time.time()

        return frame


if not consent:
    st.info("Camera and microphone controls will appear after both participants consent.")
else:
    st.info(
        "Position the phone so its rear camera faces the patient. Keep the phone close "
        "enough to capture both voices clearly. Use headphones only if they do not "
        "interfere with the consultation."
    )
    ctx = webrtc_streamer(
        key="conversa-live-clinical-observation-v1",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={
            "video": {"facingMode": {"ideal": "environment"}},
            "audio": True,
        },
        video_processor_factory=PatientVideoProcessor,
        audio_processor_factory=RoomAudioProcessor,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        async_processing=True,
    )

    st.markdown("### Live technical observations")
    st.caption(
        "Values refresh while the stream is active. They are not psychological scores."
    )

    @st.fragment(run_every="1s")
    def live_metrics():
        video_processor = ctx.video_processor
        audio_processor = ctx.audio_processor

        if not ctx.state.playing:
            st.info("Start the camera/microphone stream using the control above.")
            return

        left, right = st.columns(2)
        with left:
            if video_processor is not None:
                with video_processor.lock:
                    faces = video_processor.face_count
                    frames = video_processor.frames_processed
                if video_processor.detector is None:
                    st.metric("Camera analysis", "Detector unavailable")
                    st.caption(
                        "The live camera may still work, but the OpenCV face-detection "
                        "model could not be loaded. No face count is being reported."
                    )
                    st.code(
                        f"OpenCV {cv2.__version__} | {video_processor.detector_status}",
                        language="text",
                    )
                else:
                    st.metric("Faces detected in latest frame", faces)
                    st.caption(f"Frames processed this session: {frames}")
                    st.caption(
                        "Face detection is approximate and does not identify the person "
                        "or infer their mental state."
                    )
            else:
                st.metric("Camera analysis", "Starting…")

        with right:
            if audio_processor is not None:
                with audio_processor.lock:
                    level = audio_processor.level_dbfs
                    frames = audio_processor.frames_processed
                st.metric(
                    "Room audio level",
                    f"{level} dBFS" if level is not None else "Waiting…",
                )
                st.caption(f"Audio frames processed: {frames}")
                st.caption(
                    "Audio level reflects signal intensity only, not emotion or stress."
                )
            else:
                st.metric("Microphone analysis", "Starting…")

    live_metrics()

st.divider()
st.markdown("### What Phase 1 currently does")
st.markdown(
    """
    1. Opens the mobile rear camera and microphone after consent.
    2. Displays the live camera feed.
    3. Counts approximate face detections in the latest frame.
    4. Calculates room audio energy in memory.
    5. Shows live technical indicators without generating psychological conclusions.
    """
)
st.caption(
    "Next milestone: consent-controlled, short-window speech transcription with "
    "speaker-turn labels, then evidence-linked observation summaries. No automatic "
    "clinical diagnosis or emotion inference."
)
st.caption("CONVERSA AI · BUILT & OWNED BY NILANJANC")
