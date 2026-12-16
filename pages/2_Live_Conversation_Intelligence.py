"""Phase 2A: consent-based live conversation transcription.

Audio is streamed transiently through the Streamlit server to OpenAI Realtime.
No audio or transcript is written to disk, a database, or session history.
This prototype does not identify speakers or make clinical/psychological inferences.
"""

import asyncio
import base64
import io
import threading
import time
import wave

import requests

import av
import numpy as np
import streamlit as st
from openai import AsyncOpenAI, OpenAI
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer


st.set_page_config(
    page_title="Live Conversation Intelligence | Conversa AI",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #090e1b; color: #edf3ff; }
    h1,h2,h3,p,label { color: #edf3ff; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 Conversa AI")
st.subheader("Phase 2A + 2B + 3 · Conversation Intelligence")
st.caption("Live English / Bengali conversation transcription · General human-behaviour review")

st.warning(
    "General conversation-analysis support only. Transcription can contain errors. "
    "Reports describe observable communication and expressed themes; they cannot establish "
    "a person’s hidden mental state, diagnose conditions, or determine whether someone is lying."
)

with st.expander("Privacy and consent", expanded=True):
    st.markdown(
        """
        - Every participant must give informed, voluntary consent before the microphone is activated.
        - Live audio is sent from the browser to this Streamlit server and then to
          OpenAI for live transcription.
        - After you stop the session, the temporary in-memory audio is sent to AssemblyAI
          for speaker-turn timing and to OpenAI for a second Bengali transcription pass.
          These steps keep speaker labels and Bengali words separate. Audio is not written
          to a local file or database; it remains in this browser session until processing
          succeeds or you clear the session.
        - OpenAI and AssemblyAI provider retention policies apply to data sent to them.
        - Stop the stream immediately if any participant withdraws consent.
        - Do not enter names or other identifying details.
        - AssemblyAI returns anonymous voice labels (A, B, etc.) after the session. OpenAI's Bengali transcription is aligned to those turns. Labels identify audio turns, not a person's identity.
        """
    )


class LiveTranscriptionProcessor(AudioProcessorBase):
    """Forward 24 kHz mono PCM to an OpenAI Realtime transcription session."""

    def __init__(self, api_key: str):
        self.lock = threading.Lock()
        self.status = "Connecting to OpenAI…"
        self.error = ""
        self.transliteration_warning = ""
        self.partial_text = ""
        self.completed_turns = []
        self.audio_chunks = []
        self.frames_processed = 0
        self._speech_active = False
        self._silence_seconds = 0.0
        self._speech_seconds = 0.0
        self._last_send = 0.0
        self._resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)

        self._loop = asyncio.new_event_loop()
        self._queue = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._startup = asyncio.run_coroutine_threadsafe(
            self._session_runner(api_key), self._loop
        )
        if not self._ready.wait(timeout=20):
            self.error = "OpenAI transcription session did not become ready within 20 seconds."
            self.status = "Connection timeout"

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    async def _session_runner(self, api_key: str):
        client = AsyncOpenAI(api_key=api_key, timeout=30.0, max_retries=0)
        try:
            async with client.realtime.connect(
                extra_query={"intent": "transcription"}
            ) as connection:
                self._queue = asyncio.Queue(maxsize=120)
                await connection.session.update(
                    session={
                        "type": "transcription",
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": 24000},
                                "transcription": {
                                    "model": "gpt-live-transcribe",
                                    "languages": ["en", "bn"],
                                    "delay": "low",
                                    "prompt": (
                                        "A two-person conversation may switch between English "
                                        "and Bengali. Transcribe faithfully in each language's "
                                        "original script: Bengali speech in Bengali script and "
                                        "English speech in English script. Preserve code-switching, "
                                        "names, repetitions, and wording. Do not transliterate "
                                        "Bengali into Roman letters and do not translate."
                                    ),
                                },
                                "turn_detection": None,
                            }
                        },
                    }
                )
                sender = asyncio.create_task(self._send_audio(connection))
                try:
                    async for event in connection:
                        if event.type == "session.updated":
                            with self.lock:
                                self.status = "Connected · listening"
                            self._ready.set()
                        elif event.type == "conversation.item.input_audio_transcription.delta":
                            with self.lock:
                                self.partial_text += event.delta or ""
                        elif event.type == "conversation.item.input_audio_transcription.completed":
                            transcript = (event.transcript or "").strip()
                            if transcript:
                                # Recognise Bengali in Bengali script first; then transliterate
                                # only Bengali-script text into Roman Banglish.
                                if any(
                                    0x0980 <= ord(ch) <= 0x09FF
                                    or 0x0900 <= ord(ch) <= 0x097F
                                    for ch in transcript
                                ):
                                    try:
                                        converted = await client.responses.create(
                                            model="gpt-4.1-mini",
                                            instructions=(
                                                "Output the transcript in Roman letters. Preserve existing "
                                                "English and Roman Banglish unchanged. Transliterate Bengali "
                                                "script into readable Kolkata Banglish. If the text is in "
                                                "Devanagari, treat it as a possibly incorrect-script phonetic "
                                                "rendering of the Bengali speech: write the closest Bengali "
                                                "pronunciation in Roman Banglish, not Hindi translation. "
                                                "Do not translate, summarize, rewrite, embellish, or invent "
                                                "missing words. Preserve names, numbers, word order, and "
                                                "repetitions. If a word is unclear, mark it [unclear] rather "
                                                "than guessing. Output only the Roman-letter transcript."
                                            ),
                                            input=transcript,
                                            store=False,
                                        )
                                        transcript = (converted.output_text or transcript).strip()
                                    except Exception as exc:
                                        # Retain the Bengali-script recognition if conversion fails,
                                        # and surface a non-sensitive diagnostic to the UI.
                                        with self.lock:
                                            self.transliteration_warning = (
                                                f"Banglish conversion unavailable: {type(exc).__name__}: {exc}"
                                            )
                                with self.lock:
                                    self.completed_turns.append(transcript)
                                    self.partial_text = ""
                        elif event.type == "error":
                            detail = getattr(event, "error", None)
                            with self.lock:
                                self.error = str(detail or "OpenAI Realtime API error")
                                self.status = "Transcription error"
                finally:
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
        except Exception as exc:
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.status = "Connection failed"
            self._ready.set()
        finally:
            await client.close()

    async def _send_audio(self, connection):
        while True:
            item = await self._queue.get()
            if item is None:
                await connection.input_audio_buffer.commit()
            else:
                await connection.input_audio_buffer.append(
                    audio=base64.b64encode(item).decode("ascii")
                )

    def _queue_item(self, item):
        if self._queue is not None:
            try:
                self._queue.put_nowait(item)
            except asyncio.QueueFull:
                with self.lock:
                    self.error = "Audio queue is full. Please stop and restart the session."
                    self.status = "Audio processing overloaded"

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        try:
            output_frames = self._resampler.resample(frame)
            for output in output_frames:
                pcm = output.to_ndarray().astype("<i2", copy=False).tobytes()
                if not pcm:
                    continue

                samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
                duration = len(samples) / 24000.0

                # Keep a temporary in-memory copy for post-session AssemblyAI diarization.
                # It is never written to disk and is cleared after processing.
                with self.lock:
                    self.audio_chunks.append(pcm)

                if self._queue is not None and not self.error:
                    self._loop.call_soon_threadsafe(self._queue_item, pcm)

                if rms >= 0.004:
                    self._speech_active = True
                    self._speech_seconds += duration
                    self._silence_seconds = 0.0
                elif self._speech_active:
                    self._silence_seconds += duration
                    if self._silence_seconds >= 1.20:
                        if self._speech_seconds >= 0.12 and self._queue is not None:
                            self._loop.call_soon_threadsafe(self._queue_item, None)
                        self._speech_active = False
                        self._silence_seconds = 0.0
                        self._speech_seconds = 0.0

                self.frames_processed += 1
        except Exception as exc:
            with self.lock:
                self.error = f"Audio processing error: {type(exc).__name__}: {exc}"
                self.status = "Audio processing error"
        return frame


def make_wav_bytes(pcm_chunks, sample_rate=24000):
    """Build a WAV in memory; no temporary file is created."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"".join(pcm_chunks))
    return buffer.getvalue()


def assemblyai_speaker_transcription(wav_bytes, assemblyai_key, openai_key):
    """Use AssemblyAI for speaker timing and OpenAI Bengali ASR for the actual words."""
    headers = {"authorization": assemblyai_key}
    upload = requests.post(
        "https://api.assemblyai.com/v2/upload",
        headers={**headers, "content-type": "application/octet-stream"},
        data=wav_bytes,
        timeout=180,
    )
    upload.raise_for_status()
    upload_url = upload.json().get("upload_url")
    if not upload_url:
        raise RuntimeError("AssemblyAI did not return an audio upload URL.")

    job_response = requests.post(
        "https://api.assemblyai.com/v2/transcript",
        headers={**headers, "content-type": "application/json"},
        json={
            "audio_url": upload_url,
            "speaker_labels": True,
            "speakers_expected": 2,
            "speech_models": ["assemblyai-stt-3-7", "universal-2"],
            "language_code": "bn",
        },
        timeout=60,
    )
    job_response.raise_for_status()
    transcript_id = job_response.json().get("id")
    if not transcript_id:
        raise RuntimeError("AssemblyAI did not return a transcription job ID.")

    progress = st.progress(0, text="AssemblyAI is identifying speaker turns…")
    job = None
    for attempt in range(120):
        response = requests.get(
            f"https://api.assemblyai.com/v2/transcript/{transcript_id}",
            headers=headers,
            timeout=30,
        )
        response.raise_for_status()
        job = response.json()
        status = job.get("status")
        if status == "completed":
            progress.progress(45, text="Speaker turns identified. Rechecking Bengali speech…")
            break
        if status == "error":
            raise RuntimeError(job.get("error") or "AssemblyAI could not process this session.")
        progress.progress(
            min(40, int((attempt + 1) / 120 * 40)),
            text="AssemblyAI is identifying speaker turns…",
        )
        time.sleep(2)
    else:
        raise TimeoutError("Speaker separation is taking longer than expected.")

    diarized_segments = []
    for utterance in job.get("utterances") or []:
        text = (utterance.get("text") or "").strip()
        if not text:
            continue
        diarized_segments.append({
            "speaker": utterance.get("speaker") or "?",
            "start": float(utterance.get("start") or 0) / 1000,
            "end": float(utterance.get("end") or 0) / 1000,
            "text": text,
        })
    if not diarized_segments:
        raise RuntimeError("AssemblyAI completed, but no speaker-labelled speech was returned.")

    # Use OpenAI audio transcription with a Bengali-specific prompt. The API rejected
    # the explicit 'bn' language parameter, so allow model language detection instead.
    # AssemblyAI remains the source of speaker labels and turn boundaries.
    client = OpenAI(api_key=openai_key, timeout=120.0, max_retries=1)
    audio_file = ("conversa_session.wav", io.BytesIO(wav_bytes), "audio/wav")
    transcription = client.audio.transcriptions.create(
        model="whisper-1",
        file=audio_file,
        response_format="verbose_json",
        timestamp_granularities=["segment"],
        prompt=(
            "The recording is a conversation spoken in Bengali (Bangla), "
            "with possible English words and Kolkata/West Bengal pronunciation. "
            "Transcribe Bengali speech in Bengali script. Preserve English words "
            "in English. Do not translate into Hindi or any other language."
        ),
    )
    whisper_segments = getattr(transcription, "segments", None) or []
    if not whisper_segments:
        raise RuntimeError(
            "Bengali audio transcription returned no timestamped segments. "
            "Speaker labels were found, but the words could not be reliably re-transcribed."
        )

    # Attach each Bengali ASR segment to the AssemblyAI speaker turn with the
    # greatest time overlap. Keep diarization timestamps and speaker labels intact.
    for diarized in diarized_segments:
        diarized["verified_text_parts"] = []

    for heard in whisper_segments:
        heard_start = float(getattr(heard, "start", 0.0))
        heard_end = float(getattr(heard, "end", heard_start))
        heard_text = (getattr(heard, "text", "") or "").strip()
        if not heard_text:
            continue

        best_match = None
        best_overlap = 0.0
        for diarized in diarized_segments:
            overlap = max(
                0.0,
                min(heard_end, diarized["end"]) - max(heard_start, diarized["start"]),
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = diarized

        if best_match is None or best_overlap <= 0:
            midpoint = (heard_start + heard_end) / 2
            nearest = min(
                diarized_segments,
                key=lambda item: min(
                    abs(midpoint - item["start"]),
                    abs(midpoint - item["end"]),
                ),
            )
            distance = min(
                abs(midpoint - nearest["start"]),
                abs(midpoint - nearest["end"]),
            )
            if distance <= 1.5:
                best_match = nearest

        if best_match is not None:
            best_match["verified_text_parts"].append((heard_start, heard_text))

    segments = []
    for diarized in diarized_segments:
        verified_parts = sorted(diarized.pop("verified_text_parts"), key=lambda item: item[0])
        verified_text = " ".join(part[1] for part in verified_parts).strip()
        if not verified_text:
            verified_text = "[কথা স্পষ্টভাবে শনাক্ত করা যায়নি]"
        segments.append({
            "speaker": diarized["speaker"],
            "start": diarized["start"],
            "end": diarized["end"],
            "text": verified_text,
        })

    # Convert only the Bengali-script transcript to Roman Banglish.
    transcript_text = "\n".join(
        f"[Speaker {s['speaker']}] [{s['start']:.1f}s–{s['end']:.1f}s]: {s['text']}"
        for s in segments
    )
    if any(0x0980 <= ord(ch) <= 0x09FF for ch in transcript_text):
        converted = client.responses.create(
            model="gpt-4.1-mini",
            instructions=(
                "Transliterate Bengali-script text into readable Kolkata Banglish "
                "(Bengali written in Roman letters). This is transliteration, not translation. "
                "Preserve existing English words, speaker labels, timestamps, line order, "
                "numbers, and repetitions exactly. Do not rewrite, summarize, or add words. "
                "If a word is unclear, retain the closest literal transliteration rather "
                "than inventing a meaning. Output only the converted transcript."
            ),
            input=transcript_text,
            store=False,
        )
        converted_text = (converted.output_text or transcript_text).strip()
        converted_lines = converted_text.splitlines()
        if len(converted_lines) == len(segments):
            for segment, line in zip(segments, converted_lines):
                if "]: " in line:
                    segment["text"] = line.split("]: ", 1)[1].strip()
        transcript_text = converted_text

    progress.progress(100, text="Speaker separation and Bengali transcription complete.")
    return segments, transcript_text



def generate_post_session_report(segments, openai_key):
    """Create a detailed Bengali human-behaviour review from the transcript."""
    transcript_lines = []
    long_gaps = []
    previous_end = None
    for segment in segments:
        speaker = f"Person {segment.get('speaker', '?')}"
        start = float(segment.get("start", 0))
        end = float(segment.get("end", 0))
        if previous_end is not None:
            gap = start - previous_end
            if gap >= 2.5:
                long_gaps.append(
                    f"{previous_end:.1f}s-{start:.1f}s ({gap:.1f} seconds between detected speech segments)"
                )
        transcript_lines.append(
            f"[{start:.1f}s-{end:.1f}s] [{speaker}] {segment.get('text', '')}"
        )
        previous_end = max(previous_end or 0, end)

    gaps_text = "\n".join(f"- {item}" for item in long_gaps) if long_gaps else "- No speech gap of 2.5 seconds or longer was measured between returned segments."
    prompt = (
        "Create a detailed, careful, general human-behaviour and communication analysis "
        "of this conversation. The people may be anyone. Never assume a patient, therapist, "
        "psychologist, doctor, or clinical relationship. Refer to speakers as Person A, "
        "Person B, etc. Analyse each person separately and the interaction between them. "
        "Write the entire report in natural, fluent, standard Bengali using Bengali script. "
        "Do not write the analysis in English. Keep technical terms understandable and, "
        "where useful, give a short Bengali explanation. Keep quoted evidence exactly as "
        "it appears in the transcript: do not translate, transliterate, correct, or rewrite "
        "Banglish or English quotations. Use timestamps exactly as supplied.\n\n"
        "Use only the transcript and measured gaps. This is an interpretation of expressed "
        "communication, not access to a person's hidden or complete mental state. Do not "
        "diagnose mental disorders, assign personality types, infer hidden thoughts or "
        "intentions, or determine truthfulness or deception. Never call anyone a liar. "
        "Do not infer emotion from voice, face, gaze, posture, or body language. Discuss "
        "emotional themes only when clearly expressed in words, with exact supporting "
        "quotes. Present psychological patterns as tentative possibilities, not facts. "
        "For each important interpretation, explain the evidence, at least one plausible "
        "alternative explanation, and a confidence level (low, moderate, or relatively "
        "strong) based on the clarity and amount of evidence. Do not infer stable traits "
        "from one brief conversation.\n\n"
        "If any transcript passage is in Bengali, Hindi, or another non-English script, "
        "do not translate it, guess its meaning, or create a speculative translation. "
        "Mark it as requiring language/transcription verification and do not use its "
        "uncertain meaning as evidence. Banglish and English may be discussed as supplied, "
        "but unclear wording must be marked unclear, not silently repaired.\n\n"
        "Treat gaps only as measured intervals between detected speech segments. They may "
        "reflect thinking, turn-taking, silence, microphone/network effects, or transcription "
        "limits. Do not automatically call a gap hesitation, fear, discomfort, or anxiety. "
        "Compare statements only if both are clear, attributable to the same person, and "
        "timestamped. An apparent inconsistency is a question for clarification, never "
        "proof of lying. Do not infer confidence, nervousness, aggression, or sincerity "
        "from speaking speed or volume alone.\n\n"
        "Make the report detailed and structured under these Bengali headings:\n"
        "1. কথোপকথনের সামগ্রিক চিত্র — context, duration, number of speakers, topics, "
        "and limits of the available sample.\n"
        "2. ব্যক্তি-ভিত্তিক বিশ্লেষণ — for each person separately: conversational role, "
        "how they initiate/respond, amount of detail, directness, question/answer pattern, "
        "language use, and changes across the conversation, with timestamps and evidence.\n"
        "3. আবেগের প্রকাশ ও মানসিক বিষয়বস্তু — only emotions and concerns explicitly "
        "expressed in words; distinguish direct expression from interpretation.\n"
        "4. চিন্তার ধরণ, মনোভাব ও বিশ্বাসের সম্ভাব্য ইঙ্গিত — recurring ideas, priorities, "
        "values, assumptions, and reasoning patterns only where clearly supported; avoid "
        "personality labels and explain alternative readings.\n"
        "5. যোগাযোগের ধরন ও পারস্পরিক সম্পর্ক — listening/responding, interruptions if "
        "the transcript supports them, agreement/disagreement, topic shifts, reciprocity, "
        "and how one speaker responds to the other.\n"
        "6. বিরতি, দ্বিধা ও কথার প্রবাহ — list measured gaps with timestamps; distinguish "
        "measurement from interpretation and explain what cannot be known from audio gaps.\n"
        "7. বক্তব্যের অসামঞ্জস্য ও স্পষ্টীকরণের জায়গা — compare exact statements and "
        "timestamps only when justified; otherwise say there is insufficient evidence.\n"
        "8. শক্তি, ইতিবাচক দিক ও সহায়ক উপাদান — constructive communication, reflection, "
        "problem-solving, empathy, or resources explicitly visible in the words.\n"
        "9. সম্ভাব্য মনস্তাত্ত্বিক ব্যাখ্যা — several cautious hypotheses, each linked to "
        "evidence, alternative explanations, and confidence; do not overstate.\n"
        "10. পরবর্তী কথোপকথনে অনুসন্ধানের উপযোগী প্রশ্ন — neutral, open-ended questions "
        "that could clarify uncertainty, not leading or manipulative questions.\n"
        "11. সারসংক্ষেপ ও সীমাবদ্ধতা — what the conversation supports, what it does not "
        "support, transcription uncertainties, sample-length limitations, and the need "
        "for human judgment.\n\n"
        "Be comprehensive rather than brief. Do not pad the report: if a section lacks "
        "evidence, say so clearly. Every meaningful observation should include timestamps "
        "and a short exact quote when available. Do not invent any detail.\n\n"
        "MEASURED SPEECH GAPS:\n" + gaps_text + "\n\n"
        "SPEAKER-LABELLED TRANSCRIPT:\n" + "\n".join(transcript_lines)
    )
    client = OpenAI(api_key=openai_key, timeout=120.0, max_retries=1)
    response = client.responses.create(
        model="gpt-4.1-mini",
        instructions=(
            "The complete analysis must be written in fluent Bengali using Bengali script. "
            "Use Bengali headings and explanatory prose. Preserve supplied English and "
            "Banglish quotations exactly without translation or correction. Use the speaker "
            "labels Person A, Person B, etc. and preserve timestamps exactly. Be detailed, "
            "balanced, evidence-based, and explicit about uncertainty."
        ),
        input=prompt,
        store=False,
    )
    return (response.output_text or "").strip()


consent = st.checkbox(
    "All participants have explicitly consented to live audio being sent to OpenAI and, after the session, to AssemblyAI for speaker timing and OpenAI for Bengali transcription.",
    key="phase2_live_transcription_consent",
)

if not consent:
    st.info("The microphone will remain off until both participants consent.")
else:
    api_key = st.secrets.get("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY is missing from Streamlit Secrets.")
    else:
        st.info(
            "Use the shared-room microphone so both people can be heard. "
            "Live English + Banglish transcription is provided by OpenAI. After you stop "
            "the microphone, you can run AssemblyAI speaker separation on the temporary "
            "in-memory audio for a speaker-labelled transcript."
        )
        ctx = webrtc_streamer(
            key="conversa-live-transcription-phase2a",
            mode=WebRtcMode.SENDONLY,
            media_stream_constraints={"audio": True, "video": False},
            audio_processor_factory=lambda: LiveTranscriptionProcessor(api_key),
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            async_processing=True,
        )

        st.markdown("### Live transcript")
        st.caption(
            "Bengali is first recognised in Bengali script, then transliterated into Roman "
            "Banglish. English words remain in English. The app keeps a temporary "
            "in-memory copy until speaker separation is completed or the session is cleared. "
            "Provider retention policies apply."
        )

        # Temporary per-browser-session buffer. It is cleared after diarization.
        st.session_state.setdefault("phase2_audio_chunks", [])
        st.session_state.setdefault("phase2_audio_cursor", 0)
        st.session_state.setdefault("phase2_speaker_segments", None)
        st.session_state.setdefault("phase2_speaker_transcript", "")
        st.session_state.setdefault("phase2_speaker_error", "")
        st.session_state.setdefault("phase3_report", "")
        st.session_state.setdefault("phase3_report_error", "")

        if ctx.state.playing and not st.session_state.get("phase2_stream_started", False):
            st.session_state["phase2_audio_chunks"] = []
            st.session_state["phase2_audio_cursor"] = 0
            st.session_state["phase2_speaker_segments"] = None
            st.session_state["phase2_speaker_transcript"] = ""
            st.session_state["phase2_speaker_error"] = ""
            st.session_state["phase3_report"] = ""
            st.session_state["phase3_report_error"] = ""
            st.session_state["phase2_stream_started"] = True
        elif not ctx.state.playing:
            st.session_state["phase2_stream_started"] = False

        @st.fragment(run_every="1s")
        def show_live_transcript():
            processor = ctx.audio_processor
            if processor is not None:
                with processor.lock:
                    cursor = st.session_state.get("phase2_audio_cursor", 0)
                    fresh_audio = processor.audio_chunks[cursor:]
                    if fresh_audio:
                        st.session_state["phase2_audio_chunks"].extend(fresh_audio)
                        st.session_state["phase2_audio_cursor"] = cursor + len(fresh_audio)
                    status = processor.status
                    error = processor.error
                    transliteration_warning = processor.transliteration_warning
                    partial = processor.partial_text
                    turns = list(processor.completed_turns)
                    frames = processor.frames_processed
                if ctx.state.playing:
                    st.caption(f"Status: {status} · Audio frames received: {frames}")
                    if error:
                        st.error(error)
                    if transliteration_warning:
                        st.warning(transliteration_warning)
                    if partial:
                        st.markdown("**Currently transcribing:**")
                        st.write(partial)
                    if turns:
                        st.markdown("#### Completed transcript")
                        for index, turn in enumerate(turns, 1):
                            st.markdown(f"**Turn {index}**")
                            st.write(turn)
                    elif not partial and not error:
                        st.info("Waiting for speech…")
                    return

            if ctx.state.playing:
                st.info("Connecting to the live audio processor…")
            else:
                st.info(
                    f"Live stream stopped. Temporary audio captured: "
                    f"{len(st.session_state['phase2_audio_chunks'])} audio frames."
                )

        show_live_transcript()

        st.divider()
        st.markdown("### Speaker separation (after stopping)")
        st.caption(
            "AssemblyAI identifies speaker turns; OpenAI then transcribes the same audio in Bengali "
            "and aligns the words to those turns. Both services receive the audio only after you click the button."
        )

        assemblyai_key = st.secrets.get("ASSEMBLYAI_API_KEY")
        if ctx.state.playing:
            st.info("Stop the microphone first. Then you can run speaker separation.")
        elif st.session_state["phase2_speaker_transcript"]:
            st.success("Speaker-separated transcript is ready.")
            detected_speakers = {
                segment.get("speaker")
                for segment in st.session_state["phase2_speaker_segments"]
                if segment.get("speaker")
            }
            if len(detected_speakers) < 2:
                st.warning(
                    "Only one speaker label was returned. Speaker separation is not confirmed. "
                    "Check that both people are clearly audible, then try a new recording with "
                    "the microphone placed between them and limited background noise."
                )
            for segment in st.session_state["phase2_speaker_segments"]:
                label = f"Person {segment['speaker']}"
                st.markdown(
                    f"**{label}** · {segment['start']:.1f}s–{segment['end']:.1f}s"
                )
                st.write(segment["text"])

            st.divider()
            st.markdown("### Phase 3 · Post-session behaviour and conversation review")
            st.caption(
                "Generate a detailed Bengali report after checking the speaker labels and transcript. "
                "It reviews all speakers as people, without assuming a patient or psychologist role."
            )
            if st.button("Generate post-session review", type="primary"):
                try:
                    with st.spinner("Preparing a detailed Bengali conversation analysis…"):
                        st.session_state["phase3_report"] = generate_post_session_report(
                            st.session_state["phase2_speaker_segments"],
                            st.secrets["OPENAI_API_KEY"],
                        )
                    st.session_state["phase3_report_error"] = ""
                except Exception as exc:
                    st.session_state["phase3_report_error"] = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    st.error("The post-session review could not be generated. The transcript remains available in this session.")
            if st.session_state.get("phase3_report_error"):
                st.warning(st.session_state["phase3_report_error"])
            if st.session_state.get("phase3_report"):
                st.markdown("#### কথোপকথনের বিস্তারিত বিশ্লেষণ")
                st.markdown(st.session_state["phase3_report"])
                st.caption(
                    "Temporary review: it is held only in this Streamlit session. "
                    "It is not saved to a database or file. Clear the session when finished."
                )

            with st.expander("Full speaker-labelled transcript"):
                st.text(st.session_state["phase2_speaker_transcript"])
            if st.button("Clear this session's audio and transcript"):
                st.session_state["phase2_audio_chunks"] = []
                st.session_state["phase2_audio_cursor"] = 0
                st.session_state["phase2_speaker_segments"] = None
                st.session_state["phase2_speaker_transcript"] = ""
                st.session_state["phase2_speaker_error"] = ""
                st.session_state["phase3_report"] = ""
                st.session_state["phase3_report_error"] = ""
                st.rerun()
        elif st.session_state["phase2_audio_chunks"]:
            if not assemblyai_key:
                st.error("ASSEMBLYAI_API_KEY is missing from Streamlit Secrets.")
            elif not st.secrets.get("OPENAI_API_KEY"):
                st.error("OPENAI_API_KEY is missing from Streamlit Secrets.")
            else:
                if st.button("Separate speakers with AssemblyAI", type="primary"):
                    try:
                        with st.spinner("Preparing the temporary audio for AssemblyAI…"):
                            wav_bytes = make_wav_bytes(st.session_state["phase2_audio_chunks"])
                        if len(wav_bytes) > 25 * 1024 * 1024:
                            raise ValueError(
                                "This session exceeds the current 25 MB processing limit. "
                                "Please test with a shorter session."
                            )
                        with st.spinner("Separating speakers and transcribing Bengali speech…"):
                            segments, labelled_text = assemblyai_speaker_transcription(
                                wav_bytes,
                                assemblyai_key,
                                st.secrets["OPENAI_API_KEY"],
                            )
                        st.session_state["phase2_speaker_segments"] = segments
                        st.session_state["phase2_speaker_transcript"] = labelled_text
                        # Clear the raw audio from app memory as soon as processing succeeds.
                        st.session_state["phase2_audio_chunks"] = []
                        st.session_state["phase2_audio_cursor"] = 0
                        st.session_state["phase2_speaker_error"] = ""
                        st.rerun()
                    except Exception as exc:
                        st.session_state["phase2_speaker_error"] = (
                            f"{type(exc).__name__}: {exc}"
                        )
                        st.error(
                            "Speaker separation could not be completed. The temporary audio "
                            "remains in this session so you can retry or clear it."
                        )
                        st.caption(st.session_state["phase2_speaker_error"])
        else:
            st.info("Start and stop a short test session first. Then run speaker separation.")

        if st.session_state["phase2_speaker_error"]:
            st.warning(st.session_state["phase2_speaker_error"])

st.divider()
st.markdown("### What this stage does")
st.markdown(
    """
    - Transcribes live audio using OpenAI Realtime transcription.
    - Accepts English and Bengali as expected input languages, with a Roman-letter
      preference for Bengali speech where the model supports it.
    - Holds live audio temporarily in memory for optional post-session speaker separation.
    - Uses AssemblyAI to return anonymous speaker labels and timestamps after the session.
    - Separates speakers into anonymous Person A, Person B, etc. labels.
    - Generates an optional post-session review of communication patterns and expressed psychological themes for all speakers.
    - Notes measured speech gaps and possible statement inconsistencies without treating them as proof of hesitation or deception.
    - Does not assume a clinical relationship or infer hidden emotions from face or voice.
    - Does not diagnose or claim to determine a person’s complete mental state.
    """
)
st.caption(
    "Phase 2A + 2B + 3 · Live transcription, speaker separation, and post-session review · CONVERSA AI · BUILT & OWNED BY NILANJANC"
)
