import time
import io
import re
import json
from xml.sax.saxutils import escape

import requests
import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="CONVERSA AI",
    page_icon="🧠",
    layout="centered"
)

MAX_AUDIO_BYTES = 25 * 1024 * 1024
SUPPORTED_FORMATS = ["flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"]
ASSEMBLYAI_BASE_URL = "https://api.assemblyai.com/v2"


st.markdown("""
<style>
.stApp {
    background: #090e1b;
    color: #edf3ff;
}
h1, h2, h3, p, label {
    color: #edf3ff !important;
}
.stButton button {
    background: #347fff;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: bold;
}
.stTextArea textarea, .stTextInput input {
    background: #111c30;
    color: white;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


def get_openai_client():
    return OpenAI(api_key=st.secrets["OPENAI_API_KEY"])


def build_report_pdf(report_text, depth, situation, visual_appendix=None):
    """Create a downloadable PDF in memory; no report file is persisted."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=19 * mm, leftMargin=19 * mm,
        topMargin=19 * mm, bottomMargin=18 * mm,
        title="CONVERSA AI Conversation Analysis", author="CONVERSA AI"
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=19, leading=23, textColor=colors.HexColor("#17345f"),
        alignment=TA_CENTER, spaceAfter=5 * mm
    ))
    styles.add(ParagraphStyle(
        name="ReportMeta", parent=styles["Normal"], fontSize=8.5,
        textColor=colors.HexColor("#52627a"), alignment=TA_CENTER,
        spaceAfter=5 * mm
    ))
    styles.add(ParagraphStyle(
        name="ReportH1", parent=styles["Heading1"], fontSize=13,
        leading=16, textColor=colors.HexColor("#17345f"),
        spaceBefore=5 * mm, spaceAfter=2 * mm, keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="ReportH2", parent=styles["Heading2"], fontSize=10.5,
        leading=13, textColor=colors.HexColor("#24528a"),
        spaceBefore=3 * mm, spaceAfter=1.5 * mm, keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="ReportBody", parent=styles["BodyText"], fontSize=9,
        leading=13, spaceAfter=2 * mm
    ))
    styles.add(ParagraphStyle(
        name="ReportBullet", parent=styles["BodyText"], fontSize=9,
        leading=12.5, leftIndent=12, firstLineIndent=-8, spaceAfter=1.5 * mm
    ))
    story = [
        Paragraph("CONVERSA AI", styles["ReportTitle"]),
        Paragraph("CONVERSATION INTELLIGENCE REPORT", styles["ReportMeta"]),
        Paragraph(escape(f"Analysis depth: {depth} | Context: {situation or 'Not specified'}"),
                  styles["ReportMeta"])
    ]

    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 1.5 * mm))
            continue
        if line.startswith("### "):
            story.append(Paragraph(escape(line[4:]), styles["ReportH2"]))
        elif line.startswith("## ") or line.startswith("# "):
            heading = line[3:] if line.startswith("## ") else line[2:]
            story.append(Paragraph(escape(heading), styles["ReportH1"]))
        elif re.match(r"^[-*•]\s+", line):
            item = re.sub(r"^[-*•]\s+", "", line)
            story.append(Paragraph("&#8226; " + escape(item), styles["ReportBullet"]))
        elif re.match(r"^\d+[.)]\s+", line):
            story.append(Paragraph(escape(line), styles["ReportBullet"]))
        else:
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            clean = re.sub(r"`([^`]+)`", r"\1", clean)
            story.append(Paragraph(escape(clean), styles["ReportBody"]))

    if visual_appendix:
        story.append(Paragraph("Conversation Dynamics Visual Lab", styles["ReportH1"]))
        for appendix_line in visual_appendix.splitlines():
            story.append(Paragraph(escape(appendix_line), styles["ReportBody"]))

    def add_page_number(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(19 * mm, 10 * mm, "CONVERSA AI | PRIVATE SESSION REPORT")
        canvas.drawRightString(A4[0] - 19 * mm, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return buffer.getvalue()


def transcribe_with_openai(file_name, file_bytes, content_type=None):
    """Fallback transcription. Audio is held in memory by this app."""
    if len(file_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("This file is larger than 25 MB. Please compress it or upload a shorter recording.")

    audio_file = (
        file_name,
        file_bytes,
        content_type or "application/octet-stream"
    )
    result = get_openai_client().audio.transcriptions.create(
        model="gpt-transcribe",
        file=audio_file
    )
    return result.text, "OpenAI", False


def transcribe_with_speakers(file_bytes, language_choice):
    """Send audio to AssemblyAI and return a speaker-labelled transcript."""
    if len(file_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("This file is larger than 25 MB. Please compress it or upload a shorter recording.")

    api_key = st.secrets["ASSEMBLYAI_API_KEY"]
    headers = {"authorization": api_key}

    upload_response = requests.post(
        f"{ASSEMBLYAI_BASE_URL}/upload",
        headers={**headers, "content-type": "application/octet-stream"},
        data=file_bytes,
        timeout=120
    )
    upload_response.raise_for_status()
    upload_url = upload_response.json().get("upload_url")
    if not upload_url:
        raise RuntimeError("AssemblyAI did not return an audio upload URL.")

    transcript_response = requests.post(
        f"{ASSEMBLYAI_BASE_URL}/transcript",
        headers={**headers, "content-type": "application/json"},
        json={
            "audio_url": upload_url,
            "speaker_labels": True,
            "speech_models": ["universal-2"] if language_choice == "bn" else ["universal-3-pro", "universal-2"],
            **(
                {"language_detection": True}
                if language_choice == "Auto-detect"
                else {"language_code": language_choice}
            )
        },
        timeout=60
    )
    transcript_response.raise_for_status()
    transcript_id = transcript_response.json().get("id")
    if not transcript_id:
        raise RuntimeError("AssemblyAI did not return a transcription job ID.")

    progress = st.progress(0, text="Uploading and preparing speaker-separated transcription...")
    for attempt in range(200):
        poll_response = requests.get(
            f"{ASSEMBLYAI_BASE_URL}/transcript/{transcript_id}",
            headers=headers,
            timeout=30
        )
        poll_response.raise_for_status()
        job = poll_response.json()
        status = job.get("status")

        if status == "completed":
            progress.progress(100, text="Speaker-separated transcription complete.")
            utterances = job.get("utterances") or []
            if utterances:
                lines = []
                for utterance in utterances:
                    speaker = utterance.get("speaker") or "?"
                    start = float(utterance.get("start") or 0) / 1000
                    end = float(utterance.get("end") or 0) / 1000
                    text = (utterance.get("text") or "").strip()
                    if text:
                        lines.append(
                            f"[Speaker {speaker}] [{start:0.1f}s–{end:0.1f}s]: {text}"
                        )
                transcript_text = "\n".join(lines)
            else:
                transcript_text = job.get("text") or ""

            if not transcript_text.strip():
                raise RuntimeError("The service completed, but no speech could be transcribed.")
            language = job.get("language_code") or "automatically detected"
            if language_choice == "bn":
                romanized = get_openai_client().responses.create(
                    model="gpt-4.1-mini",
                    instructions=(
                        "You are a Bengali-to-Roman transliterator. Convert Bengali-script speech "
                        "into natural Bengali written with English/Roman letters (Banglish). "
                        "Do not translate, summarize, correct, or rewrite the speech. Preserve "
                        "the exact meaning, colloquial wording, repetitions, speaker labels, "
                        "timestamps, punctuation, and line breaks. Keep labels such as [Speaker A] "
                        "and timestamps unchanged. Output only the transliterated transcript."
                    ),
                    input=transcript_text,
                    store=False
                )
                transcript_text = romanized.output_text.strip()
                if not transcript_text:
                    raise RuntimeError("Roman-letter conversion returned an empty transcript.")
                return transcript_text, f"AssemblyAI · Bengali · Roman letters", True
            return transcript_text, f"AssemblyAI · {language}", True

        if status == "error":
            raise RuntimeError(job.get("error") or "AssemblyAI could not process this recording.")

        progress.progress(
            min(95, int((attempt + 1) / 200 * 95)),
            text="Transcribing audio and identifying speaker turns..."
        )
        time.sleep(3)

    raise TimeoutError("Transcription is taking longer than expected. Please try again with a shorter recording.")


def transcribe_recording(file_name, file_bytes, content_type, use_speaker_labels, language_choice):
    if use_speaker_labels:
        return transcribe_with_speakers(file_bytes, language_choice)
    return transcribe_with_openai(file_name, file_bytes, content_type)


def derive_speaker_metrics(transcript_text):
    """Derive cautious, transcript-based participation metrics."""
    rows = []
    pattern = re.compile(r"^\[Speaker\s+([^\]]+)\]\s+\[(\d+(?:\.\d+)?)s[–-](\d+(?:\.\d+)?)s\]:\s*(.*)$", re.IGNORECASE)
    for line in transcript_text.splitlines():
        match = pattern.match(line.strip())
        if match:
            speaker, start, end, words = match.groups()
            rows.append({"speaker": f"Speaker {speaker.strip()}", "start": float(start), "end": float(end), "text": words.strip()})
    if rows:
        totals, turns = {}, {}
        for row in rows:
            speaker = row["speaker"]
            totals[speaker] = totals.get(speaker, 0.0) + max(0.0, row["end"] - row["start"])
            turns[speaker] = turns.get(speaker, 0) + 1
        return {"labels": list(totals), "speaking_seconds": totals, "turns": turns, "method": "Measured from speaker-labelled timestamps"}
    fallback = re.compile(r"^\[Speaker\s+([^\]]+)\]:\s*(.*)$", re.IGNORECASE)
    totals, turns = {}, {}
    for line in transcript_text.splitlines():
        match = fallback.match(line.strip())
        if match:
            speaker, words = match.groups()
            speaker = f"Speaker {speaker.strip()}"
            totals[speaker] = totals.get(speaker, 0) + len(words.split())
            turns[speaker] = turns.get(speaker, 0) + 1
    if totals:
        return {"labels": list(totals), "speaking_seconds": totals, "turns": turns, "method": "Approximate word counts (timestamps unavailable)"}
    return None


def create_visual_lab_insights(client, transcript_text):
    prompt = f"""
Return ONLY valid JSON with this shape:
{{
 "timeline":[{{"position":"opening/middle/ending or turn reference","topic":"short label","event":"observable development","evidence":"exact brief quote"}}],
 "topic_links":[{{"from":"topic","to":"topic","relationship":"shift|return|related"}}],
 "language_trends":[{{"segment":"opening|middle|ending","questions":0,"agreement_cues":0,"disagreement_cues":0,"emotional_wording":0}}]
}}
Maximum 6 timeline entries and 6 links. Use transcript order. Do not invent timestamps.
Count visible textual cues only; emotional_wording means explicit emotion words, not inferred emotion.
Counts are rough indicators, not psychological measurements. Use 0 for absent categories.
Evidence quotes must be verbatim and brief.
TRANSCRIPT:
{transcript_text[:18000]}
"""
    result = client.responses.create(
        model="gpt-4.1-mini",
        instructions="Extract conservative, evidence-grounded conversation structure. Output valid JSON only.",
        input=prompt,
        store=False
    )
    data = json.loads((result.output_text or "").strip())
    if not isinstance(data, dict):
        raise ValueError("Visual data was not a JSON object.")
    return data


def render_visual_lab(transcript_text, client):
    st.markdown("---")
    st.markdown("## 📊 Conversation Dynamics Visual Lab")
    st.caption("Participation metrics are transcript-derived. Topic and language patterns are AI-assisted text estimates, not measurements of inner emotion.")
    metrics = derive_speaker_metrics(transcript_text)
    if metrics:
        st.markdown("### Speaker participation")
        st.caption(metrics["method"])
        left, right = st.columns(2)
        with left:
            st.write("**Speaking contribution**")
            st.bar_chart(metrics["speaking_seconds"])
        with right:
            st.write("**Number of turns**")
            st.bar_chart(metrics["turns"])
        if metrics["method"].startswith("Measured"):
            total = sum(metrics["speaking_seconds"].values())
            if total:
                st.write("Speaking-time share: " + " · ".join(f"{name}: {round(value / total * 100, 1)}%" for name, value in metrics["speaking_seconds"].items()))
        else:
            st.caption("Word counts are only a rough proxy for participation, not speaking time.")
    else:
        st.info("Speaker participation charts need speaker-labelled transcript lines. Enable speaker separation or add labels such as [Speaker A]:.")
    if len(transcript_text.strip()) < 80:
        st.info("The transcript is too short for a meaningful topic and language-trend map.")
        return
    try:
        with st.spinner("Building topic and language-signal visualisations..."):
            visual = create_visual_lab_insights(client, transcript_text)
        timeline = visual.get("timeline") or []
        if timeline:
            st.markdown("### Conversation timeline")
            for i, item in enumerate(timeline, 1):
                st.markdown(f"**{i}. {item.get('position', 'Transcript')} — {item.get('topic', 'Topic')}**")
                st.write(item.get("event", ""))
                if item.get("evidence"):
                    st.caption(f"Evidence: “{item['evidence']}”")
        links = visual.get("topic_links") or []
        if links:
            st.markdown("### Topic relationship map")
            for item in links:
                st.markdown(f"**{item.get('from', 'Topic')}** → **{item.get('to', 'Topic')}** ({item.get('relationship', 'related')})")
        trends = visual.get("language_trends") or []
        if trends:
            st.markdown("### Language-signal trends")
            st.caption("Counts of visible textual cues by segment; these do not measure actual emotional states.")
            segments = [str(item.get("segment", f"Segment {i+1}")) for i, item in enumerate(trends)]
            series = {}
            for key, label in (("questions", "Questions"), ("agreement_cues", "Agreement cues"), ("disagreement_cues", "Disagreement cues"), ("emotional_wording", "Explicit emotion words")):
                series[label] = {segments[i]: max(0, int(item.get(key, 0) or 0)) for i, item in enumerate(trends)}
            if any(any(values.values()) for values in series.values()):
                st.line_chart(series)
            st.dataframe([{"Segment": segments[i], **{label: values[segments[i]] for label, values in series.items()}} for i in range(len(segments))], use_container_width=True, hide_index=True)
        appendix = ["CONVERSATION DYNAMICS VISUAL LAB"]
        if metrics:
            appendix.append(f"Participation method: {metrics['method']}")
            for speaker in metrics["labels"]:
                unit = "seconds" if metrics["method"].startswith("Measured") else "words"
                appendix.append(f"{speaker}: {metrics['turns'].get(speaker, 0)} turns; {metrics['speaking_seconds'].get(speaker, 0)} {unit}.")
        for item in timeline:
            appendix.append(f"Timeline — {item.get('position', 'Transcript')}: {item.get('topic', 'Topic')}. {item.get('event', '')} Evidence: {item.get('evidence', '')}")
        for item in links:
            appendix.append(f"Topic connection — {item.get('from', 'Topic')} to {item.get('to', 'Topic')}: {item.get('relationship', 'related')}.")
        for item in trends:
            appendix.append(f"Language cues — {item.get('segment', 'Segment')}: questions {item.get('questions', 0)}, agreement {item.get('agreement_cues', 0)}, disagreement {item.get('disagreement_cues', 0)}, explicit emotion words {item.get('emotional_wording', 0)}.")
        st.session_state["visual_lab_appendix"] = "\n".join(appendix)
        st.success("Visual Lab generated.")
    except Exception as error:
        st.warning("The main analysis is ready, but the Visual Lab could not be generated this time.")
        st.caption(str(error)[:300])




st.markdown("# 🧠 CONVERSA AI")
st.caption("THE HUMAN CONVERSATION INTELLIGENCE LAB")
st.markdown("---")

if st.button("🗑 CLEAR SESSION", use_container_width=True):
    for key in (
        "transcript", "latest", "context", "audio_recording",
        "uploaded_recording", "analysis_result", "transcription_provider",
        "speaker_labels_used", "analysis_result", "analysis_depth_result", "visual_lab_appendix"
    ):
        st.session_state.pop(key, None)
    st.rerun()

st.markdown("### 🎙️ Record or upload a conversation")
st.write("Use your microphone for a new recording, or upload an existing recording from your device.")

assemblyai_available = "ASSEMBLYAI_API_KEY" in st.secrets
if assemblyai_available:
    use_speaker_labels = st.checkbox(
        "Enable automatic speaker separation (send audio to AssemblyAI)",
        value=False,
        help="AssemblyAI will process the audio, detect speaker turns and return timestamps. Speaker labels such as A and B do not identify real-world people."
    )
    transcription_language = st.selectbox(
        "Transcription language",
        options=[
            "Bengali (বাংলা)",
            "English",
            "Hindi",
            "Auto-detect"
        ],
        index=0,
        help="Choose the language actually spoken. Bengali speech will be shown in English/Roman letters."
    )
    language_codes = {
        "Bengali (বাংলা)": "bn",
        "English": "en",
        "Hindi": "hi",
        "Auto-detect": "Auto-detect"
    }
    language_choice = language_codes[transcription_language]
    st.caption(
        "When Bengali is selected, the app pins recognition to Bengali, then displays the Bengali words "
        "using English/Roman letters (Banglish). This is transliteration, not translation."
    )
else:
    use_speaker_labels = False
    language_choice = "bn"
    st.info(
        "Speaker separation is not active yet. Add ASSEMBLYAI_API_KEY to Streamlit Secrets "
        "to enable it. OpenAI transcription will continue to work."
    )


def save_transcription(result):
    transcript_text, provider, has_speakers = result
    st.session_state["transcript"] = transcript_text
    st.session_state["transcription_provider"] = provider
    st.session_state["speaker_labels_used"] = has_speakers


with st.expander("🎙️ Record a new conversation", expanded=True):
    st.info(
        "Select the microphone control, allow browser microphone access, "
        "record your conversation, and stop when finished."
    )
    recording = st.audio_input(
        "Record using your microphone",
        sample_rate=16000,
        key="audio_recording"
    )
    if recording is not None:
        st.audio(recording)
        if st.button("✦ TRANSCRIBE MICROPHONE RECORDING", use_container_width=True):
            try:
                with st.spinner("Transcribing your recording..."):
                    result = transcribe_recording(
                        recording.name or "microphone-recording.wav",
                        recording.getvalue(),
                        recording.type or "audio/wav",
                        use_speaker_labels,
                        language_choice
                    )
                save_transcription(result)
                st.success("Transcription ready. Review and edit it below.")
                st.rerun()
            except KeyError:
                st.error("An API key is missing from Streamlit Secrets. Check OPENAI_API_KEY and ASSEMBLYAI_API_KEY.")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error("Transcription failed. Check the selected provider's API access and try again.")
                st.caption(str(e))

with st.expander("📁 Upload an existing recording", expanded=True):
    uploaded = st.file_uploader(
        "Choose an audio or video file",
        type=SUPPORTED_FORMATS,
        key="uploaded_recording",
        help="Supported formats: FLAC, MP3, MP4, MPEG, MPGA, M4A, OGG, WAV and WEBM. Maximum size: 25 MB."
    )
    if uploaded is not None:
        file_size_mb = len(uploaded.getvalue()) / (1024 * 1024)
        st.caption(f"Selected: {uploaded.name} · {file_size_mb:.2f} MB")
        st.audio(uploaded)
        if len(uploaded.getvalue()) > MAX_AUDIO_BYTES:
            st.error("This file exceeds the 25 MB transcription limit. Please compress it or choose a shorter recording.")
        elif st.button("✦ TRANSCRIBE UPLOADED RECORDING", use_container_width=True):
            try:
                with st.spinner("Transcribing the uploaded recording..."):
                    result = transcribe_recording(
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type,
                        use_speaker_labels,
                        language_choice
                    )
                save_transcription(result)
                st.success("Transcription ready. Review and edit it below.")
                st.rerun()
            except KeyError:
                st.error("An API key is missing from Streamlit Secrets. Check OPENAI_API_KEY and ASSEMBLYAI_API_KEY.")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error("Transcription failed. Check the selected provider's API access and try again.")
                st.caption(str(e))

if st.session_state.get("transcription_provider"):
    st.caption(f"Last transcription provider: {st.session_state['transcription_provider']}")
    if st.session_state.get("speaker_labels_used"):
        st.success("Speaker turns and timestamps are included. Speaker A/B labels are anonymous voice clusters, not verified identities.")

st.caption(
    "The app does not save uploaded audio to a permanent database or recording folder. "
    "Audio is sent only to the selected transcription provider."
)

st.markdown("---")
st.markdown("### 🎧 Conversation Intelligence")

transcript = st.text_area(
    "Conversation transcript",
    key="transcript",
    placeholder=(
        '[Speaker A]: "People like you cannot handle this."\n'
        '[Speaker B]: "Why do you think that?"\n'
        '[Speaker A]: "I am just being realistic."'
    ),
    height=260
)

latest = st.text_input(
    "Latest statement to analyse (optional)",
    key="latest",
    placeholder="Enter the most recent thing someone said..."
)

context = st.text_input(
    "Situation (optional)",
    key="context",
    placeholder="Business meeting, negotiation, dinner, disagreement..."
)

mode = st.selectbox(
    "Choose intelligence mode",
    [
        "Strategic Intelligence",
        "Psychological Analysis",
        "Witty Comeback",
        "Diplomatic Response",
        "Assertive Response",
        "Humour and Wit",
        "Negotiation Strategy",
        "Socratic Questioning",
        "Empathetic Response"
    ]
)

analysis_depth = st.selectbox(
    "Analysis depth",
    ["Quick Review", "Deep Analysis", "Research Report"],
    index=1,
    help="Quick Review gives concise advice. Deep Analysis examines the conversation in detail. Research Report produces a structured evidence-led report."
)

st.markdown("### 🎯 Response preferences")
tone = st.selectbox(
    "How should your response sound?",
    [
        "Intelligent and composed",
        "Sharp and witty",
        "Calm and diplomatic",
        "Confident and assertive",
        "Humorous and charming",
        "Thought-provoking"
    ]
)

if st.button("✦ ANALYSE CONVERSATION", use_container_width=True):
    if not transcript.strip() and not latest.strip():
        st.warning("Please record, upload or enter a conversation first.")
    else:
        try:
            client = get_openai_client()
            if analysis_depth == "Quick Review":
                prompt = f"""
CONVERSATION:
{transcript}

LATEST STATEMENT:
{latest}

SITUATION:
{context or "Not specified"}

SELECTED MODE: {mode}
PREFERRED TONE: {tone}

Analyse the latest statement. Identify likely intention, possible emotional signals,
what is explicit versus inferred, alternative explanations, conversational dynamics,
and the best next move.

Provide BEST RESPONSE, WITTY RESPONSE, INTELLIGENT QUESTION and STRATEGIC ADVICE.
Every suggested spoken response must be under 15 words.
Never diagnose, claim to read someone's mind, or present an inference as fact.
"""
            else:
                report_style = "a detailed, practical deep analysis" if analysis_depth == "Deep Analysis" else "a comprehensive research-style report"
                prompt = f"""
You are CONVERSA AI, producing {report_style} from the supplied conversation.

CONVERSATION TRANSCRIPT:
{transcript}

LATEST STATEMENT (if supplied):
{latest or "Not supplied"}

SITUATION / CONTEXT:
{context or "Not specified"}

SELECTED ADVISORY MODE: {mode}
PREFERRED RESPONSE TONE: {tone}

Produce a structured report with these sections:

1. EXECUTIVE SUMMARY — subject, central tension, key developments and main takeaway.
2. CONVERSATION MAP — topics, turning points, requests, disagreements, agreements and open questions.
3. EMOTIONAL SIGNAL TIMELINE — chronological entries with timestamp or transcript position,
speaker, observed wording, possible emotional signal, confidence (low/medium/high), and
a plausible alternative explanation. If timestamps are absent, do not invent them.
4. SPEAKER-WISE COMMUNICATION PATTERNS — patterns in this conversation only, such as
directness, questioning, listening, hedging, emotional language, topic shifts and cooperation.
Support each observation with quotations. Do not infer stable personality or character.
5. POSSIBLE INTENTIONS AND TACTICS — only plausible interpretations supported by wording.
For each, give evidence, confidence, alternatives and what context is missing. Describe
observable behaviour rather than casually labelling someone manipulative.
6. CONTRADICTIONS AND REASONING — identify actual inconsistencies or reasoning errors
only when supported by quoted passages. Distinguish contradiction from ambiguity or
a change of mind. If none are clear, say so.
7. INTERACTION DYNAMICS — reciprocity, turn-taking, topic control, escalation/de-escalation
and agreement. Claim interruptions only when transcript evidence establishes them.
8. EVIDENCE AND UNCERTAINTY — distinguish EXPLICIT statements, INFERENCE and SPECULATION.
Attach confidence and alternative explanations to interpretations.
9. PRACTICAL RECOMMENDATIONS — what to clarify, what to avoid, useful next steps,
one natural suggested response and one thoughtful question, adapted to the selected mode.
10. EMOTIONAL PATTERN COMPARISON — compare each speaker's observable emotional
language across the conversation. Note shifts, triggers in the surrounding exchange,
and whether signals are explicit or inferred. Do not equate wording with a verified
inner emotional state; include alternative explanations and confidence.

11. INFLUENCE AND PERSUASION — identify evidence-backed techniques such as reasoning,
reassurance, bargaining, social pressure, guilt framing, appeals to urgency or authority,
and requests for commitment. Quote the relevant wording, explain its possible function,
and distinguish ordinary persuasion from coercive or manipulative behaviour. Do not
apply labels without clear evidence.

12. TRUST-RELATED BEHAVIOURS AND RECIPROCITY — examine observable indicators such as
answering questions, acknowledging concerns, sharing relevant information, keeping
commitments stated in the conversation, mutual curiosity and cooperative problem-solving.
Compare contributions fairly. State clearly that trust itself cannot be measured or
confirmed from a transcript.

13. UNRESOLVED OR POSSIBLY AVOIDED ISSUES — list questions left unanswered, topics
repeatedly redirected, concerns acknowledged but not addressed, and ambiguities that
need clarification. Do not infer secret motives or assume deliberate avoidance; give
benign alternative explanations.

14. CONVERSATION EVOLUTION — describe the opening, development, significant turning
points and ending. Explain how the topic, tone expressed in wording, positions or
cooperation changed. Use supplied timestamps where available; otherwise cite transcript
positions or short exact quotations without inventing timestamps.

15. PRIORITISED ACTIONABLE INTELLIGENCE — rank the most important findings by practical
importance. For each, state the evidence, why it matters, a recommended next action,
and a useful clarifying question. Finish with a concise next-step plan and a suggested
response suited to the selected advisory mode.

16. EVIDENCE REGISTER — number the most important analytical claims. For each,
include an exact supporting quotation (verbatim), speaker label if present, timestamp
or transcript position if available, whether EXPLICIT or INFERENCE, confidence
(high/medium/low), and a reasonable alternative explanation. If no direct supporting
quote exists, mark the claim context-dependent. Never fabricate quotes, labels or times.

17. CONFIDENCE AND UNCERTAINTY MATRIX — group findings into HIGHER SUPPORT (direct,
unambiguous transcript evidence), MODERATE SUPPORT (reasonable interpretation with
alternatives), and LOW SUPPORT / SPECULATIVE (limited or ambiguous evidence). State
what evidence would strengthen or weaken each important interpretation. Confidence
refers to support in this transcript, not certainty about private mental states.

18. LIMITATIONS — private thoughts, true motives, identity, diagnosis, omitted context
and vocal/acoustic cues cannot be established from transcript text alone.

Safeguards:
- Analyse only the supplied transcript and context. Quote accurately; never invent evidence.
- Do not diagnose, mind-read, assign clinical labels or claim stable personality traits.
- No claims about vocal emotion: this analysis receives transcript text, not acoustic cues.
- Speaker labels are anonymous voice clusters, not verified identities.
- Be fair to every speaker and include reasonable alternative explanations.
- Short or ambiguous transcripts require appropriately limited conclusions.
"""

            with st.spinner("🧠 Analysing conversational dynamics..."):
                response = client.responses.create(
                    model="gpt-4.1-mini",
                    instructions=(
                        "You are CONVERSA AI, a careful evidence-led conversation analyst "
                        "and conversational strategist. Distinguish explicit evidence from "
                        "inference and speculation; never diagnose or claim access to private thoughts."
                    ),
                    input=prompt,
                    store=False
                )

            st.markdown("---")
            st.markdown("## 🧠 CONVERSA AI Analysis")
            st.caption(f"Analysis depth: {analysis_depth} · Evidence-led transcript analysis")
            st.markdown(response.output_text)
            st.session_state["analysis_result"] = response.output_text
            st.session_state["analysis_depth_result"] = analysis_depth
            st.session_state.pop("visual_lab_appendix", None)
            if analysis_depth in ("Deep Analysis", "Research Report"):
                render_visual_lab(transcript, client)
            st.success("Analysis completed.")

        except KeyError:
            st.error("OpenAI API key is not configured in Streamlit Secrets.")
        except Exception as e:
            st.error("AI connection error. Check your connection and OpenAI API account.")
            st.caption(str(e))

if st.session_state.get("analysis_result"):
    st.markdown("---")
    st.markdown("### 📄 Export your analysis")
    st.caption("Generate a printable PDF in memory. CONVERSA AI does not save the report.")
    try:
        pdf_data = build_report_pdf(
            st.session_state["analysis_result"],
            st.session_state.get("analysis_depth_result", "Analysis"),
            st.session_state.get("context", ""),
            st.session_state.get("visual_lab_appendix")
        )
        st.download_button(
            "⬇️ DOWNLOAD ANALYSIS AS PDF",
            data=pdf_data,
            file_name="conversa_ai_analysis_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    except Exception as pdf_error:
        st.error("The PDF could not be generated in this session.")
        st.caption(str(pdf_error))

st.markdown("---")
st.markdown("### 🔐 Privacy & limitations")
st.caption(
    "The app does not write recordings or conversation history to a database or file. "
    "The current recording and transcript exist temporarily in the active app session. "
    "If speaker separation is enabled, audio is sent to AssemblyAI; otherwise audio is sent "
    "to OpenAI for transcription. Text is sent to OpenAI for analysis. Provider retention "
    "policies still apply. Speaker labels are estimates, not verified identities. "
    "Only upload conversations you are authorised to share, and obtain other participants' "
    "consent where required."
)
st.caption("CONVERSA AI · PRIVATE SESSION MODE · BUILT & OWNED BY NILANJANC")
