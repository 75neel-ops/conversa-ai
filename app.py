import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="CONVERSA AI",
    page_icon="🧠",
    layout="centered"
)

MAX_AUDIO_BYTES = 25 * 1024 * 1024
SUPPORTED_FORMATS = ["flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"]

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


def transcribe_audio(file_name, file_bytes, content_type=None):
    """Transcribe an in-memory audio file. Nothing is written to app storage."""
    if len(file_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("This file is larger than 25 MB. Please compress it or upload a shorter recording.")

    audio_file = (
        file_name,
        file_bytes,
        content_type or "application/octet-stream"
    )
    client = get_openai_client()
    return client.audio.transcriptions.create(
        model="gpt-transcribe",
        file=audio_file
    )


st.markdown("# 🧠 CONVERSA AI")
st.caption("THE HUMAN CONVERSATION INTELLIGENCE LAB")
st.markdown("---")

# Clear the current in-memory session before creating the widgets.
if st.button("🗑 CLEAR SESSION", use_container_width=True):
    for key in (
        "transcript", "latest", "context", "audio_recording",
        "uploaded_recording", "analysis_result"
    ):
        st.session_state.pop(key, None)
    st.rerun()

st.markdown("### 🎙️ Record or upload a conversation")
st.write("Use your microphone for a new recording, or upload an existing recording from your device.")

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
                    result = transcribe_audio(
                        recording.name or "microphone-recording.wav",
                        recording.getvalue(),
                        recording.type or "audio/wav"
                    )
                st.session_state["transcript"] = result.text
                st.success("Transcription ready. Review and edit it below.")
                st.rerun()
            except KeyError:
                st.error("OpenAI API key is missing from Streamlit Secrets.")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error("Transcription failed. Check your connection and OpenAI API access.")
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
                    result = transcribe_audio(
                        uploaded.name,
                        uploaded.getvalue(),
                        uploaded.type
                    )
                st.session_state["transcript"] = result.text
                st.success("Transcription ready. Review and edit it below.")
                st.rerun()
            except KeyError:
                st.error("OpenAI API key is missing from Streamlit Secrets.")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error("Transcription failed. Check your connection and OpenAI API access.")
                st.caption(str(e))

st.caption(
    "Recordings are processed in memory and sent to OpenAI for transcription. "
    "This app does not save uploaded audio to a permanent database or recording folder."
)
st.caption(
    "This version does not yet identify individual speakers. A conversation may be "
    "transcribed as continuous text; speaker separation is planned for a later phase."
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
    height=220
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
            prompt = f"""
CONVERSATION:
{transcript}

LATEST STATEMENT:
{latest}

SITUATION:
{context or "Not specified"}

SELECTED MODE:
{mode}

PREFERRED TONE:
{tone}

Act as an expert conversational strategist, behavioural analyst
and social intelligence advisor.

Analyse the latest statement. Identify:
1. The likely conversational intention, distinguishing evidence from inference.
2. Possible emotional signals or conversational tactics, without claiming certainty.
3. What is known, what is uncertain, and alternative explanations.
4. The conversational dynamics and relevant context.
5. The best next move.

Then provide:
BEST RESPONSE: A natural spoken reply.
WITTY RESPONSE: A clever, memorable comeback.
INTELLIGENT QUESTION: A thoughtful question.
STRATEGIC ADVICE: What to do and what to avoid.

Rules:
- Every suggested spoken response must be under 15 words.
- Sound natural, sharp, composed and human.
- Avoid unnecessary aggression.
- Never diagnose or claim to read someone's mind.
- Adapt to the selected mode and tone.
- Prioritise emotional intelligence and composure.
"""
            with st.spinner("🧠 Analysing conversational dynamics..."):
                response = client.responses.create(
                    model="gpt-4.1-mini",
                    instructions=(
                        "You are CONVERSA AI, an exceptionally intelligent "
                        "conversational strategist. Give concise, practical, "
                        "psychologically careful and socially intelligent advice."
                    ),
                    input=prompt,
                    store=False
                )

            st.markdown("---")
            st.markdown("## 🧠 Your AI Advisor")
            st.markdown(response.output_text)
            st.success("Analysis completed.")

        except KeyError:
            st.error("OpenAI API key is not configured in Streamlit Secrets.")
        except Exception as e:
            st.error("AI connection error. Check your connection and API account.")
            st.caption(str(e))

st.markdown("---")
st.markdown("### 🔐 Privacy & limitations")
st.caption(
    "The app does not write recordings or conversation history to a database or file. "
    "The current recording and transcript exist temporarily in the active app session. "
    "Audio is sent to OpenAI for transcription and text is sent for analysis. "
    "OpenAI API data-retention policies still apply. Only upload conversations you are "
    "authorised to share, and obtain the other participants' consent where required."
)
st.caption("CONVERSA AI · PRIVATE SESSION MODE · BUILT & OWNED BY NILANJANC")
