
import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="CONVERSA AI",
    page_icon="🧠",
    layout="centered"
)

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

st.markdown("# 🧠 CONVERSA AI")
st.caption("YOUR PERSONAL SOCIAL INTELLIGENCE ENGINE")
st.markdown("---")

st.markdown("### 🎧 Conversation Intelligence")
st.info(
    "Enter the conversation or the latest statement. "
    "Live microphone integration is coming next."
)

transcript = st.text_area(
    "Conversation transcript",
    placeholder=(
        '[Speaker A]: "People like you cannot handle this."\n'
        '[User]: "Why do you think that?"\n'
        '[Speaker A]: "I am just being realistic."'
    ),
    height=190
)

latest = st.text_input(
    "Latest statement to analyse (optional)",
    placeholder="Enter the most recent thing someone said..."
)

context = st.text_input(
    "Situation (optional)",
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
        st.warning("Please enter a conversation first.")

    else:
        try:
            api_key = st.secrets["OPENAI_API_KEY"]
            client = OpenAI(api_key=api_key)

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

Analyse the latest speaker's statement.

Act as an expert conversational strategist,
behavioural analyst and social intelligence advisor.

Identify:
1. The likely conversational intention.
2. Possible psychological tactics or emotional signals.
3. Whether the interpretation is certain or speculative.
4. The power dynamics and conversational context.
5. The best strategic response.

Then provide:

BEST RESPONSE:
A natural spoken reply.

WITTY RESPONSE:
A clever, memorable comeback.

INTELLIGENT QUESTION:
A thought-provoking question.

STRATEGIC ADVICE:
What to do and what to avoid.

RULES:
- Every suggested spoken response must be under 15 words.
- Never sound robotic.
- Avoid unnecessary aggression.
- Be psychologically insightful.
- Do not pretend to read minds.
- Distinguish evidence from speculation.
- Adapt to the selected mode and tone.
- Prioritise emotional intelligence and composure.
"""

            with st.spinner("🧠 Analysing conversational dynamics..."):

                response = client.responses.create(
                    model="gpt-4.1-mini",
                    instructions=(
                        "You are CONVERSA AI, an exceptionally "
                        "intelligent conversational strategist. "
                        "Give concise, practical, psychologically "
                        "careful and socially intelligent advice."
                    ),
                    input=prompt,
                    store=False
                )

            st.markdown("---")
            st.markdown("## 🧠 Your AI Advisor")
            st.markdown(response.output_text)

            st.success("Analysis completed.")

        except KeyError:
            st.error(
                "OpenAI API key is not configured. "
                "Add OPENAI_API_KEY in Streamlit Secrets."
            )

        except Exception as e:
            st.error("AI connection error.")
            st.caption(str(e))

st.markdown("---")

st.markdown("### 🔐 Privacy")

st.caption(
    "No conversation history is intentionally saved by this app. "
    "Conversation text is processed in memory and sent to OpenAI "
    "for analysis. API provider retention policies still apply."
)

if st.button("🗑 CLEAR CONVERSATION", use_container_width=True):
    st.rerun()

st.caption("CONVERSA AI · PRIVATE SESSION MODE")

