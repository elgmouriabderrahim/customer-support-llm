from __future__ import annotations

import html
import json
import os
import re
import time
from datetime import datetime
from typing import Callable

import streamlit as st
from openai import OpenAI


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

COMPANY_NAME = "ShopEase"

ACCENT = "#1456D9"
ACCENT_DARK = "#0F43A8"
ACCENT_LIGHT = "#EEF3FF"

TEMPERATURE = 0.3
TOP_P = 0.9
MAX_NEW_TOKENS = 192

# Number of previous messages sent to the model.
# Six messages = approximately three user/assistant exchanges.
CONTEXT_MESSAGES = 6

VLLM_API_URL = "http://vllm:8005/v1"
VLLM_API_KEY = "support-bot-key"
VLLM_MODEL_NAME = "customer-support-chatbot"

VLLM_TIMEOUT = float(os.getenv("VLLM_TIMEOUT", "600"))

GREETING = (
    f"Hello, and welcome to {COMPANY_NAME} support. I'm the virtual assistant. "
    "I can help you with orders, payments, refunds, deliveries and your account. "
    "How can I help you today?"
)

SYSTEM_PROMPT = (
    "You are a helpful and polite customer support assistant for an online store. "
    "You help customers with orders, payments, refunds, deliveries and account management. "
    "Answer clearly and concisely."
)

QUICK_REPLIES = [
    ("Track my order", "How can I track my order?"),
    ("Payment problem", "My payment was declined, what should I do?"),
    ("Request a refund", "I want to request a refund for my order."),
    ("Reset password", "I forgot my password, how can I reset it?"),
]


# =============================================================================
# 2. VLLM CLIENT
# =============================================================================

@st.cache_resource
def get_vllm_client():
    return OpenAI(
        base_url=VLLM_API_URL,
        api_key=VLLM_API_KEY,
        timeout=VLLM_TIMEOUT,
    )


def check_vllm_connection():
    """Check whether the vLLM server is reachable and serving a model."""
    try:
        client = get_vllm_client()
        models = client.models.list()

        available_models = [model.id for model in models.data]

        if VLLM_MODEL_NAME not in available_models:
            raise RuntimeError(
                f"Model '{VLLM_MODEL_NAME}' is not available. "
                f"Available models: {available_models}"
            )

        return True, None

    except Exception as exc:
        return False, str(exc)


def generate_reply(
    conversation: list[dict],
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
) -> str:
    """Generate an answer through the vLLM OpenAI-compatible API."""

    client = get_vllm_client()

    response = client.chat.completions.create(
        model=VLLM_MODEL_NAME,
        messages=conversation,
        max_tokens=max_new_tokens,
        temperature=temperature,
        top_p=TOP_P,
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError("The vLLM server returned an empty response.")

    return answer.strip()


# =============================================================================
# 3. CONVERSATION HELPERS
# =============================================================================

def clean_messages(messages: list[dict]) -> list[dict]:
    """Keep only the fields accepted by the chat-completions API."""

    cleaned = []

    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if role not in {"user", "assistant"}:
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        cleaned.append({
            "role": role,
            "content": content,
        })

    return cleaned


def build_conversation(
    system_prompt: str,
    messages: list[dict],
    max_messages: int = CONTEXT_MESSAGES,
) -> list[dict]:
    """
    Build the model conversation.

    Always include the latest user message.
    Keep previous user/assistant messages in their original order.
    Never start the history with an assistant message.
    """

    history = clean_messages(messages)

    # Keep the latest messages, including the new user message.
    history = history[-max_messages:]

    # Remove incomplete leading assistant messages.
    while history and history[0]["role"] != "user":
        history.pop(0)

    return [
        {"role": "system", "content": system_prompt},
        *history,
    ]


def export_json(messages: list[dict]) -> str:
    return json.dumps(
        {
            "exported": datetime.now().isoformat(timespec="seconds"),
            "messages": clean_messages(messages),
        },
        ensure_ascii=False,
        indent=2,
    )


def export_markdown(messages: list[dict]) -> str:
    lines = [
        f"# {COMPANY_NAME} support conversation",
        f"_Exported {datetime.now():%Y-%m-%d %H:%M}_",
        "",
    ]

    for message in messages:
        speaker = (
            "Customer"
            if message["role"] == "user"
            else "Assistant"
        )

        lines.extend([
            f"**{speaker}** ({message.get('time', '')}): "
            f"{message['content']}",
            "",
        ])

    return "\n".join(lines)


# =============================================================================
# 4. STYLING
# =============================================================================

CSS = f"""
<style>
:root {{
    --accent: {ACCENT};
    --accent-dark: {ACCENT_DARK};
    --accent-light: {ACCENT_LIGHT};
    --ink: #1F2937;
    --muted: #6B7280;
    --faint: #9CA3AF;
    --line: #E5E7EB;
    --bot: #F3F4F6;
}}

html, body, .stApp, [data-testid="stAppViewContainer"] {{
    background: #FFFFFF;
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 "Helvetica Neue", Arial, sans-serif;
}}

/* Hide Streamlit chrome without hiding the sidebar toggle inside stToolbar */
#MainMenu, footer, [data-testid="stDeployButton"],
[data-testid="stDecoration"] {{
    display: none !important;
}}
[data-testid="stHeader"], [data-testid="stToolbar"] {{
    background: transparent !important;
    pointer-events: none !important;
}}
[data-testid="stHeader"] button,
[data-testid="stToolbar"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    pointer-events: auto !important;
}}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    display: inline-flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    background-color: #FFFFFF !important;
    border: 1px solid var(--line) !important;
    border-radius: 8px !important;
    color: var(--ink) !important;
}}
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg {{
    color: var(--ink) !important;
}}

.block-container {{
    max-width: 760px;
    padding: 1.2rem 1rem 7rem 1rem;
}}
[data-testid="stBottomBlockContainer"] {{
    max-width: 760px;
    padding-bottom: 1rem;
}}
[data-testid="stBottom"] > div {{
    background: #FFFFFF;
}}

/* Header */
.logo {{
    width: 42px;
    height: 42px;
    border-radius: 10px;
    background: var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.topbar {{
    display: flex;
    align-items: center;
    gap: 12px;
}}
.topbar-title {{
    font-size: 1.02rem;
    font-weight: 600;
    line-height: 1.25;
    color: var(--ink);
}}
.topbar-status {{
    font-size: 0.8rem;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 6px;
    margin-top: 1px;
}}
.dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22A559;
    display: inline-block;
}}
.rule {{
    border-bottom: 1px solid var(--line);
    margin: 0.6rem 0 0.4rem 0;
}}
.notice {{
    text-align: center;
    font-size: 0.74rem;
    color: var(--faint);
    margin: 0.2rem 0 0.8rem 0;
}}
.day {{
    text-align: center;
    font-size: 0.74rem;
    color: var(--faint);
    margin: 0.6rem 0 0.9rem 0;
}}

/* Chat messages */
.msg {{
    display: flex;
    align-items: flex-end;
    gap: 8px;
    margin: 0.3rem 0 0.9rem 0;
}}
.msg.user {{
    justify-content: flex-end;
}}
.msg .col {{
    display: flex;
    flex-direction: column;
    max-width: 78%;
}}
.msg.user .col {{
    align-items: flex-end;
}}
.avatar {{
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 18px;
}}
.bubble {{
    padding: 0.62rem 0.9rem;
    font-size: 0.95rem;
    line-height: 1.5;
    word-wrap: break-word;
    overflow-wrap: anywhere;
}}
.msg.bot .bubble {{
    background: var(--bot);
    color: var(--ink);
    border-radius: 16px 16px 16px 4px;
}}
.msg.user .bubble {{
    background: var(--accent);
    color: #FFFFFF;
    border-radius: 16px 16px 4px 16px;
}}
.time {{
    font-size: 0.7rem;
    color: var(--faint);
    margin-top: 3px;
    padding: 0 4px;
}}

/* Waiting indicator */
.typing {{
    display: inline-flex;
    gap: 4px;
    padding: 0.35rem 0;
}}
.typing span {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #9CA3AF;
    animation: bounce 1.2s infinite ease-in-out;
}}
.typing span:nth-child(2) {{ animation-delay: 0.15s; }}
.typing span:nth-child(3) {{ animation-delay: 0.3s; }}
@keyframes bounce {{
    0%, 60%, 100% {{ transform: translateY(0); opacity: 0.5; }}
    30% {{ transform: translateY(-4px); opacity: 1; }}
}}

/* Options popover trigger (neutral button) */
[data-testid="stPopover"] button,
[data-testid="stPopoverButton"] button {{
    background-color: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 999px !important;
}}
[data-testid="stPopover"] button *,
[data-testid="stPopoverButton"] button * {{
    color: inherit !important;
}}
[data-testid="stPopover"] button:hover:not(:disabled),
[data-testid="stPopoverButton"] button:hover:not(:disabled) {{
    background-color: #F3F4F6 !important;
    color: var(--accent-dark) !important;
    border-color: var(--accent) !important;
}}

/* Quick replies and other app buttons */
:is(.stButton, .stDownloadButton, [data-testid="stButton"],
    [data-testid="stDownloadButton"]) > button {{
    background-color: #FFFFFF !important;
    color: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 999px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.3rem 0.9rem !important;
    min-height: 2.2rem !important;
    transition: background 0.12s;
}}
:is(.stButton, .stDownloadButton, [data-testid="stButton"],
    [data-testid="stDownloadButton"]) > button * {{
    color: inherit !important;
}}
:is(.stButton, .stDownloadButton, [data-testid="stButton"],
    [data-testid="stDownloadButton"]) > button:hover:not(:disabled) {{
    background-color: var(--accent-light) !important;
    border-color: var(--accent-dark) !important;
    color: var(--accent-dark) !important;
}}
:is(.stButton, .stDownloadButton, [data-testid="stButton"],
    [data-testid="stDownloadButton"]) > button:focus:not(:active) {{
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}}
:is(.stButton, .stDownloadButton, [data-testid="stButton"],
    [data-testid="stDownloadButton"]) > button:disabled {{
    background-color: #F9FAFB !important;
    border-color: var(--line) !important;
    color: var(--muted) !important;
    opacity: 1 !important;
}}
:is(.stButton, .stDownloadButton, [data-testid="stButton"],
    [data-testid="stDownloadButton"]) > button:disabled * {{
    color: inherit !important;
}}

/* Chat input */
[data-testid="stChatInput"] {{
    border: 1px solid #D1D5DB;
    border-radius: 12px;
    background: #FFFFFF;
}}
[data-testid="stChatInput"]:focus-within {{
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(20, 86, 217, 0.12);
}}
[data-testid="stChatInput"] textarea {{
    font-size: 0.95rem !important;
    color: var(--ink) !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color: var(--faint) !important;
}}
[data-testid="stChatInputSubmitButton"] {{
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}}
[data-testid="stChatInputSubmitButton"]:hover {{
    background-color: var(--accent-dark) !important;
}}
[data-testid="stChatInputSubmitButton"] * {{
    color: #FFFFFF !important;
}}
</style>
"""

ICON_BAG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M6 7h12l1 13H5L6 7z"/><path d="M9 7a3 3 0 0 1 6 0"/>'
    "</svg>"
)

ICON_CHAT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M4 5h16v11H9l-5 4V5z"/>'
    "</svg>"
)


# =============================================================================
# 5. UI COMPONENTS
# =============================================================================

def format_text(text: str) -> str:
    """Escape generated/customer text safely while preserving bold and newlines."""
    safe = html.escape(text, quote=False).replace("$", "&#36;")
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    return safe.replace("\n", "<br>")


def bot_html(text: str, time_label: str = "") -> str:
    stamp = (
        f'<div class="time">{html.escape(time_label)}</div>'
        if time_label
        else ""
    )
    return (
        f'<div class="msg bot"><div class="avatar">{ICON_CHAT}</div>'
        f'<div class="col"><div class="bubble">{format_text(text)}</div>'
        f'{stamp}</div></div>'
    )


def user_html(text: str, time_label: str = "") -> str:
    stamp = (
        f'<div class="time">{html.escape(time_label)}</div>'
        if time_label
        else ""
    )
    return (
        f'<div class="msg user"><div class="col">'
        f'<div class="bubble">{format_text(text)}</div>{stamp}</div></div>'
    )


def typing_html() -> str:
    return (
        f'<div class="msg bot"><div class="avatar">{ICON_CHAT}</div>'
        '<div class="col"><div class="bubble">'
        '<div class="typing"><span></span><span></span><span></span></div>'
        "</div></div></div>"
    )


def render_message(role: str, content: str, time_label: str = "") -> None:
    html_fn = user_html if role == "user" else bot_html
    st.markdown(html_fn(content, time_label), unsafe_allow_html=True)


def now_label() -> str:
    return datetime.now().strftime("%H:%M")


def queue_prompt(text: str) -> None:
    st.session_state.pending_prompt = text


def clear_conversation():
    st.session_state.messages = []
    st.session_state.last_error = None
    st.session_state.pending_prompt = None


def render_topbar(messages: list[dict]) -> None:
    left, right = st.columns([5, 1.6], vertical_alignment="center")

    with left:
        st.markdown(
            f'<div class="topbar"><div class="logo">{ICON_BAG}</div><div>'
            f'<div class="topbar-title">{html.escape(COMPANY_NAME)} Support</div>'
            '<div class="topbar-status"><span class="dot"></span>Online</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

    with right:
        with st.popover("Options", icon=":material/more_horiz:", use_container_width=True):
            st.button(
                "Start a new conversation",
                on_click=clear_conversation,
                disabled=not messages,
                use_container_width=True,
            )
            col_json, col_text = st.columns(2)
            col_json.download_button(
                "Export JSON",
                export_json(messages),
                "conversation.json",
                "application/json",
                disabled=not messages,
                use_container_width=True,
            )
            col_text.download_button(
                "Export text",
                export_markdown(messages),
                "conversation.md",
                "text/markdown",
                disabled=not messages,
                use_container_width=True,
            )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)


def render_sidebar(messages: list[dict]) -> None:
    with st.sidebar:
        st.subheader("Chat History")

        user_turns = [
            message
            for message in messages
            if message["role"] == "user"
        ]

        if not user_turns:
            st.caption("No messages yet.")
        else:
            for index, item in enumerate(user_turns, start=1):
                text = item["content"].strip().replace("\n", " ")

                if len(text) > 65:
                    text = text[:62] + "..."

                st.write(f"{index}. {text}")


# =============================================================================
# 6. MAIN PAGE
# =============================================================================


st.set_page_config(
    page_title=f"{COMPANY_NAME} Support",
    page_icon=None,
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(CSS, unsafe_allow_html=True)


# =============================================================================
# SESSION STATE
# =============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_error" not in st.session_state:
    st.session_state.last_error = None

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


messages = st.session_state.messages


# =============================================================================
# VLLM CONNECTION
# =============================================================================

# Check the connection once per Streamlit session.
if "vllm_checked" not in st.session_state:
    with st.spinner("Connecting to the assistant..."):
        connected, connection_error = check_vllm_connection()

    st.session_state.vllm_checked = connected
    st.session_state.vllm_error = connection_error


if not st.session_state.vllm_checked:
    st.error("The assistant could not connect to the vLLM server.")
    st.caption(st.session_state.vllm_error or "Unknown connection error.")

    if st.button("Retry connection"):
        st.session_state.vllm_checked = False
        st.rerun()

    st.stop()


# =============================================================================
# RENDER UI
# =============================================================================

render_sidebar(messages)
render_topbar(messages)

st.markdown(
    '<div class="notice">Automated assistant. Answers may not always be accurate.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="day">Today</div>',
    unsafe_allow_html=True,
)

render_message("assistant", GREETING)

for message in messages:
    render_message(
        message["role"],
        message["content"],
        message.get("time", ""),
    )


# =============================================================================
# ERRORS
# =============================================================================

last_error = st.session_state.pop("last_error", None)

if last_error:
    st.error(last_error)


# =============================================================================
# USER INPUT
# =============================================================================

pending = st.session_state.pop("pending_prompt", None)
typed = st.chat_input("Type your message...")

prompt = typed or pending


# =============================================================================
# QUICK REPLIES
# =============================================================================

if not messages and not prompt:
    st.markdown(
        '<div class="quick-label">Quick replies</div>',
        unsafe_allow_html=True,
    )

    columns = st.columns(len(QUICK_REPLIES))

    for index, (label, message_text) in enumerate(QUICK_REPLIES):
        columns[index].button(
            label,
            key=f"quick_{index}",
            on_click=queue_prompt,
            args=(message_text,),
            use_container_width=True,
        )


# =============================================================================
# GENERATE RESPONSE
# =============================================================================

if prompt:

    # Add the new user message to the persistent session history.
    user_message = {
        "role": "user",
        "content": prompt,
        "time": now_label(),
    }

    st.session_state.messages.append(user_message)

    render_message(
        "user",
        prompt,
        user_message["time"],
    )

    placeholder = st.empty()
    placeholder.markdown(
        typing_html(),
        unsafe_allow_html=True,
    )

    try:
        # Build the conversation with previous messages.
        conversation = build_conversation(
            SYSTEM_PROMPT,
            st.session_state.messages,
            CONTEXT_MESSAGES,
        )

        # Call vLLM.
        start = time.perf_counter()

        answer = generate_reply(
            conversation,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )

        elapsed = time.perf_counter() - start

        if not answer:
            raise RuntimeError(
                "The assistant returned an empty response."
            )

        # Save the assistant response in session history.
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "time": now_label(),
            "meta": {
                "seconds": elapsed,
            },
        })

        placeholder.empty()

    except Exception as exc:
        placeholder.empty()

        # Remove the user message if generation failed.
        if (
            st.session_state.messages
            and st.session_state.messages[-1]["role"] == "user"
            and st.session_state.messages[-1]["content"] == prompt
        ):
            st.session_state.messages.pop()

        st.session_state.last_error = (
            f"Sorry, I could not answer "
            f"“{prompt[:60]}”. {exc}"
        )

    st.rerun()