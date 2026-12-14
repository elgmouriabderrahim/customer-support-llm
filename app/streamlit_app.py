"""ShopEase customer-support chat — single-file Streamlit application.

Run:
    streamlit run streamlit_app.py

Optional environment variables:
    MODEL_PATH, MAX_INPUT_TOKENS, MODEL_DTYPE, NUM_THREADS
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

# Keep Streamlit usage statistics disabled without .streamlit/config.toml.
os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

COMPANY_NAME = "ShopEase"
ACCENT = "#1456D9"
ACCENT_DARK = "#0F43A8"
ACCENT_LIGHT = "#EEF3FF"

# These are internal generation settings, not customer-facing controls.
TEMPERATURE = 0.3
TOP_P = 0.9
MAX_NEW_TOKENS = 192
CONTEXT_MESSAGES = 6

GREETING = (
    f"Hello, and welcome to {COMPANY_NAME} support. I'm the virtual assistant. "
    "I can help you with orders, payments, refunds, deliveries and your account. "
    "How can I help you today?"
)

# Keep this exactly aligned with the system prompt used during fine-tuning.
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


def _find_default_model_path() -> Path:
    """Look for outputs/final_model_merged next to this file or its parent."""
    here = Path(__file__).resolve().parent
    for base in (here, here.parent):
        candidate = base / "outputs" / "final_model_merged"
        if candidate.exists():
            return candidate
    return here.parent / "outputs" / "final_model_merged"


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(_find_default_model_path()))
).expanduser()
MAX_INPUT_TOKENS = _int_env("MAX_INPUT_TOKENS", 4096, minimum=1)
MODEL_DTYPE = os.getenv("MODEL_DTYPE", "float32").lower()
NUM_THREADS = _int_env("NUM_THREADS", 0, minimum=0)

if MODEL_DTYPE not in {"float32", "bfloat16"}:
    raise ValueError("MODEL_DTYPE must be 'float32' or 'bfloat16'.")


# =============================================================================
# 2. MODEL LOADING AND COMPLETE-ANSWER GENERATION
# =============================================================================

@dataclass
class LoadedModel:
    tokenizer: object
    model: object
    path: Path
    n_params: int
    load_seconds: float
    device: str
    dtype: str


@st.cache_resource(
    show_spinner="Starting the assistant (first start only, this can take a minute)..."
)
def load_model(model_path: str, dtype_name: str) -> LoadedModel:
    path = Path(model_path)
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"Model config not found at {path}. Set MODEL_PATH to a local "
            "merged-model directory containing config.json and the model weights."
        )

    if NUM_THREADS > 0:
        torch.set_num_threads(NUM_THREADS)

    start = time.perf_counter()
    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.to("cpu")
    model.eval()

    return LoadedModel(
        tokenizer=tokenizer,
        model=model,
        path=path,
        n_params=sum(parameter.numel() for parameter in model.parameters()),
        load_seconds=time.perf_counter() - start,
        device="CPU",
        dtype=dtype_name,
    )


def render_prompt(loaded: LoadedModel, conversation: list[dict]) -> str:
    # Preserve the tokenizer's chat template used by the fine-tuned model.
    return loaded.tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )


def count_conversation_tokens(
    loaded: LoadedModel, conversation: list[dict]
) -> int:
    prompt_text = render_prompt(loaded, conversation)
    return len(
        loaded.tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]
    )


def count_tokens(loaded: LoadedModel, text: str) -> int:
    return len(
        loaded.tokenizer(text, add_special_tokens=False)["input_ids"]
    )


def generate_reply(
    loaded: LoadedModel,
    conversation: list[dict],
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
) -> str:
    """Generate the full answer, then return it once generation has finished."""
    tokenizer = loaded.tokenizer
    prompt_text = render_prompt(loaded, conversation)
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    )
    input_length = inputs["input_ids"].shape[1]

    generation_kwargs = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
    }

    if temperature > 0:
        generation_kwargs.update(
            temperature=temperature,
            top_p=TOP_P,
        )

    with torch.inference_mode():
        output = loaded.model.generate(**generation_kwargs)

    # Decode only newly generated tokens, not the prompt.
    generated_tokens = output[0][input_length:]
    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    return answer


# =============================================================================
# 3. CONVERSATION HELPERS
# =============================================================================

def clean_messages(messages: list[dict]) -> list[dict]:
    """Drop UI-only metadata; keep only role and content for the model."""
    return [
        {"role": message["role"], "content": message["content"]}
        for message in messages
    ]


def build_conversation(
    system_prompt: str,
    messages: list[dict],
    max_messages: int,
) -> list[dict]:
    """Build system prompt plus recent chat history, starting with a user turn."""
    history = clean_messages(messages)[-max_messages:]

    while history and history[0]["role"] != "user":
        history.pop(0)

    return [{"role": "system", "content": system_prompt}] + history


def trim_to_budget(
    conversation: list[dict],
    count: Callable[[list[dict]], int],
    budget: int,
) -> list[dict]:
    """Drop oldest complete turns until the prompt fits the token budget."""
    trimmed = list(conversation)

    while len(trimmed) > 2 and count(trimmed) > budget:
        del trimmed[1]
        while len(trimmed) > 2 and trimmed[1]["role"] != "user":
            del trimmed[1]

    if count(trimmed) > budget:
        raise ValueError(
            f"Your message is too long (limit: {budget} tokens). Please shorten it."
        )

    return trimmed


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
        speaker = "Customer" if message["role"] == "user" else "Assistant"
        lines.extend(
            [
                f"**{speaker}** ({message.get('time', '')}): {message['content']}",
                "",
            ]
        )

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

/* Hide Streamlit chrome while keeping sidebar toggle clickable */
#MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDeployButton"], [data-testid="stDecoration"] {{
    display: none !important;
}}
[data-testid="stHeader"] {{
    background: transparent !important;
    pointer-events: none !important;
}}
[data-testid="stHeader"] button,
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    pointer-events: auto !important;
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

/* Quick replies */
.stButton > button {{
    border: 1px solid var(--accent);
    color: var(--accent);
    background: #FFFFFF;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 0.3rem 0.9rem;
    min-height: 0;
    transition: background 0.12s;
}}
.stButton > button:hover {{
    background: var(--accent-light);
    border-color: var(--accent-dark);
    color: var(--accent-dark);
}}
.stButton > button:focus:not(:active) {{
    border-color: var(--accent);
    color: var(--accent);
}}

/* Options popover button white background */
[data-testid="stPopover"] > button,
[data-testid="stPopover"] button,
[data-testid="stPopover"] [data-testid="stBaseButton-secondary"],
[data-testid="stPopoverButton"] > button,
[data-testid="stPopoverButton"] button {{
    background-color: #FFFFFF !important;
    color: #1F2937 !important;
    border: 1px solid #D1D5DB !important;
}}
[data-testid="stPopover"] > button:hover,
[data-testid="stPopover"] button:hover,
[data-testid="stPopover"] [data-testid="stBaseButton-secondary"]:hover {{
    background-color: #F3F4F6 !important;
    color: #1456D9 !important;
    border-color: #1456D9 !important;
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
    font-size: 0.95rem;
    color: #FFFFFF !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color: #FFFFFF !important;
}}
[data-testid="stChatInputSubmitButton"] {{
    background: var(--accent);
    color: #FFFFFF;
    border-radius: 8px;
}}
[data-testid="stChatInputSubmitButton"]:hover {{
    background: var(--accent-dark);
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


def clear_conversation() -> None:
    st.session_state.messages = []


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
        user_turns = [m for m in messages if m["role"] == "user"]
        if not user_turns:
            st.caption("No messages yet.")
        else:
            for item in user_turns:
                st.write(f"• {item['content']}")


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

try:
    loaded = load_model(str(MODEL_PATH), MODEL_DTYPE)
except Exception as exc:
    st.error(f"**The assistant could not be started.**\n\n{exc}")
    st.info(f"Looking for the model in: `{MODEL_PATH}`")
    st.stop()

st.session_state.setdefault("messages", [])
messages: list[dict] = st.session_state.messages

render_sidebar(messages)
render_topbar(messages)

st.markdown(
    '<div class="notice">Automated assistant. Answers may not always be accurate.</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="day">Today</div>', unsafe_allow_html=True)

render_message("assistant", GREETING)

for message in messages:
    render_message(
        message["role"],
        message["content"],
        message.get("time", ""),
    )

last_error = st.session_state.pop("last_error", None)
if last_error:
    st.error(last_error)

pending = st.session_state.pop("pending_prompt", None)
typed = st.chat_input("Type your message...")
prompt = typed or pending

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

if prompt:
    messages.append(
        {
            "role": "user",
            "content": prompt,
            "time": now_label(),
        }
    )
    render_message("user", prompt, messages[-1]["time"])

    # The customer sees a waiting indicator while the model works.
    # The generated answer is rendered only after generation is complete.
    placeholder = st.empty()
    placeholder.markdown(typing_html(), unsafe_allow_html=True)

    try:
        conversation = build_conversation(
            SYSTEM_PROMPT,
            messages,
            CONTEXT_MESSAGES,
        )
        conversation = trim_to_budget(
            conversation,
            lambda current: count_conversation_tokens(loaded, current),
            MAX_INPUT_TOKENS,
        )

        start = time.perf_counter()
        answer = generate_reply(
            loaded,
            conversation,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )
        elapsed = time.perf_counter() - start

        if not answer:
            raise RuntimeError("The assistant returned an empty response.")

        meta = {
            "seconds": elapsed,
            "tokens_per_second": count_tokens(loaded, answer) / max(elapsed, 1e-6),
        }

        messages.append(
            {
                "role": "assistant",
                "content": answer,
                "time": now_label(),
                "meta": meta,
            }
        )
        placeholder.empty()

    except Exception as exc:
        placeholder.empty()
        st.session_state.last_error = (
            f"Sorry, I could not answer “{prompt[:60]}”. {exc}"
        )
        messages.pop()

    st.rerun()