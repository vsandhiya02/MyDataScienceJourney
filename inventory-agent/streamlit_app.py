"""Enterprise chat interface for the Inventory Agent API."""

from __future__ import annotations

import html
import os
import uuid
from typing import Any

import streamlit as st

from api_client import APIError, InventoryAPI


APP_VERSION = "1.0.0"
SUGGESTED_PROMPTS = (
    "What is the current stock of Laptop?",
    "Which products have low stock?",
    "What is the total inventory value of Laptop?",
)


st.set_page_config(
    page_title="Inventory Intelligence",
    page_icon="▦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root {
            --ink: #17233c;
            --muted: #78849a;
            --line: #e7ebf2;
            --accent: #4f62d8;
            --accent-soft: #eef0ff;
            --surface: #ffffff;
            --canvas: #f7f8fb;
            --green: #17836b;
        }
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
        .stApp { background: var(--canvas); }
        [data-testid="stHeader"] { background: rgba(247,248,251,.9); }
        [data-testid="stSidebar"] {
            background: #101a2d;
            border-right: 1px solid #26334b;
        }
        [data-testid="stSidebar"] * { color: #e8edf7; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #aab5c9; }
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
            background: #1b2942; border: 1px solid #2a3954; color: #f3f5fa;
        }
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
            border-color: #6879e7; color: white;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: #1b2942; border-color: #35435c; color: white;
        }
        .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 7rem; }
        h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink); }
        .brand { display:flex; align-items:center; gap:12px; padding: 8px 0 24px; }
        .brand-mark {
            width:38px;height:38px;border-radius:12px;display:grid;place-items:center;
            background:#4f62d8;color:white;font-size:19px;font-weight:700;
            box-shadow:0 6px 16px rgba(79,98,216,.28);
        }
        .brand-name { color:#f7f8fc;font:700 15px 'Manrope',sans-serif; letter-spacing:-.3px; }
        .brand-caption { color:#8996ad;font-size:11px; margin-top:1px; }
        .sidebar-label { color:#75829a; font-size:10px; font-weight:700; letter-spacing:1.2px; text-transform:uppercase; margin:18px 0 8px; }
        .connection { display:flex; align-items:center; gap:8px; color:#b6c1d3; font-size:12px; padding:8px 0; }
        .connection-dot { width:8px;height:8px;border-radius:50%;display:inline-block; }
        .connection-dot.online { background:#34c69a; box-shadow:0 0 0 3px rgba(52,198,154,.13); }
        .connection-dot.offline { background:#f27878; box-shadow:0 0 0 3px rgba(242,120,120,.12); }
        .sidebar-foot { border-top:1px solid #293650; margin-top:22px; padding-top:13px; color:#73819a; font-size:11px; line-height:1.7; }
        .page-kicker { color:var(--accent); font-size:11px; font-weight:700; letter-spacing:1.4px; text-transform:uppercase; margin:2px 0 7px; }
        .page-title { font:800 clamp(24px,3vw,34px) 'Manrope',sans-serif; letter-spacing:-1.1px; color:var(--ink); margin:0; }
        .page-subtitle { color:var(--muted); font-size:14px; margin:6px 0 0; }
        .top-rule { border-bottom:1px solid var(--line); margin:20px 0 24px; }
        .welcome-card { padding:18px 0 12px; }
        .welcome-icon {
            display:inline-grid;place-items:center;width:42px;height:42px;border-radius:14px;
            background:var(--accent-soft);color:var(--accent);font-size:20px;margin-bottom:15px;
        }
        .welcome-title { font:700 20px 'Manrope',sans-serif; color:var(--ink); margin-bottom:5px; }
        .welcome-copy { color:var(--muted);font-size:13px;line-height:1.6; margin-bottom:17px; }
        .prompt-label { color:#8993a5;font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;margin:5px 0 8px; }
        .stButton > button {
            border-radius:10px; border:1px solid var(--line); color:#273550; background:white;
            transition:all .16s ease; font-weight:600; box-shadow:0 1px 2px rgba(21,34,58,.03);
        }
        .stButton > button:hover { border-color:#aab4ee; color:var(--accent); background:#fbfbff; transform:translateY(-1px); }
        [data-testid="stChatMessage"] {
            border:1px solid var(--line); border-radius:14px; padding:14px 16px;
            background:var(--surface); box-shadow:0 2px 6px rgba(25,40,67,.025);
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background:#eef0ff; border-color:#e2e5ff;
        }
        [data-testid="stChatInput"] { border-color:#dfe4ee; box-shadow:0 8px 25px rgba(24,38,65,.07); }
        [data-testid="stChatInput"] textarea { font-family:'DM Sans',sans-serif; }
        .product-card {
            background:white;border:1px solid var(--line);border-radius:12px;padding:14px 15px;
            margin:7px 0;box-shadow:0 2px 8px rgba(21,34,58,.035);
        }
        .product-row { display:flex;align-items:center;justify-content:space-between;gap:12px; }
        .product-name { font:700 14px 'Manrope',sans-serif;color:var(--ink); }
        .product-category { color:#8791a3;font-size:11px;margin-top:3px; }
        .product-qty { font:700 15px 'Manrope',sans-serif;color:var(--ink);text-align:right; }
        .product-meta { color:#7c8799;font-size:11px;text-align:right;margin-top:3px; }
        .low-badge { background:#fff3e7;color:#b56b18;border-radius:20px;padding:3px 8px;font-size:10px;font-weight:700;margin-left:6px; }
        .value-card {
            padding:16px;border:1px solid #dfe5ff;border-radius:13px;
            background:linear-gradient(120deg,#f3f5ff,#fff 78%);margin:8px 0;
        }
        .value-label { color:#777f99;font-size:11px;font-weight:600; }
        .value-amount { color:#263a9a;font:800 24px 'Manrope',sans-serif;margin-top:5px; }
        div[data-testid="stAlert"] { border-radius:11px; }
        @media (max-width: 700px) {
            .block-container { padding:1rem 1rem 6rem; }
            .page-title { font-size:25px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def api_client() -> InventoryAPI:
    return InventoryAPI(os.getenv("INVENTORY_API_URL", "http://127.0.0.1:8000"))


@st.cache_data(ttl=15, show_spinner=False)
def backend_health(base_url: str) -> tuple[bool, str]:
    try:
        health = InventoryAPI(base_url, timeout=2).health()
    except APIError as exc:
        return False, str(exc)
    return health.get("status") == "success", str(health.get("message", "API responding"))


def new_chat() -> dict[str, Any]:
    return {
        "thread_id": str(uuid.uuid4()),
        "title": "New conversation",
        "messages": [],
        "pending": None,
    }


def initialize_state() -> None:
    if "chats" not in st.session_state:
        chat = new_chat()
        st.session_state.chats = {chat["thread_id"]: chat}
        st.session_state.active_thread_id = chat["thread_id"]


def current_chat() -> dict[str, Any]:
    return st.session_state.chats[st.session_state.active_thread_id]


def extract_interrupt(response: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = response.get("__interrupt__")
    if not isinstance(interrupts, list) or not interrupts:
        return None
    first = interrupts[0]
    if isinstance(first, dict) and isinstance(first.get("value"), dict):
        return first["value"]
    return None


def structured_output(fields: dict[str, Any]) -> Any:
    route = fields.get("route")
    if route in ("product_stock", "low_stock"):
        return fields.get("tool_result")
    if route == "calculator":
        if fields.get("calculation_result"):
            return fields.get("tool_result")
        return fields.get("stock_result")
    return None


def record_execution(
    query: str,
    response: dict[str, Any],
    duration: float,
    conversation_state: dict[str, Any] | None,
    state_error: str | None = None,
) -> dict[str, Any]:
    fields = state_fields(response, conversation_state)
    tool_result = tool_output(fields)

def escaped(value: Any) -> str:
    return html.escape(str(value))


def render_product_card(product: dict[str, Any], low_stock: bool = False) -> None:
    name = escaped(product.get("name", "Product"))
    category = escaped(product.get("category") or "Uncategorised")
    quantity = escaped(product.get("quantity", "—"))
    price = product.get("price")
    price_text = f"₹{price:,.2f}" if isinstance(price, (int, float)) else "—"
    badge = '<span class="low-badge">LOW STOCK</span>' if low_stock else ""
    st.markdown(
        f"""
        <div class="product-card"><div class="product-row">
          <div><div class="product-name">{name}{badge}</div>
          <div class="product-category">{category}</div></div>
          <div><div class="product-qty">{quantity} units</div>
          <div class="product-meta">Unit price · {escaped(price_text)}</div></div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )


def render_structured_result(result: Any, route: str | None) -> None:
    if not isinstance(result, dict):
        return

    if route == "low_stock" and isinstance(result.get("products"), list):
        products = result["products"]
        if products:
            threshold = result.get("threshold")
            for product in products:
                if isinstance(product, dict):
                    render_product_card(product, low_stock=True)
            if threshold is not None:
                st.caption(f"Low-stock threshold reported by the inventory tool: {threshold} units.")
        return

    product_result = result.get("product")
    if product_result is None and isinstance(result.get("stock"), dict):
        product_result = result["stock"].get("product")
    if isinstance(product_result, dict):
        render_product_card(product_result)

    calculation = result.get("calculation")
    if isinstance(calculation, dict) and calculation.get("success") is True:
        amount = calculation.get("total_value")
        if isinstance(amount, (int, float)):
            st.markdown(
                f"""
                <div class="value-card">
                  <div class="value-label">Total inventory value</div>
                  <div class="value-amount">₹{amount:,.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="welcome-card">
          <div class="welcome-icon">✦</div>
          <div class="welcome-title">Your inventory, in plain language.</div>
          <div class="welcome-copy">Get a clear view of product availability, low-stock items, and per-product inventory value. Calculations are confirmed before they run.</div>
          <div class="prompt-label">Try asking</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    columns = st.columns(3)
    for column, prompt in zip(columns, SUGGESTED_PROMPTS):
        with column:
            if st.button(prompt, key=f"prompt_{prompt}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()


def render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("structured"):
            render_structured_result(
                message["structured"],
                message.get("route"),
            )


def submit_query(query: str) -> None:
    query = query.strip()
    if not query:
        return

    chat = current_chat()
    chat["messages"].append({"role": "user", "content": query})
    if chat["title"] == "New conversation":
        chat["title"] = query[:42] + ("…" if len(query) > 42 else "")

    try:
        response = api_client().chat(query, chat["thread_id"])
    except APIError as exc:
        chat["messages"].append({
            "role": "assistant",
            "content": f"I couldn't complete that request. {exc}",
        })
        return

    fields = response
    interrupt_value = extract_interrupt(response)
    if interrupt_value is not None:
        prompt = interrupt_value.get(
            "message",
            "This inventory calculation needs your approval before it can continue.",
        )
        chat["pending"] = True
        chat["messages"].append({
            "role": "assistant",
            "content": f"{prompt}\n\nPlease approve or decline below.",
        })
    else:
        chat["pending"] = None
        answer = fields.get("response")
        if not isinstance(answer, str) or not answer:
            answer = "The inventory service returned no assistant response."
        structured = structured_output(fields)
        if not isinstance(structured, dict):
            structured = None
        chat["messages"].append({
            "role": "assistant",
            "content": answer,
            "structured": structured,
            "route": fields.get("route"),
        })


def resolve_approval(approved: bool) -> None:
    chat = current_chat()
    if not chat.get("pending"):
        return

    try:
        response = api_client().approve(chat["thread_id"], approved)
    except APIError as exc:
        chat["pending"] = None
        chat["messages"].append({
            "role": "assistant",
            "content": f"I couldn't submit your decision. {exc}",
        })
        return

    fields = response
    chat["pending"] = extract_interrupt(response) is not None

    answer = fields.get("response")
    if not isinstance(answer, str) or not answer:
        answer = "The inventory service returned no assistant response."
    structured = structured_output(fields)
    if not isinstance(structured, dict):
        structured = None
    chat["messages"].append({
        "role": "assistant",
        "content": answer,
        "structured": structured,
        "route": fields.get("route"),
    })


def sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
              <div class="brand-mark">▦</div>
              <div><div class="brand-name">Inventory Agent</div>
              <div class="brand-caption">Intelligence workspace</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("＋  New chat", use_container_width=True, type="primary"):
            chat = new_chat()
            st.session_state.chats[chat["thread_id"]] = chat
            st.session_state.active_thread_id = chat["thread_id"]
            st.rerun()

        st.markdown('<div class="sidebar-label">Recent conversations</div>', unsafe_allow_html=True)
        active_id = st.session_state.active_thread_id
        for thread_id, chat in reversed(list(st.session_state.chats.items())):
            marker = "●  " if thread_id == active_id else "○  "
            if st.button(
                marker + chat["title"],
                key=f"history_{thread_id}",
                use_container_width=True,
                type="primary" if thread_id == active_id else "secondary",
            ):
                st.session_state.active_thread_id = thread_id
                st.rerun()

        if st.button("Clear current conversation", use_container_width=True):
            chat = current_chat()
            st.session_state.chats.pop(active_id, None)
            fresh_chat = new_chat()
            st.session_state.chats[fresh_chat["thread_id"]] = fresh_chat
            st.session_state.active_thread_id = fresh_chat["thread_id"]
            st.rerun()

        st.markdown('<div class="sidebar-label">Service</div>', unsafe_allow_html=True)
        base_url = os.getenv("INVENTORY_API_URL", "http://127.0.0.1:8000")
        online, _ = backend_health(base_url)
        indicator = "online" if online else "offline"
        status = "Connected to FastAPI" if online else "Backend unavailable"
        st.markdown(
            f'<div class="connection"><span class="connection-dot {indicator}"></span>{status}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="sidebar-foot">Inventory Intelligence · v{APP_VERSION}<br>API · {escaped(base_url)}</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    initialize_state()
    apply_styles()
    sidebar()

    st.markdown('<div class="page-kicker">Inventory workspace</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Inventory Intelligence Assistant</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Ask questions about your inventory using natural language.</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)

    chat = current_chat()
    with st.container():
        if not chat["messages"]:
            render_welcome()
        else:
            for message in chat["messages"]:
                render_message(message)

        if chat.get("pending"):
            approve_col, decline_col, _ = st.columns([1, 1, 2])
            with approve_col:
                if st.button("Approve calculation", type="primary", use_container_width=True):
                    with st.spinner("Completing approved calculation..."):
                        resolve_approval(True)
                    st.rerun()
            with decline_col:
                if st.button("Decline", use_container_width=True):
                    with st.spinner("Submitting your decision..."):
                        resolve_approval(False)
                    st.rerun()

    submitted = st.chat_input("Ask about stock, low inventory, or product value…")
    suggested_prompt = st.session_state.pop("pending_prompt", None)
    prompt = submitted or suggested_prompt
    if prompt:
        with st.spinner("Checking inventory with the agent…"):
            submit_query(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
