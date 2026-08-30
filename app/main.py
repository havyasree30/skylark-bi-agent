"""Temporary Streamlit entrypoint for monday.com connection testing."""

from __future__ import annotations

import streamlit as st

from monday_client import BoardItem, BoardMeta, MondayAPIError, MondayClient

CACHE_TTL_SECONDS = 300


def _read_secret(name: str) -> str:
    try:
        value = st.secrets.get(name)
    except Exception:
        return ""
    if value is None:
        return ""
    return str(value).strip()


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def _cached_board(api_token: str, board_id: str) -> BoardMeta:
    return MondayClient(api_token).get_board(board_id)


@st.cache_data(ttl=CACHE_TTL_SECONDS)
def _cached_items(api_token: str, board_id: str) -> list[BoardItem]:
    return MondayClient(api_token).get_all_items(board_id)


def _show_columns(title: str, board: BoardMeta) -> None:
    with st.expander(title):
        if not board["columns"]:
            st.caption("No columns were returned for this board.")
            return
        st.table(
            [
                {"Column": column["title"], "Type": column["type"]}
                for column in board["columns"]
            ]
        )


def main() -> None:
    st.set_page_config(page_title="Skylark BI Agent", layout="wide")
    st.title("Skylark Business Intelligence Agent")
    st.caption("monday.com connection test (read-only)")

    api_token = _read_secret("MONDAY_API_TOKEN")
    deals_board_id = _read_secret("DEALS_BOARD_ID")
    work_orders_board_id = _read_secret("WORK_ORDERS_BOARD_ID")

    missing = [
        name
        for name, value in (
            ("MONDAY_API_TOKEN", api_token),
            ("DEALS_BOARD_ID", deals_board_id),
            ("WORK_ORDERS_BOARD_ID", work_orders_board_id),
        )
        if not value
    ]
    if missing:
        st.error(
            "Missing Streamlit secrets: "
            + ", ".join(missing)
            + ". Add them to `.streamlit/secrets.toml` and rerun."
        )
        st.stop()

    try:
        deals_board = _cached_board(api_token, deals_board_id)
        work_orders_board = _cached_board(api_token, work_orders_board_id)
        deals_items = _cached_items(api_token, deals_board_id)
        work_orders_items = _cached_items(api_token, work_orders_board_id)
    except MondayAPIError as exc:
        st.error(f"Could not load monday.com data: {exc}")
        st.stop()

    st.success("Connected to monday.com.")

    st.subheader("Connection status")
    left, right = st.columns(2)
    with left:
        st.metric("Deals board", deals_board["name"] or "(unnamed)")
        st.metric("Deals item count", len(deals_items))
    with right:
        st.metric("Work Orders board", work_orders_board["name"] or "(unnamed)")
        st.metric("Work Orders item count", len(work_orders_items))

    _show_columns("Deals columns (detected from monday.com)", deals_board)
    _show_columns("Work Orders columns (detected from monday.com)", work_orders_board)


main()
