"""Read-only monday.com GraphQL client.

This module only issues GraphQL queries. It never creates, updates, archives,
moves, or deletes monday.com data.
"""

from __future__ import annotations

from typing import Any, TypedDict

import requests

MONDAY_API_URL = "https://api.monday.com/v2"
API_VERSION = "2024-10"
REQUEST_TIMEOUT_SECONDS = 30
ITEMS_PAGE_LIMIT = 500
MAX_ITEM_PAGES = 200

_ITEM_FIELDS = """
    id
    name
    created_at
    updated_at
    column_values {
        id
        text
        type
        value
        column {
            id
            title
            type
        }
    }
"""

_GET_BOARD_QUERY = """
query GetBoard($boardIds: [ID!]!) {
    boards(ids: $boardIds) {
        id
        name
        state
        columns {
            id
            title
            type
        }
    }
}
"""

_GET_ITEMS_PAGE_QUERY = f"""
query GetItemsPage($boardIds: [ID!]!, $limit: Int!) {{
    boards(ids: $boardIds) {{
        items_page(limit: $limit) {{
            cursor
            items {{
                {_ITEM_FIELDS}
            }}
        }}
    }}
}}
"""

_NEXT_ITEMS_PAGE_QUERY = f"""
query NextItemsPage($cursor: String!, $limit: Int!) {{
    next_items_page(limit: $limit, cursor: $cursor) {{
        cursor
        items {{
            {_ITEM_FIELDS}
        }}
    }}
}}
"""


class MondayAPIError(Exception):
    """Raised when a monday.com request fails or returns unusable data."""


class ColumnMeta(TypedDict):
    id: str
    title: str
    type: str


class BoardMeta(TypedDict):
    id: str
    name: str
    state: str
    columns: list[ColumnMeta]


class ColumnValue(TypedDict):
    id: str
    title: str
    type: str
    text: str | None
    value: str | None


class BoardItem(TypedDict):
    id: str
    name: str
    created_at: str | None
    updated_at: str | None
    column_values: list[ColumnValue]


class MondayClient:
    """Thin read-only client for the monday.com GraphQL API."""

    def __init__(self, api_token: str) -> None:
        if not api_token or not api_token.strip():
            raise MondayAPIError("A monday.com API token is required.")
        self._headers = {
            "Authorization": api_token.strip(),
            "Content-Type": "application/json",
            "API-Version": API_VERSION,
        }

    def get_board(self, board_id: str) -> BoardMeta:
        """Return board metadata, including dynamically detected columns."""
        data = self._execute(_GET_BOARD_QUERY, {"boardIds": [str(board_id)]})
        boards = data.get("boards")
        if not isinstance(boards, list) or not boards:
            raise MondayAPIError(f"Board {board_id} was not found.")

        board = boards[0]
        if not isinstance(board, dict):
            raise MondayAPIError(f"Board {board_id} returned malformed metadata.")

        raw_columns = board.get("columns") or []
        if not isinstance(raw_columns, list):
            raise MondayAPIError(f"Board {board_id} returned malformed columns.")

        columns: list[ColumnMeta] = []
        for column in raw_columns:
            if not isinstance(column, dict):
                continue
            columns.append(
                {
                    "id": str(column.get("id") or ""),
                    "title": str(column.get("title") or ""),
                    "type": str(column.get("type") or ""),
                }
            )

        return {
            "id": str(board.get("id") or board_id),
            "name": str(board.get("name") or ""),
            "state": str(board.get("state") or ""),
            "columns": columns,
        }

    def get_all_items(self, board_id: str) -> list[BoardItem]:
        """Return every item on a board using cursor-based pagination."""
        data = self._execute(
            _GET_ITEMS_PAGE_QUERY,
            {"boardIds": [str(board_id)], "limit": ITEMS_PAGE_LIMIT},
        )
        boards = data.get("boards")
        if not isinstance(boards, list) or not boards:
            raise MondayAPIError(f"Board {board_id} was not found.")

        board = boards[0]
        if not isinstance(board, dict):
            raise MondayAPIError(f"Board {board_id} returned malformed items.")

        page = board.get("items_page")
        items: list[BoardItem] = []
        cursor = self._collect_page(page, items)

        pages = 1
        while cursor:
            pages += 1
            if pages > MAX_ITEM_PAGES:
                raise MondayAPIError(
                    f"Stopped after {MAX_ITEM_PAGES} pages while reading board {board_id}."
                )
            next_data = self._execute(
                _NEXT_ITEMS_PAGE_QUERY,
                {"cursor": cursor, "limit": ITEMS_PAGE_LIMIT},
            )
            cursor = self._collect_page(next_data.get("next_items_page"), items)

        return items

    def _execute(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        """POST a GraphQL query and return the `data` payload."""
        try:
            response = requests.post(
                MONDAY_API_URL,
                json={"query": query, "variables": variables or {}},
                headers=self._headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise MondayAPIError("Unable to reach the monday.com API.") from exc

        if response.status_code != 200:
            raise MondayAPIError(
                f"monday.com API returned HTTP {response.status_code}."
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise MondayAPIError("monday.com API returned a non-JSON response.") from exc

        if not isinstance(body, dict):
            raise MondayAPIError("monday.com API returned an unexpected response.")

        errors = body.get("errors")
        if errors:
            raise MondayAPIError(_format_graphql_errors(errors))

        data = body.get("data")
        if not isinstance(data, dict):
            raise MondayAPIError("monday.com API returned no usable data.")

        return data

    def _collect_page(self, page: Any, items: list[BoardItem]) -> str | None:
        if page is None:
            return None
        if not isinstance(page, dict):
            raise MondayAPIError("monday.com API returned a malformed items page.")

        raw_items = page.get("items")
        if raw_items is None:
            raw_items = []
        if not isinstance(raw_items, list):
            raise MondayAPIError("monday.com API returned malformed items.")

        for raw_item in raw_items:
            if isinstance(raw_item, dict):
                items.append(_parse_item(raw_item))

        cursor = page.get("cursor")
        if cursor is None:
            return None
        cursor_text = str(cursor).strip()
        return cursor_text or None


def _parse_item(raw: dict[str, Any]) -> BoardItem:
    raw_values = raw.get("column_values") or []
    column_values: list[ColumnValue] = []
    if isinstance(raw_values, list):
        for raw_value in raw_values:
            if isinstance(raw_value, dict):
                column_values.append(_parse_column_value(raw_value))

    return {
        "id": str(raw.get("id") or ""),
        "name": str(raw.get("name") or ""),
        "created_at": _optional_str(raw.get("created_at")),
        "updated_at": _optional_str(raw.get("updated_at")),
        "column_values": column_values,
    }


def _parse_column_value(raw: dict[str, Any]) -> ColumnValue:
    column = raw.get("column") if isinstance(raw.get("column"), dict) else {}
    return {
        "id": str(raw.get("id") or column.get("id") or ""),
        "title": str(column.get("title") or ""),
        "type": str(raw.get("type") or column.get("type") or ""),
        "text": _optional_str(raw.get("text")),
        "value": _optional_str(raw.get("value")),
    }


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _format_graphql_errors(errors: Any) -> str:
    if isinstance(errors, list):
        messages: list[str] = []
        for error in errors:
            if isinstance(error, dict):
                message = error.get("message") or error.get("error_message")
                if message:
                    messages.append(str(message))
            elif error:
                messages.append(str(error))
        if messages:
            return "monday.com API error: " + "; ".join(messages)
    return "monday.com API returned GraphQL errors."
