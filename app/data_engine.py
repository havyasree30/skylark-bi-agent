"""Normalize monday.com items into clean, analysis-ready DataFrames.

This layer is read-only: it never writes back to monday.com. Numeric and date
parsers are provided for later BI use but are not applied to every column yet.
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Iterable

import pandas as pd

METADATA_COLUMNS = ("item_id", "item_name", "created_at", "updated_at")

NULL_LIKE = frozenset(
    {
        "",
        "na",
        "n/a",
        "none",
        "null",
        "-",
        "--",
        "unknown",
        "not available",
    }
)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_MULTI_UNDERSCORE = re.compile(r"_+")
_CURRENCY = re.compile(r"[₹$€£¥]")
_NUMBER_WITH_UNIT = re.compile(
    r"""
    ^
    [+-]?
    (\d+(?:\.\d+)?)
    \s*
    (k|m|b|cr|crore|lakh|lac|l|thousand|million|billion)?
    $
    """,
    re.IGNORECASE | re.VERBOSE,
)

_UNIT_MULTIPLIERS = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "million": 1_000_000,
    "b": 1_000_000_000,
    "billion": 1_000_000_000,
    "l": 100_000,
    "lac": 100_000,
    "lakh": 100_000,
    "cr": 10_000_000,
    "crore": 10_000_000,
}

_FIND_COL_FUZZY_THRESHOLD = 0.82


def clean_text(value: Any) -> str | None:
    """Strip whitespace and map common null-like tokens to None."""
    if value is None:
        return None
    if not isinstance(value, str):
        try:
            if pd.isna(value):
                return None
        except (ValueError, TypeError):
            pass
    if isinstance(value, pd.Timestamp):
        return str(value)

    text = str(value).strip()
    if not text:
        return None
    if text.lower() in NULL_LIKE:
        return None
    return text


def normalize_column_name(name: Any) -> str:
    """Turn a display heading into a stable snake_case identifier."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    text = str(name).strip().lower()
    text = _NON_ALNUM.sub("_", text)
    text = _MULTI_UNDERSCORE.sub("_", text).strip("_")
    return text


def parse_number(value: Any) -> float | None:
    """Parse messy financial strings into a float, or None if ambiguous."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = clean_text(value)
    if text is None:
        return None

    text = _CURRENCY.sub("", text)
    text = text.replace(",", "").strip()
    if not text:
        return None

    match = _NUMBER_WITH_UNIT.fullmatch(text.replace(" ", ""))
    # Allow a single space before the unit ("1.2 Cr") by matching the original
    # currency-stripped text as well as the whitespace-stripped form.
    if match is None:
        match = _NUMBER_WITH_UNIT.fullmatch(text)
    if match is None:
        compact = re.sub(r"\s+", "", text)
        match = _NUMBER_WITH_UNIT.fullmatch(compact)
    if match is None:
        return None

    amount = float(match.group(1))
    unit = (match.group(2) or "").lower()
    if not unit:
        return amount
    multiplier = _UNIT_MULTIPLIERS.get(unit)
    if multiplier is None:
        return None
    return amount * multiplier


def parse_date(value: Any) -> pd.Timestamp:
    """Normalize common date strings. Returns NaT when parsing is not safe."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        return value
    if hasattr(value, "year") and not isinstance(value, str):
        try:
            return pd.Timestamp(value)
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    text = clean_text(value)
    if text is None:
        return pd.NaT

    explicit_formats = (
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
        "%d-%b-%y",
        "%d-%b-%Y",
        "%d/%b/%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%m/%d/%Y",
        "%m-%d-%Y",
    )
    for fmt in explicit_formats:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return pd.Timestamp(parsed)

    for kwargs in (
        {"format": "ISO8601"},
        {"dayfirst": True},
        {"dayfirst": False},
    ):
        parsed = pd.to_datetime(text, errors="coerce", **kwargs)
        if not pd.isna(parsed):
            return pd.Timestamp(parsed)

    return pd.NaT


def monday_items_to_df(items: Iterable[dict[str, Any]] | None) -> pd.DataFrame:
    """Convert monday.com item dicts into one DataFrame row per item."""
    rows: list[dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        row: dict[str, Any] = {
            "item_id": item.get("id"),
            "item_name": item.get("name"),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
        }
        used_titles: dict[str, int] = {}
        for column_value in item.get("column_values") or []:
            if not isinstance(column_value, dict):
                continue
            title = _column_title(column_value)
            if title in row:
                used_titles[title] = used_titles.get(title, 1) + 1
                title = f"{title}_{used_titles[title]}"
            else:
                used_titles[title] = 1
            row[title] = _cell_from_column_value(column_value)
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=list(METADATA_COLUMNS))
    return pd.DataFrame(rows)


def find_col(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    """Return the best matching DataFrame column for a list of aliases."""
    if df is None:
        return None
    alias_list = [a for a in aliases if a is not None and str(a).strip()]
    if not alias_list:
        return None

    columns = [str(c) for c in df.columns]
    normalized_to_original: dict[str, str] = {}
    for col in columns:
        key = normalize_column_name(col)
        if key and key not in normalized_to_original:
            normalized_to_original[key] = col

    for alias in alias_list:
        key = normalize_column_name(alias)
        if key in normalized_to_original:
            return normalized_to_original[key]

    token_match = _find_col_by_tokens(columns, alias_list)
    if token_match is not None:
        return token_match

    return _find_col_fuzzy(columns, alias_list)


def quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize row counts and missingness in JSON-serializable form."""
    if df is None:
        df = pd.DataFrame()

    row_count = int(len(df))
    column_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum()) if row_count else 0

    if row_count == 0 or column_count == 0:
        overall = 0.0
        per_column: dict[str, float] = {str(c): 0.0 for c in df.columns}
    else:
        missing = df.isna()
        total_cells = row_count * column_count
        overall = round(float(missing.to_numpy().sum() / total_cells * 100), 2)
        per_column = {
            str(col): round(float(missing[col].mean() * 100), 2) for col in df.columns
        }

    return {
        "row_count": row_count,
        "column_count": column_count,
        "duplicate_rows": duplicate_rows,
        "overall_missing_pct": overall,
        "per_column_missing_pct": per_column,
    }


def blank_header_as_data_values(df: pd.DataFrame) -> pd.DataFrame:
    """Treat cells that repeat their own column heading as missing.

    Entire rows are dropped only when every filled data cell looks like a
    leaked spreadsheet heading (a repeated header row).
    """
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    result = df.copy()
    data_cols = [c for c in result.columns if str(c) not in METADATA_COLUMNS]
    if not data_cols:
        return result

    header_row_mask = result.apply(
        lambda row: _is_repeated_header_row(row, data_cols), axis=1
    )
    result = result.loc[~header_row_mask].copy()

    for col in data_cols:
        mask = result[col].map(lambda value, column=col: _is_header_like(value, column))
        result.loc[mask, col] = None

    return result.reset_index(drop=True)


def prepare_dataframe(items: Iterable[dict[str, Any]] | None) -> pd.DataFrame:
    """Build a cleaned DataFrame from monday.com items without aggressive typing."""
    frame = monday_items_to_df(items)
    frame = _normalize_dataframe_columns(frame)
    frame = _apply_clean_text(frame)
    frame = blank_header_as_data_values(frame)
    return frame


def _column_title(column_value: dict[str, Any]) -> str:
    title = column_value.get("title")
    if title:
        return str(title)
    nested = column_value.get("column")
    if isinstance(nested, dict) and nested.get("title"):
        return str(nested["title"])
    return str(column_value.get("id") or "column")


def _cell_from_column_value(column_value: dict[str, Any]) -> Any:
    text = column_value.get("text")
    if text is not None and str(text).strip() != "":
        return str(text)

    raw = column_value.get("value")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, (dict, list)):
        return json.dumps(raw)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return raw

    raw_text = str(raw).strip()
    if not raw_text:
        return None
    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return raw_text
    if parsed is None:
        return None
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed)
    return str(parsed)


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    new_names: list[str] = []
    reserved = set(METADATA_COLUMNS)

    for col in df.columns:
        col_text = str(col)
        if col_text in reserved:
            base = col_text
        else:
            base = normalize_column_name(col_text) or "column"

        name = base
        if name in seen:
            suffix = seen[name] + 1
            candidate = f"{base}_{suffix}"
            while candidate in seen:
                suffix += 1
                candidate = f"{base}_{suffix}"
            seen[name] = suffix
            seen[candidate] = 1
            name = candidate
        else:
            seen[name] = 1
        new_names.append(name)

    result = df.copy()
    result.columns = new_names
    return result


def _apply_clean_text(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        result[col] = result[col].map(clean_text)
    return result


def _is_header_like(value: Any, column_name: Any) -> bool:
    text = clean_text(value)
    if text is None:
        return False
    column_key = normalize_column_name(column_name)
    value_key = normalize_column_name(text)
    if not column_key or not value_key:
        return False
    return value_key == column_key


def _matches_any_column_heading(value: Any, column_names: list[Any]) -> bool:
    text = clean_text(value)
    if text is None:
        return False
    value_key = normalize_column_name(text)
    if not value_key:
        return False
    heading_keys = {normalize_column_name(name) for name in column_names}
    return value_key in heading_keys


def _is_repeated_header_row(row: pd.Series, data_cols: list[Any]) -> bool:
    filled = 0
    heading_like = 0
    for col in data_cols:
        value = row[col]
        if clean_text(value) is None:
            continue
        filled += 1
        if _is_header_like(value, col) or _matches_any_column_heading(value, data_cols):
            heading_like += 1
    if filled < 2 or heading_like != filled:
        return False
    item_name = row["item_name"] if "item_name" in row.index else None
    name_key = normalize_column_name(clean_text(item_name) or "")
    name_looks_like_header = name_key in {"name", "item", "item_name", "title"} or (
        item_name is not None and _matches_any_column_heading(item_name, data_cols)
    )
    return name_looks_like_header or heading_like >= 3


def _find_col_by_tokens(columns: list[str], aliases: list[str]) -> str | None:
    scored: list[tuple[int, int, int, str]] = []
    for alias in aliases:
        alias_tokens = _tokens(alias)
        if not alias_tokens:
            continue
        for index, col in enumerate(columns):
            col_tokens = _tokens(col)
            if not col_tokens:
                continue
            if alias_tokens.issubset(col_tokens) or col_tokens.issubset(alias_tokens):
                if len(alias_tokens) == 1 and col_tokens != alias_tokens:
                    continue
                extra = abs(len(col_tokens) - len(alias_tokens))
                scored.append((extra, len(col_tokens), index, col))
    if not scored:
        return None
    scored.sort()
    best_extra, _, _, best_col = scored[0]
    # Require a reasonably close token match, not a single shared generic word.
    if best_extra > 2:
        return None
    return best_col


def _find_col_fuzzy(columns: list[str], aliases: list[str]) -> str | None:
    best_col: str | None = None
    best_score = 0.0
    best_index = 0
    for alias in aliases:
        alias_key = normalize_column_name(alias)
        if not alias_key:
            continue
        for index, col in enumerate(columns):
            col_key = normalize_column_name(col)
            if not col_key:
                continue
            score = SequenceMatcher(None, alias_key, col_key).ratio()
            if score > best_score or (
                score == best_score and best_col is not None and index < best_index
            ):
                best_score = score
                best_col = col
                best_index = index
    if best_col is None or best_score < _FIND_COL_FUZZY_THRESHOLD:
        return None
    return best_col


def _tokens(name: Any) -> set[str]:
    key = normalize_column_name(name)
    if not key:
        return set()
    return {part for part in key.split("_") if part}
