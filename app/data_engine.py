"""Normalize monday.com items into clean, analysis-ready DataFrames.

This layer is read-only: it never writes back to monday.com. Numeric and date
parsers are provided for later BI use but are not applied to every column yet.
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Iterable
from datetime import datetime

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

# ============================================================
# Deterministic Business Intelligence Engine
# ============================================================

DEAD_DEAL_STATUSES = (
    "lost",
    "dead",
    "cancelled",
    "canceled",
    "rejected",
    "dropped",
)

WON_DEAL_STATUSES = (
    "won",
    "closed won",
    "closed-won",
)

COMPLETED_WORK_STATUSES = (
    "completed",
    "complete",
    "done",
    "closed",
)

NOT_STARTED_WORK_STATUSES = (
    "not started",
    "not-started",
    "yet to start",
    "pending start",
)


def _series_text(series: pd.Series) -> pd.Series:
    """Return a lower-case text Series suitable for status matching."""
    return series.fillna("").astype(str).str.strip().str.lower()


def _contains_any(series: pd.Series, terms: Iterable[str]) -> pd.Series:
    """Case-insensitive substring matching for a collection of terms."""
    text = _series_text(series)

    pattern = "|".join(
        re.escape(term.lower())
        for term in terms
        if term
    )

    if not pattern:
        return pd.Series(False, index=series.index)

    return text.str.contains(pattern, regex=True, na=False)


def _numeric_series(series: pd.Series) -> pd.Series:
    """Parse a messy monday.com numeric column without imputing missing values."""
    return series.map(parse_number).astype(float)


def _date_series(series: pd.Series) -> pd.Series:
    """Parse a monday.com date column into pandas timestamps."""
    return series.map(parse_date)


def _safe_sum(series: pd.Series) -> float:
    values = series.dropna()
    if values.empty:
        return 0.0
    return float(values.sum())


def _safe_mean(series: pd.Series) -> float | None:
    values = series.dropna()
    if values.empty:
        return None
    return float(values.mean())


def _safe_median(series: pd.Series) -> float | None:
    values = series.dropna()
    if values.empty:
        return None
    return float(values.median())


def _safe_max(series: pd.Series) -> float | None:
    values = series.dropna()
    if values.empty:
        return None
    return float(values.max())


def _filter_sector(
    df: pd.DataFrame,
    sector: str | None,
    aliases: Iterable[str],
) -> tuple[pd.DataFrame, str | None]:
    """Apply a case-insensitive sector filter when requested."""
    if not sector:
        return df.copy(), None

    sector_col = find_col(df, aliases)

    if sector_col is None:
        return df.iloc[0:0].copy(), (
            f"Sector filter '{sector}' was requested, but no sector "
            "column could be identified."
        )

    mask = (
        df[sector_col]
        .fillna("")
        .astype(str)
        .str.contains(str(sector), case=False, regex=False, na=False)
    )

    return df.loc[mask].copy(), None


def _current_quarter_bounds(
    now: pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    now = now or pd.Timestamp.now()

    quarter_start_month = ((now.month - 1) // 3) * 3 + 1

    start = pd.Timestamp(
        year=now.year,
        month=quarter_start_month,
        day=1,
    )

    end = start + pd.offsets.QuarterEnd(startingMonth=3)

    return start.normalize(), pd.Timestamp(end).normalize()


def _apply_deal_timeframe(
    df: pd.DataFrame,
    timeframe: str | None,
) -> tuple[pd.DataFrame, str | None]:
    """Filter deals by expected close date, with actual close as fallback."""
    if timeframe is None:
        return df.copy(), None

    timeframe_key = str(timeframe).strip().lower()

    if timeframe_key in {"", "all", "all_time", "all time"}:
        return df.copy(), None

    expected_col = find_col(
        df,
        [
            "tentative_close_date",
            "expected_close_date",
            "probable_close_date",
            "estimated_close_date",
        ],
    )

    actual_col = find_col(
        df,
        [
            "close_date_a",
            "close_date",
            "actual_close_date",
            "closure_date",
        ],
    )

    if expected_col is None and actual_col is None:
        return df.copy(), (
            f"Timeframe '{timeframe}' could not be applied because "
            "no close-date column was identified."
        )

    dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    if expected_col is not None:
        dates = _date_series(df[expected_col])

    if actual_col is not None:
        actual_dates = _date_series(df[actual_col])
        dates = dates.fillna(actual_dates)

    now = pd.Timestamp.now().normalize()

    if timeframe_key in {
        "current_quarter",
        "current quarter",
        "this_quarter",
        "this quarter",
    }:
        start, end = _current_quarter_bounds(now)

    elif timeframe_key in {
        "this_year",
        "this year",
        "current_year",
        "current year",
    }:
        start = pd.Timestamp(year=now.year, month=1, day=1)
        end = pd.Timestamp(year=now.year, month=12, day=31)

    else:
        return df.copy(), (
            f"Unsupported timeframe '{timeframe}'. "
            "Supported values are all, current_quarter, and this_year."
        )

    mask = dates.between(start, end, inclusive="both")

    return df.loc[mask].copy(), None


def _probability_value(value: Any) -> float | None:
    """Convert numeric or High/Medium/Low probability into 0..1."""
    text = clean_text(value)

    if text is None:
        return None

    lowered = text.lower().strip()

    assumptions = {
        "high": 0.75,
        "medium": 0.50,
        "med": 0.50,
        "low": 0.25,
    }

    if lowered in assumptions:
        return assumptions[lowered]

    number = parse_number(text)

    if number is None:
        return None

    if 0 <= number <= 1:
        return float(number)

    if 1 < number <= 100:
        return float(number / 100)

    return None


def pipeline_metrics(df: pd.DataFrame, sector: str | None = None, timeframe: str | None = None,) -> dict[str, Any]:
    """Calculate deterministic pipeline KPIs from the Deals board."""
    caveats: list[str] = []

    if df is None:
        df = pd.DataFrame()

    working = df.copy()

    working, sector_caveat = _filter_sector(
        working,
        sector,
        [
            "sector_service",
            "sector/service",
            "sector",
            "industry",
        ],
    )

    if sector_caveat:
        caveats.append(sector_caveat)

    working, timeframe_caveat = _apply_deal_timeframe(
        working,
        timeframe,
    )

    if timeframe_caveat:
        caveats.append(timeframe_caveat)

    value_col = find_col(
        working,
        [
            "masked_deal_value",
            "deal_value",
            "deal_amount",
            "amount",
            "value",
        ],
    )

    status_col = find_col(
        working,
        [
            "deal_status",
            "status",
        ],
    )

    stage_col = find_col(
        working,
        [
            "deal_stage",
            "stage",
            "sales_stage",
        ],
    )

    probability_col = find_col(
        working,
        [
            "closure_probability",
            "close_probability",
            "probability",
            "win_probability",
        ],
    )

    if status_col is not None:
        dead_mask = _contains_any(
            working[status_col],
            DEAD_DEAL_STATUSES,
        )

        won_mask = _contains_any(
            working[status_col],
            WON_DEAL_STATUSES,
        )
    else:
        dead_mask = pd.Series(False, index=working.index)
        won_mask = pd.Series(False, index=working.index)
        caveats.append(
            "No deal-status column was identified; lost/won separation "
            "could not be fully verified."
        )

    # Won deals are reported separately and are not part of active pipeline.
    active_mask = ~(dead_mask | won_mask)

    active = working.loc[active_mask].copy()
    won = working.loc[won_mask].copy()

    if value_col is not None:
        active_values = _numeric_series(active[value_col])
        won_values = _numeric_series(won[value_col])
    else:
        active_values = pd.Series(float("nan"), index=active.index)
        won_values = pd.Series(float("nan"), index=won.index)
        caveats.append(
            "No deal-value column was identified; pipeline value metrics "
            "are unavailable."
        )

    deals_with_value = int(active_values.notna().sum())
    deals_missing_value = int(active_values.isna().sum())

    weighted_pipeline_value: float | None = None
    deals_with_probability = 0
    deals_missing_probability = int(len(active))

    if probability_col is not None and value_col is not None:
        probabilities = active[probability_col].map(_probability_value)

        deals_with_probability = int(probabilities.notna().sum())
        deals_missing_probability = int(probabilities.isna().sum())

        valid = active_values.notna() & probabilities.notna()

        weighted_pipeline_value = float(
            (active_values.loc[valid] * probabilities.loc[valid]).sum()
        )

        if probabilities.notna().any():
            raw_probability_text = (
                active.loc[probabilities.notna(), probability_col]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if raw_probability_text.isin(
                ["high", "medium", "med", "low"]
            ).any():
                caveats.append(
                    "Text probabilities use deterministic assumptions: "
                    "High=75%, Medium=50%, Low=25%."
                )

        if deals_missing_probability:
            caveats.append(
                f"{deals_missing_probability} active deals do not have "
                "a usable closure probability and are excluded from "
                "weighted pipeline value."
            )
    else:
        caveats.append(
            "Weighted pipeline could not be fully calculated because "
            "deal value or closure probability was unavailable."
        )

    if deals_missing_value:
        caveats.append(
            f"{deals_missing_value} active deals have no usable deal "
            "value; no value was imputed for them."
        )

    stage_breakdown: dict[str, int] = {}

    if stage_col is not None:
        stages = (
            active[stage_col]
            .fillna("Missing")
            .astype(str)
            .str.strip()
            .replace("", "Missing")
        )

        stage_breakdown = {
            str(k): int(v)
            for k, v in stages.value_counts().items()
        }

    sector_col = find_col(
        active,
        [
            "sector_service",
            "sector/service",
            "sector",
            "industry",
        ],
    )

    sector_breakdown: dict[str, int] = {}

    if sector_col is not None:
        sectors = (
            active[sector_col]
            .fillna("Missing")
            .astype(str)
            .str.strip()
            .replace("", "Missing")
        )

        sector_breakdown = {
            str(k): int(v)
            for k, v in sectors.value_counts().items()
        }

    return {
        "active_deal_count": int(len(active)),
        "deals_with_value": deals_with_value,
        "deals_missing_value": deals_missing_value,
        "total_pipeline_value": _safe_sum(active_values),
        "average_deal_value": _safe_mean(active_values),
        "median_deal_value": _safe_median(active_values),
        "largest_deal_value": _safe_max(active_values),
        "weighted_pipeline_value": weighted_pipeline_value,
        "deals_with_probability": deals_with_probability,
        "deals_missing_probability": deals_missing_probability,
        "won_deal_count": int(len(won)),
        "won_deal_value": _safe_sum(won_values),
        "stage_breakdown": stage_breakdown,
        "sector_breakdown": sector_breakdown,
        "caveats": caveats,
    }


def work_order_metrics(
    df: pd.DataFrame,
    sector: str | None = None,
) -> dict[str, Any]:
    """Calculate deterministic operational and financial Work Order KPIs."""
    caveats: list[str] = []

    if df is None:
        df = pd.DataFrame()

    working, sector_caveat = _filter_sector(
        df,
        sector,
        [
            "sector",
            "sector_service",
            "industry",
        ],
    )

    if sector_caveat:
        caveats.append(sector_caveat)

    amount_col = find_col(
        working,
        [
            "amount",
            "work_order_value",
            "order_value",
            "po_value",
        ],
    )

    status_col = find_col(
        working,
        [
            "execution_status",
            "work_status",
            "status",
        ],
    )

    billed_col = find_col(
        working,
        [
            "billed_value",
            "billed_amount",
            "billing_value",
        ],
    )

    collected_col = find_col(
        working,
        [
            "collected_amount",
            "collected_value",
            "collection_amount",
        ],
    )

    receivable_col = find_col(
        working,
        [
            "amount_receivable",
            "receivable_amount",
            "receivable_value",
            "outstanding_receivable",
        ],
    )

    if amount_col is not None:
        amounts = _numeric_series(working[amount_col])
    else:
        amounts = pd.Series(float("nan"), index=working.index)
        caveats.append(
            "No work-order amount column was identified."
        )

    if status_col is not None:
        completed_mask = _contains_any(
            working[status_col],
            COMPLETED_WORK_STATUSES,
        )

        not_started_mask = _contains_any(
            working[status_col],
            NOT_STARTED_WORK_STATUSES,
        )

        active_mask = ~(completed_mask | not_started_mask)

        statuses = (
            working[status_col]
            .fillna("Missing")
            .astype(str)
            .str.strip()
            .replace("", "Missing")
        )

        execution_status_breakdown = {
            str(k): int(v)
            for k, v in statuses.value_counts().items()
        }
    else:
        completed_mask = pd.Series(False, index=working.index)
        not_started_mask = pd.Series(False, index=working.index)
        active_mask = pd.Series(False, index=working.index)
        execution_status_breakdown = {}

        caveats.append(
            "No execution-status column was identified; operational "
            "status counts are unavailable."
        )

    billed = (
        _numeric_series(working[billed_col])
        if billed_col is not None
        else pd.Series(float("nan"), index=working.index)
    )

    collected = (
        _numeric_series(working[collected_col])
        if collected_col is not None
        else pd.Series(float("nan"), index=working.index)
    )

    receivable = (
        _numeric_series(working[receivable_col])
        if receivable_col is not None
        else pd.Series(float("nan"), index=working.index)
    )

    if billed_col is None:
        caveats.append("Billed value column was not identified.")

    if collected_col is None:
        caveats.append("Collected amount column was not identified.")

    if receivable_col is None:
        caveats.append("Amount receivable column was not identified.")

    unbilled_value: float | None = None

    if amount_col is not None and billed_col is not None:
        # Only calculate where both source values are known.
        valid = amounts.notna() & billed.notna()

        if valid.any():
            unbilled_value = float(
                (amounts.loc[valid] - billed.loc[valid])
                .clip(lower=0)
                .sum()
            )

        missing_pair_count = int((~valid).sum())

        if missing_pair_count:
            caveats.append(
                f"Unbilled value excludes {missing_pair_count} work "
                "orders where amount or billed value is missing."
            )

    return {
        "total_work_orders": int(len(working)),
        "work_orders_with_value": int(amounts.notna().sum()),
        "work_orders_missing_value": int(amounts.isna().sum()),
        "total_work_order_value": _safe_sum(amounts),
        "average_work_order_value": _safe_mean(amounts),
        "active_work_orders": int(active_mask.sum()),
        "completed_work_orders": int(completed_mask.sum()),
        "not_started_work_orders": int(not_started_mask.sum()),
        "billed_value": _safe_sum(billed),
        "collected_value": _safe_sum(collected),
        "receivable_value": _safe_sum(receivable),
        "unbilled_value": unbilled_value,
        "execution_status_breakdown": execution_status_breakdown,
        "caveats": caveats,
    }


def operational_risk_metrics(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Identify deterministic operational-risk signals in Work Orders."""
    caveats: list[str] = []

    if df is None:
        df = pd.DataFrame()

    working = df.copy()

    status_col = find_col(
        working,
        [
            "execution_status",
            "work_status",
            "status",
        ],
    )

    end_date_col = find_col(
        working,
        [
            "probable_end_date",
            "expected_end_date",
            "estimated_end_date",
            "end_date",
        ],
    )

    amount_col = find_col(
        working,
        [
            "amount",
            "work_order_value",
            "order_value",
            "po_value",
        ],
    )

    receivable_col = find_col(
        working,
        [
            "amount_receivable",
            "receivable_amount",
            "receivable_value",
            "outstanding_receivable",
        ],
    )

    if status_col is not None:
        completed_mask = _contains_any(
            working[status_col],
            COMPLETED_WORK_STATUSES,
        )

        not_started_mask = _contains_any(
            working[status_col],
            NOT_STARTED_WORK_STATUSES,
        )

        incomplete_mask = ~completed_mask
    else:
        completed_mask = pd.Series(False, index=working.index)
        not_started_mask = pd.Series(False, index=working.index)
        incomplete_mask = pd.Series(False, index=working.index)

        caveats.append(
            "Execution status was not identified, so incomplete and "
            "overdue classifications may be unavailable."
        )

    overdue_mask = pd.Series(False, index=working.index)
    missing_expected_end_date = int(len(working))

    if end_date_col is not None:
        end_dates = _date_series(working[end_date_col])

        missing_expected_end_date = int(end_dates.isna().sum())

        overdue_mask = (
            end_dates.notna()
            & (end_dates < pd.Timestamp.now().normalize())
            & incomplete_mask
        )
    else:
        caveats.append(
            "Expected/probable end date was not identified; overdue "
            "work orders cannot be calculated."
        )

    if receivable_col is not None:
        receivable = _numeric_series(working[receivable_col])
        outstanding_mask = receivable.fillna(0) > 0
    else:
        receivable = pd.Series(float("nan"), index=working.index)
        outstanding_mask = pd.Series(False, index=working.index)

        caveats.append(
            "Receivable column was not identified; outstanding "
            "receivable risk is unavailable."
        )

    if amount_col is not None:
        amounts = _numeric_series(working[amount_col])

        known_amounts = amounts.dropna()

        if not known_amounts.empty:
            high_value_threshold = float(
                known_amounts.quantile(0.75)
            )

            high_value_incomplete_mask = (
                incomplete_mask
                & amounts.notna()
                & (amounts >= high_value_threshold)
            )
        else:
            high_value_threshold = None
            high_value_incomplete_mask = pd.Series(
                False,
                index=working.index,
            )
    else:
        high_value_threshold = None
        high_value_incomplete_mask = pd.Series(
            False,
            index=working.index,
        )

        caveats.append(
            "Work-order amount was not identified; high-value "
            "incomplete work orders cannot be calculated."
        )

    return {
        "total_work_orders": int(len(working)),
        "incomplete_work_order_count": int(incomplete_mask.sum()),
        "not_started_work_order_count": int(not_started_mask.sum()),
        "overdue_work_order_count": int(overdue_mask.sum()),
        "missing_expected_end_date_count": missing_expected_end_date,
        "outstanding_receivable_count": int(outstanding_mask.sum()),
        "outstanding_receivable_value": _safe_sum(
            receivable.loc[outstanding_mask]
        ),
        "high_value_threshold": high_value_threshold,
        "high_value_incomplete_count": int(
            high_value_incomplete_mask.sum()
        ),
        "caveats": caveats,
    }


def _normalized_name_set(
    df: pd.DataFrame,
    aliases: Iterable[str],
) -> set[str]:
    column = find_col(df, aliases)

    if column is None:
        return set()

    result: set[str] = set()

    for value in df[column]:
        text = clean_text(value)

        if text is None:
            continue

        key = normalize_column_name(text)

        if key:
            result.add(key)

    return result


def cross_board_metrics(
    deals_df: pd.DataFrame,
    work_orders_df: pd.DataFrame,
    sector: str | None = None,
) -> dict[str, Any]:
    """Combine independently calculated Deals and Work Order KPIs."""
    deal_metrics = pipeline_metrics(
        deals_df,
        sector=sector,
    )

    work_metrics = work_order_metrics(
        work_orders_df,
        sector=sector,
    )

    filtered_deals, deal_sector_caveat = _filter_sector(
        deals_df,
        sector,
        [
            "sector_service",
            "sector/service",
            "sector",
            "industry",
        ],
    )

    filtered_work_orders, work_sector_caveat = _filter_sector(
        work_orders_df,
        sector,
        [
            "sector",
            "sector_service",
            "industry",
        ],
    )

    deal_names = _normalized_name_set(
        filtered_deals,
        [
            "deal_name",
            "item_name",
            "name",
        ],
    )

    work_order_deal_names = _normalized_name_set(
        filtered_work_orders,
        [
            "deal_name_masked",
            "deal_name",
            "item_name",
        ],
    )

    matched_names = deal_names & work_order_deal_names

    caveats: list[str] = []

    caveats.extend(deal_metrics.get("caveats", []))
    caveats.extend(work_metrics.get("caveats", []))

    if deal_sector_caveat:
        caveats.append(deal_sector_caveat)

    if work_sector_caveat:
        caveats.append(work_sector_caveat)

    caveats.append(
        "Cross-board matching uses exact normalized deal names only; "
        "fuzzy matching is intentionally avoided to prevent false joins."
    )

    pipeline_value = deal_metrics.get("total_pipeline_value")
    work_order_value = work_metrics.get("total_work_order_value")

    return {
        "matched_deal_name_count": int(len(matched_names)),
        "total_pipeline_value": pipeline_value,
        "total_work_order_value": work_order_value,
        "pipeline_value_vs_work_order_value": {
            "pipeline_value": pipeline_value,
            "work_order_value": work_order_value,
        },
        "active_deals_vs_active_work_orders": {
            "active_deals": deal_metrics.get("active_deal_count"),
            "active_work_orders": work_metrics.get("active_work_orders"),
        },
        "pipeline": deal_metrics,
        "work_orders": work_metrics,
        "caveats": list(dict.fromkeys(caveats)),
    }
