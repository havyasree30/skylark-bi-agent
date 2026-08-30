from __future__ import annotations

import pandas as pd
import pytest

from app.data_engine import (
    blank_header_as_data_values,
    clean_text,
    find_col,
    monday_items_to_df,
    normalize_column_name,
    parse_date,
    parse_number,
    prepare_dataframe,
    quality_report,
)


def test_normalize_column_name_examples() -> None:
    assert normalize_column_name("Masked Deal value") == "masked_deal_value"
    assert normalize_column_name("Sector/service") == "sector_service"
    assert normalize_column_name("Close Date (A)") == "close_date_a"
    assert normalize_column_name("Amount Receivable") == "amount_receivable"
    assert normalize_column_name("  Foo___Bar  ") == "foo_bar"


def test_clean_text_null_like_and_whitespace() -> None:
    assert clean_text("  Won  ") == "Won"
    assert clean_text("N/A") is None
    assert clean_text("na") is None
    assert clean_text("null") is None
    assert clean_text("-") is None
    assert clean_text("--") is None
    assert clean_text("unknown") is None
    assert clean_text("not available") is None
    assert clean_text("None") is None
    assert clean_text("") is None
    assert clean_text("   ") is None
    assert clean_text(None) is None
    assert clean_text(pd.NA) is None
    assert clean_text("Agriculture") == "Agriculture"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("100000", 100000.0),
        ("100,000", 100000.0),
        ("1,00,000", 100000.0),
        ("₹1,20,000", 120000.0),
        ("$12,500", 12500.0),
        ("12.5k", 12500.0),
        ("2M", 2_000_000.0),
        ("1.2 Cr", 12_000_000.0),
        ("3 lakh", 300_000.0),
        (2500, 2500.0),
        (None, None),
        ("N/A", None),
        ("", None),
        ("about 10k", None),
        ("10-20", None),
    ],
)
def test_parse_number(raw: object, expected: float | None) -> None:
    result = parse_number(raw)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_parse_date_common_formats() -> None:
    assert parse_date("2024-03-15") == pd.Timestamp("2024-03-15")
    assert parse_date("1-Feb-26") == pd.Timestamp("2026-02-01")
    assert parse_date("15/03/2024") == pd.Timestamp("2024-03-15")
    assert parse_date("March 15, 2024") == pd.Timestamp("2024-03-15")
    assert parse_date(pd.Timestamp("2024-01-02")) == pd.Timestamp("2024-01-02")
    assert pd.isna(parse_date(None))
    assert pd.isna(parse_date("N/A"))
    assert pd.isna(parse_date("not a date"))


def test_monday_items_to_df_uses_titles_and_prefers_text() -> None:
    items = [
        {
            "id": "101",
            "name": "Acme deal",
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-02T00:00:00Z",
            "column_values": [
                {
                    "id": "status",
                    "title": "Deal Status",
                    "type": "status",
                    "text": "Won",
                    "value": '{"index":1}',
                },
                {
                    "id": "numbers",
                    "title": "Masked Deal value",
                    "type": "numbers",
                    "text": None,
                    "value": "150000",
                },
            ],
        }
    ]

    df = monday_items_to_df(items)
    assert list(df.columns[:4]) == ["item_id", "item_name", "created_at", "updated_at"]
    assert df.loc[0, "item_id"] == "101"
    assert df.loc[0, "item_name"] == "Acme deal"
    assert df.loc[0, "Deal Status"] == "Won"
    assert df.loc[0, "Masked Deal value"] == "150000"


def test_header_as_data_blanks_cells_but_keeps_real_rows() -> None:
    df = pd.DataFrame(
        {
            "item_id": ["1", "2", "3"],
            "item_name": ["Row A", "Header leak", "Row C"],
            "deal_status": ["Won", "Deal Status", "Lost"],
            "sector_service": ["Agriculture", "Sector/service", "Mining"],
        }
    )
    cleaned = blank_header_as_data_values(df)
    assert len(cleaned) == 3
    assert pd.isna(cleaned.loc[1, "deal_status"])
    assert pd.isna(cleaned.loc[1, "sector_service"])
    assert cleaned.loc[0, "deal_status"] == "Won"


def test_header_as_data_drops_full_repeated_header_row() -> None:
    df = pd.DataFrame(
        {
            "item_id": ["1", "2"],
            "item_name": ["Real deal", "Name"],
            "deal_status": ["Won", "Deal Status"],
            "closure_probability": ["High", "Closure Probability"],
        }
    )
    cleaned = blank_header_as_data_values(df)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "item_name"] == "Real deal"


def test_prepare_dataframe_normalizes_and_cleans() -> None:
    items = [
        {
            "id": "1",
            "name": "Deal A",
            "created_at": "2024-01-01",
            "updated_at": "2024-01-02",
            "column_values": [
                {
                    "id": "s",
                    "title": "Deal Status",
                    "type": "status",
                    "text": "  Won  ",
                    "value": None,
                },
                {
                    "id": "sec",
                    "title": "Sector/service",
                    "type": "text",
                    "text": "N/A",
                    "value": None,
                },
            ],
        }
    ]
    df = prepare_dataframe(items)
    assert "deal_status" in df.columns
    assert "sector_service" in df.columns
    assert df.loc[0, "deal_status"] == "Won"
    assert pd.isna(df.loc[0, "sector_service"])


def test_quality_report_serializable_summary() -> None:
    df = pd.DataFrame(
        {
            "item_id": ["1", "1", "2"],
            "deal_status": ["Won", "Won", None],
        }
    )
    report = quality_report(df)
    assert report["row_count"] == 3
    assert report["column_count"] == 2
    assert report["duplicate_rows"] == 1
    assert report["overall_missing_pct"] == round(1 / 6 * 100, 2)
    assert report["per_column_missing_pct"]["deal_status"] == round(1 / 3 * 100, 2)
    assert isinstance(report["overall_missing_pct"], float)


def test_find_col_exact_then_fuzzy() -> None:
    df = pd.DataFrame(columns=["masked_deal_value", "sector_service", "close_date_a"])
    assert find_col(df, ["Masked Deal value", "deal value"]) == "masked_deal_value"
    assert find_col(df, ["Sector/service"]) == "sector_service"
    assert find_col(df, ["close date (a)"]) == "close_date_a"
    assert find_col(df, ["completely_unrelated_xyz"]) is None
