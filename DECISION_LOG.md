```markdown
# Decision Log

## 1. Direct monday.com GraphQL Integration

I chose the monday.com GraphQL API instead of introducing an additional integration framework.

Reason:
- direct access to the required boards
- simpler architecture
- easier debugging
- explicit read-only control
- suitable for the limited assignment timeframe

## 2. Deterministic Analytics Before Conversational AI

Business metrics are calculated using Python and Pandas rather than asking an LLM to calculate numbers.

This prevents hallucinated totals and makes KPI calculations reproducible.

The conversational interface works on top of these calculated values.

## 3. Schema-Tolerant Data Processing

monday.com column names may change after spreadsheet imports.

The normalization layer therefore:

- normalizes column names
- uses aliases to locate business fields
- parses financial text
- handles multiple date formats
- detects spreadsheet-header artifacts

Two Deals rows containing repeated spreadsheet headings were detected and excluded from analytics.

## 4. Missing Financial Data

I chose not to infer or fill missing monetary values.

For example, some Work Order amount/billed/collected fields could not be confidently mapped after import.

Instead of producing misleading totals, the system returns explicit caveats.

## 5. Closure Probability

Numeric probabilities are used directly.

For qualitative values I used deterministic assumptions:

- High = 75%
- Medium = 50%
- Low = 25%

Deals without usable probabilities are excluded from weighted-pipeline calculations and reported separately.

## 6. Cross-Board Matching

Deals and Work Orders are linked using exact normalized deal names.

I intentionally avoided fuzzy matching because an incorrect join could create misleading founder-level metrics.

## 7. Conversational UX

A Streamlit chat interface was used so a founder can ask high-level questions without navigating raw dashboards.

The current implementation supports pipeline, Work Orders, risks, sector analysis and leadership summaries.

## Trade-offs

Given the assignment timeframe, I prioritized:

1. reliable monday.com integration
2. deterministic metrics
3. data-quality transparency
4. functional conversational UX

over more complex LLM orchestration.

With more time I would add natural-language query planning, better semantic field mapping, historical trend analysis and stronger automated integration tests.