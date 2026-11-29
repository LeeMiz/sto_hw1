# Data validation report

**Status** Passed

- Universe contains 20 unique ranked names. Source status is `pre_year_archive`.
- Wayback capture is 2025-12-27T14:43:55+00:00. Retrieved 2026-11-29.
- Wayback CDX returned no exact captures for December 28–31, 2025. The availability queries returned December 27 at 14:43:55 UTC, which matches the replay's Memento-Datetime. See [archive evidence](slickcharts_archive_search.md).
- Historical window is 2000-01-01 through 2025-12-31. Opening prices are from the 2026-01-02 session.
- Eligible (20) — GS, CAT, MSFT, AXP, V, HD, AMGN, UNH, JPM, SHW, MCD, IBM, TRV, AAPL, CRM, AMZN, BA, JNJ, HON, NVDA.
- 4,475 common daily returns from 2008-03-20 through 2025-12-31.
- Common sample passed both the eight-year span and 2,016-return checks.
- Covariance dimensions are 20 × 20. Minimum eigenvalue is 0.01595380719.
- Date boundaries, rank order, symmetry, positive semidefiniteness and agreement of the covariance diagonal with annual variances passed.

## Eligibility and sample coverage

| Ticker | First | Last | Years | Expected sessions | Valid prices | Valid returns | Missing | Price coverage | Eight years | 2,016 returns | Eligible | Removed by intersection | Invalid source rows |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| GS | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| CAT | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| MSFT | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| AXP | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| V | 2008-03-19 | 2025-12-31 | 17.79 | 4476 | 4476 | 4475 | 0 | 100.00% | True | True | eligible | 0 | 0 |
| HD | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| AMGN | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| UNH | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| JPM | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| SHW | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| MCD | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| IBM | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| TRV | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| AAPL | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| CRM | 2004-06-23 | 2025-12-31 | 21.52 | 5417 | 5417 | 5416 | 0 | 100.00% | True | True | eligible | 941 | 0 |
| AMZN | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| BA | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| JNJ | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| HON | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |
| NVDA | 2000-01-03 | 2025-12-31 | 25.99 | 6539 | 6539 | 6538 | 0 | 100.00% | True | True | eligible | 2063 | 0 |

## Large daily moves

Absolute daily returns of at least 30% are flagged for review and retained.
- 2000-03-07 NVDA — 42.41%
- 2000-09-29 AAPL — -51.87%
- 2001-01-03 NVDA — 30.69%
- 2001-04-09 AMZN — 33.57%
- 2001-11-14 AMZN — 30.18%
- 2001-11-26 AMZN — 34.47%
- 2002-07-31 NVDA — -31.75%
- 2003-05-09 NVDA — 33.06%
- 2004-08-06 NVDA — -35.23%
- 2008-07-03 NVDA — -30.73%
- 2008-10-13 UNH — 34.76%

See [README](../README.md) for formulas, sourcing and model questions.
