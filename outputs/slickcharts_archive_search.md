# Slickcharts archive verification

Checked November 29, 2026. The cutoff was December 31, 2025 at 23:59:59 UTC.

| Wayback query | Result |
| --- | --- |
| Exact CDX search for `www.slickcharts.com/dowjones`, December 28 through December 31 inclusive | HTTP success with an empty JSON array |
| Same exact CDX date range for the non-www and trailing-slash variants | Both returned empty JSON arrays |
| Wayback Availability API on December 28, 29, and 30 and at the end of December 31 UTC | Each returned capture `20251227144355` as closest, with status 200 and available true |
| Replay response for `20251227144355id_` | HTTP 200 and `Memento-Datetime: Sat, 27 Dec 2025 14:43:55 GMT`. The original URL and original response date also matched |

The December 27 capture at 14:43:55 UTC was the latest valid snapshot found before the cutoff. Its preserved HTML contains the Slickcharts Dow Jones ranking table and the extracted top 20 match the prior run in rank order. The script replays this pinned snapshot. Changing it requires verifying a newer eligible capture and updating the pinned timestamp.

- [Exact CDX query](https://web.archive.org/cdx/search/cdx?url=www.slickcharts.com%2Fdowjones&matchType=exact&from=20251228&to=20251231&output=json)
- [Availability query at the cutoff](https://archive.org/wayback/available?url=www.slickcharts.com%2Fdowjones&timestamp=20251231235959)
- [Verified replay](https://web.archive.org/web/20251227144355id_/https://www.slickcharts.com/dowjones)
