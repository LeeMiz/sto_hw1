"""Preserve source snapshots and download separate Yahoo Finance price windows."""

import gzip
import json
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from io import StringIO

import pandas as pd
import requests
from bs4 import BeautifulSoup

SOURCE = "https://www.slickcharts.com/dowjones"
ARCHIVE_TIMESTAMP = "20251227144355"
ARCHIVE = f"https://web.archive.org/web/{ARCHIVE_TIMESTAMP}id_/{SOURCE}"
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"
NASDAQ_TICKERS = {"MSFT", "AMGN", "AAPL", "AMZN", "HON", "NVDA"}
START = "2000-01-01"
END = "2025-12-31"
PURCHASE_DATE = "2026-01-02"


def parse_universe(html, source_url, retrieval_date, ranking_date, status):
    for table in BeautifulSoup(html, "html.parser").find_all("table"):
        rows = []
        for row in table.select("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in row.select("td")]
            if len(cells) >= 4 and cells[0].isdigit() and cells[3].endswith("%"):
                company = row.select("td")[1]
                for extra in company.select(".text-muted, small"):
                    extra.decompose()
                company_link = company.find("a")
                cells[1] = (company_link or company).get_text(" ", strip=True)
                if cells[2] == "AMZN" and cells[1] == "Amazon.com, Inc.amazon.com":
                    cells[1] = "Amazon.com, Inc."
                rows.append((int(cells[0]), cells[1], cells[2],
                             float(cells[3][:-1]) / 100))
        if len(rows) >= 20:
            universe = pd.DataFrame(rows[:20], columns=[
                "rank", "company_name", "ticker", "index_weight"])
            return universe.assign(source_url=source_url, retrieval_date=retrieval_date,
                                   ranking_date=ranking_date, ranking_status=status)
    raise ValueError("No Slickcharts ranking table with 20 records")


def archive_capture(source_url):
    match = re.fullmatch(r"https://web\.archive\.org/web/(\d{14})(?:id_)?/"
                         + re.escape(SOURCE), source_url)
    if not match:
        raise ValueError("Expected a dated Wayback capture of the official Slickcharts URL")
    capture = datetime.strptime(match[1], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    if capture.date() > datetime.fromisoformat(END).date():
        raise ValueError("Slickcharts capture is after December 31, 2025 UTC")
    return capture


def collect_universe(raw, retrieval_date):
    capture = archive_capture(ARCHIVE)
    path = raw / f"slickcharts-{capture:%Y%m%d}.html"
    csv_path = raw / "universe_snapshot.csv"
    if path.exists():
        payload = path.read_bytes()
        if csv_path.exists():
            cached = pd.read_csv(csv_path, keep_default_na=False)
            if not cached.empty and cached["source_url"].eq(ARCHIVE).all():
                retrieval_date = cached["retrieval_date"].iloc[0]
    else:
        response = requests.get(ARCHIVE, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        memento = response.headers.get("Memento-Datetime")
        if not memento or parsedate_to_datetime(memento) != capture:
            raise ValueError("Wayback replay timestamp differs from the selected capture")
        payload = response.content
    decoded = gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload
    universe = parse_universe(decoded.decode("utf-8", errors="replace"), ARCHIVE,
                              retrieval_date, capture.date().isoformat(), "pre_year_archive")
    universe["archive_capture_utc"] = capture.isoformat()
    if not path.exists():
        path.write_bytes(payload)
    if not csv_path.exists() or csv_path.read_text(encoding="utf-8") != universe.to_csv(
            index=False, float_format="%.8g"):
        universe.to_csv(csv_path, index=False, float_format="%.8g")
    return universe


def yahoo_chart(ticker, start, end, path, refresh):
    def timestamp(value):
        return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())

    if path.exists() and not refresh:
        payload = path.read_bytes()
    else:
        response = requests.get(
            CHART + ticker, timeout=25, headers={"User-Agent": "Mozilla/5.0"},
            params={"period1": timestamp(start), "period2": timestamp(end), "interval": "1d"})
        response.raise_for_status()
        payload = response.content
    chart = json.loads(payload)["chart"]
    if chart["error"] or not chart["result"]:
        raise ValueError(f"Yahoo chart error for {ticker}: {chart['error']}")
    result = chart["result"][0]
    metadata = result["meta"]
    if metadata["symbol"] != ticker or metadata["currency"] != "USD":
        raise ValueError(f"Unexpected Yahoo symbol or currency for {ticker}")
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    dates = dates.tz_convert(metadata["exchangeTimezoneName"]).normalize().tz_localize(None)
    indicators = result["indicators"]
    data = pd.DataFrame(indicators["quote"][0], index=dates).rename(columns=str.title)
    if indicators.get("adjclose"):
        data["Adj Close"] = indicators["adjclose"][0]["adjclose"]
        path.write_bytes(payload)
    return data


def download_opening(raw, ticker, refresh=False):
    path = raw / f"{ticker}_opening.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="Date", parse_dates=True)
    exchange = "nasdaq" if ticker in NASDAQ_TICKERS else "nyse"
    url = f"https://chartexchange.com/symbol/{exchange}-{ticker.lower()}/historical/"
    source_path = raw / f"{ticker}_chartexchange.html"
    if source_path.exists() and not refresh:
        payload = source_path.read_bytes()
    else:
        response = requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        payload = response.content
    soup = BeautifulSoup(payload, "html.parser")
    for row in soup.select("tr"):
        fields = [cell.get_text(strip=True) for cell in row.find_all("td", recursive=False)]
        if not fields or fields[0] != PURCHASE_DATE:
            continue
        headers = [cell.get_text(" ", strip=True) for cell in row.find_parent("table").select("thead th")]
        if (len(fields) != len(headers) or not headers[0].startswith("Date")
                or headers[1:5] != ["Open", "High", "Low", "Close"]):
            raise ValueError(f"Unexpected openings table for {ticker}: {headers}")
        headers[0] = "Date"
        data = pd.DataFrame([fields], columns=headers).assign(
            source_url=url, retrieval_method="source_page")
        source_path.write_bytes(payload)
        data.to_csv(path, index=False)
        return pd.read_csv(path, index_col="Date", parse_dates=True)
    raise ValueError(f"ChartExchange has no {PURCHASE_DATE} session for {ticker}")


def download_prices(raw, ticker, refresh=False):
    path = raw / f"{ticker}_history.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="Date", parse_dates=True)
    start, end = START, "2026-01-01"
    try:
        data = yahoo_chart(ticker, start, end, raw / f"{ticker}_yahoo.json", refresh)
    except (requests.RequestException, ValueError, KeyError) as chart_error:
        try:
            import yfinance as yf

            data = yf.Ticker(ticker).history(
                start=start, end=end, interval="1d", auto_adjust=False,
                actions=True, keepna=True, raise_errors=True, timeout=15)
        except Exception as error:
            raise ValueError(f"Yahoo chart: {chart_error}; yfinance: {error}") from error
    required = "Adj Close"
    if data.empty or required not in data:
        raise ValueError(f"No {required} data for {ticker}")
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)
    data.index.name = "Date"
    # Keep the provider's fields for audit and reproduce the same precision on replay.
    csv = data.to_csv()
    path.write_text(csv, encoding="utf-8")
    return pd.read_csv(StringIO(csv), index_col="Date", parse_dates=True)
