#!/usr/bin/env python3
"""
run_sentiment_pipeline.py

Fetch the last day's CoinDesk articles via the Data-API v1 `/news/v1/search` endpoint
(using a for‐loop capped at MAX_PAGES), then run sentiment pipeline stages 2–4.
"""

import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import matplotlib as mpl
from tqdm import tqdm

from sentiment_pipeline import (
    build_week_dirs,
    stage2_add_columns,
    stage3_sentiment_and_plots,
    stage4_confusion,
)

# --------------------------- Settings
BASE_DIR         = Path(r"C:\Users\clarity\PycharmProjects\FINS5545\project")
WHITE_BACKGROUND = True      # False → dark background style
THR              = 0.05      # |compound| threshold for sentiment

API_KEY       = "b55c072eeb16791293fe8f95b8f5fe413b74ef24716ec9f08b291cfe59df444d"
API_SEARCH    = "https://data-api.coindesk.com/news/v1/search"
PAGE_SIZE     = 10         # articles per page (max 200)
MAX_PAGES     = 100         # stop after fetching 100 pages
SEARCH_STRING = "*"         # wildcard to match all articles
SOURCE_KEY    = "coindesk"  # required news source key

# --------------------------- Fetch last day articles

def fetch_last_day_articles(api_key: str, page_size: int = PAGE_SIZE) -> pd.DataFrame:
    """
    Fetch up to MAX_PAGES pages from `/news/v1/search`,
    filtering to the last 24 hours of articles.
    """
    now     = datetime.utcnow()
    day_ago = now - timedelta(days=1)
    start_str = day_ago.strftime('%Y-%m-%dT%H:%M:%SZ')
    end_str   = now.strftime('%Y-%m-%dT%H:%M:%SZ')

    all_articles = []
    with tqdm(total=MAX_PAGES, desc="Fetching pages", unit="page") as pbar:
        for page in range(1, MAX_PAGES + 1):
            params = {
                "api_key":       api_key,
                "limit":         page_size,
                "page":          page,
                "source_key":    SOURCE_KEY,
                "search_string": SEARCH_STRING,
                "sort_by":       "publish_date:desc",
                "startDate":     start_str,
                "endDate":       end_str,
            }
            resp = requests.get(API_SEARCH, params=params)
            try:
                resp.raise_for_status()
            except requests.exceptions.HTTPError:
                print(f"[ERROR] page {page} → {resp.status_code} {resp.text}")
                break

            batch = resp.json().get("Data", [])
            if not batch:
                break

            all_articles.extend(batch)
            pbar.update(1)

    return pd.DataFrame(all_articles)

# --------------------------- Main pipeline

def main() -> None:
    # Apply style
    if WHITE_BACKGROUND:
        mpl.rcdefaults()
    else:
        mpl.pyplot.style.use("dark_background")

    # Prepare week directories
    dirs = build_week_dirs(BASE_DIR)

    # Fetch last day's articles (capped pages)
    raw = fetch_last_day_articles(API_KEY)
    now     = datetime.utcnow()
    day_ago = now - timedelta(days=1)
    print(f"\nFetched {len(raw):,} articles from last 24 hours "
          f"({day_ago.isoformat()}Z – {now.isoformat()}Z)\n")

    # Normalize column names to lowercase for consistent mapping
    raw.columns = raw.columns.str.lower()

    # Map any date field to 'time'
    date_fields = ["published_on", "datepublished", "published_at", "publish_date", "date"]
    for field in date_fields:
        if field in raw.columns:
            raw = raw.rename(columns={field: "time"})
            break
    else:
        raise KeyError(f"None of {date_fields} found in fetched columns: {list(raw.columns)}")

    # Map text fields to lowercase names
    text_map = {"title": "title", "headline": "title", "subtitle": "title"}
    for src, dst in text_map.items():
        if src in raw.columns:
            raw = raw.rename(columns={src: dst})
            break
    if "body" in raw.columns:
        raw = raw.rename(columns={"body": "body"})
    elif "content" in raw.columns:
        raw = raw.rename(columns={"content": "body"})

    # Combine title & body into 'text'
    titles = raw.get("title", pd.Series("", index=raw.index)).fillna("")
    bodies = raw.get("body",  pd.Series("", index=raw.index)).fillna("")
    raw["text"] = titles + "\n\n" + bodies

    clean = stage2_add_columns(raw)

    sent = stage3_sentiment_and_plots(clean, dirs, thr=THR)

    stage4_confusion(sent, dirs)

    print("Done!")
    print("Clean CSV ->", (dirs["data_dir"] / "clean_news_timeseries.csv").resolve())
    print("Plots     ->", dirs["fig_dir"].resolve())

if __name__ == '__main__':
    main()
