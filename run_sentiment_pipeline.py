#!/usr/bin/env python3
"""
run_sentiment_pipeline.py

Fetch CoinDesk daily RSS feed (including full content), save locally,
then load and run sentiment pipeline stages 2–4 using full article text.
"""

import os
from datetime import datetime
import feedparser
from bs4 import BeautifulSoup
import pandas as pd
from pathlib import Path
import matplotlib as mpl

from sentiment_pipeline import (
    build_week_dirs,
    stage2_add_columns,
    stage3_sentiment_and_plots,
    stage4_confusion,
)

# --------------------------- Settings
BASE_DIR         = Path(r'C:\Users\clarity\PycharmProjects\FINS5545\project')
DATA_DIR         = BASE_DIR / 'data'
FEED_URL         = 'https://feeds.feedburner.com/CoinDesk'
WHITE_BACKGROUND = True      # False → dark background style
THR              = 0.05      # |compound| threshold for sentiment

# --------------------------- RSS fetch & save

def fetch_and_save_rss(feed_url: str, data_dir: Path) -> Path:
    """
    Fetch CoinDesk RSS feed and save entries (with full content) to CSV in data_dir.
    Returns the path to the saved CSV file.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    feed = feedparser.parse(feed_url)
    articles = []

    for entry in feed.entries:
        date = entry.get('published', entry.get('updated', ''))
        title = entry.get('title', '')
        link = entry.get('link', '')

        body = ''
        # Prefer <content:encoded> if available
        if hasattr(entry, 'content') and entry.content:
            html = entry.content[0].value
            soup = BeautifulSoup(html, 'html.parser')
            paras = soup.find_all('p')
            body = '\n\n'.join(p.get_text(strip=True) for p in paras if p.get_text(strip=True))
        else:
            # Fallback to RSS summary
            body = entry.get('summary', '')

        articles.append({'date': date, 'title': title, 'body': body, 'link': link})

    df = pd.DataFrame(articles)
    date_str = datetime.utcnow().strftime('%Y-%m-%d')
    file_path = data_dir / f"{date_str}.csv"
    df.to_csv(file_path, index=False)
    print(f"[fetch_and_save_rss] Saved {len(df)} articles → {file_path}")
    return file_path

# --------------------------- Main pipeline

def main() -> None:
    # Apply style
    if WHITE_BACKGROUND:
        mpl.rcdefaults()
    else:
        mpl.pyplot.style.use('dark_background')

    # Prepare directories for this week
    dirs = build_week_dirs(BASE_DIR)

    # Step 1: Fetch RSS and save locally (uses entry.content for full text)
    csv_path = fetch_and_save_rss(FEED_URL, DATA_DIR)

    # Step 2: Load from local CSV
    raw = pd.read_csv(csv_path)
    print(f"Loaded {len(raw):,} articles from {csv_path}")

    # Combine title and body into a single text field
    raw['text'] = raw['title'].fillna('') + '\n\n' + raw['body'].fillna('')

    # Stage 2: add sentiment and other features based on 'text'
    clean = stage2_add_columns(raw)

    # Stage 3: compute sentiment metrics and generate plots
    sent = stage3_sentiment_and_plots(clean, dirs, thr=THR)

    # Stage 4: confusion matrix or other evaluation
    stage4_confusion(sent, dirs)

    print("Done!")
    print("Clean CSV →", (dirs['data_dir'] / 'clean_news_timeseries.csv').resolve())
    print("Plots     →", dirs['fig_dir'].resolve())

if __name__ == '__main__':
    main()
