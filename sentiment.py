"""OFFLINE sentiment preprocessing with a local ollama model.

Pipeline (run MANUALLY, never inside a backtest or the trading loop):
  1. Drop raw text (headlines/news) into ``sentiment_raw/`` as .jsonl, .csv, or
     .txt files (see README for formats).
  2. ``python sentiment.py build`` runs a local ollama model over each item,
     mapping it to a score in [-1.0, 1.0], and writes a TIMESTAMPED parquet to
     ``data/sentiment/sentiment.parquet``.
  3. Backtests / live read that parquet via :func:`join_sentiment`, which attaches
     to each bar ONLY sentiment dated at or before the bar's OPEN (no look-ahead).

The model runs here and ONLY here. Everything downstream reads numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import timezone
from pathlib import Path

import pandas as pd

from config import (
    SENTIMENT_PARQUET,
    SENTIMENT_RAW_DIR,
    ensure_dirs,
    get_config,
)
from logging_config import get_logger, setup_logging

logger = get_logger(__name__)

MARKET_LABEL = "MARKET"
_SYSTEM_PROMPT = (
    "You are a financial-news sentiment classifier. Read the text and reply with "
    "ONLY a single decimal number between -1.0 (very bearish) and 1.0 (very "
    "bullish), where 0.0 is neutral. Output the number and nothing else."
)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class RawItem:
    """One raw text item to be scored."""

    timestamp: pd.Timestamp
    symbol: str
    text: str


# --------------------------------------------------------------------------- #
# Scoring (ollama) — the ONLY place a model runs
# --------------------------------------------------------------------------- #
def _parse_score(content: str) -> float:
    m = _NUM_RE.search(content or "")
    if not m:
        logger.warning("No number found in model reply %r; using 0.0", content)
        return 0.0
    return max(-1.0, min(1.0, float(m.group())))


def score_text(text: str, model: str | None = None, *, host: str | None = None) -> float:
    """Map a single text to a sentiment score in [-1.0, 1.0] via a local model."""
    import ollama

    model = model or get_config().sentiment_model
    client = ollama.Client(host=host) if host else ollama
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": text.strip()},
        ],
        options={"temperature": 0.0},
    )
    return _parse_score(resp["message"]["content"])


# --------------------------------------------------------------------------- #
# Raw input loading
# --------------------------------------------------------------------------- #
def _to_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _parse_filename_ts(token: str) -> pd.Timestamp | None:
    """Parse a filesystem-safe ISO token like ``2024-03-01T13-30-00Z``."""
    token = token.replace("Z", "")
    try:
        if "T" in token:
            date_part, time_part = token.split("T", 1)
            time_part = time_part.replace("-", ":")
            return _to_utc(f"{date_part}T{time_part}")
        return _to_utc(token)
    except Exception:  # noqa: BLE001
        return None


def _row_to_item(row: dict) -> RawItem | None:
    text = (row.get("text") or row.get("headline") or row.get("title") or "").strip()
    if not text:
        return None
    ts = row.get("timestamp") or row.get("time") or row.get("date")
    if ts is None:
        return None
    symbol = (row.get("symbol") or row.get("ticker") or MARKET_LABEL).strip().upper()
    return RawItem(_to_utc(ts), symbol, text)


def load_raw_items(raw_dir: Path = SENTIMENT_RAW_DIR) -> list[RawItem]:
    """Load raw items from .jsonl / .csv / .txt files under ``raw_dir``."""
    raw_dir = Path(raw_dir)
    items: list[RawItem] = []
    if not raw_dir.exists():
        logger.warning("Sentiment raw dir %s does not exist", raw_dir)
        return items

    for path in sorted(raw_dir.iterdir()):
        suffix = path.suffix.lower()
        try:
            if suffix == ".jsonl":
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        it = _row_to_item(json.loads(line))
                        if it:
                            items.append(it)
            elif suffix == ".csv":
                with path.open(newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        it = _row_to_item(row)
                        if it:
                            items.append(it)
            elif suffix == ".txt":
                stem = path.stem.split("_")
                ts = _parse_filename_ts(stem[0]) if stem else None
                if ts is None:
                    ts = pd.Timestamp(path.stat().st_mtime, unit="s", tz=timezone.utc)
                symbol = stem[1].upper() if len(stem) > 1 and stem[1].isalpha() else MARKET_LABEL
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        items.append(RawItem(ts, symbol, line))
        except Exception as exc:  # noqa: BLE001 - never let one bad file kill the run
            logger.warning("Skipping unreadable raw file %s: %s", path.name, exc)

    logger.info("Loaded %d raw sentiment items from %s", len(items), raw_dir)
    return items


# --------------------------------------------------------------------------- #
# Build the static parquet
# --------------------------------------------------------------------------- #
def build_sentiment(
    raw_dir: Path = SENTIMENT_RAW_DIR,
    out_path: Path = SENTIMENT_PARQUET,
    model: str | None = None,
) -> pd.DataFrame:
    """Score every raw item offline and write a timestamped parquet."""
    ensure_dirs()
    model = model or get_config().sentiment_model
    items = load_raw_items(raw_dir)
    if not items:
        raise RuntimeError(f"No raw sentiment items found in {raw_dir}")

    rows = []
    for i, it in enumerate(items, 1):
        try:
            score = score_text(it.text, model)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            logger.warning("Scoring failed for item %d (%s); using 0.0: %s", i, it.symbol, exc)
            score = 0.0
        rows.append(
            {"timestamp": it.timestamp, "symbol": it.symbol, "text": it.text, "score": score}
        )
        if i % 20 == 0:
            logger.info("Scored %d/%d items", i, len(items))

    df = (
        pd.DataFrame(rows)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    df.to_parquet(Path(out_path))
    logger.info("Wrote %d sentiment rows -> %s", len(df), out_path)
    return df


def load_sentiment(path: Path = SENTIMENT_PARQUET) -> pd.DataFrame:
    """Load the sentiment parquet, sorted by UTC timestamp."""
    df = pd.read_parquet(Path(path))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# No-look-ahead join
# --------------------------------------------------------------------------- #
def join_sentiment(
    bars: pd.DataFrame,
    sentiment: pd.DataFrame,
    symbol: str | None = None,
    *,
    roll: int = 3,
) -> pd.DataFrame:
    """Attach sentiment to bars using ONLY sentiment dated at/before each bar's open.

    Adds two columns:
      * ``sentiment``      — most recent score as of the bar's open.
      * ``sentiment_roll`` — trailing mean of the last ``roll`` scores as of the open.

    Uses a backward ``merge_asof`` (sentiment_ts <= bar_open_ts) and asserts the
    no-look-ahead invariant at runtime.
    """
    out = bars.copy()
    if sentiment is None or sentiment.empty:
        out["sentiment"] = 0.0
        out["sentiment_roll"] = 0.0
        return out

    sent = sentiment.copy()
    sent["timestamp"] = pd.to_datetime(sent["timestamp"], utc=True)
    if symbol is not None and "symbol" in sent.columns:
        sent = sent[sent["symbol"].isin([symbol.upper(), MARKET_LABEL])]
    sent = sent.sort_values("timestamp").reset_index(drop=True)
    if sent.empty:
        out["sentiment"] = 0.0
        out["sentiment_roll"] = 0.0
        return out

    sent["roll"] = sent["score"].rolling(roll, min_periods=1).mean()
    sent["sent_ts"] = sent["timestamp"]  # keep for the look-ahead assertion

    left = out.reset_index().sort_values("timestamp")
    merged = pd.merge_asof(
        left,
        sent[["timestamp", "score", "roll", "sent_ts"]],
        on="timestamp",
        direction="backward",
        allow_exact_matches=True,
    )

    # Hard no-look-ahead guarantee: every contributing sentiment is at/before open.
    used = merged.dropna(subset=["sent_ts"])
    assert (used["sent_ts"] <= used["timestamp"]).all(), "look-ahead detected in sentiment join"

    merged = merged.set_index("timestamp")
    out["sentiment"] = merged["score"].reindex(out.index).fillna(0.0).to_numpy()
    out["sentiment_roll"] = merged["roll"].reindex(out.index).fillna(0.0).to_numpy()
    return out


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="OFFLINE sentiment scoring with a local ollama model. "
        "Run manually; never invoked by a backtest or the trading loop."
    )
    parser.add_argument("command", choices=["build"], help="build the sentiment parquet")
    parser.add_argument("--raw", type=Path, default=SENTIMENT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=SENTIMENT_PARQUET)
    parser.add_argument("--model", default=None, help="ollama model (default: SENTIMENT_MODEL)")
    args = parser.parse_args()

    setup_logging()
    df = build_sentiment(args.raw, args.out, args.model)
    print(f"Scored {len(df)} items -> {args.out}")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    _main()
