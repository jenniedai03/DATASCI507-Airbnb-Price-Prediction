#!/usr/bin/env python3
"""Profile the original Inside Airbnb listings file without downloading data."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


HF_REVISION = "9bc77d03f2a6bc9df04f04d6bd692e2365624d24"
HF_REPO = "https://huggingface.co/datasets/Trungdaik/Airbnb_price_prediction_Project"
INSIDE_AIRBNB_URL = (
    "https://data.insideairbnb.com/brazil/rj/rio-de-janeiro/2026-03-30/data/listings.csv.gz"
)
EXPECTED_SHA256 = "e51d3af3d65fb3a7faae58c300d21b326c346d36aee1ca256dd04228bf6424b2"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(path):
    """Count each CSV record once. Quote checks use positive targets only."""
    ids = set()
    hosts = set()
    neighbourhoods = set()
    labelled_hosts = Counter()
    labelled_neighbourhoods = Counter()
    scrape_dates = Counter()
    scrape_ids = Counter()
    room_counts = Counter()
    price_by_room = defaultdict(list)
    positive_prices = []
    missing_values = Counter()
    exact_amenities = {"Beachfront": 0, "Elevator": 0, "Kitchen": 0}
    mentions_beachfront = 0
    quote_codes = Counter()
    quote_symbols = Counter()
    quote_checkins = []
    missing_price = nonpositive_price = 0
    quote_comparable = quote_matches = currency_conflicts = 0
    row_count = 0

    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        for row in reader:
            row_count += 1
            ids.add(row["id"])
            hosts.add(row["host_id"])
            neighbourhood = row["neighbourhood_cleansed"]
            neighbourhoods.add(neighbourhood)
            scrape_dates[row["last_scraped"]] += 1
            scrape_ids[row["scrape_id"]] += 1
            room = row["room_type"]
            room_counts[room] += 1
            if not row["price"].strip():
                missing_price += 1
                continue
            price = Decimal(row["price"].strip().removeprefix("$").replace(",", ""))
            if price <= 0:
                nonpositive_price += 1
                continue

            tags = json.loads(row["amenities"] or "[]")
            for name in exact_amenities:
                exact_amenities[name] += name in tags
            mentions_beachfront += any("beachfront" in tag.casefold() for tag in tags)
            positive_prices.append(price)
            price_by_room[room].append(price)
            labelled_hosts[row["host_id"]] += 1
            labelled_neighbourhoods[neighbourhood] += 1
            missing_values.update(key for key, value in row.items() if not value.strip())
            if row["price_quote_checkin_date"]:
                quote_checkins.append(row["price_quote_checkin_date"])
            if row["price_quote_price_per_night"]:
                quote_comparable += 1
                quote_matches += Decimal(row["price_quote_price_per_night"]) == price

            raw = json.loads(row["price_quote_raw"]) if row["price_quote_raw"] else {}
            quote = raw.get("quote") or {}
            code = quote.get("currency") or "missing"
            symbols = set()
            for item in quote.get("raw_price_line_items") or []:
                symbol = re.sub(r"[\d\s.,+\-]", "", item.get("price_string") or "")
                if symbol:
                    symbols.add(symbol)
            quote_codes[code] += 1
            quote_symbols[", ".join(sorted(symbols)) or "missing"] += 1
            currency_conflicts += code == "USD" and "R$" in symbols

    if not positive_prices:
        raise ValueError("The input contains no positive prices.")
    percentiles = statistics.quantiles(positive_prices, n=100, method="inclusive")
    digest = sha256_file(path)
    return {
        "source": {
            "filename": path.name,
            "file_bytes": path.stat().st_size,
            "sha256": digest,
            "matches_pinned_file": digest == EXPECTED_SHA256,
            "hugging_face_revision": HF_REVISION,
            "pinned_url": f"{HF_REPO}/resolve/{HF_REVISION}/listings.csv.gz",
            "corresponding_inside_airbnb_url": INSIDE_AIRBNB_URL,
        },
        "listings": {
            "rows": row_count,
            "columns": len(columns),
            "distinct_listing_ids": len(ids - {""}),
            "distinct_host_ids": len(hosts - {""}),
            "distinct_neighbourhoods": len(neighbourhoods - {""}),
            "room_type_counts": room_counts,
            "scrape_id_counts": scrape_ids,
            "last_scraped_counts": scrape_dates,
        },
        "target": {
            "field": "price",
            "units": "listed price units",
            "missing": missing_price,
            "nonpositive": nonpositive_price,
            "positive": len(positive_prices),
            "missing_percent": round(100 * missing_price / row_count, 4),
            "positive_price_summary": {
                "minimum": float(min(positive_prices)),
                "p25": float(percentiles[24]),
                "median": float(statistics.median(positive_prices)),
                "p75": float(percentiles[74]),
                "p99": float(percentiles[98]),
                "maximum": float(max(positive_prices)),
            },
        },
        "positive_target_listings": {
            "exact_amenity_tag_counts": exact_amenities,
            "any_amenity_mentions_beachfront": mentions_beachfront,
            "distinct_hosts": len(labelled_hosts.keys() - {""}),
            "distinct_neighbourhoods": len(labelled_neighbourhoods.keys() - {""}),
            "room_types": {
                room: {"count": len(prices), "median": float(statistics.median(prices))}
                for room, prices in sorted(price_by_room.items())
            },
            "missing_by_column": {key: missing_values[key] for key in columns},
            "with_comparable_per_night_quote": quote_comparable,
            "price_equals_per_night_quote": quote_matches,
            "with_quote_checkin_date": len(quote_checkins),
            "earliest_quote_checkin": min(quote_checkins, default=None),
            "latest_quote_checkin": max(quote_checkins, default=None),
            "raw_quote_currency_code_counts": quote_codes,
            "raw_quote_line_item_symbol_counts": quote_symbols,
            "usd_code_with_brazilian_real_line_item_symbol": currency_conflicts,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/listings.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("results/data_audit.json"))
    args = parser.parse_args()
    result = audit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({result['listings']['rows']:,} listings)")


if __name__ == "__main__":
    main()
