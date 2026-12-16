"""Collect the same five searches each day, before choosing any events."""
import json
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from src.epochal_client import EpochalClient, normalize_accept_datetime


def searches(day: date) -> dict[str, str]:
    today = f"{day:%B} {day.day}, {day.year}"
    month = f"{day:%B %Y}"
    return {
        "calendar": f"{month} calendar upcoming economic releases government data meetings schedule",
        "news": f"World news headlines {today} international business politics science",
        "finance": f"{today} stock markets close bonds commodities currencies market wrap",
        "metaculus": f"site:metaculus.com/questions/ {month} open forecast questions",
        "polymarket": f"site:polymarket.com/event/ {month} prediction market odds will",
    }


def daily_sources(day: date, archive: Path, client: EpochalClient | None = None):
    """Read cached searches offline by default. Never replace an earlier response."""
    cutoff = datetime.fromisoformat(normalize_accept_datetime(day.isoformat()))
    for kind, query in searches(day).items():
        path = archive / f"{day}-{kind}.json"
        if not path.exists() and client is not None:
            response = client.time_portal_search(query, day.isoformat(), max_results=20)
            archive.mkdir(parents=True, exist_ok=True, mode=0o700)
            with path.open("x", encoding="utf-8") as f:
                json.dump(asdict(response), f)
        data = json.loads(path.read_bytes())
        if data["query"] != query or datetime.fromisoformat(data["as_of"]) != cutoff:
            raise ValueError(f"Wrong archive date or query in {path}")
        for r in data["results"]:
            if not r.get("published_at") or not r.get("title") or not r.get("url"):
                continue
            published = datetime.fromisoformat(r["published_at"])
            if published.tzinfo is None or published > cutoff:
                raise ValueError(f"Invalid publication time in {path}")
            url = urlsplit(r["url"])
            if url.scheme not in ("http", "https") or not url.hostname or not url.path.strip("/"):
                continue
            if kind in ("news", "finance") and cutoff - published > timedelta(days=2):
                continue
            text = r["title"]
            host = url.hostname.removeprefix("www.")
            if kind in ("metaculus", "polymarket"):
                # Even an old page may show the winning option or updated odds.
                if host != f"{kind}.com":
                    continue
                prefix = "/event/" if kind == "polymarket" else "/questions/"
                if not url.path.startswith(prefix):
                    continue
                text = text.split("|")[0].split(" Odds &")[0].strip()
            elif host in ("polymarket.com", "metaculus.com"):
                continue
            else:
                text += " " + r["snippet"][:420 if kind == "calendar" else 110]
            yield dict(kind=kind, as_of=data["as_of"], text=" ".join(text.split()), url=r["url"],
                       stamp=r["published_at"], request=data["request_id"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=date.fromisoformat)
    parser.add_argument("archive", type=Path, help="Private directory for Epochal results")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing searches from Epochal")
    args = parser.parse_args()
    for source in daily_sources(args.day, args.archive, EpochalClient() if args.fetch else None):
        print(json.dumps(source, ensure_ascii=False))
