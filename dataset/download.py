"""Download VGC replays from Pokemon Showdown in bulk.

Usage:
  cd project_root
  .venv\\Scripts\\activate
  python model/dataset/download.py --format gen9doublesou --count 200
"""

import sys
import argparse
import asyncio
from pathlib import Path

_project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_project_root / "scraper" / "ShowdownScraper"))

from src.scraper.downloader import ReplayDownloader
from src.scraper.parser import ReplayParser
from src.models.state import TrainingSample, GameState
import json
import orjson

REPLAYS_DIR = _project_root / "scraper" / "ShowdownScraper" / "data" / "replays"
DATASET_DIR = _project_root / "model" / "dataset" / "samples"


async def download_replays(format_str: str, count: int = 100):
    """Download replay logs and parse them into TrainingSample JSONs."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    REPLAYS_DIR.mkdir(parents=True, exist_ok=True)

    downloader = ReplayDownloader(output_dir=str(REPLAYS_DIR))
    parser = ReplayParser()

    # Search for replays
    replay_ids = await downloader.search_replays(format_str, page=1, limit=count)
    total = min(len(replay_ids), count)
    print(f"Found {len(replay_ids)} replays, downloading {total}...")

    samples = []

    for i, rid in enumerate(replay_ids[:total]):
        try:
            # Download log
            log_path = await downloader.download(rid)
            if not log_path:
                continue

            # Parse
            states = parser.parse_file(str(log_path))
            for s in states:
                if s.turn == 0 or len(s.ally.active) < 2:
                    continue
                if not s.moves_this_turn:
                    continue

                # Create training sample
                sample = TrainingSample(
                    state=s,
                    replay_id=rid,
                    turn_number=s.turn,
                    result=None,
                )

                # Save individual JSON
                out_path = DATASET_DIR / f"{rid}_turn{s.turn:04d}.json"
                out_path.write_bytes(orjson.dumps(
                    sample.model_dump(),
                    option=orjson.OPT_INDENT_2,
                ))
                samples.append(sample)

            if (i + 1) % 10 == 0:
                print(f"  ... {i + 1}/{total} replays, {len(samples)} samples")

        except Exception as e:
            print(f"  Error processing {rid}: {e}")
            continue

    # Save summary
    summary_path = DATASET_DIR / "summary.json"
    summary = {
        "format": format_str,
        "total_replays": total,
        "total_samples": len(samples),
        "replay_ids": [str(rid) for rid in replay_ids[:total]],
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\nDone! {len(samples)} training samples saved to {DATASET_DIR}")
    return samples


def main():
    parser = argparse.ArgumentParser(description="Download VGC replays for training")
    parser.add_argument("--format", default="gen9doublesou", help="Showdown format string")
    parser.add_argument("--count", type=int, default=100, help="Number of replays to download")
    args = parser.parse_args()

    asyncio.run(download_replays(args.format, args.count))


if __name__ == "__main__":
    main()
