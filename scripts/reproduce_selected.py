"""Повторная оценка выбранных конфигураций LA-SATF из раздела 6.7."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "results/selected"
    for ds in ("beauty", "games", "ml1m"):
        for mode in ("zero", "pad", "bos"):
            path = root / f"configs/selected_{ds}_{mode}.json"
            cfg = json.loads(path.read_text())
            assert cfg["datasets"] == [ds] and cfg["models"] == [mode]
            assert cfg["k"] == 50 and cfg["seeds"] == [17, 29, 43]
            print(ds, mode, cfg["tensor"], flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable, "-m", "satf_padding.experiment",
                                "--config", str(path), "--output", str(output)],
                               cwd=root, check=True)
    if not args.dry_run:
        subprocess.run([sys.executable, "scripts/summarize.py", "--results", str(output)],
                       cwd=root, check=True)

if __name__ == "__main__":
    main()
