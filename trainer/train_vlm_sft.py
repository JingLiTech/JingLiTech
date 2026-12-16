"""Compatibility entry point for the shared Qwen3 VLM trainer."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from trainer.train import main
    main("2a")
