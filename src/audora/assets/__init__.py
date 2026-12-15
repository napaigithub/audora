"""Files that ship inside the package (the AUDORA logo)."""
from pathlib import Path


def logo_path() -> Path:
    return Path(__file__).with_name("audora.png")
