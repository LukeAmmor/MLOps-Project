"""Create .env from .env.example with freshly generated RustFS credentials.

Standard library only, so it runs before the virtual environment exists.
Refuses to overwrite an existing .env. Never prints the generated secrets.
"""
import secrets
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / ".env.example"
TARGET = ROOT / ".env"

# Letters and digits only: safe in Docker Compose interpolation, shells and URLs.
ALPHABET = string.ascii_letters + string.digits
GENERATED = {
    "RUSTFS_ACCESS_KEY": 20,  # ~119 bits
    "RUSTFS_SECRET_KEY": 40,  # ~238 bits
}


def random_key(length: int) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(length))


def main() -> int:
    if TARGET.exists():
        print(f"{TARGET} already exists, leaving it untouched.")
        return 1

    lines = []
    for line in TEMPLATE.read_text().splitlines():
        key = line.split("=", 1)[0].strip()
        if key in GENERATED and not line.lstrip().startswith("#"):
            line = f"{key}={random_key(GENERATED[key])}"
        lines.append(line)

    # Create with owner-only permissions from the start (no world-readable window).
    TARGET.touch(mode=0o600)
    TARGET.write_text("\n".join(lines) + "\n")
    print(f"Wrote {TARGET} (mode 600) with new values for: {', '.join(GENERATED)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
