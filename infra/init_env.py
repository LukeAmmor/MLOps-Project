"""Create or complete .env from .env.example, generating every secret.

Standard library only, so it runs before any virtual environment or image exists.
- No .env yet: writes it from the template, replacing each "changeme" value.
- .env exists: leaves every existing line untouched and only appends the
  variables it is missing (so new phases can add secrets without rotating old ones).
Never prints values. The file is created with owner-only permissions.
"""
import secrets
import string
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / ".env.example"
TARGET = ROOT / ".env"

PLACEHOLDER = "changeme"
# Letters and digits only: safe in Docker Compose interpolation, shells and URLs.
ALPHABET = string.ascii_letters + string.digits
LENGTHS = {"RUSTFS_ACCESS_KEY": 20}  # every other generated value: 40 (~238 bits)


def random_value(key: str) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(LENGTHS.get(key, 40)))


def parse(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, value = line.split("=", 1)
    return key.strip(), value.strip()


def render(key: str, value: str) -> str:
    return f"{key}={random_value(key) if value == PLACEHOLDER else value}"


def main() -> int:
    template = TEMPLATE.read_text().splitlines()

    if not TARGET.exists():
        lines = [render(*kv) if (kv := parse(line)) else line for line in template]
        TARGET.touch(mode=0o600)  # owner-only from the start, no world-readable window
        TARGET.write_text("\n".join(lines) + "\n")
        print(f"Wrote {TARGET} (mode 600)")
        return 0

    present = {kv[0] for line in TARGET.read_text().splitlines() if (kv := parse(line))}
    missing = [kv for line in template if (kv := parse(line)) and kv[0] not in present]
    if not missing:
        print(f"{TARGET} already has every variable from {TEMPLATE.name}, nothing to do.")
        return 0

    with TARGET.open("a") as f:
        f.write(f"\n# Added by infra/init_env.py on {date.today().isoformat()}\n")
        for key, value in missing:
            f.write(render(key, value) + "\n")
    TARGET.chmod(0o600)
    print(f"Appended to {TARGET}: {', '.join(key for key, _ in missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
