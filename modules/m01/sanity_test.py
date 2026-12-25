import os
import platform
import sys
from pathlib import Path


def get_env_specs() -> dict[str, str | int]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 0,
    }


def write_artifact(path: str | Path, content: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out


if __name__ == "__main__":
    specs = get_env_specs()
    print(specs)
    artifact = write_artifact("checkpoint_logs/day01_local_sanity.txt", f"{specs}\n")
    print(f"Saved artifact: {artifact}")
