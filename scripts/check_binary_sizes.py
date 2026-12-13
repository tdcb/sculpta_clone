"""Measure release artifact sizes against the published project targets."""

import argparse
import json
import os
from pathlib import Path


ARTIFACTS = {
    "wasm": {"wasm/forma.wasm": 800 * 1024},
    "native": {
        "target/static-release/forma": 1_800_000,
        "target/static-release/forma-mcp": 1_800_000,
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=ARTIFACTS)
    group = parser.parse_args().group
    sizes = {
        path: {"bytes": Path(path).stat().st_size, "target_bytes": target}
        for path, target in ARTIFACTS[group].items()
    }
    Path(f"binary-size-{group}.json").write_text(
        json.dumps(sizes, indent=2) + "\n", encoding="utf-8"
    )
    lines = ["| Artifact | Bytes | Target |", "| --- | ---: | ---: |"]
    for path, size in sizes.items():
        lines.append(f"| `{path}` | {size['bytes']} | {size['target_bytes']} |")
        if size["bytes"] > size["target_bytes"]:
            print(f"::warning file={path}::Size exceeds the target by "
                  f"{size['bytes'] - size['target_bytes']} bytes")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(report)


if __name__ == "__main__":
    main()
