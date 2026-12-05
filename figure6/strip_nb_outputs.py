#!/usr/bin/env python3
"""Strip outputs (and execution counts) from every .ipynb under a directory tree.

Usage:
    python strip_nb_outputs.py [root] [--dry-run]
"""
import json
import sys
from pathlib import Path


def strip_outputs(nb: dict) -> bool:
    """Clear code-cell outputs / execution_count in place. Return True if changed."""
    changed = False
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            cell["outputs"] = []
            changed = True
        if cell.get("execution_count") is not None:
            cell["execution_count"] = None
            changed = True
    return changed


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = "--dry-run" in sys.argv[1:]
    root = Path(args[0] if args else ".").resolve()

    files = sorted(
        p for p in root.rglob("*.ipynb")
        if ".ipynb_checkpoints" not in p.parts
    )

    n_changed = 0
    for p in files:
        try:
            nb = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            print(f"SKIP (unreadable): {p.relative_to(root)}  [{e}]")
            continue
        if not strip_outputs(nb):
            continue
        n_changed += 1
        rel = p.relative_to(root)
        if dry:
            print(f"would clean: {rel}")
        else:
            # indent=1 + trailing newline matches Jupyter's own file format
            p.write_text(
                json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"cleaned:     {rel}")

    print(f"\n{len(files)} notebooks found, {n_changed} "
          f"{'would be ' if dry else ''}cleaned{' (dry run)' if dry else ''}.")


if __name__ == "__main__":
    main()
