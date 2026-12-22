"""Compile source in memory and parse R, YAML and shell files without running experiments."""
import argparse
from contextlib import nullcontext
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tokenize

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {".git", ".ipynb_checkpoints", "__pycache__", ".venv", ".pytest_cache"}
SUMMARY = Counter()


def check(ok, where):
    if not ok:
        raise ValueError(f"Check failed for {where}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-only", action="store_true", help="Skip validation requiring Rscript, Bash or PyYAML")
    args = parser.parse_args()
    r = []
    with (nullcontext() if args.python_only else tempfile.TemporaryDirectory()) as folder:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if IGNORE.intersection(rel.parts) or not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix not in {".py", ".ipynb", ".r", ".sh", ".yaml", ".yml", ".toml"}:
                continue
            source = path.read_text(encoding="utf-8-sig")
            if suffix == ".py":
                with tokenize.open(path) as handle:
                    compile(handle.read(), str(rel), "exec")
                SUMMARY["Python files"] += 1
            elif suffix == ".ipynb":
                notebook = json.loads(source)
                language = notebook["metadata"]["kernelspec"]["language"].lower()
                check(language in {"python", "r"} and notebook["nbformat"] == 4, rel)
                cells = notebook["cells"]
                check(len(set(cell["id"] for cell in cells)) == len(cells), rel)
                blocks = []
                for i, cell in enumerate(cells):
                    tag = f"{rel} cell {i + 1}"
                    check(re.fullmatch("[a-zA-Z0-9_-]{1,64}", cell["id"]), tag)
                    check("attachments" not in cell, tag)
                    if cell["cell_type"] != "code":
                        continue
                    check(cell["outputs"] == [] and cell["execution_count"] is None, tag)
                    code = "".join(cell["source"])
                    blocks.append(code)
                    if language == "python":
                        compile(code, tag, "exec")
                    elif not args.python_only:
                        target = Path(folder) / f"{path.stem}_cell_{i+1}.R"
                        target.write_text(code, encoding="utf-8")
                        r.append(target)
                    SUMMARY[language + " cells"] += 1
                if language == "python":
                    compile("\n\n".join(blocks), str(rel), "exec")
                SUMMARY[language + " notebooks"] += 1
            elif suffix == ".r" and not args.python_only:
                r.append(path)
                SUMMARY["R files"] += 1
            elif suffix == ".sh" and not args.python_only:
                subprocess.run(["bash", "-n", str(path)], check=True)
                SUMMARY["shell"] += 1
            elif suffix in {".yaml", ".yml"} and not args.python_only:
                import yaml
                check(isinstance(yaml.safe_load(source), dict), rel)
                SUMMARY["YAML"] += 1
            elif suffix == ".toml":
                try:
                    import tomllib
                except ImportError:
                    continue
                tomllib.loads(source)
                SUMMARY["TOML"] += 1
        if r:
            expr = 'for (f in commandArgs(TRUE)) invisible(parse(file=f, encoding="UTF-8"))'
            subprocess.run(["Rscript", "--vanilla", "-e", expr, *map(str, r)], check=True)
    print(json.dumps(SUMMARY, indent=2))
    if args.python_only:
        print("Skipped R, Bash and YAML parsing.")


if __name__ == "__main__":
    main()
