"""Automated Documentation Code-Block & CLI Smoke Tests (`README.md` & `docs/adding_an_algorithm.md`).

Parses fenced ```python and ```bash blocks directly from `README.md` and `docs/adding_an_algorithm.md`:
1. Executes every runnable ```python block in an isolated namespace and verifies zero exceptions.
2. Executes every runnable `kvserve` / `python -m kvserve.cli` / `python examples/...` command from ```bash
   blocks (skipping external server daemons like `vllm serve` and package mutators like `pip install`)
   in a clean subprocess and asserts exit code 0.
3. Enforces `README.md` portal guardrails: 200–300 lines, embeds both required SVG/PNG visual assets,
   and contains zero crude ASCII box-drawing diagrams.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_TARGETS = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "adding_an_algorithm.md",
]

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)


def _extract_fenced_blocks(md_path: Path) -> list[tuple[str, str]]:
    text = md_path.read_text(encoding="utf-8")
    return [(lang.strip().lower(), body.strip()) for lang, body in _FENCE_RE.findall(text)]


def _normalize_shell_commands(bash_body: str) -> list[str]:
    """Split shell script body into top-level commands respecting quotes and `\\` continuations."""
    merged: list[str] = []
    acc: list[str] = []
    quote: str | None = None
    escaped = False

    for raw_line in bash_body.splitlines():
        if quote is None:
            stripped = raw_line.strip()
            if not acc and (not stripped or stripped.startswith("#")):
                continue
        for ch in raw_line:
            if escaped:
                acc.append(ch)
                escaped = False
                continue
            if ch == "\\" and quote != "'":
                acc.append(ch)
                escaped = True
                continue
            if quote is not None:
                acc.append(ch)
                if ch == quote:
                    quote = None
                continue
            if ch in ("'", '"'):
                quote = ch
                acc.append(ch)
                continue
            acc.append(ch)

        cur = "".join(acc).rstrip()
        if quote is not None:
            acc = [cur + "\n"]
        elif cur.endswith("\\"):
            acc = [cur[:-1].rstrip() + " "]
        else:
            if cur.strip():
                merged.append(cur.strip())
            acc = []

    tail = "".join(acc).strip()
    if tail:
        merged.append(tail)
    return merged


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    return env


def test_readme_portal_line_budget_and_visual_guardrails() -> None:
    readme = REPO_ROOT / "README.md"
    lines = readme.read_text(encoding="utf-8").splitlines()
    assert 200 <= len(lines) <= 300, f"README.md length outside portal budget: {len(lines)}"
    text = "\n".join(lines)
    assert "## News" in lines
    for asset in ("kvserve-architecture.png", "kvserve.svg", "serving-results.svg"):
        assert f'="assets/{asset}"' in text
        assert (REPO_ROOT / "assets" / asset).is_file()
    # Strictly zero crude ASCII box-drawing characters
    forbidden_box_chars = set("┌┐└┘├┤┬┴┼╔╗╚╝║═")
    found = forbidden_box_chars.intersection(text)
    assert not found, f"Forbidden ASCII box-drawing characters in README.md: {found}"
    assert "+---" not in text and "|---" not in text.replace("| :---", "").replace("| ---", "")


@pytest.mark.parametrize("doc_path", DOC_TARGETS, ids=lambda p: p.name)
def test_markdown_python_code_blocks_execute_cleanly(doc_path: Path) -> None:
    blocks = [body for lang, body in _extract_fenced_blocks(doc_path) if lang == "python"]
    assert blocks, f"Expected at least one runnable ```python block in {doc_path}"

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    for idx, code in enumerate(blocks):
        if "from examples.external_connector_config import" in code:
            # This serving example requires a real vLLM installation.
            python = os.environ.get("KVSERVE_VLLM_PYTHON", sys.executable)
            if python == sys.executable:
                pytest.importorskip("vllm")
            subprocess.run(
                [python, "-c", code + "\nassert prefill.is_kv_producer and decode.is_kv_consumer"],
                cwd=REPO_ROOT, env=_clean_subprocess_env(), check=True, timeout=90,
            )
            continue
        ns: dict[str, object] = {"__name__": "__doc_smoke__"}
        exec(compile(code, f"{doc_path.name}#python_block_{idx}", "exec"), ns, ns)


@pytest.mark.parametrize("doc_path", DOC_TARGETS, ids=lambda p: p.name)
def test_markdown_cli_commands_execute_cleanly(doc_path: Path) -> None:
    bash_blocks = [body for lang, body in _extract_fenced_blocks(doc_path) if lang in ("bash", "sh", "shell")]
    assert bash_blocks, f"Expected at least one ```bash block in {doc_path}"

    runnable_cmds: list[list[str]] = []
    for block in bash_blocks:
        for cmd in _normalize_shell_commands(block):
            # Skip external cluster launch commands or pip mutators
            if cmd.startswith(("pip ", "vllm ", "sglang ")):
                continue
            tokens = shlex.split(cmd)
            if not tokens:
                continue
            if tokens[0] in ("python", "python3"):
                if tokens[1:3] == ["-m", "pip"]:
                    continue
                tokens[0] = sys.executable
                runnable_cmds.append(tokens)
            elif tokens[0] == "kvserve":
                runnable_cmds.append([sys.executable, "-m", "kvserve.cli", *tokens[1:]])

    assert runnable_cmds, f"No runnable kvserve CLI commands extracted from {doc_path}"
    env = _clean_subprocess_env()
    for argv in runnable_cmds:
        proc = subprocess.run(
            argv,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert proc.returncode == 0, (
            f"CLI smoke command failed in {doc_path.name}: {argv}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def test_all_m5_markdown_relative_links_and_images_resolve() -> None:
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "architecture.md",
        REPO_ROOT / "docs" / "adding_an_algorithm.md",
        REPO_ROOT / "docs" / "upstream_abi_map.md",
        REPO_ROOT / "docs" / "blogs" / "01_dual_path_hybrid_state_architecture.md",
        REPO_ROOT / "docs" / "blogs" / "02_defeating_negative_optimization_3d_pareto.md",
    ]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for md in md_files:
        assert md.is_file(), f"Missing M5 markdown file: {md}"
        # Strip fenced code blocks before scanning markdown links
        stripped = _FENCE_RE.sub("", md.read_text(encoding="utf-8"))
        for raw_target in link_re.findall(stripped):
            target = raw_target.strip().split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            assert resolved.exists(), f"Broken relative link {raw_target!r} in {md} -> {resolved}"
