"""Unified KVServe CLI (`kvserve list-codecs | verify-codec | bench | doctor | init-plugin`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import sys
from typing import Sequence

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from .core.registry import discover_plugins, list_codecs


def _load_plugin_dir(plugin_dir: str | Path) -> list[str]:
    """Load `kvserve.codecs` entry points directly from a plugin source directory."""
    root = Path(plugin_dir).resolve()
    pyproject = root / "pyproject.toml"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    loaded_names: list[str] = []
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        eps = data.get("project", {}).get("entry-points", {}).get("kvserve.codecs", {})
        for ep_name, ep_target in eps.items():
            mod_name, _, _ = str(ep_target).partition(":")
            if mod_name:
                importlib.import_module(mod_name)
                loaded_names.append(str(ep_name))
    return loaded_names


def _cmd_list_codecs(args: argparse.Namespace) -> int:
    discover_plugins(force=True)
    presets = list_codecs(category=args.category)
    if args.json:
        out = {
            k: {
                "category": v.category,
                "pipeline": v.pipeline_summary,
                "domain": v.target_domain,
                "states": list(v.supported_states),
                "aliases": list(v.aliases),
                "description": v.description,
            }
            for k, v in presets.items()
        }
        print(json.dumps(out, indent=2))
        return 0
    print(f"{'Preset ID':<24} {'Category':<14} {'Domain':<13} {'Pipeline Stages'}")
    print("-" * 96)
    for name, info in presets.items():
        print(f"{name:<24} {info.category:<14} {info.target_domain:<13} {info.pipeline_summary}")
    return 0


def _cmd_verify_codec(args: argparse.Namespace) -> int:
    discover_plugins(force=True)
    if args.module:
        importlib.import_module(args.module)
    discovered_from_dir: list[str] = []
    if args.plugin_dir:
        discovered_from_dir = _load_plugin_dir(args.plugin_dir)
    elif Path("pyproject.toml").is_file():
        # If invoked directly inside a scaffolded plugin directory, auto-load local entry point
        try:
            discovered_from_dir = _load_plugin_dir(".")
        except Exception:
            discovered_from_dir = []

    from .bench.verifier import verify_codec

    chosen = args.preset_pos or args.preset
    if chosen is None:
        chosen = discovered_from_dir[0] if len(discovered_from_dir) == 1 else "all"
    targets = [chosen] if chosen != "all" else list(list_codecs().keys())
    all_ok = True
    reports = []
    for t in targets:
        min_cos = 0.90 if "lowrank" in t else args.min_cosine
        rep = verify_codec(t, min_cosine=min_cos)
        reports.append(asdict(rep))
        all_ok = all_ok and rep.passed
        if not args.json:
            status = "PASS" if rep.passed else "FAIL"
            cr = rep.metrics.get("compression_ratio", 0.0)
            cos = rep.metrics.get("cosine_similarity", 0.0)
            print(
                f"[{status}] {rep.codec_name:<24} CR={cr:>5.2f}x  CosSim={cos:.6f}  "
                f"Checks={sum(rep.checks.values())}/{len(rep.checks)}"
            )
            for err in rep.errors:
                print(f"       -> {err}", file=sys.stderr)
    if args.json:
        print(json.dumps(reports, indent=2))
    return 0 if all_ok else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    discover_plugins(force=True)
    if args.module:
        importlib.import_module(args.module)
    from .bench.pareto import render_pareto_figures, run_pareto_benchmark

    presets = [p.strip() for p in args.presets.split(",") if p.strip()] if args.presets else None
    points = run_pareto_benchmark(
        arch=args.arch,
        tokens=args.tokens,
        presets=presets,
        repeats=args.repeats,
        threads=args.threads,
    )
    artifacts: dict[str, str] = {}
    if args.plot_dir:
        artifacts = render_pareto_figures(points, args.plot_dir, stem=args.stem)

    if args.json:
        print(json.dumps({"points": [asdict(p) for p in points], "artifacts": artifacts}, indent=2))
        return 0

    print(
        f"=== KVServe 3D Pareto Benchmark (arch={args.arch}, tokens={args.tokens}, threads={args.threads}) ==="
    )
    print(
        f"{'Preset':<23} {'CR':>6} {'Enc GB/s':>9} {'Dec GB/s':>9} "
        f"{'OutCos':>9} {'SNR dB':>7} {'NVMe 3.5G':>10} {'100G RoCE':>10} {'B* GB/s':>8} {'Pareto3D':>9}"
    )
    print("-" * 110)
    for p in points:
        flag = "YES *" if p.is_pareto_3d else "no"
        print(
            f"{p.codec:<23} {p.compression_ratio:>5.2f}x {p.encode_gbps:>9.2f} {p.decode_gbps:>9.2f} "
            f"{p.output_cosine:>9.5f} {p.snr_db:>7.1f} {p.speedup_nvme_3_5g:>9.2f}x "
            f"{p.speedup_roce_100g:>9.2f}x {p.breakeven_bw_gbps:>8.2f} {flag:>9}"
        )
    if artifacts:
        print(f"\nSaved publication figures: PDF={artifacts['pdf']} | PNG={artifacts['png']}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .bench.doctor import doctor_to_dict, format_doctor_table, run_doctor

    rep = run_doctor(threads=args.threads)
    if args.json:
        print(json.dumps(doctor_to_dict(rep), indent=2))
    else:
        print(format_doctor_table(rep))
    return 0


def _cmd_init_plugin(args: argparse.Namespace) -> int:
    from .bench.scaffolder import _normalize_names, scaffold_plugin

    codec_id, dist_name, module_slug = _normalize_names(args.name)
    plugin_root = scaffold_plugin(args.name, out_dir=args.out_dir, overwrite=args.overwrite)
    if args.json:
        print(
            json.dumps(
                {
                    "codec_id": codec_id,
                    "distribution": dist_name,
                    "module": module_slug,
                    "path": str(plugin_root),
                },
                indent=2,
            )
        )
    else:
        print(f"Scaffolded KVServe plugin '{codec_id}' at {plugin_root}")
        print(f"  Verify directly : kvserve verify-codec {codec_id} --plugin-dir {plugin_root}")
        print(f"  Install package : pip install --no-build-isolation --no-deps -e {plugin_root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvserve",
        description="KVServe State Compression Runtime & 3D Pareto Benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-codecs", help="List built-in and plugin codec presets")
    p_list.add_argument("--category", default=None, help="Filter by category")
    p_list.add_argument("--json", action="store_true", help="Emit JSON output")
    p_list.set_defaults(func=_cmd_list_codecs)

    p_ver = sub.add_parser("verify-codec", help="Run physical contract checks on a built-in or plugin codec")
    p_ver.add_argument("preset_pos", nargs="?", default=None, help="Optional positional codec name or 'all'")
    p_ver.add_argument("--preset", default=None, help="Codec name or 'all'")
    p_ver.add_argument("--module", default=None, help="Optional Python module registering custom @register_codec")
    p_ver.add_argument("--plugin-dir", default=None, help="Optional plugin directory containing pyproject.toml")
    p_ver.add_argument("--min-cosine", type=float, default=0.97, help="Minimum cosine similarity threshold")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON output")
    p_ver.set_defaults(func=_cmd_verify_codec)

    p_bench = sub.add_parser(
        "bench",
        aliases=["bench-pareto"],
        help="Run <60s 3D Pareto benchmark and render publication plots",
    )
    p_bench.add_argument("--arch", choices=["gqa", "mha", "mla", "linear_state"], default="gqa")
    p_bench.add_argument("--tokens", type=int, default=512)
    p_bench.add_argument("--presets", default=None, help="Comma-separated codec names")
    p_bench.add_argument("--module", default=None, help="Optional custom plugin module to import")
    p_bench.add_argument("--repeats", type=int, default=5)
    p_bench.add_argument("--threads", type=int, default=4)
    p_bench.add_argument("--plot-dir", default=None, help="Directory to render white-bg vector PDF/PNG plots")
    p_bench.add_argument("--stem", default="kvserve_pareto_3d")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    p_doc = sub.add_parser("doctor", help="Run <15s zero-arg local hardware & bandwidth break-even diagnostic")
    p_doc.add_argument("--threads", type=int, default=None, help="Worker thread count (defaults to min(8, cores))")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=_cmd_doctor)

    p_init = sub.add_parser("init-plugin", help="Scaffold a standalone ~80-line third-party KVServe codec plugin")
    p_init.add_argument("name", help="Plugin codec identifier (e.g. my-int3-g32)")
    p_init.add_argument("--out-dir", default=".", help="Parent directory for generated plugin package")
    p_init.add_argument("--overwrite", action="store_true", help="Overwrite target directory if it exists")
    p_init.add_argument("--json", action="store_true")
    p_init.set_defaults(func=_cmd_init_plugin)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
