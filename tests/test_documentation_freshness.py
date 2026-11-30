#!/usr/bin/env python3
"""Keep release documentation aligned with the public command-line interface."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_DOCUMENTS = ("README.md", "MANUAL.md", "MANUAL.tex")


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def main() -> int:
    version = read("VERSION").strip()
    documents = {name: read(name) for name in PRIMARY_DOCUMENTS}
    documents["docs/quality_profiles.md"] = read("docs/quality_profiles.md")

    assert f"Версия в `main` — `{version}`" in documents["README.md"]
    assert f"release `{version}`" in documents["MANUAL.md"]
    assert f"Версия программы: {version}" in documents["MANUAL.tex"]
    assert f"reference/v{version}/small_sphere.json" in documents["README.md"]
    assert (ROOT / f"reference/v{version}/small_sphere.json").is_file()

    joined = "\n".join(documents.values())
    assert "/path/to/BEM-CUDA" not in joined
    assert "BEM-CUDA" not in documents["README.md"]
    assert "BEM-CUDA" not in documents["MANUAL.md"]
    assert "BEM-CUDA" not in documents["MANUAL.tex"]
    assert "Архивные растровые графики" in read("MANUAL-research.md")

    manual_assets = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in (ROOT / "manual_assets").glob("*.csv")
    )
    assert "BEM-CUDA" not in manual_assets
    assert "poster_a0/assets" not in documents["MANUAL.tex"]

    for name in ("README.md", "MANUAL.md", "docs/quality_profiles.md"):
        for withdrawn in ("`4.13x`", "`11.63x`", "`11.67x`", "`34.01x`", "`6.00x`"):
            assert withdrawn not in documents[name], (name, withdrawn)

    for method in ("muller", "dirac", "pmchwt"):
        assert f"--method {method}" in documents["MANUAL.md"]
        assert f"--method {method}" in documents["MANUAL.tex"]
    assert "scripts/release_audit.sh --gpu" in documents["MANUAL.tex"]
    for name in ("README.md", "MANUAL.md"):
        assert "docs/formulas.html" in documents[name]
        assert "benchmarks/ka80_ref7/README.md" in documents[name]
    # The public solve options, including capital L, must have manual entries.
    import argparse
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from bem_cli import register
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    register(sub)
    for action in sub.choices["solve"]._actions:
        for flag in action.option_strings:
            if flag.startswith("--"):
                assert flag in documents["MANUAL.md"], flag
    from build_formula_map import PAGE, page
    assert PAGE.read_text() == page()

    documented = set(re.findall(r"--[a-z][a-z0-9-]*", joined))
    implementation_sources = (
        "bem",
        "tools/muller_nodal_fmm_demo.cpp",
        "src/main.cpp",
        "scripts/profile_command.py",
        "scripts/run_convergence_study.py",
        "scripts/benchmark_analytic_alpha.py",
        "scripts/benchmark_bem_tmatrix.py",
        "scripts/build_fmm_tmatrix.py",
        "scripts/run_tmatrix_day.py",
        "scripts/max_ka_study.py",
        "scripts/plot_ka20_bem_average.py",
        "scripts/study_tmatrix_cutoff.py",
        "scripts/report_tmatrix_cutoff_study.py",
        "scripts/run_large_tmatrix.py",
        "scripts/run_size_series.py",
        "scripts/run_tmatrix_multisize.py",
        "scripts/tmatrix_so3_mstm.py",
        "scripts/select_tmatrix_order.py",
        "scripts/build_manual.py",
        "scripts/build_v1_research_assets.py",
        "scripts/benchmark_tmatrix_incident.py",
        "benchmarks/global_solver_20261027/run_probe.py",
        "tools/mesh_capacity_probe.cpp",
        "scripts/bem_cli.py",
        "benchmarks/clifford_dielectric_20261115/build.py",
        "benchmarks/clifford_dielectric_20261115/solve.py",
        "benchmarks/clifford_dielectric_20261115/tmatrix.py",
        "benchmarks/clifford_fmm_20261115/build.py",
    )
    implementation = "\n".join(read(name) for name in implementation_sources)
    implemented = set(re.findall(r"--[a-z][a-z0-9-]*", implementation))
    documentation_tool_options = {
        "--host",
        "--keep-going",
        "--keep-intermediates",
        "--keep-logs",
    }
    unmatched = documented - implemented - documentation_tool_options
    assert not unmatched, sorted(unmatched)

    assert (ROOT / "MANUAL.pdf").read_bytes().startswith(b"%PDF-")
    print(f"documentation freshness: {version}, ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
