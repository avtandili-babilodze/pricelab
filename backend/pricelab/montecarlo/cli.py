"""Run the default validation study from the command line and save it as JSON.

    cd backend
    python -m pricelab.montecarlo.cli --out ../docs/results/montecarlo-default.json

Simulates the default market (SimulationConfig()), fits the ladder on it (the single-run
comparison), runs the Monte Carlo study with ValidationConfig defaults (or the options given)
and prints the summary table in Markdown.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pricelab.montecarlo.validation import validate
from pricelab.schema import SimulationConfig, ValidationConfig, ValidationResult
from pricelab.sim import simulate_market


def markdown_summary(result: ValidationResult) -> str:
    """The per-scenario, per-model headline table, plus bias / RMSE / coverage per elasticity."""
    lines = [
        "| Scenario | Model | Expected unbiased | Mean abs. relative bias | Mean coverage (95% CI)"
        " | Runs | Failed | Passed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in result.summary:
        coverage = "n/a" if s.mean_coverage_95 is None else f"{s.mean_coverage_95:.1%}"
        lines.append(
            f"| {s.scenario} | {s.model_id} | {'yes' if s.expected_unbiased else 'no'} | "
            f"{s.mean_abs_relative_bias:.1%} | {coverage} | {s.n_runs} | {s.n_failed} | "
            f"{'yes' if s.passed else 'no' if s.passed is not None else 'n/a'} |"
        )
    lines += [
        "",
        "| Scenario | Model | Parameter | True | Mean estimate | Bias | RMSE | Coverage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in result.monte_carlo:
        if not r.parameter.startswith("elasticity:"):
            continue
        coverage = "n/a" if r.coverage_95 is None else f"{r.coverage_95:.0%}"
        lines.append(
            f"| {r.scenario} | {r.model_id} | {r.parameter.removeprefix('elasticity:')} | "
            f"{r.true_value:.2f} | {r.mean_estimate:.3f} | {r.bias:+.3f} | {r.rmse:.3f} | "
            f"{coverage} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Where to write the JSON result.")
    parser.add_argument("--n-markets", type=int, default=None)
    parser.add_argument("--n-products", type=int, default=None)
    parser.add_argument("--n-days", type=int, default=None)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--jobs", type=int, default=None, help="Worker processes.")
    args = parser.parse_args()
    overrides = {
        key: value
        for key, value in {
            "n_markets": args.n_markets,
            "n_products": args.n_products,
            "n_days": args.n_days,
            "scenarios": args.scenarios,
        }.items()
        if value is not None
    }
    config = ValidationConfig(**overrides)
    start = time.perf_counter()
    dataset = simulate_market(SimulationConfig(), dataset_id="default-market")
    last = [-1]

    def report(fraction: float, message: str) -> None:
        step = int(fraction * 20)
        if step != last[0]:
            last[0] = step
            print(f"{fraction:6.1%}  {message}", flush=True)

    result = validate(dataset, config, progress=report, n_jobs=args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"\nFinished in {time.perf_counter() - start:.0f} s; saved {args.out}\n")
    print(markdown_summary(result))
    for check in result.checks:
        print(f"{'PASS' if check.passed else 'FAIL'}  {check.name}: {check.detail}")


if __name__ == "__main__":
    main()
