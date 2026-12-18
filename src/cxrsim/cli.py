"""Command-line interface.

Examples
--------
python -m cxrsim run --config configs/fast.yaml
python -m cxrsim self-check
python -m cxrsim validate --reference-dir data/real_cxr
"""

from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")

from cxrsim.config import load_config, project_root
from cxrsim.pipeline import run_simulation
from cxrsim.validation.self_checks import run_self_checks


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cxrsim",
        description=(
            "Physics-based chest X-ray simulator. "
            "The bundled phantom is schematic and is not a clinical digital twin."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Generate a phantom, a radiograph, and the artifact gallery.")
    run.add_argument("--config", default=str(project_root() / "configs" / "default.yaml"))
    run.add_argument("--output", default=None, help="Output directory. Default: outputs/<timestamp>.")
    run.add_argument("--reference-dir", default=None, help="Optional folder of de-identified chest radiographs.")

    check = sub.add_parser("self-check", help="Run Beer–Lambert, spectrum, and differentiability checks.")
    check.add_argument("--device", default="cpu")

    validate = sub.add_parser(
        "validate",
        help="Run a simulation and compare it statistically with a reference-image folder.",
    )
    validate.add_argument("--config", default=str(project_root() / "configs" / "default.yaml"))
    validate.add_argument("--reference-dir", required=True)
    validate.add_argument("--output", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "self-check":
        checks = run_self_checks(device=args.device)
        failed = 0
        for check in checks:
            status = "PASS" if check.passed else "FAIL"
            print(f"[{status}] {check.name}: {check.detail}")
            failed += int(not check.passed)
        if failed:
            print(f"{failed} self-check(s) failed.")
            return 1
        print("All physics self-checks passed. This does not establish clinical realism.")
        return 0

    cfg = load_config(args.config)
    reference = getattr(args, "reference_dir", None)
    if reference:
        cfg.setdefault("validation", {})["reference_dir"] = reference
    output = args.output
    if output is None and args.command == "run":
        output = None
    result = run_simulation(cfg, output_dir=output)
    print(result["disclaimer"])
    print(f"Phantom class: {result['phantom_realism']}")
    print(
        "Lung attenuation {lung_attenuation:.3f}, central {central_attenuation:.3f}.".format(
            **result["regions"]
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
