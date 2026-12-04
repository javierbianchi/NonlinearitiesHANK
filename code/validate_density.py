# Independent check of each solved model. It recomputes the derivative integrals with 64 and 128 quadrature nodes and checks that they agree. This guards against quadrature error.
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

from integration import validate_model_density


def validated_current_sources(case, output):
    if not output.is_file():
        return False
    report = json.loads(output.read_text(encoding="utf-8"))
    if not report.get("all_passed"):
        return False
    return all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
               for path, digest in report.get("source_hashes", {}).items())


def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1]/"results/na800")
    parser.add_argument("--levels", type=float, nargs="+", default=[.005])
    parser.add_argument("--wait-seconds", type=float, default=0.)
    parser.add_argument("--poll-seconds", type=float, default=10.)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic()+args.wait_seconds
    pending = set(args.levels)
    reports = []
    while pending:
        for sd in sorted(pending):
            case = args.root/f"sd{sd:g}"
            if not ((case/"model.npz").is_file() and (case/"model_metadata.json").is_file()):
                continue
            output = case/"density_checks.json"
            if not args.force and validated_current_sources(case, output):
                report = json.loads(output.read_text(encoding="utf-8"))
            else:
                print(f"[density] validating {case}", flush=True)
                report = validate_model_density(case, output)
            reports.append(report)
            pending.remove(sd)
            print(json.dumps(dict(sd_xi=sd, all_passed=report["all_passed"],
                seconds=report["seconds"], maximum_relative_gap128=max(
                    row["relative_gap128"] for row in report["checks"].values())), allow_nan=False), flush=True)
        if not pending:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Model cases not yet available: {sorted(pending)}")
        time.sleep(max(.1, min(args.poll_seconds, 30., deadline-time.monotonic())))
    print(f"All {len(reports)} continuous-noise density checks passed.", flush=True)


if __name__ == "__main__":
    main()
