# Runs the MATLAB discretization of the Kaplan–Violante income process (11 persistent × 5 transitory states). It reuses the cached `.mat` file if its sources are unchanged.
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import subprocess
import tempfile
import time
import uuid

import numpy as np
from scipy.io import loadmat


SCHEMA = "small_is_small_kv_discretization_v1"
MAT_BASENAME = "income_a2r3_estarr_tauchen_noise0.mat"
MANIFEST_BASENAME = "income_a2r3_estarr_tauchen_noise0_discretization_manifest.json"
ARRAY_FIELDS = (
    "logyPgrid", "yPtrans", "yPdist", "logyTgrid", "yTdist", "y", "Pi", "pidist",
)
VECTOR_FIELDS = {"logyPgrid", "yPdist", "logyTgrid", "yTdist", "y", "pidist"}
EXPECTED_PAR = {
    "rho": .987, "s2_eta": .0516, "lam_eta": .237,
    "s2_eps": 1.6243, "lam_eps": .073, "lambdascale": 1.,
}
EXPECTED_NUMERIC_OPTIONS = {
    "ngpP": 11., "ngpT": 5., "sd_noise": 0., "ngpXi": 1.,
    "n_eta": 5., "n_eps_gh": 5.,
}
EXPECTED_TEXT_OPTIONS = {
    "mixing": "decay", "arrival": "tauchen",
    "lambda_scale_role": "grid", "transitory": "eqa1",
}
VALIDATION_TOLERANCE = 5e-12
ARRAY_COMPARISON_TOLERANCE = 5e-13


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_paths(work: Path) -> dict[str, Path]:
    builder = work / "matlab" / "income_process"
    paths = {"matlab/income_process/matlab_discretization_KV.m": builder / "matlab_discretization_KV.m"}
    for name in ("build_discrete_process.m", "discrete_normal_alt.m", "export_process_for_python.m"):
        paths[f"matlab/income_process/{name}"] = builder / name
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing KV discretization source file(s): " + "; ".join(missing))
    return paths


def _source_hashes(paths: dict[str, Path]) -> dict[str, str]:
    return {key: _sha256(path) for key, path in paths.items()}


def _scalar(container, field: str, context: str) -> float:
    if not hasattr(container, field):
        raise ValueError(f"{context} is missing {field}")
    value = np.asarray(getattr(container, field), dtype=float)
    if value.size != 1 or not np.isfinite(value).all():
        raise ValueError(f"{context}.{field} must be a finite scalar")
    return float(value.reshape(-1)[0])


def _validate_mat(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    try:
        saved = loadmat(path, squeeze_me=True, struct_as_record=False)
        process = saved["discmodel1"]
    except Exception as exc:
        raise ValueError(f"Cannot read discmodel1 from {path}: {exc}") from exc
    for name in ("par", "opt"):
        if not hasattr(process, name):
            raise ValueError(f"{path}: discmodel1.{name} provenance is missing")
    parameters = {}
    for field, expected in EXPECTED_PAR.items():
        actual = _scalar(process.par, field, "discmodel1.par")
        if not np.isclose(actual, expected, rtol=0., atol=1e-14):
            raise ValueError(f"{path}: KV parameter {field}={actual!r}, expected {expected!r}")
        parameters[field] = actual
    options = {}
    for field, expected in EXPECTED_NUMERIC_OPTIONS.items():
        actual = _scalar(process.opt, field, "discmodel1.opt")
        if not np.isclose(actual, expected, rtol=0., atol=1e-14):
            raise ValueError(f"{path}: option {field}={actual!r}, expected {expected!r}")
        options[field] = actual
    for field, expected in EXPECTED_TEXT_OPTIONS.items():
        actual = str(getattr(process.opt, field, "")).strip().lower()
        if actual != expected:
            raise ValueError(f"{path}: option {field}={actual!r}, expected {expected!r}")
        options[field] = actual

    arrays = {}
    for field in ARRAY_FIELDS:
        if not hasattr(process, field):
            raise ValueError(f"{path}: discmodel1.{field} is missing")
        array = np.asarray(getattr(process, field), dtype=float)
        if field in VECTOR_FIELDS:
            array = array.reshape(-1)
        if not np.isfinite(array).all():
            raise ValueError(f"{path}: discmodel1.{field} has nonfinite values")
        arrays[field] = array
    shapes = {
        "logyPgrid": (11,), "yPtrans": (11, 11), "yPdist": (11,),
        "logyTgrid": (5,), "yTdist": (5,), "y": (55,),
        "Pi": (55, 55), "pidist": (55,),
    }
    for field, expected_shape in shapes.items():
        if arrays[field].shape != expected_shape:
            raise ValueError(f"{path}: {field} has shape {arrays[field].shape}, expected {expected_shape}")
    if np.any(np.diff(arrays["logyPgrid"]) <= 0) or np.any(np.diff(arrays["logyTgrid"]) <= 0):
        raise ValueError(f"{path}: income grids must be strictly increasing after duplicate-zero collapse")
    if np.any(arrays["y"] <= 0):
        raise ValueError(f"{path}: joint income levels must be positive")
    for field in ("yPtrans", "yPdist", "yTdist", "Pi", "pidist"):
        if float(np.min(arrays[field])) < -VALIDATION_TOLERANCE:
            raise ValueError(f"{path}: {field} has negative probabilities")

    p, pz, q = arrays["yPtrans"], arrays["yPdist"], arrays["yTdist"]
    joint, stationary = arrays["Pi"], arrays["pidist"]
    with np.errstate(over="ignore", invalid="ignore"):
        expected_y = np.kron(np.exp(arrays["logyPgrid"]), np.exp(arrays["logyTgrid"]))
    joint_mean = float(np.kron(pz, q) @ expected_y)
    if not np.isfinite(expected_y).all() or not np.isfinite(joint_mean) or joint_mean <= 0:
        raise ValueError(f"{path}: log-income grids imply nonfinite or zero mean income")
    expected_y /= joint_mean
    errors = {
        "persistent_row_sum_error": float(np.max(np.abs(p.sum(axis=1) - 1))),
        "joint_row_sum_error": float(np.max(np.abs(joint.sum(axis=1) - 1))),
        "persistent_mass_error": abs(float(pz.sum()) - 1),
        "transitory_mass_error": abs(float(q.sum()) - 1),
        "joint_mass_error": abs(float(stationary.sum()) - 1),
        "persistent_stationarity_error": float(np.max(np.abs(pz @ p - pz))),
        "joint_stationarity_error": float(np.max(np.abs(stationary @ joint - stationary))),
        "joint_transition_assembly_error": float(np.max(np.abs(joint - np.kron(p, np.tile(q, (5, 1)))))),
        "joint_distribution_assembly_error": float(np.max(np.abs(stationary - np.kron(pz, q)))),
        "joint_income_assembly_relative_error": float(np.max(np.abs(arrays["y"] - expected_y))
                                                       / max(1., float(np.max(np.abs(expected_y))))),
        "mean_income_error": abs(float(stationary @ arrays["y"]) - 1),
        "persistent_mean_income_error": abs(float(pz @ np.exp(arrays["logyPgrid"])) - 1),
        "transitory_mean_income_error": abs(float(q @ np.exp(arrays["logyTgrid"])) - 1),
    }
    failed = {key: error for key, error in errors.items()
              if not np.isfinite(error) or error > VALIDATION_TOLERANCE}
    if failed:
        raise ValueError(f"{path}: KV process validation failed: {failed}")
    if abs(_scalar(process, "sd_noise", "discmodel1")) > 1e-14:
        raise ValueError(f"{path}: only the canonical noise-zero income process is managed here")
    return arrays, dict(
        passed=True, tolerance=VALIDATION_TOLERANCE, n_persistent=11,
        n_transitory=5, n_states=55, parameters=parameters, options=options,
        mean_income=float(stationary @ arrays["y"]), **errors,
    )


def _compare_arrays(old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> dict:
    differences = {}
    identical = True
    for field in ARRAY_FIELDS:
        same_shape = old[field].shape == new[field].shape
        gap = float(np.max(np.abs(old[field] - new[field]))) if same_shape else None
        passed = bool(same_shape and gap <= ARRAY_COMPARISON_TOLERANCE)
        identical &= passed
        differences[field] = dict(same_shape=same_shape, maximum_absolute_difference=gap, within_tolerance=passed)
    return dict(identical_within_tolerance=bool(identical), atol=ARRAY_COMPARISON_TOLERANCE,
                rtol=0., fields=differences)


def _executable_path(value, label: str) -> Path:
    value = os.path.expandvars(os.path.expanduser(os.fspath(value)))
    found = shutil.which(value)
    candidate = Path(found or value)
    if not candidate.is_file():
        raise FileNotFoundError(f"{label} does not identify a MATLAB executable: {value}")
    return candidate.resolve()


def resolve_matlab_executable(override=None) -> Path:
    if override is not None:
        return _executable_path(override, "matlab_executable")
    if os.environ.get("MATLAB_EXE"):
        return _executable_path(os.environ["MATLAB_EXE"], "MATLAB_EXE")
    found = shutil.which("matlab")
    if found:
        return Path(found).resolve()
    roots = {Path(value) for key in ("ProgramFiles", "ProgramFiles(x86)")
             if (value := os.environ.get(key))}
    if os.name == "nt":
        roots.add(Path(r"C:\Program Files"))
    patterns = [(root / "MATLAB", "R*/bin/matlab.exe") for root in roots]
    if sys.platform == "darwin":
        patterns.append((Path("/Applications"), "MATLAB_R*.app/bin/matlab"))
    elif os.name != "nt":
        patterns += [(Path("/usr/local/MATLAB"), "R*/bin/matlab"), (Path("/opt/MATLAB"), "R*/bin/matlab")]
    candidates = []
    for folder, pattern in patterns:
        for candidate in folder.glob(pattern):
            version = re.search(r"R(\d{4})([ab])", candidate.parents[1].name, flags=re.IGNORECASE)
            if candidate.is_file() and version:
                candidates.append(((int(version[1]), version[2].lower()), candidate))
    if candidates:
        return max(candidates, key=lambda item: (item[0], str(item[1])))[1].resolve()
    raise FileNotFoundError(
        "MATLAB is needed to build the missing or stale KV income discretization. "
        "Install MATLAB or set MATLAB_EXE / --matlab-executable. The Tauchen "
        "builder also requires Statistics and Machine Learning Toolbox (normcdf)."
    )


def _matlab_string(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _read_fresh_cache(matfile: Path, manifest: Path, source_hashes: dict[str, str]):
    if not matfile.is_file():
        return None, "income MAT file is missing"
    if not manifest.is_file():
        return None, "discretization manifest is missing"
    try:
        record = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict):
            return None, "discretization manifest must be a JSON object"
        if record.get("schema") != SCHEMA:
            return None, "discretization manifest schema changed"
        if record.get("source_hashes") != source_hashes:
            return None, "MATLAB discretization sources changed"
        actual_hash = _sha256(matfile)
        if record.get("sha256") != actual_hash:
            return None, "income MAT hash differs from the manifest"
        _, validation = _validate_mat(matfile)
        if _sha256(matfile) != actual_hash:
            return None, "income MAT changed during cache validation"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"cached discretization is invalid: {exc}"
    return dict(
        matfile=str(matfile), sha256=actual_hash, manifest=str(manifest),
        source_hashes=source_hashes, validation=validation, cache_hit=True,
        generated=False, action="cache_reused", preserved_existing=True,
        array_comparison=record.get("array_comparison"),
        generated_utc=record.get("generated_utc"),
    ), None


@contextmanager
def _file_lock(path: Path):
    deadline = time.monotonic() + 180.
    token = uuid.uuid4().hex
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for KV discretization lock {path}. "
                    "Another process may be exporting it. If that process has "
                    "exited, remove the stale lock and retry."
                )
            time.sleep(.2)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(pid=os.getpid(), token=token,
                           created_utc=datetime.now(timezone.utc).isoformat()), stream)
        yield
    finally:
        try:
            owner = json.loads(path.read_text(encoding="utf-8"))
            if owner.get("token") == token:
                path.unlink()
        except FileNotFoundError:
            pass


def _atomic_copy(source: Path, target: Path):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=target.name + ".", suffix=".tmp",
                                         dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            with source.open("rb") as source_stream:
                shutil.copyfileobj(source_stream, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(target: Path, record: dict):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=target.name + ".",
                                         suffix=".tmp", dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_kv_discretization(work, *, force=False, matlab_executable=None) -> dict:
    work = Path(work).resolve()
    paths = _source_paths(work)
    source_hashes = _source_hashes(paths)
    outdir = work / "income_processes"
    matfile, manifest = outdir / MAT_BASENAME, outdir / MANIFEST_BASENAME
    if not force:
        cached, stale_reason = _read_fresh_cache(matfile, manifest, source_hashes)
        if cached is not None:
            return cached
    else:
        stale_reason = "forced refresh"
    outdir.mkdir(parents=True, exist_ok=True)
    with _file_lock(outdir / (MAT_BASENAME + ".lock")):
        source_hashes = _source_hashes(paths)
        if not force:
            cached, stale_reason = _read_fresh_cache(matfile, manifest, source_hashes)
            if cached is not None:
                return cached
        executable = resolve_matlab_executable(matlab_executable)
        comparison = None
        existing_error = None
        preserved = False
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="small_is_small_kv_") as temporary:
            tempdir = Path(temporary)
            export_dir = tempdir / "income_processes"
            export_dir.mkdir()
            command = (f"addpath({_matlab_string(work / 'matlab' / 'income_process')}); "
                       f"matlab_discretization_KV({_matlab_string(export_dir)});")
            try:
                completed = subprocess.run(
                    [str(executable), "-batch", command], cwd=tempdir,
                    shell=False, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=300,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "MATLAB KV discretization exceeded 300 seconds; the canonical "
                    "income MAT was left unchanged. Check MATLAB startup/licensing."
                ) from exc
            except OSError as exc:
                raise RuntimeError(f"Cannot launch MATLAB executable {executable}: {exc}") from exc
            if completed.returncode != 0:
                output = (completed.stdout + "\n" + completed.stderr).strip()[-12000:]
                raise RuntimeError(
                    f"MATLAB KV discretization failed with exit code {completed.returncode}. "
                    "The canonical income MAT was left unchanged. The Tauchen "
                    "builder requires Statistics and Machine Learning Toolbox "
                    f"(normcdf). MATLAB output:\n{output}"
                )
            generated = export_dir / MAT_BASENAME
            if not generated.is_file():
                raise RuntimeError(
                    f"matlab_discretization_KV did not produce {generated}; "
                    "the canonical income MAT was left unchanged."
                )
            new_arrays, validation = _validate_mat(generated)
            if _source_hashes(paths) != source_hashes:
                raise RuntimeError(
                    "KV MATLAB sources changed during export; the canonical "
                    "income MAT was left unchanged. Retry with stable sources."
                )
            if matfile.is_file():
                try:
                    old_arrays, old_validation = _validate_mat(matfile)
                except ValueError as exc:
                    existing_error = str(exc)
                else:
                    comparison = _compare_arrays(old_arrays, new_arrays)
                    if comparison["identical_within_tolerance"]:
                        preserved = True
                        validation = old_validation
            if not preserved:
                _atomic_copy(generated, matfile)
            output_hash = _sha256(matfile)
            record = dict(
                schema=SCHEMA, generated_utc=datetime.now(timezone.utc).isoformat(),
                matfile=str(matfile), sha256=output_hash, source_hashes=source_hashes,
                sources={key: str(path) for key, path in paths.items()},
                matlab_executable=str(executable), matlab_exit_code=completed.returncode,
                seconds=time.perf_counter() - started, cache_stale_reason=stale_reason,
                preserved_existing=preserved, array_comparison=comparison,
                existing_validation_error=existing_error, validation=validation,
            )
            _atomic_json(manifest, record)
        return dict(
            record, manifest=str(manifest), cache_hit=False, generated=True,
            action="generated_preserved_existing" if preserved else "generated_installed",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--matlab-executable")
    args = parser.parse_args()
    try:
        report = ensure_kv_discretization(args.work, force=args.force,
                                          matlab_executable=args.matlab_executable)
    except Exception as exc:
        parser.exit(1, f"KV discretization: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
