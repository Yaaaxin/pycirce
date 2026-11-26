"""Mutation testing of the estimation engine: each mutation must make the suite fail.

Usage: python scripts/mutation_engine.py [MUTATION NAME ...]

Copies the repository to /tmp/mut3/repo, applies one source mutation at a time and runs
the fast test suite against the copy (PYTHONPATH points to the copy). Prints KILLED when
a test fails (good) or SURVIVED when the suite still passes (a gap in the tests).
"""

import os
import shutil
import subprocess
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUTS = {
    "diag KKT always ok": (
        "src/pycirce/_engine.py",
        "kkt_ok = not bool(np.any(bad_zero))",
        "kkt_ok = True",
    ),
    "cross-block KKT removed": (
        "src/pycirce/_engine.py",
        "if np.any(cross) and _projection_stat(Br[:, cross], z) > score_tol:",
        "if False:",
    ),
    "null-block KKT removed": (
        "src/pycirce/_engine.py",
        "            if gam[-1] > 0.0 and gam[-1] ** 2 > score_tol * _direction_info(P, x, v):\n                kkt_ok = False",
        "            if False:\n                kkt_ok = False",
    ),
    "resets disabled": (
        "src/pycirce/_engine.py",
        "    V = V.copy()\n    n = 0\n",
        "    return V, 0\n    n = 0\n",
    ),
    "low-rank polish -> GLS": (
        "src/pycirce/_engine.py",
        "            b, V, ll = _low_rank_polish(P, b, V)",
        "            b = _gls(P, _variances(P, V), b)\n            ll = loglik(P, b, V)",
    ),
    "polish ignores derivative (diag)": (
        "src/pycirce/_engine.py",
        "if float(P.Dv[:, j] @ w) <= 0.0 and ll_try >= ll - tol:",
        "if ll_try >= ll - tol:",
    ),
    "polish ignores derivative (full)": (
        "src/pycirce/_engine.py",
        "            if deriv <= 0.0 and ll_try >= ll - tol:",
        "            if ll_try >= ll - tol:",
    ),
    "rank rule 1e-6": ("src/pycirce/_linalg.py", "RANK_RTOL = 1e-10", "RANK_RTOL = 1e-6"),
    "tiny reset threshold 0": (
        "src/pycirce/_engine.py",
        "RESET_THRESHOLD = 1e-6",
        "RESET_THRESHOLD = 0.0",
    ),
    "residual unit 1": (
        "src/pycirce/_engine.py",
        "return cls(col=col, unit=float(np.exp(np.mean(np.log(s)))))",
        "return cls(col=col, unit=1.0)",
    ),
    "at_boundary ignores identifiability": (
        "src/pycirce/_engine.py",
        "((best.V.ravel() == 0.0) & P.var_identified)",
        "(best.V.ravel() == 0.0)",
    ),
    "zero test without absolute floor": (
        "src/pycirce/_engine.py",
        "ZERO_ABS = 1e-14",
        "ZERO_ABS = 0.0",
    ),
    "cross reset may pick a range direction": (
        "src/pycirce/_engine.py",
        "                        if zero[j]\n                        else -np.inf\n",
        "                        if True\n                        else -np.inf\n",
    ),
    "no mean-only scoring step": (
        "src/pycirce/_engine.py",
        "    if ll_b > ll and (best is None or ll_b > best[2]):",
        "    if False:",
    ),
    "no truncated step": (
        "src/pycirce/_engine.py",
        "        for b_c, V_c in ((b + step_b, V_proj), (b + t_max * step_b, V_trunc)):",
        "        for b_c, V_c in ((b + step_b, V_proj),):",
    ),
    "no scoring step": (
        "src/pycirce/_engine.py",
        "    v = _variances(P, V)\n    theta = _theta(P, V)\n    free = theta != 0.0",
        "    return b, V, ll, False\n    v = _variances(P, V)\n    theta = _theta(P, V)\n    free = theta != 0.0",
    ),
    "projection admissibility always true": (
        "src/pycirce/_engine.py",
        '    Diagonal structure only (projected steps are not used for the full structure).\n    """\n',
        '    Diagonal structure only (projected steps are not used for the full structure).\n    """\n    return True\n',
    ),
    "EM zero-variance GLS removed": (
        "src/pycirce/_engine.py",
        "        if Z.shape[1]:",
        "        if False:",
    ),
    "polish threshold huge": (
        "src/pycirce/_engine.py",
        "POLISH_THRESHOLD = 1e-3",
        "POLISH_THRESHOLD = 1e9",
    ),
    "multistart takes first": (
        "src/pycirce/_engine.py",
        "    best = max(pool, key=lambda o: o.ll)",
        "    best = pool[0]",
    ),
}
only = sys.argv[1:]
for name, (path, old, new) in MUTS.items():
    if only and name not in only:
        continue
    dst = "/tmp/mut3/repo"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(
        SRC,
        dst,
        ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "*.egg-info", ".mypy_cache", ".ruff_cache", ".pytest_cache"
        ),
    )
    f = os.path.join(dst, path)
    s = open(f).read()
    if s.count(old) != 1:
        print(f"{name:<42s} NOT APPLIED ({s.count(old)} matches)", flush=True)
        continue
    with open(f, "w") as fh:
        fh.write(s.replace(old, new))
    env = dict(os.environ, PYTHONPATH=os.path.join(dst, "src"))
    try:
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-x",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            "not slow",
        ]
        p = subprocess.run(cmd, cwd=dst, env=env, capture_output=True, text=True, timeout=900)
        out = p.stdout.strip().splitlines()
        status = "KILLED" if p.returncode != 0 else "SURVIVED"
        detail = next((ln for ln in out if ln.startswith("FAILED")), out[-1] if out else "")
    except subprocess.TimeoutExpired:
        status, detail = "KILLED (timeout)", ""
    print(f"{name:<42s} {status}  {detail[:110]}", flush=True)
