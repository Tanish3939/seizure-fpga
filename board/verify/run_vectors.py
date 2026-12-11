"""Replay golden vector sets on the board (SPEC.md, Task 9.3).

    cd /home/xilinx/seizure
    python3 -m board.verify.run_vectors vectors/sample vectors/chb06 vectors/chb07

The same tests as the Phase 7 testbench (``hw/hls/tb/tb_seizure_accel.cpp``), in the same
order, through the driver and the real DMA:

1. On the freshly loaded overlay, before any profile: ``INFER`` and ``FILTER_ONLY`` must
   fail with error 7.
2. For each set: between consecutive sets, the swap test (set k-1's profile and 10 of its
   windows, then set k's and 10 of its windows, every score exact); then load the set's
   profile. For the first set only, the negative test: the blob with one flipped byte
   must fail with error 6 and leave the profile active (``profile_id`` unchanged and
   window 0 still scores as expected).
3. Six passes over every window, each starting with ``RESET_FILTER`` and following the
   set's flags: ``INFER`` (scores), ``DEBUG_TAP`` (``x8`` and scores), ``DEBUG_LAYERS``
   (every layer, ``g`` and scores), ``FILTER_ONLY`` (``y16``), ``FEATURES`` (``g`` and
   scores) and a mixed pass that rotates through the five modes, so the filter state
   must carry across modes (H2).
4. The derived swap: the profile with FC bias 1 raised by 1,000 under a new
   ``profile_id`` must score every one of 10 windows exactly 1,000 higher; reloading the
   original must give the expected scores again.

Every set's results go to ``results/board/verify_<set>.json``: per check the number of
comparisons, how many were exact and the first mismatch. Exit status 0 only if every
comparison in every set is exact; 1 otherwise; 2 if a set cannot be read.
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run as a file: make the board package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from board._golden.blob import pack  # noqa: E402
from board._golden.vectors import VectorSet, VectorSetError, read_set  # noqa: E402
from board.driver.seizure_accel import (  # noqa: E402
    DEFAULT_TIMEOUT_S,
    AccelError,
    AccelTimeout,
    ProfileError,
    SeizureAccel,
)
from board.verify._common import (  # noqa: E402
    DEFAULT_OUT,
    DEFAULT_OVERLAY,
    DEPLOY_INFO,
    Tally,
    provenance,
    write_json,
)

SWAP_WINDOWS = 10
SWAP_DELTA = 1000
LAYERS = ("conv1", "conv2", "conv3", "g")
PASSES = ("INFER", "DEBUG_TAP", "DEBUG_LAYERS", "FILTER_ONLY", "FEATURES", "mixed modes")
MIXED = ("INFER", "FEATURES", "DEBUG_TAP", "DEBUG_LAYERS", "FILTER_ONLY")


def _flags(vs: VectorSet, i: int) -> tuple[bool, bool]:
    """``(reset, bypass)`` of window ``i``; every pass resets at its first window."""
    f = int(vs.flags[i])
    return i == 0 or bool(f & 1), bool(f & 2)


def run_window(acc: SeizureAccel, vs: VectorSet, i: int, mode: str, check: str, t: Tally) -> None:
    """One call in ``mode`` on window ``i``, compared with the set's expected outputs."""
    reset, bypass = _flags(vs, i)
    w = vs.samples[i]
    try:
        if mode == "INFER":
            t.compare(check, i, "score", vs.score[i], acc.infer(w, reset=reset, bypass=bypass))
        elif mode == "FEATURES":
            g = acc.features(w, reset=reset, bypass=bypass)
            t.compare(check, i, "g", vs.layers["g"][i], g)
            t.compare(check, i, "score", vs.score[i], acc.last["score"])
        elif mode == "DEBUG_TAP":
            t.compare(check, i, "x8", vs.x8[i], acc.debug_tap(w, reset=reset, bypass=bypass))
            t.compare(check, i, "score", vs.score[i], acc.last["score"])
        elif mode == "DEBUG_LAYERS":
            out = acc.debug_layers(w, reset=reset, bypass=bypass)
            for key in LAYERS:
                t.compare(check, i, key, vs.layers[key][i], out[key])
            t.compare(check, i, "score", vs.score[i], out["score"])
        else:
            t.compare(check, i, "y16", vs.y16[i], acc.filter_only(w, reset=reset, bypass=bypass))
    except AccelTimeout:
        raise
    except AccelError as exc:
        t.fail(check, i, str(exc))


def before_load(acc: SeizureAccel, vs: VectorSet, t: Tally) -> None:
    """Error 7 before any profile (testbench step 1)."""
    for name, call in (("INFER", acc.infer), ("FILTER_ONLY", acc.filter_only)):
        try:
            call(vs.samples[0], reset=True)
        except AccelTimeout:
            raise
        except AccelError as exc:
            t.expect("before load", exc.code == 7, f"{name}: error {exc.code}, expected 7")
        else:
            t.expect("before load", False, f"{name} succeeded without a profile")


def corrupted_blob(acc: SeizureAccel, vs: VectorSet, t: Tally) -> None:
    """One flipped byte: error 6, and the loaded profile stays active."""
    words = np.frombuffer(pack(vs.profile), dtype="<u4").copy()
    words[100] ^= 0x00FF_0000  # one byte of the body, every bit flipped (as the testbench)
    try:
        acc.load_profile(words.tobytes())
    except AccelTimeout:
        raise
    except ProfileError as exc:
        t.expect("corrupted blob", exc.code == 6, f"error {exc.code}, expected 6")
    else:
        t.expect("corrupted blob", False, "the corrupted blob was accepted")
    status = acc.status()
    t.expect(
        "corrupted blob",
        status["profile_loaded"] and status["profile_id"] == vs.profile.profile_id,
        f"after the failed load: loaded {status['profile_loaded']}, profile_id "
        f"{status['profile_id']}, expected {vs.profile.profile_id}",
    )
    run_window(acc, vs, 0, "INFER", "corrupted blob", t)


def _shifted_blob(vs: VectorSet) -> tuple[bytes, int]:
    """The profile with FC bias 1 raised by ``SWAP_DELTA`` under a new ``profile_id``."""
    words = np.frombuffer(pack(vs.profile), dtype="<u4").copy()
    words[-2] = (int(words[-2]) + SWAP_DELTA) & 0xFFFF_FFFF  # biases precede the CRC (H4)
    words[3] ^= 0x8000_0000
    words[-1] = zlib.crc32(words[:-1].tobytes())
    return words.tobytes(), int(words[3])


def swap_derived(acc: SeizureAccel, vs: VectorSet, t: Tally) -> None:
    n = min(SWAP_WINDOWS, len(vs.score))
    if np.any(np.abs(vs.score[:n]) >= 1 << 30):
        t.expect("swap", False, "a score of 2^30 or more could saturate when shifted")
        return
    blob, shifted_id = _shifted_blob(vs)
    acc.load_profile(blob)
    t.expect("swap", acc.status()["profile_id"] == shifted_id, "profile_id of the shifted profile")
    for i in range(n):
        reset, bypass = _flags(vs, i)
        score = acc.infer(vs.samples[i], reset=reset, bypass=bypass)
        t.compare("swap", i, "shifted score", vs.score[i] + SWAP_DELTA, score)
    acc.load_profile(pack(vs.profile))
    for i in range(n):
        run_window(acc, vs, i, "INFER", "swap", t)


def swap_sets(acc: SeizureAccel, a: VectorSet, b: VectorSet, t: Tally) -> None:
    for vs in (a, b):
        acc.load_profile(pack(vs.profile))
        for i in range(min(SWAP_WINDOWS, len(vs.score))):
            run_window(acc, vs, i, "INFER", f"swap {a.meta['name']} -> {b.meta['name']}", t)


def verify_set(acc: SeizureAccel, vs: VectorSet, t: Tally) -> dict[str, Any]:
    """Load the set's profile, then every pass and the derived swap."""
    acc.load_profile(pack(vs.profile))
    cycles = []
    for name in PASSES:
        for i in range(len(vs.score)):
            mode = MIXED[i % len(MIXED)] if name == "mixed modes" else name
            run_window(acc, vs, i, mode, name, t)
            if name == "INFER" and "cycles_compute" in acc.last:
                cycles.append(int(acc.last["cycles_compute"]))
    swap_derived(acc, vs, t)
    return {"cycles_compute": {"min": min(cycles), "max": max(cycles)} if cycles else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sets", nargs="+", type=Path, metavar="SET_DIR")
    ap.add_argument("--overlay", default=DEFAULT_OVERLAY)
    ap.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    ap.add_argument("--deploy-info", default=DEPLOY_INFO)
    ap.add_argument("--timeout-ms", type=float, default=DEFAULT_TIMEOUT_S * 1000)
    args = ap.parse_args(argv)
    try:
        sets = [read_set(d) for d in args.sets]
    except (VectorSetError, OSError, KeyError, ValueError) as exc:
        print(f"run_vectors: {exc}", file=sys.stderr)
        return 2
    channels = {int(vs.meta["n_channels"]) for vs in sets}
    if len(channels) != 1:
        print(f"run_vectors: the sets mix channel counts {sorted(channels)}", file=sys.stderr)
        return 2
    acc = SeizureAccel(args.overlay, channels.pop(), timeout_s=args.timeout_ms / 1000)
    origin = provenance(args.overlay, acc.params, args.deploy_info)
    tallies = [Tally() for _ in sets]
    extras: list[dict[str, Any]] = [{} for _ in sets]
    aborted = None
    try:
        before_load(acc, sets[0], tallies[0])
        for k, vs in enumerate(sets):
            if k > 0:
                swap_sets(acc, sets[k - 1], vs, tallies[k])
            if k == 0:
                acc.load_profile(pack(vs.profile))
                corrupted_blob(acc, vs, tallies[0])
            extras[k] = verify_set(acc, vs, tallies[k])
    except AccelError as exc:  # a timeout or a failed load: the run cannot go on
        aborted = str(exc)
    passed = aborted is None and all(t.passed for t in tallies)
    for vs, t, extra, directory in zip(sets, tallies, extras, args.sets, strict=True):
        name = str(vs.meta["name"])
        record = {
            "set": name,
            "set_dir": str(directory),
            "windows": int(vs.meta["windows"]),
            "n_channels": int(vs.meta["n_channels"]),
            "profile_id": int(vs.profile.profile_id),
            "files_sha256": {k: v["sha256"] for k, v in vs.meta["files"].items()},
            "checks": t.checks,
            "passed": aborted is None and t.passed,
            "aborted": aborted,
            **extra,
            **origin,
        }
        write_json(args.out / f"verify_{name}.json", record)
        state = "PASS" if record["passed"] else "FAIL"
        exact = sum(r["exact"] for r in t.checks.values())
        total = sum(r["compared"] for r in t.checks.values())
        print(f"{name:10s} {exact}/{total} exact  {state}")
    if aborted:
        print(f"run_vectors: aborted: {aborted}", file=sys.stderr)
    acc.close()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
