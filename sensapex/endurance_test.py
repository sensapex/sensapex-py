"""Endurance test for Sensapex manipulators and stages, with all retry/unstick logic bypassed.

Each test case drives quickly to a random start position anywhere in the device's travel range
(a positioning move), then moves to a random end position at the test speed (a test move).
Each move is a single ``um_goto_position_ext`` call, polled until the drive status reports
completion. No MoveRequest, SDK-call retries, stall steps or poll thread are involved. Every
move the library would have papered over (by re-sending the goto, stepping a stalled axis, or
retrying a failed SDK call) is reported with its full context and logged to a JSON-lines file;
positioning and test moves are reported and tallied separately.

    python -m sensapex.endurance_test <device_id> [--keep-going] [--speed-range 50 2000] [--z-limits 5000 15000] ...
"""
import argparse
import contextlib
import json
import logging
import math
import os
import sys
import time
from collections import Counter, defaultdict
from ctypes import byref, c_float, c_int
from datetime import datetime

import numpy as np

from sensapex import UMP, UMError
from sensapex.sensapex import LIBUM_DEF_BCAST_ADDRESS, MoveRequest, _default_device_limits
from sensapex.utils import bytes_str

AXES = "xyzd"
DISTANCE_BINS = (0, 10, 100, 1000, 5000)  # µm
SPEED_BINS = (0, 100, 500, 2000)  # µm/s
#: An axis must get this much closer to its target (µm) to count as progressing.
PROGRESS_UM = 1.0
#: Axis speed is measured from 10% to 90% of its path, only when that should take at least this long (s).
SPEED_CHECK_MIN_S = 0.2
#: An axis moving slower than this fraction of the requested speed is reported as slow.
SLOW_AXIS_FRACTION = 0.5
#: Number of equal regions each axis's range is split into for the per-region problem rates.
REGIONS = 4
#: Labels for move kinds in reports.
KIND_LABELS = {"position": "positioning", "test": "test", "return": "return"}


def receive(ump, seconds):
    """Process incoming status/position packets for *seconds*; this is also the delay."""
    end = time.perf_counter() + seconds
    while True:
        remaining = end - time.perf_counter()
        if remaining <= 0:
            return
        with ump.lock:
            ump.lib.um_receive(ump.h, c_int(max(1, int(remaining * 1000))))


class RawDevice:
    """One device driven through bare SDK calls: no MoveRequest, no call retries, no poll thread."""

    def __init__(self, ump, dev_id):
        self.ump = ump
        self.dev_id = dev_id
        self.n_axes = ump.axis_count(dev_id)

    def receive(self, seconds):
        receive(self.ump, seconds)

    def drive_status(self):
        """Raw um_get_drive_status: 1 busy, 0 completed, -1 failed (other negatives are SDK errors)."""
        with self.ump.lock:
            return self.ump.lib.um_get_drive_status(self.ump.h, c_int(self.dev_id))

    def read_pos(self, time_limit):
        """Position in µm; *time_limit* 0 reads the cache, -1 forces a device read. Raises UMError."""
        xyzwe = c_float(), c_float(), c_float(), c_float(), c_int()
        self.ump.call("um_get_positions", c_int(self.dev_id), c_int(time_limit), *[byref(x) for x in xyzwe])
        return np.array([x.value for x in xyzwe[: self.n_axes]])

    def goto(self, target4, speed4, mode, acceleration):
        self.ump.call(
            "um_goto_position_ext",
            c_int(self.dev_id),
            *[c_float(x) for x in target4],
            *[c_float(int(s)) for s in speed4],
            c_int(mode),
            c_int(acceleration),
        )

    def stop(self):
        self.ump.call("um_stop", c_int(self.dev_id))


def run_move(raw, label, kind, target4, speed4, args, th):
    """Execute one raw move and return its record, including the problems found."""
    n = raw.n_axes
    rec = {
        "type": "move",
        "move": label,
        "kind": kind,
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "start": None,
        "target": target4[:n],
        "speed": speed4[:n],
        "mode": args.mode,
        "acceleration": args.acceleration,
        "settle_s": args.settle,
        "estimated_s": None,
        "deadline_s": None,
        "busy_after_s": None,
        "done_after_s": None,
        "drive_status": None,
        "timed_out": False,
        "pos_done": None,
        "final": None,
        "axis_speed": None,
        "errors": [],
        "trace": [],  # [t_s, drive_status, *cached_position]
    }
    try:
        start = raw.read_pos(-1)
        rec["start"] = start
        commanded = np.isfinite(target4[:n])
        dist = np.where(commanded, np.abs(target4[:n] - start), 0.0)
        estimated = float(np.max(dist / speed4[:n]))  # at the requested speed
        rec["estimated_s"] = estimated
        deadline = estimated * args.timeout_factor + args.timeout_margin
        rec["deadline_s"] = deadline
        target = target4[:n]
        closest = np.abs(target - start)  # per axis; NaN for axes not commanded
        last_progress = 0.0

        t0 = time.perf_counter()
        raw.goto(target4, speed4, args.mode, args.acceleration)
        while True:
            raw.receive(args.poll)
            t = time.perf_counter() - t0
            status = raw.drive_status()
            pos = raw.read_pos(0)
            rec["trace"].append([round(t, 4), status, *pos])
            remaining = np.abs(target - pos)
            if np.any(remaining[commanded] < closest[commanded] - PROGRESS_UM):
                closest = np.fmin(closest, remaining)
                last_progress = t
            if status > 0:
                if rec["busy_after_s"] is None:
                    rec["busy_after_s"] = t
            elif status < 0 or rec["busy_after_s"] is not None or t >= args.busy_grace:
                break
            # a slow axis that is still closing in is left to finish; it is reported as slow_axis/overran
            if t >= deadline and t - last_progress >= args.stall_timeout:
                rec["timed_out"] = True
                raw.stop()
                break
        rec["done_after_s"] = t
        rec["drive_status"] = status
        # what the library would see when it decides whether to retry
        rec["pos_done"] = raw.read_pos(-1)
        raw.receive(args.settle)
        rec["final"] = raw.read_pos(-1)
    except UMError as err:
        rec["errors"].append(str(err))
        with contextlib.suppress(UMError):
            raw.stop()
    if rec["start"] is not None:
        rec["axis_speed"] = measure_axis_speeds(rec)
    rec["problems"] = find_problems(rec, th)
    return rec


def measure_axis_speeds(rec):
    """Speed (µm/s) of each axis between 10% and 90% of its path, from the trace.

    None for axes not commanded, too short to measure, or that never got to 90%.
    """
    speeds = []
    for ax, (start, target, requested) in enumerate(zip(rec["start"], rec["target"], rec["speed"])):
        delta = target - start
        if not np.isfinite(delta) or 0.8 * abs(delta) / requested < SPEED_CHECK_MIN_S:
            speeds.append(None)
            continue
        t10 = t90 = None
        for row in rec["trace"]:
            fraction = (row[2 + ax] - start) / delta
            if t10 is None and fraction >= 0.1:
                t10 = row[0]
            if fraction >= 0.9:
                t90 = row[0]
                break
        speeds.append(None if t10 is None or t90 is None or t90 <= t10 else 0.8 * abs(delta) / (t90 - t10))
    return speeds


def find_problems(rec, th):
    """Return the problems in a move record: each one the library would have retried or hidden."""
    problems = []

    def add(kind, message, axis=None):
        problems.append({"kind": kind, "axis": axis, "message": message})

    for err in rec["errors"]:
        add("comm_error", f"SDK call failed (the library retries some calls silently): {err}")
    if rec["timed_out"]:
        add(
            "timeout",
            f"drive still busy {rec['done_after_s']:.2f} s after the goto with no axis progressing for "
            f"{th.stall_timeout:g} s (expected {rec['estimated_s']:.2f} s at the requested speed); sent um_stop",
        )
    elif rec["done_after_s"] is not None and rec["done_after_s"] > rec["deadline_s"]:
        add(
            "overran",
            f"drive reported done after {rec['done_after_s']:.2f} s; expected {rec['estimated_s']:.2f} s "
            f"at the requested speed (allowance {rec['deadline_s']:.2f} s)",
        )
    for ax, measured in enumerate(rec["axis_speed"] or ()):
        requested = rec["speed"][ax]
        if measured is not None and measured < SLOW_AXIS_FRACTION * requested:
            add(
                "slow_axis",
                f"axis {AXES[ax]}: moved at {measured:.1f} µm/s; requested {requested:.0f} µm/s",
                ax,
            )
    if rec["drive_status"] is not None and rec["drive_status"] < 0:
        add("drive_failed", f"um_get_drive_status returned {rec['drive_status']}")
    if rec["drive_status"] == 0 and rec["busy_after_s"] is None and rec["estimated_s"] > th.busy_grace:
        add(
            "no_busy_status",
            f"drive never reported busy for a move estimated at {rec['estimated_s']:.2f} s",
        )

    start, target, done, final = rec["start"], rec["target"], rec["pos_done"], rec["final"]
    if done is None:
        return problems
    for ax in range(len(done)):
        name = AXES[ax]
        if np.isfinite(target[ax]):
            before = abs(target[ax] - start[ax])
            err = abs(target[ax] - done[ax])
            settled = "" if final is None else f"; {abs(target[ax] - final[ax]):.2f} µm off after settling"
            if before >= th.stall_distance and before - err < before / 2:
                add(
                    "stall",
                    f"axis {name}: moved only {before - err:.2f} of {before:.2f} µm toward target{settled}; "
                    f"the library would step it {min(th.stall_step, err):g} µm and retry",
                    ax,
                )
            elif err > th.retry:
                beyond = "beyond" if err > th.fail else "within"
                add(
                    "missed_target",
                    f"axis {name}: {err:.2f} µm from target when the drive reported done "
                    f"(retry threshold {th.retry:g} µm, {beyond} fail threshold {th.fail:g} µm){settled}; "
                    f"the library would retry",
                    ax,
                )
        elif abs(done[ax] - start[ax]) > th.fail:
            add("uncommanded_drift", f"axis {name}: not commanded, but moved {abs(done[ax] - start[ax]):.2f} µm", ax)
        if final is not None and abs(final[ax] - done[ax]) > th.fail:
            add(
                "moved_after_done",
                f"axis {name}: moved {abs(final[ax] - done[ax]):.2f} µm in the {rec['settle_s']:g} s "
                f"after the drive reported done",
                ax,
            )
    return problems


def _bin(value, edges):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if value < hi:
            return f"{lo:g}-{hi:g}"
    return f">={edges[-1]:g}"


class Tally:
    """Problem rates broken down by per-axis move features, to help spot patterns."""

    def __init__(self, region_edges, last_direction):
        """*region_edges*: per axis, the lower edge of each region; *last_direction*: per axis,
        the direction of its previous move, shared between tallies because the axis is."""
        self.moves = 0
        self.problem_moves = 0
        self.kinds = Counter()  # kind -> moves showing it
        self.features = defaultdict(lambda: [0, 0])  # (feature, value) -> [axis-moves, with problems]
        self._region_edges = region_edges
        self._last_direction = last_direction

    def add(self, rec):
        """Count *rec* and return its per-axis features (also stored for the log)."""
        self.moves += 1
        problems = rec["problems"]
        if problems:
            self.problem_moves += 1
        self.kinds.update({p["kind"] for p in problems})
        if rec["start"] is None:
            return []
        bad_axes = {p["axis"] for p in problems if p["axis"] is not None}
        axis_moves = []
        for ax, (start, target) in enumerate(zip(rec["start"], rec["target"])):
            if not np.isfinite(target):
                continue
            name = AXES[ax]
            direction = "+" if target > start else "-"
            last = self._last_direction.get(ax)
            reversed_ = "first" if last is None else ("yes" if last != direction else "no")
            self._last_direction[ax] = direction
            features = {
                "axis": name,
                "axis+direction": name + direction,
                "direction reversed": reversed_,
                "distance (µm)": _bin(abs(target - start), DISTANCE_BINS),
                "speed (µm/s)": _bin(rec["speed"][ax], SPEED_BINS),
                "start region (µm)": name + " " + _bin(start, self._region_edges[ax]),
                "target region (µm)": name + " " + _bin(target, self._region_edges[ax]),
            }
            for item in features.items():
                row = self.features[item]
                row[0] += 1
                row[1] += ax in bad_axes
            axis_moves.append({**features, "delta": target - start, "problem": ax in bad_axes})
        return axis_moves

    def summary(self):
        return {
            "moves": self.moves,
            "problem_moves": self.problem_moves,
            "kinds": dict(self.kinds),
            "features": [[f, v, n, bad] for (f, v), (n, bad) in sorted(self.features.items())],
        }

    def format(self):
        lines = [f"moves: {self.moves}, with problems: {self.problem_moves}"]
        lines += [f"  {kind}: {count}" for kind, count in self.kinds.most_common()]
        if self.features:
            lines.append("axis-moves by feature (problem rate):")
            for (feature, value), (n, bad) in sorted(self.features.items()):
                lines.append(f"  {feature:>20} {value:>15}: {n:7d} moves {bad:5d} problems ({100 * bad / n:6.2f}%)")
        return "\n".join(lines)


def _fmt_block(rows, n_axes):
    width = max(len(label) for label, _ in rows)
    lines = [f"  {'':>{width}}  " + "".join(f"{AXES[i]:>11}" for i in range(n_axes))]
    for label, values in rows:
        cells = "".join(f"{'--':>11}" if not np.isfinite(v) else f"{v:11.2f}" for v in values)
        lines.append(f"  {label:>{width}}: {cells}")
    return "\n".join(lines)


def format_problem(rec, n_axes):
    kinds = ", ".join(sorted({p["kind"] for p in rec["problems"]}))
    lines = [f"\n==== {KIND_LABELS[rec['kind']]} move {rec['move']} at {rec['time']}: {kinds} ===="]
    lines += [f"  {p['message']}" for p in rec["problems"]]
    rows = [
        (label, rec[key])
        for label, key in (("start", "start"), ("target", "target"), ("at done", "pos_done"), ("after settle", "final"))
        if rec[key] is not None
    ]
    if rows:
        lines.append(_fmt_block(rows, n_axes))

    def secs(v):
        return "never" if v is None else f"{v:.3f} s"

    measured = ", ".join(
        f"{AXES[ax]} {v:.0f}" for ax, v in enumerate(rec["axis_speed"] or ()) if v is not None
    )
    lines.append(
        f"  speed {int(rec['speed'][0])} µm/s (measured: {measured or 'n/a'}), mode {rec['mode']}, "
        f"acceleration {rec['acceleration']}; "
        f"busy after {secs(rec['busy_after_s'])}, done after {secs(rec['done_after_s'])} "
        f"(estimated {secs(rec['estimated_s'])}), drive status {rec['drive_status']}"
    )
    return "\n".join(lines)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Endurance test: random raw moves with all retry/unstick logic bypassed. Stops at (or with "
        "--keep-going, reports) every move the library would have retried, unstuck, or hidden."
    )
    p.add_argument("device", type=int, nargs="?", help="Device ID to test")
    p.add_argument("--library-path", "-l", default=None, help="Folder containing the umsdk library")
    p.add_argument("--address", "-a", type=bytes_str, default=LIBUM_DEF_BCAST_ADDRESS,
                   help=f"Device network broadcast address (default {LIBUM_DEF_BCAST_ADDRESS.decode()})")
    p.add_argument("--group", "-g", default="A", help="Device group letter or number (default A)")
    p.add_argument("--debug", action="store_true", help="Enable Sensapex debug logging and packet capture")
    p.add_argument("--axes", default=None, help="Axes to move, e.g. xyz (default: all of the device's axes)")
    p.add_argument("--range", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                   help="Travel range (µm) for every axis (default: the device's physical range, inset by --margin; "
                   "required for stages)")
    p.add_argument("--margin", type=float, default=100,
                   help="Keep targets this many µm inside the physical range (default 100; ignored with --range)")
    for axis in AXES:
        p.add_argument(f"--{axis}-limits", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                       help=f"Keep {axis} targets within MIN..MAX µm, inside the travel range, to avoid an obstruction; "
                       f"{axis} must start inside these limits")
    p.add_argument("--distance", type=float, default=None,
                   help="Limit each test move to ±distance µm per axis from its start (default: anywhere in range)")
    p.add_argument("--speed", type=float, default=1000, help="Test move speed in µm/s (default 1000)")
    p.add_argument("--speed-range", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                   help="Pick each test move's speed log-uniformly from this range instead of --speed")
    p.add_argument("--position-speed", type=float, default=2000,
                   help="Speed in µm/s of the move to each test's random start position (default 2000)")
    p.add_argument("--acceleration", type=int, default=0, help="Max acceleration (0 = device default)")
    p.add_argument("--mode", type=int, default=1, help="um_goto_position_ext mode (1 = simultaneous, as the library)")
    p.add_argument("--iter", type=int, default=0, help="Number of test cases (default 0 = until stopped)")
    p.add_argument("--duration", type=float, default=None, help="Stop after this many minutes")
    p.add_argument("--keep-going", action="store_true", help="Report problems and continue instead of stopping")
    p.add_argument("--pause", type=float, default=0, help="Seconds between moves (default 0)")
    p.add_argument("--settle", type=float, default=0.25,
                   help="Seconds to wait after the drive reports done before re-reading the position (default 0.25)")
    p.add_argument("--poll", type=float, default=0.01, help="Status poll interval in seconds (default 0.01)")
    p.add_argument("--busy-grace", type=float, default=0.5,
                   help="If the drive never reports busy, treat the move as done after this many seconds (default 0.5)")
    p.add_argument("--timeout-factor", type=float, default=2.0,
                   help="A move overruns after factor × its duration at the requested speed + margin (default 2); "
                   "it is stopped as a timeout only once no axis has progressed for --stall-timeout seconds")
    p.add_argument("--timeout-margin", type=float, default=2.0, help="See --timeout-factor (default 2 s)")
    p.add_argument("--stall-timeout", type=float, default=2.0,
                   help="Seconds without progress, past the overrun allowance, before a move is stopped (default 2)")
    p.add_argument("--retry-threshold", type=float, default=None,
                   help="µm off target that counts as needing a retry (default: the library's)")
    p.add_argument("--fail-threshold", type=float, default=None,
                   help="µm off target that the library calls a failure (default: the library's)")
    p.add_argument("--seed", type=int, default=None, help="Random seed (default: random, printed and logged)")
    p.add_argument("--log", default=None, help="JSON-lines log path (default sensapex-endurance-dev<ID>-<time>.jsonl)")
    p.add_argument("--trace-all", action="store_true", help="Log the status/position trace of every move, not just problems")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.library_path is not None:
        UMP.set_library_path(args.library_path)
    group = args.group
    try:
        group = int(group)
    except ValueError:
        assert len(group) == 1 and group.isalpha(), f"Group must be a single letter or integer, got {group!r}"
        group = ord(group.upper()) - ord("A")

    ump = UMP.get_ump(address=args.address, group=group, start_poller=False)
    if args.debug:
        try:
            logging.basicConfig(level=logging.DEBUG)
            ump.set_debug_mode(True)
        except Exception as e:
            print(f"Could not enable Sensapex debug mode: {e}")

    receive(ump, 2)  # let the SDK discover devices
    devids = ump.list_devices()
    print(f"SDK version {ump.sdk_version().decode()}; group {chr(group + ord('A'))}; devices: {devids}")
    if args.device is None or args.device not in devids:
        print("Please specify one of the device IDs above.")
        return 1
    raw = RawDevice(ump, args.device)
    n = raw.n_axes

    if args.axes is None:
        args.axes = AXES[:n]
    axes_idx = [AXES.index(a) for a in args.axes.lower()]
    if any(i >= n for i in axes_idx):
        print(f"Device {args.device} has {n} axes ({AXES[:n]}); cannot move {args.axes}")
        return 1

    th = argparse.Namespace(
        retry=ump._retry_threshold if args.retry_threshold is None else args.retry_threshold,
        fail=ump._fail_threshold if args.fail_threshold is None else args.fail_threshold,
        stall_distance=MoveRequest.stall_distance,
        stall_step=MoveRequest.stall_step,
        busy_grace=args.busy_grace,
        stall_timeout=args.stall_timeout,
    )
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")
    rng = np.random.default_rng(seed)

    try:
        firmware = ump.get_firmware_version(args.device)
    except UMError as err:
        firmware = f"unavailable: {err}"
    initial = raw.read_pos(-1)
    if args.range is not None:
        lo, hi = np.full(n, args.range[0]), np.full(n, args.range[1])
    else:
        limits = _default_device_limits(args.device, n)
        if limits is None:
            print(f"No known travel range for device {args.device}; pass --range MIN MAX")
            return 1
        lo = np.array([low for low, _ in limits], dtype=float) + args.margin
        hi = np.array([high for _, high in limits], dtype=float) - args.margin
    for ax, axis in enumerate(AXES):
        axis_limits = getattr(args, f"{axis}_limits")
        if axis_limits is None:
            continue
        if ax >= n:
            print(f"Device {args.device} has {n} axes ({AXES[:n]}); cannot limit {axis}")
            return 1
        low, high = sorted(axis_limits)
        lo[ax], hi[ax] = max(lo[ax], low), min(hi[ax], high)
        if lo[ax] >= hi[ax]:
            print(f"--{axis}-limits {low:g} {high:g} leave no room within the travel range")
            return 1
        # Each move is a straight line, so it stays inside the limits only if it starts inside them.
        if ax in axes_idx and not low <= initial[ax] <= high:
            print(f"{axis} starts at {initial[ax]:.1f} µm, outside --{axis}-limits {low:g} {high:g}; "
                  f"move it inside the limits first")
            return 1
    region_edges = [np.linspace(lo[ax], hi[ax], REGIONS + 1)[:-1] for ax in range(n)]

    log_path = args.log or f"sensapex-endurance-dev{args.device}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    log_file = open(log_path, "a")

    def log(record):
        log_file.write(json.dumps(_jsonable(record)) + "\n")
        log_file.flush()

    log({
        "type": "header",
        "time": datetime.now().isoformat(timespec="seconds"),
        "sdk_version": ump.sdk_version().decode(),
        "device": args.device,
        "firmware": firmware,
        "n_axes": n,
        "start": initial,
        "range": [lo, hi],
        "seed": seed,
        "thresholds": vars(th),
        "args": {k: (v.decode() if isinstance(v, bytes) else v) for k, v in vars(args).items()},
    })
    print(f"Device {args.device}: {n} axes, firmware {firmware}, starting at {np.round(initial, 2).tolist()}")
    print(f"Moving {args.axes} within {np.round(lo, 1).tolist()} .. {np.round(hi, 1).tolist()} µm; seed {seed}")
    print(f"Positioning at {args.position_speed:g} µm/s; test moves at "
          + (f"{args.speed:g} µm/s" if args.speed_range is None else "{:g}-{:g} µm/s".format(*args.speed_range))
          + ("" if args.distance is None else f", up to ±{args.distance:g} µm per axis"))
    print(f"Retry threshold {th.retry:g} µm, fail threshold {th.fail:g} µm, stall distance {th.stall_distance:g} µm")
    print(f"Logging to {log_path}. Ctrl-C to stop.")

    last_direction = {}
    tallies = {kind: Tally(region_edges, last_direction) for kind in ("test", "position")}
    position_speed4 = np.full(4, float(max(1, int(args.position_speed))))  # speed < 1 crashes the uMp
    t_start = time.perf_counter()
    end_time = None if args.duration is None else t_start + args.duration * 60

    def do_move(case, kind, target4, speed4):
        """Run, tally, log and report one move; return True if it had problems."""
        rec = run_move(raw, case, kind, target4, speed4, args, th)
        rec["axis_moves"] = tallies[kind].add(rec)
        if not rec["problems"] and not args.trace_all:
            del rec["trace"]
        log(rec)
        if rec["problems"]:
            print(format_problem(rec, n), flush=True)
        else:
            err = np.nanmax(np.abs(rec["pos_done"] - rec["target"]))
            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.perf_counter() - t_start))
            print(
                f"\r{elapsed}  case {case} {KIND_LABELS[kind]:>11}  ok  max err {err:.2f} µm  "
                f"{rec['done_after_s']:.2f} s  problem moves so far: test {tallies['test'].problem_moves}, "
                f"positioning {tallies['position'].problem_moves}   ",
                end="",
                flush=True,
            )
        return bool(rec["problems"])

    stop_reason = "completed"
    try:
        case = 0
        while stop_reason == "completed" and (args.iter == 0 or case < args.iter):
            if end_time is not None and time.perf_counter() >= end_time:
                stop_reason = "duration reached"
                break
            case += 1
            start4 = np.full(4, np.nan)
            start4[axes_idx] = rng.uniform(lo[axes_idx], hi[axes_idx])
            end_lo, end_hi = lo, hi
            if args.distance is not None:
                end_lo = np.maximum(lo, start4[:n] - args.distance)
                end_hi = np.minimum(hi, start4[:n] + args.distance)
            end4 = np.full(4, np.nan)
            end4[axes_idx] = rng.uniform(end_lo[axes_idx], end_hi[axes_idx])
            if args.speed_range is None:
                speed = args.speed
            else:
                speed = math.exp(rng.uniform(math.log(args.speed_range[0]), math.log(args.speed_range[1])))
            speed4 = np.full(4, float(max(1, int(speed))))

            for kind, target4, move_speed4 in (("position", start4, position_speed4), ("test", end4, speed4)):
                if do_move(case, kind, target4, move_speed4) and not args.keep_going:
                    stop_reason = "problem detected"
                    break
            if args.pause:
                raw.receive(args.pause)
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        with contextlib.suppress(UMError):
            raw.stop()

    elapsed = time.perf_counter() - t_start
    print(f"\n\n==== stopped: {stop_reason} after {time.strftime('%H:%M:%S', time.gmtime(elapsed))} ====")
    for kind in ("test", "position"):
        print(f"\n---- {KIND_LABELS[kind]} moves ----")
        print(tallies[kind].format())
    log({
        "type": "summary",
        "stop_reason": stop_reason,
        "elapsed_s": elapsed,
        **{kind: tally.summary() for kind, tally in tallies.items()},
    })

    if stop_reason == "problem detected":
        print("Leaving the device where it stopped for inspection.")
    else:
        print("Returning to the starting position.")
        target4 = np.full(4, np.nan)
        target4[:n] = initial
        rec = run_move(raw, "return", "return", target4, position_speed4, args, th)
        log(rec)
        if rec["problems"]:
            print(format_problem(rec, n))
    log_file.close()
    print(f"Log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
