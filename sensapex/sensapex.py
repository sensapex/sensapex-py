from __future__ import annotations

from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_byte,
    c_char,
    c_char_p,
    c_float,
    c_int,
    c_longlong,
    c_short,
    c_uint,
    c_ulong,
    c_ushort,
    c_void_p,
    create_string_buffer,
    pointer,
)

import atexit
import contextlib
import ctypes
import logging
import traceback
import numpy as np
import os
import platform
import subprocess
import sys
import threading
import time
import warnings
from ctypes.util import find_library
from datetime import datetime
from pathlib import Path
from timeit import default_timer
from traceback import format_stack
from typing import Dict, List, Union

if sys.platform == "win32":
    DUMPCAP = r"C:\Program Files\Wireshark\dumpcap.exe"
else:
    DUMPCAP = "dumpcap"

SOCKET = c_int
if sys.platform == "win32" and platform.architecture()[0] == "64bit":
    SOCKET = c_longlong

LIBUM_MAX_MANIPULATORS = 254
LIBUM_MAX_LOG_LINE_LENGTH = 256
LIBUM_DEF_TIMEOUT = 20
LIBUM_DEF_BCAST_ADDRESS = b"169.254.255.255"
LIBUM_DEVICE_SUBNET = "169.254.0.0/16"
LIBUM_DEF_GROUP = 0
LIBUM_MAX_MESSAGE_SIZE = 1502
LIBUM_ARG_UNDEF = float("nan")
X_AXIS = 1
Y_AXIS = 2
Z_AXIS = 4
D_AXIS = 8

# error codes
LIBUM_NO_ERROR = 0  # No error
LIBUM_OS_ERROR = -1  # Operating System level error
LIBUM_NOT_OPEN = -2  # Communication socket not open
LIBUM_TIMEOUT = -3  # Timeout occurred
LIBUM_INVALID_ARG = -4  # Illegal command argument
LIBUM_INVALID_DEV = -5  # Illegal Device Id
LIBUM_INVALID_RESP = -6  # Illegal response received


class sockaddr_in(Structure):
    _fields_ = [
        ("family", c_short),
        ("port", c_ushort),
        ("in_addr", c_byte * 4),
        ("zero", c_byte * 8),
    ]


log_func_ptr = CFUNCTYPE(c_void_p, c_int, c_void_p, POINTER(c_char), POINTER(c_char))


class um_positions(Structure):
    _fields_ = [
        ("x", c_int),
        ("y", c_int),
        ("z", c_int),
        ("w", c_int),
        ("updated", c_ulong),
    ]


class um_state(Structure):
    _fields_ = [
        ("last_received_time", c_ulong),
        ("socket", SOCKET),
        ("own_id", c_int),
        ("message_id", c_int),
        ("last_device_sent", c_int),
        ("last_device_received", c_int),
        ("retransmit_count", c_int),
        ("refresh_time_limit", c_int),
        ("last_error", c_int),
        ("last_os_errno", c_int),
        ("timeout", c_int),
        ("udp_port", c_int),
        ("last_status", c_int * LIBUM_MAX_MANIPULATORS),
        ("drive_status", c_int * LIBUM_MAX_MANIPULATORS),
        ("drive_status_id", c_ushort * LIBUM_MAX_MANIPULATORS),
        ("addresses", sockaddr_in * LIBUM_MAX_MANIPULATORS),
        ("cu_address", sockaddr_in),
        ("last_positions", um_positions * LIBUM_MAX_MANIPULATORS),
        ("laddr", sockaddr_in),
        ("raddr", sockaddr_in),
        ("errorstr_buffer", c_char * LIBUM_MAX_LOG_LINE_LENGTH),
        ("verbose", c_int),
        ("log_func_ptr", log_func_ptr),
        ("log_print_arg", c_void_p),
    ]


def _fmt_row(values, widths=None):
    """Format one row of per-axis values; NaN (an axis left out of the request) prints as --."""
    cells = ["--" if v is None or not np.isfinite(v) else f"{v:.1f}" for v in values]
    if widths is None:
        widths = [max(len(c) for c in cells)] * len(cells)
    return "(" + ", ".join(f"{c:>{w}}" for c, w in zip(cells, widths)) + ")"


def _default_device_limits(dev_id, n_axes=None):
    """Return default (min, max) µm limits per axis for *dev_id*, or None if unknown.

    uMp manipulators (id 1–19) have a documented 20 mm travel range per axis.
    uMs stages (id 20–29) vary by model (25 mm, 50 mm, …) so no default is
    assumed — pass limits explicitly (see SensapexDevice.set_limits).
    Other device types (pressure controllers, etc.) are not positional.
    """
    if dev_id < 20:
        n = n_axes if n_axes is not None else 4
        return [(0, 20000)] * n
    return None


def _fmt_position_block(labeled_rows):
    """Format labeled per-axis rows into a column-aligned block."""
    cells = [["--" if v is None or not np.isfinite(v) else f"{v:.1f}" for v in row] for _, row in labeled_rows]
    n_cols = max(len(row) for row in cells)
    # rows may be ragged: a 3-axis device still commands 4 axis values
    widths = [max(len(row[i]) for row in cells if i < len(row)) for i in range(n_cols)]
    label_w = max(len(label) for label, _ in labeled_rows)
    return "\n".join(
        f"{label:>{label_w}}: " + _fmt_row(row, widths) for (label, row) in labeled_rows
    )


class MoveRequest(object):
    """Class for coordinating and tracking moves."""

    #: An axis at least this far (µm) from its target at the start of an attempt, that
    #: closes less than half of that gap, is stalled; see :meth:`_stall_step`.
    stall_distance = 5.0
    #: Length (µm) of the relative step that frees a stalled axis; uMp overshoots it by ~0.5 µm.
    stall_step = 1.0

    def __init__(
        self,
        ump,
        dev,
        dest,
        speed,
        simultaneous=True,
        linear=False,
        max_acceleration=0,
        retry_threshold=0.5,
        fail_threshold=1.0,
        name=None,
        max_attempts=5,
        limits=None,
    ):
        self._stack = traceback.StackSummary.extract(traceback.walk_stack(None))
        self._next_move_index = 0
        self.last_pos_exception = None
        self.name = name
        self.dev = dev
        self.limits = limits
        self.finished = False
        self.finished_event = threading.Event()
        self.interrupt_reason = None
        self.interrupted = False
        self.last_pos = None
        self.attempts = 0
        self.stall_steps = 0
        self._attempt_start_pos = None
        self.max_attempts = 5 if max_attempts is None else max_attempts
        self.retry_threshold = np.array([retry_threshold] * 4)
        self.fail_threshold = np.array([fail_threshold] * 4)
        self.speed = speed
        self.start_time = timer()
        self.target_pos = dest
        self.ump = ump

        linear = linear and simultaneous

        self.start_pos = self._read_position()
        if len(self.start_pos) != len(dest):
            raise ValueError(
                f"Device #{self.dev} is configured for {len(self.start_pos)} axes, "
                f"but target position has {len(dest)} elements."
            )

        # extend dest to 4 values
        def resize_to_4(arr):
            return np.array([arr[i] if (i < len(arr) and arr[i] is not None) else np.nan for i in range(4)]).astype(
                float
            )

        dest4 = resize_to_4(dest)

        # disable axes that are already close enough to their target
        diff = dest4 - resize_to_4(self.start_pos)
        no_move_mask = np.abs(diff) < self.retry_threshold
        dest4[no_move_mask] = np.nan

        # assign speeds to each axis
        min_speed = 1.0  # speed < 1 crashes the uMp
        if linear:
            dist = max(1.0, np.linalg.norm(diff[np.isfinite(diff)]))
            speed = np.clip(speed * np.abs(diff / dist), min_speed, np.inf)
            speed[~np.isfinite(speed)] = 0
        else:
            speed = [max(min_speed, speed)] * 4

        # pick acceleration value
        if max_acceleration == 0 or max_acceleration is None:
            if self.ump.default_max_accelerations[dev] is not None:
                max_acceleration = self.ump.default_max_accelerations[dev]
            else:
                max_acceleration = 0

        # Remember how the move was actually commanded. When a move misses its target the
        # final position rarely explains why on its own; the speeds, the movement mode and
        # which axes were left out of the request usually do.
        self.simultaneous = simultaneous
        self.linear = linear
        self.max_acceleration = max_acceleration
        self.commanded_dest = np.array(dest4, dtype=float)
        self.axis_speeds = np.array(speed, dtype=float)

        if simultaneous:
            self.estimated_duration = max(np.array(diff) / speed[: len(diff)])
            self._moves = (self._movement_args(max_acceleration, dest4, speed, simultaneous),)
        else:
            self.estimated_duration = sum(np.array(diff) / speed[: len(diff)])
            if ump.get_device(dev).is_stage:
                self._moves = (
                    self._movement_args(
                        max_acceleration, (dest4[0], float("nan"), float("nan"), float("nan")), speed, simultaneous
                    ),
                    self._movement_args(
                        max_acceleration, (float("nan"), dest4[1], float("nan"), float("nan")), speed, simultaneous
                    ),
                    self._movement_args(max_acceleration, dest4, speed, simultaneous),
                )
            elif self.start_pos[0] < dest4[0]:  # manipulator starting behind the dest means insertion
                just_y = dest4.copy()
                just_y[0] = float("nan")
                just_y[2] = float("nan")
                just_yz = dest4.copy()
                just_yz[0] = float("nan")
                self._moves = (
                    self._movement_args(max_acceleration, just_y, speed, simultaneous),
                    self._movement_args(max_acceleration, just_yz, speed, simultaneous),
                    self._movement_args(max_acceleration, dest4, speed, simultaneous),
                )
            else:  # manipulator extraction
                # TODO handle nan for x, as well as start == dest?
                just_x = dest4.copy()
                just_x[1] = float("nan")
                just_x[2] = float("nan")
                just_xz = dest4.copy()
                just_xz[1] = float("nan")
                self._moves = (
                    self._movement_args(max_acceleration, just_x, speed, simultaneous),
                    self._movement_args(max_acceleration, just_xz, speed, simultaneous),
                    self._movement_args(max_acceleration, dest4, speed, simultaneous),
                )

    def describe_request(self) -> str:
        """Return a description of the parameters this move was issued with.

        Appended to failure messages so a missed target can be diagnosed without
        digging the request back out of the caller.
        """
        return "\n".join([
            f"     axis speed: {_fmt_row(self.axis_speeds)} um/s (requested {self.speed!r})",
            f"           mode: simultaneous={self.simultaneous}, linear={self.linear}, "
            f"max_acceleration={self.max_acceleration}",
            f"     thresholds: retry={float(self.retry_threshold[0]):g} um, "
            f"fail={float(self.fail_threshold[0]):g} um, max_attempts={self.max_attempts}, "
            f"stall_steps={self.stall_steps}",
            f"         timing: {timer() - self.start_time:.2f} s elapsed, "
            f"{self.estimated_duration:.2f} s estimated",
            f"        request: name={self.name!r}, device={self.dev}",
        ])

    def _movement_args(self, max_acceleration, pos4, speed, simultaneous) -> List[Union[c_int, c_float]]:
        mode = int(bool(simultaneous))  # whether all axes move simultaneously
        retval: List[Union[c_int, c_float]] = [c_int(self.dev)]
        retval += [c_float(x) for x in pos4]
        retval += [c_float(int(x)) for x in speed]
        retval += [c_int(int(x)) for x in [mode, max_acceleration]]
        assert len(retval) == 11
        return retval

    def interrupt(self, reason):
        self.ump.call("um_stop", c_int(self.dev))
        self.interrupt_reason = reason
        self.interrupted = True
        self.finish()

    def finish(self):
        try:
            self.last_pos = self._read_position()
        except Exception as e:
            self.last_pos_exception = e
        finally:
            self.finished = True
            self.finished_event.set()

    def start(self):
        """Send the first call of the next attempt, preceded by a stall step if one is needed."""
        pos = self.start_pos if self.attempts == 0 else self._read_position()
        step = self._stall_step(pos)
        self._attempt_start_pos = pos
        self.attempts += 1
        self._next_move_index = 0
        try:
            if step is not None:
                self.stall_steps += 1
                self.ump.get_logger(self.dev).warning(
                    f"axes stalled on attempt {self.attempts - 1}; stepping {_fmt_row(step)} um before retrying"
                )
                stalled = step != 0
                self.ump.take_step(
                    self.dev, step, np.where(stalled, self.axis_speeds, 0), max_acceleration=int(self.max_acceleration)
                )
            self.make_next_call()
        except UMError as err:
            if err.errno == -4:
                # invalid argument; don't try again
                self.interrupted = True
                self.interrupt_reason = str(err)
                self.finish()

    def _stall_step(self, pos):
        """Return the 4-axis relative step (µm) that frees axes stalled on the last attempt, or None.

        A stalled axis gets :attr:`stall_step` toward its commanded target (less if closer);
        other axes get 0. uMp firmware can leave an axis unresponsive to gotos in one
        direction until it is moved by a relative step.
        """
        if self._attempt_start_pos is None:
            return None
        n = len(pos)
        target = self.commanded_dest[:n]
        before = np.abs(target - self._attempt_start_pos)
        after = target - pos
        with np.errstate(invalid="ignore"):
            stalled = (before >= self.stall_distance) & (before - np.abs(after) < before / 2)
        if not np.any(stalled):
            return None
        step = np.zeros(4)
        step[:n][stalled] = np.sign(after[stalled]) * np.minimum(self.stall_step, np.abs(after[stalled]))
        return step

    def is_in_progress(self):
        return self.ump.is_busy(self.dev)

    def can_retry(self):
        return self.attempts < self.max_attempts and not self.finished

    def _read_position(self):
        return np.array(self.ump.get_pos(self.dev, timeout=-1))

    def reached_target(self):
        pos = self._read_position()
        target = np.array(self.target_pos).astype(float)
        err = np.abs(pos - target)
        mask = np.isfinite(err)
        return np.all(err[mask] <= self.fail_threshold[: len(mask)][mask])

    def should_retry(self):
        pos = self._read_position()
        target = np.array(self.target_pos).astype(float)
        err = np.abs(pos - target)
        mask = np.isfinite(err)
        return np.any(err[mask] > self.retry_threshold[: len(mask)][mask])

    def has_more_calls_to_make(self):
        return self._next_move_index < len(self._moves)

    def make_next_call(self):
        try:
            self.ump.call("um_goto_position_ext", *self._moves[self._next_move_index])
        finally:
            self._next_move_index += 1


class UMError(Exception):
    def __init__(self, msg, errno, oserrno):
        Exception.__init__(self, msg)
        self.errno = errno
        self.oserrno = oserrno


_timer_offset = time.time() - default_timer()


def timer():
    global _timer_offset
    return _timer_offset + default_timer()


class UMP(object):
    """Wrapper for the Sensapex uMp API.

    All calls except get_ump are thread-safe.
    """

    _pcap_proc: Union[subprocess.Popen, None]

    _last_move: Dict[int, MoveRequest]

    _lib = None
    _lib_path = None
    _single = None
    _um_state = None
    _debug_at_cls = False
    _default_group = LIBUM_DEF_GROUP
    _default_address = LIBUM_DEF_BCAST_ADDRESS

    @classmethod
    def set_library_path(cls, path: str):
        cls._lib_path = path

    @classmethod
    def set_default_address(cls, address):
        cls._default_address = address

    @classmethod
    def set_default_group(cls, group):
        cls._default_group = group

    @classmethod
    def get_lib(cls):
        if cls._lib is None:
            cls._lib = cls.load_lib()
            cls._lib.um_get_version.restype = c_char_p
        return cls._lib

    @classmethod
    def load_lib(cls):
        path = os.path.abspath(os.path.dirname(__file__))

        if sys.platform == "win32":
            # Try package directory first (where pip install puts um.dll)
            package_lib = os.path.join(path, "um.dll")
            if os.path.exists(package_lib):
                return ctypes.windll.LoadLibrary(package_lib)

            # Fall back to find_library (searches PATH and registry)
            if cls._lib_path is None:
                cls._lib_path = find_library("um") or find_library("libum")
            if cls._lib_path is not None:
                return ctypes.windll.LoadLibrary(cls._lib_path)

            # Last resort: try loading by name
            with contextlib.suppress(OSError, AttributeError):
                return ctypes.windll.libum
            return ctypes.windll.LoadLibrary(os.path.join(path, "um"))
        else:
            # Try package directory first
            package_lib = os.path.join(path, "libum.so")
            if os.path.exists(package_lib):
                return ctypes.cdll.LoadLibrary(package_lib)

            # Fall back to find_library
            if cls._lib_path is None:
                cls._lib_path = find_library("um") or find_library("libum")
            if cls._lib_path is not None:
                return ctypes.cdll.LoadLibrary(cls._lib_path)

            return ctypes.cdll.LoadLibrary(package_lib)

    @classmethod
    def get_um_state_class(cls):
        if cls._um_state is None:
            cls._um_state = um_state
        return cls._um_state

    @classmethod
    def get_ump(cls, address=None, group=None, start_poller=True, handle_atexit=True) -> UMP:
        """Return a singleton UM instance."""
        if address is None:
            address = cls._default_address
        if group is None:
            group = cls._default_group
        # question: can we have multiple UM instances with different address/group ?
        if cls._single is None:
            cls._single = UMP(address=address, group=group, start_poller=start_poller, handle_atexit=handle_atexit)
        return cls._single

    def __init__(self, address, group, start_poller=True, handle_atexit=True):
        self._handle_atexit = handle_atexit
        self.broadcast_address = address.decode()
        self.lock = threading.RLock()
        if self._single is not None:
            raise RuntimeError("Won't create another UM object. Use get_ump() instead.")
        self._timeout = 200

        # duration that manipulator must be not busy before a move is considered complete.
        self.move_expire_time = 50e-3

        self._retry_threshold = 0.1
        self._fail_threshold = 0.999
        self.default_max_accelerations = {}

        self.lib = self.get_lib()
        self.lib.um_errorstr.restype = c_char_p

        self._debug = self._debug_at_cls
        self._debug_dir = "sensapex-debug"
        self._debug_file = None
        self._pcap_proc = None
        self._dev_ids_seen = set()
        self._set_debug_mode(self._debug)

        min_version = (1, 35)
        max_version = (1, 504)
        version_str = self.sdk_version()
        version = tuple(map(int, version_str.lstrip(b"v").split(b".")))

        if version < min_version:
            min_version_str = "v{:d}.{:03d}".format(*min_version)
            raise RuntimeError(
                f"SDK version {min_version_str} or later required (your version is {version_str} in {self.lib._name})"
            )
        if version > max_version:
            max_version_str = "v{:d}.{:03d}".format(*max_version)
            raise RuntimeError(
                f"SDK version {max_version_str} or lower required (your version is {version_str} in {self.lib._name})"
            )

        self.h = None
        self.open(address=address, group=group)

        # keep track of requested moves and whether they completed, failed, or were interrupted.
        self._last_move = {}  # {device: MoveRequest}
        # last time each device was seen moving
        self._last_busy_time = {}

        self._um_has_axis_count = hasattr(self.lib, "um_get_axis_count")
        self._axis_counts = {}

        self.devices = {}
        self.loggers = {}

        self.poller = PollThread(self)
        if start_poller:
            self.poller.start()

    def set_timeout(self, value: int):
        self.h.timeout = c_int(value)

    @classmethod
    def set_debug_mode(cls, enabled: bool) -> None:
        cls._debug_at_cls = enabled
        if cls._single is not None:
            cls._single._set_debug_mode(enabled)

    def get_logger(self, device_id: int):
        """Return a logger for the specified device ID, which can be used to retrieve debug messages related to that device."""
        if device_id not in self.loggers:
            self.loggers[device_id] = logging.getLogger(f"sensapex.device{device_id}")
        return self.loggers[device_id]

    def _set_debug_mode(self, enabled: bool) -> None:
        with self.lock:
            if enabled:
                self._ensure_debug_can_be_enabled()
                self._debug = True
                self._debug_file = open(os.path.join(self._debug_dir, "sensapex-debug.log"), "a")
                self._write_debug("======== Debug logging enabled =======")
                self._start_pcap()
            else:
                self._debug = False
                if self._pcap_is_running():
                    self._stop_pcap()
                if self._debug_file is not None:
                    self._debug_file.close()
                    self._debug_file = None
        if self._debug:
            self._write_debug(f"SDK version {self.sdk_version()}")

    def _ensure_debug_can_be_enabled(self):
        try:
            Path(self._debug_dir).mkdir(parents=True, exist_ok=True)
        except PermissionError as e:
            raise RuntimeError(f"user does not have permission to create debug directory {self._debug_dir}") from e
        try:
            returncode = subprocess.run([DUMPCAP, "-v"], capture_output=True).returncode
            if returncode != 0:
                raise RuntimeError(f"dumpcap executable '{DUMPCAP}' failed with return {returncode}")
        except PermissionError as e:
            raise RuntimeError(f"user does not have permission to use dumpcap executable '{DUMPCAP}'") from e
        except FileNotFoundError as e:
            raise RuntimeError(f"dumpcap executable '{DUMPCAP}' not found; is Wireshark installed?") from e

    def _write_debug(self, message: str, error: Union[Exception, None] = None):
        if self._debug:
            self._debug_file.write(f"[{datetime.now().isoformat()}] {message}\n")
            if error is not None:
                self._debug_file.write("".join(format_stack()[:-2]))
                # TODO get crashlog from devices (sdk does not yet provide)

    def create_debug_archive(self) -> str:
        """Zip up the debug log and all pcap files for distribution to Sensapex."""
        pass  # TODO

    def _start_pcap(self) -> None:
        """Start the pcap process"""
        import psutil

        addr_parts = self.broadcast_address.split(".")
        addr_parts[-2] = "0"
        addr_parts[-1] = "0"
        masked_net = ".".join(addr_parts)

        now = "".join(datetime.now().isoformat().split(":"))
        dumpcap_args = [
            DUMPCAP,
            "-w",
            os.path.join(os.getcwd(), self._debug_dir, f"sensapex-{now}.pcap"),
        ]
        for interface, addrs in psutil.net_if_addrs().items():
            if "loopback" not in interface.lower() and interface != "lo":
                dumpcap_args += ["-i", interface, "-f", f"net {masked_net}/16 and udp"]
                self._write_debug(f"Found network interface {interface} with addresses {addrs!r}")

        self._pcap_proc = subprocess.Popen(dumpcap_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _pcap_is_running(self) -> bool:
        """Whether or not the pcap process is running"""
        return self._pcap_proc is not None and self._pcap_proc.poll() is None

    def _stop_pcap(self) -> None:
        """Gently terminate the pcap process"""
        if self._pcap_is_running():
            try:
                self._pcap_proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._pcap_proc.kill()
                if self._pcap_is_running():
                    try:
                        self._pcap_proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        self._pcap_proc.terminate()

    def get_device(self, dev_id, *args, **kwargs) -> SensapexDevice:
        """

        Returns
        -------
        SensapexDevice
        """
        if dev_id not in self.devices:
            all_devs = self.list_devices()
            if dev_id not in all_devs:
                raise ValueError(f"Invalid sensapex device ID {dev_id}. Options are: {all_devs!r}")
            self.devices[dev_id] = SensapexDevice(dev_id, *args, **kwargs)
            self.track_device_ids(dev_id)
        return self.devices[dev_id]

    def sdk_version(self):
        """Return version of UM SDK."""
        self.lib.um_get_version.restype = c_char_p
        return self.lib.um_get_version()

    def list_devices(self, max_id=50):
        """Return a list of all connected device IDs."""
        devarray = (c_int * max_id)()
        r = self.call("um_get_device_list", byref(devarray), c_int(max_id))
        devs = [devarray[i] for i in range(r)]
        self._write_debug(f"device ids: {devs!r}")
        self.track_device_ids(*devs)
        return devs

    def axis_count(self, dev):
        if not self._um_has_axis_count:
            return 4
        c = self._axis_counts.get(dev, None)
        if c is None:
            c = self.call("um_get_axis_count", dev)
            self.set_axis_count(dev, c)
        return c

    def set_axis_count(self, dev, count):
        self._axis_counts[dev] = count

    def call(self, fn, *args, retries: "int | None" = None):
        with self.lock:
            if self.h is None:
                raise TypeError("UM is not open.")
            self._write_debug(f"calling SDK {fn} with args {args!r}")
            rval = getattr(self.lib, fn)(self.h, *args)
            self._write_debug(f"{fn}({args!r}) -> {rval}")
            if rval < 0:
                err = self.lib.um_last_error(self.h)
                if err == -1:
                    oserr = self.lib.um_last_os_errno(self.h)
                    err_msg = f"UM OS Error {oserr:d}: {os.strerror(oserr)}"
                    exc = UMError(err_msg, None, oserr)
                else:
                    errstr = self.lib.um_errorstr(err).decode()
                    err_msg = f"UM Error: {err:d}: '{errstr}' from {fn}{args!r}"
                    exc = UMError(err_msg, err, None)
                self._write_debug(err_msg, error=exc)
                if retries and retries > 0:
                    self._write_debug(err_msg)
                    warnings.warn(err_msg)
                    return self.call(fn, *args, retries=retries - 1)
                else:
                    raise exc
            return rval

    def set_max_acceleration(self, dev, max_acc):
        self.default_max_accelerations[dev] = max_acc

    def open(self, address, group):
        """Open the UM devices at the given address.

        The default address "169.254.255.255" should suffice in most situations.
        """
        if self.h is not None:
            raise TypeError("UM is already open.")
        addr = create_string_buffer(address)
        self.lib.um_open.restype = c_longlong
        ptr = self.lib.um_open(addr, c_uint(self._timeout), c_int(group))
        if ptr <= 0:
            raise RuntimeError("Error connecting to UM:", self.lib.um_errorstr(ptr))
        self.h = pointer(self.get_um_state_class().from_address(ptr))
        if self._handle_atexit:
            atexit.register(self.close)

    def close(self):
        """Close the UM device."""
        if self.poller.is_alive():
            self.poller.stop()
            self.poller.join()
        with self.lock:
            self.lib.um_close(self.h)
            self.h = None
        self.set_debug_mode(False)

    @staticmethod
    def is_positionable(dev_id):
        return dev_id < 30

    def get_pos(self, dev, timeout=0):
        """Return the absolute position of the specified device (in um).

        If *timeout* == 0, then the position is returned directly from cache
        and not queried from the device.
        """
        if timeout is None:
            timeout = self._timeout
        xyzwe = c_float(), c_float(), c_float(), c_float(), c_int()
        timeout = c_int(timeout)

        self.call("um_get_positions", c_int(dev), timeout, *[byref(x) for x in xyzwe], retries=1)

        n_axes = self.axis_count(dev)
        positions = [x.value for x in xyzwe[:n_axes]]
        self._write_debug(f"positions: {positions!r}")
        return positions

    def goto_pos(self, dev, dest, speed, simultaneous=True, linear=False, max_acceleration=0, name=None, max_attempts=None, limits=None):
        """Request the specified device to move to an absolute position (in um).

        Parameters
        ----------
        dev : int
            ID of device to move
        dest : array-like
            X,Y,Z,W coordinates to move to. Values may be NaN or omitted to leave
            the axis unaffected.
        speed : float
            Manipulator speed in um/sec
        simultaneous: bool
            If True, then all axes begin moving at the same time
        linear : bool
            If True, then axis speeds are scaled to produce more linear movement, requires simultaneous
        max_acceleration : int
            Maximum acceleration in um/s^2
        name : str | None
            Optional decription of the reason for this move, used in logging and error messages
        max_attempts : int | None
            Maximum number of move attempts before raising an error. Defaults to 5.

        Returns
        -------
        move_request : MoveRequest
            Object that can be used to retrieve the status of this move at a later time.
        """
        next_move = MoveRequest(
            self,
            dev,
            dest,
            speed,
            simultaneous,
            linear,
            max_acceleration,
            self._retry_threshold,
            self._fail_threshold,
            name=name,
            max_attempts=max_attempts,
            limits=limits,
        )
        logger = self.get_logger(dev)
        logger.debug(f"Move to {dest!r} speed={speed} simultaneous={simultaneous}, linear={linear}, max_acceleration={max_acceleration}, name={name!r}")
        with self.lock:
            last_move = self._last_move.get(dev, None)
            if last_move is not None:
                name = '' if name is None else f' ({name})'
                # Interrupt is required here; otherwise uMp finishes the previous move
                # before starting the new one.
                last_move.interrupt(f"started another move before the previous finished{name}")

            self._last_move[dev] = next_move

            next_move.start()

        return next_move

    def take_step(self, dev, distance, speed, mode=0, max_acceleration=0):
        '''Request the specified device to move a relative distance (in um).

        Parameters
        ----------
        dev : int
            ID of device to move
        distance : array-like of float
            X,Y,Z,D relative distance to move in um (1-4 values).
            Negative for backward, zero for axis not to be moved.
            Missing axes default to 0.0 (no movement).
        speed : int or array-like of int
            If a single value: overall speed in um/sec, per-axis speeds
            are calculated for simultaneous linear movement (all axes finish together).
            If array-like: explicit X,Y,Z,D movement speeds in um/sec (1-4 values).
        mode : int
            Movement mode (0 for automatic selection)
        max_acceleration : int
            Maximum acceleration in um/s^2
        '''
        # Build distance array
        dist4 = np.array([0.0, 0.0, 0.0, 0.0])
        for i, d in enumerate(distance):
            if i < 4 and d is not None:
                dist4[i] = float(d)

        # Check if speed is a single value
        try:
            iter(speed)
            is_single = False
        except TypeError:
            is_single = True

        # Calculate speeds
        min_speed = 1
        if is_single:
            # Single speed value: calculate linear per-axis speeds
            total_dist = max(1.0, np.linalg.norm(dist4))
            speed4 = np.clip(speed * np.abs(dist4) / total_dist, min_speed, np.inf)
            # Axes with zero distance get zero speed (no movement)
            speed4[dist4 == 0] = 0
            speed4 = [int(s) for s in speed4]
        else:
            # Array of speeds: use explicit per-axis values
            speed4 = [0, 0, 0, 0]
            for i, s in enumerate(speed):
                if i < 4 and s is not None:
                    speed4[i] = int(s)

        self.call("um_take_step", c_int(dev),
            c_float(dist4[0]), c_float(dist4[1]), c_float(dist4[2]), c_float(dist4[3]),
            c_int(speed4[0]), c_int(speed4[1]), c_int(speed4[2]), c_int(speed4[3]),
            c_int(mode), c_int(max_acceleration))

    def is_busy(self, dev):
        """Return True if the specified device is currently moving.

        Note: this should not be used to determine whether a move has completed;
        use MoveRequest.finished or .finished_event as returned from goto_pos().
        """
        # idle/complete=0; moving>0; failed<0
        try:
            return self.call("um_get_drive_status", c_int(dev)) > 0
        except UMError as err:
            if err.errno in (LIBUM_NOT_OPEN, LIBUM_INVALID_DEV):
                raise
            else:
                return False

    def stop(self, dev, reason=None):
        """Stop the specified manipulator."""
        logger = self.get_logger(dev)
        with self.lock:
            self.call("um_stop", c_int(dev))
            logger.debug(f"stop device {dev} ({reason!r})")
            move = self._last_move.pop(dev, None)
            if move is not None:
                reason = '' if reason is None else f' ({reason})'
                move.interrupt(f"stop requested before move finished{reason}")

    def set_pressure(self, dev, channel, value):
        return self.call("umc_set_pressure_setting", dev, int(channel), c_float(value))

    def get_pressure(self, dev, channel):
        p = c_float()
        self.call("umc_get_pressure_setting", dev, int(channel), byref(p), retries=1)
        self._write_debug(f"pressure setting is {p.value}")
        return p.value

    def measure_pressure(self, dev, channel):
        p = c_float()
        self.call("umc_measure_pressure", dev, int(channel), byref(p), retries=1)
        self._write_debug(f"pressure measured at {p.value}")
        return p.value

    def set_valve(self, dev, channel, value):
        return self.call("umc_set_valve", dev, int(channel), int(value))

    def get_valve(self, dev, channel):
        return self.call("umc_get_valve", dev, int(channel))

    def set_custom_slow_speed(self, dev, enabled):
        feature_custom_slow_speed = 32
        return self.call("um_set_ext_feature", c_int(dev), c_int(feature_custom_slow_speed), c_int(enabled))

    def get_custom_slow_speed(self, dev):
        feature_custom_slow_speed = 32
        return self.call("um_get_ext_feature", c_int(dev), c_int(feature_custom_slow_speed))

    def get_um_param(self, dev, param):
        value = c_int()
        self.call("um_get_param", c_int(dev), c_int(param), *[byref(value)])
        self._write_debug(f"param {param} has value {value.value}")
        return value

    def set_um_param(self, dev, param, value):
        return self.call("um_set_param", c_int(dev), c_int(param), value)

    def run_um_cmd(self, dev_id, cmd, *args):
        argv = (c_int * len(args))()
        for i, x in enumerate(args):
            argv[i] = x
        self.call("um_cmd", c_int(dev_id), c_int(cmd), c_int(len(args)), byref(argv))

    def restart_device(self, dev_id):
        self.run_um_cmd(dev_id, 3)

    def set_device_group(self, dev_id, group):
        self.set_um_param(dev_id, 6, 55555 + group)

    def calibrate_zero_position(self, dev):
        self.call("um_init_zero", dev, X_AXIS | Y_AXIS | Z_AXIS | D_AXIS)

    def calibrate_load(self, dev):
        self.call("ump_calibrate_load", dev)

    def calibrate_pressure(self, dev, channel, delay):
        self.call("umc_pressure_calib", dev, channel, delay)

    def led_control(self, dev, off):
        self.call("ump_led_control", dev, off)

    def get_soft_start_state(self, dev):
        feature_soft_start = 33
        return self.call("um_get_ext_feature", c_int(dev), c_int(feature_soft_start))

    def set_soft_start_state(self, dev, enabled):
        feature_soft_start = 33
        return self.call("um_set_ext_feature", c_int(dev), c_int(feature_soft_start), c_int(enabled))

    def get_soft_start_value(self, dev):
        return self.get_um_param(dev, 15)

    def set_soft_start_value(self, dev, value):
        return self.set_um_param(dev, 15, value)

    def set_retry_threshold(self, threshold):
        """
        If we miss any axis by too much, try again.

        Parameters
        ----------
        threshold : float
            Maximum allowable error in µm.
        """
        self._retry_threshold = threshold

    def set_fail_threshold(self, threshold):
        """
        If we miss any axis by too much (after retrying), consider the move a failure.

        Parameters
        ----------
        threshold : float
            Maximum allowable error in µm.
        """
        self._fail_threshold = threshold

    def recv_all(self):
        """Receive all queued position/status update packets and update any pending moves."""
        self.call("um_receive", 0)
        self._update_moves()

    def _update_moves(self):
        with self.lock:
            for dev, move in list(self._last_move.items()):
                logger = self.get_logger(dev)
                try:
                    if move.is_in_progress():
                        continue
                    if move.has_more_calls_to_make():
                        move.make_next_call()
                    elif move.can_retry() and move.should_retry():
                        logger.debug(f'retry last move (attempt {move.attempts + 1}/{move.max_attempts})')
                        move.start()
                    else:
                        self._last_move.pop(dev)
                        if not move.reached_target():
                            pos = move._read_position()
                            logger.debug(
                                f'move finished but final position {pos!r} differs from target '
                                f'{move.target_pos!r} by more than {move.fail_threshold!r}'
                            )
                            diff = np.abs(pos - move.target_pos)
                            axes_different = np.where(diff > move.fail_threshold)[0]
                            axis_msg = ", ".join([f"axis {i}: {diff[i]:.1f}" for i in axes_different])

                            coord_block = _fmt_position_block([
                                ("final position", pos),
                                ("target position", move.target_pos),
                                ("diff", diff),
                                ("start position", move.start_pos),
                                ("commanded axes", move.commanded_dest),
                            ])
                            limit_hint = ""
                            if move.limits is not None:
                                limit_proximity_threshold = 50.0  # µm; coarser than fail_threshold to catch soft stops near a bound
                                at_limit = []
                                for ax in axes_different:
                                    if ax >= len(move.limits):
                                        continue
                                    low, high = move.limits[ax]
                                    tgt = move.target_pos[ax]
                                    if low is not None and abs(tgt - low) <= limit_proximity_threshold:
                                        at_limit.append(f"axis {ax} (target {tgt:.3g} = configured min {low} µm)")
                                    elif high is not None and abs(tgt - high) <= limit_proximity_threshold:
                                        at_limit.append(f"axis {ax} (target {tgt:.3g} = configured max {high} µm)")
                                if at_limit:
                                    limit_hint = (
                                        f"\nTarget for {', '.join(at_limit)} is at a configured limit."
                                        f" If the device stopped short, its physical limit may not match"
                                        f" the configured limit — try re-zeroing the device and"
                                        f" re-saving any stored positions (home, etc.)."
                                    )
                            move.interrupt(
                                f"move finished but did not reach target position\n"
                                f"{coord_block}\n"
                                f"exceeded threshold {float(move.fail_threshold[0]):g} um on {axis_msg}; "
                                f"attempted {move.attempts} times\n"
                                f"{move.describe_request()}"
                                f"{limit_hint}"
                            )
                        else:
                            logger.debug(f'move completed successfully')
                            move.finish()
                except Exception:
                    logger.exception(f"Error processing move on sensapex device {dev}")
                    sys.excepthook(*sys.exc_info())

    def track_device_ids(self, *dev_ids):
        for dev in dev_ids:
            self._dev_ids_seen.add(dev)
            if self._debug:
                version = self.get_firmware_version(dev)
                self._write_debug(f"device[{dev}] noticed. firmware version {version!r}")

    # def track_ip_addrs(self, addresses: Iterable[str]):
    #     self._responsive_hosts = self._responsive_hosts | set(addresses)
    #     self._write_debug(f"Noticed addresses in the device subnet: {addresses!r}")

    # def _log_ping_scan(self, addresses: Iterable[str]):
    #     missing = self._responsive_hosts - set(addresses)
    #     if len(missing) > 0:
    #         self._write_debug(f"Ping scan could net reach {missing!r}")

    def get_firmware_version(self, dev_id):
        """Return the firmware version installed on a device."""
        version = (c_int * 5)()
        self.call("um_read_version", c_int(dev_id), byref(version), c_int(5))
        return tuple(version)

    def ping_device(self, dev_id):
        """Ping a device.

        Returns after ping is received, or raises an exception on timeout.
        """
        self.call("um_ping", c_int(dev_id))


class SensapexDevice(object):
    """UM wrapper for accessing a single sensapex device.

    Example:

        dev = SensapexDevice(1)  # get handle to manipulator 1
        pos = dev.get_pos()
        pos[0] += 10000  # add 10 um to x axis
        dev.goto_pos(pos, speed=10)
    """

    def __init__(self, dev_id: int, callback=None, n_axes=None, max_acceleration=0, is_stage=None, limits=None):
        self.dev_id = dev_id
        self._is_stage = is_stage
        self.ump = UMP.get_ump()
        self._limits = limits if limits is not None else _default_device_limits(dev_id, n_axes)

        # Save max acceleration from config
        if max_acceleration is None:
            max_acceleration = 0
        self.set_max_acceleration(max_acceleration)

        # some devices will fail when asked how many axes they have; this
        # allows a manual override.
        if n_axes is not None:
            self.set_n_axes(n_axes)

        self.ump.poller.add_callback(dev_id, self._change_callback)
        self.callbacks = []

        if callback is not None:
            self.add_callback(callback)

    def set_limits(self, limits):
        """Set per-axis (min, max) µm limits, used to annotate missed-target errors."""
        self._limits = limits

    def set_n_axes(self, n_axes):
        self.ump.set_axis_count(self.dev_id, n_axes)

    def n_axes(self):
        return self.ump.axis_count(self.dev_id)

    def set_max_acceleration(self, max_acceleration):
        self.ump.set_max_acceleration(self.dev_id, max_acceleration)

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def get_pos(self, timeout=None):
        return self.ump.get_pos(self.dev_id, timeout=timeout)

    def goto_pos(self, pos, speed, simultaneous=True, linear=False, max_acceleration=0, name=None, max_attempts=None):
        if self._limits is not None:
            violations = []
            for i, val in enumerate(pos):
                if i >= len(self._limits) or val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                low, high = self._limits[i]
                if low is not None and val < low:
                    violations.append(f"axis {i}: {val:.3g} < min {low} µm")
                elif high is not None and val > high:
                    violations.append(f"axis {i}: {val:.3g} > max {high} µm")
            if violations:
                raise ValueError(f"Requested position is outside limits for device {self.dev_id}: {'; '.join(violations)}")
        return self.ump.goto_pos(
            self.dev_id, pos, speed, simultaneous=simultaneous, linear=linear, max_acceleration=max_acceleration, name=name, max_attempts=max_attempts, limits=self._limits
        )

    def take_step(self, distance, speed, mode=0, max_acceleration=0):
        return self.ump.take_step(self.dev_id, distance, speed, mode=mode, max_acceleration=max_acceleration)

    @property
    def is_stage(self):
        if self._is_stage is not None:
            return self._is_stage
        return self.dev_id >= 20 and self.ump.is_positionable(self.dev_id)

    def is_busy(self):
        return self.ump.is_busy(self.dev_id)

    def stop(self, reason=None):
        return self.ump.stop(self.dev_id, reason=reason)

    def _change_callback(self, dev_id, new_pos, old_pos):
        for cb in self.callbacks:
            cb(self, new_pos, old_pos)

    def set_pressure(self, channel, value):
        """
        Parameters
        ----------
        channel : int
            channel number
        value : float
            pressure in kPa
        """
        return self.ump.set_pressure(self.dev_id, int(channel), float(value))

    def get_pressure(self, channel):
        """
        Returns
        -------
        float
            expected pressure in kPa
        """
        return self.ump.get_pressure(self.dev_id, int(channel))

    def measure_pressure(self, channel):
        """
        Returns
        -------
        float
            actual pressure in kPa
        """
        return self.ump.measure_pressure(self.dev_id, int(channel))

    def set_valve(self, channel, value):
        return self.ump.set_valve(self.dev_id, int(channel), int(value))

    def get_valve(self, channel):
        return self.ump.get_valve(self.dev_id, int(channel))

    def set_lens_position(self, pos, lift=LIBUM_ARG_UNDEF, dip=LIBUM_ARG_UNDEF):
        return self.ump.call("ums_set_lens_position", c_int(self.dev_id), c_int(pos), c_float(lift), c_float(dip))

    def get_lens_position(self):
        return self.ump.call("ums_get_lens_position", c_int(self.dev_id), retries=3)

    def set_custom_slow_speed(self, enabled):
        return self.ump.set_custom_slow_speed(self.dev_id, enabled)

    def calibrate_zero_position(self):
        self.ump.calibrate_zero_position(self.dev_id)

    def calibrate_load(self):
        self.ump.calibrate_load(self.dev_id)

    def calibrate_pressure(self, channel, delay=0):
        self.ump.calibrate_pressure(self.dev_id, channel, delay)

    def set_led_enabled(self, on: bool):
        self.ump.led_control(self.dev_id, c_int(0 if on else 1))

    def get_soft_start_state(self):
        return self.ump.get_soft_start_state(self.dev_id)

    def set_soft_start_state(self, enabled):
        return self.ump.set_soft_start_state(self.dev_id, enabled)

    def get_soft_start_value(self):
        return self.ump.get_soft_start_value(self.dev_id).value

    def set_soft_start_value(self, value):
        return self.ump.set_soft_start_value(self.dev_id, value)


class PollThread(threading.Thread):
    """Thread to poll for all manipulator position changes.

    Running this thread ensures that calling get_pos will always return the most recent
    values available.

    An optional callback function is called periodically with a list of
    device IDs from which position updates have been received.
    """

    def __init__(self, ump, interval=0.03):
        self.ump = ump
        self.callbacks = {}
        self.interval = interval
        self.lock = threading.RLock()
        self.__stop = False
        threading.Thread.__init__(self, daemon=True)

    def start(self):
        self.__stop = False
        threading.Thread.start(self)

    def stop(self):
        self.__stop = True

    def add_callback(self, dev_id, callback):
        with self.lock:
            self.callbacks.setdefault(dev_id, []).append(callback)

    def remove_callback(self, dev_id, callback):
        with self.lock:
            self.callbacks[dev_id].remove(callback)

    def run(self):
        ump = self.ump
        last_pos = {}

        while True:
            try:
                if self.__stop:
                    break

                # read all updates waiting in queue
                ump.recv_all()

                # check for position changes and invoke callbacks
                with self.lock:
                    callbacks = self.callbacks.copy()

                for dev_id, dev_callbacks in callbacks.items():
                    if len(callbacks) == 0:
                        continue
                    if ump.is_positionable(dev_id):
                        new_pos = ump.get_pos(dev_id, timeout=0)
                        old_pos = last_pos.get(dev_id)
                        changed = new_pos != old_pos
                    else:
                        # TODO what do pressure devices need here?
                        changed = False
                        new_pos = None
                        old_pos = None

                    if changed:
                        for cb in dev_callbacks:
                            cb(dev_id, new_pos, old_pos)

                time.sleep(self.interval)

            except Exception:
                print("Error in sensapex poll thread:")
                sys.excepthook(*sys.exc_info())
                time.sleep(1)
