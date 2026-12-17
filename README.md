# Sensapex SDK

[![Tests](https://github.com/sensapex/sensapex-py/actions/workflows/tests.yml/badge.svg)](https://github.com/sensapex/sensapex-py/actions/workflows/tests.yml)
[![PyPI version](https://img.shields.io/pypi/v/sensapex.svg)](https://pypi.org/project/sensapex/)

This python library wraps the C SDK provided by Sensapex's umsdk. It provides general access to the
functions present therein, as well as a device-based abstraction.

### Installation

`pip install sensapex`

Wheels bundle [the umsdk library](https://github.com/sensapex/umsdk/releases) for Windows x64,
Linux x86_64 and macOS arm64; installing from source downloads it for the host platform. Other
versions can be downloaded and/or compiled separately and configured with `UMP.set_library_path`.

To build release wheels, build one per platform: `python -m build --sdist`, then
`python -m build --wheel -C plat-name=<tag>` for each of `win_amd64`, `manylinux2014_x86_64` and
`macosx_11_0_arm64`.

### Usage

```python
from sensapex import UMP

ump = UMP.get_ump()
dev_ids = ump.list_devices()

stage = ump.get_device(20)
stage.calibrate_zero_position()

manipulator = ump.get_device(4)
manipulator.goto_pos((2500.0412, 6810.0003, 15830.1419), speed=200)

pressure = ump.get_device(30)
pressure.set_pressure(1, 2.3e-4)
```

Also included are some simple test scripts. The following will report on all devices present:

```bash
python -m sensapex.test
```

Or for a more involved test of your hardware as it moves around randomly,
install [pyqtgraph](https://pyqtgraph.org) in your environment and use e.g.:

```bash
python -m sensapex.accuracy_test <device_id>
```

Where `<device_id>` should be replaced with the numerical ID of your device, as shown by `python -m sensapex.test`.

To look for move problems over a long run, the endurance test sends bare `um_goto_position_ext` calls with
all of this library's retry and unstick logic bypassed, and reports every move that would have needed it
(missed target, stalled or slow axis, timeout, failed drive status, SDK call errors), with a JSON-lines log of every
move for later analysis. Each test case drives quickly (`--position-speed`) to a random start anywhere in the
device's travel range, then makes the test move to a random end; positioning and test moves are reported
separately. The manipulator travels its whole range, so clear anything that could collide, or fence off an
obstruction with per-axis limits (`--x-limits MIN MAX`, likewise `--y-limits`, `--z-limits`, `--d-limits`; µm).
An axis with limits must start inside them. It needs no extra dependencies:

```bash
python -m sensapex.endurance_test <device_id> --keep-going --speed-range 50 2000
python -m sensapex.endurance_test <device_id> --keep-going --z-limits 5000 15000
```

The end-of-run report gives, for each feature of a move (axis, direction, speed, distance, the direction, kind and
speed of the axis's previous move, whether that one had a problem, and where in the range it started and ended),
the problem rate, the stall rate and the median miss. It then lists hotspots: feature values where one
axis+direction's problems or stalls are at least 3× as common as in all its moves. To re-analyze an existing log
with the current report:

```bash
python -m sensapex.endurance_test --report sensapex-endurance-dev1-20261216-162228.jsonl
```

#### ACQ4 Integration

Sensapex stages (uMs), manipulators (uMp) and pressure controllers (uMc) are all well integrated into the [ACQ4](http://acq4.org) neurophysiology platform. To access these devices from ACQ4, simply install `sensapex` into your ACQ4 environment and add appropriate configuration. In `default.cfg` add:
```yaml
drivers:
    sensapex:
        group: 0  # [default] of Group 'A' or whatever numeric index corresponds to your hardware
        debug: False  # [default] or True to get debug logging as described below
        address: "169.254.255.255"  # [default] or whatever your hardware's broadcast address is
        driverPath: None  # [default] to using standard OS library searches or set to a custom location
```

And in `devices.cfg`, add any number of the following device configuration sections (named distinctly):
```yaml
Stage:
    driver: "Sensapex"
    nAxes: 3
    deviceId: 20
    # ...

ObjectiveChanger:
    driver: 'SensapexObjectiveChanger'
    deviceId: 20
    # ...

Manipulator1:
    driver: "Sensapex"
    isManipulator: True
    deviceId: 1
    # ...

Pressure1:
    Driver: "SensapexPressureControl"
    deviceId: 30
    pressureChannel: 1
```

#### Debug

You can turn on debugging to produce detailed logs and network packet captures. First,
install [Wireshark](https://www.wireshark.org/download.html) (or for linux, use your package manager
to get the `pcaputils` package). Make sure the user account you use has permission to run
the `dumpcap` program. Next, install the psutil python package:

```bash
pip install psutil
```

Once those are installed, you can turn on the debug logging for your SDK wrapper:

```python
from sensapex import UMP

UMP.set_debug_mode(True)
ump = UMP.get_ump()
```

This will create a directory, `sensapex-debug/` in the current working directory, populated with a
log file and a pcap file. Repeated initializations of the debug mode will create addition pcap files
and append to the log file. These can be sent to
[Sensapex](mailto:support@sensapex.com) along with any relevant details, such as:

* A description of errant behavior
* The color of each of the relevant device lights
* A picture of the touchscreen state
* Steps to reproduce and how consistently it occurs

### Authorship

Copyright (c) 2016-2025 Sensapex Oy

Thanks to the following for contributions:

* Luke Campagnola
* Ari Salmi
* Martin Chase
* Thomas Braun

### Changelog

#### 1.504.7
* Endurance test: per-axis limits (`--x-limits` ... `--d-limits`) to fence off obstructions, and all of the
  device's axes move by default
* Endurance test report: speed bins scaled to the run, stall rate and median miss for every feature, the
  axis's previous move as a feature, and hotspots where an axis's problems or stalls cluster
* Add `python -m sensapex.endurance_test --report LOG` to re-analyze an existing log
* Keep the bundled SDK at v1.504.3

#### 1.504.6
* Add `python -m sensapex.endurance_test`, a hardware endurance test that drives raw moves with all
  retry and unstick logic bypassed and reports every move that would have needed it
* Keep the bundled SDK at v1.504.3

#### 1.504.5
* Publish platform-tagged wheels: 1.504.3 and 1.504.4 shipped a single `py3-none-any` wheel built on
  Linux, so pip on Windows installed it without `um.dll`
* Keep native binaries out of the sdist

#### 1.504.4
* Fix `UMP.call()` retry argument handling
* Retry moves after stepping stalled axes
* Support configurable limits on manipulators and improve error reporting
* Keep the bundled SDK at v1.504.3

#### 1.504.3
* `fail_threshold` option distinct from `retry_threshold` for managing move retries and failures
* 4-axis support in accuracy test
* Add CI via GitHub Actions with badges in README
* Bugfixes for move tracking

#### 1.504.2
* Add interface function for um_take_step()
* Bugfix for non-simultaneous MoveRequest on manipulator

#### 1.504.1
* Update to latest SDK
* Use pyproject.toml for packaging
* Add reason-for-action options to improve error messages

#### 1.400.4
* Add init arg `handle_atexit` to disable automatic cleanup on exit.

#### 1.400.3
* Bump up minimum SDK version

#### 1.400.2
* Bugfix for non-simultaneous moves on stages
* SensapexDevice.is_stage is now available (and can be overridden with an init arg)

#### 1.400.1
* Handle new python behavior https://github.com/python/cpython/issues/78997 (thanks @jhuhtamaki!)

#### 1.400.0
* Update to latest driver
* Accuracy test for 4-axis devices (ignoring the 4th axis)

#### 1.022.8
* Include ACQ4 integration instructions in README

#### 1.022.7
* Packaging fix to include driver binary.
* find_library to find libum in default locations.

#### 1.022.6
* More accuracy_test improvements.
* Handle floating point movements.

#### 1.022.5
* The accuracy_test script now takes `--linear` to test linear movements.

#### 1.022.4
* Binary installer works in develop mode
* Errors no longer prevent other devices from moving
* Allow init args for UMP.get_device (to avoid n_axes race)

#### 1.022.3
* Bad MoveRequests should blow up on init, rather than during movement.

#### 1.022.2
* A bunch of fixes from Luke.

#### 1.022.1

* Debug mode: logs, hardware details and PCAP
* Bugfix in default library path for test scripts

#### 1.022.0

* Setup bdist_wheel that pre-downloads the SDK
* Bump SDK version to the latest

#### 1.021.2

* SDK version bump

#### 1.021.1

* Move-finish error capture
* Use new windows library name

#### 1.021.0

* Update to new version

#### 0.920.4

* Pressure devices don't need positioning callbacks

#### 0.920.3

* Expose more pressure functions.

#### 0.920.2

* Workaround for sdk bug in motion planning
