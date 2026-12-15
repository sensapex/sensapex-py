"""Custom build backend to download Sensapex SDK binaries during installation.
This extends setuptools.build_meta to add download hooks.

Wheels contain one platform's native library and are tagged for that platform. The target
defaults to the build host; cross-build with e.g. ``python -m build --wheel -C plat-name=win_amd64``
(see ``sensapex._build.PLATFORMS`` for valid names).
"""

import shutil
from pathlib import Path
from setuptools import build_meta as _orig

# Re-export all the standard hooks
__all__ = [
    "build_wheel",
    "build_sdist",
    "build_editable",
    "get_requires_for_build_wheel",
    "get_requires_for_build_sdist",
    "get_requires_for_build_editable",
    "prepare_metadata_for_build_wheel",
    "prepare_metadata_for_build_editable",
]

ROOT = Path(__file__).parent


def _download_binaries(plat=None):
    """Download SDK binaries for *plat* (default: host) into the package source directory."""
    from sensapex._build import install_bin

    source_dir = ROOT / "sensapex"
    print(f"Downloading Sensapex SDK binaries for {plat or 'host platform'} to {source_dir}")
    install_bin(source_dir, plat)


# Expose standard build backend functions
get_requires_for_build_wheel = _orig.get_requires_for_build_wheel
get_requires_for_build_sdist = _orig.get_requires_for_build_sdist
prepare_metadata_for_build_wheel = _orig.prepare_metadata_for_build_wheel


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Build a platform-tagged wheel containing that platform's SDK binaries."""
    from sensapex._build import host_platform_tag

    config_settings = dict(config_settings or {})
    plat = config_settings.pop("plat-name", None) or host_platform_tag()
    _download_binaries(plat)
    # build_py does not prune its staging dir, so binaries from an earlier build for another
    # platform would otherwise end up in this wheel.
    shutil.rmtree(ROOT / "build" / "lib", ignore_errors=True)
    if plat is not None:
        build_options = config_settings.get("--build-option", [])
        if isinstance(build_options, str):
            build_options = build_options.split()
        config_settings["--build-option"] = [*build_options, f"--plat-name={plat}"]
    return _orig.build_wheel(wheel_directory, config_settings, metadata_directory)


def build_sdist(sdist_directory, config_settings=None):
    """Build a source distribution."""
    return _orig.build_sdist(sdist_directory, config_settings)


# Handle editable installs
if hasattr(_orig, "get_requires_for_build_editable"):
    get_requires_for_build_editable = _orig.get_requires_for_build_editable
    prepare_metadata_for_build_editable = _orig.prepare_metadata_for_build_editable

    def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
        """Build an editable install and include downloaded binaries."""
        _download_binaries()
        return _orig.build_editable(wheel_directory, config_settings, metadata_directory)
