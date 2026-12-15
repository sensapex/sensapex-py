"""Utilities for downloading required Sensapex SDK binaries."""

from __future__ import annotations

import os
from io import BytesIO
import platform
from pathlib import Path
from typing import Iterable, List, NamedTuple, Optional
from urllib.parse import urlparse
from zipfile import ZipFile
import urllib.request


class PlatformBinaries(NamedTuple):
    umsdk_url: str
    umsdk_member: str
    lib_filename: str
    include_umpcli: bool


_UMSDK_BASE = "https://github.com/sensapex/umsdk/releases/download/v1.504/"

# Keyed by wheel platform tag. Each wheel carries exactly one platform's library, so it must be
# tagged for that platform; otherwise pip installs a wheel built on one OS onto another.
PLATFORMS = {
    "win_amd64": PlatformBinaries(
        _UMSDK_BASE + "umsdk_Windows_X64_gcc_v1.504.3_Release.zip", "bin/um.dll", "um.dll", True
    ),
    "macosx_11_0_arm64": PlatformBinaries(
        _UMSDK_BASE + "umsdk_macOS_ARM64_gcc_v1.504.3_Release.zip", "bin/shared/libum.dylib", "libum.dylib", False
    ),
    # libum.so needs at most GLIBC_2.15
    "manylinux2014_x86_64": PlatformBinaries(
        _UMSDK_BASE + "umsdk_Linux_X64_gcc_v1.504.3_Release.zip", "bin/shared/libum.so", "libum.so", False
    ),
}

UMSDK_ENV = "SENSAPEX_UMSDK_ARCHIVE"

UMPCLI_URL = "http://dist.sensapex.com/misc/umpcli/umpcli-0_957-beta.zip"
UMPCLI_MEMBERS = ["umpcli.exe"]
UMPCLI_ENV = "SENSAPEX_UMPCLI_ARCHIVE"

BINARY_FILENAMES = {p.lib_filename for p in PLATFORMS.values()} | set(UMPCLI_MEMBERS)

CACHE_DIR = Path(
    os.environ.get(
        "SENSAPEX_DRIVER_CACHE",
        Path.home() / ".cache" / "sensapex",
    )
)
REPO_ROOT = Path(__file__).resolve().parent.parent


def host_platform_tag() -> Optional[str]:
    """Return the PLATFORMS key matching the running interpreter, or None if unsupported."""
    system, machine = platform.system(), platform.machine()
    if system == "Windows" and machine.lower() in ("amd64", "x86_64"):
        return "win_amd64"
    if system == "Darwin" and machine == "arm64":
        return "macosx_11_0_arm64"
    if system == "Linux" and machine == "x86_64":
        return "manylinux2014_x86_64"
    return None


def install_bin(path: Path, plat: Optional[str] = None) -> None:
    """Install the libum library (and umpcli on Windows) for *plat* into *path*.

    *plat* is a PLATFORMS key and defaults to the host platform. Binaries for other platforms
    already in *path* are removed so they cannot leak into a wheel tagged for *plat*.
    """
    if plat is None:
        plat = host_platform_tag()
        if plat is None:
            print(f"Warning: Sensapex SDK is not available for {platform.system()} {platform.machine()}")
            return
    if plat not in PLATFORMS:
        raise ValueError(f"Unsupported platform {plat!r}; expected one of {sorted(PLATFORMS)}")
    binaries = PLATFORMS[plat]

    path.mkdir(parents=True, exist_ok=True)
    for name in BINARY_FILENAMES:
        if (path / name).exists():
            (path / name).unlink()

    lib_data = download_from_zip(binaries.umsdk_url, [binaries.umsdk_member], env_var=UMSDK_ENV)[0]
    (path / binaries.lib_filename).write_bytes(lib_data)

    if binaries.include_umpcli:
        umpcli_data = download_from_zip(UMPCLI_URL, UMPCLI_MEMBERS, env_var=UMPCLI_ENV)[0]
        (path / "umpcli.exe").write_bytes(umpcli_data)


def download_from_zip(url: str, files: List[str], env_var: str | None = None) -> List[bytes]:
    content_file = BytesIO(_get_archive_bytes(url, env_var))
    data = []
    with ZipFile(content_file, "r") as zip_file:
        for filename in files:
            with zip_file.open(filename) as req_file:
                data.append(req_file.read())
    return data


def _get_archive_bytes(url: str, env_var: str | None) -> bytes:
    filename = Path(urlparse(url).path).name
    for candidate in _archive_sources(filename, url, env_var):
        if isinstance(candidate, Path):
            if candidate.is_file():
                return candidate.read_bytes()
            raise FileNotFoundError(f"Configured archive {candidate} does not exist.")

        data = _download_url(candidate)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / filename).write_bytes(data)
        return data

    raise RuntimeError(f"Unable to fetch archive for {url}")


def _archive_sources(filename: str, url: str, env_var: str | None) -> Iterable[Path | str]:
    if env_var:
        explicit = os.environ.get(env_var)
        if explicit:
            yield Path(explicit).expanduser()

    repo_candidate = REPO_ROOT / filename
    if repo_candidate.exists():
        yield repo_candidate

    cache_candidate = CACHE_DIR / filename
    if cache_candidate.exists():
        yield cache_candidate

    yield url


def _download_url(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as req:
            return req.read()
    except Exception as exc:  # pragma: no cover - best effort error reporting
        raise RuntimeError(f"Unable to download {url}: {exc}") from exc
