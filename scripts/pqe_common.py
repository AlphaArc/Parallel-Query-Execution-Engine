"""Shared helpers for the PQE benchmark scripts."""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_engine(explicit=None):
    """Return the path of the pqe_engine binary.

    Checks, in order: an explicit path, then build/bin/ for single-config
    generators (Makefiles, Ninja) and build/bin/<Config>/ for multi-config
    generators (Visual Studio, Xcode), with and without the .exe suffix.
    Exits with a build hint if nothing is found.
    """
    if explicit:
        if os.path.isfile(explicit):
            return explicit
        sys.exit(f"Error: engine binary not found at {explicit}")

    bin_dir = os.path.join(BASE_DIR, "build", "bin")
    candidates = []
    for sub in ("", "Release", "RelWithDebInfo", "MinSizeRel", "Debug"):
        for name in ("pqe_engine.exe", "pqe_engine"):
            candidates.append(os.path.join(bin_dir, sub, name))
    for path in candidates:
        if os.path.isfile(path):
            return path

    sys.exit(
        "Error: pqe_engine not found under build/bin/.\n"
        "Build it first:  cmake -B build -DCMAKE_BUILD_TYPE=Release && "
        "cmake --build build --config Release\n"
        "or pass its location with --exe."
    )
