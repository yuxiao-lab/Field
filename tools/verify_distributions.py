"""Check release archives without importing Field or loading external resources."""

from __future__ import annotations

import argparse
from email.parser import BytesParser
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_archive(path: Path) -> dict[str, bytes]:
    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            files = {}
            for member in archive.getmembers():
                require(member.isdir() or member.isfile(), f"Unexpected archive entry: {member.name}")
                if member.isfile():
                    handle = archive.extractfile(member)
                    require(handle is not None, f"Cannot read {member.name}")
                    files[member.name] = handle.read()
        roots = {PurePosixPath(name).parts[0] for name in files}
        require(len(roots) == 1, "An sdist must have one top-level directory")
        files = {str(PurePosixPath(name).relative_to(next(iter(roots)))): data for name, data in files.items()}
    else:
        raise ValueError(f"Expected .whl or .tar.gz: {path}")
    for name, data in files.items():
        require(not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts, f"Unsafe path: {name}")
        require(len(data) < 10 * 1024 * 1024, f"Unexpected large package member: {name}")
    return files


def verify(path: Path, source: Path) -> dict:
    files = read_archive(path)
    wheel = path.name.endswith(".whl")
    source_files = {
        item.relative_to(source / "src").as_posix(): item.read_bytes()
        for item in (source / "src" / "field").rglob("*")
        if item.is_file() and item.suffix in {".py", ".json"} and "__pycache__" not in item.parts
    }
    require(bool(source_files), "No package source files found")
    prefix = "" if wheel else "src/"
    for name, data in source_files.items():
        require(files.get(prefix + name) == data, f"Missing or changed source file: {name}")
    protocol = prefix + "field/evaluation/protocol.json"
    require(protocol in files, "The frozen evaluation protocol is missing")
    json.loads(files[protocol])
    project = re.search(r"(?ms)^\[project\]\s*$(.*?)(?=^\[|\Z)", (source / "pyproject.toml").read_text()).group(1)
    version = re.search(r'^version\s*=\s*"([^"]+)"', project, re.MULTILINE).group(1)
    if wheel:
        metadata_paths = [name for name in files if name.endswith(".dist-info/METADATA")]
        require(len(metadata_paths) == 1, "Expected one wheel metadata file")
        metadata_path = metadata_paths[0]
        metadata_dir = metadata_path.rsplit("/", 1)[0]
        allowed = set(source_files) | {name for name in files if name.startswith(metadata_dir + "/")}
        license_paths = [name for name in files if name.startswith(metadata_dir + "/") and name.endswith("/LICENSE")]
        require(any(files[name] == (source / "LICENSE").read_bytes() for name in license_paths), "BSD license missing or changed")
    else:
        metadata_path = "PKG-INFO"
        required = {"LICENSE", "README.md", "pyproject.toml", "MANIFEST.in"}
        required |= {item.relative_to(source).as_posix() for item in (source / "requirements").glob("*.txt")}
        for name in required:
            require(files.get(name) == (source / name).read_bytes(), f"Missing or changed sdist file: {name}")
        generated = {"PKG-INFO", "setup.cfg"} | {name for name in files if name.startswith("src/fields.egg-info/")}
        allowed = {"src/" + name for name in source_files} | required | generated
    require(not set(files) - allowed, f"Unexpected distribution members: {sorted(set(files) - allowed)}")
    metadata = BytesParser().parsebytes(files[metadata_path])
    require(metadata["Name"] == "fields", "Unexpected distribution name")
    require(metadata["Version"] == version, "Distribution version differs from pyproject.toml")
    require(bool(metadata.get_all("Requires-Dist")), "Runtime dependency metadata is missing")
    return {"archive": str(path), "status": "PASS", "version": version, "files": len(files), "bytes": path.stat().st_size, "package_files": len(source_files)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    for path in args.archives:
        print(json.dumps(verify(path, args.source_root.resolve()), sort_keys=True))


if __name__ == "__main__":
    main()
