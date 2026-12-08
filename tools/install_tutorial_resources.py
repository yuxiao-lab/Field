#!/usr/bin/env python3
"""Install versioned tutorial resources from separately distributed local bundles."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath


def safe_relative(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or '..' in path.parts or '\\' in value:
        raise ValueError(f'Invalid resource path: {value!r}')
    return Path(*path.parts)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--bundle-root', type=Path, help='Directory containing the named resource bundles.')
    parser.add_argument('--profile', choices=('mouse', 'liver', 'human', 'all'), required=True)
    parser.add_argument('--check', action='store_true', help='Check installed file names and sizes without modifying files.')
    parser.add_argument('--verify', action='store_true', help='Also check SHA-256 when using --check.')
    parser.add_argument('--dry-run', action='store_true', help='Validate bundle availability and show the installation plan.')
    parser.add_argument('--link', action='store_true', help='Use relative symbolic links to the separate bundles instead of copying.')
    args = parser.parse_args()
    repo = args.repo.resolve()
    catalog = json.loads((repo / 'resources/catalog.json').read_text())
    if catalog.get('schema_version') != 1:
        raise ValueError('Unsupported resource catalog schema')
    selected = set(catalog['profiles'][args.profile])
    public_names = {name for name in selected
                    if catalog['bundles'][name].get('distribution') == 'user-supplied-public-data'}
    names = selected - public_names
    if args.profile in ('human', 'all'):
        print('Human modules generate their intermediates from public sections; review unmatched ICPC clusters before training.')
    public_files = [item for name in sorted(public_names)
                    for item in catalog['bundles'][name]['files']]
    for item in public_files:
        safe_relative(item['path'])
    entries = [(name, item) for name in sorted(names) for item in catalog['bundles'][name]['files']]
    links = [item for name in sorted(names) for item in catalog['bundles'][name].get('links', [])]
    for item in links:
        safe_relative(item['path'])
        safe_relative(item['target'])
    seen = {}
    for name, item in entries:
        rel = safe_relative(item['path'])
        previous = seen.setdefault(str(rel), item['sha256'])
        if previous != item['sha256']:
            raise ValueError(f'Conflicting resource versions: {rel}')
        if len(item['sha256']) != 64 or item['bytes'] < 0:
            raise ValueError(f'Invalid resource descriptor: {rel}')
    if args.check:
        problems = []
        for item in public_files:
            if not (repo / safe_relative(item['path'])).is_file():
                problems.append(f"Download public input separately: {item['path']}")
        for name, item in entries:
            target = repo / safe_relative(item['path'])
            if not target.is_file():
                problems.append(f'Missing: {item["path"]}')
            elif target.stat().st_size != item['bytes']:
                problems.append(f'Size mismatch: {item["path"]}')
            elif args.verify and digest(target) != item['sha256']:
                problems.append(f'Checksum mismatch: {item["path"]}')
        for item in links:
            link, target = repo / safe_relative(item['path']), repo / safe_relative(item['target'])
            if not link.is_dir() or link.resolve() != target.resolve():
                problems.append(f'Missing or incorrect shared-resource link: {item["path"]}')
        if problems:
            print('\n'.join(problems[:20]))
            if len(problems) > 20:
                print(f'... {len(problems) - 20} additional resource errors')
            return 1
        print(f'PASS: {len(entries)} resources for {args.profile}' + ('; SHA-256 verified' if args.verify else ''))
        return 0
    if args.bundle_root is None:
        parser.error('--bundle-root is required for installation; public download URLs are not yet assigned.')
    bundle_root = args.bundle_root.resolve()
    work = []
    for item in links:
        link, target = repo / safe_relative(item['path']), repo / safe_relative(item['target'])
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != target.resolve():
                raise FileExistsError(f'Different shared-resource path already exists; kept unchanged: {item["path"]}')
        if not link.parent.resolve().is_relative_to(repo):
            raise ValueError(f'Shared-resource link parent escapes repository: {item["path"]}')
    for name, item in entries:
        source = bundle_root / safe_relative(name) / safe_relative(item['path'])
        target = repo / safe_relative(item['path'])
        if not source.is_file() or source.stat().st_size != item['bytes']:
            raise FileNotFoundError(f'Missing or incomplete bundle file: {name}/{item["path"]}')
        # Refuse symlinked parent directories that could route writes outside this checkout.
        if not target.parent.resolve().is_relative_to(repo):
            raise ValueError(f'Target parent escapes repository: {item["path"]}')
        if target.exists() or target.is_symlink():
            if not target.is_file() or target.stat().st_size != item['bytes'] or digest(target) != item['sha256']:
                raise FileExistsError(f'Different resource already exists; kept unchanged: {item["path"]}')
            continue
        work.append((source, target, item))
    print(f'{args.profile}: {len(work)} files to install, {sum(x[2]["bytes"] for x in work) / 1024**3:.3f} GiB')
    if args.dry_run:
        return 0
    for index, (source, target, item) in enumerate(work, 1):
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.link:
            if digest(source) != item['sha256']:
                raise ValueError(f'Bundle checksum mismatch: {item["path"]}')
            target.symlink_to(os.path.relpath(source, target.parent))
        else:
            fd, temporary = tempfile.mkstemp(prefix='.field-resource-', dir=target.parent)
            os.close(fd)
            try:
                shutil.copy2(source, temporary)
                if digest(Path(temporary)) != item['sha256']:
                    raise ValueError(f'Bundle checksum mismatch: {item["path"]}')
                # A pre-existing file is never silently replaced.
                if target.exists() or target.is_symlink():
                    raise FileExistsError(f'Resource appeared during installation: {item["path"]}')
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        print(f'[{index}/{len(work)}] {item["path"]}', flush=True)
    for item in links:
        link, target = repo / safe_relative(item['path']), repo / safe_relative(item['target'])
        if not target.is_dir():
            raise FileNotFoundError(f'Shared-resource target is missing: {item["target"]}')
        if not link.is_symlink():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    print('Resource installation complete.')
    if public_files:
        print('Raw public data are not installed from bundles. Place your downloaded inputs at:')
        for item in public_files:
            print(item['path'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
