"""Non-overwriting Field bundles with unchanged checkpoint bytes and verified extraction."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterator
import zipfile


_FORMAT = 'field.model.v2'
_ACCEPTED_FORMATS = {_FORMAT, 'spatialt.model.v2'}
_MEMBERS = {'flow': 'weights/flow.pt', 'decoder': 'weights/decoder.pt'}
_PUBLIC_OUTPUT = 'field_prediction.h5ad'


def _file_state(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def create_model_file(flow_checkpoint: str | Path, decoder_checkpoint: str | Path, output: str | Path) -> Path:
    """Stream both checkpoints into an exclusive temporary ZIP64 bundle, then publish once."""
    sources = {'flow': Path(flow_checkpoint).expanduser().resolve(),
               'decoder': Path(decoder_checkpoint).expanduser().resolve()}
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    destination = Path(output).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(format=_FORMAT, decoder_mode='full_no_affine', members={})
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.' + destination.name + '.',
                                     suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name, source in sources.items():
                before = _file_state(source.stat())
                digest = hashlib.sha256()
                with source.open('rb') as incoming, archive.open(_MEMBERS[name], 'w', force_zip64=True) as member:
                    if _file_state(os.fstat(incoming.fileno())) != before:
                        raise ValueError(f'{name} checkpoint changed while opening')
                    for block in iter(lambda: incoming.read(8 * 1024**2), b''):
                        member.write(block)
                        digest.update(block)
                    if _file_state(os.fstat(incoming.fileno())) != before or _file_state(source.stat()) != before:
                        raise ValueError(f'{name} checkpoint changed while bundling')
                manifest['members'][name] = dict(path=_MEMBERS[name], sha256=digest.hexdigest())
            archive.writestr('manifest.json', json.dumps(manifest, indent=2))
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


@dataclass(frozen=True)
class FieldModel:
    """A v2 bundle reference; extraction checks weight hashes before model loading."""
    path: Path
    manifest: dict

    @classmethod
    def load(cls, path: str | Path) -> 'FieldModel':
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if names.count('manifest.json') != 1:
                raise ValueError('Field bundle requires exactly one manifest')
            manifest = json.loads(archive.read('manifest.json'))
            if not isinstance(manifest, dict) or manifest.get('format') not in _ACCEPTED_FORMATS:
                raise ValueError('Unsupported Field model format. Legacy v1/D1 bundles are no longer supported; recreate a v2 bundle with create_model_file(flow_checkpoint, decoder_checkpoint, output).')
            if manifest.get('decoder_mode') != 'full_no_affine':
                raise ValueError('Expected full_no_affine decoder mode')
            members = manifest.get('members')
            if not isinstance(members, dict) or set(members) != set(_MEMBERS):
                raise ValueError('Incomplete Field model bundle')
            for name, expected_path in _MEMBERS.items():
                record = members[name]
                if not isinstance(record, dict) or record.get('path') != expected_path:
                    raise ValueError(f'Unexpected {name} member path')
                if names.count(expected_path) != 1:
                    raise ValueError(f'Expected exactly one {name} weight member')
                digest = record.get('sha256')
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                    raise ValueError(f'Invalid {name} checksum')
        return cls(source, manifest)

    @contextmanager
    def _extracted(self) -> Iterator[dict[str, Path]]:
        with tempfile.TemporaryDirectory(prefix='field_weights_') as folder:
            output, paths = Path(folder), {}
            with zipfile.ZipFile(self.path) as archive:
                for name in _MEMBERS:
                    record = self.manifest['members'][name]
                    path, digest = output / f'{name}.pt', hashlib.sha256()
                    with archive.open(record['path']) as source, path.open('wb') as sink:
                        for block in iter(lambda: source.read(8 * 1024**2), b''):
                            sink.write(block)
                            digest.update(block)
                    if digest.hexdigest() != record['sha256']:
                        raise ValueError(f'Field {name} checksum mismatch')
                    paths[name] = path
            yield paths

    @contextmanager
    def components(self, *, device: str = 'cpu'):
        """Yield frozen flow/decoder components while temporary checkpoint paths remain valid."""
        from ..models.loading import ModelComponents
        with self._extracted() as weights:
            yield ModelComponents.from_checkpoints(weights['flow'], weights['decoder'], device=device)


SpatialTModel = FieldModel
