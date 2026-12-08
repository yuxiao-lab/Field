"""Shared editable-text settings and exclusive figure publication."""
from numbers import Real
from pathlib import Path
import math
import os
import tempfile

EXPORT_RC = {'svg.fonttype': 'none', 'pdf.fonttype': 42,
             'text.usetex': False, 'text.parse_math': False}
_FORMATS = {'.svg', '.pdf', '.png', '.tif', '.tiff', '.jpg', '.jpeg', '.eps', '.ps'}


def output_path(value, dpi):
    """Validate an explicit figure filename and positive resolution before rendering."""
    path = Path(value)
    if isinstance(dpi, bool) or not isinstance(dpi, Real) or not math.isfinite(dpi) or dpi <= 0:
        raise ValueError('dpi must be finite and positive')
    if path.suffix.lower() not in _FORMATS:
        raise ValueError('output_path requires an explicit supported figure suffix')
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return path


def save_figure(fig, path, dpi, *, bbox_inches='tight'):
    """Render to a temporary sibling and publish without overwriting an existing file."""
    path = output_path(path, dpi)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.'+path.stem+'-', suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        fig.savefig(temporary, format=path.suffix[1:].lower(), dpi=dpi, bbox_inches=bbox_inches)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
