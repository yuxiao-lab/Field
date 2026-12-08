"""Field: paired spatial-transcriptomic dynamics, full decoder edition.

Heavy optional modules are imported only when their public API is requested.
"""
from importlib import import_module

__version__ = '0.1.0'
_API = {
    'FieldModel': ('.inference.bundle', 'FieldModel'),
    'SpatialTModel': ('.inference.bundle', 'FieldModel'),  # migration alias
    'create_model_file': ('.inference.bundle', 'create_model_file'),
    'PredictionConfig': ('.inference.predict', 'PredictionConfig'),
    'predict': ('.inference.predict', 'predict'),
    'calibrate_prediction': ('.inference.calibration', 'calibrate_prediction'),
}
__all__ = list(_API)


def __getattr__(name):
    if name not in _API:
        raise AttributeError(name)
    module, attr = _API[name]
    value = getattr(import_module(module, __name__), attr)
    globals()[name] = value
    return value
