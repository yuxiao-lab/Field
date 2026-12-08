"""Resolve the mouse pretrained model's stage conditions and training-set spatial scale."""
import csv
import hashlib
import math
import json
from pathlib import Path



def prediction_stage_parameters(source_stage, target_stage, model_dir):
    """Map named mouse stages to the supplied pretrained model's prediction parameters."""
    model_dir = Path(model_dir).resolve()
    metadata = json.loads((model_dir / 'prediction_metadata.json').read_text())
    if metadata.get('schema_version') != 1:
        raise ValueError('Unsupported model prediction metadata schema')
    stages = metadata['stage_order']
    times = metadata['stage_time_map']
    if len(stages) < 2 or len(set(stages)) != len(stages) or set(times) != set(stages):
        raise ValueError('Invalid model stage mapping')
    ordered_times = [times[stage] for stage in stages]
    if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
           for t in ordered_times) or any(b <= a for a, b in zip(ordered_times, ordered_times[1:])):
        raise ValueError('Model stage times must be finite and strictly increasing')

    def stage_name(value):
        text = str(value).strip()
        if text in stages:
            return text
        try:
            number = float(text[1:] if text.startswith('E') else text)
        except ValueError as error:
            raise ValueError(f'Unsupported model stage: {value!r}') from error
        label = f'E{number:g}'
        if not math.isfinite(number) or label not in stages:
            raise ValueError(f'Unsupported model stage: {value!r}')
        return label

    source, target = stage_name(source_stage), stage_name(target_stage)
    if stages.index(target) <= stages.index(source):
        raise ValueError('Target stage must be later than the source stage')
    scales = metadata['spatial_scale']
    if scales.get('fit_split') != 'train' or scales.get('method') != 'exp_median_log_rms_ratio':
        raise ValueError('Prediction scales must come from a declared training-set fit')
    relative = Path(scales['lookup_file'])
    lookup = (model_dir / relative).resolve(strict=True)
    if relative.is_absolute() or '..' in relative.parts or not lookup.is_relative_to(model_dir):
        raise ValueError('Scale lookup must be stored in the model directory')
    content = lookup.read_bytes()
    if hashlib.sha256(content).hexdigest() != scales['lookup_sha256']:
        raise ValueError('Scale lookup checksum differs from model metadata')
    rows = list(csv.DictReader(content.decode('utf-8').splitlines(), delimiter='\t'))
    matches = [row for row in rows if stage_name(row['T1_stage']) == source
               and stage_name(row['T2_stage']) == target]
    if len(matches) != 1:
        raise ValueError(f'Expected one training-set scale for {source} → {target}; found {len(matches)}')
    row = matches[0]
    scale = float(row['lookup_scale_ratio'])
    pairs = row['train_pair_ids'].split(';')
    if (not math.isfinite(scale) or scale <= 0 or not all(pairs)
            or len(set(pairs)) != len(pairs) or len(pairs) != int(row['n_train_pairs'])):
        raise ValueError('Invalid training-set scale lookup record')
    if not math.isclose(math.log(scale), float(row['lookup_log_scale_ratio']), abs_tol=1e-12):
        raise ValueError('Scale lookup ratio and log ratio disagree')
    return dict(
        conditioning_t1=times[source], conditioning_t2=times[target],
        source_stage_id=stages.index(source),
        target_stage_id=stages.index(target), scale_ratio=scale,
        scale_provenance=(f'Train-only frozen lookup {lookup}; '
                          f'SHA256={hashlib.sha256(content).hexdigest()}; '
                          f'train_pair_ids={row["train_pair_ids"]}'),
    )
