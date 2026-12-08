"""Annotate tissues with frozen MOSTA resources without changing forecast data."""
from dataclasses import dataclass
from pathlib import Path
import copy as _copy
import json
import numbers

from ..common.io import sha256 as _sha256


def _network(input_dim, n_classes):
    import torch

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            for a, b in [(input_dim, 128), (128, 128), (128, 128), (128, 128)]:
                layers.extend([torch.nn.Linear(a, b), torch.nn.ReLU()])
            self.hidden = torch.nn.Sequential(*layers)
            self.output = torch.nn.Linear(128, n_classes)

        def forward(self, x):
            return self.output(self.hidden(x))

    return Classifier()


@dataclass
class AnnotationResult:
    """Store row-aligned tissue labels, probabilities and frozen-model provenance."""
    obs: object
    probabilities: object
    labels: tuple
    metadata: dict

    def apply(self, adata, *, prefix='annotation', copy=True, overwrite=False):
        """Apply validated row-aligned annotations while preserving expression, coordinates and existing results."""
        import anndata as ad
        import numpy as np
        import pandas as pd

        if not isinstance(adata, ad.AnnData):
            raise TypeError('apply requires an AnnData object')
        if adata.isbacked:
            raise ValueError('Load backed AnnData with .to_memory() before apply')
        if type(copy) is not bool or type(overwrite) is not bool:
            raise ValueError('copy and overwrite must be booleans')
        if not isinstance(prefix, str) or not prefix.strip() or '/' in prefix:
            raise ValueError('prefix must be a nonempty string without slashes')
        if (not isinstance(self.obs, pd.DataFrame) or not self.obs.index.is_unique
                or not self.obs.columns.is_unique or not len(self.obs.columns)
                or any(not isinstance(key, str) or not (key == 'annotation' or key.startswith('annotation_'))
                       for key in self.obs.columns)):
            raise ValueError('Annotation table must have unique rows and annotation-prefixed columns')
        if (not isinstance(self.labels, (tuple, list)) or len(self.labels) < 2
                or any(not isinstance(label, str) or not label.strip() for label in self.labels)
                or len(set(self.labels)) != len(self.labels) or 'Uncertain' in self.labels):
            raise ValueError('Invalid annotation label vocabulary')
        probabilities = np.asarray(self.probabilities)
        if (probabilities.shape != (adata.n_obs, len(self.labels)) or probabilities.dtype.kind not in 'fiu'
                or not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, rtol=1e-5, atol=1e-6)):
            raise ValueError('Annotation probabilities must be finite row-normalized values in label order')
        if not isinstance(self.metadata, dict):
            raise ValueError('Annotation metadata must be a dictionary')
        if 'labels' in self.metadata and tuple(self.metadata['labels']) != tuple(self.labels):
            raise ValueError('Annotation metadata label order differs from probabilities')
        if 'annotation' in self.obs and not np.array_equal(
                self.obs['annotation'].astype(str).to_numpy(), np.asarray(self.labels)[probabilities.argmax(axis=1)]):
            raise ValueError('Annotation labels disagree with the probability columns')
        if not adata.obs_names.equals(self.obs.index):
            raise ValueError('Cell IDs and row order must match the annotation result')
        if adata.is_view and not copy:
            raise ValueError('Use copy=True when applying annotations to an AnnData view')
        fields = {key: prefix + key[len('annotation'):] for key in self.obs.columns}
        probability_key = prefix + '_probabilities'
        old_meta = adata.uns.get('spatialt_annotation', {})
        if not isinstance(old_meta, dict):
            raise ValueError('uns[spatialt_annotation] must be a dictionary')
        collisions = [v for v in fields.values() if v in adata.obs]
        if probability_key in adata.obsm:
            collisions.append('obsm/' + probability_key)
        if prefix in old_meta:
            collisions.append('uns/spatialt_annotation/' + prefix)
        if collisions and not overwrite:
            raise ValueError('Existing annotation fields; choose a new prefix or overwrite=True: '
                             + ', '.join(collisions))
        staged_obs = adata.obs.copy()
        for src, dst in fields.items():
            staged_obs[dst] = self.obs[src].copy()
        staged_probabilities = probabilities.copy()
        meta = _copy.deepcopy(old_meta)
        meta[prefix] = _copy.deepcopy(self.metadata)
        result = adata.copy() if copy else adata
        result.obs = staged_obs
        result.obsm[probability_key] = staged_probabilities
        result.uns['spatialt_annotation'] = meta
        return result


class TissueClassifier:
    """Use frozen train16 expression or spatiotemporal tissue-classification resources."""

    @classmethod
    def load(cls, model_dir, *, arm='spatiotemporal', device='cpu'):
        """Load and validate portable or original frozen train16 classification resources."""
        import numpy as np
        import torch
        from ..models.loading import _state

        if arm not in ('spatiotemporal', 'expression'):
            raise ValueError('arm must be spatiotemporal or expression')
        root = Path(model_dir).expanduser().resolve()
        names = ['prepared/COMPLETE.json', 'prepared/transform.npz',
                 'prepared/union_genes.txt', 'prepared/normalization_anchor_genes.txt',
                 f'{arm}/classifier.pt', f'{arm}/TRAINING_COMPLETE.json']
        for name in names:
            if not (root/name).is_file():
                raise FileNotFoundError(root/name)
        hashes = {name: _sha256(root/name) for name in names}
        if (root/'bundle.json').is_file():
            bundle = json.loads((root/'bundle.json').read_text())
            if bundle.get('format') != 'spatialt_tissue_annotation_v1':
                raise ValueError('Unsupported annotation bundle format')
            for name in names:
                if bundle.get('sha256', {}).get(name) != hashes[name]:
                    raise ValueError(f'Annotation resource checksum mismatch: {name}')
        info = json.loads((root/'prepared/COMPLETE.json').read_text())
        trained = json.loads((root/arm/'TRAINING_COMPLETE.json').read_text())
        if not isinstance(info, dict) or not isinstance(trained, dict):
            raise ValueError('Annotation resource metadata must contain JSON objects')
        if info.get('feature_schema') != 'real_train_gene_union_v1':
            raise ValueError('Unsupported annotation feature schema')
        with np.load(root/'prepared/transform.npz', allow_pickle=False) as archive:
            tr = {key: archive[key] for key in archive.files}
        union = tuple((root/'prepared/union_genes.txt').read_text().splitlines())
        anchors = tuple((root/'prepared/normalization_anchor_genes.txt').read_text().splitlines())
        vocabulary = info.get('labels')
        if not isinstance(vocabulary, (list, tuple)):
            raise ValueError('Classifier labels must be an ordered vocabulary')
        labels = tuple(vocabulary)
        if (not union or len(set(union)) != len(union) or not all(gene.strip() for gene in union)
                or not anchors or not all(gene.strip() for gene in anchors) or len(set(anchors)) != len(anchors)
                or not set(anchors).issubset(union)):
            raise ValueError('Invalid union or normalization-anchor gene names')
        if (len(labels) < 2 or any(not isinstance(label, str) or not label.strip() for label in labels)
                or len(set(labels)) != len(labels) or 'Uncertain' in labels):
            raise ValueError('Invalid classifier label vocabulary')
        required = ['selected_genes','variable_index','mean','std','marker_positions',
                    'pca_mean','components','pc_std']
        if any(key not in tr for key in required):
            raise ValueError('Incomplete frozen annotation transform')
        selected = tr['selected_genes'].astype(str)
        ng = len(selected)
        vi = tr['variable_index']
        mi = tr['marker_positions']
        if (selected.ndim != 1 or len(set(selected)) != ng or ng == 0
                or vi.shape != (ng,) or not np.issubdtype(vi.dtype, np.integer)
                or (vi < 0).any() or (vi >= len(union)).any()
                or not np.array_equal(np.asarray(union)[vi], selected)):
            raise ValueError('Selected genes do not match the frozen union ordering')
        if (mi.ndim != 1 or not np.issubdtype(mi.dtype, np.integer)
                or (mi < 0).any() or (mi >= ng).any() or len(set(mi)) != len(mi)):
            raise ValueError('Invalid marker feature positions')
        for key in ('mean', 'std', 'pca_mean'):
            if tr[key].shape != (ng,):
                raise ValueError(f'Invalid {key} shape')
        comp = tr['components']
        if comp.ndim != 2 or comp.shape[1] != ng or tr['pc_std'].shape != (comp.shape[0],):
            raise ValueError('Invalid PCA transform shape')
        for key in ('mean','std','pca_mean','components','pc_std'):
            if tr[key].dtype.kind not in 'fiu' or not np.isfinite(tr[key]).all():
                raise ValueError(f'Annotation transform must contain finite real values: {key}')
        if (tr['std'] <= 0).any() or (tr['pc_std'] <= 0).any():
            raise ValueError('Annotation feature scales must be positive')
        expression_dim = comp.shape[0] + 2 * len(mi) + 1
        expected = dict(n_union_genes=len(union), n_normalization_anchors=len(anchors),
                        n_variable=ng, pca_dim=comp.shape[0], expression_dim=expression_dim,
                        spatiotemporal_dim=expression_dim+3)
        for key, value in expected.items():
            if info.get(key) != value:
                raise ValueError(f'Annotation metadata dimension mismatch: {key}')
        radius = float(info['coordinate_radius'])
        threshold = float(trained['acceptance_threshold'])
        if not np.isfinite(radius) or radius <= 0 or not np.isfinite(threshold) or threshold < 0:
            raise ValueError('Invalid coordinate radius or acceptance threshold')
        checkpoint = torch.load(root/arm/'classifier.pt', map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError('Classifier checkpoint must be a mapping')
        state = _state({'model_state_dict': checkpoint.get('state_dict')}, 'classifier')
        input_dim = expression_dim + (3 if arm == 'spatiotemporal' else 0)
        if (checkpoint.get('input_dim') != input_dim or checkpoint.get('n_classes') != len(labels)
                or tuple(checkpoint.get('labels', [])) != labels):
            raise ValueError('Classifier checkpoint disagrees with frozen feature metadata')
        net = _network(input_dim, len(labels))
        net.load_state_dict(state, strict=True)
        if any(not torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError('Nonfinite classifier weights')
        target_device = torch.device(device)
        net.to(target_device).eval().requires_grad_(False)
        model = cls()
        model.model_dir, model.arm, model.device = root, arm, str(target_device)
        model.labels, model.threshold = labels, threshold
        model.info, model.training = info, trained
        model._transform, model._selected, model._anchors = tr, selected, anchors
        model._network, model._hashes = net, hashes
        return model

    def _features(self, raw, lookup, expression_scale):
        """Frozen feature calculation; raw is only the current row batch."""
        import numpy as np
        from scipy import sparse

        tr = self._transform
        available = np.asarray([g in lookup for g in self._selected], dtype=bool)
        ai = np.asarray([lookup[g] for g in self._anchors], dtype=np.int64)
        gi = np.asarray([lookup[g] for g in self._selected if g in lookup], dtype=np.int64)
        is_sparse = sparse.issparse(raw)
        if raw.dtype.kind not in 'fiu':
            raise ValueError('Expression must contain real numeric values')
        linear = raw.astype(np.float32, copy=True)
        if is_sparse:
            linear = linear.tocsr()
            linear.sum_duplicates()
            linear.eliminate_zeros()
            values = linear.data
        else:
            linear = np.asarray(linear)
            values = linear
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Expression must contain finite, nonnegative values')
        if expression_scale == 'log1p':
            with np.errstate(over='ignore', invalid='ignore'):
                np.expm1(values, out=values)
            if not np.isfinite(values).all():
                raise ValueError('Expression overflows expm1; use expression_scale="counts" for raw counts')
        totals = np.asarray(linear[:, ai].sum(axis=1, dtype=np.float64)).ravel()
        if not np.isfinite(totals).all() or (totals <= 0).any():
            raise ValueError('Each cell must have a positive finite normalization-anchor total')
        normalized = np.zeros((raw.shape[0], len(self._selected)), dtype=np.float32)
        if is_sparse:
            measured = sparse.diags((1e4/totals).astype(np.float32)) @ linear[:, gi]
            measured = measured.tocsr()
            np.log1p(measured.data, out=measured.data)
            normalized[:, available] = measured.toarray()
        else:
            normalized[:, available] = np.log1p(linear[:, gi]*(1e4/totals[:, None])).astype(np.float32)
        z = np.clip((normalized-tr['mean'])/tr['std'], -10, 10)
        z[:, ~available] = 0
        pc = (z-tr['pca_mean']) @ tr['components'].T/tr['pc_std']
        mi = tr['marker_positions']
        features = np.column_stack([pc, z[:, mi],
            np.broadcast_to(available[mi].astype(np.float32), (len(z),len(mi))),
            np.full(len(z), available.mean())]).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite classifier features')
        return features

    def predict(self, data, *, age, expression_scale='log1p', layer=None,
                spatial_key='spatial', batch_size=512, coordinate_center=None):
        """Annotate one slice at its numeric embryonic age with explicit expression scale and coordinate context."""
        import anndata as ad
        import numpy as np
        import pandas as pd
        import torch

        if (isinstance(age, bool) or not isinstance(age, numbers.Real)
                or not np.isfinite(age) or age <= 0):
            raise ValueError('age must be a finite positive numeric embryonic day, e.g. 11.8')
        if (isinstance(batch_size, bool) or not isinstance(batch_size, numbers.Integral)
                or batch_size < 1):
            raise ValueError('batch_size must be a positive integer')
        if expression_scale not in ('log1p', 'counts'):
            raise ValueError('expression_scale must be log1p or counts')
        opened = isinstance(data, (str, Path))
        adata = ad.read_h5ad(Path(data).expanduser(), backed='r') if opened else data
        try:
            if not isinstance(adata, ad.AnnData):
                raise TypeError('data must be AnnData or an H5AD path')
            if not adata.n_obs or not adata.n_vars:
                raise ValueError('Cannot annotate an empty slice')
            if not adata.obs_names.is_unique or not adata.var_names.is_unique:
                raise ValueError('Cell and gene identifiers must be unique')
            if layer is not None and layer not in adata.layers:
                raise KeyError(f'Expression layer not found: {layer}')
            matrix = adata.X if layer is None else adata.layers[layer]
            if matrix is None:
                raise ValueError('Input expression matrix is missing')
            lookup = {str(g):i for i,g in enumerate(adata.var_names)}
            missing = [g for g in self._anchors if g not in lookup]
            if missing:
                raise ValueError(f'Missing {len(missing)} frozen normalization-anchor genes '
                                 f'(no silent zero filling): {missing[:12]}')
            xy, center = None, None
            if self.arm == 'spatiotemporal':
                if spatial_key not in adata.obsm:
                    raise KeyError(f'Spatial coordinates not found: obsm[{spatial_key!r}]')
                coords = np.asarray(adata.obsm[spatial_key])
                if coords.ndim != 2 or coords.shape[1] < 2:
                    raise ValueError('Spatial coordinates require at least two columns')
                if coords.dtype.kind not in 'fiu':
                    raise ValueError('Spatial coordinates must be real numeric values')
                if coordinate_center is not None and np.asarray(coordinate_center).dtype.kind not in 'fiu':
                    raise ValueError('coordinate_center must contain real numeric coordinates')
                xy = np.asarray(coords[:, :2], dtype=np.float32)
                if not np.isfinite(xy).all():
                    raise ValueError('Spatial coordinates must be finite')
                center = xy.mean(0) if coordinate_center is None else np.asarray(coordinate_center,dtype=np.float32)
                if center.shape != (2,) or not np.isfinite(center).all():
                    raise ValueError('coordinate_center must contain two finite coordinates')
            elif coordinate_center is not None:
                raise ValueError('coordinate_center applies only to the spatiotemporal arm')
            probabilities = np.empty((adata.n_obs, len(self.labels)), dtype=np.float32)
            with torch.inference_mode():
                for lo in range(0, adata.n_obs, batch_size):
                    hi = min(adata.n_obs, lo+batch_size)
                    features = self._features(matrix[lo:hi, :], lookup, expression_scale)
                    if xy is not None:
                        features = np.column_stack([features,
                            (xy[lo:hi]-center)/self.info['coordinate_radius'],
                            np.full(hi-lo,(float(age)-13)/3.5)]).astype(np.float32)
                    tensor = torch.as_tensor(features, device=self.device)
                    probabilities[lo:hi] = torch.softmax(self._network(tensor), 1).cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise ValueError('Nonfinite classifier probabilities')
            labels = np.asarray(self.labels)
            predicted = labels[probabilities.argmax(1)]
            confidence = probabilities.max(1)
            accepted = confidence >= self.threshold
            entropy = -(probabilities*np.log(np.maximum(probabilities,1e-12))).sum(1)/np.log(len(labels))
            obs = pd.DataFrame(index=adata.obs_names.copy())
            obs['annotation'] = pd.Categorical(predicted, categories=self.labels)
            obs['annotation_confidence'] = confidence
            obs['annotation_entropy'] = entropy
            obs['annotation_accepted'] = accepted
            obs['annotation_with_uncertainty'] = pd.Categorical(
                np.where(accepted,predicted,'Uncertain'), categories=list(self.labels)+['Uncertain'])
            selected_available = np.asarray([g in lookup for g in self._selected])
            metadata = dict(method='real-only train16 full-cell union classifier',
                feature_schema=self.info['feature_schema'], model_directory=str(self.model_dir),
                arm=self.arm, checkpoint_sha256=self._hashes[f'{self.arm}/classifier.pt'],
                resource_files=list(self._hashes), resource_sha256=list(self._hashes.values()),
                labels=list(self.labels), age=float(age),
                age_feature=(float(age)-13)/3.5, acceptance_threshold=self.threshold,
                checkpoint_epoch=int(self.training['checkpoint_epoch']),
                expression_scale=expression_scale, expression_layer='X' if layer is None else layer,
                n_input_genes=adata.n_vars, n_cells=adata.n_obs,
                n_measured_feature_genes=int(selected_available.sum()),
                n_feature_genes=len(self._selected), n_normalization_anchors=len(self._anchors),
                n_measured_markers=int(selected_available[self._transform['marker_positions']].sum()),
                missing_feature_genes=self._selected[~selected_available].tolist(),
                normalization='fixed anchor total 10000, log1p; frozen mean/PCA/marker features',
                no_input_filtering=True, independent_per_frame=True, not_experimental_ground_truth=True,
                source_labels_used=False, observed_target_used=False, affine_applied=False,
                training_age_range=[9.5,16.5], age_in_training_range=bool(9.5<=age<=16.5))
            if xy is not None:
                metadata.update(spatial_key=spatial_key, coordinate_center=center.tolist(),
                    coordinate_center_source='current_slice' if coordinate_center is None else 'explicit',
                    coordinate_radius=float(self.info['coordinate_radius']))
            return AnnotationResult(obs, probabilities, self.labels, metadata)
        finally:
            if opened:
                adata.file.close()


def annotate_tissues(data, *, model_dir, age, arm='spatiotemporal', device='cpu',
                     expression_scale='log1p', layer=None, spatial_key='spatial',
                     batch_size=512, coordinate_center=None):
    """Annotate one slice with frozen tissue-classification resources without modifying its input."""
    model = TissueClassifier.load(model_dir, arm=arm, device=device)
    return model.predict(data, age=age, expression_scale=expression_scale,
                         layer=layer, spatial_key=spatial_key, batch_size=batch_size,
                         coordinate_center=coordinate_center)
