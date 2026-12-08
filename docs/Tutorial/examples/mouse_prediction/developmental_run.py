"""Generate mouse developmental snapshots with the existing Field inference functions."""
from dataclasses import asdict
from pathlib import Path
import gc
import json

import numpy as np
import pandas as pd
from .expression_normalization import (
    display_expression, observed_display_expression, normalization_provenance,
)


def mouse_time(age):
    """Map embryonic age to the mouse model's training time."""
    return ((np.asarray(age, dtype=float) - 9.5) / 7.) ** .6


def mouse_time_derivative(age):
    """Convert model-time velocity to velocity per embryonic day."""
    return .6 / 7. * ((float(age) - 9.5) / 7.) ** -.4


def capture_rollout(model, states, context, features, dt, source_stage, target_stage,
                    output_path, *, taus, batch_size=4096, device='cpu', steps=200):
    """Observe one unchanged Field rollout and save within-step snapshots."""
    import h5py
    import torch
    from field.inference.ode import rollout

    taus = np.asarray(taus, dtype=float)
    if (taus.ndim != 1 or not len(taus) or np.any(np.diff(taus) <= 0)
            or taus[0] <= 0 or taus[-1] != 1 or not np.isfinite(taus).all()):
        raise ValueError('taus must increase from above zero to exactly one')
    if dt <= 0:
        raise ValueError('This mouse tutorial uses forward development')
    path = Path(output_path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n, width = states.shape
    counter = dict(batch=0, call=0, frame=0)
    observed = {}
    with h5py.File(path, 'x') as target:
        target.create_dataset('tau', data=taus)
        datasets = {
            'state': target.create_dataset('state', (len(taus), n, width), dtype='f4',
                chunks=(1, min(512, n), width), compression='gzip'),
            'q': target.create_dataset('q', (len(taus), n, width-2), dtype='f4',
                chunks=(1, min(512, n), width-2), compression='gzip'),
            'logw': target.create_dataset('logw', (len(taus), n), dtype='f4', compression='gzip'),
        }

        def observe(module, args, kwargs, output):
            step, branch = divmod(counter['call'], 2)
            if step == 0 and branch == 0:
                counter['frame'] = 0
                observed['logw'] = torch.zeros(len(args[0]), dtype=torch.float32, device=args[0].device)
            if branch == 0:
                observed['base'] = args[0]
                observed['velocity'] = output
            else:
                base, velocity, logw = observed['base'], observed['velocity'], observed['logw']
                q = args[0][:, 2:]
                lo = counter['batch'] * batch_size
                hi = lo + len(base)
                while counter['frame'] < len(taus) and taus[counter['frame']] <= (step+1)/steps + 1e-12:
                    frame = counter['frame']
                    fraction = float(np.clip(taus[frame]*steps-step, 0, 1))
                    alpha = float(dt/steps*fraction)
                    # Out-of-place interpolation observes the Euler segment without changing it.
                    datasets['state'][frame, lo:hi] = base.add(torch.cat(
                        [velocity['ds_dt'], velocity['dq_dt']], 1), alpha=alpha).detach().cpu().numpy()
                    datasets['q'][frame, lo:hi] = q.add(output['dq_dt'].float(), alpha=alpha).detach().cpu().numpy()
                    datasets['logw'][frame, lo:hi] = logw.add(
                        velocity['dlogw_dt'].squeeze(1), alpha=alpha).detach().cpu().numpy()
                    counter['frame'] += 1
                logw.add_(velocity['dlogw_dt'].squeeze(1), alpha=dt/steps)
            counter['call'] += 1
            if counter['call'] == steps*2:
                if counter['frame'] != len(taus):
                    raise RuntimeError('A rollout batch did not produce all requested snapshots')
                counter['batch'] += 1
                counter['call'] = 0

        handle = model.register_forward_hook(observe, with_kwargs=True)
        try:
            result = rollout(model, states, context, features, dt, source_stage, target_stage,
                             batch_size, device, steps=steps, reverse=False)
        finally:
            handle.remove()
        checks = {}
        for key, actual in zip(('state', 'q', 'logw'), result):
            captured = datasets[key][-1]
            checks[key] = bool(np.array_equal(captured, actual))
            if not checks[key]:
                raise RuntimeError(f'Observer changed the endpoint {key}')
        target.attrs['endpoint_identical_to_rollout'] = json.dumps(checks)
        target.attrs['steps'] = steps
        target.attrs['method'] = 'Forward hook; within-step linear snapshots; unchanged Field Euler path'
    return path


def native_velocity(xy, velocity, *, tau, source_radius, scale_ratio, dt, age):
    """Differentiate the complete native-coordinate display transformation."""
    u = np.asarray(xy, dtype=float)
    u = u-u.mean(0)
    v = np.asarray(velocity, dtype=float)
    v = v-v.mean(0)
    r2 = np.square(u).sum(1).mean()
    if r2 <= 0:
        raise ValueError('Cannot restore a zero-radius spatial state')
    a = source_radius * scale_ratio**tau / np.sqrt(r2)
    shape = v-u*np.sum(u*v, 1).mean()/r2
    expansion = u*np.log(scale_ratio)/dt
    return ((shape+expansion)*a*mouse_time_derivative(age)).astype(np.float32)


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def _decode_frame(path, *, config, age, tau, source, state, q, logw,
                  center, radius, norm, decoder, genes, mean, std):
    """Write one growth-resampled full-expression frame using Field's decoder and CA."""
    import anndata as ad
    import h5py
    from scipy import sparse
    from field.common.sampling import population_sample, scale_shape
    from field.inference.decode import decode_batches
    from field.inference.calibration import calibrate_prediction

    parent, weights, ratio = population_sample(logw, config.pair_id, config.seed)
    xy = scale_shape(state[:, :2], parent, radius*config.scale_ratio**tau, center)
    obs = pd.DataFrame({'source_parent_index': parent,
                        'source_parent_cell': source.obs_names[parent],
                        'growth_weight': weights[parent].astype(np.float32),
                        'log_growth': logw[parent]},
                       index=[f'pred_{i:07d}' for i in range(len(parent))])
    frame = ad.AnnData(X=sparse.csr_matrix((len(parent), len(genes)), dtype=np.float32),
                      obs=obs, var=pd.DataFrame(index=genes))
    frame.obsm['spatial'] = xy
    frame.obsm['fm_gene_latent_standardized'] = q[parent]
    frame.obsm['nicheformer_predicted'] = (q[parent]*norm.q_std+norm.q_mean).astype(np.float32)
    if config.apply_ca:
        frame = calibrate_prediction(frame, alpha=.0625, require_no_exact_overlap=True)
    frame.uns['developmental_prediction'] = dict(age=float(age), tau=float(tau),
        target_T2_used=False, source_h5ad=str(config.source_h5ad), growth_ratio=ratio,
        conditioning_t1=config.conditioning_t1, conditioning_t2=config.conditioning_t2,
        snapshot_method='within-step interpolation on unchanged Field rollout')
    frame.write_h5ad(path, compression='gzip')
    with h5py.File(path, 'r+') as handle:
        del handle['X']
        x = handle.create_dataset('X', shape=frame.shape, dtype='f4',
            chunks=(min(len(parent), config.decoder_batch_size), min(len(genes),1024)),
            compression='gzip', compression_opts=4, shuffle=True)
        x.attrs['encoding-type'], x.attrs['encoding-version'] = 'array', '0.2.0'
        for start, stop, values in decode_batches(decoder, q, parent, norm.q_mean, norm.q_std,
                mean, std, batch_size=config.decoder_batch_size, device=config.device):
            x[start:stop] = values
    return parent


def _read_frame(path, age, role, annotation_key, count_layer, genes):
    """Read observed spatial labels and markers on the shared display scale."""
    import anndata as ad
    from scipy import sparse
    data = ad.read_h5ad(path, backed='r')
    try:
        if annotation_key not in data.obs:
            raise KeyError(f'Missing observed annotation: {annotation_key}')
        if count_layer not in data.layers:
            raise KeyError(f'Missing observed counts: {count_layer}')
        expression = observed_display_expression(data, genes)
        return dict(age=float(age), role=role, xy=np.asarray(data.obsm['spatial'])[:, :2],
                    labels=data.obs[annotation_key].to_numpy(dtype=str),
                    confidence=np.ones(data.n_obs, dtype=np.float32),
                    parent=np.arange(data.n_obs), expression=expression)
    finally:
        data.file.close()


def _parent_states(frame, n_source):
    """Summarize clone-majority labels and clone-centroid coordinates per source parent."""
    table = pd.DataFrame({'parent':frame['parent'], 'label':frame['labels'],
                          'x':frame['xy'][:,0], 'y':frame['xy'][:,1]})
    labels = np.full(n_source, '', dtype='U80')
    xy = np.full((n_source,2), np.nan, dtype=np.float32)
    majority = (table.groupby(['parent','label']).size().rename('n').reset_index()
                .sort_values(['parent','n','label'], ascending=[True,False,True])
                .drop_duplicates('parent'))
    labels[majority.parent.to_numpy()] = majority.label.to_numpy()
    centroids = table.groupby('parent')[['x','y']].mean()
    xy[centroids.index.to_numpy()] = centroids.to_numpy()
    return labels, xy


def _grid_arrows(xy, velocity, age, bounds, panel, spacing, min_cells=1):
    """Average current source-state velocities inside a display grid."""
    mask = ((xy[:,0]>=bounds[0])&(xy[:,0]<=bounds[1])&
            (xy[:,1]>=bounds[2])&(xy[:,1]<=bounds[3]))
    points, vectors = xy[mask], velocity[mask]
    bins = np.floor((points-np.asarray([bounds[0],bounds[2]]))/spacing).astype(int)
    rows=[]
    for index in np.unique(bins,axis=0):
        use = (bins==index).all(1)
        if use.sum()<min_cells:
            continue
        x,y=points[use].mean(0);vx,vy=vectors[use].mean(0)
        rows.append(dict(age=float(age),panel=panel,x=float(x),y=float(y),
            vx_per_day=float(vx),vy_per_day=float(vy),n_source_states=int(use.sum()),mode='fine_grid'))
    return rows


def transition_display_tables(nodes, edges):
    """Group display transitions into Dermomyotome, Muscle, Mesenchyme and Other."""
    order = ['Dermomyotome', 'Muscle', 'Mesenchyme', 'Other']
    nodes, edges = nodes.copy(), edges.copy()
    nodes['tissue'] = nodes['tissue'].where(nodes['tissue'].isin(order[:3]), 'Other')
    for column in ['type_from', 'type_to']:
        edges[column] = edges[column].where(edges[column].isin(order[:3]), 'Other')
    nodes = nodes.groupby(['origin', 'age', 'tissue'], as_index=False).agg(
        n=('n', 'sum'), cohort_n=('cohort_n', 'first'))
    edges = edges.groupby(['origin', 'age_from', 'age_to', 'type_from', 'type_to'],
                          as_index=False)['n'].sum()
    nodes['_order'] = nodes['tissue'].map({name: i for i, name in enumerate(order)})
    nodes = nodes.sort_values(['origin', 'age', '_order']).drop(columns='_order')
    return nodes, edges


def assemble_development(frames, velocity_states, *, genes, palette, source_age,
                         spatial_ages, transition_ages, origin_tissue='Dermomyotome'):
    """Build the six plotting contracts from this run's frames and shared parent identities."""
    source=next(f for f in frames if f['role']=='observed_source')
    origin=source['xy'].mean(0);n_source=len(source['labels'])
    predicted=[f for f in frames if f['role']=='predicted']
    def at(age):
        matches=[f for f in [source]+predicted if np.isclose(f['age'],age)]
        if len(matches)!=1:raise ValueError(f'Expected one generated frame at E{age:g}')
        return matches[0]
    counts=[];expression=[]
    all_labels=sorted(set(np.concatenate([f['labels'] for f in frames]))|{'Dermomyotome','Muscle'})
    if set(all_labels)-set(palette):raise ValueError('Annotation palette lacks current labels')
    for frame in frames:
        for label in all_labels:
            counts.append(dict(age=frame['age'],role=frame['role'],tissue=label,
                count=int((frame['labels']==label).sum()),n_total=len(frame['labels'])))
        scopes={'whole_section':np.ones(len(frame['labels']),dtype=bool)}
        if frame['role']=='observed_source':
            scopes['Dermomyotome_origin']=source['labels']==origin_tissue
        elif frame['role']=='predicted':
            scopes['Dermomyotome_origin']=source['labels'][frame['parent']]==origin_tissue
        for scope,mask in scopes.items():
            if not mask.any():raise ValueError(f'Empty expression cohort: {scope}, E{frame["age"]}')
            for j,gene in enumerate(genes):
                expression.append(dict(scope=scope,gene=gene,role=frame['role'],age=frame['age'],
                    mean_log1p_cp10k=float(frame['expression'][mask,j].mean(dtype=np.float64))))
    spatial=[at(a) for a in [source_age,*spatial_ages]]
    labels,xy=zip(*[_parent_states(f,n_source) for f in spatial])
    labels=np.stack(labels);xy=np.stack(xy)-origin
    common=np.isfinite(xy).all((0,2))
    cohort=np.flatnonzero(common&(source['labels']==origin_tissue))
    if not len(cohort):raise ValueError('No shared source parents remain in the chosen tissue')
    # Choose a compact source-defined region without selecting on endpoint labels.
    center=np.median(xy[0,cohort],axis=0)
    order=np.argsort(np.linalg.norm(xy[0,cohort]-center,axis=1),kind='stable')
    roi=cohort[order[:min(120,len(order))]]
    bounds=[]
    for points in xy[:,roi]:
        mid=(points.min(0)+points.max(0))/2
        half=max(float(np.ptp(points,axis=0).max())*.6,6.)
        bounds.append([mid[0]-half,mid[0]+half,mid[1]-half,mid[1]+half])
    trajectory=dict(ages=np.asarray([f['age'] for f in spatial]),xy_fixed=xy,
        labels=labels,roi_bounds=np.asarray(bounds),origin=origin,roi_ids=roi,
        zoom_line_ids=roi[np.linspace(0,len(roi)-1,min(12,len(roi))).astype(int)],common=common)
    transitions=[at(a) for a in transition_ages]
    label_states=np.stack([_parent_states(f,n_source)[0] for f in transitions])
    shared=(label_states!='').all(0)&(source['labels']==origin_tissue)
    if not shared.any():raise ValueError('No common source parents for state transitions')
    selected=label_states[:,shared]
    types=sorted(set(selected.ravel()));nodes=[];edges=[]
    for age,labs in zip(transition_ages,selected):
        for label in types:
            nodes.append(dict(origin=origin_tissue,age=float(age),tissue=label,
                n=int((labs==label).sum()),cohort_n=int(shared.sum())))
    for i,(a,b) in enumerate(zip(transition_ages[:-1],transition_ages[1:])):
        pairs=pd.DataFrame({'type_from':selected[i],'type_to':selected[i+1]})
        for (left,right),number in pairs.groupby(['type_from','type_to']).size().items():
            edges.append(dict(origin=origin_tissue,age_from=float(a),age_to=float(b),
                type_from=left,type_to=right,n=int(number)))
    all_xy=np.concatenate([f['xy']-origin for f in spatial]);lo=all_xy.min(0)-8;hi=all_xy.max(0)+8
    whole=[float(lo[0]),float(hi[0]),float(lo[1]),float(hi[1])]
    arrows=[];zoom={}
    for index,age in enumerate(spatial_ages[:2],1):
        saved=velocity_states[float(age)];points=saved['xy']-origin
        # Preserve the compact viewport style, deriving its position from this run.
        rb=np.asarray(bounds[index]);mid=(rb[[0,2]]+rb[[1,3]])/2
        mid=points[np.argmin(np.linalg.norm(points-mid,axis=1))]
        side=max(18.,min(float(rb[1]-rb[0]),24.))
        crop=[mid[0]-side/2,mid[0]+side/2,mid[1]-side/2,mid[1]+side/2]
        zoom[str(float(age))]=[float(x) for x in crop]
        for panel,area,spacing in [('whole',whole,12.),('zoom',crop,3.)]:
            rows=_grid_arrows(points,saved['velocity'],age,area,panel,spacing)
            if not rows:raise ValueError(f'No velocity vectors in {panel} E{age:g}')
            arrows.extend(rows)
    layout=dict(ages=[float(a) for a in spatial_ages[:2]],whole_bounds=whole,zoom_bounds=zoom,
        whole_scale=5,whole_width_inches=.005,zoom_scale=9.375,zoom_width_inches=.0114,
        zoom_point_area=22,padding=.07,display_scale=.5)
    nodes_full, edges_full = pd.DataFrame(nodes), pd.DataFrame(edges)
    display_nodes, display_edges = transition_display_tables(nodes_full, edges_full)
    return dict(frames=frames,trajectory=trajectory,counts=pd.DataFrame(counts),
        nodes=display_nodes,edges=display_edges,nodes_full=nodes_full,edges_full=edges_full,
        expression=pd.DataFrame(expression),velocity=pd.DataFrame(arrows),
        small_velocity=pd.DataFrame(arrows),small_velocity_layout=layout,
        palette=dict(palette),state_palette={**palette, 'Other': '#A8ADB2'})


def save_development(development, output_dir):
    """Save this run's plotting tables and arrays without embedding historical outputs."""
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,frame in enumerate(development['frames']):
        filename=f'frame_{i:02d}.npz'
        np.savez_compressed(root/filename,**{k:v for k,v in frame.items() if isinstance(v,np.ndarray)})
        records.append(dict(age=frame['age'],role=frame['role'],file=filename))
    _json(root/'frames.json',records)
    _json(root/'expression_normalization.json',normalization_provenance())
    np.savez_compressed(root/'trajectory.npz',**development['trajectory'])
    for key in ['counts','nodes','edges','nodes_full','edges_full','expression','velocity','small_velocity']:
        development[key].to_csv(root/(key+'.csv'),index=False)
    for key in ['palette','state_palette','small_velocity_layout']:
        _json(root/(key+'.json'),development[key])
    return root


def load_development(output_dir):
    """Read plotting contracts generated by this tutorial run."""
    root=Path(output_dir);frames=[]
    for row in json.loads((root/'frames.json').read_text()):
        with np.load(root/row['file'],allow_pickle=False) as z:
            frames.append(dict(age=row['age'],role=row['role'],**{k:z[k] for k in z.files}))
    with np.load(root/'trajectory.npz',allow_pickle=False) as z:
        trajectory={k:z[k] for k in z.files}
    result=dict(frames=frames,trajectory=trajectory)
    result.update({k:pd.read_csv(root/(k+'.csv')) for k in ['counts','nodes','edges','nodes_full','edges_full','expression','velocity','small_velocity']})
    result.update({k:json.loads((root/(k+'.json')).read_text()) for k in ['palette','state_palette','small_velocity_layout']})
    return result


def _verify_endpoint(config):
    """Require a completed endpoint generated from the same tutorial inputs and settings."""
    import anndata as ad
    from field.common.io import sha256

    path=Path(config.output_path)
    completion=path.with_suffix('.complete.json')
    if not path.is_file() or not completion.is_file():
        raise FileNotFoundError('Complete the tutorial endpoint prediction before downstream analysis')
    if json.loads(completion.read_text()).get('status')!='COMPLETE':
        raise ValueError('Endpoint prediction is incomplete')
    data=ad.read_h5ad(path,backed='r')
    try:
        provenance=data.uns.get('forecast_provenance',{})
        if bool(provenance.get('target_T2_used',True)):
            raise ValueError('Endpoint is not a source-only prediction')
        expected={k:v for k,v in asdict(config).items() if v is not None}
        recorded=provenance.get('configuration',{})
        if set(recorded)!=set(expected):
            raise ValueError('Endpoint configuration keys differ from this run')
        for key,value in expected.items():
            if isinstance(value,Path):value=str(value)
            if recorded[key]!=value:
                raise ValueError(f'Endpoint setting differs: {key}')
        for field,key in [('flow_checkpoint','flow_sha256'),('decoder_checkpoint','decoder_sha256'),
                          ('normalization','normalization_sha256'),('source_h5ad','source_h5ad_sha256'),
                          ('source_cache','source_cache_sha256')]:
            if provenance.get(key)!=sha256(getattr(config,field)):
                raise ValueError(f'Endpoint input content changed: {field}')
    finally:data.file.close()
    return dict(path=str(path),same_configuration=True,input_hashes_verified=True)


def generate_development(config, output_dir, *, annotation_model_dir, palette,
                         source_age=11.5, target_age=12.5, observed_target=None,
                         annotation_key='annotation', count_layer='count',
                         ages=None, genes=('Ttn','Neb','Nrk','Myh8','Acta1','Tnnt1')):
    """Generate continuous mouse predictions, frozen tissue annotations and plotting tables."""
    import anndata as ad
    import h5py
    import torch
    from field.inference.predict import PredictionConfig, _time_features, _decoder_panel, _validate_cache_provenance
    from field.models.loading import load_flow_checkpoint, load_decoder_checkpoint, validate_endpoint_finetuning_parent
    from field.common.schema import EncodedSlice, Normalization
    from field.common.features import slice_center_rms_spatial, knn_mean_context
    from field.common.sampling import scale_shape, population_sample
    from field.common.io import sha256
    from field.inference.annotation import TissueClassifier

    c=config if isinstance(config,PredictionConfig) else PredictionConfig.load(config)
    if c.reverse or c.geometry_policy!='whole_cloud' or c.source_frame is not None:
        raise ValueError('The mouse developmental tutorial requires forward whole-cloud prediction')
    root=Path(output_dir).resolve()
    if root.exists():raise FileExistsError(root)
    endpoint_provenance=_verify_endpoint(c)
    ages=np.round(np.arange(source_age+.1,target_age+.001,.1),8) if ages is None else np.asarray(ages,dtype=float)
    if (not len(ages) or (np.diff(ages)<=0).any() or ages[0]<=source_age or ages[-1]!=target_age):
        raise ValueError('ages must increase after source_age and end at target_age')
    if not np.allclose([mouse_time(source_age),mouse_time(target_age)],
                       [c.conditioning_t1,c.conditioning_t2],rtol=0,atol=1e-8):
        raise ValueError('Embryonic ages disagree with the mouse conditioning times')
    dt=c.conditioning_t2-c.conditioning_t1
    taus=(mouse_time(ages)-c.conditioning_t1)/dt;taus[-1]=1.
    spatial_ages=[round(source_age+.3,8),round(source_age+.6,8),target_age]
    transition_ages=[source_age,round(source_age+.2,8),round(source_age+.5,8),round(source_age+.8,8),target_age]
    if any(not np.isclose(ages,a).any() for a in spatial_ages+transition_ages[1:]):
        raise ValueError('The six plots require source+0.2,0.3,0.5,0.6,0.8 and target ages')
    source=EncodedSlice.load(c.source_cache)
    observed=ad.read_h5ad(c.source_h5ad,backed='r')
    try:
        if not np.array_equal(source.obs_names,observed.obs_names.astype(str)):
            raise ValueError('Encoded source cell order differs from source H5AD')
        if not np.array_equal(source.spatial,np.asarray(observed.obsm[c.spatial_key])[:,:2].astype(np.float32)):
            raise ValueError('Encoded coordinates differ from source H5AD')
        _validate_cache_provenance(observed,c)
        prep=observed.uns.get('independent_test_preparation',{})
        if any(bool(prep.get(k,False)) for k in ('other_section_used_for_selection','paired_ICPC_used','paired_label1_used')):
            raise ValueError('Developmental prediction requires an independently selected source')
    finally:
        observed.file.close()
    model,payload=load_flow_checkpoint(c.flow_checkpoint,device=c.device)
    if c.parent_flow_checkpoint:
        parent=torch.load(c.parent_flow_checkpoint,map_location='cpu',weights_only=False)
        validate_endpoint_finetuning_parent(payload,parent);del parent
    if payload.get('normalization_sha256') not in (None,sha256(c.normalization)):
        raise ValueError('Normalization differs from the frozen flow')
    features=_time_features(payload,c)
    norm=Normalization.load(c.normalization,latent_dim=int(payload['model_config']['gene_latent_dim']))
    q=norm.transform(source.embedding)
    center=source.spatial.mean(0,dtype=np.float64)
    radius=float(np.sqrt(np.square(source.spatial.astype(float)-center).sum(1).mean()))
    initial=np.c_[slice_center_rms_spatial(source.spatial),q].astype(np.float32)
    context=knn_mean_context(source.spatial,q,k=c.context_k)
    root.mkdir(parents=True)
    trajectory_path=capture_rollout(model,initial,context,features,dt,c.source_stage_id,c.target_stage_id,
        root/'source_trajectory.h5',taus=taus,batch_size=c.rollout_batch_size,device=c.device,steps=c.steps)
    velocity_states={}
    with h5py.File(trajectory_path,'r+') as trajectory:
        trajectory.create_dataset('age',data=ages)
        for i,(age,tau) in enumerate(zip(ages,taus)):
            if not any(np.isclose(age,a) for a in spatial_ages[:2]):continue
            state=trajectory['state'][i];vel=[]
            with torch.inference_mode():
                for start in range(0,len(state),c.rollout_batch_size):
                    stop=min(start+c.rollout_batch_size,len(state));n=stop-start
                    out=model(torch.as_tensor(state[start:stop],device=c.device),
                        torch.full((n,1),float(tau),device=c.device),
                        torch.as_tensor(features,device=c.device)[None].expand(n,-1),
                        source_cluster_mean=torch.as_tensor(context[start:stop],device=c.device),
                        t1_stage_id=torch.full((n,),c.source_stage_id,dtype=torch.long,device=c.device),
                        t2_stage_id=torch.full((n,),c.target_stage_id,dtype=torch.long,device=c.device))
                    vel.append(out['ds_dt'].float().cpu().numpy())
            xy=scale_shape(state[:,:2],np.arange(len(state)),radius*c.scale_ratio**tau,center)
            v=native_velocity(state[:,:2],np.concatenate(vel),tau=tau,source_radius=radius,
                scale_ratio=c.scale_ratio,dt=dt,age=age)
            velocity_states[float(age)]=dict(xy=xy,velocity=v)
            np.savez_compressed(root/f'velocity_E{age:.1f}.npz',xy=xy,velocity=v)
        endpoint_checks=json.loads(trajectory.attrs['endpoint_identical_to_rollout'])
    del model,payload,initial,context,q;gc.collect()
    if torch.device(c.device).type=='cuda':torch.cuda.empty_cache()
    decoder,dp=load_decoder_checkpoint(c.decoder_checkpoint,device=c.device)
    genes_full,mean,std=_decoder_panel(dp,c)
    if any(g not in genes_full for g in genes):raise KeyError('Trajectory genes absent from decoder')
    classifier=TissueClassifier.load(annotation_model_dir,arm='spatiotemporal',device='cpu')
    frames=[_read_frame(c.source_h5ad,source_age,'observed_source',annotation_key,count_layer,genes)]
    prediction_dir=root/'predictions';prediction_dir.mkdir()
    with h5py.File(trajectory_path,'r') as trajectory:
        for i,(age,tau) in enumerate(zip(ages,taus)):
            state,q,logw=trajectory['state'][i],trajectory['q'][i],trajectory['logw'][i]
            prediction_path=prediction_dir/f'E{age:.1f}.h5ad'
            parent=_decode_frame(prediction_path,config=c,age=age,tau=tau,source=source,
                state=state,q=q,logw=logw,center=center,radius=radius,norm=norm,
                decoder=decoder,genes=genes_full,mean=mean,std=std)
            data=ad.read_h5ad(prediction_path,backed='r')
            try:
                annotated=classifier.predict(data,age=float(age),expression_scale='log1p')
                annotated.obs.to_csv(prediction_path.with_suffix('.annotations.csv'))
                _json(prediction_path.with_suffix('.annotation_provenance.json'),annotated.metadata)
                frames.append(dict(age=float(age),role='predicted',xy=np.asarray(data.obsm['spatial']),
                    labels=annotated.obs['annotation'].to_numpy(dtype=str),
                    confidence=annotated.obs['annotation_confidence'].to_numpy(),parent=parent,
                    expression=display_expression(data,list(genes))))
                if age==target_age and Path(c.output_path).exists():
                    endpoint=ad.read_h5ad(c.output_path,backed='r')
                    try:
                        checks={'parent':np.array_equal(parent,endpoint.obs['source_parent_index'].to_numpy()),
                            'q':np.array_equal(q[parent],np.asarray(endpoint.obsm['fm_gene_latent_standardized'])),
                            'logw':np.array_equal(logw[parent],endpoint.obs['log_growth'].to_numpy()),
                            'spatial':np.array_equal(data.obsm['spatial'],endpoint.obsm['spatial'])}
                        _json(root/'endpoint_comparison.json',checks)
                        if not all(checks.values()):raise ValueError('Continuous endpoint differs from the tutorial prediction')
                    finally:endpoint.file.close()
            finally:data.file.close()
            print(f'E{age:.1f}: {len(parent):,} predicted cells; expression and predicted tissue annotations saved',flush=True)
    del decoder,dp;gc.collect()
    if observed_target is not None:
        frames.append(_read_frame(observed_target,target_age,'observed_target',annotation_key,count_layer,genes))
    development=assemble_development(frames,velocity_states,genes=list(genes),palette=palette,
        source_age=source_age,spatial_ages=spatial_ages,transition_ages=transition_ages)
    save_development(development,root/'plot_data')
    _json(root/'COMPLETE.json',dict(status='COMPLETE',source_h5ad=c.source_h5ad,
        flow_sha256=sha256(c.flow_checkpoint),decoder_sha256=sha256(c.decoder_checkpoint),
        ages=ages.tolist(),snapshot_endpoint_checks=endpoint_checks,endpoint_provenance=endpoint_provenance,
        target_used_for_inference=False,
        source_parent_states='clone-majority annotation; clone-centroid coordinates',
        output_frame_count=len(ages),parameters=asdict(c)))
    return development


def plot_tissue_dynamics(development, output_path, *, tissues=('Dermomyotome','Muscle')):
    """Draw tissue-specific spatial panels from this run's annotated populations."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from field.visualization._common import EXPORT_RC, output_path as validate_output, save_figure

    path=validate_output(output_path,200)
    frames=development['frames'];source=next(f for f in frames if f['role']=='observed_source')
    pred=[f for f in frames if f['role']=='predicted']
    display_ages=[source['age']+.2,source['age']+.5,source['age']+.8,pred[-1]['age']]
    chosen=[source]+[next(f for f in pred if np.isclose(f['age'],age)) for age in display_ages]
    chosen += [f for f in frames if f['role']=='observed_target']
    display_xy = [f['xy'] - f['xy'].mean(0) for f in chosen]
    points = np.concatenate(display_xy)
    low,high=points.min(0)-5,points.max(0)+5
    with plt.rc_context(EXPORT_RC):
        fig,axes=plt.subplots(len(tissues),len(chosen),figsize=(2*len(chosen),3*len(tissues)),squeeze=False)
        for row,tissue in enumerate(tissues):
            for col,frame in enumerate(chosen):
                ax=axes[row,col];xy=display_xy[col];mask=frame['labels']==tissue
                ax.set_facecolor('#050709')
                ax.scatter(*xy.T,s=.25,c='#20272b',lw=0,rasterized=True)
                ax.scatter(*xy[mask].T,s=.8,c=[to_rgba(development['palette'][tissue])],lw=0,rasterized=True)
                ax.set(xlim=(low[0],high[0]),ylim=(high[1],low[1]),aspect='equal',xticks=[],yticks=[])
                for spine in ax.spines.values():spine.set_visible(False)
                if row==0:ax.set_title(('Predicted' if frame['role']=='predicted' else 'Observed')+f'\nE{frame["age"]:.1f}')
                if col==0:ax.set_ylabel(tissue)
        fig.tight_layout()
        try:return save_figure(fig,path,200)
        finally:plt.close(fig)
