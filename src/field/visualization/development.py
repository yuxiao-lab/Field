"""Developmental plots using the established figure layouts and stored summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
from ._common import EXPORT_RC, output_path as validate_output, save_figure

_STYLE = dict(EXPORT_RC, **{'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 7, 'font.weight': 'normal', 'axes.linewidth': .5, 'axes.spines.right': True, 'axes.spines.top': True, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'text.color': 'black', 'savefig.facecolor': 'white'})


def _presentation(fig, show_notes, show_panel_labels):
    """Hide optional explanatory notes and panel letters without changing plotted data."""
    if not isinstance(show_notes, bool) or not isinstance(show_panel_labels, bool):
        raise TypeError('show_notes and show_panel_labels must be booleans')
    notes = (
        'Observed: source and independent', 'Dashed: source-to-prediction',
        'Ribbon widths show', 'Annotation-state changes are not',
        'Three principal types per', '2D space + time, not anatomical',
        'Yellow boxes and dashed guides', 'Counts: Dermomyotome / Muscle.',
        'The same native coordinate scale', 'Planes are offset by',
        'The region was selected by', 'These model annotation-state',
        'White arrows: instantaneous', 'Shared native coordinate',
        'Observed panels show', 'Observed E12.5 is centred',
        'Prediction opacity follows', 'Native-scale velocity includes',
    )
    for text in list(fig.texts):
        value = text.get_text()
        if not show_notes and (text.get_gid() == 'field_caption' or value.startswith(notes)):
            text.remove()
        elif not show_panel_labels:
            if value in tuple('abcdefghijklmnopqrstuvwxyz'):
                text.remove()
            elif len(value)>3 and value[0] in 'abcdefghijklmnopqrstuvwxyz' and value[1:3]=='  ':
                text.set_text(value[3:])


def _read_table(value, columns, keys):
    """Read finite numeric summaries and reject ambiguous duplicate records."""
    data = pd.read_csv(value) if isinstance(value, (str, Path)) else value.copy()
    missing = set(columns) - set(data.columns)
    if missing or data.empty or data.duplicated(keys).any():
        raise ValueError(f'Empty, duplicated or incomplete plotting table: {sorted(missing)}')
    for column in ['age', 'age_from', 'age_to', 'count', 'n', 'n_total', 'cohort_n', 'mean_log1p_cp10k']:
        if column in data:
            values = data[column].to_numpy()
            if values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
                raise ValueError(f'{column} must contain finite real values')
            if column in ['count', 'n', 'n_total', 'cohort_n'] and ((values < 0).any() or (values != np.floor(values)).any()):
                raise ValueError(f'{column} must contain nonnegative integer counts')
    return data


def _palette(palette, labels):
    """Validate a complete annotation palette without changing its colours."""
    from matplotlib.colors import to_rgba
    result = dict(palette)
    missing = set(labels) - set(result)
    if missing:
        raise ValueError(f'Missing palette entries: {sorted(missing)}')
    for label in labels: to_rgba(result[label])
    return result


def plot_cell_number_trajectories(data, output_path, *, palette, groups=None, show_notes=True, show_panel_labels=True, dpi=200):
    """Plot observed and predicted tissue counts using the original three-group layout."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    path = validate_output(output_path, dpi)
    DATA = _read_table(data, ['age','role','tissue','count'], ['age','role','tissue'])
    GROUPS = groups or [['Dermomyotome','Muscle'], ['Surface ectoderm','Epidermis'], ['Sclerotome','Cartilage primordium','Liver']]
    if not 1 <= len(GROUPS) <= 3 or any(not group for group in GROUPS):
        raise ValueError('Provide one to three nonempty tissue groups')
    PAL = _palette(palette, sum(GROUPS, []))
    for tissue in sum(GROUPS, []):
        sub = DATA[DATA.tissue == tissue]
        if len(sub[sub.role == 'observed_source']) != 1 or sub[sub.role == 'predicted'].empty:
            raise ValueError(f'Missing source or predictions for {tissue}')

    with mpl.rc_context(_STYLE):
        fig=plt.figure(figsize=(100/25.4,(78 if len(GROUPS)==1 else 170)/25.4))
        fig.text(.035,.971,'e',fontsize=11,fontweight='bold',va='center')
        fig.text(.52,.971,'Cell-number trajectories',fontsize=8,ha='center',va='center',bbox=dict(facecolor='#E5E5E5',edgecolor='none',pad=2.5))
        start_age, end_age = DATA.age.min(), DATA.age.max()
        span = end_age - start_age
        XMIN,XMAX = start_age-.055*span, end_age+.055*span
        XTICKS=np.linspace(start_age,end_age,5)
        XTICKTEXT=[f'{age:.1f}' if float(age).is_integer() else f'{age:g}' for age in XTICKS]
        checks=[]
        for k,group in enumerate(GROUPS):
         y=.29 if len(GROUPS)==1 else .716-k*.297
         ax=fig.add_axes([.135,y,.51,.53 if len(GROUPS)==1 else .215])
         ymax=float(DATA[DATA.tissue.isin(group)]['count'].max())
         for tissue in group:
          sub=DATA[DATA.tissue==tissue]
          pred=sub[sub.role=='predicted'].sort_values('age')
          obs=sub[sub.role!='predicted'].sort_values('age')
          start=obs[obs.role=='observed_source'].iloc[0]
          first=pred.iloc[0]
          ax.plot([start.age,first.age],[start['count'],first['count']],lw=1.05,color=PAL[tissue],ls=(0,(2.5,1.5)),zorder=2)
          line,=ax.plot(pred.age,pred['count'],lw=1.25,color=PAL[tissue],solid_capstyle='round',zorder=2)
          ax.scatter(obs.age,obs['count'],s=18,color=PAL[tissue],edgecolors='white',linewidths=.3,zorder=4,clip_on=False)
          assert np.array_equal(line.get_ydata(),pred['count'].to_numpy())
         ax.set(xlim=(XMIN,XMAX),ylim=(-.045*ymax,1.10*ymax),ylabel='Cells')
         ticks=MaxNLocator(nbins=3,min_n_ticks=3).tick_values(0,ymax*1.10)
         ax.set_yticks([t for t in ticks if 0<=t<=1.10*ymax])
         ax.set_xticks(XTICKS);ax.set_xticklabels([])
         ax.tick_params(axis='both',labelsize=6,length=2.5,width=.5,pad=2)
         ax.set_ylabel('Cells',fontsize=7,labelpad=3)
         ax.grid(False)
         for sp in ax.spines.values():sp.set_color('#43484C');sp.set_linewidth(.5)
         handles=[]
         for tissue in group:
          handles.append(Line2D([],[],marker='o',markersize=3.8,ls='none',color=PAL[tissue],label='Observed\n'+tissue))
         for tissue in group:
          handles.append(Line2D([],[],lw=1.25,color=PAL[tissue],label='Generated\n'+tissue))
         leg=ax.legend(handles=handles,loc='center left',bbox_to_anchor=(1.045,.5),frameon=False,fontsize=5.6,handlelength=.9,handletextpad=.5,labelspacing=.55,borderaxespad=0)
         band=fig.add_axes([.135,.217 if len(GROUPS)==1 else y-.037,.51,.047 if len(GROUPS)==1 else .026],sharex=ax)
         band.add_patch(Rectangle((start_age,0),span,1,facecolor='#F3B7B1',edgecolor='none'))
         for age,txt in zip(XTICKS,XTICKTEXT):
          box=dict(facecolor='white',edgecolor='#009FD2',linewidth=.7,pad=1.5) if age in (start_age,end_age) else None
          band.text(age,.5,txt,ha='center',va='center',fontsize=5.6,bbox=box)
         band.set(xlim=(XMIN,XMAX),ylim=(0,1));band.axis('off')
         checks.append(dict(group=group,zero_observations_retained=True,prediction_line_exact=True))
        fig.text(.39,.147 if len(GROUPS)==1 else .052,'Embryonic stage (E)',ha='center',fontsize=7)
        fig.text(.055,.026,'Observed: source and independent target slices.',fontsize=5.6,color='#59646D')
        fig.text(.055,.012,'Dashed: source-to-prediction guide; solid: generated.',fontsize=5.6,color='#59646D')

        _presentation(fig, show_notes, show_panel_labels)
        try:
            return save_figure(fig, path, dpi, bbox_inches=None if show_notes and show_panel_labels else 'tight')
        finally:
            plt.close(fig)


def plot_gene_expression_trajectories(data, output_path, *, scope='Dermomyotome_origin', genes=None, palette=None, ylim=None, show_notes=True, show_panel_labels=True, dpi=220):
    """Plot saved expression means with the original six-gene layout and observation markers."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter
    path = validate_output(output_path, dpi)
    data = _read_table(data, ['scope','gene','role','age','mean_log1p_cp10k'], ['scope','gene','role','age'])
    GENES = list(genes or ['Ttn','Neb','Nrk','Myh8','Acta1','Tnnt1'])
    COLORS = _palette(palette or dict(zip(['Ttn','Neb','Nrk','Myh8','Acta1','Tnnt1'], ['#D47765','#6BAEC9','#559C8A','#A187BD','#C39B3A','#3A6390'])), GENES)
    SCOPES = {'whole_section': ('Whole section', .48, [0,.1,.2,.3,.4]), 'Dermomyotome_origin': (f'E{data.age.min():g} Dermomyotome descendants', 2.04, [0,.5,1,1.5,2])}
    if scope not in set(data.scope) or scope not in SCOPES:
        raise ValueError('Choose an available whole_section or Dermomyotome_origin scope')
    title, ymax, yticks = SCOPES[scope]
    if ylim is not None:
        ymax = float(ylim)
        if not np.isfinite(ymax) or ymax <= 0: raise ValueError('ylim must be finite and positive')
        yticks = np.linspace(0,ymax,5)
    for gene in GENES:
        sub=data[(data.scope==scope)&(data.gene==gene)]
        if len(sub[sub.role=='observed_source'])!=1 or sub[sub.role=='predicted'].empty:
            raise ValueError(f'Missing source or predictions for {gene}')
    if (data[(data.scope==scope)&data.gene.isin(GENES)].mean_log1p_cp10k > ymax).any():
        raise ValueError('Expression exceeds the plot range; supply a larger ylim')

    with mpl.rc_context(_STYLE):
        fig = plt.figure(figsize=(100/25.4, 78/25.4))
        fig.patches.append(Rectangle((.225,.914),.55,.061, transform=fig.transFigure,
                                    facecolor='#E5E5E5', edgecolor='none', zorder=0))
        fig.text(.5, .9445, 'Gene-expression trajectories', ha='center', va='center', fontsize=7.4)
        fig.text(.5, .871, title, ha='center', va='center', fontsize=7.0, color='#43484C')
        ax = fig.add_axes([.15, .29, .64, .53])
        predictions = []
        for gene in GENES:
            d = data[(data.scope==scope)&(data.gene==gene)]
            pred = d[d.role=='predicted'].sort_values('age')
            obs = d[d.role!='predicted'].sort_values('age')
    
            start = obs[obs.role=='observed_source'].iloc[0]
            first = pred.iloc[0]
            ax.plot([start.age, first.age], [start.mean_log1p_cp10k, first.mean_log1p_cp10k],
                    color=COLORS[gene], lw=1.05, ls=(0,(2.5,1.6)), zorder=2)
            line, = ax.plot(pred.age, pred.mean_log1p_cp10k, color=COLORS[gene], lw=1.25,
                            marker='o', ms=1.7, markeredgewidth=0, solid_capstyle='round', zorder=3)
            ax.scatter(obs.age, obs.mean_log1p_cp10k, s=15, c=COLORS[gene],
                       linewidths=.45, edgecolors='white', zorder=5, clip_on=False)
            assert np.array_equal(line.get_ydata(), pred.mean_log1p_cp10k.to_numpy())
            predictions.append({'gene': gene, 'predicted_points': len(pred), 'line_exact': True,
                                'observations': len(obs)})
        ax.set(xlim=(11.445,12.555), ylim=(0,ymax), ylabel='Mean log1p(CP10K)')
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:g}'))
        ax.set_xticks([11.5,11.75,12,12.25,12.5])
        ax.set_xticklabels([])
        ax.tick_params(labelsize=6.2, length=2.5, width=.5, pad=2)
        ax.set_ylabel('Mean log1p(CP10K)', fontsize=7, labelpad=4)
        for sp in ax.spines.values():
            sp.set_color('#43484C')
            sp.set_linewidth(.6)
        ax.grid(False)
        leg = ax.legend(handles=[Line2D([],[], color=COLORS[g], lw=1.4, label=g) for g in GENES],
            loc='center left', bbox_to_anchor=(1.035,.50), borderaxespad=0, frameon=False,
            handlelength=1.1, handletextpad=.5, labelspacing=.75,
            prop={'size':6.3, 'style':'italic'})
        for txt, gene in zip(leg.get_texts(), GENES):
            txt.set_color(COLORS[gene])
        band = fig.add_axes([.15,.217,.64,.047])
        band.add_patch(Rectangle((11.5,0),1,1,facecolor='#F3B7B1',edgecolor='none'))
        for age, text in zip([11.5,11.75,12,12.25,12.5],['11.5','11.75','12.0','12.25','12.5']):
            box = dict(facecolor='white',edgecolor='#009FD2',linewidth=.7,pad=1.5) if age in (11.5,12.5) else None
            band.text(age,.5,text,ha='center',va='center',fontsize=6.1,bbox=box)
        band.set(xlim=ax.get_xlim(),ylim=(0,1));band.axis('off')
        fig.text(.47,.147,'Embryonic stage (E)',ha='center',va='center',fontsize=7)
        role_handles = [Line2D([],[],color='#596169',lw=1.2,marker='o',ms=1.7,label='Predicted'),
                        Line2D([],[],color='#596169',ls='none',marker='o',ms=3.3,label='Observed'),
                        Line2D([],[],color='#596169',lw=1.0,ls=(0,(2.5,1.6)),label='Source guide')]
        fig.legend(handles=role_handles, loc='center', bbox_to_anchor=(.5,.063), ncol=3,
                   frameon=False, fontsize=5.7, handlelength=1.25, handletextpad=.45, columnspacing=1.2)

        _presentation(fig, show_notes, show_panel_labels)
        try:
            return save_figure(fig, path, dpi, bbox_inches=None if show_notes and show_panel_labels else 'tight')
        finally:
            plt.close(fig)


def plot_state_transitions(nodes, edges, output_path, *, palette, origins=None, show_notes=True, show_panel_labels=True, dpi=220):
    """Plot conserved source-parent annotation flows with the original alluvial layout."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, PathPatch, Patch
    from matplotlib.path import Path as MP
    path = validate_output(output_path, dpi)
    nodes = _read_table(nodes, ['origin','age','tissue','n','cohort_n'], ['origin','age','tissue'])
    edges = _read_table(edges, ['origin','age_from','age_to','type_from','type_to','n'], ['origin','age_from','age_to','type_from','type_to'])
    ORIGINS = list(origins or nodes.origin.drop_duplicates())
    if not 1 <= len(ORIGINS) <= 3: raise ValueError('Provide one to three source cohorts')
    AGES = np.sort(nodes.age.unique())
    if len(AGES)<2: raise ValueError('At least two stages are required')
    PAL = _palette(palette, nodes.tissue.unique())
    cohorts={}
    for origin in ORIGINS:
        rows=nodes[nodes.origin==origin]
        if rows.empty or rows.cohort_n.nunique()!=1: raise ValueError('Cohort size must be constant')
        types=list(rows.tissue.drop_duplicates()); n=int(rows.cohort_n.iloc[0])
        if n<=0: raise ValueError('Cohorts must contain source parents')
        counts=[]; tabs=[]
        for age in AGES:
            sub=rows[np.isclose(rows.age,age)]
            if set(sub.tissue)!=set(types) or int(sub.n.sum())!=n: raise ValueError('Node totals must conserve parents')
            counts.append(dict(zip(sub.tissue,sub.n.astype(int))))
        for j,(a,b) in enumerate(zip(AGES[:-1],AGES[1:])):
            sub=edges[(edges.origin==origin)&np.isclose(edges.age_from,a)&np.isclose(edges.age_to,b)]
            if not set(sub.type_from).issubset(types) or not set(sub.type_to).issubset(types): raise ValueError('Edges contain unknown states')
            tab=sub.pivot(index='type_from',columns='type_to',values='n').reindex(index=types,columns=types).fillna(0).astype(int)
            if any(tab.loc[t].sum()!=counts[j][t] or tab[t].sum()!=counts[j+1][t] for t in types): raise ValueError('Edge marginals do not match node counts')
            tabs.append(tab)
        cohorts[origin]=dict(n=n,types=types,counts=counts,edges=tabs)

    with mpl.rc_context(_STYLE):
        XX=.015+.93*(AGES-AGES[0])/(AGES[-1]-AGES[0]);BW=.017
        def flow(ax,origin):
            d=cohorts[origin];n=d['n'];types=d['types'];gap=.035;scale=(.82-3*gap)/n
            positions=[];orders=[]
            for count in d['counts']:
                order=[t for t in types if count[t]>0];orders.append(order)
                total=n*scale+gap*(len(order)-1);y=.5+total/2;pos={}
                for t in order:
                    h=count[t]*scale;y-=h;pos[t]=(y,h);y-=gap
                positions.append(pos)
            for j,tab in enumerate(d['edges']):
                left={t:y for t,(y,h) in positions[j].items()}
                right={t:y for t,(y,h) in positions[j+1].items()}
                for a in orders[j]:
                    for b in orders[j+1]:
                        num=int(tab.loc[a,b])
                        if not num:continue
                        h=num*scale;x0=XX[j]+BW;x1=XX[j+1];mid=(x0+x1)/2;y0=left[a];y1=right[b]
                        verts=[(x0,y0),(mid,y0),(mid,y1),(x1,y1),(x1,y1+h),(mid,y1+h),(mid,y0+h),(x0,y0+h),(x0,y0)]
                        alpha=.28 if b=='Other' else (.25 if a==b else .17)
                        ax.add_patch(PathPatch(MP(verts,[1,4,4,4,2,4,4,4,79]),fc=PAL[b],alpha=alpha,ec='none',zorder=1))
                        left[a]+=h;right[b]+=h
            for j,pos in enumerate(positions):
                for t,(y,h) in pos.items():ax.add_patch(Rectangle((XX[j],y),BW,h,fc=PAL[t],ec='#69757C',lw=.28,zorder=3))
            ax.set(xlim=(0,1.035),ylim=(0,1));ax.axis('off')
            centers=XX+BW/2
            ax.annotate('',xy=(centers[-1]+.035,-.015),xytext=(centers[0],-.015),annotation_clip=False,
                        arrowprops=dict(arrowstyle='-|>',lw=.65,color='black',mutation_scale=5.5,shrinkA=0,shrinkB=0))
            for x,age in zip(centers,AGES):
                ax.plot([x,x],[-.015,-.045],color='black',lw=.5,clip_on=False)
                ax.text(x,-.065,f'E{age:.1f}',ha='center',va='top',fontsize=6.2,color='#56636D',clip_on=False)

        fig=plt.figure(figsize=(100/25.4,(58 if len(ORIGINS)==1 else 146)/25.4))
        fig.text(.035,.965,'f',fontsize=11,fontweight='bold',va='center')
        fig.text(.065,.965,'Inferred tissue-state transitions',fontsize=8.5,va='center',color='#26333C')
        fig.text(.055,.926,'Three principal types per source cohort + Other',fontsize=7,color='#59646D')
        for k,origin in enumerate(ORIGINS):
            y=.28 if len(ORIGINS)==1 else .665-k*.255;left=.055;width=.92
            ax=fig.add_axes([left,y,width,.40 if len(ORIGINS)==1 else .16]);flow(ax,origin)
            fig.text(left,y+(.54 if len(ORIGINS)==1 else .205),f'{origin} source cohort',fontsize=7,color='#26333C')
            handles=[Patch(facecolor=PAL[t],edgecolor='none',label=t) for t in cohorts[origin]['types']]
            fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(left,y+(.49 if len(ORIGINS)==1 else .185)),
                bbox_transform=fig.transFigure,ncol=4,frameon=False,fontsize=6.1,handlelength=1.05,
                handleheight=.65,handletextpad=.45,columnspacing=1.5,borderaxespad=0)
        fig.text(.055,.064,'Ribbon widths show source-parent counts; all flows retained.',fontsize=6.1,color='#59646D')
        fig.text(.055,.038,'Annotation-state changes are not validated lineage.',fontsize=6.1,color='#59646D')

        _presentation(fig, show_notes, show_panel_labels)
        try:
            return save_figure(fig, path, dpi, bbox_inches=None if show_notes and show_panel_labels else 'tight')
        finally:
            plt.close(fig)


def _spatial_scene(frames, trajectory, palette, limit=None):
    """Validate spatial snapshots and retain the original source-centred display frame."""
    D = {k: np.asarray(v) for k,v in trajectory.items()}
    required = ['ages','xy_fixed','labels','roi_bounds','origin','roi_ids','zoom_line_ids']
    if any(k not in D for k in required): raise ValueError('Incomplete trajectory data')
    count = len(D['ages']) if limit is None else min(limit,len(D['ages']))
    SS=[]
    for age in D['ages'][:count]:
        choices=[f for f in frames if np.isclose(f['age'],age) and f['role']!='observed_target']
        if len(choices)!=1: raise ValueError('Each trajectory stage requires one matching spatial frame')
        s=dict(choices[0]); xy=np.asarray(s['xy']); labs=np.asarray(s['labels'])
        if xy.shape!=(len(labs),2) or xy.dtype.kind not in 'fiu' or not np.isfinite(xy).all(): raise ValueError('Invalid spatial coordinates')
        p=np.asarray(s.get('confidence',np.ones(len(labs))))
        if p.shape!=(len(labs),) or not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError('Invalid annotation confidence')
        s['fixed']=xy.astype(float)-D['origin']; s['alpha']=np.full(len(xy),.86) if s['role']=='observed_source' else .15+.85*p**2
        SS.append(s)
    for k in ['ages','xy_fixed','labels','roi_bounds']:D[k]=D[k][:count]
    if len(SS)<2 or not np.isfinite(D['roi_bounds']).all(): raise ValueError('At least two finite stages are required')
    if D['xy_fixed'].shape[:2]!=D['labels'].shape or D['roi_bounds'].shape!=(count,4): raise ValueError('Trajectory dimensions differ')
    for k in ['roi_ids','zoom_line_ids']:
        ids=D[k]
        if ids.dtype.kind not in 'iu' or (ids<0).any() or (ids>=D['labels'].shape[1]).any(): raise ValueError('Invalid source-parent indices')
        if not np.isfinite(D['xy_fixed'][:,ids]).all(): raise ValueError('Tracked parents must exist at every shown stage')
    PAL = _palette(palette, np.concatenate([s['labels'] for s in SS]))
    xy=np.concatenate([s['fixed'] for s in SS]);lo=xy.min(0)-8;hi=xy.max(0)+8
    return D,SS,PAL,np.array([lo[0],hi[0],lo[1],hi[1]])


def plot_cell_trajectories(frames, trajectory, output_path, *, palette, show_notes=True, show_panel_labels=True, dpi=190):
    """Render the original oblique space–time planes and tracked-region zooms."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon, ConnectionPatch
    from matplotlib.colors import to_rgba
    path = validate_output(output_path, dpi)
    D,SS,PAL,B = _spatial_scene(frames,trajectory,palette,limit=3)

    with mpl.rc_context(dict(_STYLE, **{'text.color':'#26333C'})):
        BG="#FFFFFF"; PANEL_BG="#050709"; FG="#26333C"; INNER_FG="#EDF2F5"; MUTED="#59646D"
        NAMES=sorted(set(np.concatenate([s["labels"] for s in SS])))
        def colours(s,ids,factor=1):
         c=np.array([to_rgba(PAL[t]) for t in s['labels'][ids]]);c[:,3]=s['alpha'][ids]*factor;return c

        def legend(fig,y,step=.020):
         for i,t in enumerate(NAMES):
          row,col=divmod(i,5);x=.04+col*.195;yy=y-row*step
          fig.add_artist(Line2D([x],[yy],transform=fig.transFigure,marker='o',markersize=3,color=PAL[t],markeredgecolor='#73808A',markeredgewidth=.2,ls='none'))
          fig.text(x+.009,yy,t,fontsize=5.6,va='center')

        def project(xy,j,zoom=False):
         xy=np.asarray(xy,dtype=float).copy()
         if zoom:
          b=D['roi_bounds'][j];xy-=np.array([(b[0]+b[1])/2,(b[2]+b[3])/2]);xy*=2.6
         t=float(D['ages'][j]-D['ages'][0])
         return np.column_stack([.78*xy[:,0]+1050*t,-xy[:,1]+.22*xy[:,0]+100*t])
        def planes(ax,zoom=False):
         frames=[]
         for j,s in enumerate(SS):
          xy=s['fixed'];b=D['roi_bounds'][j] if zoom else B
          m=(xy[:,0]>=b[0])&(xy[:,0]<=b[1])&(xy[:,1]>=b[2])&(xy[:,1]<=b[3]);ids=np.flatnonzero(m);ids=ids[np.argsort(s['alpha'][ids],kind='stable')]
          p=project(xy[ids],j,zoom)
          corners=np.array([[b[0],b[2]],[b[1],b[2]],[b[1],b[3]],[b[0],b[3]]]);poly=project(corners,j,zoom)
          face=Polygon(poly,facecolor=PANEL_BG,edgecolor='none',zorder=0)
          ax.add_patch(face);frames.append(face)
          cloud=ax.scatter(*p.T,c=colours(s,ids,.25 if zoom else .9),s=(1.1 if j else .65) if zoom else (.95 if j else .55),lw=0,rasterized=True,zorder=2)
          cloud.set_clip_path(face)
          ax.add_patch(Polygon(poly,fill=False,ec='#F1D98B' if zoom else '#52616D',lw=.75 if zoom else .55,zorder=8 if zoom else 1))
          if not zoom:
           rb=D['roi_bounds'][j]
           rc=np.array([[rb[0],rb[2]],[rb[1],rb[2]],[rb[1],rb[3]],[rb[0],rb[3]]])
           ax.add_patch(Polygon(project(rc,j,False),fill=False,ec='#F1D98B',lw=.9,ls=(0,(3,2)),zorder=9))
          titlep=project([[(b[0]+b[1])/2,b[2]]],j,zoom)[0]
          ax.text(titlep[0],titlep[1]+17,f"E{s['age']:.1f}",ha='center',fontsize=8,color=FG,zorder=8)
          if zoom:
           p=project(D['xy_fixed'][j,D['roi_ids']],j,True);c=[PAL[t] for t in D['labels'][j,D['roi_ids']]]
           highlighted=ax.scatter(*p.T,c=c,s=5,lw=.12,edgecolors=INNER_FG,zorder=5,rasterized=True)
           highlighted.set_clip_path(face)
         # Only 12 common source-parent links to keep the time correspondence readable.
         for i in D['zoom_line_ids']:
          for j in range(len(D['ages'])-1):
           a=project(D['xy_fixed'][j,i:i+1],j,zoom)[0];b=project(D['xy_fixed'][j+1,i:i+1],j+1,zoom)[0]
           ax.plot([a[0],b[0]],[a[1],b[1]],color='#68737B',lw=.65 if zoom else .35,alpha=.75 if zoom else .6,zorder=4)
           for face in frames:
            inside,=ax.plot([a[0],b[0]],[a[1],b[1]],color='#DAE2E9',lw=.65 if zoom else .35,alpha=.72 if zoom else .4,zorder=4.1)
            inside.set_clip_path(face)
          p=np.array([project(D['xy_fixed'][j,i:i+1],j,zoom)[0] for j in range(len(D['ages']))])
          c=[PAL[t] for t in D['labels'][:,i]]
          for j,face in enumerate(frames):
           node=ax.scatter(p[j:j+1,0],p[j:j+1,1],c=[c[j]],s=12 if zoom else 5,edgecolors=INNER_FG,lw=.35,zorder=7)
           node.set_clip_path(face)
         ax.set_aspect('equal');ax.axis('off');ax.margins(x=.02,y=.10)
         if zoom:
          for j,age in enumerate(D['ages']):
           b=D['roi_bounds'][j];p=project([[(b[0]+b[1])/2,b[3]]],j,True)[0];labs=D['labels'][j,D['roi_ids']];nd=int((labs=='Dermomyotome').sum());nm=int((labs=='Muscle').sum())
           ax.text(p[0],p[1]-24,f'{nd} / {nm}',ha='center',va='top',fontsize=6.5)
          ax.margins(y=.15)
         return ax
        fig=plt.figure(figsize=(165/25.4,205/25.4));fig.text(.035,.978,'Tissue-state changes across spatial time planes',fontsize=11,va='top')
        fig.text(.035,.947,'2D space + time, not anatomical 3D · connections follow matching source-parent IDs',fontsize=7,color=MUTED)
        fig.text(.035,.91,'a  All cell types',fontsize=8.5)
        whole_ax=fig.add_axes([.025,.617,.95,.275]);planes(whole_ax)
        fig.text(.035,.591,'b  Tracked-region zooms',fontsize=8.5)
        zoom_ax=fig.add_axes([.025,.362,.95,.208]);planes(zoom_ax,True)
        for j in range(len(D['ages'])):
         rb=D['roi_bounds'][j];x=rb[0]+.82*(rb[1]-rb[0])
         start=project([[x,rb[3]]],j,False)[0]
         end=project([[x,rb[2]]],j,True)[0]
         fig.add_artist(ConnectionPatch(start,end,coordsA='data',coordsB='data',axesA=whole_ax,axesB=zoom_ax,arrowstyle='->',mutation_scale=7,color='#97781E',lw=.6,ls=(0,(3,3)),alpha=.8,zorder=3))
        fig.text(.035,.315,'Yellow boxes and dashed guides identify zooms; grey/white lines link matching source IDs.',fontsize=6.2,color=MUTED)
        fig.text(.035,.293,'Counts: Dermomyotome / Muscle. All 276 selected parents shown; 12 representative connections drawn.',fontsize=6.2,color=MUTED)
        legend(fig,.26,.018)
        fig.text(.035,.102,'The same native coordinate scale is used for all whole slices; local panels share one magnification.',fontsize=5.8,color=MUTED)
        fig.text(.035,.079,'Planes are offset by developmental time. Straight lines are correspondence guides, not integrated movement paths.',fontsize=5.8,color=MUTED)
        fig.text(.035,.056,'The region was selected by initial Dermomyotome and predicted endpoint Muscle annotations.',fontsize=5.8,color=MUTED)
        fig.text(.035,.033,'These model annotation-state transitions do not establish experimentally validated differentiation or lineage.',fontsize=5.8,color=MUTED)


        _presentation(fig, show_notes, show_panel_labels)
        try:
            return save_figure(fig, path, dpi, bbox_inches=None if show_notes and show_panel_labels else 'tight')
        finally:
            plt.close(fig)


def plot_spatial_velocity(frames, trajectory, velocity, output_path, *, palette, show_notes=True, show_panel_labels=True, dpi=190):
    """Render the original observed/predicted velocity plate from stored arrow-grid values."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle, ConnectionPatch
    from matplotlib.colors import to_rgba
    path = validate_output(output_path, dpi)
    D,SS,PAL,B = _spatial_scene(frames,trajectory,palette)
    velocity = _read_table(velocity,['age','panel','x','y','vx_per_day','vy_per_day','n_source_states'],['age','panel','x','y'])
    for column in ['x','y','vx_per_day','vy_per_day']:
        if not np.isfinite(velocity[column]).all(): raise ValueError('Velocity grid must be finite')
    for age in D['ages'][1:3]:
        for panel in ['whole','zoom']:
            if velocity[np.isclose(velocity.age,age)&(velocity.panel==panel)].empty: raise ValueError('Missing velocity panel')
    targets=[f for f in frames if f['role']=='observed_target']
    if len(targets)!=1: raise ValueError('Provide one independent observed target frame')
    OBS_TARGET=dict(targets[0]); xy=np.asarray(OBS_TARGET['xy'])
    if xy.shape!=(len(OBS_TARGET['labels']),2) or not np.isfinite(xy).all(): raise ValueError('Invalid target coordinates')
    PAL = _palette(PAL, OBS_TARGET['labels'])
    OBS_TARGET['fixed']=xy.astype(float)-xy.mean(0); OBS_TARGET['alpha']=np.full(len(xy),.86)
    z=OBS_TARGET['fixed']; B=np.array([min(B[0],z[:,0].min()-8),max(B[1],z[:,0].max()+8),min(B[2],z[:,1].min()-8),max(B[3],z[:,1].max()+8)])
    DISPLAY=[SS[0],OBS_TARGET,SS[1],SS[2]]
    NAMES=sorted(set(np.concatenate([s['labels'] for s in DISPLAY])))

    with mpl.rc_context(dict(_STYLE, **{'figure.facecolor':'#050709','axes.facecolor':'#050709','text.color':'#EDF2F5','savefig.facecolor':'#050709'})):
        BG="#050709"; FG="#EDF2F5"; MUTED="#AFBBC5"
        ARROWS=[]
        def colours(s,ids,factor=1):
         c=np.array([to_rgba(PAL[t]) for t in s['labels'][ids]]);c[:,3]=s['alpha'][ids]*factor;return c

        def legend(fig,y,step=.020):
         for i,t in enumerate(NAMES):
          row,col=divmod(i,5);x=.04+col*.195;yy=y-row*step
          fig.add_artist(Line2D([x],[yy],transform=fig.transFigure,marker='o',markersize=3,color=PAL[t],ls='none'))
          fig.text(x+.009,yy,t,fontsize=5.6,va='center')

        def grid(j,zoom):
            rows=velocity[np.isclose(velocity.age,SS[j]['age']) & (velocity.panel==('zoom' if zoom else 'whole'))]
            return rows[['x','y']].to_numpy(),rows[['vx_per_day','vy_per_day']].to_numpy(),rows.n_source_states.to_numpy()
        key=50.;scale=5.
        def field(ax,j,zoom=False):
         s=SS[j];b=D['roi_bounds'][j] if zoom else B;xy=s['fixed'];m=(xy[:,0]>=b[0])&(xy[:,0]<=b[1])&(xy[:,1]>=b[2])&(xy[:,1]<=b[3]);ids=np.flatnonzero(m);ids=ids[np.argsort(s['alpha'][ids],kind='stable')]
         # Increase only predicted zoom markers; preserve whole-panel and input markers.
         size=(1.8 if j else .65) if zoom else (.95 if j else .55)
         ax.scatter(*xy[ids].T,c=colours(s,ids,.78),s=size,lw=0,rasterized=True,zorder=1)
         ax.set(xlim=b[:2],ylim=(b[3],b[2]),aspect='equal');ax.axis('off');p,v,n=grid(j,zoom)
         q=ax.quiver(p[:,0],p[:,1],v[:,0],v[:,1],color='#FFFFFF',alpha=.9,angles='xy',scale_units='xy',scale=scale,units='inches',width=.005,headwidth=3.7,headlength=4.6,headaxislength=4.2,pivot='mid',zorder=4)
         for pp,vv,nn in zip(p,v,n):ARROWS.append(dict(age=float(s['age']),panel='zoom' if zoom else 'whole',x=pp[0],y=pp[1],vx_per_day=vv[0],vy_per_day=vv[1],n_source_states=int(nn)))
         if not zoom:
          rb=D['roi_bounds'][j];ax.add_patch(Rectangle((rb[0],rb[2]),rb[1]-rb[0],rb[3]-rb[2],fill=False,ec=FG,lw=.65,ls=(0,(3,2)),zorder=6))
         return q

        fig=plt.figure(figsize=(183/25.4,162/25.4))
        fig.text(.035,.975,'Instantaneous FM velocity',fontsize=12,va='top')
        fig.text(.035,.939,'Observed input and reference · predicted intermediate stages',fontsize=7,color=MUTED)
        axes=[];q=None
        for col,s in enumerate(DISPLAY):
         ax=fig.add_axes([.035+col*.245,.55,.225,49/162]);axes.append(ax)
         if col<2:
          ids=np.arange(len(s['fixed']));ax.scatter(*s['fixed'].T,c=colours(s,ids,.78),s=.55,lw=0,rasterized=True)
          ax.set(xlim=B[:2],ylim=(B[3],B[2]),aspect='equal');ax.axis('off')
         else:q=field(ax,col-1)
         title=['Input\nE11.5','Observed\nE12.5','Predicted\nE11.8','Predicted\nE12.1'][col]
         ax.set_title(title,fontsize=8,color=FG,pad=6)
         # Verify every saved cell is inside the shared whole-section limits.
         xy=s['fixed'];assert ((xy[:,0]>=B[0])&(xy[:,0]<=B[1])&(xy[:,1]>=B[2])&(xy[:,1]<=B[3])).all()
        fig.add_artist(Line2D([.505,.505],[.55,.865],transform=fig.transFigure,color='#53616D',lw=.6,ls=(0,(2,3))))
        fig.text(.035,.515,'Cell types',fontsize=8)
        for i,t in enumerate(NAMES):
         row,col=divmod(i,3);x=.04+col*.16;y=.48-row*.0255
         fig.add_artist(Line2D([x],[y],transform=fig.transFigure,marker='o',markersize=3,color=PAL[t],ls='none'))
         fig.text(x+.009,y,t,fontsize=5.4,va='center')
        fig.text(.525,.515,'Zoom',fontsize=8)
        for col,j in [(2,1),(3,2)]:
         ax=fig.add_axes([.035+col*.245,.205,.225,.25]);field(ax,j,True)
         ax.set_title(f"E{SS[j]['age']:.1f}",fontsize=7.5,color=FG,pad=4)
         b=D['roi_bounds'][j]
         fig.add_artist(ConnectionPatch(((b[0]+b[1])/2,b[3]),(.5,1.1),coordsA='data',coordsB='axes fraction',axesA=axes[col],axesB=ax,arrowstyle='->',mutation_scale=6,lw=.65,color=MUTED))
         if j==1:
          xx=b[0]+5;yy=b[3]+4;ax.plot([xx,xx+20],[yy,yy],c=FG,lw=1,zorder=7,clip_on=False);ax.text(xx+10,yy+3,'20 coord. units',ha='center',va='top',fontsize=5,zorder=7,clip_on=False)
        axes[-1].quiverkey(q,.96,.935,key,f'{key:g} coord. units / day',coordinates='figure',labelpos='W',fontproperties={'size':6},labelsep=.06,labelcolor=FG)
        fig.text(.525,.149,'White arrows: instantaneous FM velocity',fontsize=6,color=MUTED)
        fig.text(.525,.127,'Shared native coordinate and velocity scales',fontsize=6,color=MUTED)
        fig.text(.035,.10,'Observed panels show measured cell distributions; FM arrows are displayed only on predictions.',fontsize=6,color=MUTED)
        fig.text(.035,.076,'Observed E12.5 is centred for display only. No magnification, rotation or inferred velocity is assigned to it.',fontsize=5.8,color=MUTED)
        fig.text(.035,.052,'Prediction opacity follows annotation confidence. Arrow grids: 12 units (whole) / 6 (zoom); minimum 5 source states.',fontsize=5.8,color=MUTED)
        fig.text(.035,.028,'Native-scale velocity includes time-dependent scale restoration; model motion is not measured cell migration.',fontsize=5.8,color=MUTED)

        _presentation(fig, show_notes, show_panel_labels)
        try:
            return save_figure(fig, path, dpi, bbox_inches=None if show_notes and show_panel_labels else 'tight')
        finally:
            plt.close(fig)


