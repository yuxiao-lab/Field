"""Species-specific mapping preserves the audited mouse/human token semantics."""

def _gene_map(names, ortholog_table, vocab):
    """Map mouse symbols to confident human ortholog tokens, retaining the first source gene per token."""
    import numpy as np
    import pandas as pd
    table=pd.read_csv(ortholog_table,sep='\t',dtype=str)
    required={'Gene name','Human gene stable ID','Human homology type',
              'Human orthology confidence [0 low, 1 high]'}
    if not required.issubset(table.columns):
        raise ValueError(f'Ortholog table lacks columns: {sorted(required-set(table.columns))}')
    keep=table[table['Human gene stable ID'].isin(vocab)&table['Gene name'].notna()&
        table['Human orthology confidence [0 low, 1 high]'].eq('1')]
    preferred=keep[keep['Human homology type'].eq('ortholog_one2one')]
    fallback=keep[~keep['Gene name'].isin(preferred['Gene name'])]
    mapping=preferred.drop_duplicates('Gene name').set_index('Gene name')['Human gene stable ID'].to_dict()
    mapping.update(fallback.drop_duplicates('Gene name').set_index('Gene name')['Human gene stable ID'].to_dict())
    columns=[];tokens=[];seen=set()
    for column,symbol in enumerate(map(str,names)):
        ensembl=mapping.get(symbol);token=vocab.get(ensembl) if ensembl else None
        if token is not None and token not in seen:
            seen.add(token);columns.append(column);tokens.append(int(token))
    return np.asarray(columns,dtype=np.int64),np.asarray(tokens,dtype=np.int64)


def gene_mapping(names, *, model_dir, gtf_path, hgnc_path):
    """Resolve human symbols and aliases to unambiguous tokens in the official ordered vocabulary."""
    from pathlib import Path
    import json
    import gzip
    import re
    from collections import defaultdict
    import h5py
    import pandas as pd
    model_dir = Path(model_dir)
    vocab = json.loads((model_dir / 'vocab.json').read_text())
    with h5py.File(model_dir / 'model.h5ad') as h:
        order = h['var'][h['var'].attrs['_index']].asstr()[:]
    if len(order) != 20310 or not all(vocab.get(g) == i + 30 for i, g in enumerate(order)):
        raise ValueError('Nicheformer vocabulary must match the 20,310 ordered genes in model.h5ad')
    allowed = {g for g in order if g.startswith('ENSG')}
    primary, aliases = defaultdict(set), defaultdict(set)
    with gzip.open(gtf_path, 'rt') as stream:
        for line in stream:
            if line.startswith('#'):
                continue
            f = line.rstrip().split('\t', 8)
            if len(f) != 9 or f[2] != 'gene':
                continue
            a, b = re.search(r'gene_id "([^"]+)"', f[8]), re.search(r'gene_name "([^"]+)"', f[8])
            if a and b and a[1].split('.')[0] in allowed:
                primary[b[1]].add(a[1].split('.')[0])
    hgnc = pd.read_csv(hgnc_path, sep='\t', dtype=str).fillna('')
    required = {'ensembl_gene_id', 'status', 'symbol', 'alias_symbol', 'prev_symbol'}
    if not required.issubset(hgnc.columns):
        raise ValueError(f'HGNC table lacks columns: {sorted(required-set(hgnc.columns))}')
    for row in hgnc.to_dict('records'):
        gid = row['ensembl_gene_id'].split('.')[0]
        if row['status'] != 'Approved' or gid not in allowed:
            continue
        primary[row['symbol']].add(gid)
        for field in ['alias_symbol', 'prev_symbol']:
            for name in row[field].split('|'):
                if name:
                    aliases[name].add(gid)
    records = []
    for name in sorted(set(map(str, names))):
        direct, gid, method = name.split('.')[0], '', 'unmatched'
        if direct in allowed:
            gid, method = direct, 'direct_ENSG'
        elif len(primary[name]) == 1:
            gid, method = next(iter(primary[name])), 'unique_approved_symbol'
        elif len(primary[name]) > 1:
            method = 'ambiguous_primary'
        elif len(aliases[name]) == 1:
            gid, method = next(iter(aliases[name])), 'unique_alias'
        elif len(aliases[name]) > 1:
            method = 'ambiguous_alias'
        records.append(dict(gene=name, ensembl=gid, token_id=int(vocab[gid]) if gid else -1, method=method))
    return records
