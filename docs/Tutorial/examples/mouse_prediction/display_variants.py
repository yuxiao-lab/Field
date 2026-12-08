"""Save display-only crops of the existing overview and selected tissue rows."""
from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET
from PIL import Image


SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')


def clean_original_plate(root, step, output_dir, *, tissues=None):
    """Preserve original plotted elements while cropping unused rows and figure notes."""
    root, output_dir = Path(root), Path(output_dir)
    source = root / 'figures' / f'{step}.svg'
    tree = ET.parse(source)
    document = tree.getroot()
    original_height = float(document.attrib['height'].replace('pt', ''))
    width = float(document.attrib['width'].replace('pt', ''))
    selected = tuple(tissues or ('Dermomyotome',))
    if step == '11_tissue_dynamics' and selected not in (('Dermomyotome',), ('Dermomyotome', 'Muscle')):
        raise ValueError('The saved plate supports Dermomyotome or Dermomyotome plus Muscle')
    cropped_height = 302.0 if step == '08_development' else 114.0 + 58.841575 * (len(selected) - 1)
    document.set('viewBox', f'0 0 {width} {cropped_height}')
    document.set('height', f'{cropped_height}pt')
    figure = document.find(f'{{{SVG}}}g')
    for child in list(figure):
        identifier = child.get('id', '')
        if step == '11_tissue_dynamics' and identifier.startswith('axes_') and int(identifier[5:]) > 6 * len(selected):
            figure.remove(child)
            continue
        texts = [''.join(text.itertext()) for text in child.findall(f'.//{{{SVG}}}text')]
        if any(t.startswith(('All cells; fixed annotation', 'Mild confidence opacity', 'Shared tissue colours;')) for t in texts):
            figure.remove(child)
        elif step == '11_tissue_dynamics' and texts and identifier.startswith('text_'):
            if not any(t in [*selected, 'Selected tissue distributions', 'E11.5–E12.5'] for t in texts):
                figure.remove(child)
    paths = {ext: output_dir / f'{step}.{ext}' for ext in ['svg', 'png']}
    for path in paths.values():
        if path.exists(): raise FileExistsError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    tree.write(paths['svg'], encoding='utf-8', xml_declaration=True)
    with Image.open(root / 'figures' / f'{step}.png') as original:
        height = math.ceil(original.height * cropped_height / original_height)
        original.crop((0, 0, original.width, height)).save(paths['png'])
    return paths
