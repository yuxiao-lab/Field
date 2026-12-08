"""Extract encoding and transport panels without altering their plotted data."""
from pathlib import Path
import argparse
import copy
import xml.etree.ElementTree as ET


SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')


def split_panels(root):
    """Keep the original axes and OT links in two independent SVG viewports."""
    folder = Path(root) / 'examples/human_embryo/process/figures'
    original = ET.parse(folder / '03_encoding_transport.svg').getroot()
    specifications = [
        ('03_frozen_encoding.svg', '0 22 330 310', '330pt', '310pt', {'patch_1', 'axes_1'}),
        ('04_ufgw_transport.svg', '325 60 475 245', '475pt', '245pt',
         {'patch_' + str(i) for i in range(1, 26)} | {'axes_2', 'axes_3'}),
    ]
    paths = []
    for filename, viewport, width, height, keep in specifications:
        panel = copy.deepcopy(original)
        panel.set('viewBox', viewport)
        panel.set('width', width)
        panel.set('height', height)
        figure = panel.find(f'{{{SVG}}}g')
        for child in list(figure):
            if child.get('id') not in keep:
                figure.remove(child)
        path = folder / filename
        ET.ElementTree(panel).write(path, encoding='utf-8', xml_declaration=True)
        paths.append(path)
    return paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    for path in split_panels(parser.parse_args().root):
        print(path)
