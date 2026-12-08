"""Create concise tutorial figure views while preserving recorded plots and data."""
from __future__ import annotations

import base64
from copy import deepcopy
import fcntl
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
from figure_registry import registered_figure
from urllib.parse import unquote, urlsplit
from xml.dom import Node, minidom


SCHEMA_VERSION = 1
POLICY_VERSION = 'tutorial-figure-presentation-20261208-v1'
IMAGE_STYLE = 'display:block;width:80%;max-width:100%;height:auto;margin:0 auto;'
SCORE_FOOTER = 'Overall is divided by 100 for display; CNS is the cell-number score.'
UNIT_FOOTER = ('All QC-retained cells; matching cluster colours across T1 and T2. '
               'Grey: cells outside the selected unit.')
EXACT_REPLACEMENTS = {
    'Field | independent test': 'Prediction performance',
    'Field nine-metric evaluation': 'Prediction performance',
    'CS14-15_E2S10__CS17_E1S6': 'CS14–15 E2S10 → CS17 E1S6',
    'CS14-15_E2S3__CS17_E1S3': 'CS14–15 E2S3 → CS17 E1S3',
    'Tissue-state changes across spatial time planes': 'Cell trajectories',
    'Tracked-region zooms': 'Detail',
    'Generated': 'Predicted',
    'Human embryo shared tests | Field and four benchmark tools':
        'Prediction performance in human embryos',
}
REMOVE_TEXT = {SCORE_FOOTER, UNIT_FOOTER, 'Fine grid (1.5 units)', 'Dermomyotome source cohort'}


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _joined(value):
    return ''.join(value) if isinstance(value, list) else str(value)


def _text(node):
    return ''.join(child.data if child.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE)
                   else _text(child) for child in node.childNodes)


def _geometry(node):
    """Fingerprint every XML element and value outside SVG text labels."""
    if node.nodeType == Node.ELEMENT_NODE:
        if node.localName == 'text':
            return None
        attributes = tuple(sorted((node.attributes.item(i).name, node.attributes.item(i).value)
                                  for i in range(node.attributes.length)))
        return (node.tagName, attributes, tuple(value for child in node.childNodes
                                                if (value := _geometry(child)) is not None))
    if node.nodeType in (Node.TEXT_NODE, Node.CDATA_SECTION_NODE):
        return ('text_value', node.data)
    return (node.nodeType, node.toxml())


def _smaller_tick(node):
    style = node.getAttribute('style')
    match = re.search(r'(font-size\s*:\s*)([0-9.]+)(px|pt)', style)
    if match:
        size = float(match.group(2)) * .82
        node.setAttribute('style', style[:match.start(2)] + f'{size:g}' + style[match.end(2):])
        return dict(font_size_before=float(match.group(2)), font_size_after=size,
                    font_size_unit=match.group(3))
    if node.hasAttribute('font-size'):
        original = node.getAttribute('font-size')
        match = re.fullmatch(r'([0-9.]+)(px|pt)?', original)
        if match:
            size = float(match.group(1)) * .82
            node.setAttribute('font-size', f'{size:g}' + (match.group(2) or ''))
            return dict(font_size_before=float(match.group(1)), font_size_after=size,
                        font_size_unit=match.group(2) or 'user-units')
    node.setAttribute('style', style.rstrip(';') + ';font-size:82%;')
    return dict(font_size_scale=.82)


def polish_svg(svg_text):
    """Return an SVG display copy and exact label edits without changing geometry."""
    if not isinstance(svg_text, str):
        raise TypeError('svg_text must be a string')
    registered = registered_figure('image/svg+xml', svg_text.encode())
    if registered:
        view, change = registered
        if view == svg_text.encode():
            raise ValueError('A registered figure must differ from its source')
        polished, changes = polish_svg(view.decode())
        return polished, [change] + changes
    document = minidom.parseString(svg_text)
    nodes = [node for node in document.getElementsByTagName('*') if node.localName == 'text']
    texts = {_text(node) for node in nodes}
    score = {'Overall', 'DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS'} <= texts
    training = (any(value.startswith('Flow matching | selected ') for value in texts)
                and any(value.startswith('Decoder | selected ') for value in texts)
                and 'Endpoint fine-tuning' in texts)
    before = _geometry(document.documentElement)
    changes = []
    for node in nodes:
        old = _text(node)
        # Text colours are independent of numerical geometry and plot encodings.
        for element in [node] + list(node.getElementsByTagName('*')):
            style = element.getAttribute('style')
            match = re.search(r'(?:^|;)\s*fill\s*:\s*([^;]+)', style)
            inherited = element.getAttribute('fill')
            if (match and match.group(1).strip().lower() in ('#000000', '#000', 'black')) or (not match and inherited.lower() in ('#000000', '#000', 'black')):
                continue
            if not match and not inherited:
                # Unspecified SVG text fill defaults to black.
                continue
            updated = re.sub(r'((?:^|;)\s*fill\s*:)\s*[^;]+', r'\1 #000000', style)
            if match:
                element.setAttribute('style', updated)
            if inherited:
                element.setAttribute('fill', '#000000')
            changes.append(dict(operation='text_colour', text=old, new='#000000'))
        if old in REMOVE_TEXT:
            node.parentNode.removeChild(node)
            changes.append(dict(operation='remove_text', old=old, new=None))
            continue
        new = EXACT_REPLACEMENTS.get(old, old)
        if score and old == 'Overall':
            new = 'Overall /100'
        if training and old in ('train', 'val'):
            new = {'train': 'Train', 'val': 'Validation'}[old]
        title = re.fullmatch(r'(T[12] \| )(raw section|reviewed training labels|single|grid4|whole)(.*)', old)
        if title:
            names = {'raw section': 'Raw section', 'reviewed training labels': 'Training labels',
                     'single': 'Single', 'grid4': 'Grid (4 × 4)', 'whole': 'Whole'}
            new = title.group(1) + names[title.group(2)] + title.group(3)
        if new == old:
            continue
        entry = dict(operation='replace_text', old=old, new=new)
        if score and old == 'Overall':
            entry.update(_smaller_tick(node))
        for child in list(node.childNodes):
            node.removeChild(child)
        node.appendChild(document.createTextNode(new))
        changes.append(entry)
    if _geometry(document.documentElement) != before:
        raise AssertionError('A figure element outside SVG text changed')
    return (document.toxml(), changes) if changes else (svg_text, [])


def _atomic_json(path, value):
    content = (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def file_preview(root, relative):
    """Return a provenance-tracked SVG view or the unchanged relative image path."""
    root = Path(root).resolve()
    original_relative = str(relative)
    parsed = urlsplit(original_relative)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        return original_relative
    rel = Path(unquote(parsed.path))
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Figure paths must be relative to the tutorial root')
    source = (root / rel).resolve(strict=True)
    if not source.is_relative_to(root):
        raise ValueError('Figure paths must remain within the tutorial root')
    if source.suffix.lower() not in ('.svg', '.png'):
        return original_relative
    svg = source if source.suffix.lower() == '.svg' else source.with_suffix('.svg')
    if not svg.is_file():
        return original_relative
    svg = svg.resolve(strict=True)
    if not svg.is_relative_to(root):
        raise ValueError('Figure SVG must remain within the tutorial root')
    source_bytes, svg_bytes = source.read_bytes(), svg.read_bytes()
    polished, changes = polish_svg(svg_bytes.decode('utf-8'))
    if not changes:
        return original_relative
    derived_bytes = polished.encode('utf-8')
    source_hash, svg_hash, derived_hash = _sha(source_bytes), _sha(svg_bytes), _sha(derived_bytes)
    directory = root / 'assets/figure_previews'
    directory.mkdir(parents=True, exist_ok=True)
    derived = directory / (derived_hash + '.svg')
    relative_derived = derived.relative_to(root).as_posix()
    entry = dict(source=rel.as_posix(), source_sha256=source_hash,
                 source_svg=svg.relative_to(root).as_posix(), source_svg_sha256=svg_hash,
                 preview=relative_derived, preview_sha256=derived_hash,
                 policy=POLICY_VERSION, kind='presentation-only', changes=changes)
    manifest = directory / 'manifest.json'
    with (directory / '.manifest.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if derived.exists():
            if derived.read_bytes() != derived_bytes:
                raise FileExistsError('A content-addressed preview has different content')
        else:
            with derived.open('xb') as stream:
                stream.write(derived_bytes)
        payload = json.loads(manifest.read_text()) if manifest.exists() else dict(schema_version=SCHEMA_VERSION, entries=[])
        if payload.get('schema_version') != SCHEMA_VERSION:
            raise ValueError('Unknown figure-presentation manifest schema')
        entries = payload['entries']
        if entry not in entries:
            entries.append(entry)
            entries.sort(key=lambda item: (item['source'], item['source_sha256'], item['preview']))
            _atomic_json(manifest, payload)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    if source.read_bytes() != source_bytes or svg.read_bytes() != svg_bytes:
        raise RuntimeError('Source figure changed while its presentation was generated')
    return relative_derived


class _SingleSVGImage(HTMLParser):
    """Recognize only a standalone embedded SVG image in a stored HTML output."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.images, self.other = [], False

    def handle_starttag(self, tag, attributes):
        if tag != 'img':
            self.other = True
        else:
            self.images.append(dict(attributes))

    def handle_startendtag(self, tag, attributes):
        self.handle_starttag(tag, attributes)

    def handle_endtag(self, tag):
        self.other = True

    def handle_data(self, data):
        if data.strip():
            self.other = True

    def handle_comment(self, data):
        self.other = True


def _svg_from_html(html):
    parser = _SingleSVGImage()
    parser.feed(html)
    parser.close()
    if parser.other or len(parser.images) != 1:
        return None
    source = parser.images[0].get('src', '')
    prefix = 'data:image/svg+xml;base64,'
    if not source.startswith(prefix):
        return None
    payload = base64.b64decode(re.sub(r'\s+', '', source[len(prefix):]), validate=True)
    return payload.decode('utf-8')


def _png_from_html(html):
    parser = _SingleSVGImage()
    parser.feed(html)
    parser.close()
    if parser.other or len(parser.images) != 1:
        return None
    source = parser.images[0].get('src', '')
    prefix = 'data:image/png;base64,'
    if not source.startswith(prefix):
        return None
    return base64.b64decode(re.sub(r'\s+', '', source[len(prefix):]), validate=True)


def apply_notebook_presentation(cells):
    """Add centered image views while preserving execution content and original SVG."""
    result = deepcopy(cells)
    for original, cell in zip(cells, result):
        patches = []
        previous = {patch['output_index']: patch for patch in
                    original.get('metadata', {}).get('field_figure_presentation', {}).get('images', [])}
        for index, output in enumerate(cell.get('outputs', [])):
            data = output.get('data', {})
            html_origin = None
            if 'image/svg+xml' in data:
                raw_svg = _joined(data['image/svg+xml'])
                view, changes = polish_svg(raw_svg)
                mime, source_bytes, view_bytes = 'image/svg+xml', raw_svg.encode(), view.encode()
            elif 'image/png' in data:
                source_bytes = base64.b64decode(re.sub(r'\s+', '', _joined(data['image/png'])), validate=True)
                mime, view_bytes, changes = 'image/png', source_bytes, []
                registered = registered_figure(mime, source_bytes)
                if registered:
                    view_bytes, change = registered
                    view, edits = polish_svg(view_bytes.decode())
                    mime, view_bytes, changes = 'image/svg+xml', view.encode(), [change] + edits
            elif 'text/html' in data:
                html = _joined(data['text/html'])
                raw_svg = _svg_from_html(html)
                if raw_svg is None:
                    png = _png_from_html(html)
                    if png is None:
                        continue
                    mime, source_bytes, view_bytes, changes = 'image/png', png, png, []
                    registered = registered_figure('image/png', png)
                    if registered:
                        view_bytes, change = registered
                        view, edits = polish_svg(view_bytes.decode())
                        mime, view_bytes, changes = 'image/svg+xml', view.encode(), [change] + edits
                    data['image/png'] = [base64.b64encode(png).decode()]
                    html_origin = dict(original_png_extracted_from_html=True,
                                       original_html_sha256=_sha(html.encode()))
                else:
                    view, changes = polish_svg(raw_svg)
                    mime, source_bytes, view_bytes = 'image/svg+xml', raw_svg.encode(), view.encode()
                    data['image/svg+xml'] = [raw_svg]
                    html_origin = dict(original_svg_extracted_from_html=True,
                                       original_html_sha256=_sha(html.encode()))
            else:
                continue
            url = 'data:' + mime + ';base64,' + base64.b64encode(view_bytes).decode()
            data['text/html'] = [f'<img alt="Tutorial figure" src="{url}" style="{IMAGE_STYLE}">']
            patch = dict(output_index=index, source_mime='image/png' if 'image/png' in data else mime,
                         source_sha256=_sha(source_bytes), view_sha256=_sha(view_bytes),
                         changes=changes, kind='presentation-only', executed=False)
            prior = previous.get(index, {})
            if (html_origin is None and prior.get('original_svg_extracted_from_html') is True
                    and prior.get('source_sha256') == patch['source_sha256']):
                html_origin = {key: prior[key] for key in
                               ['original_svg_extracted_from_html', 'original_html_sha256']}
            if html_origin:
                patch.update(html_origin)
            elif prior.get('original_png_extracted_from_html') and prior.get('source_sha256') == patch['source_sha256']:
                patch.update({key: prior[key] for key in
                              ['original_png_extracted_from_html', 'original_html_sha256']})
            patches.append(patch)
        if patches:
            cell.setdefault('metadata', {})['field_figure_presentation'] = dict(
                policy=POLICY_VERSION, source_code_sha256=_sha(_joined(cell.get('source', '')).encode()),
                execution_count=cell.get('execution_count'), images=patches,
                original_image_mime_preserved=True, original_streams_preserved=True)
        # Only HTML image views, extracted original SVG, and presentation metadata may differ.
        check = deepcopy(cell)
        if 'field_figure_presentation' in original.get('metadata', {}):
            check.setdefault('metadata', {})['field_figure_presentation'] = deepcopy(original['metadata']['field_figure_presentation'])
        else:
            check.get('metadata', {}).pop('field_figure_presentation', None)
        for index, output in enumerate(check.get('outputs', [])):
            if not any(p['output_index'] == index for p in patches):
                continue
            source_data = original['outputs'][index]['data']
            if 'image/svg+xml' not in source_data:
                output['data'].pop('image/svg+xml', None)
            if 'image/png' not in source_data:
                output['data'].pop('image/png', None)
            if 'text/html' in source_data:
                output['data']['text/html'] = deepcopy(source_data['text/html'])
            else:
                output['data'].pop('text/html', None)
        if check != original:
            raise AssertionError('Notebook execution content changed beyond presentation')
    return result
