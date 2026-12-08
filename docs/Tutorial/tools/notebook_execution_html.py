"""Render saved outputs with tutorial numbering and separate execution provenance."""
import base64
from html import escape
from html.parser import HTMLParser
import json
import re

from figure_presentation import polish_svg
from figure_registry import registered_figure
from output_presentation import present_outputs


def _text(value):
    return ''.join(value) if isinstance(value, list) else str(value)


def _escaped_text(value):
    # Keep recorded carriage returns while separating terminal progress updates visually.
    return re.sub(r'\r(?!\n)', '&#13;<br>', escape(value)).replace('\r', '&#13;')


def _image_uri(mime, value):
    if mime == 'image/svg+xml':
        value, _ = polish_svg(value)
        payload = base64.b64encode(value.encode()).decode()
    elif mime == 'image/png':
        payload = re.sub(r'\s+', '', value)
        content = base64.b64decode(payload, validate=True)
        registered = registered_figure(mime, content)
        if registered:
            return _image_uri('image/svg+xml', registered[0].decode())
    else:
        raise ValueError('Unsupported notebook image MIME type')
    return 'data:' + mime + ';base64,' + payload


def _embedded_image(source):
    match = re.fullmatch(r'data:(image/(?:svg\+xml|png));base64,(.*)', source, re.S)
    if not match:
        raise ValueError('Only embedded PNG and SVG notebook images are supported')
    mime, payload = match.groups()
    if mime == 'image/svg+xml':
        svg = base64.b64decode(re.sub(r'\s+', '', payload), validate=True).decode()
        return _image_uri(mime, svg)
    return _image_uri(mime, payload)


class _StaticOutputHTML(HTMLParser):
    """Retain static tables and embedded figures while excluding executable markup."""
    allowed = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td', 'caption',
               'colgroup', 'col', 'div', 'span', 'p', 'br', 'b', 'strong',
               'em', 'i', 'code', 'pre', 'img'}
    skipped = {'script', 'style', 'iframe', 'object', 'embed', 'noscript'}
    attributes = {'class', 'rowspan', 'colspan', 'scope', 'border'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip, self.image_count, self.table_count = [], 0, 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.skipped:
            self.skip += 1
        if self.skip or tag not in self.allowed:
            return
        if tag == 'img':
            source = dict(attrs).get('src', '')
            image = _embedded_image(source)
            self.parts.append('<img class="notebook-figure" src="' + image
                              + '" alt="Tutorial result" loading="lazy">')
            self.image_count += 1
            return
        if tag == 'table':
            self.table_count += 1
        attributes = ''.join(f' {name}="{escape(value or "", quote=True)}"'
                             for name, value in attrs if name in self.attributes)
        self.parts.append(f'<{tag}{attributes}>')

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in {'img', 'br', 'col'}:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in self.skipped:
            self.skip = max(0, self.skip - 1)
            return
        if not self.skip and tag in self.allowed and tag not in {'br', 'col', 'img'}:
            self.parts.append(f'</{tag}>')

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(_escaped_text(data))


def attach_mouse_execution(root, tokens, source_text):
    """Attach mouse outputs only after matching the stored notebook to every code cell."""
    from sync_tutorial import restore_main_execution
    codes = re.findall(r'```python\n(.*?)\n```', source_text, re.S)
    fences = [token for token in tokens if token.type == 'fence'
              and token.info.strip().split(maxsplit=1)[:1] == ['python']]
    if len(fences) != len(codes):
        raise ValueError('Mouse Python fences do not match the tutorial source')
    cells = []
    for code in codes:
        marker = re.match(r'^# Field tutorial step: ([a-z][a-z0-9_]*)\n', code)
        if marker is None:
            raise ValueError('Each mouse code cell must declare its tutorial step')
        cells.append(dict(cell_type='code', metadata={'field_step': marker.group(1)},
                          source=code[marker.end():].splitlines(True),
                          execution_count=None, outputs=[]))
    execution = restore_main_execution(root, cells)
    for token, code, cell in zip(fences, codes, cells):
        if token.content != code + '\n':
            raise ValueError('Mouse HTML code differs from the verified tutorial code')
        token.meta['notebook_execution_count'] = cell['execution_count']
        token.meta['notebook_outputs'] = cell['outputs']
        token.meta['notebook_step'] = cell['metadata']['field_step']
    return execution


def _preformatted(text, attributes='', *, body=None):
    if not text:
        return ''
    scroll = ' is-scrollable' if len(text.splitlines()) > 16 or len(text) > 2400 else ''
    content = _escaped_text(text) if body is None else body
    return (f'<div class="notebook-output-text{scroll}"{attributes}>'
            '<pre><code>' + content + '</code></pre></div>\n')


def render_notebook_outputs(outputs, execution_count, *, display_number=None):
    """Show one MIME representation per recorded output without rerunning its code."""
    if not outputs:
        return ''
    if type(execution_count) is not int:
        raise ValueError('Recorded outputs must have an actual input execution count')
    if display_number is not None and (type(display_number) is not int or display_number < 1):
        raise ValueError('Tutorial display number must be a positive integer')
    recorded_count = len(outputs)
    outputs = present_outputs(outputs)
    fragments, streams = [], []

    def flush_streams():
        if not streams:
            return
        text = ''.join(_text(output.get('text', '')) for _, output in streams)
        parts = []
        for index, output in streams:
            name = escape(output.get('name', ''), quote=True)
            parts.append(f'<span data-output-index="{index}" data-output-type="stream" '
                         f'data-stream-name="{name}">' + _escaped_text(_text(output.get('text', ''))) + '</span>')
        if text:
            fragments.append(_preformatted(text, body=''.join(parts)))
        streams.clear()

    for index, output in enumerate(outputs):
        kind = output['output_type']
        if kind == 'stream':
            streams.append((index, output))
            continue
        if kind not in ('display_data', 'execute_result'):
            raise ValueError(f'Unsupported execution output: {kind}')
        if kind == 'execute_result' and output.get('execution_count') != execution_count:
            raise ValueError('Result count differs from the input execution count')
        flush_streams()
        attributes = f' data-output-index="{index}" data-output-type="{kind}"'
        data = output.get('data', {})
        image = None
        for mime in ('image/svg+xml', 'image/png'):
            if mime in data:
                image = _image_uri(mime, _text(data[mime]))
                break
        if image:
            image_class = 'notebook-figure combined-result' if output.get('metadata', {}).get('field_display_layout') else 'notebook-figure'
            fragments.append('<div class="notebook-output-figure"' + attributes
                             + '><img class="' + image_class + '" src="' + image
                             + '" alt="Tutorial result" loading="lazy"></div>\n')
        elif 'text/html' in data:
            parser = _StaticOutputHTML()
            parser.feed(_text(data['text/html']))
            parser.close()
            content = ''.join(parser.parts)
            if not content.strip():
                if 'text/plain' not in data:
                    raise ValueError('A recorded HTML output has no supported static content')
                fragments.append(_preformatted(_text(data['text/plain']), attributes))
                continue
            classes = 'notebook-output-html'
            if parser.table_count:
                classes += ' notebook-output-table'
            fragments.append(f'<div class="{classes}"{attributes}>' + content + '</div>\n')
        elif 'text/plain' in data:
            fragments.append(_preformatted(_text(data['text/plain']), attributes))
        elif 'application/json' in data:
            fragments.append(_preformatted(json.dumps(data['application/json'], ensure_ascii=False, indent=2), attributes))
        else:
            raise ValueError('A recorded output has no supported static MIME representation')
    flush_streams()
    shown = execution_count if display_number is None else display_number
    label = f'[{shown}]:'
    tutorial_attribute = str(display_number) if display_number is not None else ''
    aria = (f'Output for tutorial input {display_number}; recorded execution {execution_count}'
            if display_number is not None else f'Output for input {execution_count}')
    return (f'<div class="notebook-output" data-execution-count="{execution_count}" '
            f'data-tutorial-input-number="{tutorial_attribute}" '
            f'data-recorded-output-count="{recorded_count}" data-output-view="compact-portable">'
            '<div class="notebook-output-prompt" aria-label="'
            + escape(aria, quote=True) + '">' + label + '</div>'
            '<div class="notebook-output-body">' + ''.join(fragments) + '</div></div>\n')
