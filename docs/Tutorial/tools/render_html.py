"""Render Field tutorial pages with local navigation and syntax highlighting."""

from html import escape
from html.parser import HTMLParser
from pathlib import Path
import json
import re
from urllib.parse import unquote, urlsplit, urlunsplit

from figure_presentation import file_preview
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import BashLexer, JsonLexer, PythonLexer


ROOT_PAGES = (
    ('INSTALL.html', 'Install Field'),
    ('TUTORIAL.html', 'Mouse embryo · prediction & dynamics'),
    ('LIVER_QUICKSTART.html', 'Modelling liver development: a complete workflow'),
)
HUMAN_PAGES = (
    ('HUMAN_EMBRYO_PREPROCESSING.html', '1. Preprocessing & augmentation'),
    ('HUMAN_EMBRYO_ENCODING.html', '2. Encoding'),
    ('HUMAN_EMBRYO_TRANSPORT.html', '3. U-FGW transport'),
    ('HUMAN_EMBRYO_TRAINING.html', '4. Model training'),
    ('HUMAN_EMBRYO_PREDICTION.html', '5. Independent prediction'),
    ('HUMAN_EMBRYO_EVALUATION.html', '6. Evaluation'),
)


class LocalAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == 'id' and value:
                self.ids.add(value)
        keys = {'a': 'href', 'link': 'href', 'img': 'src', 'script': 'src'}
        for name, value in attrs:
            if name == keys.get(tag) and value:
                self.urls.append(value)


def build_html(root: Path) -> dict:
    sources = sorted(root.glob('*.md'))
    pages = {path.with_suffix('.html').name for path in sources}
    if 'README.html' not in pages:
        raise FileNotFoundError(root / 'README.md')
    pages.add('index.html')
    template = (root / 'assets/page_template.html').read_text(encoding='utf-8')
    if not (root / 'assets/site.css').is_file():
        raise FileNotFoundError(root / 'assets/site.css')

    renderer = MarkdownIt('commonmark', {'html': False}).enable(['table', 'strikethrough'])
    lexers = {'python': PythonLexer, 'bash': BashLexer, 'sh': BashLexer, 'json': JsonLexer}

    def code_block(tokens, index, options, env):
        token = tokens[index]
        content = re.sub(r'^# Field tutorial step: [a-z][a-z0-9_]*\n', '', token.content)
        language = token.info.strip().split(maxsplit=1)[0].lower() if token.info.strip() else ''
        lexer = lexers.get(language)
        rendered = (highlight(content, lexer(), HtmlFormatter(nowrap=True, noclasses=True))
                    if lexer else escape(content))
        if language == 'python':
            from notebook_execution_html import render_notebook_outputs
            count = token.meta.get('notebook_execution_count')
            tutorial_number = token.meta.get('tutorial_input_number')
            visible_number = tutorial_number if tutorial_number is not None else count
            label = f'[{visible_number}]:' if visible_number is not None else '[ ]:'
            count_attribute = str(count) if count is not None else ''
            tutorial_attribute = str(tutorial_number) if tutorial_number is not None else ''
            if tutorial_number is not None:
                prompt_kind = 'tutorial-order'
                recorded = f'recorded execution {count}' if count is not None else 'execution not recorded'
                prompt_aria = f'Tutorial input {tutorial_number}; {recorded}'
            elif count is not None:
                prompt_kind, prompt_aria = 'execution', f'Executed input {count}'
            else:
                prompt_kind, prompt_aria = 'unexecuted', 'Input not executed'
            step = escape(token.meta.get('notebook_step', ''), quote=True)
            output = render_notebook_outputs(token.meta.get('notebook_outputs', []), count,
                                             display_number=tutorial_number)
            return (f'<div class="notebook-cell" data-field-step="{step}" '
                    f'data-execution-count="{count_attribute}" data-prompt-kind="{prompt_kind}" '
                    f'data-tutorial-input-number="{tutorial_attribute}">'
                    '<div class="code-cell notebook-input">'
                    f'<div class="notebook-input-prompt" aria-label="{prompt_aria}">{label}</div>'
                    f'<pre><code>{rendered}</code></pre></div>\n' + output + '</div>\n')
        if language == 'prompt':
            return ('<section class="prompt-card" aria-label="Review prompt">'
                    '<div class="prompt-card-title">Review prompt</div>'
                    f'<pre><code>{rendered}</code></pre></section>\n')
        kind = ' is-output' if language == 'text' else ' is-command'
        return f'<div class="code-cell{kind}"><pre><code>{rendered}</code></pre></div>\n'

    def link_open(tokens, index, options, env):
        token = tokens[index]
        url = token.attrGet('href') or ''
        parts = urlsplit(url)
        if not parts.scheme and not parts.netloc and parts.path.endswith('.md'):
            target = parts.path[:-3] + '.html'
            if target in pages or (root / unquote(target)).is_file():
                token.attrSet('href', urlunsplit((parts.scheme, parts.netloc, target,
                                               parts.query, parts.fragment)))
        return renderer.renderer.renderToken(tokens, index, options, env)

    original_image = renderer.renderer.rules['image']

    def image_view(tokens, index, options, env):
        token = tokens[index]
        source = token.attrGet('src') or ''
        token.attrSet('src', file_preview(root, source))
        return original_image(tokens, index, options, env)

    renderer.renderer.rules['image'] = image_view
    renderer.renderer.rules['fence'] = code_block
    renderer.renderer.rules['code_block'] = code_block
    renderer.renderer.rules['link_open'] = link_open

    def tutorial_cards():
        cards = json.loads((root / 'cards.json').read_text())
        items = []
        for card in cards:
            for key in ('page', 'notebook', 'image'):
                if not (root / card[key]).is_file():
                    raise FileNotFoundError(root / card[key])
            page = escape(card['page'], quote=True)
            image = escape(file_preview(root, card['image']), quote=True)
            items.append(
                '<a class="tutorial-card" href="' + page + '">'
                '<div class="card-image"><img src="' + image + '" alt="'
                + escape(card['title'], quote=True) + '" loading="lazy"></div>'
                '<div class="card-body"><span class="card-label">'
                + escape(card['label']) + '</span><h2>' + escape(card['title'])
                + '</h2><p>' + escape(card['description']) + '</p></div></a>')
        return '<div class="tutorial-cards">' + ''.join(items) + '</div>'

    documents = {}
    for source in sources:
        text = source.read_text(encoding='utf-8')
        source_text = text
        liver = source.name == 'LIVER_QUICKSTART.md'
        mouse = source.name == 'TUTORIAL.md'
        manifest = (root / ('examples/liver_quickstart/execution/latest.json' if liver
                            else 'examples/mouse_prediction/execution/latest.json'))
        from publication_snapshot import manifest_path as publication_manifest
        published = publication_manifest(root, 'liver_quickstart' if liver else 'mouse_prediction')
        if (liver or mouse) and (manifest.is_file() or published.is_file()):
            from sync_tutorial import notebook_markdown
            text = notebook_markdown(text)
        else:
            text = re.sub(r'(?m)^<!-- notebook: runtime-(?:figure|output) -->\n?', '', text)
        tokens = renderer.parse(text)
        if liver:
            from liver_execution_html import attach_liver_execution
            attach_liver_execution(root, tokens, source_text)
        elif mouse:
            from notebook_execution_html import attach_mouse_execution
            attach_mouse_execution(root, tokens, source_text)
        if liver or mouse or source.name.startswith('HUMAN_EMBRYO_'):
            python_fences = [token for token in tokens if token.type == 'fence'
                             and token.info.strip().split(maxsplit=1)[:1] == ['python']]
            for tutorial_number, token in enumerate(python_fences, start=1):
                token.meta['tutorial_input_number'] = tutorial_number
        headings, identifiers = [], set()
        title = source.stem
        for index, token in enumerate(tokens):
            if token.type != 'heading_open':
                continue
            inline = tokens[index + 1]
            label = ''.join(child.content for child in (inline.children or [])
                            if child.type in ('text', 'code_inline')) or inline.content
            base = re.sub(r'[^\w-]+', '-', label.casefold()).strip('-') or 'section'
            anchor, suffix = base, 2
            while anchor in identifiers:
                anchor = f'{base}-{suffix}'
                suffix += 1
            identifiers.add(anchor)
            token.attrSet('id', anchor)
            if token.tag == 'h1':
                title = label
            elif token.tag in ('h2', 'h3'):
                headings.append((token.tag, label, anchor))
        documents[source.with_suffix('.html').name] = dict(
            tokens=tokens, headings=headings, title=title)

    def page_entry(href, label, filename, *, module=False):
        if href not in documents:
            raise FileNotFoundError(root / href)
        current = href == filename
        steps = documents[href]['headings']
        if module:
            steps = [step for step in steps if step[0] == 'h2']
        list_id = 'nav-steps-' + Path(href).stem.lower()
        state = 'true' if current else 'false'
        classes = 'nav-page nav-module' if module else 'nav-page nav-root'
        if current:
            classes += ' is-current is-open'
        expanded = '' if current else ' hidden'
        active = ' aria-current="page"' if current else ''
        children = []
        for level, text, anchor in steps:
            nested = ' nav-step--sub' if level == 'h3' else ''
            target = escape(href + '#' + anchor, quote=True)
            children.append(f'<li class="nav-step{nested}"><a href="{target}">{escape(text)}</a></li>')
        toggle = (f'<button class="nav-toggle" type="button" aria-expanded="{state}" '
                  f'aria-controls="{list_id}" aria-label="Toggle steps: {escape(label, quote=True)}"></button>')
        return (
            f'<div class="{classes}"><div class="nav-page-row">{toggle}'
            f'<a class="nav-page-link" href="{escape(href, quote=True)}"{active}>{escape(label)}</a></div>'
            f'<ul class="nav-steps" id="{list_id}"{expanded}>' + ''.join(children) + '</ul></div>')

    def navigation(filename):
        entries = [page_entry(href, label, filename) for href, label in ROOT_PAGES]
        current = filename in {href for href, _ in HUMAN_PAGES}
        state = 'true' if current else 'false'
        classes = 'nav-branch nav-root is-current is-open' if current else 'nav-branch nav-root'
        hidden = '' if current else ' hidden'
        label = 'Modelling human embryo development'
        entries.append(
            f'<div class="{classes}"><div class="nav-page-row">'
            f'<button class="nav-toggle" type="button" aria-expanded="{state}" '
            f'aria-controls="nav-human-modules" aria-label="Toggle modules: {label}"></button>'
            f'<button class="nav-branch-label" type="button" aria-expanded="{state}" '
            f'aria-controls="nav-human-modules">{label}</button></div>'
            f'<div class="nav-modules" id="nav-human-modules"{hidden}>'
            + ''.join(page_entry(href, text, filename, module=True) for href, text in HUMAN_PAGES)
            + '</div></div>')
        return '<div class="nav-section"><span class="nav-heading">Contents</span>' + ''.join(entries) + '</div>'

    built = []
    # Publish the index after its linked lesson pages exist.
    sources.sort(key=lambda path: path.name == 'README.md')
    for source in sources:
        filename = source.with_suffix('.html').name
        document = documents[filename]
        title = document['title']
        article = renderer.renderer.render(document['tokens'], renderer.options, {})
        if source.name == 'README.md':
            article = renderer.render((root / 'assets/tutorial_intro.md').read_text()) + tutorial_cards()
        classes = ['home-page'] if source.name == 'README.md' else ['tutorial-page']
        if liver or mouse or source.name.startswith('HUMAN_EMBRYO_'):
            classes.append('human-page')
            if source.name == 'HUMAN_EMBRYO_ENCODING.md':
                classes.append('human-encoding-page')
        elif source.name == 'TUTORIAL.md':
            classes.append('mouse-page')
        elif source.name == 'LIVER_QUICKSTART.md':
            classes.append('liver-page')
        page_class = ' class="' + ' '.join(classes) + '"'
        values = {
            'TITLE': escape(title),
            'NAV': navigation(filename),
            'SOURCE': escape(source.name, quote=True),
            'ARTICLE': article,
            'PAGE_CLASS': page_class,
        }
        page = re.sub(r'\{\{(TITLE|NAV|SOURCE|ARTICLE|PAGE_CLASS)\}\}',
                      lambda token: values[token.group(1)], template)
        target = root / filename
        target.write_text(page, encoding='utf-8')
        built.append(target)
        if source.name == 'README.md':
            alias = root / 'index.html'
            alias.write_text(page, encoding='utf-8')
            built.append(alias)

    checked, fragment_count = 0, 0
    parsed = {}
    for page in built:
        parser = LocalAssets()
        parser.feed(page.read_text(encoding='utf-8'))
        parsed[page.resolve()] = parser
    for page in built:
        for url in parsed[page.resolve()].urls:
            parts = urlsplit(url)
            if parts.scheme or parts.netloc:
                continue
            if Path(unquote(parts.path)).is_absolute():
                raise RuntimeError(f'Non-portable document link: {page.name} → {url}')
            target = (page.parent / unquote(parts.path)).resolve() if parts.path else page.resolve()
            if not target.is_file():
                raise RuntimeError(f'Broken local link: {page.name} → {url}')
            if parts.fragment and target in parsed:
                if unquote(parts.fragment) not in parsed[target].ids:
                    raise RuntimeError(f'Broken section link: {page.name} → {url}')
                fragment_count += 1
            checked += 1
    return {'pages': len(built), 'local_links_checked': checked,
            'section_links_checked': fragment_count,
            'template': 'assets/page_template.html', 'stylesheet': 'assets/site.css'}
