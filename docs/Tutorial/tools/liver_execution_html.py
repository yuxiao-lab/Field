"""Bind verified liver execution outputs to the tutorial's Python cells."""
import re

from notebook_execution_html import render_notebook_outputs
from sync_tutorial import liver_cell_metadata, restore_liver_execution


def attach_liver_execution(root, tokens, source_text):
    """Attach stored outputs after validating the ordered liver code blocks."""
    codes = re.findall(r'```python\n(.*?)\n```', source_text, re.S)
    fences = [token for token in tokens if token.type == 'fence'
              and token.info.strip().split(maxsplit=1)[:1] == ['python']]
    if len(codes) not in (8, 10) or len(fences) != len(codes):
        raise ValueError('The liver page must contain eight legacy or ten split Python code blocks')
    cells = [dict(cell_type='code', metadata=liver_cell_metadata(index, count=len(codes)),
                  source=code.splitlines(True), execution_count=None, outputs=[])
             for index, code in enumerate(codes)]
    execution = restore_liver_execution(root, cells)
    for token, code, cell in zip(fences, codes, cells):
        if token.content != code + '\n':
            raise ValueError('The liver HTML code differs from the verified tutorial code')
        token.meta['notebook_execution_count'] = cell['execution_count']
        token.meta['notebook_outputs'] = cell['outputs']
        token.meta['notebook_step'] = cell['metadata']['field_step']
    return execution


def render_liver_outputs(outputs, execution_count, *, display_number=None):
    """Render stored liver outputs using the shared notebook presentation."""
    return render_notebook_outputs(outputs, execution_count, display_number=display_number)
