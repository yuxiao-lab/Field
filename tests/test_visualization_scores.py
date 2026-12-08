import copy
import json
import pytest
from pathlib import Path
import xml.etree.ElementTree as ET

from field.visualization import plot_nine_metric_scores


@pytest.mark.parametrize('legacy', [True, False])
def test_nine_metric_svg_keeps_editable_labels(tmp_path, legacy):
    fixture = Path(__file__).parent / 'fixtures/evaluation_synthetic.json'
    score = json.loads(fixture.read_text())['expected']
    if not legacy:
        aliases = {'MMD': 'MMDS', 'SDD': 'SDDS', 'TSR': 'TSRS'}
        score['scores'] = {aliases.get(k, k): v for k, v in score['scores'].items()}
    before = copy.deepcopy(score)
    path = plot_nine_metric_scores(score, tmp_path / 'scores.svg')
    texts = [''.join(node.itertext()) for node in ET.parse(path).getroot().iter('{http://www.w3.org/2000/svg}text')]
    assert {'Overall', 'DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS'}.issubset(texts)
    assert not {'MMD', 'SDD', 'TSR'} & set(texts)
    assert score == before


def test_score_plot_rejects_conflicting_old_and_new_names(tmp_path):
    fixture = Path(__file__).parent / 'fixtures/evaluation_synthetic.json'
    score = json.loads(fixture.read_text())['expected']
    score['scores']['MMDS'] = .123
    with pytest.raises(ValueError, match='Conflicting score aliases'):
        plot_nine_metric_scores(score, tmp_path/'scores.svg')
    assert not (tmp_path/'scores.svg').exists()
