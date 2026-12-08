"""Prevent misleading developmental plots when summary counts or axes are invalid."""
import pandas as pd
import pytest
from field.visualization import plot_state_transitions, plot_gene_expression_trajectories


def test_state_transitions_reject_nonconserved_parent_counts(tmp_path):
    nodes = pd.DataFrame([
        ['source', 11.5, 'A', 5, 5], ['source', 11.5, 'B', 0, 5],
        ['source', 12.5, 'A', 2, 5], ['source', 12.5, 'B', 3, 5],
    ], columns=['origin', 'age', 'tissue', 'n', 'cohort_n'])
    edges = pd.DataFrame([
        ['source', 11.5, 12.5, 'A', 'A', 2],
        ['source', 11.5, 12.5, 'A', 'B', 2],
    ], columns=['origin', 'age_from', 'age_to', 'type_from', 'type_to', 'n'])
    output = tmp_path / 'transitions.svg'
    with pytest.raises(ValueError, match='marginals'):
        plot_state_transitions(nodes, edges, output, palette={'A': 'blue', 'B': 'red'})
    assert not output.exists()


def test_gene_trajectories_reject_silent_axis_clipping(tmp_path):
    data = pd.DataFrame([
        ['Dermomyotome_origin', 'Ttn', 'observed_source', 11.5, 1.5],
        ['Dermomyotome_origin', 'Ttn', 'predicted', 12.5, 3.0],
    ], columns=['scope', 'gene', 'role', 'age', 'mean_log1p_cp10k'])
    output = tmp_path / 'expression.svg'
    with pytest.raises(ValueError, match='plot range'):
        plot_gene_expression_trajectories(data, output, genes=['Ttn'])
    assert not output.exists()
