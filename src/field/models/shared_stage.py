"""V68 with Test11-style stage parameter sharing; all other branches unchanged."""

from .spatial_v2 import DecoupledSpatialFlowModel


class SharedStageFlowModel(DecoupledSpatialFlowModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Both state-dict keys remain available for the locked V68 evaluator.
        self.gene_stage_embedding = self.stage_embedding

