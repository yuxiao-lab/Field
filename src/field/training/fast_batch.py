"""Compatibility exports for the sparse decoder batch preparer."""
from .batching import (
    SparseBatchPreparer as FastBatchPreparer,
    SparsePreloadedSectionReader as PreloadedSectionReader,
    build_section_metadata,
    original_cpu_batch,
    read_expression,
    sparse_expression_block,
)

__all__ = ['PreloadedSectionReader', 'FastBatchPreparer', 'build_section_metadata',
           'original_cpu_batch', 'read_expression', 'sparse_expression_block']
