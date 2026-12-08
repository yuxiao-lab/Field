"""Regression tests for QC validation and recoverable output failures."""

from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from field.data_preprocessing import qc


@pytest.mark.parametrize("parameter", ["min_genes", "min_cells"])
@pytest.mark.parametrize("value", [True, False])
def test_qc_rejects_boolean_thresholds_before_reading(tmp_path, parameter, value):
    with pytest.raises(TypeError, match="integers"):
        qc.filter_source(
            tmp_path / "missing.h5ad", tmp_path / "qc.h5ad", **{parameter: value}
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["metadata_write", "metadata_publish", "metadata_race"])
def test_qc_output_failure_is_recoverable(tmp_path, monkeypatch, failure):
    source = tmp_path / "raw.h5ad"
    output = tmp_path / "qc.h5ad"
    metadata = output.with_suffix(".qc.json")
    ad.AnnData(np.ones((2, 2))).write_h5ad(source)
    original_bytes = source.read_bytes()
    real_write = Path.write_text
    real_link = qc.os.link

    def failing_write(path, *args, **kwargs):
        if path.name.endswith(".qc.json"):
            raise OSError("metadata write failure")
        return real_write(path, *args, **kwargs)

    def failing_link(src, dst, *args, **kwargs):
        if Path(dst) == metadata:
            if failure == "metadata_race":
                metadata.write_text("existing audit")
            else:
                raise OSError("metadata publication failure")
        return real_link(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        if failure == "metadata_write":
            patch.setattr(Path, "write_text", failing_write)
        else:
            patch.setattr(qc.os, "link", failing_link)
        with pytest.raises(OSError):
            qc.filter_source(source, output, min_genes=1, min_cells=1)

    assert not output.exists()
    assert not list(tmp_path.glob(".source-qc-*"))
    assert source.read_bytes() == original_bytes
    if failure == "metadata_race":
        assert metadata.read_text() == "existing audit"
        with pytest.raises(FileExistsError):
            qc.filter_source(source, output, min_genes=1, min_cells=1)
    else:
        assert not metadata.exists()
        qc.filter_source(source, output, min_genes=1, min_cells=1)
        assert ad.read_h5ad(output).shape == (2, 2)
        assert metadata.exists()


def test_qc_keeps_competing_h5ad_on_publication_conflict(tmp_path, monkeypatch):
    source = tmp_path / "raw.h5ad"
    output = tmp_path / "qc.h5ad"
    ad.AnnData(np.ones((2, 2))).write_h5ad(source)
    real_link = qc.os.link

    def competing_link(src, dst, *args, **kwargs):
        if Path(dst) == output:
            output.write_bytes(b"competing output")
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(qc.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        qc.filter_source(source, output, min_genes=1, min_cells=1)
    assert output.read_bytes() == b"competing output"
    assert not output.with_suffix(".qc.json").exists()
    assert not list(tmp_path.glob(".source-qc-*"))
