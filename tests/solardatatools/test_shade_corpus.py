"""Corpus access and class-specific PCA for shade analysis."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("first_use", ["attribute", "parameters"])
def test_corpus_loaded_once_on_demand(first_use):
    # The main pytest process may have already imported SDT and used the corpus.
    subprocess.run(
        [sys.executable, "-m", __name__, first_use],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


def _check_corpus_access(first_use):
    opens = []

    def record_open(event, args):
        if event == "open" and str(args[0]).endswith("transformed_data_corpus.zip"):
            opens.append(args[0])

    sys.addaudithook(record_open)
    import_module("solardatatools")
    assert not opens, "Package import opened the shading corpus"

    from solardatatools.algorithms import shade
    from tests.solardatatools.test_shade_coverage import _march_analysis

    assert "DATA_CORPUS" in dir(shade)
    assert "DATA_CORPUS" in shade.__all__
    _march_analysis()
    assert not opens, "A default shade fit opened the shading corpus"

    if first_use == "attribute":
        corpus = shade.DATA_CORPUS
        assert len(opens) == 1
        shade.make_class_parameters()
    else:
        shade.make_class_parameters()
        assert len(opens) == 1
        corpus = shade.DATA_CORPUS

    from solardatatools.algorithms.shade import DATA_CORPUS

    assert DATA_CORPUS is corpus is shade.DATA_CORPUS
    assert corpus.index.names == ["label", "az", "tl", "delta"]
    shade.make_class_parameters(az_min=150, az_max=210)
    assert len(opens) == 1, "Repeated access reopened the corpus"


@pytest.mark.parametrize("filtered", [False, True], ids=["full", "south-facing"])
def test_class_parameters_match_corpus_pca(filtered):
    from solardatatools.algorithms import shade

    if filtered:
        params = shade.make_class_parameters(
            az_min=150, az_max=210, tl_min=15, tl_max=45, rank=4
        )
        corpus = shade.DATA_CORPUS
        az = corpus.index.get_level_values("az")
        tl = corpus.index.get_level_values("tl")
        samples = corpus.loc[(150 <= az) & (az <= 210) & (15 <= tl) & (tl <= 45)]
        rank = 4
    else:
        params = shade.make_class_parameters()
        samples = shade.DATA_CORPUS
        rank = 6

    np.testing.assert_allclose(params["mu"], samples.mean(axis=0))
    covariance = np.cov(samples, rowvar=False, ddof=0)
    leading = np.linalg.eigvalsh(covariance)[::-1][:rank]
    np.testing.assert_allclose(params["lambd"], leading)
    # Orthonormal eigenpairs identify the principal subspace up to signs.
    q = params["q_mat"]
    np.testing.assert_allclose(q.T @ q, np.eye(rank), atol=1e-12)
    np.testing.assert_allclose(covariance @ q, q * leading, atol=1e-12)


if __name__ == "__main__":
    _check_corpus_access(sys.argv[1])
