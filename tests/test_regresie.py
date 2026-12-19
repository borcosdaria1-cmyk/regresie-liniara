import numpy as np
import pytest

from src.regresie import (cmmp_ecuatii_normale, cmmp_qr, cmmp_svd,
                          matrice_vandermonde, reziduu)

rng = np.random.default_rng(0)


@pytest.fixture
def problema():
    A = rng.normal(size=(50, 4))
    x_adev = np.array([1.0, -2.0, 0.5, 3.0])
    b = A @ x_adev + 0.05 * rng.normal(size=50)
    return A, b


def test_metodele_coincid_cu_numpy(problema):
    A, b = problema
    ref = np.linalg.lstsq(A, b, rcond=None)[0]
    for f in (cmmp_ecuatii_normale, cmmp_qr, cmmp_svd):
        assert np.allclose(f(A, b), ref, atol=1e-10)


def test_reziduul_ortogonal_pe_coloane(problema):
    """Teorema 2: A^T r = 0 în punctul de minim."""
    A, b = problema
    r = reziduu(A, b, cmmp_qr(A, b))
    assert np.allclose(A.T @ r, 0, atol=1e-10)


def test_sistem_consistent_da_solutie_exacta():
    A = rng.normal(size=(10, 3))
    x = np.array([2.0, -1.0, 4.0])
    assert np.allclose(cmmp_qr(A, A @ x), x)


def test_svd_norma_minima_cand_rang_deficitar():
    A = rng.normal(size=(20, 3))
    A = np.hstack([A, A[:, :1]])  # coloana a 4-a = prima -> rang 3
    b = rng.normal(size=20)
    x = cmmp_svd(A, b)
    ref = np.linalg.pinv(A) @ b
    assert np.allclose(x, ref, atol=1e-10)
    # soluția de normă minimă are componente egale pe coloanele duplicate
    assert np.isclose(x[0], x[3])


def test_vandermonde_forma():
    V = matrice_vandermonde(np.array([1.0, 2.0, 3.0]), 2)
    assert np.array_equal(V, [[1, 1, 1], [1, 2, 4], [1, 3, 9]])
