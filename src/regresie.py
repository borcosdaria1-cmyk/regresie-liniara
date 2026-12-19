"""Regresie liniară prin metoda celor mai mici pătrate (CMMP).

Se rezolvă problema  min_x ||A x - b||_2^2  cu A in R^{m x n}, m >= n, prin trei
metode, toate legate de rezultatele din raportul teoretic (raport/raport.pdf):

  1. ecuațiile normale   A^T A x = A^T b            (Teorema 2)
  2. factorizarea QR     A = QR  =>  R x = Q^T b    (Teorema 3)
  3. SVD / pseudoinversă A = U S V^T => x = V S^+ U^T b   (Teorema 4)

Funcțiile folosesc doar numpy.linalg pentru factorizări de bază (QR, SVD, solve
triunghiular/general); rezolvarea CMMP în sine este implementată aici.
"""
from __future__ import annotations

import numpy as np


def matrice_vandermonde(t: np.ndarray, grad: int) -> np.ndarray:
    """Matricea de proiectare pentru regresie polinomială: A[i, j] = t_i^j."""
    return np.vander(np.asarray(t, dtype=float), N=grad + 1, increasing=True)


def cmmp_ecuatii_normale(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rezolvă A^T A x = A^T b. Necesită rang(A) = n (A^T A inversabilă)."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ b)


def cmmp_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rezolvă CMMP prin QR redusă: A = QR, apoi R x = Q^T b (rang(A) = n)."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    Q, R = np.linalg.qr(A, mode="reduced")
    y = Q.T @ b
    n = R.shape[0]
    x = np.zeros(n)
    # substituție inversă (R este superior triunghiulară)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def cmmp_svd(A: np.ndarray, b: np.ndarray, tol: float | None = None) -> np.ndarray:
    """Soluția de normă minimă prin pseudoinversă: x = V S^+ U^T b.

    Funcționează și când A nu are rang maxim. Valorile singulare mai mici decât
    `tol` sunt considerate nule (implicit max(m, n) * eps * sigma_max).
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if tol is None:
        tol = max(A.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    s_inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    return Vt.T @ (s_inv * (U.T @ b))


def reziduu(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """r = b - A x."""
    return np.asarray(b, dtype=float) - np.asarray(A, dtype=float) @ x


def r_patrat(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    """Coeficientul de determinare R^2 = 1 - ||r||^2 / ||b - mean(b)||^2."""
    r = reziduu(A, b, x)
    b = np.asarray(b, dtype=float)
    return 1.0 - float(r @ r) / float(((b - b.mean()) ** 2).sum())
