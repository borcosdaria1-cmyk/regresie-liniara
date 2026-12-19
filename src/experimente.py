"""Experimente numerice pentru raport. Rulare:  python -m src.experimente"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .regresie import (cmmp_ecuatii_normale, cmmp_qr, cmmp_svd,
                       matrice_vandermonde, r_patrat, reziduu)

OUT = pathlib.Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def exp1_regresie_polinomiala():
    """Ajustare polinomială de grad 3 pe date zgomotoase."""
    t = np.sort(rng.uniform(-1, 1, 60))
    coef_adev = np.array([0.5, -1.0, 0.0, 2.0])  # 0.5 - t + 2 t^3
    y = matrice_vandermonde(t, 3) @ coef_adev + 0.15 * rng.normal(size=t.size)
    A = matrice_vandermonde(t, 3)
    x = cmmp_qr(A, y)
    r = reziduu(A, y, x)
    print("== Experiment 1: regresie polinomială (grad 3) ==")
    print("coeficienți adevărați :", coef_adev)
    print("coeficienți estimați  :", np.round(x, 4))
    print(f"||A^T r||_inf = {np.abs(A.T @ r).max():.2e}   (ortogonalitate reziduu)")
    print(f"R^2 = {r_patrat(A, y, x):.4f}")

    tt = np.linspace(-1, 1, 400)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.scatter(t, y, s=14, color="tab:gray", label="date (cu zgomot)")
    ax.plot(tt, matrice_vandermonde(tt, 3) @ x, color="tab:red", lw=2,
            label="ajustare CMMP (grad 3)")
    ax.plot(tt, matrice_vandermonde(tt, 3) @ coef_adev, "k--", lw=1,
            label="funcția adevărată")
    ax.set_xlabel("t"); ax.set_ylabel("y"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "ajustare_polinomiala.png", dpi=200)
    plt.close(fig)


def exp2_conditionare():
    """Ecuații normale vs QR vs SVD pe matrici Vandermonde prost condiționate."""
    print("\n== Experiment 2: stabilitate numerică ==")
    t = np.linspace(0, 1, 100)
    grade = list(range(2, 14))
    err = {"ecuații normale": [], "QR": [], "SVD": []}
    conds = []
    for g in grade:
        A = matrice_vandermonde(t, g)
        x_adev = np.ones(g + 1)
        b = A @ x_adev  # sistem consistent: soluția exactă este cunoscută
        conds.append(np.linalg.cond(A))
        for nume, f in (("ecuații normale", cmmp_ecuatii_normale),
                        ("QR", cmmp_qr), ("SVD", cmmp_svd)):
            try:
                e = np.linalg.norm(f(A, b) - x_adev) / np.linalg.norm(x_adev)
            except np.linalg.LinAlgError:
                e = np.nan
            err[nume].append(e)
    print(f"{'grad':>4} {'cond(A)':>10} {'ec.normale':>12} {'QR':>10} {'SVD':>10}")
    for i, g in enumerate(grade):
        print(f"{g:>4} {conds[i]:>10.2e} {err['ecuații normale'][i]:>12.2e} "
              f"{err['QR'][i]:>10.2e} {err['SVD'][i]:>10.2e}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for nume, c in zip(err, ("tab:red", "tab:blue", "tab:green")):
        ax.semilogy(grade, err[nume], "o-", color=c, label=nume)
    ax.set_xlabel("gradul polinomului"); ax.set_ylabel("eroare relativă")
    ax.legend(); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(OUT / "stabilitate_numerica.png", dpi=200)
    plt.close(fig)


def exp3_regresie_multipla():
    """Regresie liniară multiplă pe date sintetice (m=500, n=5)."""
    print("\n== Experiment 3: regresie multiplă ==")
    m, n = 500, 5
    X = rng.normal(size=(m, n))
    A = np.hstack([np.ones((m, 1)), X])  # termen liber
    beta = np.array([2.0, 1.5, -0.7, 0.0, 3.2, -1.1])
    y = A @ beta + 0.5 * rng.normal(size=m)
    for nume, f in (("ecuații normale", cmmp_ecuatii_normale),
                    ("QR", cmmp_qr), ("SVD", cmmp_svd)):
        x = f(A, y)
        print(f"{nume:>16}: ||x - beta|| = {np.linalg.norm(x - beta):.4f}, "
              f"R^2 = {r_patrat(A, y, x):.4f}")
    x_ref = np.linalg.lstsq(A, y, rcond=None)[0]
    print("diferență max față de numpy.linalg.lstsq (QR):",
          f"{np.abs(cmmp_qr(A, y) - x_ref).max():.2e}")


if __name__ == "__main__":
    exp1_regresie_polinomiala()
    exp2_conditionare()
    exp3_regresie_multipla()
    print(f"\nGraficele au fost salvate în: {OUT}")
