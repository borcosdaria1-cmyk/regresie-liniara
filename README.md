# Regresie liniară prin metoda celor mai mici pătrate

Proiect de algebră liniară aplicată. Problema `min ||Ax - b||²` este rezolvată prin
trei metode (ecuații normale, factorizare QR, SVD / pseudoinversă) și comparată
numeric. Fundamentarea teoretică (definiții, teoreme, demonstrații) se află în
[`raport/raport.pdf`](raport/raport.pdf).

## Structură

```
src/regresie.py        # cele trei metode CMMP + utilitare (Vandermonde, R^2)
src/experimente.py     # experimentele din raport (generează graficele)
tests/                 # teste automate (pytest)
results/               # grafice și rezultatele numerice (rezultate.txt)
raport/raport.tex|pdf  # raportul teoretic (3–4 pagini)
```

## Rulare

```bash
pip install -r requirements.txt
python -m pytest -q            # teste
python -m src.experimente      # experimente; graficele merg în results/
```

## Rezultate pe scurt

- Soluția CMMP este proiecția ortogonală a lui `b` pe spațiul coloanelor lui `A`;
  reziduul verifică `Aᵀr = 0` (≈ 1e-15 în experimente).
- Ecuațiile normale ridică la pătrat numărul de condiționare, `cond(AᵀA) = cond(A)²`,
  și pierd precizia pentru matrici prost condiționate; QR și SVD rămân stabile.
- SVD dă soluția de normă minimă și când `A` nu are rang maxim.

## Raportul (LaTeX)

Numele autorului și linkul repository-ului se modifică în primele linii din
`raport/raport.tex` (`\autor`, `\repo`); recompilare: `cd raport && latexmk -pdf raport.tex`.

## Bibliografie

Strang, *Introduction to Linear Algebra*; Golub & Van Loan, *Matrix Computations*;
Trefethen & Bau, *Numerical Linear Algebra*.
