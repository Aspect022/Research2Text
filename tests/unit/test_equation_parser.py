"""Equations come from a PDF and a language model. Formulas are read, names and code are not."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from equation_parser import to_sympy


@pytest.mark.parametrize("latex, expected", [
    (r"E = mc^2", "Eq(E, c**2*m)"),
    (r"x_{t+1} = \alpha x_t + (1-\alpha) z_t", "Eq(x_{t+1}, alpha*x_t + z_t*(1 - alpha))"),
    (r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
     "Eq(Attention(Q, K, V), softmax(Q*transpose(K)/sqrt(d_k))*V)"),
    (r"\sigma(x) = \frac{1}{1+e^{-x}}", "Eq(sigma(x), 1/(1 + exp(-x)))"),
    (r"$$\mathcal{L} = \mathcal{L}_{rec} + \lambda \mathcal{L}_{freq}$$", "Eq(L, L_freq*lambda + L_rec)"),
    (r"h_t = LSTM(x_t, h_{t-1})", "Eq(h_t, LSTM(x_t, h_{t-1}))"),
    (r"f = \gamma \odot f + \beta", "Eq(f, beta + hadamard(gamma, f))"),
    ("x**2 + y", "x**2 + y"),
    # a raised label is not a power
    (r"S^{PPR} = \alpha A", "Eq(S^PPR, alpha*A)"),
    (r"h_4 = L_4(f^d_4)", "Eq(h_4, L_4(f_4^d))"),
    (r"\hat{h}^t = \mathrm{MLP}(h^t)", "Eq(h_hat^t, MLP(h^t))"),
    (r"e^{t} = e_s^{t} + 1", "Eq(e^t, e_s^t + 1)"),
    (r"e^t = e^t_s + e^{-x_i}", "Eq(e^t, e_s^t + e**(-x_i))"),
    (r"y = e^{-\gamma \Delta t_i}", "Eq(y, exp(-Deltat_i*gamma))"),
    (r"X_{low} = \mathrm{DCT}^{-1}(Y)", "Eq(X_low, DCT^-1(Y))"),
    (r"y = x^n + \gamma^t", "Eq(y, gamma**t + x**n)"),
    # brackets after a name: arguments, unless they hold a sum
    (r"w_k(t_n) = R_k(t_n) \times C_k(t_n)", "Eq(w_k(t_n), C_k(t_n)*R_k(t_n))"),
    (r"y = R_i(m_i) + a (b + c)", "Eq(y, a*(b + c) + R_i(m_i))"),
    (r"z_t = \tanh(W_z x_t + U_z (r_t \odot h_{t-1}))", "Eq(z_t, tanh(U_z*hadamard(r_t, h_{t-1}) + W_z*x_t))"),
    (r"S = A (D)^{-1}", "Eq(S, A*D**(-1))"),
    # the order of matrices and vectors
    (r"s = w^\top x", "Eq(s, transpose(w)*x)"),
    # shapes and ranges are left out, a second equation and a condition are not
    (r"z = \mathrm{GAP}(X) \in \mathbb{R}^{C \times 1}", "Eq(z, GAP(X))"),
    (r"m_i = L_i(f_i), \quad i = 3, 2, 1", "Eq(m_i, L_i(f_i))"),
    (r"Q = X W_Q, \quad K = X W_K", "(Eq(Q, X*W_Q), Eq(K, X*W_K))"),
    (r"C_k = 1, \quad m \leq N_0", "(Eq(C_k, 1), m <= N_0)"),
])
def test_formulas(latex, expected):
    assert str(to_sympy(latex)) == expected


def test_a_sum_can_be_calculated():
    import sympy
    result = to_sympy(r"L = \frac{1}{N} \sum_{i=1}^{N} |y_i - z_i|").rhs
    y, z = sympy.IndexedBase("y"), sympy.IndexedBase("z")
    values = {y[1]: 1, y[2]: 5, z[1]: 3, z[2]: 4}
    N = next(s for s in result.free_symbols if str(s) == "N")
    assert result.subs(N, 2).doit().subs(values).subs(N, 2) == sympy.Rational(3, 2)


def test_a_sum_over_raised_indices_is_not_a_product():
    assert str(to_sympy(r"L = \sum_{p=1}^{P} \mathcal{L}_{res}^{(p)}")) == "Eq(L, Sum(L_res[p], (p, 1, P)))"
    assert to_sympy(r"L = \sum_{k=1}^{K} w_k(t) \mathcal{L}^{(k)}") is None  # w_k is a different function each time


@pytest.mark.parametrize("text", [
    "Precision", "Recall", "CT-Conv", "Soft-thresholding", "Scaled Dot-Product Attention", "", "x",
    r"x \in \mathbb{R}^{d}", r"\frac{1}{", "y = W x +", "(" * 900,
])
def test_names_and_broken_formulas_are_not_equations(text):
    assert to_sympy(text) is None


def test_text_from_a_paper_is_never_run(tmp_path):
    target = tmp_path / "made.txt"
    for text in (f"open({str(target)!r}, 'w')", f"__import__('pathlib').Path({str(target)!r}).touch()", "().__class__"):
        assert to_sympy(text) is None
    assert not target.exists()


def test_huge_powers_do_not_hang():
    start = time.time()
    assert to_sympy("x = 9^{9^{9^{9}}}") is None
    assert time.time() - start < 2
