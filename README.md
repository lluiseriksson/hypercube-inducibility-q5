# Exact Resolution of $\lambda(W_5, 3) = \frac{1}{3}$ and Certified Full-$Q_5$ Bounds for All Four Remaining Open $Q_2/Q_3$ Hypercube Inducibility and Statistics Problems

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**License:** MIT

## Main Certified Results

Of the $4$ configurations in $Q_2$ and $14$ configurations in $Q_3$ (up to $\mathrm{Aut}(Q_d)$ and complementation), Goldwasser–Hansen (*J. Graph Theory* 105 (2024), 501–522) and Bodnár–Pikhurko (`arXiv:2503.03408`, 2025) resolved $14$ exactly, leaving **four open problems** ($W_5$, $Z_2 = \lambda(2,1)$, $W_3 = \lambda(3,1)$, and $W_4$). Using an exact full-$Q_5$ flag-algebra hierarchy with a vertex-count-coupled two-tier opposite-pair Case-2 reduction, we resolve **$W_5$ exactly with zero epsilon** and establish substantial new certified records on all three remaining open problems:

| Target | Meaning | Lower bound | Prior $Q_4$ record | **Our Certified Full-$Q_5$ Bound** | Gap closed | Certificate |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **$W_5$** | Induced $P_3 = \{000,001,010\} \subseteq Q_3$ | $\mathbf{1/3}$ | $0.33339832$ | **$\mathbf{\lambda(W_5, 3) = 1/3}$ (EXACT)** | **100.00%** | `certs/cert_w5_exact_1_3.json` (78.5 KB) |
| **$Z_2$** | Single vertex $\{(0,0)\} \subseteq Q_2$ ($=\lambda(2,1)$) | $2/3$ | $24/35 \approx 0.685714$ | **$\le 8{,}463{,}581/12{,}500{,}000 = 0.67708648$** | **45.30%** | `certs/cert_z2_q5.json` (82.4 KB) |
| **$W_3$** | Single vertex $\{000\} \subseteq Q_3$ ($=\lambda(3,1)$) | $1/2$ | $0.61004261$ | **$\le 29{,}233{,}361/50{,}000{,}000 = 0.58466722 < 3/5$** | **23.06%** | `certs/cert_w3_q5.json` (33.3 KB) |
| **$W_4$** | Single edge $\{000,001\} \subseteq Q_3$ | $8/27$ | $32/105 \approx 0.304762$ | **$\le 6{,}056{,}767/20{,}000{,}000 = 0.30283835$** | **22.72%** | `certs/cert_w4_q5.json` (31.9 KB) |

### Structural Discovery: The $2^{\Theta(n^2)}$ Super-Twisted Extremal Family for $W_5$

We show that $W_5$ admits an exponentially large ($2^{\Theta(n^2)}$) family of non-isomorphic asymptotically extremal subsets: partitioning $[n] = A \cup B$ with $|A| = \lfloor n/2 \rfloor$, on every consecutive pair of Hamming layers (`b`-strip) $k$ with $|v_B| \in \{3k, 3k+1\}$, one may independently choose any bitmask $m_k \in \{0,1\}^{|A|}$ and shift $c_k \in \mathbb{Z}_3$ and include $v = (v_A, v_B)$ iff $(|v_A \oplus m_k| + c_k) \bmod 3 \in \{0, 1\}$, setting $|v_B| \equiv 2 \pmod 3$ to $0$. Every member achieves exact asymptotic $W_5$-density $\frac{1}{3}$ (and $\frac{4}{3}p(1-p)$ for split ratio $p = |A|/n$). Its exact $Q_5$ Case-1 support consists of **66** orbits spanning **21** $Q_4$-classes. Projecting onto the exact rational nullspace of this super-twisted family yields a strictly interior exact rational $L D L^\top$ certificate (`27/27` reduced blocks strictly positive definite) proving:
- Exact equality $\Psi(G_5) = \frac{1}{3}$ on all **66/66** super-twisted Case-1 orbits,
- Strict stability margin $\Psi(G_5) \le \frac{1}{3} - 0.003402$ on all **40,681/40,681** non-extremal Case-1 orbits, and
- Strict Case-2 margin $\le \frac{1}{3} - 0.003332$ on all Case-2 configurations.

## Independent Verification (~15 seconds total, zero floats, pure Python stdlib + Lean 4.31.0)

```bash
python3 verify/verify_zero_float.py
python3 verify/verify_cross_and_invariance.py
```

And Lean 4.31.0 formalization (`31` theorems, `0 sorry`, `0 admit`, `0 native_decide`, standard axioms only):

```bash
lake exe cache get
lake build HypercubeInducibilityQ5
lake env lean CheckAxioms.lean
```
