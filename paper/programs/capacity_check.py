"""Finite checks for the paper "How much can local noisy matter remember? A separator bound for classical and quantum
memories".

Run:  python -I -B capacity_check.py      (Python 3.8 or later, standard library only)

Most checks compare two implementations (engines A and B) by assertion, and the program stops with an error if a
check fails. The comparisons are of different kinds, as the output says: two computations of the same exact quantity;
a builder and a separate validator; an exact value against an upper bound; or a single exhaustive enumeration. The two
implementations of a check share the model's inputs (chains, codes, layouts). Arithmetic is exact (integers and
fractions) except: the mutual informations and capacities of [1], printed as "float"; the logarithms printed as
"float" in [3] and the floating-point starting point of the dyadic bracket there; and engine B of the union-bound
check in [6], which uses log-gamma. Random instances come from a fixed seed, so the output is the same on every run.
The checks concern small instances: they test finite inequalities used in the proofs, not the asymptotic statements.

 [1] The rank lemma on random channels, and the signed-truncation example.
 [2] The comparison I - K*K >= theta (I - G) on small exact chains; its failure without conditionally independent
     writes; the nonnormal two-site example.
 [3] Cell Poincare constants from exact splice ratios, the skeleton-orthogonal inequality, and the number of slow
     singular values against q^|S|.
 [4] Cell and band geometry of the skeleton.
 [5] The static sweep below the energy barrier, and the repeated-check example.
 [6] Shell and routing arithmetic of the tightness construction.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Fr
from itertools import permutations, product
import math
import random

RNG = random.Random(20261209)


def yes(b):
    return "yes" if b else "no"


# ---------------------------------------------------------------------------------------------------------------------
# Exact linear algebra
# ---------------------------------------------------------------------------------------------------------------------
def rank_exact(rows):
    """Rank of a rational matrix by Gauss-Jordan elimination."""
    A = [[Fr(v) for v in r] for r in rows]
    nr, nc = len(A), len(A[0])
    r = 0
    for c in range(nc):
        piv = next((i for i in range(r, nr) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(nr):
            if i != r and A[i][c] != 0:
                f = A[i][c] / A[r][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        r += 1
        if r == nr:
            break
    return r


def inertia_ldl(A):
    """Engine A for inertia: symmetric elimination with 1x1 pivots, and 2x2 pivots when every remaining diagonal entry
    vanishes. Returns (positive, zero, negative) by Sylvester's law of inertia."""
    A = [row[:] for row in A]
    idx = list(range(len(A)))
    pos = neg = zero = 0
    while idx:
        piv = next((i for i in idx if A[i][i] != 0), None)
        if piv is not None:
            d = A[piv][piv]
            if d > 0:
                pos += 1
            else:
                neg += 1
            rest = [i for i in idx if i != piv]
            row = A[piv]
            nz = [j for j in rest if row[j] != 0]
            for i in nz:
                f = row[i] / d
                Ai = A[i]
                for j in nz:
                    Ai[j] -= f * row[j]
            idx = rest
            continue
        pair = next(((i, j) for i in idx for j in idx if i < j and A[i][j] != 0), None)
        if pair is None:
            zero += len(idx)
            break
        i0, j0 = pair
        pos += 1
        neg += 1
        c = A[i0][j0]
        a, b = A[i0], A[j0]
        rest = [i for i in idx if i not in pair]
        for i in rest:
            for j in rest:
                if a[i] != 0 or b[i] != 0:
                    A[i][j] -= (a[i] * b[j] + b[i] * a[j]) / c
        idx = rest
    return pos, zero, neg


def is_psd(A):
    return inertia_ldl(A)[2] == 0


def inertia_jacobi(A, rng):
    """Engine B for inertia of a nonsingular symmetric rational matrix: scale to integers, apply a random integer
    congruence P^T A P, compute all leading principal minors by fraction-free (Bareiss) elimination, and count sign
    changes (Jacobi's rule). Retries with a new congruence if a leading minor vanishes."""
    n = len(A)
    den = 1
    for row in A:
        for v in row:
            den = den * v.denominator // math.gcd(den, v.denominator)
    M = [[int(v * den) for v in row] for row in A]
    for _ in range(50):
        P = [[rng.randint(-2, 2) + (3 if i == j else 0) for j in range(n)] for i in range(n)]
        MP = [[sum(M[i][k] * P[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        C = [[sum(P[k][i] * MP[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        minors, prev, ok = [], 1, True
        W = [row[:] for row in C]
        for k in range(n):
            if W[k][k] == 0:
                ok = False
                break
            minors.append(W[k][k])
            for i in range(k + 1, n):
                for j in range(k + 1, n):
                    W[i][j] = (W[i][j] * W[k][k] - W[i][k] * W[k][j]) // prev
            prev = W[k][k]
        if not ok:
            continue
        signs = [1] + [1 if m > 0 else -1 for m in minors]
        neg = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
        return n - neg, 0, neg
    raise AssertionError("no congruence with nonzero leading minors found")


def mat_mul(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def det_exact(A):
    A = [[Fr(v) for v in r] for r in A]
    n, d = len(A), Fr(1)
    for c in range(n):
        piv = next((i for i in range(c, n) if A[i][c] != 0), None)
        if piv is None:
            return Fr(0)
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
            d = -d
        d *= A[c][c]
        for i in range(c + 1, n):
            if A[i][c] != 0:
                f = A[i][c] / A[c][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[c])]
    return d


# ---------------------------------------------------------------------------------------------------------------------
# [1] The rank lemma
# ---------------------------------------------------------------------------------------------------------------------
def entropy_term(p, q):
    return p * math.log(p / q) if p > 0 else 0.0


def low_rank_channel(m, ny, nx):
    """Rows u0 (1 + t h) with h in an (m-1)-dimensional space of u0-mean-zero vectors, pushed to the boundary of
    positivity, so the rows span at most m dimensions but need not be mixtures of m fixed rows."""
    u0 = [Fr(RNG.randint(1, 6)) for _ in range(ny)]
    s = sum(u0)
    u0 = [v / s for v in u0]
    g = []
    for _ in range(m - 1):
        v = [Fr(RNG.randint(-5, 5)) for _ in range(ny)]
        mean = sum(a * b for a, b in zip(u0, v))
        g.append([a - mean for a in v])
    rows = []
    while len(rows) < nx:
        c = [RNG.randint(-4, 4) for _ in range(m - 1)]
        h = [sum(c[j] * g[j][y] for j in range(m - 1)) for y in range(ny)]
        if min(h) >= 0:
            continue
        t = -1 / min(h)
        rows.append([u0[y] * (1 + t * h[y]) for y in range(ny)])
    return rows


def rank_lemma_engines(p, V):
    ny = len(V[0])
    u = [sum(p[x] * V[x][y] for x in range(len(p))) for y in range(ny)]
    keep = [y for y in range(ny) if u[y] > 0]
    # Engine A: squared Frobenius norm of M = sqrt(p) V / sqrt(u)
    frob = sum(p[x] * V[x][y] ** 2 / u[y] for x in range(len(p)) for y in keep)
    # Engine B: the backward channel B = (input -> output -> input), similar to M M^T
    B = [[sum(V[x][y] * p[x2] * V[x2][y] / u[y] for y in keep) for x2 in range(len(p))] for x in range(len(p))]
    stochastic = all(sum(row) == 1 for row in B) and all(v >= 0 for row in B for v in row)
    trB = sum(B[i][i] for i in range(len(p)))
    trB2 = sum(B[i][j] * B[j][i] for i in range(len(p)) for j in range(len(p)))
    info = sum(float(p[x]) * entropy_term(float(V[x][y]), float(u[y])) for x in range(len(p)) for y in keep)
    return frob, B, stochastic, trB, trB2, info


def blahut_arimoto(V, iters=3000):
    nx, ny = len(V), len(V[0])
    W = [[float(v) for v in row] for row in V]
    p = [1.0 / nx] * nx
    for _ in range(iters):
        u = [sum(p[x] * W[x][y] for x in range(nx)) for y in range(ny)]
        D = [sum(entropy_term(W[x][y], u[y]) for y in range(ny) if u[y] > 0) for x in range(nx)]
        w = [p[x] * math.exp(D[x]) for x in range(nx)]
        s = sum(w)
        p = [v / s for v in w]
    u = [sum(p[x] * W[x][y] for x in range(nx)) for y in range(ny)]
    return sum(p[x] * entropy_term(W[x][y], u[y]) for x in range(nx) for y in range(ny) if u[y] > 0)


def section_rank_lemma():
    print("[1] Rank lemma: I(X;Y) <= log ||M||_F^2 <= log rank V")
    cases = 0
    worst_info = -1e9
    worst_cap = -1e9
    by_rank = Counter()
    for m in (2, 3, 4):
        for ny in (6, 9):
            for nx in (5, 8):
                for _ in range(2):
                    V = low_rank_channel(m, ny, nx)
                    assert all(sum(r) == 1 and min(r) >= 0 and min(r) == 0 for r in V)
                    rk = rank_exact(V)
                    assert rk <= m
                    w = [Fr(RNG.randint(1, 5)) for _ in range(nx)]
                    p = [v / sum(w) for v in w]
                    frob, B, stochastic, trB, trB2, info = rank_lemma_engines(p, V)
                    assert stochastic, "backward channel must be stochastic"
                    assert frob == trB, "engines A and B disagree on ||M||_F^2"
                    assert trB2 <= trB, "eigenvalues of B must lie in [0, 1]"
                    assert rank_exact(B) <= rk
                    assert frob <= rk, "||M||_F^2 must not exceed the rank"
                    assert info <= math.log(frob) + 1e-12
                    cap = blahut_arimoto(V)
                    worst_info = max(worst_info, info - math.log(rk))
                    worst_cap = max(worst_cap, cap - math.log(rk))
                    by_rank[rk] += 1
                    cases += 1
    print("    random channels with rows on the boundary of positivity: %d" % cases)
    print("    ranks: %s" % ", ".join("%d: %d" % (r, by_rank[r]) for r in sorted(by_rank)))
    print("    ||M||_F^2 (engine A) = trace of the backward channel (engine B): yes (all cases)")
    print("    backward channel stochastic with spectrum in [0,1] (tr B^2 <= tr B): yes (all cases)")
    print("    ||M||_F^2 <= rank V exactly: yes (all cases)")
    print("    float: max over cases of I(X;Y) - log rank V = %.4f" % worst_info)
    print("    float: max over cases of capacity - log rank V = %.4f (Blahut-Arimoto)" % worst_cap)
    # The signed-truncation example: Pi + (3/4) u u^T + (1/2) v v^T, u = (1,-1,0)/sqrt2, v = (1,1,-2)/sqrt6.
    uu = [[Fr(a * b, 2) for b in (1, -1, 0)] for a in (1, -1, 0)]
    vv = [[Fr(a * b, 6) for b in (1, 1, -2)] for a in (1, 1, -2)]
    full = [[Fr(1, 3) + Fr(3, 4) * uu[i][j] + Fr(1, 2) * vv[i][j] for j in range(3)] for i in range(3)]
    trunc = [[Fr(1, 3) + Fr(3, 4) * uu[i][j] for j in range(3)] for i in range(3)]
    # Engine B: the same entries written out by hand
    hand_full, hand_trunc = Fr(1, 3) - Fr(3, 8) + Fr(1, 12), Fr(1, 3) - Fr(3, 8)
    assert full[0][1] == hand_full and trunc[0][1] == hand_trunc
    assert all(sum(r) == 1 and min(r) > 0 for r in full)
    print("    signed truncation: channel entry (1,2) = %s; after dropping the last singular direction = %s"
          % (full[0][1], trunc[0][1]))
    print()


# ---------------------------------------------------------------------------------------------------------------------
# [2] Small exact chains and the comparison
# ---------------------------------------------------------------------------------------------------------------------
def spins(s, n):
    return [1 if (s >> i) & 1 else -1 for i in range(n)]


def build_pca(n, plus_prob):
    """Synchronous PCA with conditionally independent writes; plus_prob(i, x) = probability that site i writes +1."""
    N = 1 << n
    plus = [[plus_prob(i, spins(s, n)) for i in range(n)] for s in range(N)]
    K = []
    for s in range(N):
        pr = plus[s]
        row = []
        for t in range(N):
            v = Fr(1)
            for i in range(n):
                v *= pr[i] if (t >> i) & 1 else 1 - pr[i]
            row.append(v)
        K.append(row)
    theta = min(min(pv, 1 - pv) for pr in plus for pv in pr)
    return K, theta


def stationary_solve(K):
    """Engine A: the stationary law by exact Gaussian elimination."""
    N = len(K)
    M = [[K[x][y] - (1 if x == y else 0) for x in range(N)] + [Fr(0)] for y in range(N - 1)]
    M.append([Fr(1)] * N + [Fr(1)])
    for c in range(N):
        piv = next(i for i in range(c, N) if M[i][c] != 0)
        M[c], M[piv] = M[piv], M[c]
        inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        for i in range(N):
            if i != c and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return [M[i][N] for i in range(N)]


def normalize(w):
    s = sum(w)
    return [v / s for v in w]


def two_cosh(E):
    return E + 1 / E


def chain_pair():
    u, v = Fr(3, 4), Fr(1, 4)
    K, theta = build_pca(2, lambda i, x: (1 + (u * x[1] if i == 0 else v * x[0])) / 2)
    return "nonnormal pair", 2, K, theta, [Fr(1, 4)] * 4


def chain_ring(t, s):
    n = 6

    def E(i, x):
        return t[i] ** x[(i + 1) % n] * t[(i - 1) % n] ** x[(i - 1) % n] * s[i]

    K, theta = build_pca(n, lambda i, x: E(i, x) ** 2 / (E(i, x) ** 2 + 1))
    closed = []
    for st in range(1 << n):
        x = spins(st, n)
        w = Fr(1)
        for i in range(n):
            w *= s[i] ** x[i] * two_cosh(E(i, x))
        closed.append(w)
    return n, K, theta, normalize(closed)


def chain_voter(tt):
    n = 6

    def E(i, x):
        return Fr(tt) ** (x[i] + x[(i + 1) % n])

    K, theta = build_pca(n, lambda i, x: E(i, x) ** 2 / (E(i, x) ** 2 + 1))
    closed = []
    for st in range(1 << n):
        x = spins(st, n)
        w = Fr(1)
        for i in range(n):
            w *= two_cosh(E(i, x))
        closed.append(w)
    return n, K, theta, normalize(closed)


def chain_nec(tt):
    n = 6  # 2 x 3 torus, site (a, c) -> 3a + c; east = (a+1, c), north = (a, c+1)

    def E(i, x):
        a, c = divmod(i, 3)
        e = 3 * ((a + 1) % 2) + c
        nn = 3 * a + (c + 1) % 3
        return Fr(tt) ** (x[i] + x[e] + x[nn])

    K, theta = build_pca(n, lambda i, x: E(i, x) ** 2 / (E(i, x) ** 2 + 1))
    closed = []
    for st in range(1 << n):
        x = spins(st, n)
        w = Fr(1)
        for i in range(n):
            w *= two_cosh(E(i, x))
        closed.append(w)
    return n, K, theta, normalize(closed)


def heat_bath_form(pi, n, sites):
    """Matrix of the quadratic form f -> sum_{i in sites} E_pi Var_i f (one-site heat-bath variances)."""
    N = len(pi)
    D = [[Fr(0)] * N for _ in range(N)]
    for i in sites:
        bit = 1 << i
        for s in range(N):
            if s & bit:
                continue
            t = s | bit
            a = pi[s] * pi[t] / (pi[s] + pi[t])
            D[s][s] += a
            D[t][t] += a
            D[s][t] -= a
            D[t][s] -= a
    return D


def gram_KPK(K, pi):
    N = len(pi)
    return [[sum(pi[x] * K[x][y] * K[x][y2] for x in range(N)) for y2 in range(N)] for y in range(N)]


def comparison_forms(K, pi, n, theta):
    """Engine A: Pi - K^T Pi K - theta (Pi - Pi G) from the operators. Engine B: conditional variances
    E Var(f(Y) | X) - (theta/n) sum_i E_pi Var_i f, entry by entry."""
    N = len(pi)
    KPK = gram_KPK(K, pi)
    G = [[Fr(0)] * N for _ in range(N)]
    for x in range(N):
        for i in range(n):
            xf = x ^ (1 << i)
            px = pi[x] / (pi[x] + pi[xf])
            G[x][x] += px / n
            G[x][xf] += (1 - px) / n
    FA = [[(pi[y] if y == y2 else 0) - KPK[y][y2] - theta * ((pi[y] if y == y2 else 0) - pi[y] * G[y][y2])
           for y2 in range(N)] for y in range(N)]
    col = [sum(pi[x] * K[x][y] for x in range(N)) for y in range(N)]
    A1 = [[(col[y] if y == y2 else 0) - KPK[y][y2] for y2 in range(N)] for y in range(N)]
    A2 = heat_bath_form(pi, n, range(n))
    FB = [[A1[y][y2] - theta * A2[y][y2] / n for y2 in range(N)] for y in range(N)]
    return FA, FB


def section_comparison():
    print("[2] Comparison I - K*K >= theta (I - G) on small exact chains")
    t1 = [Fr(3, 2), Fr(2), Fr(5, 3), Fr(7, 4), Fr(2), Fr(3, 2)]
    s1 = [Fr(1), Fr(5, 4), Fr(1), Fr(4, 5), Fr(1), Fr(6, 5)]
    chains = [chain_pair(),
              ("reversible ring of 6",) + chain_ring(t1, s1),
              ("voter ring of 6, irreversible",) + chain_voter(2),
              ("soft NEC on the 2 x 3 torus, irreversible",) + chain_nec(2)]
    for name, n, K, theta, closed in chains:
        pi = stationary_solve(K)
        assert pi == closed, "engines A (linear solve) and B (closed form) disagree on the stationary law"
        assert min(pi) >= theta ** n
        N = len(pi)
        reversible = all(pi[x] * K[x][y] == pi[y] * K[y][x] for x in range(N) for y in range(N))
        FA, FB = comparison_forms(K, pi, n, theta)
        assert FA == FB, "engines A and B disagree on the comparison form"
        pos, zero, neg = inertia_ldl(FA)
        assert neg == 0, "comparison fails"
        print("    %s: states %d, floor theta = %s" % (name, N, theta))
        print("        stationary law: linear solve (A) = closed form (B): yes; reversible: %s" % yes(reversible))
        print("        form A = form B: yes; positive semidefinite: yes (%d positive, %d zero, %d negative"
              " eigenvalues)" % (pos, zero, neg))
    # Without conditionally independent writes: a common fair coin flips both spins or neither.
    N = 4
    K = [[Fr(1, 2) if y in (x, 3 - x) else Fr(0) for y in range(N)] for x in range(N)]
    pi = [Fr(1, 4)] * 4
    G = [[Fr(0)] * N for _ in range(N)]
    for x in range(N):
        for i in range(2):
            G[x][x] += Fr(1, 4)
            G[x][x ^ (1 << i)] += Fr(1, 4)
    KPK = gram_KPK(K, pi)
    F = [[(pi[y] if y == y2 else 0) - KPK[y][y2] - Fr(1, 2) * ((pi[y] if y == y2 else 0) - pi[y] * G[y][y2])
          for y2 in range(N)] for y in range(N)]
    parity = [1, -1, -1, 1]  # x1 x2 on states 0..3
    q = sum(parity[a] * F[a][b] * parity[b] for a in range(N) for b in range(N))
    one_site = all(sum(K[x][y] for y in range(N) if ((y >> i) & 1) == a) == Fr(1, 2)
                   for x in range(N) for i in range(2) for a in range(2))
    assert not is_psd(F) and q < 0 and one_site
    print("    common fair coin (both spins flip or neither): one-site write probabilities 1/2: yes;")
    print("        the form at f = x1 x2 is %s < 0: the comparison fails (A: inertia; B: direct evaluation)" % q)
    # The nonnormal pair: squared singular values on mean-zero functions at steps one and two.
    _, _, K, _, pi = chain_pair()
    chars = [[x[0], x[1], x[0] * x[1]] for x in (spins(s, 2) for s in range(4))]
    inv = [[Fr(c, 4) for c in col] for col in zip(*chars)]

    def sv2_by_characters(Kt):
        C = mat_mul(mat_mul(inv, Kt), chars)
        Gm = mat_mul([list(r) for r in zip(*C)], C)
        assert all(Gm[i][j] == 0 for i in range(3) for j in range(3) if i != j)
        return sorted((Gm[i][i] for i in range(3)), reverse=True)

    K2 = mat_mul(K, K)
    s1v, s2v = sv2_by_characters(K), sv2_by_characters(K2)
    for Kt, svs in ((K, s1v), (K2, s2v)):
        KPK = gram_KPK(Kt, pi)
        for sv in set(svs + [Fr(1)]):
            mult = (svs + [Fr(1)]).count(sv)
            Mx = [[KPK[a][b] - sv * (pi[a] if a == b else 0) for b in range(4)] for a in range(4)]
            assert det_exact(Mx) == 0 and 4 - rank_exact(Mx) == mult
    print("    nonnormal pair (u, v) = (3/4, 1/4): squared mean-zero singular values")
    print("        step 1: %s; step 2: %s" % (", ".join(map(str, s1v)), ", ".join(map(str, s2v))))
    print("        characters (A) = kernels of K^T Pi K - s Pi with multiplicities (B): yes")
    print("        second singular value: step 1 %s, step 2 %s > %s = (step 1)^2"
          % (Fr(1, 4), Fr(3, 16), Fr(1, 16)))
    assert s1v[1] == Fr(1, 16) and s2v[1] == Fr(9, 256)
    print()


# ---------------------------------------------------------------------------------------------------------------------
# [3] Cells, the skeleton bound and slow singular values
# ---------------------------------------------------------------------------------------------------------------------
def cell_constant(pi, n, S, cells):
    """Worst canonical-path constant v_c * R / theta_c over cells and skeleton words, with R the exact maximum splice
    ratio mu(x)mu(y)/(mu(z)mu(w)) over sweep prefixes. Each cell Poincare inequality is also verified as an exact
    positive-semidefiniteness test."""
    worst = Fr(0)
    for xi in range(1 << len(S)):
        for cell in cells:
            v = len(cell)
            mu = [Fr(0)] * (1 << v)
            for st in range(len(pi)):
                if all(((st >> S[k]) & 1) == ((xi >> k) & 1) for k in range(len(S))):
                    cw = sum(((st >> cell[j]) & 1) << j for j in range(v))
                    mu[cw] += pi[st]
            mu = normalize(mu)
            th = min(mu[c] / (mu[c] + mu[c ^ (1 << j)]) for c in range(1 << v) for j in range(v))
            R = Fr(1)
            for k in range(1, v):
                low = (1 << k) - 1
                for x in range(1 << v):
                    for y in range(1 << v):
                        z = (y & low) | (x & ~low)
                        w = (x & low) | (y & ~low)
                        R = max(R, mu[x] * mu[y] / (mu[z] * mu[w]))
            Pc = v * R / th
            Dir = heat_bath_form(mu, v, range(v))
            Cov = [[(mu[a] if a == b else 0) - mu[a] * mu[b] for b in range(1 << v)] for a in range(1 << v)]
            assert is_psd([[Pc * Dir[a][b] - Cov[a][b] for b in range(1 << v)] for a in range(1 << v)])
            worst = max(worst, Pc)
    return worst


def markov_factorization(pi, S, cells):
    N = len(pi)

    def key(st, sites):
        return tuple((st >> i) & 1 for i in sites)

    marg_S = Counter()
    marg = [Counter() for _ in cells]
    for st in range(N):
        marg_S[key(st, S)] += pi[st]
        for c, cell in enumerate(cells):
            marg[c][(key(st, S), key(st, cell))] += pi[st]
    for st in range(N):
        kS = key(st, S)
        lhs = pi[st] * marg_S[kS] ** (len(cells) - 1)
        rhs = Fr(1)
        for c, cell in enumerate(cells):
            rhs *= marg[c][(kS, key(st, cell))]
        if lhs != rhs:
            return False
    return True


def section_slow_modes():
    print("[3] Cell Poincare constants, the skeleton bound and slow singular values")
    t1 = [Fr(3, 2), Fr(2), Fr(5, 3), Fr(7, 4), Fr(2), Fr(3, 2)]
    t2 = [Fr(3), Fr(4), Fr(3), Fr(4), Fr(3), Fr(4)]
    s1 = [Fr(1), Fr(5, 4), Fr(1), Fr(4, 5), Fr(1), Fr(6, 5)]
    cases = [("reversible ring, warm", chain_ring(t1, s1), [0, 1, 3, 4], [[2], [5]]),
             ("reversible ring, cold", chain_ring(t2, s1), [0, 1, 3, 4], [[2], [5]]),
             ("voter ring, warm", chain_voter(2), [0, 3], [[1, 2], [4, 5]]),
             ("voter ring, cold", chain_voter(5), [0, 3], [[1, 2], [4, 5]])]
    for name, (n, K, theta, closed), S, cells in cases:
        pi = closed
        assert stationary_solve(K) == pi
        N = len(pi)
        assert markov_factorization(pi, S, cells)
        P = cell_constant(pi, n, S, cells)
        # Q_S: the form f -> ||f - E[f | X_S]||^2; D: f -> sum_{i not in S} E Var_i f
        D = heat_bath_form(pi, n, [i for i in range(n) if i not in S])
        piS = Counter()
        for st in range(N):
            piS[tuple((st >> i) & 1 for i in S)] += pi[st]
        QS = []
        for a in range(N):
            ka = tuple((a >> i) & 1 for i in S)
            row = []
            for b in range(N):
                kb = tuple((b >> i) & 1 for i in S)
                proj = pi[a] * pi[b] / piS[ka] if ka == kb else 0
                row.append((pi[a] if a == b else 0) - proj)
            QS.append(row)

        def holds(c):
            return is_psd([[D[a][b] - c * QS[a][b] for b in range(N)] for a in range(N)])

        # the skeleton-orthogonal inequality with the canonical-path constant: ||f - E[f|X_S]||^2 <= P D(f)
        assert holds(1 / P), "skeleton-orthogonal inequality fails"
        # the best dyadic constant: doubling, then eight halvings, every step an exact test
        lo = Fr(1, 2 ** math.ceil(math.log2(P)))
        assert holds(lo)
        while holds(2 * lo):
            lo *= 2
        hi = 2 * lo
        for _ in range(8):
            mid = (lo + hi) / 2
            if holds(mid):
                lo = mid
            else:
                hi = mid
        cstar = lo
        bound = 2 ** len(S)
        Aall = heat_bath_form(pi, n, range(n))
        KPK = gram_KPK(K, pi)
        counts = []
        for tau_kind, Mx, idx in (
                ("P", [[KPK[a][b] - (1 - theta / (n * P)) * (pi[a] if a == b else 0) for b in range(N)]
                       for a in range(N)], 0),
                ("G", [[Aall[a][b] - cstar * (pi[a] if a == b else 0) for b in range(N)] for a in range(N)], 2),
                ("K", [[KPK[a][b] - (1 - theta * cstar / n) * (pi[a] if a == b else 0) for b in range(N)]
                       for a in range(N)], 0)):
            cA = inertia_ldl(Mx)
            cB = inertia_jacobi(Mx, RNG)
            assert cA == cB, "engines A and B disagree on the inertia"
            assert cA[idx] <= bound
            counts.append(cA[idx])
        print("    %s: |S| = %d, cells %s, floor theta = %s" % (name, len(S), cells, theta))
        print("        Markov factorization given the skeleton: yes; cell Poincare inequalities (exact): yes")
        print("        float: log10 of the worst cell constant P = %.2f" % math.log10(P))
        print("        skeleton-orthogonal inequality with the constant 1/P (exact): yes")
        print("        best dyadic constant c in sum_{i not in S} E Var_i f >= c ||f - E[f|X_S]||^2: c = %s" % cstar)
        print("        counts, engine A (LDL) = engine B (Jacobi), each <= q^|S| = %d:" % bound)
        print("          eigenvalues of I - G below c/n: %d; singular values of K with s^2 > 1 - theta c/n: %d;"
              % (counts[1], counts[2]))
        print("          singular values of K with s^2 > 1 - theta/(nP): %d" % counts[0])
    print()


# ---------------------------------------------------------------------------------------------------------------------
# [4] Cell and band geometry
# ---------------------------------------------------------------------------------------------------------------------
def axis_marks(L, b, l):
    if L <= l:
        return [False] * L, [list(range(L))], False
    m = -(-L // l)
    marks = [False] * L
    runs = []
    start = 0
    for k in range(m):
        length = l if k < m - 1 else L - (m - 1) * l
        for j in range(min(b, length)):
            marks[start + j] = True
        run = [start + j for j in range(b, length)]
        if run:
            runs.append(run)
        start += length
    return marks, runs, True


def cyc(a, b, L):
    d = abs(a - b) % L
    return min(d, L - d)


def section_geometry():
    print("[4] Cell and band geometry (Lemmas on the skeleton and on sweeps)")
    cases = [((12, 12), 1, 4), ((12, 9), 2, 5), ((10, 7), 1, 3), ((7, 12), 2, 8), ((11, 9), 2, 5),
             ((6, 6, 6), 1, 3), ((7, 5, 6), 1, 4), ((6, 6, 4), 2, 5)]
    for Ls, b, l in cases:
        d = len(Ls)
        n = 1
        for L in Ls:
            n *= L
        axes = [axis_marks(L, b, l) for L in Ls]
        sites = list(product(*[range(L) for L in Ls]))
        S = [x for x in sites if any(axes[i][0][x[i]] for i in range(d))]
        # engine B: closed form for |S|
        unmarked = 1
        for i in range(d):
            unmarked *= Ls[i] - sum(axes[i][0])
        assert len(S) == n - unmarked
        assert Fr(len(S)) <= Fr(2 * d * b * n, l)
        cells = [list(product(*rs)) for rs in product(*[axes[i][1] for i in range(d)])]
        cell_of = {}
        for ci, c in enumerate(cells):
            for x in c:
                cell_of[x] = ci
        assert len(cell_of) == n - len(S)
        sides_ok = all(len(r) <= l for i in range(d) for r in axes[i][1])
        free = sorted(cell_of)
        sep_ok = all(max(cyc(x[i], y[i], Ls[i]) for i in range(d)) > b
                     for a, x in enumerate(free) for y in free[a + 1:] if cell_of[x] != cell_of[y])
        assert sides_ok and sep_ok
        worst_band = 0
        band_ok = True
        for c in cells:
            run1 = sorted({x[0] for x in c}, key=lambda v: (v - min(x[0] for x in c)) % Ls[0])
            start1 = c[0][0] if not axes[0][2] else run1[0]
            order = sorted(c, key=lambda x: ((x[0] - start1) % Ls[0],) + x[1:])
            slice_size = len(c) // len(run1)
            for k in range(1, len(order)):
                cur = order[k][0]
                U = {x for x in c if cyc(x[0], cur, Ls[0]) <= b or cyc(x[0], start1, Ls[0]) <= b}
                # engine B: closed form for |U| by slices
                nslices = sum(1 for v in run1 if cyc(v, cur, Ls[0]) <= b or cyc(v, start1, Ls[0]) <= b)
                assert len(U) == nslices * slice_size
                pre = set(order[:k])
                for x in pre:
                    for y in order[k:]:
                        if max(cyc(x[i], y[i], Ls[i]) for i in range(d)) <= b and x not in U and y not in U:
                            band_ok = False
                worst_band = max(worst_band, len(U))
        assert band_ok and worst_band <= 6 * b * l ** (d - 1)
        print("    torus %s, b = %d, l = %d: |S| = %d <= 2dbn/l = %s; cells %d, sides <= l, separation > b: yes;"
              % ("x".join(map(str, Ls)), b, l, len(S), Fr(2 * d * b * n, l), len(cells)))
        print("        every crossing pair meets the two sweep bands: yes; largest band %d <= 6 b l^(d-1) = %d"
              % (worst_band, 6 * b * l ** (d - 1)))
    print()


# ---------------------------------------------------------------------------------------------------------------------
# [5] The static sweep
# ---------------------------------------------------------------------------------------------------------------------
def barriers_union_find(nbits, energy, words):
    """Engine A: minimax single-flip barriers between all pairs of words, by adding states in order of energy."""
    N = 1 << nbits
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    levels = defaultdict(list)
    for st in range(N):
        levels[energy[st]].append(st)
    added = [False] * N
    barrier = {}
    for e in sorted(levels):
        for st in levels[e]:
            added[st] = True
            for j in range(nbits):
                nb = st ^ (1 << j)
                if added[nb]:
                    ra, rb = find(st), find(nb)
                    if ra != rb:
                        parent[ra] = rb
        groups = defaultdict(list)
        for w in words:
            groups[find(w)].append(w)
        for g in groups.values():
            for a in g:
                for b2 in g:
                    if a < b2 and (a, b2) not in barrier:
                        barrier[(a, b2)] = e
    return barrier


def section_static():
    print("[5] Static sweep below the energy barrier (local codes on the 2 x 8 torus, b = 1)")
    L0, L1, b = 2, 8, 1
    nb = L0 * L1

    def site(r, c):
        return (r % L0) * L1 + (c % L1)

    def random_code():
        """Random checks on 2 x 2 blocks until every bit is checked; kept when 7 <= k <= 8, so that some distinct
        codewords agree on the six skeleton bits of the l = 3 partition."""
        while True:
            checks, covered = [], set()
            while len(covered) < nb or len(checks) < 8:
                c0 = RNG.randrange(L1)
                block = [site(0, c0), site(0, c0 + 1), site(1, c0), site(1, c0 + 1)]
                sub = RNG.sample(block, RNG.randint(2, 4))
                checks.append(sum(1 << s for s in sub))
                covered.update(sub)
            basis = []
            for m in checks:  # rank over GF(2) by elimination on bit masks
                for v in basis:
                    m = min(m, m ^ v)
                if m:
                    basis.append(m)
                    basis.sort(reverse=True)
            if len(basis) in (8, 9):
                return checks

    plaquettes = [sum(1 << s for s in (site(0, c), site(0, c + 1), site(1, c), site(1, c + 1))) for c in range(L1)]
    codes = [("random local code 1", random_code()), ("random local code 2", random_code()),
             ("random local code 3", random_code()), ("ladder plaquette code", plaquettes)]
    for name, checks in codes:
        energy = [sum(bin(x & m).count("1") & 1 for m in checks) for x in range(1 << nb)]
        words = [x for x in range(1 << nb) if energy[x] == 0]
        k = len(words).bit_length() - 1
        assert 1 << k == len(words)
        Delta = max(sum(1 for m in checks if (m >> s) & 1) for s in range(nb))
        bar = barriers_union_find(nb, energy, words)
        E = min(bar.values())
        assert Fr(k * E, Delta) <= 4 * 2 * b * 12 * b * nb
        print("    %s: k = %d, energy barrier E = %d, incidence Delta = %d" % (name, k, E, Delta))
        # l = 3: axis 0 uncut, axis 1 cut into [0,1,2], [3,4,5], [6,7] with marks {0, 3, 6}: three cells;
        # l = 8: no cut, the skeleton is empty and the only cell is the whole torus (sweep with a cyclic seam)
        for l in (3, 8):
            m0, runs0, _ = axis_marks(L0, b, l)
            m1, runs1, _ = axis_marks(L1, b, l)
            Sset = [site(r, c) for r in range(L0) for c in range(L1) if m0[r] or m1[c]]
            cells = [[site(r, c) for r in ra for c in rb] for ra in runs0 for rb in runs1]
            bound = 6 * b * Delta * l
            npairs, highest, ok = 0, 0, True
            for i, x in enumerate(words):
                for y in words[i + 1:]:
                    if all(((x >> s) & 1) == ((y >> s) & 1) for s in Sset):
                        npairs += 1
                        z, top = x, 0
                        for cell in cells:  # one cell at a time, each in sweep order (row, then column)
                            for s in cell:
                                if ((z >> s) & 1) != ((y >> s) & 1):
                                    z ^= 1 << s
                                    top = max(top, energy[z])
                        assert z == y
                        highest = max(highest, top)
                        if not bar[(x, y)] <= top <= bound:
                            ok = False
            assert ok and npairs > 0
            print("        l = %d, |S| = %d, cells: %d; %d pairs agree on S; union-find barrier (A) <= sweep height (B)"
                  % (l, len(Sset), len(cells), npairs))
            print("            <= 6 b Delta l^(D-1) = %d: yes (highest sweep %d)" % (bound, highest))
    # Repeated equality checks on two adjacent pairs of the 2 x 2 torus.
    row = []
    for M0 in range(1, 7):
        energy = []
        for x in range(16):
            e = 0
            for (s1, s2) in ((0, 1), (2, 3)):
                if ((x >> s1) & 1) != ((x >> s2) & 1):
                    e += M0
            energy.append(e)
        words = [x for x in range(16) if energy[x] == 0]
        bar = barriers_union_find(4, energy, words)
        E = min(bar.values())
        assert E == M0 and len(words) == 4  # engine B: the two-flip path has height M0 and every path needs M0
        row.append(E)
    print("    equality check repeated M0 times on each of two adjacent pairs: k = 2, Delta = M0,")
    print("        barrier for M0 = 1..6 (union-find = M0): %s" % row)
    print()


# ---------------------------------------------------------------------------------------------------------------------
# [6] Shell and routing arithmetic
# ---------------------------------------------------------------------------------------------------------------------
def gadget_brute(m, s, t):
    """Engine A: sum over even assignments a of prod_j e^{J a_j s_j}, with t = e^J."""
    tot = Fr(0)
    for a in product((1, -1), repeat=m):
        if math.prod(a) == 1:
            tot += math.prod(Fr(t) ** (a[j] * s[j]) for j in range(m))
    return tot


def gadget_recursive(m, s, t):
    """Engine B: even/odd partial sums, one sign at a time."""
    even, odd = Fr(1), Fr(0)
    for j in range(m):
        up, down = Fr(t) ** s[j], Fr(t) ** (-s[j])
        even, odd = even * up + odd * down, odd * up + even * down
    return even


def mat_perfect_matchings(nl, edges):
    """Peel perfect matchings from a regular bipartite multigraph (augmenting paths, repeated)."""
    remaining = list(range(len(edges)))
    out = []
    while remaining:
        adj = defaultdict(list)
        for e in remaining:
            adj[edges[e][0]].append(e)
        match_r = {}

        def augment(a, seen):
            for e in adj[a]:
                r = edges[e][1]
                if r in seen:
                    continue
                seen.add(r)
                if r not in match_r or augment(edges[match_r[r]][0], seen):
                    match_r[r] = e
                    return True
            return False

        for a in range(nl):
            assert augment(a, set()), "a regular bipartite multigraph has a perfect matching"
        M = set(match_r.values())
        out.append(sorted(M))
        remaining = [e for e in remaining if e not in M]
    return out


def route(p, h, perm):
    """Engine A (builder): recursive permutation routing from [h]^p x {0} to [h]^p x {H}."""
    if p == 1:
        H = h + 1
        paths = {}
        for (s,), (t,) in perm.items():
            lev = s + 1
            path = [(s, z) for z in range(lev + 1)]
            step = 1 if t > s else -1
            if t != s:
                path += [(c, lev) for c in range(s + step, t + step, step)]
            path += [(t, z) for z in range(lev + 1, H + 1)]
            paths[(s,)] = path
        return paths, H
    sub = list(product(range(h), repeat=p - 1))
    items = list(perm.items())
    mats = mat_perfect_matchings(h, [(u[0], v[0]) for u, v in items])
    assert len(mats) == h ** (p - 1)
    label = {}
    for li, M in enumerate(mats):
        for e in M:
            label[items[e][0]] = sub[li]
    first, H1 = {}, 0
    for a in range(h):
        pa, H1 = route(p - 1, h, {u[1:]: label[u] for u, _ in items if u[0] == a})
        for w, path in pa.items():
            first[(a,) + w] = [(a,) + q for q in path]
    second, Hs = {}, 0
    for lam in sub:
        pl, Hs = route(1, h, {(u[0],): (v[0],) for u, v in items if label[u] == lam})
        for (a,), path in pl.items():
            second[(a,) + lam] = [(q[0],) + lam + (q[1] + H1,) for q in path]
    third = {}
    for bb in range(h):
        pb, _ = route(p - 1, h, {label[u]: v[1:] for u, v in items if v[0] == bb})
        for lam, path in pb.items():
            third[(bb,) + lam] = [(bb,) + q[:-1] + (q[-1] + H1 + Hs,) for q in path]
    paths = {}
    for u, v in items:
        lam = label[u]
        p1, p2, p3 = first[u], second[(u[0],) + lam], third[(v[0],) + lam]
        assert p1[-1] == p2[0] and p2[-1] == p3[0]
        paths[u] = p1 + p2[1:] + p3[1:]
    return paths, 2 * H1 + Hs


def verify_routes(p, h, perm, paths, H):
    """Engine B (verifier): endpoints, unit steps inside the box, self-avoidance, congestion and lengths."""
    edge_use, vert_use, longest = Counter(), Counter(), 0
    for u, v in perm.items():
        P = paths[u]
        if P[0] != tuple(u) + (0,) or P[-1] != tuple(v) + (H,):
            return None
        for a, b2 in zip(P, P[1:]):
            if sum(abs(x - y) for x, y in zip(a, b2)) != 1:
                return None
            if any(not 0 <= c < h for c in b2[:-1]) or not 0 <= b2[-1] <= H:
                return None
            edge_use[(a, b2) if a < b2 else (b2, a)] += 1
        if len(set(P)) != len(P):
            return None
        for q in P:
            vert_use[q] += 1
        longest = max(longest, len(P) - 1)
    return max(edge_use.values()), max(vert_use.values()), longest


def tanner_instance(N):
    var_stubs = [v for v in range(N) for _ in range(6)]
    chk_stubs = [c for c in range(N // 2) for _ in range(12)]
    RNG.shuffle(chk_stubs)
    return list(zip(var_stubs, chk_stubs))


def overlay(p, h):
    pts = list(product(range(h), repeat=p))
    N = len(pts)
    inc = tanner_instance(N)
    dv = Counter(v for v, _ in inc)
    dc = Counter(c for _, c in inc)
    edges = [(v, c, True) for v, c in inc]
    need_v = [v for v in range(N) for _ in range(12 - dv[v])]
    need_c = [c for c in range(N) for _ in range(12 - dc.get(c, 0))]
    RNG.shuffle(need_c)
    edges += [(v, c, False) for v, c in zip(need_v, need_c)]
    mats = mat_perfect_matchings(N, [(v, c) for v, c, _ in edges])
    assert len(mats) == 12
    routed = Counter()
    edge_use, vert_use = Counter(), Counter()
    strips = []
    H = None
    for M in mats:
        perm = {pts[edges[e][0]]: pts[edges[e][1]] for e in M}
        paths, H = route(p, h, perm)
        assert verify_routes(p, h, perm, paths, H) is not None
        for e in M:
            v, c, real = edges[e]
            if real:
                routed[e] += 1
                P = paths[pts[v]]
                strips.append((v, c, P))
                for a, b2 in zip(P, P[1:]):
                    edge_use[(a, b2) if a < b2 else (b2, a)] += 1
                for q in P:
                    vert_use[q] += 1
    once = all(routed[e] == 1 for e in range(len(inc)))
    return N, H, once, max(edge_use.values()), max(vert_use.values()), strips, pts


def embed_strips(strips, pts, w, A):
    """Strips [0, l] x [0, w-1] at x_t + j(1,1,1) along the dilated coarse paths (d = 3)."""
    regs = Counter()
    range_ok = even_ok = colour_ok = True
    source_sites, terminal_sites = defaultdict(set), defaultdict(set)
    for v, c, P in strips:
        phys = [tuple(A * x for x in P[0])]
        for a, b2 in zip(P, P[1:]):
            axis = next(i for i in range(3) if a[i] != b2[i])
            step = b2[axis] - a[axis]
            for _ in range(A):
                q = list(phys[-1])
                q[axis] += step
                phys.append(tuple(q))
        ell = len(phys) - 1
        even_ok &= ell % 2 == 0
        for t, x in enumerate(phys):
            for j in range(w):
                regs[tuple(xi + j for xi in x)] += 1
        for t in range(ell):
            range_ok &= max(abs(a - b2) for a, b2 in zip(phys[t], phys[t + 1])) <= 1
        mid = w // 2
        colour_ok &= (0 + mid) % 2 == (ell + mid) % 2 == mid % 2
        source_sites[v].add(tuple(xi + mid for xi in phys[0]))
        terminal_sites[c].add(tuple(xi + mid for xi in phys[-1]))
    one_source = all(len(s) == 1 for s in source_sites.values())
    one_terminal = all(len(s) == 1 for s in terminal_sites.values())
    return range_ok, even_ok, colour_ok, one_source, one_terminal, max(regs.values())


def section_shell_routing():
    print("[6] Shell and routing arithmetic of the construction")
    # Parity gadget
    cnt = 0
    for t in (Fr(2), Fr(3), Fr(7, 2)):
        tanh = (t ** 2 - 1) / (t ** 2 + 1)
        for m in range(2, 13):
            patterns = list(product((1, -1), repeat=m)) if m <= 8 else \
                [tuple(RNG.choice((1, -1)) for _ in range(m)) for _ in range(3)]
            for s in patterns:
                closed = ((t + 1 / t) ** m + math.prod(s) * (t - 1 / t) ** m) / 2
                assert gadget_brute(m, s, t) == gadget_recursive(m, s, t) == closed
                cnt += 1
            lam = ((t + 1 / t) ** m - (t - 1 / t) ** m) / ((t + 1 / t) ** m + (t - 1 / t) ** m)
            assert lam == (1 - tanh ** m) / (1 + tanh ** m)
    print("    parity gadget: weight of even assignments = ((2cosh J)^m + (prod s)(2sinh J)^m)/2 for m = 2..12,")
    print("        e^J in {2, 3, 7/2}: enumeration (A) = recursion (B) = closed form in %d cases: yes" % cnt)
    print("        odd-parity weight ratio = (1 - tanh^m J)/(1 + tanh^m J): yes")
    # Unique neighbours and the shell count
    ok = True
    for s in range(1, 61):
        for u1 in range(0, 6 * s + 1):
            for u2 in range(0, 3 * s + 1):
                if u1 + u2 > 4 * s and u1 + 2 * u2 <= 6 * s and not u1 > 2 * s:
                    ok = False
        for viol in range(2 * s + 1, 2 * s + 8):
            for bad in range(0, s + 1):
                if 6 * bad < s and not viol - 6 * bad > s:
                    ok = False
    assert ok
    print("    more than 4s distinct neighbours of s variables (6s stubs) force more than 2s unique neighbours,")
    print("        and fewer than s/6 bad variables leave more than s odd checks (s <= 60, exhaustive): yes")
    # Union-bound terms C(N,s) C(N/2,4s) (8s/N)^{6s} <= (64 e^5 s/N)^s, with e^5 < 297/2
    worst = 0.0
    for N in (200, 2000, 20000):
        for s in range(1, min(N // 8, 60) + 1):
            lhs = math.comb(N, s) * math.comb(N // 2, 4 * s) * (8 * s) ** (6 * s) * N ** s * 2 ** s
            rhs = (64 * 297 * s) ** s * N ** (6 * s)
            assert lhs <= rhs
            fl = (math.lgamma(N + 1) - math.lgamma(s + 1) - math.lgamma(N - s + 1)
                  + math.lgamma(N // 2 + 1) - math.lgamma(4 * s + 1) - math.lgamma(N // 2 - 4 * s + 1)
                  + 6 * s * math.log(8 * s / N) - s * math.log(64 * math.e ** 5 * s / N))
            assert fl <= 1e-9
            worst = max(worst, fl / s)
    # e^5 < 297/2 exactly: e <= S_K + 1/(K! K) with S_K the Taylor partial sum
    e_upper = sum(Fr(1, math.factorial(k)) for k in range(15)) + Fr(1, math.factorial(14) * 14)
    assert e_upper ** 5 < Fr(297, 2)
    print("    union-bound term C(N,s) C(N/2,4s) (8s/N)^(6s) <= (64 c s/N)^s for N in {200, 2000, 20000}")
    print("        and s <= min(N/8, 60): c = 297/2 > e^5 in exact integers (A), c = e^5 by log-gamma (B): yes")
    # Routing, p = 1, every permutation
    tot = 0
    for h in range(1, 7):
        for img in permutations(range(h)):
            perm = {(s,): (img[s],) for s in range(h)}
            paths, H = route(1, h, perm)
            res = verify_routes(1, h, perm, paths, H)
            assert res is not None and H == h + 1
            ec, vc, longest = res
            # vertical edges at most 2 paths, horizontal edges at most 1
            use = Counter()
            for P in paths.values():
                for a, b2 in zip(P, P[1:]):
                    use[((a, b2) if a < b2 else (b2, a), a[1] == b2[1])] += 1
            assert all(c <= (1 if horiz else 2) for (_, horiz), c in use.items())
            assert vc <= 3 and longest <= 2 * h + 1
            tot += 1
    print("    mesh routing p = 1, all %d permutations with h <= 6: vertical edges <= 2 paths, horizontal <= 1,"
          % tot)
    print("        vertices <= 3, length <= 2h + 1, height H = h + 1 (builder A, verifier B): yes")
    for p, hs, reps in ((2, (2, 4, 6), 4), (3, (2, 4), 2)):
        for h in hs:
            worst_e = worst_v = worst_len = 0
            for _ in range(reps):
                pts = list(product(range(h), repeat=p))
                img = pts[:]
                RNG.shuffle(img)
                perm = dict(zip(pts, img))
                paths, H = route(p, h, perm)
                res = verify_routes(p, h, perm, paths, H)
                assert res is not None and H == (2 ** p - 1) * (h + 1)
                worst_e, worst_v, worst_len = max(worst_e, res[0]), max(worst_v, res[1]), max(worst_len, res[2])
            assert worst_e <= 2 and worst_v <= 3
            print("    mesh routing p = %d, h = %d, %d random permutations: H = (2^p - 1)(h + 1) = %d;"
                  % (p, h, reps, H))
            print("        edge/vertex congestion %d/%d; longest path %d" % (worst_e, worst_v, worst_len))
    for p, h in ((2, 2), (2, 4), (3, 2)):
        N, H, once, ec, vc, strips, pts = overlay(p, h)
        assert once
        print("    Tanner overlay p = %d, h = %d (N = %d): 12 matchings, every incidence routed once: yes"
              % (p, h, N))
        print("        edge/vertex congestion %d/%d" % (ec, vc))
        if p == 2:
            for w, A in ((2, 8), (4, 16)):
                r_ok, e_ok, c_ok, one_s, one_t, regs = embed_strips(strips, pts, w, A)
                assert r_ok and e_ok and c_ok and one_s and one_t
                print("        strips in d = 3 (w = %d, A = %d): bond range 1, even lengths, midpoints in one"
                      " colour," % (w, A))
                print("        one reference site per variable and one terminal site per check: yes;"
                      " registers per site <= %d" % regs)
    print()


def main():
    print("Finite checks for the separator-bound paper")
    print("=" * 72)
    section_rank_lemma()
    section_comparison()
    section_slow_modes()
    section_geometry()
    section_static()
    section_shell_routing()
    print("=" * 72)
    print("All checks passed.")


if __name__ == "__main__":
    main()
