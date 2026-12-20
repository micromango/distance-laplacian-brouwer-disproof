"""
Online Resource 1. Verification script for
"Disproof and Asymptotic Analysis of a Distance Laplacian Analog of Brouwer's Conjecture"
Ruixuan Zhang, Jiangsu University of Science and Technology, Zhenjiang, China
Contact: 252210603338@stu.just.edu.cn

Reproduces the computational checks and exact rational/algebraic certificates supporting main.tex:
1. Tree Spectral Sandwich Theorem (Graham-Pollak inertia + Ky Fan + Schur) checked on all 200 trees of order 2 <= n <= 10.
2. Exact zero-sum subspace Ky Fan certificates on diameter-6 uniform caterpillars (Proposition 2.5 & Remark 2.6,
   refuting Theorem 3.2 of Alali et al., 2026) and exact equality cases (P_3, 1), (C_4, 2).
3. Rayleigh-quotient certificate at r = n - 2 for P_n (4 <= n <= 100, Theorem 3.1(a)), exact factorization of the
   cubic excess coefficient, and finite-n checks of the two path limits (n <= 200).
4. Exact closed-form transmission & Wiener index formulas checked for S(k, L) (2 <= k <= 8, 1 <= L <= 9),
   exact algebraic identities used in Theorem 4.2, and dense-grid spot-checks (20,001 points) of g_k < 0 for k = 6..20.
5. Exhaustive census over all 995 connected graphs (2 <= n <= 7, Table 1; confirming 88 violations, 2 diameter-2
   exceptions K_1,3 and K_1,4, and 25 diameter-3 counterexamples), double star DS(3, 3) on n = 8, and all 2,285
   non-isomorphic trees (4 <= n <= 13, Table 2; confirming 1,572 violations = 68.8%). The excess and ratio are each
   maximized over r for each graph before graphs of the same order are compared. At fixed r = 1 we check K_{1,9} and P_10.
6. Extended adversarial experiments testing Conjectures 5.1 and 5.2: single-chord paths (n in {10, 16, 24}),
   clique-bridged paths (up to n = 40), double brooms and dumbbells (up to n = 80), subdivided stars
   (up to n = 181), hill-climbed connected graphs (n in {12, 20}), and random trees (up to n = 200).
"""

import random
import numpy as np
import networkx as nx
from math import comb, sqrt
from fractions import Fraction


LIMIT_MUL = 1.0 + sqrt(2.0) / 2.0


def distance_laplacian(G):
    nodes = list(G.nodes())
    dist = dict(nx.all_pairs_shortest_path_length(G))
    D = np.array([[dist[u][v] for v in nodes] for u in nodes], dtype=np.int64)
    Tr = D.sum(axis=1)
    DL = np.diag(Tr) - D
    W = int(Tr.sum() // 2)
    return D, Tr, DL, W


def graph_extremes(G):
    n = G.number_of_nodes()
    D, Tr, DL, W = distance_laplacian(G)
    eigs = np.sort(np.linalg.eigvalsh(DL.astype(float)))[::-1]
    cs = np.cumsum(eigs)
    ranks = range(1, n + 1)
    diffs = [cs[r - 1] - W - comb(r + 2, 3) for r in ranks]
    rats = [(cs[r - 1] - W) / comb(r + 2, 3) for r in ranks]
    return max(diffs), max(rats), int(D.max()), diffs, rats


def verify_tree_sandwich():
    print("=== 1. TREE SPECTRAL SANDWICH THEOREM (2 <= n <= 10) ===")
    checked = 0
    for n in range(2, 11):
        for T in nx.nonisomorphic_trees(n):
            D, Tr, DL, W = distance_laplacian(T)
            eigs_D = np.linalg.eigvalsh(D.astype(float))
            assert np.sum(eigs_D > 1e-9) == 1, f"Inertia failed for n={n}"
            assert np.sum(eigs_D < -1e-9) == n - 1, f"Inertia failed for n={n}"
            rho_D = float(eigs_D[-1])
            assert rho_D <= float(Tr.max()) + 1e-9

            eigs_DL = np.sort(np.linalg.eigvalsh(DL.astype(float)))[::-1]
            Tr_sorted = np.sort(Tr)[::-1]
            cs_eig = np.cumsum(eigs_DL)
            cs_tr = np.cumsum(Tr_sorted)
            for r in range(1, n + 1):
                assert cs_tr[r - 1] - 1e-9 <= cs_eig[r - 1] <= cs_tr[r - 1] + rho_D + 1e-9
            checked += 1
    assert checked == 200
    print(f"Verified Tree Spectral Sandwich & Graham-Pollak inertia on all {checked} trees (2 <= n <= 10).")


def verify_caterpillars_and_equalities():
    print("\n=== 2. EQUALITY CASES & DIAMETER-6 UNIFORM CATERPILLAR COUNTEREXAMPLES ===")
    # The columns give a complete orthogonal eigenbasis over the integers in each case.
    equality_cases = [
        (nx.path_graph(3), 1, 4, [5, 3, 0], [(1, 0, -1), (1, -2, 1), (1, 1, 1)]),
        (nx.cycle_graph(4), 2, 8, [6, 6, 4, 0],
         [(1, 0, -1, 0), (0, 1, 0, -1), (1, -1, 1, -1), (1, 1, 1, 1)]),
    ]
    for graph, rank, expected_wiener, spectrum, vectors in equality_cases:
        _, _, laplacian, wiener = distance_laplacian(graph)
        basis = np.array(vectors, dtype=np.int64).T
        gram = basis.T @ basis
        assert basis.shape == laplacian.shape
        assert np.all(gram.diagonal() > 0) and np.array_equal(gram, np.diag(gram.diagonal()))
        assert np.array_equal(laplacian @ basis, basis * spectrum)
        assert wiener == expected_wiener
        assert sum(sorted(spectrum, reverse=True)[:rank]) == wiener + comb(rank + 2, 3)
    print("Verified exact equalities: U_1(P_3) = 5 = 4 + C(3,3) and U_2(C_4) = 12 = 8 + C(4,3).")

    # Proposition 2.5: 10-vertex comb P_5 o K_1 (spine 0..4, leaves 5..9)
    G1 = nx.Graph()
    for i in range(4):
        G1.add_edge(i, i + 1)
    for i in range(5):
        G1.add_edge(i, i + 5)
    D1, Tr1, DL1, W1 = distance_laplacian(G1)
    assert int(D1.max()) == 6 and W1 == 125
    assert list(Tr1) == [25, 19, 17, 19, 25, 33, 27, 25, 27, 33]
    S1 = [0, 4, 5, 6, 7, 8, 9]
    comp1 = [1, 2, 3]
    sum_Tr1 = int(sum(Tr1[u] for u in S1))
    cut1 = int(sum(D1[u, w] for u in S1 for w in comp1))
    lb1 = Fraction(sum_Tr1, 1) - Fraction(cut1, len(S1))
    rhs1 = W1 + comb(8, 3)
    eigs1 = np.sort(np.linalg.eigvalsh(DL1.astype(float)))[::-1]
    assert sum_Tr1 == 195 and cut1 == 47 and lb1 == Fraction(1318, 7) and rhs1 == 181 and lb1 > rhs1
    assert eigs1[:6].sum() + 1e-9 >= float(lb1)
    print(f"Prop. 2.5 (10-vertex comb, diam=6): U_6 = {eigs1[:6].sum():.4f} >= {lb1} ({float(lb1):.4f}) > W+C(8,3) = {rhs1}.")

    # Remark 2.6: 12-vertex caterpillar (P_7 with 1 leaf on each of the 5 internal vertices)
    G2 = nx.path_graph(7)
    for idx, v in enumerate([1, 2, 3, 4, 5], start=7):
        G2.add_edge(v, idx)
    D2, Tr2, DL2, W2 = distance_laplacian(G2)
    S2 = [0, 6, 7, 8, 9, 10, 11, 1]
    comp2 = [v for v in range(12) if v not in S2]
    sum_Tr2 = int(sum(Tr2[u] for u in S2))
    cut2 = int(sum(D2[u, w] for u in S2 for w in comp2))
    lb2 = Fraction(sum_Tr2, 1) - Fraction(cut2, len(S2))
    rhs2 = W2 + comb(9, 3)
    eigs2 = np.sort(np.linalg.eigvalsh(DL2.astype(float)))[::-1]
    assert int(D2.max()) == 6 and W2 == 201 and sum_Tr2 == 298 and cut2 == 84
    assert lb2 == Fraction(575, 2) and rhs2 == 285 and lb2 > rhs2
    assert eigs2[:7].sum() + 1e-9 >= float(lb2)
    print(f"Rem. 2.6 (12-vertex caterpillar, diam=6): U_7 = {eigs2[:7].sum():.4f} >= {lb2} ({float(lb2):.4f}) > W+C(9,3) = {rhs2}.")


def verify_paths_unified_and_asymptotics():
    print("\n=== 3. UNIFIED r = n - 2 DISPROOF FOR P_n (4 <= n <= 100) & ASYMPTOTICS ===")
    for n in range(4, 101):
        D, Tr, DL, W = distance_laplacian(nx.path_graph(n))
        eigs = np.sort(np.linalg.eigvalsh(DL.astype(float)))[::-1]
        mu = eigs[n - 2]
        tr_center = n**2 // 4
        assert int(Tr.min()) == tr_center
        rayleigh_ub = Fraction(n * tr_center, n - 1)
        assert mu <= float(rayleigh_ub) + 1e-9
        assert rayleigh_ub < comb(n, 2)
        U_nm2 = float(eigs[: n - 2].sum())
        assert U_nm2 > W + comb(n, 3) + 1e-9
    print("Verified mu <= (n/(n-1))*floor(n^2/4) < C(n,2) and U_{n-2}(P_n) > W(P_n) + C(n,3) for all 4 <= n <= 100.")

    # Agreement at four distinct rational points determines a polynomial of degree at most three.
    for a in (Fraction(0), Fraction(1, 3), Fraction(2, 3), Fraction(1)):
        expanded = (-2 + 6 * a - 3 * a**2 - a**3) / 12
        factored = (1 - a) * (a**2 + 4 * a - 2) / 12
        assert expanded == factored

    target_add = (3 * sqrt(3) - 5) / 6
    print(f"Theoretical limits: additive = {target_add:.6f}, multiplicative = {LIMIT_MUL:.6f}")
    for n in [10, 25, 50, 100, 200]:
        D, Tr, DL, W = distance_laplacian(nx.path_graph(n))
        eigs = np.sort(np.linalg.eigvalsh(DL.astype(float)))[::-1]
        cs = np.cumsum(eigs)
        ranks = range(1, n + 1)
        best_add = max(((cs[r - 1] - W - comb(r + 2, 3)) / n**3, r) for r in ranks)
        best_mul = max(((cs[r - 1] - W) / comb(r + 2, 3), r) for r in ranks)
        assert best_mul[0] < LIMIT_MUL
        print(f"  P_{n:3d}: add/n^3 = {best_add[0]:.6f} (r/n={best_add[1]/n:.3f}) | mul = {best_mul[0]:.6f} (r/n={best_mul[1]/n:.3f})")


def verify_spiders():
    print("\n=== 4. SYMMETRIC SPIDERS S(k, L) FORMULAS & DICHOTOMY ===")
    for k in range(2, 9):
        for L in range(1, 10):
            G = nx.Graph()
            G.add_node(0)
            idx = 1
            for _ in range(k):
                prev = 0
                for _ in range(L):
                    G.add_edge(prev, idx)
                    prev = idx
                    idx += 1
            D, Tr, DL, W = distance_laplacian(G)
            expected_Tr = [k * L * (L + 1) // 2]
            for _ in range(k):
                for d in range(1, L + 1):
                    expected_Tr.append(d * d + (k - 2) * L * d + k * L * (L + 1) // 2)
            assert list(Tr) == expected_Tr
            expected_W = k * L * (L + 1) * ((3 * k - 2) * L + 2) // 6
            assert W == expected_W
            if k >= 6:
                md, mr, _, _, _ = graph_extremes(G)
                assert md <= 1e-9, f"Unexpected violation at S({k},{L}): {md}"
                assert mr < LIMIT_MUL

    for k in [2, 3, 4, 5]:
        val = Fraction(-27 * k**2 + 165 * k - 146, 125)
        assert val > 0
    for a in range(6):
        p_a = 17 * a**3 + 8 * a**2 - 24 * a + 8
        dp_a = 51 * a**2 + 16 * a - 24
        assert 153 * p_a == (51 * a + 8) * dp_a + 1416 - 2576 * a
    assert 11603**2 == 134629609 and 322**2 * 1288 == 133544992 and 11603**2 > 322**2 * 1288
    grid = np.linspace(0.0, 1.0, 20001)
    for k in range(6, 21):
        gk = -(k**2 - 2) * grid**3 - 3 * k * grid**2 + 3 * (3 * k - 2) * grid - (3 * k - 2)
        assert gk.max() < -0.006 * (3 * k - 2)
    print("Verified exact spider formulas, Theorem 4.2 algebraic identities, and 20,001-point grid spot-checks for k = 6..20.")


def verify_census():
    print("\n=== 5. EXHAUSTIVE CENSUS (Connected 2 <= n <= 7; Trees 4 <= n <= 13) ===")
    atlas = [G for G in nx.graph_atlas_g() if G.number_of_nodes() >= 2 and nx.is_connected(G)]
    assert len(atlas) == 995
    total_conn_viols = 0
    diam2_viols = []
    diam3_viols = 0
    for n in range(2, 8):
        gs = [G for G in atlas if G.number_of_nodes() == n]
        res = []
        viol = 0
        for G in gs:
            md, mr, diam, diffs, _ = graph_extremes(G)
            res.append((md, mr, diam))
            if md > 1e-9:
                viol += 1
                total_conn_viols += 1
                if diam == 2:
                    # A connected graph of diameter two and n-1 edges is a star.
                    for rank, excess in enumerate(diffs, start=1):
                        if excess > 1e-9:
                            diam2_viols.append((n, G.number_of_edges(), rank))
                elif diam == 3:
                    diam3_viols += 1
            assert mr < LIMIT_MUL
        by_diff = sorted(res, key=lambda x: x[0], reverse=True)
        by_rat = sorted(res, key=lambda x: x[1], reverse=True)
        if n >= 4:
            assert by_diff[0][2] == n - 1 and by_diff[0][0] > by_diff[1][0] + 1e-6
            assert by_rat[0][2] == n - 1 and by_rat[0][1] > by_rat[1][1] + 1e-6
        print(f"  Connected n={n}: {viol:2d}/{len(gs):3d} ({100*viol/len(gs):5.1f}%) violate | max_diff={by_diff[0][0]:.4f} | max_rat={by_rat[0][1]:.4f}")
    assert total_conn_viols == 88 and diam3_viols == 25
    assert sorted(diam2_viols) == [(4, 3, 2), (5, 4, 3)]
    print(f"Verified 88/995 connected counterexamples, diameter-2 exceptions ({len(diam2_viols)}: K_1,3 and K_1,4), and diameter-3 violations ({diam3_viols}).")

    DS33 = nx.Graph([(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)])
    md_ds, mr_ds, diam_ds, diffs_ds, _ = graph_extremes(DS33)
    assert diam_ds == 3 and abs(diffs_ds[4] - 0.2915026221) < 1e-4
    print(f"Verified DS(3,3) (n=8, diam=3): excess at r=5 is +{diffs_ds[4]:.4f}.")

    total_trees = 0
    total_tree_viols = 0
    for n in range(4, 14):
        trees = list(nx.nonisomorphic_trees(n))
        total_trees += len(trees)
        res = []
        viol = 0
        for T in trees:
            md, mr, diam, _, _ = graph_extremes(T)
            res.append((md, mr, diam))
            if md > 1e-9:
                viol += 1
                total_tree_viols += 1
            assert mr < LIMIT_MUL
        by_diff = sorted(res, key=lambda x: x[0], reverse=True)
        by_rat = sorted(res, key=lambda x: x[1], reverse=True)
        assert by_diff[0][2] == n - 1 and by_diff[0][0] > by_diff[1][0] + 1e-6
        assert by_rat[0][2] == n - 1 and by_rat[0][1] > by_rat[1][1] + 1e-6
        print(f"  Trees n={n:2d}: {viol:3d}/{len(trees):4d} ({100*viol/len(trees):5.1f}%) violate | max_diff={by_diff[0][0]:7.4f} | max_rat={by_rat[0][1]:.4f}")
    assert total_trees == 2285 and total_tree_viols == 1572
    print(f"Verified {total_tree_viols}/{total_trees} ({100*total_tree_viols/total_trees:.1f}%) tree violations (4 <= n <= 13). P_n uniquely maximizes both maxima over r at each order.")

    _, path_transmissions, _, path_wiener = distance_laplacian(nx.path_graph(10))
    _, _, star_laplacian, star_wiener = distance_laplacian(nx.star_graph(9))
    leaf_difference = np.zeros(10, dtype=np.int64)
    leaf_difference[1], leaf_difference[2] = 1, -1
    assert np.array_equal(star_laplacian @ leaf_difference, 19 * leaf_difference)
    assert 2 * int(path_transmissions.max()) - path_wiener == -75
    assert 19 - star_wiener == -62
    print("At fixed r = 1, U_1-W is at most -75 for P_10 and at least -62 for K_{1,9}.")


def verify_extended_experiments():
    print("\n=== 6. EXTENDED ADVERSARIAL EXPERIMENTS (Conjectures 5.1 & 5.2) ===")
    for n in [10, 16, 24]:
        P = nx.path_graph(n)
        pd, pr, _, _, _ = graph_extremes(P)
        for u in range(n):
            for v in range(u + 2, n):
                G = P.copy()
                G.add_edge(u, v)
                gd, gr, _, _, _ = graph_extremes(G)
                assert gd <= pd + 1e-9 and gr <= pr + 1e-9 and gr < LIMIT_MUL

    for a in [3, 6, 10, 15]:
        for c in [3, 4, 6, 10]:
            G = nx.complete_graph(c)
            idx = c
            prev = 0
            for _ in range(a):
                G.add_edge(prev, idx); prev = idx; idx += 1
            prev = 1
            for _ in range(a):
                G.add_edge(prev, idx); prev = idx; idx += 1
            pd, pr, _, _, _ = graph_extremes(nx.path_graph(idx))
            gd, gr, _, _, _ = graph_extremes(G)
            assert gd <= pd + 1e-9 and gr <= pr + 1e-9 and gr < LIMIT_MUL

    # Double brooms and dumbbells (up to n = 80)
    for d in [4, 10, 20, 40]:
        for m in [2, 5, 10, 20]:
            G = nx.path_graph(d)
            idx = d
            for _ in range(m): G.add_edge(0, idx); idx += 1
            for _ in range(m): G.add_edge(d - 1, idx); idx += 1
            pd, pr, _, _, _ = graph_extremes(nx.path_graph(idx))
            gd, gr, _, _, _ = graph_extremes(G)
            assert gd <= pd + 1e-9 and gr <= pr + 1e-9 and gr < LIMIT_MUL
            G2 = nx.path_graph(d)
            idx2 = d
            left = [0] + list(range(idx2, idx2 + m)); idx2 += m
            right = [d - 1] + list(range(idx2, idx2 + m)); idx2 += m
            for blk in (left, right):
                for i in blk:
                    for j in blk:
                        if i < j: G2.add_edge(i, j)
            pd2, pr2, _, _, _ = graph_extremes(nx.path_graph(idx2))
            gd2, gr2, _, _, _ = graph_extremes(G2)
            assert gd2 <= pd2 + 1e-9 and gr2 <= pr2 + 1e-9 and gr2 < LIMIT_MUL

    # Subdivided stars S(k, L) (up to n = 181)
    for k in [3, 4, 5, 6]:
        for L in [5, 15, 30]:
            G = nx.Graph()
            G.add_node(0)
            idx = 1
            for _ in range(k):
                prev = 0
                for _ in range(L):
                    G.add_edge(prev, idx); prev = idx; idx += 1
            pd, pr, _, _, _ = graph_extremes(nx.path_graph(idx))
            gd, gr, _, _, _ = graph_extremes(G)
            assert gd <= pd + 1e-9 and gr <= pr + 1e-9 and gr < LIMIT_MUL

    rng = random.Random(2026)
    for n in [12, 20, 40, 80, 150, 200]:
        pd, pr, _, _, _ = graph_extremes(nx.path_graph(n))
        trials = 10 if n <= 40 else 3
        for t in range(trials):
            T = nx.random_labeled_tree(n, seed=1000 * n + t)
            gd, gr, _, _, _ = graph_extremes(T)
            assert gd <= pd + 1e-9 and gr <= pr + 1e-9 and gr < LIMIT_MUL
        if n <= 20:
            G = nx.random_labeled_tree(n, seed=99 * n)
            cur_d, cur_r, _, _, _ = graph_extremes(G)
            for _ in range(150):
                G2 = G.copy()
                u, v = rng.sample(range(n), 2)
                if G2.has_edge(u, v):
                    G2.remove_edge(u, v)
                    if not nx.is_connected(G2):
                        continue
                else:
                    G2.add_edge(u, v)
                gd, gr, _, _, _ = graph_extremes(G2)
                assert gd <= pd + 1e-9 and gr <= pr + 1e-9 and gr < LIMIT_MUL
                if gr >= cur_r or rng.random() < 0.02:
                    G, cur_d, cur_r = G2, gd, gr

    print("Across the extended experiments, each graph's maximum excess and maximum ratio over r were at most the corresponding values for P_n. Every maximum ratio was below 1 + sqrt(2)/2.")


if __name__ == '__main__':
    verify_tree_sandwich()
    verify_caterpillars_and_equalities()
    verify_paths_unified_and_asymptotics()
    verify_spiders()
    verify_census()
    verify_extended_experiments()
    print("\nALL ASSERTIONS PASSED!")
