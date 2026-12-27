"""End-to-end demonstration of the methods in census.py on a small scale.

Downloads nothing and runs on a laptop CPU in about 40 seconds. The printed results come from networks
trained, programs solved and tables built here. The paper covers all 222 four-input and
616,126 five-input types with many more networks; this demonstration takes a few functions.

Steps
  [1/6] types of Boolean functions with 2, 3 and 4 inputs
  [2/6] Algorithm 1 on "sorted", 18e7 and random four-input functions, in the three designs of
        hidden rows
  [3/6] Algorithm 2: prices of these functions and of all their rivals
  [4/6] the rules (price, trained cost, kernels, mix, neighbour vote, low-degree, low-level, direct) against the
        answers of the networks, with an interval for the price rule, and the ceiling
  [5/6] tables of four features from synthetic data sets, real against shuffled labels
  [6/6] implementation checks against naive code, library routines or exact values
"""

import itertools
import time

import numpy as np
import torch
from scipy.stats import wilcoxon

import census as C

SORTED, F18E7 = 0x1BD8, 0x18E7
RANDOM_FUNCTIONS, STARTS = 6, 8
torch.set_num_threads(4)


def heading(k, text):
    print(f"\n[{k}/6] {text}  ({time.time() - T0:.0f} s)")


def compare(name, a, b, tolerance=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gap = float(np.max(np.abs(a - b)))
    word = "IDENTICAL" if gap == 0 else f"AGREE within {tolerance:g}" if gap <= tolerance else "*** DIFFERS ***"
    print(f"  {name:<66} {word}")
    return gap <= tolerance


T0 = time.time()

heading(1, "types")
for n in (2, 3, 4):
    codes, sizes = C.enumerate_types(n)
    print(f"  {n} inputs: {len(codes):>3} types, {sizes.sum():,} functions")
TYPES, SIZES = codes, sizes

heading(2, "census: share of hidden rows answered correctly, in percent")
picked = np.r_[np.uint32([SORTED, F18E7]), C.random_types(RANDOM_FUNCTIONS, 4, seed=5)]
labels = C.labels_of(picked, 4)
one, pair, half = C.hide_one_row(labels), C.hide_one_per_class(labels), C.hide_half(labels)
runs = {}
print("  function        one row             one per class       half of the rows")
print("                  tanh      ReLU      tanh      ReLU      tanh      ReLU")
for activation in C.ACTIVATIONS:
    share, fitted = C.census(labels, one, activation, STARTS)
    runs[activation] = [share > 0.5, fitted, C.accuracy_per_type(share, fitted)]
    for design in (pair, half):
        runs[activation].append(C.accuracy_per_type(*C.census(labels, design, activation, STARTS)))
for i, code in enumerate(picked):
    name = {SORTED: "sorted", F18E7: "18e7"}.get(int(code), f"{code:04x}")
    print(f"  {name:<10}" + "".join(f"{100 * runs[act][k][i]:>10.1f}" for k in (2, 3, 4) for act in C.ACTIVATIONS))

heading(3, "prices (the rivals are the same table with one row flipped)")
prices = {act: C.prices_with_rivals(picked, 4, act) for act in C.ACTIVATIONS}
print("  function          tanh: own, cheapest rival      ReLU: own, cheapest rival")
for i, code in enumerate(picked):
    name = {SORTED: "sorted", F18E7: "18e7"}.get(int(code), f"{code:04x}")
    t, r = prices["tanh"][i], prices["relu"][i]
    print(f"  {name:<12} {t[0]:>12.2f} {t[1:].min():>10.2f} {r[0]:>18.2f} {r[1:].min():>10.2f}")

heading(4, "agreement of each rule with the answers of the networks, in percent")
norms = {act: C.kernel_norms_with_rivals(picked, 4, C.network_kernel(4, act, 16)) for act in C.ACTIVATIONS}
table = {}
for act in C.ACTIVATIONS:
    right, fitted = runs[act][:2]
    rule = C.cheaper_table_rule(prices[act])
    hits = ((rule[:, :, None] == right) & fitted).sum((1, 2))
    low, high = C.bootstrap_interval(hits, fitted.sum((1, 2)))
    print(f"  {act}: price rule {100 * C.agreement(rule, right, fitted):.1f}, 95% interval over functions "
          f"{100 * low:.1f} to {100 * high:.1f}")
    everything = np.c_[picked, C.flip_row(picked, 4)]
    trained = C.trained_cost(C.labels_of(everything.ravel(), 4), act, starts=8, steps=1000).reshape(-1, 17)
    fixed = {"Gaussian kernel, eta 0.5, interpolating": C.gaussian_kernel(4, 0.5),
             "usual ReLU tangent kernel, interpolating": C.usual_relu_tangent_kernel(4),
             "equal layer weights, interpolating": C.equal_layer_kernel(4, act)}
    v, rho = C.fit_mix(prices[act], norms[act], right, fitted)
    units = C.unit_list(act, 4)
    direct = np.array([[C.direct_rule(row, r, act, units) * row[r] > 0 for r in range(16)] for row in labels[:2]])
    table[act] = {
        "price rule": C.agreement(rule, right, fitted),
        "trained cost": C.agreement(C.cheaper_table_rule(trained), right, fitted),
        "kernel rule": C.agreement(C.cheaper_table_rule(norms[act], C.TIE), right, fitted),
        "mix (weights fitted on the same functions)": C.agreement(
            C.mix_rule(prices[act], norms[act], v, rho), right, fitted),
        **{name: C.agreement(np.array([C.leave_one_out(k, row) * row > 0 for row in labels]), right, fitted)
           for name, k in fixed.items()},
        "neighbour vote (ties count one half)": C.agreement(C.neighbour_vote(labels), right, fitted),
        "low-degree fit (degree 1 for tanh, 2 for ReLU)": C.agreement(
            C.low_degree_fit(labels, 1 if act == "tanh" else 2), right, fitted),
        "low-level rule": C.agreement(C.low_level_rule(labels), right, fitted),
        "ceiling (rough estimate, see below)": C.ceiling(right[fitted.all(2)]),
        "price rule, first two functions": C.agreement(C.cheaper_table_rule(prices[act])[:2], right[:2], fitted[:2]),
        "direct rule, first two functions": C.agreement(direct, right[:2], fitted[:2]),
    }
print(f"  {'':<48}{'tanh':>7}{'ReLU':>8}")
for name in table["tanh"]:
    print(f"  {name:<48}{100 * table['tanh'][name]:>7.1f}{100 * table['relu'][name]:>8.1f}")

print("  The ceiling comes from only 128 hidden rows here, which leaves an error of one to two points, and the")
print("  mix was fitted on the same answers, so the mix can come out above the ceiling.")

heading(5, "synthetic data sets: weight of single inputs in tables of four features")
rng = np.random.default_rng(0)
difference = []
for d in range(6):
    raw = rng.standard_normal((3000, 8))
    score = raw @ (rng.standard_normal(8) * (rng.random(8) < 0.6)) + rng.standard_normal(3000)
    label = score > np.median(score)
    bits = np.column_stack([C.binarise(raw[:, j], numeric=True) for j in range(8)])
    weight = {"real": [], "shuffled": []}
    for four in C.feature_groups(C.usable_features(bits), count=20, seed=d):
        counts = C.four_feature_table(bits[:, list(four)], label)
        if counts is None:
            continue
        for kind, c in (("real", counts), ("shuffled", C.shuffle_labels(counts, rng))):
            weight[kind].append(C.level_weights(C.labels_of(C.label_types(c), 4))[0, 1])
    real, shuffled = np.mean(weight["real"]), np.mean(weight["shuffled"])
    difference.append(shuffled - real)
    print(f"  data set {d + 1}: {len(weight['real'])} tables, real {100 * real:5.1f}%   shuffled {100 * shuffled:5.1f}%")
p = C.wilcoxon_exact(difference)
print(f"  exact one-sided p over the data sets: {p:.4f}, after Holm with a second p of 0.04 (made up): "
      f"{C.holm([p, 0.04])[0]:.4f}")

heading(6, "implementation checks")
ok = []
ok.append(compare("numbers of types for 2, 3, 4 inputs against the known 4, 14, 222",
                  [len(C.enumerate_types(n)[0]) for n in (2, 3, 4)], [4, 14, 222]))
s = C.sorted_labels()
ok.append(compare("Eq. (8) for 'sorted' against its definition, all 16 rows", C.sorted_formula(), s))
value, sigma = C.price(s, "relu")
ok.append(compare("price of 'sorted' for ReLU against the exact 4 sqrt(6), relative",
                  value / (4 * 6 ** 0.5), 1, tolerance=C.PRICE_TOLERANCE))

kernel = C.network_kernel(4, "tanh", 16)


def refit(k, y, r):
    """kernel regression solved from scratch without row r"""
    seen = np.delete(np.arange(16), r)
    return k[r, seen] @ np.linalg.solve(k[np.ix_(seen, seen)], y[seen])


y = labels[3]
ok.append(compare("leave-one-out formula (Lemma 3) against 16 separate fits",
                  C.leave_one_out(kernel, y), [refit(kernel, y, r) for r in range(16)], 1e-8))
ok.append(compare("Theorem 2 on 'sorted' against 16 separate fits",
                  np.full(16, C.harmonic_mean_margin(kernel, s)), [s[r] * refit(kernel, s, r) for r in range(16)], 1e-8))

vote = [[(np.sign(row[r] * sum(row[q] for q in range(16) if bin(q ^ r).count("1") == 1)) + 1) / 2 for r in range(16)]
        for row in labels]
ok.append(compare("neighbour vote against a loop over pairs of rows", C.neighbour_vote(labels), vote))


def least_squares(y, r, degree):
    """the visible rows fitted by a library routine, read at row r"""
    n = int(np.log2(len(y)))
    x, seen = C.inputs(n), np.delete(np.arange(len(y)), r)
    terms = np.column_stack([x[:, [j for j in range(n) if s >> j & 1]].prod(1)
                             for s in range(len(y)) if bin(s).count("1") <= degree])
    value = y[r] * (terms[r] @ np.linalg.lstsq(terms[seen], y[seen], rcond=None)[0])
    return 0.5 if abs(value) < 1e-9 else float(value > 0)


for d in (1, 2):
    ok.append(compare(f"low-degree fit, degree {d}, against a least-squares routine", C.low_degree_fit(labels, d),
                      [[least_squares(row, r, d) for r in range(16)] for row in labels]))
five = C.labels_of(np.random.default_rng(0).integers(0, 2 ** 32, 8, dtype=np.uint64), 5)
ok.append(compare("low-degree fit, degree 2, five inputs, with ties", C.low_degree_fit(five, 2),
                  [[least_squares(row, r, 2) for r in range(32)] for row in five]))


def smallest_code(code):
    """type of one function by trying every renaming and negation on a dictionary of rows"""
    rows = list(itertools.product((0, 1), repeat=4))                      # digits, lowest first
    value = {x: code >> sum(d << j for j, d in enumerate(x)) & 1 for x in rows}
    return min(sum((value[tuple(x[order[j]] ^ negate[j] for j in range(4))] ^ out) << sum(d << j for j, d in enumerate(x))
                   for x in rows)
               for order in itertools.permutations(range(4)) for negate in rows for out in (0, 1))


ok.append(compare("types of the rivals of two functions against a search over dictionaries",
                  C.canonical(C.flip_row(picked[:2], 4).ravel(), 4),
                  [smallest_code(int(c) ^ (1 << r)) for c in picked[:2] for r in range(16)]))

sample = np.random.default_rng(3).standard_normal(12)
ok.append(compare("exact signed-rank test against SciPy", C.wilcoxon_exact(sample),
                  wilcoxon(sample, alternative="less", method="exact").pvalue, 1e-12))


def gradient_kernel(width, networks, seed=0):
    """average inner product of autograd gradients at the starting weights, tanh, four inputs"""
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(C.inputs(4))
    w = (torch.randn(networks, 4, width, generator=g, dtype=torch.float64) / 2).requires_grad_()
    b = torch.randn(networks, 1, width, generator=g, dtype=torch.float64).requires_grad_()
    a = (torch.randn(networks, width, 1, generator=g, dtype=torch.float64) / width ** 0.5).requires_grad_()
    out = (torch.tanh(x @ w + b) @ a).squeeze(-1)
    rows = []
    for r in range(16):
        grads = torch.autograd.grad(out[:, r].sum(), (w, b, a), retain_graph=True)
        rows.append(torch.cat([q.reshape(networks, -1) for q in grads], 1))
    j = torch.stack(rows, 1)
    return (j @ j.transpose(1, 2)).mean(0).numpy() + 1        # + 1 from the output constant


reference = gradient_kernel(16, 4000)
ok.append(compare("Eq. (6) against gradients of 4,000 random networks, relative",
                  kernel / kernel.max(), reference / kernel.max(), 0.02))
print(f"\n{'all checks passed' if all(ok) else 'SOME CHECKS FAILED'} in {time.time() - T0:.0f} s")
raise SystemExit(0 if all(ok) else 1)
