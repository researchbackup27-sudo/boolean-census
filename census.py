"""Reference implementation for the paper

    "Which functions do neural networks get wrong?
     A census of small networks on Boolean functions"

Every function below corresponds to a definition, an algorithm or a named rule of the paper.
Settings that affect results are module constants or arguments.

Map from the paper to the code
  types of functions (Section 3.1) ............ enumerate_types, canonical, random_types
  levels of a function (Section 3.1) .......... level_weights
  three designs of hidden rows (Section 4.1) .. hide_one_row, hide_one_per_class, hide_half
  networks and training (Section 5.1) ......... train_networks
  Algorithm 1, the census ..................... census, accuracy_per_type, weighted_mean
  Algorithm 2, the price of a table ........... price, prices_with_rivals
  trained cost (Section 4.2) .................. trained_cost
  kernel of a network, Eq. (6) ................ network_kernel
  kernel norm (Section 4.3) ................... kernel_norm, kernel_norms_with_rivals
  leave-one-out regression (Section 3.3) ...... leave_one_out, harmonic_mean_margin
  price rule, kernel rule ..................... cheaper_table_rule
  mix of both costs, Eq. (7) .................. fit_mix, mix_rule
  other rules (Section 5.3) ................... neighbour_vote, low_degree_fit, low_level_rule,
                                                direct_rule, gaussian_kernel,
                                                usual_relu_tangent_kernel, equal_layer_kernel
  agreement and ceiling (Sections 5.3, 5.6) ... agreement, ceiling, bootstrap_interval
  real tables (Section 5.4) ................... binarise, usable_features, feature_groups,
                                                four_feature_table, label_types, shuffle_labels
  tests over data sets (Section 5.4) .......... wilcoxon_exact, holm
  "sorted", Eq. (8) ........................... sorted_labels, sorted_formula

Conventions. A function of n inputs is a table with N = 2**n rows. Row i has the inputs
x_j = 1 - 2 * (binary digit j of i, counted from the lowest). Labels are +1 / -1. The code of a
function is the integer whose bit i is 1 where the label of row i is -1.
"""

import itertools
from math import comb

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.stats import binom, rankdata
from sklearn.svm import SVC

ACTIVATIONS = ("tanh", "relu")
WIDTHS = (16, 64, 256)
STEPS = 1000                 # Adam steps on all visible rows
LEARNING_RATE = 0.01
PAIRS_PER_TYPE = 16          # random choices of hidden rows in the second and third design
PRICE_TOLERANCE = 0.002      # stop when no unit found breaks the dual by more than this
PRICE_ROUNDS = 250
WEIGHT_PENALTY = 0.01        # weight of the squared weights in the trained cost
KERNEL_SAMPLES = 400_000     # random units for the averages A and B in Eq. (6)
MIX_GRID = np.linspace(0, 1, 41)
LOG_CUT = 3.0                # each logarithm in Eq. (7) is cut off here
TIE = 1e-6                   # relative margin below which two kernel norms count as equal
RADII = {"relu": (1.0,), "tanh": (0.5, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5)}   # lengths of listed units


# ---------------------------------------------------------------- functions and types

def inputs(n):
    """(N, n) array of the input vectors, entries +1 / -1."""
    return np.array([[1 - 2 * ((i >> j) & 1) for j in range(n)] for i in range(2 ** n)], float)


def labels_of(codes, n):
    """(len(codes), N) array of +1 / -1 labels."""
    codes = np.atleast_1d(np.asarray(codes, dtype=np.uint32))
    return 1.0 - 2.0 * ((codes[:, None] >> np.arange(2 ** n, dtype=np.uint32)) & 1)


def codes_of(labels):
    """Inverse of labels_of."""
    bits = (np.atleast_2d(labels) < 0).astype(np.uint64)
    return (bits << np.arange(bits.shape[1], dtype=np.uint64)).sum(1).astype(np.uint32)


def canonical(codes, n):
    """Smallest code in the type of each function (one code or an array): over all renamings of
    inputs, negations of inputs and negation of the output."""
    labels = labels_of(codes, n)
    best = np.full(len(labels), 2 ** 32 - 1, dtype=np.uint32)
    rows = np.arange(2 ** n)
    for order in itertools.permutations(range(n)):
        renamed = sum(((rows >> order[j]) & 1) << j for j in range(n))
        for mask in range(2 ** n):
            image = codes_of(labels[:, renamed ^ mask])
            best = np.minimum(best, np.minimum(image, codes_of(-labels[:, renamed ^ mask])))
    return best


def enumerate_types(n):
    """All types of n-input functions for n <= 4: smallest codes and numbers of functions.
    The 616,126 types of five inputs are listed by types.c."""
    if n > 4:
        raise ValueError("use types.c for five inputs")
    return np.unique(canonical(np.arange(2 ** 2 ** n, dtype=np.uint32), n), return_counts=True)


def load_types(path, n):
    """Codes and sizes written by types.c."""
    pairs = np.fromfile(path, dtype="<u4").reshape(-1, 2)
    if int(pairs[:, 1].astype(np.uint64).sum()) != 2 ** 2 ** n:
        raise ValueError("the sizes do not add up to all functions")
    return pairs[:, 0].copy(), pairs[:, 1].astype(np.int64)


def random_types(count, n, seed=0):
    """Types of uniformly random functions, that is, types drawn in proportion to their size."""
    draws = np.random.default_rng(seed).integers(0, 2 ** 2 ** n, count, dtype=np.uint64)
    return canonical(draws.astype(np.uint32), n)


def level_weights(labels):
    """(functions, n + 1) array: weight on the constant, single inputs, pairs, triples, ..."""
    labels = np.atleast_2d(labels)
    size = labels.shape[1]
    n = int(np.log2(size))
    x = inputs(n)
    weights = np.zeros((len(labels), n + 1))
    for subset in range(size):
        members = [j for j in range(n) if subset >> j & 1]
        weights[:, len(members)] += (labels @ x[:, members].prod(1) / size) ** 2
    return weights


def flip_row(codes, n):
    """(functions, N) array of the codes of the rivals: column r differs in row r only."""
    return np.atleast_1d(np.asarray(codes, dtype=np.uint32))[:, None] ^ (np.uint32(1) << np.arange(2 ** n, dtype=np.uint32))


# ---------------------------------------------------------------- designs of hidden rows

def hide_one_row(labels):
    """(functions, N, N) boolean array; choice r hides row r."""
    functions, size = labels.shape
    return np.broadcast_to(np.eye(size, dtype=bool), (functions, size, size)).copy()


def hide_one_per_class(labels, choices=PAIRS_PER_TYPE, seed=0):
    """One hidden row of each class. Functions with fewer than two rows in a class have no
    valid choice; their masks stay empty."""
    rng = np.random.default_rng(seed)
    hidden = np.zeros((len(labels), choices, labels.shape[1]), dtype=bool)
    for f, row in enumerate(labels):
        plus, minus = np.where(row > 0)[0], np.where(row < 0)[0]
        if min(len(plus), len(minus)) < 2:
            continue
        pairs = list(itertools.product(plus, minus))
        for c, k in enumerate(rng.permutation(len(pairs))[:choices]):
            hidden[f, c, list(pairs[k])] = True
    return hidden


def hide_half(labels, choices=PAIRS_PER_TYPE, seed=0):
    """A random half of the rows; the masks do not depend on the activation."""
    rng = np.random.default_rng(seed)
    functions, size = labels.shape
    hidden = np.zeros((functions, choices, size), dtype=bool)
    for f in range(functions):
        for c in range(choices):
            hidden[f, c, rng.permutation(size)[:size // 2]] = True
    return hidden


# ---------------------------------------------------------------- networks

TORCH_ACTIVATION = {"tanh": torch.tanh, "relu": torch.relu, "gelu": torch.nn.functional.gelu,
                    "sigmoid": torch.sigmoid, "sine": torch.sin, "erf": torch.erf,
                    "softplus": torch.nn.functional.softplus, "absolute value": torch.abs,
                    "square": torch.square}


def train_networks(labels, hidden, activation="tanh", width=16, depth=1, steps=STEPS,
                   learning_rate=LEARNING_RATE, scale=1.0, optimiser="adam", weight_penalty=0.0,
                   seed=0, device="cpu"):
    """Trains one network per row of `labels` (B, N) on the rows where `hidden` (B, N) is False.

    Input weights start with variance 1/n, shifts with variance 1, output weights with variance
    1/width, the output constant at zero; `scale` multiplies all of them. The loss is the sum of
    the logistic losses over the visible rows, plus weight_penalty times the squared weights
    without the output constant. The optimiser is "adam" (default decay rates) or "momentum"
    (gradient descent with momentum 0.9); every step uses all visible rows. Returns outputs (B, N),
    losses (B,) and squared weights (B,)."""
    if optimiser not in ("adam", "momentum"):
        raise ValueError('optimiser must be "adam" or "momentum"')
    nets, size = labels.shape
    n = int(np.log2(size))
    x = torch.tensor(inputs(n), dtype=torch.float32, device=device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    visible = torch.tensor(~np.asarray(hidden, dtype=bool), dtype=torch.float32, device=device)
    act = TORCH_ACTIVATION[activation]
    generator = torch.Generator(device=device).manual_seed(int(seed))
    sizes = [n] + [width] * depth + [1]

    def normal(*shape):
        return scale * torch.randn(*shape, device=device, generator=generator)

    weights = [normal(nets, a, b) / a ** 0.5 for a, b in zip(sizes, sizes[1:])]
    shifts = [normal(nets, 1, b) for b in sizes[1:-1]]
    constant = torch.zeros(nets, 1, 1, device=device)
    parameters = weights + shifts + [constant]
    for p in parameters:
        p.requires_grad_()
    if optimiser == "adam":
        step = torch.optim.Adam(parameters, lr=learning_rate)
    else:
        step = torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9)

    def evaluate():
        h = x
        for w, b in zip(weights[:-1], shifts):
            h = act(h @ w + b)
        out = (h @ weights[-1] + constant).squeeze(-1)
        loss = (torch.nn.functional.softplus(-y * out) * visible).sum(1)
        squared = sum((p ** 2).flatten(1).sum(1) for p in weights + shifts)
        return out, loss, squared

    for _ in range(steps):
        _, loss, squared = evaluate()
        step.zero_grad(set_to_none=True)
        (loss + weight_penalty * squared).sum().backward()
        step.step()
    with torch.no_grad():
        out, loss, squared = evaluate()
    return out.cpu().numpy(), loss.cpu().numpy(), squared.cpu().numpy()


def census(labels, hidden, activation, starts, batch=20_000, seed=0, **training):
    """Algorithm 1. labels (F, N), hidden (F, C, N). Returns two arrays (F, C, starts): the share
    of hidden rows answered correctly, and whether the network fits every visible row. Choices
    without a hidden row are marked as not fitted."""
    functions, choices, size = hidden.shape
    used = hidden.any(2)
    share = np.zeros((functions, choices, starts))
    fitted = np.zeros((functions, choices, starts), dtype=bool)
    jobs = [(f, c, s) for f, c in zip(*np.where(used)) for s in range(starts)]
    for b, first in enumerate(range(0, len(jobs), batch)):
        f, c, s = np.array(jobs[first:first + batch]).T
        out, _, _ = train_networks(labels[f], hidden[f, c], activation, seed=seed + b, **training)
        right = (out > 0) == (labels[f] > 0)
        mask = hidden[f, c]
        fitted[f, c, s] = (right | mask).all(1)
        share[f, c, s] = (right & mask).sum(1) / mask.sum(1)
    return share, fitted


def accuracy_per_type(share, fitted):
    """Share of right answers on hidden rows over the fitted networks; nan where none fits."""
    count = fitted.sum((1, 2))
    total = np.where(fitted, share, 0).sum((1, 2))
    return np.divide(total, count, out=np.full(len(count), np.nan), where=count > 0)


def weighted_mean(values, sizes):
    ok = ~np.isnan(values)
    return float((values[ok] * sizes[ok]).sum() / sizes[ok].sum())


def trained_cost(labels, activation, starts, steps, width=16, seed=0):
    """Lowest value of loss plus WEIGHT_PENALTY times squared weights on the complete table.
    The paper uses 8 starts and 2,000 steps for five inputs, 64 and 4,000 for four."""
    repeated = np.repeat(labels, starts, axis=0)
    _, loss, squared = train_networks(repeated, np.zeros_like(repeated, dtype=bool), activation,
                                      width=width, steps=steps, weight_penalty=WEIGHT_PENALTY, seed=seed)
    return (loss + WEIGHT_PENALTY * squared).reshape(len(labels), starts).min(1)


# ---------------------------------------------------------------- the price of a table

def _check(activation):
    if activation not in ACTIVATIONS:
        raise ValueError(f"prices and kernels exist for {ACTIVATIONS} only, not for {activation!r}")


def _phi(h, activation):
    _check(activation)
    return np.maximum(h, 0) if activation == "relu" else np.tanh(h)


def _dphi(h, activation):
    _check(activation)
    return (h > 0).astype(float) if activation == "relu" else 1 - np.tanh(h) ** 2


def unit_list(activation, n):
    """The list L: input weights in {-2, ..., 2}, shifts from -n to n in half steps, scaled to the
    lengths in RADII. Returns the units theta = (w, b) and the columns phi(<w,x>+b) / (2 |theta|)."""
    _check(activation)
    x1 = np.c_[inputs(n), np.ones(2 ** n)]
    w = np.array([v for v in itertools.product(range(-2, 3), repeat=n) if any(v)], float)
    b = np.arange(-n, n + 0.5, 0.5)
    theta = np.c_[np.repeat(w, len(b), axis=0), np.tile(b, len(w))]
    theta = np.unique((theta / np.linalg.norm(theta, axis=1, keepdims=True)).round(9), axis=0)
    theta = np.concatenate([r * theta for r in RADII[activation]])
    columns = _phi(x1 @ theta.T, activation) / (2 * np.linalg.norm(theta, axis=1))
    varies = np.abs(columns - columns.mean(0)).max(0) > 1e-6
    theta, columns = theta[varies], columns[:, varies]
    _, first = np.unique(columns.round(6), axis=1, return_index=True)
    return theta[first], columns[:, first]


def _solve_dual(columns, labels):
    """Linear program (5) over the given units. Returns the value and the weights u."""
    m = (columns * labels[:, None]).T
    result = linprog(-np.ones(len(labels)), A_ub=np.r_[m, -m], b_ub=np.ones(2 * len(m)),
                     A_eq=labels[None], b_eq=[0.0], bounds=(0, 1e4), method="highs")
    if result.x is None:
        raise RuntimeError("the linear program was not solved: " + result.message)
    return -result.fun, result.x, result


def _climb(theta, q, activation, n, steps=60):
    """Gradient ascent of units on |sum_x q(x) phi(<w,x>+b)| / (2 |theta|), with Adam-like steps."""
    x1 = np.c_[inputs(n), np.ones(2 ** n)]
    mean, var = np.zeros_like(theta), np.zeros_like(theta)
    for t in range(1, steps + 1):
        h = x1 @ theta.T
        length = np.linalg.norm(theta, axis=1, keepdims=True)
        value = (q @ _phi(h, activation))[:, None]
        slope = (q[:, None] * _dphi(h, activation)).T @ x1
        gradient = np.sign(value) * (slope / (2 * length) - value * theta / (2 * length ** 3))
        mean = 0.9 * mean + 0.1 * gradient
        var = 0.99 * var + 0.01 * gradient ** 2
        rate = 0.05 * (1 - t / (steps + 1))
        theta = theta + rate * (mean / (1 - 0.9 ** t)) / (np.sqrt(var / (1 - 0.99 ** t)) + 1e-9)
    return _phi(x1 @ theta.T, activation) / (2 * np.linalg.norm(theta, axis=1))


def price(labels, activation, units=None):
    """Algorithm 2. Returns (P, sigma): as far as the search for units can see, the price of the
    table lies between P / sigma and P. For ReLU the price is the lowest cost of a network of any
    width that fits the table with margin 1; for tanh it is a lower bound on that cost."""
    labels = np.asarray(labels, float)
    n = int(np.log2(len(labels)))
    if abs(labels.sum()) == len(labels):
        return 0.0, 1.0
    theta, columns = units if units is not None else unit_list(activation, n)
    chosen = np.random.default_rng(0).choice(len(theta), min(300, len(theta)), replace=False)
    extra = np.zeros((len(labels), 0))
    for _ in range(PRICE_ROUNDS):
        value, u, _ = _solve_dual(np.c_[columns[:, chosen], extra], labels)
        q = u * labels
        left = np.abs(q @ columns)
        top = np.argsort(-left)[:100]
        violated = top[left[top] > 1 + 1e-4]
        if left.max() > 1.02:
            chosen = np.union1d(chosen, violated)
            continue
        found = _climb(theta[top[:48]], q, activation, n)
        reached = np.abs(q @ found)
        sigma = max(1.0, reached.max(), left.max())
        if sigma <= 1 + PRICE_TOLERANCE:
            break
        extra = np.c_[extra, found[:, reached > 1 + PRICE_TOLERANCE / 4]]
        chosen = np.union1d(chosen, violated)
    return value, sigma


def prices_with_rivals(codes, n, activation):
    """(functions, N + 1) array: price of each function, then of its N rivals. All functions of a
    type have the same price (Proposition 2), so each type is computed once."""
    codes = np.atleast_1d(np.asarray(codes, dtype=np.uint32))
    table = canonical(np.c_[codes, flip_row(codes, n)].ravel(), n)
    types, where = np.unique(table, return_inverse=True)
    units = unit_list(activation, n)
    values = np.array([price(row, activation, units)[0] for row in labels_of(types, n)])
    return values[where.ravel()].reshape(len(codes), 2 ** n + 1)


def direct_rule(labels, row, activation, units=None):
    """Output at the hidden row of a cheapest network that fits the other rows with margin 1. The
    sign is the answer of the rule; the value itself is approximate, because the network is read
    off the last linear program."""
    labels = np.asarray(labels, float)
    n = int(np.log2(len(labels)))
    seen = np.delete(np.arange(len(labels)), row)
    if abs(labels[seen].sum()) == len(seen):
        return float(labels[seen][0])
    theta, columns = units if units is not None else unit_list(activation, n)
    chosen = np.random.default_rng(0).choice(len(theta), min(300, len(theta)), replace=False)
    extra = np.zeros((len(labels), 0))
    for _ in range(PRICE_ROUNDS):
        used = np.c_[columns[:, chosen], extra]
        _, u, result = _solve_dual(used[seen], labels[seen])
        q = np.zeros(len(labels))
        q[seen] = u * labels[seen]
        left = np.abs(q @ columns)
        top = np.argsort(-left)[:100]
        violated = top[left[top] > 1 + 1e-4]
        if left.max() > 1.02:
            chosen = np.union1d(chosen, violated)
            continue
        found = _climb(theta[top[:48]], q, activation, n)
        reached = np.abs(q @ found)
        if max(reached.max(), left.max()) <= 1 + PRICE_TOLERANCE:
            break
        extra = np.c_[extra, found[:, reached > 1 + PRICE_TOLERANCE / 4]]
        chosen = np.union1d(chosen, violated)
    # the multipliers of the constraints are the output weights of the cheapest network
    multiplier = -result.ineqlin.marginals
    k = used.shape[1]
    network = used @ (multiplier[:k] - multiplier[k:])
    active = u > 1e-7                                   # these rows have margin exactly 1
    constant = np.median(labels[seen][active] - network[seen][active])
    return float(network[row] + constant)


# ---------------------------------------------------------------- kernels

def _layer_averages(n, activation, samples, seed):
    """A and B in Eq. (6): averages of phi(h) phi(h') and phi'(h) phi'(h') over random units.
    They depend only on the number of inputs in which two rows differ and are averaged over it."""
    x = inputs(n)
    rng = np.random.default_rng(seed)
    h = x @ (rng.standard_normal((n, samples)) / n ** 0.5) + rng.standard_normal(samples)
    phi, dphi = _phi(h, activation), _dphi(h, activation)
    distance = ((n - x @ x.T) / 2).round().astype(int)

    def symmetric(k):
        return np.array([k[distance == d].mean() for d in range(n + 1)])[distance]

    return symmetric(phi @ phi.T / samples), symmetric(dphi @ dphi.T / samples)


def network_kernel(n, activation, width, samples=KERNEL_SAMPLES, seed=0):
    """Eq. (6): expected inner product of the gradients of a network at its starting weights."""
    a, b = _layer_averages(n, activation, samples, seed)
    return width * a + b * (inputs(n) @ inputs(n).T + 1) + 1


def equal_layer_kernel(n, activation, samples=KERNEL_SAMPLES, seed=0):
    """Tangent kernel with equal layer weights: A + B (<x,x'> + 1)."""
    a, b = _layer_averages(n, activation, samples, seed)
    return a + b * (inputs(n) @ inputs(n).T + 1)


def usual_relu_tangent_kernel(n):
    """Tangent kernel of an infinitely wide ReLU network whose input weights and shifts start
    with the same variance."""
    c = np.clip((inputs(n) @ inputs(n).T + 1) / (n + 1), -1, 1)
    angle = np.pi - np.arccos(c)
    return (2 * c * angle + np.sqrt(1 - c ** 2)) / np.pi


def gaussian_kernel(n, eta):
    """exp(-eta |x - x'|^2)."""
    return np.exp(-2 * eta * (n - inputs(n) @ inputs(n).T))


def kernel_norm(kernel, labels):
    """Least norm of a function q in the space of the kernel with f(x) (q(x) + c) >= 1 on every
    row for some constant c: a support vector machine without slack."""
    if abs(np.sum(labels)) == len(labels):
        return 0.0
    scale = kernel[0, 0]
    machine = SVC(C=1e8, kernel="precomputed", tol=1e-8).fit(kernel / scale, labels)
    return float(np.sqrt(np.abs(machine.dual_coef_).sum() / scale))


def kernel_norms_with_rivals(codes, n, kernel):
    """(functions, N + 1) array: kernel norm of each function, then of its N rivals."""
    codes = np.atleast_1d(np.asarray(codes, dtype=np.uint32))
    table = np.c_[codes, flip_row(codes, n)]
    return np.array([[kernel_norm(kernel, row) for row in labels_of(line, n)] for line in table])


def leave_one_out(kernel, labels, ridge=0.0):
    """Predictions p_r of kernel ridge regression fitted without row r (Lemma 3); ridge = 0 is
    interpolation."""
    inverse = np.linalg.inv(kernel + ridge * np.eye(len(kernel)))
    return labels - (inverse @ labels) / np.diag(inverse)


def harmonic_mean_margin(kernel, labels, ridge=0.0):
    """Right-hand side of Theorem 2, 1 - H / mu_d, for a function with all weight on level d."""
    eigenvalues = np.linalg.eigvalsh(kernel + ridge * np.eye(len(kernel)))
    harmonic = len(eigenvalues) / (1 / eigenvalues).sum()
    mu = labels @ (kernel @ labels) / len(labels) + ridge
    return 1 - harmonic / mu


# ---------------------------------------------------------------- rules

def cheaper_table_rule(costs, tie=0.0):
    """True where the rival costs more than the function itself, that is, where the rule expects a
    right answer. `costs` has the layout of prices_with_rivals. Used for the price rule and, with
    tie = TIE, for the kernel rule. Equal costs count as a wrong answer here. On four inputs the
    paper scores two prices closer than 0.2% of the largest price as one half; on five inputs a
    function and its rival never have the same type, and no such rule is needed."""
    return costs[:, 1:] > costs[:, :1] * (1 + tie)


def _log_ratio(costs, floor=1e-3):
    ratio = np.log(np.maximum(costs[:, 1:], floor) / np.maximum(costs[:, :1], floor))
    return np.clip(ratio, -LOG_CUT, LOG_CUT)


def mix_rule(prices, norms, v, rho):
    """Eq. (7): True where the weighted sum of the two log cost ratios is positive."""
    return (1 - v) * _log_ratio(prices) + v * rho * _log_ratio(norms) > 0


def fit_mix(prices, norms, right, fitted):
    """Chooses v on MIX_GRID for the best agreement with the networks; rho gives both logarithms
    the same standard deviation. Returns v and rho."""
    rho = _log_ratio(prices).std() / _log_ratio(norms).std()
    scores = [agreement(mix_rule(prices, norms, v, rho), right, fitted) for v in MIX_GRID]
    return float(MIX_GRID[int(np.argmax(scores))]), float(rho)


def neighbour_vote(labels):
    """1 where most rows that differ from the hidden row in one input carry its label, 0 where most
    do not. With an even number of inputs the vote can be tied; ties give one half."""
    n = int(np.log2(labels.shape[1]))
    rows = np.arange(labels.shape[1])
    return np.sign(labels * sum(labels[:, rows ^ (1 << j)] for j in range(n))) / 2 + 0.5


def low_degree_fit(labels, degree):
    """1 where the least-squares fit of the visible rows by products of at most `degree` inputs has the
    sign of the hidden label, 0 where it has the other sign, one half where it is zero. The paper uses
    degree 1 for tanh and 2 for ReLU. The degree must be below the number of inputs."""
    count = labels.shape[1]
    n = int(np.log2(count))
    if degree >= n:
        raise ValueError("degree must be below the number of inputs")
    x = inputs(n)
    products = np.column_stack([x[:, list(s)].prod(1) for d in range(degree + 1)
                                for s in itertools.combinations(range(n), d)])
    leverage = products.shape[1] / count
    margin = labels * (labels @ products @ products.T / count) - leverage
    return np.sign(np.where(np.abs(margin) < 1e-9, 0, margin)) / 2 + 0.5


def low_level_rule(labels):
    """True where the interpolating function without weight on the highest level is right."""
    n = int(np.log2(labels.shape[1]))
    parity = inputs(n).prod(1)
    return 1 - labels * parity * (labels @ parity)[:, None] > 0


def agreement(rule, right, fitted):
    """Share of the answers of fitted networks that the rule names. rule (F, N), with one half for
    ties; right and fitted (F, N, starts)."""
    return float((np.where(right, rule[:, :, None], 1 - rule[:, :, None] * 1.0) * fitted).sum() / fitted.sum())


def ceiling(right, steps=20_000):
    """Estimated agreement of the best fixed answer per hidden row, from right answers (rows,
    starts). Pass only rows on which every start fitted its visible rows. Maximum-likelihood
    distribution of the chance p of a right answer on a grid, then the mean of max(p, 1 - p)."""
    rows, starts = right.shape
    counts = np.bincount(right.sum(1).astype(int), minlength=starts + 1) / rows
    grid = np.linspace(0, 1, 101)
    likelihood = binom.pmf(np.arange(starts + 1)[:, None], starts, grid)
    q = np.full(len(grid), 1 / len(grid))
    for _ in range(steps):
        q = q * ((counts / np.maximum(likelihood @ q, 1e-300)) @ likelihood)
    return float((q * np.maximum(grid, 1 - grid)).sum())


def bootstrap_interval(numerator, denominator, resamples=4000, seed=0):
    """95% percentile interval of sum(numerator) / sum(denominator), resampling function types."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(numerator), (resamples, len(numerator)))
    ratio = np.asarray(numerator, float)[pick].sum(1) / np.asarray(denominator, float)[pick].sum(1)
    return tuple(np.percentile(ratio, [2.5, 97.5]))


# ---------------------------------------------------------------- real tables

def binarise(column, numeric):
    """Numeric: above the median, missing values set to the median first. Categorical: equal to
    the most common value."""
    if numeric:
        values = np.asarray(column, float)
        median = np.nanmedian(values)
        return np.where(np.isnan(values), median, values) > median
    values = np.asarray(column).astype(str)
    names, counts = np.unique(values, return_counts=True)
    return values == names[np.argmax(counts)]


def usable_features(bits, smallest_side=0.2):
    """Indices of the binary features (columns) whose rarer value holds at least this share of the
    rows; the others are dropped before tables are built."""
    share = np.asarray(bits, dtype=float).mean(0)
    return np.where(np.minimum(share, 1 - share) >= smallest_side)[0]


def feature_groups(features, count=5000, seed=0):
    """Up to `count` different random groups of four features."""
    features = np.asarray(features)
    if comb(len(features), 4) <= count:
        return [tuple(g) for g in itertools.combinations(features.tolist(), 4)]
    rng = np.random.default_rng(seed)
    groups = set()
    while len(groups) < count:
        groups.add(tuple(sorted(rng.choice(features, 4, replace=False).tolist())))
    return sorted(groups)


def four_feature_table(bits, label, minimum=5):
    """Counts of both classes in the 16 combinations of four binary features (rows, 4). `label` holds
    0 / 1 or False / True. Returns an array (16, 2), or None if a combination occurs fewer than
    `minimum` times."""
    label = np.asarray(label).astype(int)
    if not np.isin(label, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    cell = np.asarray(bits, dtype=int) @ (1 << np.arange(4))
    counts = np.stack([np.bincount(cell[label == c], minlength=16) for c in (0, 1)], axis=1)
    return counts if counts.sum(1).min() >= minimum else None


def label_types(counts, reading="rate"):
    """Type of the table. reading "rate": is the class rate of a combination above that of the
    data set; "majority": is class 1 the majority."""
    if reading not in ("rate", "majority"):
        raise ValueError('reading must be "rate" or "majority"')
    total = counts.sum(1)
    if reading == "rate":
        one = counts[:, 1] / total > counts[:, 1].sum() / total.sum()
    else:
        one = 2 * counts[:, 1] > total
    return canonical(codes_of(np.where(one, -1, 1)), 4)[0]


def shuffle_labels(counts, rng):
    """Shuffles the class labels among the rows behind a table; keeps the number of rows per
    combination and the total number of positive labels."""
    total = counts.sum(1)
    ones = rng.multivariate_hypergeometric(total, counts[:, 1].sum())
    return np.stack([total - ones, ones], axis=1)


def wilcoxon_exact(differences):
    """Exact one-sided Wilcoxon signed-rank test that the differences tend to be negative. Zeros
    are dropped, ties get average ranks."""
    d = np.round(np.asarray(differences, float), 12)
    if np.isnan(d).any():
        raise ValueError("differences contain nan")
    d = d[d != 0]
    ranks = np.round(2 * rankdata(np.abs(d))).astype(int)
    law = np.zeros(ranks.sum() + 1)
    law[0] = 1.0
    for r in ranks:
        moved = np.zeros_like(law)
        moved[r:] = law[:-r]
        law = (law + moved) / 2
    return float(law[:ranks[d > 0].sum() + 1].sum())


def holm(p_values):
    """Holm's correction."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    corrected = np.empty(len(p))
    corrected[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return corrected


# ---------------------------------------------------------------- "sorted"

def sorted_labels():
    """1 on the rows of the four-input cube whose entries rise or fall, -1 elsewhere."""
    x = inputs(4)
    step = np.diff(x, axis=1)
    return np.where((step >= 0).all(1) | (step <= 0).all(1), 1.0, -1.0)


def sorted_formula():
    """Eq. (8), a network with four ReLU units and total cost 4 sqrt(6)."""
    x1, x2, x3, x4 = inputs(4).T
    return 0.5 * (np.abs(x2 + 2 * x3 + x4) - np.abs(2 * x1 - x2 + x4))
