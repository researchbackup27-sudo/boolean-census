# boolean-census

Reference implementation and formal proofs for:

**Which functions do neural networks get wrong? A census of small networks on Boolean functions**

## Contents

- `census.py`: the methods of the paper. Types of Boolean functions and their levels, the three designs of
  hidden rows, the training of one-hidden-layer networks (Algorithm 1), the price of a table by a linear
  program over hidden units (Algorithm 2), the trained cost, the kernel of a network at its starting weights
  and the kernel norm, the price rule, the kernel rule and the mix of both, the neighbour vote, the
  low-degree fit, the low-level rule and the direct rule, the ceiling, tables of four features from a data
  set with shuffled labels as reference, and the exact signed-rank test with Holm's correction.
- `demo.py`: runs these methods on a few four-input functions and on synthetic data sets, then checks the
  implementation against naive code, library routines and exact values. Needs no data set, downloads nothing,
  and finishes in about 40 seconds on a laptop CPU.
- `types.c`: lists one function per type and the size of every type, for up to five inputs.
- `lean/`: formal proofs, in Lean 4 with Mathlib, of all theorems, lemmas, corollaries and propositions of the
  paper. See `lean/README.md` for the names of the statements and how to build them.

```
pip install -r requirements.txt
python demo.py
```

The list of the 616,126 types of five inputs (4.9 MB; takes about 15 seconds and 0.6 GB of memory):

```
cc -O3 types.c -o types
./types 5 types_n5.bin
```

`census.load_types("types_n5.bin", 5)` reads it. The two samples of five-input types in the paper are:

```python
import numpy as np, census
codes, sizes = census.load_types("types_n5.bin", 5)
p = sizes / sizes.sum()
first = np.random.default_rng(20261227).choice(len(codes), 1500, replace=True, p=p)
q = sizes.astype(float)
q[np.unique(first)] = 0
new = np.random.default_rng(20261228).choice(len(codes), 300, replace=False, p=q / q.sum())
```

## Datasets

The real tables of the paper were built from the binary classification data sets of the OpenML-CC18 collection,
which is public: https://www.openml.org/s/99.

## License

MIT, see `LICENSE`.
