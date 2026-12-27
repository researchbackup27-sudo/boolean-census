# Formal proofs (Lean 4 with Mathlib)

`Census.lean` states and proves every theorem, corollary, lemma and proposition of the paper
"Which functions do neural networks get wrong? A census of small networks on Boolean functions".
The proofs contain no `sorry` and depend only on the three standard axioms of Lean (`propext`,
`Classical.choice`, `Quot.sound`); the file ends with `#print axioms` for its main statements.

| Statement in the paper | Name in Lean |
|---|---|
| Theorem 1 | `half`, `half_many` |
| Corollary 1 | `equivariant_const`, `one_per_type`, `types_half` |
| Lemmas 1 to 3 | `mulVec_χ`, `eig_card`, `eig_pos`, `inv_mul`, `inv_diag`, `M_binom`, `exists_alpha`, `loo_formula` |
| Theorem 2 | `all_or_nothing`, `right_everywhere_iff` |
| Theorem 3 | `blind_spot`, `blind_levels`, `no_prediction` |
| Theorem 4 | `mean_margin` |
| Proposition 1 | `price_le_cost`, `rescale`, `inf_cost_eq_inf_price` |
| Proposition 2 | `prices_type` |
| Proposition 3 | `certificate` |
| Proposition 4 | `sorted_identity`, `sorted_price`, `sorted_cost`, `gamma_sorted`, `gamma_sorted_cost` |

Differences from the text: a row is a vector of integer units; the infimum of an empty set is 0 in
Lean, whereas the price in the paper is infinite if no network separates the table, so
`certificate` is stated for each network and `sorted_price` shows that the minimum is attained. The
lower bound for "sorted" is proved from 512 sign patterns, whose multipliers are stored in `tblP`
and `tblM` and checked one by one. Training, the lists of types and the numerical prices are not
part of the formal proofs.

## Build

With [elan](https://github.com/leanprover/elan) installed:

```
cd lean
lake exe cache get    # downloads the compiled Mathlib, several GB
lake build            # checks Census.lean
```
