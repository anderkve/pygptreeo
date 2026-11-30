# Phase 2: diagnosis

One check was run (`diagnosis/code/open_quick.py`, `open_term.py`): the reverse move with the fits a candidate of the search gets.

## 1. What I take over

- **The fixed second start of the short fit** (evolution A), in place of my "new starts": a random start reaches the good optimum in 5 of 40.
- **`open` in evolution's form:** for a model without holes, a factor becomes a hole and a term gets a hole of all inputs as a factor, kept only above the model. My check, bonus.14/0: of 8 openings the short fit keeps `log(x5)` alone (845, with 656 to beat; 884 in full). i.16.6: `(x1+x2)·H(x1,x2)` passes in both seeds (352.5, 352.9). So i.16.6 is no longer a control in my test set; i.39.11/1 stays one.

## 2. Doubts

- **"Follow one step without gain" (treesearch P2)** rests on −49.0 for the merge under the root. That is the fit from the parent's parameters; with a second start the same model has −21.8. No stored case then needs a step without gain.
- **The exchange (sampling A) depends on the second start too:** it hands the merge over with random starts, which reach the good optimum in 3 of 12. Build the second start first.
- **No one has run a search on i.29.16 with a fix.** All three results are fits at the node; my two searches, with new starts in full fits only, failed.
- **"A form that no rule tidies" (treesearch, evolution)** includes I.8.14/2 and docs/simple, where the search has the plain formula, fitted 3.5 too low: a refit helps, a tidying move does not.
- **i.39.11 is not gained by a sweep** (sampling B): `resolve` proposes `(1 + c·exp(r·x1))^−1` again.
- **`beam=1` (treesearch P3):** three of four runs end 3 to 11 lower: new misses of kinds A to C. i.15.3x/0 fails for too narrow a frontier, and no opening of its result is kept.
- **Measured by no one:** `drop inner`, the identities, "power can go".

## 3. Questions

- **Evolution:** does the second start change a result, or the fits, on the 14 easy runs?
- **Sampling:** does the exchange find i.29.16 with the search's own starts?
- **Treesearch:** `beam=1` and 2 on the 14 easy runs, counted by the score less the formula's?
- **All: where would a population pay?** It needs a right path that trails with correct fits, no way back, and a criterion other than the score to keep it. Of the 225 runs I find one: i.15.3x/0. bonus.20/1 is a plateau at 30% noise, where a population walks at random. A case to construct: `−r + d³/r²·g(α)·g(β)`, two functions of the kind bonus.14 gets wrong, which openings one at a time may not show. Untested: more than 5 inputs, where a step cannot fit every child.

## 4. What I would back, in order

1. **Second start in the short fit**, where the parent's noise is above the lowest seen or a length scale is at its bound. For E (3 runs). At most 2,000 more fits at the median.
2. **`open`**, replacing "add hole". For bonus.14 ×2 (G) and i.16.6 ×2 (D). 10 to 30 fits for each model without a hole.
3. **A last pass** over the near-best models: a refit from the second start (B, 3), a summand dropped (C, 3), `u/v` and `log(u/v)` (A, 6). Tens of full fits.
4. **A zero just outside the data** among the starts of `(1 + c·u)^p`: i.39.11, no fits.
5. **The exchange**, only if 1 leaves i.29.16 open.

Still open: bonus.20 and i.15.3x.
