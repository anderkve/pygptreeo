# Phase 2: read and comment

The four phase-1 memos are in this folder: `phase1_evolution.md`,
`phase1_sampling.md`, `phase1_treesearch.md`, `phase1_diagnosis.md`. The
diagnosis agent also has `diagnosis/evidence.md`, the test cases
`diagnosis/testcases.txt` and `diagnosis/code/valley.py`, which scores a path
without a search. Read the other three memos.

## Notes from the coordinator

- The brief was wrong about i.29.16, as three of you found. Checked
  independently: under the root, `H(x3 - x4, x1, x2)` with the coefficient
  held at -1 scores 16.4, -21.8 and 22.1 in seeds 0, 1 and 2, against -42.2,
  -48.0 and -10.5 for the hole of four inputs. With the coefficient free the
  fit of seed 1 ends at -48.4, with a coefficient of 3.05 and 23% noise.
- A script that calls fits outside `search` needs `OMP_NUM_THREADS=1`. On
  the loaded machine a fit otherwise takes minutes in place of seconds.
- The owner's question was whether the search should become non-greedy:
  evolutionary, annealing, or something else. All four memos answer "not as a
  new algorithm". That answer will be reported, so test it as hard as you
  test each other's proposals: what would have to be true for a population or
  a stochastic search to pay, and is there a case among the 225 runs, or one
  you can construct, where it is?
- The repository's `gpholes.py` will get one small change during the study,
  unrelated to it: `sin(u)` and `cos(u)` with no parameter where the data
  show 0.2 to 0.4 of a period, and the powers -1 and -2 of a sine among the
  families of `resolve`.

## What to write

`phase2_<your name>.md` in this folder, at most 600 words:

1. What you take over from the others, and from which memo.
2. Where you disagree with, or doubt, a specific claim or number of another
   memo, and what measurement would settle it. If two memos propose nearly
   the same thing under different names (the reverse move; the second start
   of a fit; the exchange between functions around the expression), say which
   version you would build and why.
3. Questions for specific agents. They will read them in phase 3.
4. The combined proposal you would back now: a short ranked list, each item
   with what it is expected to fix (the diagnosis memo's kinds A to G are a
   common language) and its cost in fits.

No new experiments in this phase, except to check one specific claim of
another memo if it takes a few minutes. End your turn with a summary of at
most 6 lines.
