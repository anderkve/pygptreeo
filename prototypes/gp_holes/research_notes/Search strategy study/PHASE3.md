# Phase 3: work alone again, then final suggestions

The four phase-2 comments are in this folder (`phase2_*.md`). Read the other
three first: they have questions addressed to you.

## Where the study stands

You agree on most of it: no population, chain or annealing; a last pass
beside the roundings (kinds A, B, C); a reverse move `open` in place of "add
hole" (bonus.14, i.16.6); an exchange between the functions around the
expression (kind E); a start of `resolve` with its pole just outside the
data (i.39.11); a second start of the short fit only where it is still
needed. What is missing is the same in every memo: nothing has been run
inside a search, and the answer "no new algorithm" rests on 225 runs that
may simply not be hard enough.

So in this phase each of you builds one thing in a copy of the folder and
runs it in real searches, and one of you tests the consensus on harder
targets. The assignments are below; they are chosen so that no two of you
run the same thing.

## Assignments

- **sampling: the exchange between functions** (the condition of `moves`
  that offers a function around the expression). Alone, without a second
  start. Runs: i.29.16 in three seeds, bonus.7 in two, bonus.20/1, and the
  14 easy runs. Report also how many models of a run are handed over and
  whether the `own_*` limits cut their path short (treesearch's question).
- **evolution: the second start of the short fit, with the trigger** (the
  parent has a length scale or its noise at a bound). Alone, without the
  exchange. Runs: i.29.16 in three seeds and the 14 easy runs. Also the
  start at 0.1% and 10% noise in place of 1%, and one target with 10% noise
  (treesearch's question).
- **treesearch: `open` in its two forms, in place of "add hole", with `drop
  inner`.** Runs: bonus.14 in two seeds, i.16.6 in two, bonus.20 in two,
  i.39.11/1, and the 14 easy runs. Is the result for bonus.14 then the
  formula, or the model with `H(log(x5))`, 8 above it?
- **diagnosis: is "no new algorithm" right for harder problems?** The search
  as it is, on targets built to meet the conditions under which the others
  say a population could pay: two wrong functions at once (your
  `-r + d^3/r^2 * g(alpha) * g(beta)`), 6 to 8 inputs, bonus.7 with
  `outer=()`, bonus.20 without a function, and whatever else you think is
  the strongest case against the consensus. For each failure: is it the fit,
  a missing rule, or a right path that trails with correct fits and no way
  back (the case for more paths)? PySR with scaled inputs may be run on at
  most three of these, one seed each, 60 s (`run_held_out.py --scaled` shows
  how). Also answer the questions put to you about the frontier of i.15.3x.

## Rules, as before, and budget

- Work in a copy of the repository's folder as it is now, in your scratch
  directory. No edits in the repository, no commits, no further agents.
- `workers=2`, and `OMP_NUM_THREADS=1` for anything that fits outside
  `search`. The machine is shared four ways, so the 14 easy runs take a
  while; start them early and in the background. Keep your total to about 25
  minutes of runs.
- Compare each run with its stored result (`results/baseline_default.json`,
  `baseline_srsd4_default.json`): the score less that of the right formula,
  right by the rule, fits. A change in the last digits of a fit can move a
  search, so judge on counts, and say which changes you can explain.
- Keep the change small and in the style of the code: short comments that
  say what the code does, no defensive code.

## What to write

`final_<your name>.md` in this folder, at most 800 words:

1. What you built: the diff against the repository's `gpholes.py` as a file
   in your scratch directory (give its path), and its size in lines.
2. What the runs show: a table of the runs with the stored and the new
   score, the score of the formula, right or not, and fits. What got better,
   what got worse, what you cannot explain.
3. Answers to the questions put to you in the phase-2 comments.
4. Your final suggestions to the owner, ranked, each with what it fixes, its
   cost, and how sure you are. Say plainly where you changed your mind
   during the study, and what remains unsolved.

End your turn with a summary of at most 8 lines.
