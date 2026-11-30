"""E2: one search with every candidate that got a full fit printed."""
import sys
sys.path.insert(0, sys.argv[1])
from gpholes import search
from run_baseline import problems
which, name, seed = sys.argv[2], sys.argv[3], int(sys.argv[4])
for nm, text, sd, X, y, ystd, tests, inputs in problems(which):
    if nm == name and sd == seed:
        break
if __name__ == '__main__':
    model, trace, info = search(X, y, y_scale=ystd, seed=seed, verbose=2, workers=2)
    print('RESULT', model.score, model.text(ystd), info['n_fits'])
