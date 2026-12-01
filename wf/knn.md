# knn.py — the attacker

**Job:** guess which website a visit came from, by finding the most similar visits we already
know the answer for. Written by hand from deck 06 slides 24–36; no library model.

**Analogy:** a new student walks into the cafeteria and you want to guess which club they're in.
You find the 5 students who look most like them and go with the most common club among those 5.

## How it works

1. **Distance** (deck 06 slide 25). Minkowski distance between two feature lists x and y:

       D(x, y) = ( Σ |xᵢ − yᵢ|^p )^(1/p)

   - p = 2: Euclidean, straight-line distance. Deck 06 slide 26's example: x = (10.5, 3) and
     y = (10.1, 2.3) are √(0.4² + 0.7²) = 0.81 apart.
   - p = 1: Manhattan, "city block" distance (add up the differences).
2. **Neighbors:** sort the training visits by distance and keep the k closest.
3. **Vote** (deck 06 slide 36): the most common website among those k wins. A tie goes to
   whichever tied website has the closest neighbor (deck 06 slide 24: prefer closer neighbors).

There is no training step: kNN just keeps the training visits and compares against them. Features
must be scaled first (C1, `preprocess.py`), or the biggest-numbered feature decides every distance
(deck 06 slide 27).

**Settings:** k (how many neighbors) and p (which distance). The preliminary run used k = 5,
p = 2, fixed in advance. Grid search (deck 012 slides 30–31) with 10-fold cross-validation over
k = 1, 3, …, 15 and p = 1, 2 picked **k = 1, p = 1** (validation accuracy 78.1%; chart
`results/knn_grid.png`, table in `results/numbers.json`). Small k is the "high complexity" end,
which follows noise; large k is smoother (deck 06 slides 31–35). Here validation accuracy falls
steadily as k grows, for both distances, so the smallest k wins. Training accuracy at k = 1 is
always 100% (every training visit is its own nearest neighbor), so it says nothing; the
validation number is the one to trust.

**The settings depend on the traffic.** An attacker who trains on defended visits gets its own
grid search on defended training visits (`results/knn_grid_defended.png`). There the best is
k = 9, p = 1 (validation 39.1%), and k = 1 is the worst choice (30.4%): padding makes single
visits noisy, so a vote among several neighbors is steadier than trusting the one closest visit.
Our own molded datasets are tuned the same way in `run_defense.py`.

## Functions

- `minkowski_distances()` returns a table of distances from every row of one set to every row of
  another.
- `majority_vote()` picks the most common label among the neighbors, breaking ties by closeness.
- `nearest_labels()` returns, for every test row, the websites of its k nearest training visits,
  closest first. It handles 100 test rows at a time so the distance table fits in memory.
- `knn_predict()` guesses a website for every test row: `nearest_labels()`, then
  `majority_vote()` on each row. About 1.5 seconds for 2,000 test visits.
