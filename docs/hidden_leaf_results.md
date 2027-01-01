# Hidden old leaves: how well the scripted motions work

<!-- measured: written by tests/table_hidden.py --write, do not edit by hand -->
Measured 2026-12-27 00:40 to 2026-12-27 07:29, 24 identical and 24 randomised environments per leaf and mode, seed of the measurement [20270], seed of the search [0, 1], 25 leaves.

| mode | success on random plants: mean of all leaves | leaves with at least 80 % | at least 50 % | below 20 % | with simulated trusses: mean of all leaves |
|---|---|---|---|---|---|
| two hands, one sweeps leaves aside | 78 % | 12 | 24 | 0 | 79 % |
| two hands, one holds a bunch | 71 % | 7 | 23 | 1 | 70 % |
| one hand | 90 % | 20 | 24 | 0 | 88 % |

Best of the three modes per leaf: at least 80 % on 21 of 25 leaves, at least 50 % on 25, below 20 % on 0. (Choosing the best mode after the measurement makes this a little too good.) With simulated trusses: at least 80 % on 21 of 25, at least 50 % on 24, below 20 % on 1.

| leaf | place | seen from the aisle | mode | success, identical, of 24 | success, random, of 24 | uncovered, random | blade seen, random, median | random with simulated trusses, of 24 | why random runs fail: leaf stays on / fresh leaf hurt / torn off / not back / fruit hit / in a truss stalk |
|---|---|---|---|---|---|---|---|---|---|
| plant_01/old_leaf_51 | under | 56 % | part | 5 | 22 | 22 | 0 % to 79 % | 22 | 0 / 1 / 0 / 0 / 0 / 1 |
| plant_01/old_leaf_51 | under | 56 % | bunch | 24 | 17 | 17 | 0 % to 79 % | 22 | 0 / 5 / 0 / 2 / 0 / 0 |
| plant_01/old_leaf_51 | under | 56 % | one | 24 | 23 | 0 | 85 % to 78 % | 24 | 0 / 1 / 1 / 0 / 0 / 0 |
| plant_01/old_leaf_53 * | under | 59 % | part | 24 | 21 | 21 | 12 % to 44 % | 22 | 1 / 0 / 0 / 1 / 0 / 2 |
| plant_01/old_leaf_53 * | under | 59 % | bunch | 24 | 21 | 21 | 2 % to 49 % | 22 | 0 / 1 / 0 / 0 / 0 / 1 |
| plant_01/old_leaf_53 * | under | 59 % | one | 24 | 23 | 0 | 77 % to 18 % | 23 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_02/old_leaf_50 | high | 8 % | part | 24 | 21 | 19 | 12 % to 37 % | 18 | 1 / 2 / 0 / 0 / 0 / 0 |
| plant_02/old_leaf_50 | high | 8 % | bunch | 22 | 16 | 16 | 12 % to 43 % | 13 | 0 / 5 / 1 / 0 / 0 / 0 |
| plant_02/old_leaf_50 | high | 8 % | one | 24 | 19 | 1 | 37 % to 28 % | 21 | 0 / 4 / 1 / 1 / 0 / 0 |
| plant_04/old_leaf_50 * | high | 57 % | part | 24 | 22 | 19 | 55 % to 87 % | 22 | 0 / 1 / 0 / 1 / 0 / 0 |
| plant_04/old_leaf_50 * | high | 57 % | bunch | 21 | 21 | 19 | 55 % to 87 % | 16 | 0 / 3 / 0 / 0 / 0 / 0 |
| plant_04/old_leaf_50 * | high | 57 % | one | 24 | 24 | 3 | 57 % to 59 % | 24 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_04/old_leaf_51 | high | 19 % | part | 24 | 24 | 24 | 1 % to 82 % | 23 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_04/old_leaf_51 | high | 19 % | bunch | 24 | 19 | 17 | 17 % to 48 % | 21 | 0 / 2 / 0 / 0 / 0 / 0 |
| plant_04/old_leaf_51 | high | 19 % | one | 24 | 24 | 24 | 12 % to 60 % | 24 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_05/old_leaf_50 | inner | 3 % | part | 17 | 17 | 17 | 16 % to 46 % | 21 | 0 / 5 / 1 / 4 / 0 / 0 |
| plant_05/old_leaf_50 | inner | 3 % | bunch | 24 | 16 | 15 | 0 % to 47 % | 16 | 0 / 7 / 3 / 2 / 0 / 0 |
| plant_05/old_leaf_50 | inner | 3 % | one | 23 | 22 | 0 | 72 % to 1 % | 19 | 0 / 1 / 0 / 1 / 0 / 0 |
| plant_05/old_leaf_51 | inner | 13 % | part | 23 | 21 | 20 | 1 % to 24 % | 23 | 0 / 3 / 0 / 0 / 0 / 0 |
| plant_05/old_leaf_51 | inner | 13 % | bunch | 23 | 17 | 17 | 1 % to 62 % | 17 | 0 / 4 / 1 / 4 / 0 / 0 |
| plant_05/old_leaf_51 | inner | 13 % | one | 24 | 24 | 20 | 41 % to 69 % | 24 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_07/old_leaf_50 | middle | 30 % | part | 22 | 17 | 17 | 0 % to 36 % | 12 | 0 / 6 / 2 / 2 / 0 / 0 |
| plant_07/old_leaf_50 | middle | 30 % | bunch | 24 | 20 | 17 | 0 % to 60 % | 20 | 0 / 4 / 2 / 0 / 0 / 0 |
| plant_07/old_leaf_50 | middle | 30 % | one | 24 | 24 | 0 | 45 % to 8 % | 20 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_07/old_leaf_51 | middle | 35 % | part | 24 | 19 | 0 | 22 % to 24 % | 21 | 0 / 1 / 1 / 3 / 0 / 0 |
| plant_07/old_leaf_51 | middle | 35 % | bunch | 23 | 24 | 0 | 46 % to 46 % | 23 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_07/old_leaf_51 | middle | 35 % | one | 24 | 23 | 0 | 42 % to 17 % | 22 | 0 / 1 / 0 / 0 / 0 / 0 |
| plant_07/old_leaf_52 | middle | 6 % | part | 21 | 12 | 12 | 7 % to 68 % | 12 | 0 / 12 / 8 / 0 / 0 / 0 |
| plant_07/old_leaf_52 | middle | 6 % | bunch | 0 | 16 | 15 | 6 % to 31 % | 11 | 0 / 3 / 0 / 6 / 0 / 0 |
| plant_07/old_leaf_52 | middle | 6 % | one | 24 | 19 | 19 | 27 % to 93 % | 22 | 0 / 4 / 1 / 1 / 0 / 0 |
| plant_08/old_leaf_51 | middle | 28 % | part | 24 | 23 | 21 | 35 % to 68 % | 20 | 1 / 0 / 0 / 0 / 1 / 0 |
| plant_08/old_leaf_51 | middle | 28 % | bunch | 19 | 17 | 15 | 16 % to 49 % | 18 | 0 / 4 / 0 / 0 / 0 / 3 |
| plant_08/old_leaf_51 | middle | 28 % | one | 24 | 23 | 0 | 35 % to 11 % | 24 | 0 / 1 / 0 / 0 / 0 / 0 |
| plant_08/old_leaf_52 | middle | 42 % | part | 24 | 24 | 20 | 0 % to 38 % | 22 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_08/old_leaf_52 | middle | 42 % | bunch | 24 | 22 | 13 | 28 % to 44 % | 20 | 0 / 2 / 1 / 0 / 0 / 0 |
| plant_08/old_leaf_52 | middle | 42 % | one | 24 | 21 | 0 | 63 % to 8 % | 24 | 0 / 3 / 1 / 0 / 0 / 0 |
| plant_08/old_leaf_53 | under | 52 % | part | 24 | 20 | 20 | 24 % to 74 % | 22 | 0 / 1 / 0 / 3 / 0 / 0 |
| plant_08/old_leaf_53 | under | 52 % | bunch | 19 | 17 | 17 | 53 % to 83 % | 14 | 0 / 6 / 1 / 1 / 0 / 0 |
| plant_08/old_leaf_53 | under | 52 % | one | 24 | 23 | 0 | 99 % to 67 % | 21 | 0 / 1 / 0 / 0 / 0 / 0 |
| plant_10/old_leaf_50 * | under | 30 % | part | 0 | 12 | 12 | 0 % to 42 % | 0 | 0 / 3 / 1 / 3 / 0 / 7 |
| plant_10/old_leaf_50 * | under | 30 % | bunch | 0 | 0 | 0 | 6 % to 57 % | 0 | 13 / 5 / 0 / 0 / 0 / 24 |
| plant_10/old_leaf_50 * | under | 30 % | one | 24 | 9 | 0 | 79 % to 5 % | 2 | 0 / 9 / 9 / 0 / 0 / 9 |
| plant_12/old_leaf_51 | inner | 9 % | part | 23 | 14 | 7 | 14 % to 21 % | 17 | 0 / 2 / 0 / 10 / 0 / 0 |
| plant_12/old_leaf_51 | inner | 9 % | bunch | 16 | 14 | 14 | 6 % to 27 % | 13 | 0 / 10 / 3 / 5 / 0 / 0 |
| plant_12/old_leaf_51 | inner | 9 % | one | 24 | 24 | 18 | 54 % to 88 % | 24 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_12/old_leaf_52 | inner | 21 % | part | 24 | 14 | 13 | 3 % to 45 % | 15 | 0 / 8 / 5 / 2 / 0 / 0 |
| plant_12/old_leaf_52 | inner | 21 % | bunch | 24 | 15 | 10 | 14 % to 43 % | 16 | 0 / 6 / 0 / 5 / 0 / 0 |
| plant_12/old_leaf_52 | inner | 21 % | one | 24 | 18 | 16 | 40 % to 100 % | 15 | 0 / 6 / 3 / 0 / 0 / 0 |
| plant_13/old_leaf_50 | middle | 1 % | part | 24 | 15 | 15 | 20 % to 45 % | 17 | 0 / 8 / 4 / 2 / 0 / 0 |
| plant_13/old_leaf_50 | middle | 1 % | bunch | 23 | 23 | 23 | 0 % to 35 % | 19 | 0 / 0 / 0 / 1 / 0 / 0 |
| plant_13/old_leaf_50 | middle | 1 % | one | 3 | 20 | 0 | 42 % to 31 % | 19 | 0 / 3 / 2 / 1 / 0 / 0 |
| plant_13/old_leaf_51 | between | 0 % | part | 18 | 11 | 11 | 7 % to 70 % | 16 | 0 / 11 / 4 / 3 / 0 / 0 |
| plant_13/old_leaf_51 | between | 0 % | bunch | 7 | 16 | 16 | 0 % to 39 % | 15 | 0 / 8 / 1 / 0 / 0 / 0 |
| plant_13/old_leaf_51 | between | 0 % | one | 24 | 18 | 11 | 48 % to 58 % | 19 | 0 / 3 / 2 / 3 / 0 / 0 |
| plant_13/old_leaf_52 | between | 0 % | part | 23 | 18 | 15 | 0 % to 37 % | 19 | 0 / 6 / 2 / 1 / 0 / 0 |
| plant_13/old_leaf_52 | between | 0 % | bunch | 8 | 19 | 19 | 0 % to 55 % | 18 | 0 / 5 / 0 / 0 / 0 / 0 |
| plant_13/old_leaf_52 | between | 0 % | one | 24 | 22 | 5 | 54 % to 17 % | 22 | 0 / 2 / 0 / 0 / 0 / 0 |
| plant_13/old_leaf_53 | between | 37 % | part | 23 | 19 | 2 | 2 % to 7 % | 19 | 0 / 1 / 0 / 2 / 0 / 2 |
| plant_13/old_leaf_53 | between | 37 % | bunch | 21 | 15 | 1 | 22 % to 26 % | 20 | 0 / 7 / 1 / 2 / 0 / 0 |
| plant_13/old_leaf_53 | between | 37 % | one | 24 | 21 | 1 | 33 % to 6 % | 22 | 0 / 0 / 0 / 0 / 0 / 3 |
| plant_13/old_leaf_54 | between | 55 % | part | 23 | 18 | 15 | 0 % to 27 % | 19 | 1 / 3 / 1 / 3 / 0 / 3 |
| plant_13/old_leaf_54 | between | 55 % | bunch | 22 | 10 | 10 | 2 % to 64 % | 9 | 3 / 10 / 5 / 0 / 0 / 5 |
| plant_13/old_leaf_54 | between | 55 % | one | 24 | 22 | 7 | 46 % to 24 % | 22 | 0 / 0 / 0 / 0 / 0 / 2 |
| plant_14/old_leaf_50 | high | 40 % | part | 24 | 17 | 17 | 14 % to 80 % | 22 | 0 / 3 / 1 / 0 / 2 / 4 |
| plant_14/old_leaf_50 | high | 40 % | bunch | 22 | 19 | 17 | 14 % to 61 % | 18 | 0 / 5 / 1 / 1 / 0 / 0 |
| plant_14/old_leaf_50 | high | 40 % | one | 24 | 24 | 0 | 60 % to 41 % | 24 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_14/old_leaf_51 | high | 42 % | part | 24 | 24 | 24 | 9 % to 70 % | 23 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_14/old_leaf_51 | high | 42 % | bunch | 24 | 23 | 0 | 89 % to 88 % | 22 | 0 / 1 / 0 / 0 / 0 / 0 |
| plant_14/old_leaf_51 | high | 42 % | one | 24 | 24 | 1 | 88 % to 84 % | 22 | 0 / 0 / 0 / 0 / 0 / 0 |
| plant_14/old_leaf_52 | high | 24 % | part | 24 | 22 | 18 | 9 % to 37 % | 24 | 0 / 0 / 0 / 1 / 1 / 1 |
| plant_14/old_leaf_52 | high | 24 % | bunch | 18 | 13 | 7 | 9 % to 33 % | 20 | 0 / 4 / 1 / 2 / 0 / 0 |
| plant_14/old_leaf_52 | high | 24 % | one | 24 | 21 | 15 | 47 % to 67 % | 23 | 0 / 3 / 0 / 0 / 0 / 0 |
| plant_20/old_leaf_50 | middle | 37 % | part | 24 | 22 | 21 | 18 % to 56 % | 22 | 0 / 0 / 0 / 1 / 0 / 0 |
| plant_20/old_leaf_50 | middle | 37 % | bunch | 22 | 18 | 18 | 0 % to 39 % | 17 | 0 / 6 / 0 / 0 / 0 / 0 |
| plant_20/old_leaf_50 | middle | 37 % | one | 24 | 22 | 12 | 76 % to 97 % | 24 | 0 / 2 / 1 / 0 / 0 / 0 |

\* better visible obliquely from above than 60 %: not a hidden target for the training (`organ_physics.hidden_targets`), measured all the same.
<!-- end of measured part -->

## How it was measured

- One command: `bash scripts/hidden_leaf.sh table`. It searches a motion for every leaf and mode that has none (`sfgym/search_hidden.py`), replays the stored motions (`tests/table_hidden.py`) and writes this file and `tests/hidden_results.json`.
- Leaves: every old leaf in `out/strawberry/plants` (lod1) with a hidden place (middle, between, under, high, inner) of which at most 60 % is visible straight from the aisle.
- For this first table every leaf gets the same search settings and the same measurement for all three modes. A motion that worked in less than 70 % of the last test of its search gets a second search with another seed, and the better one of the two is kept. No motion was edited by hand.
- "Identical": the same nominal plant in every environment. It says whether the motion works at all and whether the simulation repeats itself.
- "Randomised": strength of every attachment, stiffness, shape of the leaves and pose of the plant are drawn anew in every environment. The random numbers of the measurement were never used by the search.
- All leaves of the plant are simulated. Fruit trusses are pictures, as in the default task: the hands do not feel them, but it is watched whether a hand is inside a fruit or a truss stalk.
- The motions are scripted. They know where the petioles are at the start of the grasp (from the simulator, not from a camera) and follow them; a second pull from another direction is made when the leaf is still on.

## What counts as success

A run is a success when all of this is true at its end:

1. The old leaf is off and more than 4 cm away from its place.
2. No other leaf is torn off. No fresh leaf was loaded above 85 % of the strength of its attachment, strained by more than 8 % or squeezed with more than 10 N. The crown was pushed with less than 8 N.
3. All fresh leaves are back within 15 mm of where they were.
4. With two hands: at least one fresh leaf was really moved by more than 1 cm; a bunch holds at least 3 petioles.
5. No hand was more than 5 mm inside a pictured fruit, and none was inside the stalk of a pictured truss (more than 1 mm beyond its middle line).

Uncovering the blade is not part of it, because a hand that can see enough already does not have to. It has its own columns: "blade seen" is the share of the old blade in the picture of the wrist camera before the leaves are
moved and after, and "uncovered" counts the successful runs in which it grew by more than 10 points. With one hand no leaf is moved first: there the two numbers are the view from the waiting place and the best view on the way in.

Both numbers are computed from simple stand-ins (sfgym/visibility.py), not read from a picture. Compared with the instance image at the waiting and looking poses of the motions on seven plants (01, 02, 04, 12, 13, 14, 20; 56 views before and 56 after, together), the number before is right on average (+1 point, 3 points mean difference, 15 at most), but **the number after is about 6 points too high on average** (8 points mean difference, 27 at most), probably because the pose with the best computed view was picked. Differences below 10 points between two leaves mean nothing, and some of the runs counted as "uncovered" may have gained less than 10 points in a real picture.

"With simulated trusses" is another 24 random runs with trusses that can be pushed and torn off (the random draws are not the same ones, because there are more organs). There, rule 5 is replaced by the real thing: a truss or a fruit that comes off or is overloaded is a failure. Rule 5 stays for what is still a picture: the fruits of the neighbours and, for a leaf between two plants, the trusses of the second plant.

## Independent repeat (2026-12-27)

Seven leaves were measured again in a separate check, with 48 instead of 24 environments and random numbers that neither the search nor the table had used (seed 909), among them two good ones, two bad ones and one between two plants. Every cell: identical / randomised runs that succeeded, of 48; in brackets the table above, of 24.

| leaf | two hands, part | two hands, bunch | one hand | randomised with simulated trusses, part / bunch / one |
|---|---|---|---|---|
| plant_04/old_leaf_51 | 48 (24) / 48 (24) | 48 (24) / 43 (19) | 48 (24) / 48 (24) | not repeated |
| plant_05/old_leaf_50 | 45 (17) / 32 (17) | 48 (24) / 33 (16) | 48 (23) / 39 (22) | not repeated |
| plant_07/old_leaf_52 | 31 (21) / 24 (12) | 1 (0) / 26 (16) | 48 (24) / 41 (19) | not repeated |
| plant_10/old_leaf_50 | 0 (0) / 16 (12) | 0 (0) / 0 (0) | 48 (24) / 24 (9) | 1 (0) / 1 (0) / 7 (2) |
| plant_12/old_leaf_51 | 46 (23) / 33 (14) | 38 (16) / 26 (14) | 48 (24) / 47 (24) | not repeated |
| plant_13/old_leaf_54 | 47 (23) / 34 (18) | 45 (22) / 26 (10) | 48 (24) / 47 (22) | 28 (19) / 26 (9) / 45 (22) |
| plant_14/old_leaf_51 | 48 (24) / 47 (24) | 48 (24) / 44 (23) | 48 (24) / 48 (24) | not repeated |

Mean of the 21 randomised numbers: 72 % here, 72 % in the table. No single one differs by more than chance allows (Fisher's exact test, smallest p = .12, 27 comparisons). Of the 21 numbers of identical plants one differs more (plant_05/old_leaf_50 part, 45 of 48 against 17 of 24, p = .01): identical runs are not exactly the same in the simulator, and this motion probably passes close to a limit (not looked into). The good leaves stayed good and the bad ones bad. The repeat uses the same simulation, the same motions and the same rules for success: it checks the counts, not the assumptions behind them.

## With simulated plants on both sides

In the table above the plants on the left and right are pictures: hands pass through their leaves and nothing counts it (only the four leaves "between" have one simulated neighbour). Here plant_16 and plant_17 stand simulated beside the plant (for the four leaves "between", plant_13/old_leaf_51 to 54, the left neighbour is plant_01 as in the first table, so only plant_17 is new there; `tests/table_hidden.py --trusses --beside plant_16_lod1,plant_17_lod1`, raw numbers in `tests/hidden_results_beside.json`). The motions were searched again with these two neighbours (2026-12-29, `sfgym/search_hidden.py --beside`), starting among others from the old motion; both sets are in `tests/hidden_plans.json`. During the search the trusses were pictures, in the measurement they are simulated. Clean successes on 24 random plants, trusses simulated:

old motion with pictured neighbours / old motion with simulated neighbours / **new motion with simulated neighbours**

| leaf | sweep | bunch | one hand | new motion: own plant hurt / neighbour hurt / not back / in a truss stalk, sweep ; bunch ; one |
|---|---|---|---|---|
| plant_01/old_leaf_51 | 22 / 22 / 24 | 22 / 10 / 20 | 24 / 22 / 23 | 0/0/0/0 ; 1/0/3/0 ; 0/0/0/0 |
| plant_01/old_leaf_53 | 22 / 1 / 19 | 22 / 19 / 19 | 23 / 21 / 23 | 0/0/3/2 ; 1/0/0/0 ; 0/0/0/0 |
| plant_02/old_leaf_50 | 18 / 0 / 10 | 13 / 0 / 11 | 21 / 13 / 17 | 9/3/6/0 ; 6/4/9/0 ; 4/2/1/0 |
| plant_04/old_leaf_50 | 22 / 19 / 18 | 16 / 11 / 22 | 24 / 21 / 20 | 1/2/3/0 ; 2/0/0/0 ; 1/0/0/0 |
| plant_04/old_leaf_51 | 23 / 16 / 24 | 21 / 16 / 16 | 24 / 22 / 23 | 0/0/0/0 ; 5/0/1/0 ; 1/0/0/0 |
| plant_05/old_leaf_50 | 21 / 0 / 6 | 16 / 0 / 8 | 19 / 3 / 19 | 2/3/13/9 ; 6/2/11/2 ; 3/0/3/0 |
| plant_05/old_leaf_51 | 23 / 0 / 18 | 17 / 0 / 10 | 24 / 0 / 18 | 5/2/0/0 ; 4/0/9/2 ; 4/0/2/0 |
| plant_07/old_leaf_50 | 12 / 0 / 1 | 20 / 15 / 16 | 20 / 0 / 18 | 22/5/9/0 ; 8/0/1/0 ; 5/0/1/0 |
| plant_07/old_leaf_51 | 21 / 0 / 1 | 23 / 0 / 0 | 22 / 0 / 18 | 19/4/18/0 ; 19/9/21/0 ; 5/1/0/0 |
| plant_07/old_leaf_52 | 12 / 0 / 7 | 11 / 0 / 3 | 22 / 0 / 11 | 16/5/3/0 ; 19/6/8/0 ; 1/9/4/0 |
| plant_08/old_leaf_51 | 20 / 13 / 20 | 18 / 3 / 20 | 24 / 9 / 22 | 0/0/4/0 ; 1/1/2/0 ; 1/1/0/0 |
| plant_08/old_leaf_52 | 22 / 0 / 18 | 20 / 1 / 18 | 24 / 20 / 23 | 1/1/1/4 ; 5/1/2/0 ; 1/0/0/0 |
| plant_08/old_leaf_53 | 22 / 5 / 22 | 14 / 2 / 18 | 21 / 20 / 22 | 1/0/1/0 ; 5/0/1/0 ; 0/2/0/0 |
| plant_10/old_leaf_50 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 1 | 21/2/1/0 ; 22/24/3/11 ; 6/1/2/0 |
| plant_12/old_leaf_51 | 17 / 0 / 5 | 13 / 0 / 3 | 24 / 0 / 17 | 15/0/12/0 ; 19/1/5/0 ; 0/3/2/3 |
| plant_12/old_leaf_52 | 15 / 0 / 3 | 16 / 0 / 8 | 15 / 0 / 16 | 17/4/5/0 ; 14/2/4/0 ; 5/0/3/0 |
| plant_13/old_leaf_50 | 17 / 0 / 11 | 19 / 4 / 4 | 19 / 15 / 12 | 7/9/4/0 ; 2/12/4/10 ; 1/5/6/0 |
| plant_13/old_leaf_51 | 16 / 18 / 22 | 15 / 11 / 19 | 19 / 16 / 19 | 2/2/0/2 ; 2/3/0/0 ; 2/1/5/0 |
| plant_13/old_leaf_52 | 19 / 17 / 18 | 18 / 17 / 20 | 22 / 18 / 20 | 0/2/5/0 ; 0/4/0/0 ; 1/2/0/0 |
| plant_13/old_leaf_53 | 19 / 19 / 17 | 20 / 20 / 21 | 22 / 22 / 22 | 1/2/2/3 ; 3/0/0/0 ; 1/0/0/1 |
| plant_13/old_leaf_54 | 19 / 16 / 17 | 9 / 9 / 9 | 22 / 21 / 21 | 2/3/1/1 ; 11/2/2/5 ; 2/0/0/1 |
| plant_14/old_leaf_50 | 22 / 17 / 17 | 18 / 0 / 8 | 24 / 2 / 24 | 7/0/1/0 ; 9/2/2/13 ; 0/0/0/0 |
| plant_14/old_leaf_51 | 23 / 0 / 18 | 22 / 9 / 17 | 22 / 0 / 22 | 0/4/3/0 ; 4/5/0/0 ; 1/0/0/0 |
| plant_14/old_leaf_52 | 24 / 0 / 17 | 20 / 0 / 3 | 23 / 0 / 14 | 7/0/0/0 ; 7/3/8/17 ; 8/2/1/0 |
| plant_20/old_leaf_50 | 22 / 11 / 21 | 17 / 0 / 5 | 24 / 23 / 24 | 2/1/0/0 ; 2/15/0/0 ; 0/0/0/0 |
| mean | 79 / 29 / 59 % | 70 / 25 / 50 % | 88 / 45 / 78 % | |

- The new motions are better in 61 of 75 cases (in 2 of them the motion is the old one, measured again), worse in 4, equal in 10. In 7 cells the old motion won the last choice of the new search and stayed: plant_01/old_leaf_53 bunch, plant_04/old_leaf_51 bunch, plant_13/old_leaf_52 sweep, plant_13/old_leaf_53 one hand, plant_13/old_leaf_54 sweep and bunch, plant_14/old_leaf_50 sweep. With 24 runs a difference of three or four runs means nothing.
- Best mode per leaf: at least 80 % on 14 of 25 leaves, at least 50 % on 23, below 20 % on 1. (Choosing after the measurement makes this a little too good.)
- plant_10/old_leaf_50 stays a failure. With the new motions the old leaf stays on in 23 (sweep) and 22 (one hand) of 24 runs and fresh leaves are torn in 13 and 3; for its bunch the new search found nothing, the row shows the old motion, which tears trusses off. With pictured trusses the new one-hand motion got the leaf off, so the simulated truss stalk beside the petiole is probably what stops it.
- plant_07 (except old_leaf_50 with a bunch), plant_05/old_leaf_50 and plant_12 are hard with two hands once the neighbours are simulated. Mostly leaves of the own plant are hurt or do not come back, more rarely those of a neighbour; probably the second hand has too little room between the plants (not examined). One hand is the better choice there.
- One hand was searched with 192 environments and a second time on 11 leaves (10 motions replaced), two hands with 128 environments and only once, although 26 of the 49 motions found were below 70 % in the last test of their search. A part of the lead of one hand comes from this, probably not most of it.
- The old leaf comes off in 96 % of the runs. Reasons of the failures, counted over all 1800 runs (one run can have several): the old leaf stays on 80 (63 of them plant_10/old_leaf_50), a leaf of the own plant hurt 387, not back in its place 221, a neighbour hurt 179, a hand in a truss stalk 86.
- Repeated with 48 environments and random numbers that neither the search nor the table had used (seed 909), 11 cases on eight leaves: 75 % on average, 81 % in the table for the same cases. No single one differs by more than chance allows (Fisher's exact test, smallest p = .10).
- The motions belong to these neighbours. Other neighbours were not tried; expect something between the old and the new numbers.
- Nobody touching the plants for 12 s: 0 neighbours hurt, an organ of the own plant comes off or is overloaded in 3 of 1200 runs.
- Leaf blades are rigid plates here. Real blades fold when a hand passes, so the damage is probably overstated; nobody has measured by how much.

2026-12-27: fruits of a dense truss that overlap in a random shape pushed each other off without being touched (plants 02, 04, 13). Since then an attachment holds at least 2.5 times the load it has after settling (`organ_view.py`). The columns with simulated trusses of these three plants were measured again.

## Which leaves stay hard, and why

The numbers in this section are from the first table (motions searched and measured with pictured neighbours). With simulated neighbours and the new motions plant_12 and plant_07/old_leaf_52 are harder with two hands (3 to 8 of 24), plant_13/old_leaf_51 is not hard any more (22 and 19 of 24).

- **plant_10/old_leaf_50, under the crown: a real failure.** The stalk of truss_0 runs 13 to 16 mm beside the petiole of the old leaf over its whole length (middle to middle, read from the plant file). Without the stalks themselves 9 to 12 mm are left for a finger that is 5.6 mm thick. With pictured trusses a sweep gets it in 12 and one hand in 9 of 24 random runs, but **with simulated trusses it is 0, 0 and 2 of 24**: truss_0 or its fruits are torn off. For this leaf the column with simulated trusses is the true one. Somebody would have to hold the truss aside first, which the scripts do not try. This is a limit of this method with these hands, not a proof that nobody can reach the leaf.
- **plant_12 (inner), plant_07/old_leaf_52 (far side of the crown), plant_13/old_leaf_51 and old_leaf_54 (between two plants), with two hands: 10 to 18 of 24.** The old leaf comes off in nearly every run. What fails is the care for the fresh leaves: a fresh petiole is loaded above the limit or torn, or a fresh leaf does not come back to its place. Where the load comes from was looked at in detail only for plant_07 (the holder squeezes a low leaf, and letting go hurts others). One hand did better on all of them on the random plants, probably because it moves fewer leaves.
- **Some motions fail on the nominal plant and work on random ones** (for example plant_07/old_leaf_52 bunch: 0 of 24 identical, 16 of 24 random; plant_10/old_leaf_50 part: 0 and 12; plant_13/old_leaf_50 one hand: 3 and 20; plant_01/old_leaf_51 part: 5 and 22). The 24 identical runs are one plant, not 24: when a leaf of this one shape gets caught, it gets caught nearly every time. The search judges motions on random plants only.
- **Little uncovered:** plant_07/old_leaf_51 with two hands and plant_14/old_leaf_51 with a bunch come off, but the view does not improve (0 of 24 by more than 10 points). For the second one the waiting place already shows 89 % of the blade. plant_13/old_leaf_53 with two hands: 2 and 1 of 24.

## Why the earlier motions failed (2026-12-26) and what was changed

- Straight pulls stretched the petiole until it slipped out of the fingers (plant_13/old_leaf_50, no motion found before). Now the hand swings on a circle around the attachment, which bends the petiole off.
- The hand went in with open fingers, and only its place at the petiole was checked. In a dense crown the fingers straddled upright petioles and tore them (plant_20/old_leaf_50). Now it goes in closed and opens just before the petiole, and the whole way in and out is checked.
- The planner's own cost said nothing about the result. It was replaced by a model fitted to about 1300 simulated tries on plants 13, 20, 1, 8 and 7. **These five plants were used to develop the planner**, so their numbers may be too good. Mean success on random plants, 14 leaves of these five plants against the 11 leaves of the others: sweep 78 against 79 %, bunch 76 against 66 %, one hand 90 against 88 %.
- Ways through truss stalks were not noticed (plant_08/old_leaf_51 and plant_01/old_leaf_51 with two hands). Now stalks are obstacles for the planner, and a run with a hand inside a stalk does not count as a success.
- The wrist camera could look from a few places only (plant_07). Now 96 poses are compared.
- Tried without gain: slower motions, and a waiting place of the first hand farther back.

Not everything comes from the very same version of the search: the two-hand motions of plant_01/old_leaf_51 (both), plant_08/old_leaf_51 (both), plant_07/old_leaf_51 part, plant_07/old_leaf_52 part and plant_13/old_leaf_51 part were found just before its last change (more different first tries). The measurement is the same for all. 22 motions got the second search; it gave the better motion for 18 of them, so a third search would probably still help here and there.

## What the numbers do not say

- Nothing about a real plant. The strength and the stiffness of the attachments are partly assumed (sfgym/organ_params.py says which), and leaf blades are thin rigid plates that cannot fold or tear.
- Nothing about a policy with a camera. The script knows where every petiole is, also behind leaves. That one hand does better than two only means that a hand which already knows the place can reach it; it does not mean that uncovering is useless for a robot that has to find the leaf.
- Nothing about new plants. Every motion was searched for this very plant and tested on variations of it (strength, stiffness, leaf shape, small shifts), not on another plant.
- Nothing about a robot arm. The hands move freely in the air; reach, joint limits and collisions of an arm are not checked.
- Trusses and the neighbour plants that are not simulated are pictures. For trusses this matters next to nothing on average, but everything for plant_10/old_leaf_50. For neighbours it matters a lot: the same motions fall from 79 / 70 / 88 % to 29 / 25 / 45 %, see "With simulated plants on both sides".
- 24 runs are few: 20 of 24 means a true rate between about 64 and 93 %, 12 of 24 between about 31 and 69 % (95 % interval). Differences of a few runs between two leaves or modes mean nothing.
- A second pull from another direction is part of the motions, but it starts after the 12 s of a training episode.
