# Real fruit load on elevated strawberry beds, and how far the simulation is from it

> Background study, written before the present generator. Statements about "our plants", "the generator" and "[SIM]" refer to earlier versions (v1 to v3) and not to the plants in this package.

Written 2026-12-25. Scope: number, stage, spacing and touching of flowers and fruits.
Photos: `refs/strawberry/fruit_load/` (24 files, licences in `SOURCES.csv` there).

Tags: [SOURCED + url], [PHOTO: file], [SIM: file or test], [DERIVED] = arithmetic on the others, [ASSUMED] = my choice.

**Second pass, 2026-12-25:** the main sources were opened again and 7 photos were counted a second time (6 beds within 0 to 17 % of the table). Every changed statement carries **[CHECKED 2026-12-25]**.
Not opened again: RDA webzine, Geumsil abstract, Kumamoto, Nagasaki S-29-13, Hayashi 2014. "v3" = an earlier version of `strawberry_plant.py`.

## 1. Short answer

1. The rendered plants carry **14.0 fruits per plant, 80 per metre of bed side**. Korean elevated beds show **18 to 60 visible fruits per metre, median 37** (7 photos). The renders are about twice as full as the median and about 1.3 times as full as the densest Korean bed.
2. 14 fruits is the load of a plant nobody thinned. A thinned Seolhyang plant carries about 5.5 to 8.5 [DERIVED, section 4].
3. Red fruit is the bigger error: 25 ripe per metre in the renders, about 10 in Korean photos, 2 to 3.5 on a normal picking day. The renders look like a Japanese pick-your-own house just before opening.
4. Crowding is a shape error as much as a number error. In renders 95 % of the fruits touch or overlap a neighbour in the front view and the largest clump has 18 fruits. In 2,266 Dutch gutter frames it is about 50 %, largest clump 4 to 7. Our trusses are too flat: all fruits hang at almost one height.
5. Recommended default: **10.3 fruits per plant (-26 %), 1.9 ripe (-57 %), 1.3 turning, 7.1 white and green**, 31 % of plants without ripe fruit, trusses narrower but taller.
6. **A later version of the generator** (18:37) gives 11.0 fruits (-21 %; **[CHECKED 2026-12-25]** about 10.5 fruits and 3.3 ripe over 180 plants, the 3.83 came from 12 plants), but ripe only fell from 4.33 to 3.83, because the shorter truss cuts the end of the stage list (green, flower, bud) and keeps the red start. The total is now close to right. The stage mix and the truss shape still need work.

## 2. Sourced numbers

### Flowers, thinning, number of trusses (Korea first)

| What | Value | Source |
|---|---|---|
| Fruits to keep, general rule | truss 1: 7, truss 2: 5, truss 3 and later: 3 | [SOURCED RDA https://www.rda.go.kr/middlePopOpenPopNongsaroDBView.do?no=1993] |
| Same manual, elsewhere | 5 to 10 per truss; finished trusses are cut off | [SOURCED https://www.nongsaro.go.kr/cms_contents/937/100188_MF_ATTACH_01.pdf p. 11, 15] |
| Seolhyang, elevated, not thinned | **[CHECKED 2026-12-25]** 20 / 18 (15 in its table 3) / 10 / 7 **fruits set**, not flowers, on trusses 1 to 4 | [SOURCED Lee 2014 https://koreascience.kr/article/JAKO201435640763603.pdf] |
| Seolhyang, best load | 20 to 25 fruits per plant and season: 10/6/5/4 or 8/5/4/3 | [SOURCED Lee 2014] |
| Seolhyang, elevated, truss 1 | 16 flowers; kept 4 to 5, 7 to 9 or all | [SOURCED Jeong 2013 https://koreascience.kr/article/JAKO201310457142847.pdf] |
| Geumsil, truss 1 | "about 22.4 fewer flowers" than Maehyang and Seolhyang. The wording is unclear, it may mean 22.4 flowers, which is fewer. Less thinning work | [SOURCED abstract https://scholar.kyobobook.co.kr/article/detail/4010027774404] |
| Geumsil, fruits kept per truss | **not found** | - |
| Geumsil yield | 24.6 g per fruit, 566.9 g marketable per plant, so about 23 fruits per season [DERIVED]; picked at 80 % colour | [SOURCED same abstract] |
| Trusses per season | 4 to 6 on one crown | [SOURCED Lee 2014] |
| Flowering dates, Seolhyang elevated, 2022/23 | 20 Oct, 11 Dec, 2 Feb, 10 Mar, so 52, 53 and 36 days apart | [SOURCED https://koreascience.kr/article/JAKO202328443365685.pdf table 3, control] |
| Harvest windows, load 25 | truss 1: 12 Dec to 21 Feb, 2: 24 Jan to 19 Mar, 3: 4 Mar to 13 Apr, 4: 24 Mar to 8 May. So 1 to 2 trusses in harvest at once (3 for a few days when not thinned) | [SOURCED Lee 2014] |
| Japan, Yubeni, elevated, 25 cm | 6 to 9 fruits on truss 1 | [SOURCED https://www.pref.kumamoto.jp/uploaded/attachment/283404.pdf] |
| Japan, Yumenoka, elevated, 20 cm | 11 on truss 1, later 4 to 5 per stalk | [SOURCED https://www.pref.nagasaki.jp/e-nourin/nougi/theme/result/H29seika-jouhou/shidou/S-29-13.pdf] |

### Harvest and yield

| What | Value | Source |
|---|---|---|
| Harvest interval | every 2 to 3 days | [SOURCED Lee 2014], at least twice a week [SOURCED https://www.rda.go.kr/webzine/2020/02/sub1-2.html] |
| Yield per plant, load 25 / 20 / unthinned | 487 / 439 / 572 g, 12 Dec to 8 May (**[CHECKED 2026-12-25]** 487 and 439 confirmed; 572 was not found again in the parts read) | [SOURCED Lee 2014] |
| Yield per plant, 7 to 9 per truss | 488 g, 24.8 marketable fruits of 19.7 g, Dec to 15 Apr | [SOURCED Jeong 2013] |
| Yield per plant and month | 100 to 113 g, about 5 to 5.7 fruits of 20 g | [DERIVED] |
| First flower to harvest, truss 1 | 4 Nov to 6 Dec = 32 days, longer in cold months | [SOURCED Jeong 2013; RDA https://www.rda.go.kr/middlePopOpenPopNongsaroDBView.do?no=2010, no day count given] |
| Same per metre of bed side | 0.57 to 0.65 kg per month | [DERIVED] with 5.71 plants per metre |
| Truss stalk length | mean 225 mm, 144 to 531 | already sourced in `research_strawberry_plant.md` |
| Plant spacing | 18 to 20 cm, two rows | [SOURCED manual above]. The scene uses 17.5 cm, two rows, 5.71 plants per metre of bed side |
| Fruits per plant on one date, farms in Sacheon | 2 to 9 (8 sample plants, mean 5.3) | [SOURCED https://koreascience.kr/article/JAKO202208960464014.pdf table 3] |

### Touching and hidden fruit

| What | Value | Source |
|---|---|---|
| Ripe fruit with a neighbour touching | **[CHECKED 2026-12-25]** 31.2 + 12.2 + 24.9 = **68 %** had an adjoining fruit (was: more than half) | [SOURCED Yamamoto 2014, Japan, table-top, https://www.jircas.go.jp/sites/default/files/publication/jarq/48-03-02_0.pdf] |
| Ripe fruit fully visible | 40 % from the aisle, 75 % from below, 90 % from the bench side | [SOURCED Yamamoto 2014] |
| **[CHECKED 2026-12-25]** Mature fruit per metre of bench in a robot test, Apr to May 2007; no picking regime is stated (was: regular picking) | 2.3 | [SOURCED Yamamoto 2014] |
| Who hides it | young trusses hang in front of and above older ripe fruit | [SOURCED Hayashi 2014, same journal 48-03-07] |

The split between "hidden by leaf" and "hidden by fruit" was **not found** as a number.

## 3. Counts in real photographs

Method: counted by eye on enlarged crops. "Fruits" means green size and larger. Fruitlets still inside the calyx, flowers and buds are not included.
Bed length comes from the ripe fruit width (35 mm, Kingsberry 45 mm [ASSUMED]) and an assumed lens angle, so **per-metre values are +-30 to 40 %**. Fruits hidden behind others are missed, which makes real beds look about 10 to 20 % emptier than they are [ASSUMED].
Press and tourism photos favour full, red places, so the averages are too high rather than too low.

| # | Photo | Where | ripe / turning / white+green | bed m | fruits/m | ripe/m | trusses/m | touching |
|---|---|---|---|---|---|---|---|---|
| 1 | `greenhouse_strawberry/bed_detail/01` | KR Seoul | 4.5 / 4 / 4, plus 28 fruitlets and flowers | 0.66 | 18 | 7 | 9, of which 6 with fruit | 0.6 |
| 2 | `greenhouse_strawberry/bed_detail/02` | KR Gimje, white gutter | few ripe, about 35 with fruitlets. **[CHECKED 2026-12-25]** 31 to 36 confirmed; 5 to 6 are ripe or nearly ripe | 1.6 (**[CHECKED 2026-12-25]** 1.2 to 1.3 is more likely) | 20 (28) | about 2 (4) | - | 0.6 |
| 3 | `greenhouse_strawberry/aisle/03` | KR Gimje, both sides seen | 5.5 / 7.5 / 17 | 2 x 0.6 | 25 | 5 | - | - |
| 4 | `fruit_load/kr_buan_seolhyang_from_below` | KR Buan, Seolhyang | 5.5 / 4 / 20 | 0.80 | 37 | 7 | 9 | 0.8 |
| 5 | `fruit_load/kr_rda_kingsberry_white_bed` | KR, Kingsberry | 9 / 6 / 26 | 0.68 | 60 | 13 | 12.5 | 0.8 |
| 6 | `fruit_load/kr_rda_hydroponic_row` | KR | 9.5 / 5 / 17 | 0.60 | 53 | 16 | - | 0.9 |
| 7 | `farm_reality/kr_truss_six_cut_pedicels` | KR Gimje | 4.5 / 2 / 8 | 0.35 | 40 | 13 | about 10 | 0.85 |
| 8 | `fruit_load/kr_rda_truss_mixed` | KR | trusses of 4, 5, 4, 3 with gaps | - | - | - | - | - |
| 9 | `fruit_load/kr_koreatimes_vbed_from_below` | KR | 9 / 1 / 22 | - | - | - | - | - |
| 10 | `fruit_load/jp_chiba_bed_side` | JP pick-your-own | 6.5 / 5 / 22 | 0.83 | 40 | 8 | 6 | 0.5 |
| 11 | `fruit_load/jp_chiba_bed_side2` | JP pick-your-own | 5 / 6 / 18 | - | - | - | - | 0.65 |
| 12 | `fruit_load/jp_chiba_aisle` | JP pick-your-own | 8 / 5 / 22 | - | - | - | - | 0.7 |
| 13 | `fruit_load/jp_yuzawa_green_bed` | JP pick-your-own | 35 / 4 / 17 | 2.2 | 25 | 16 | 6.5 | 0.7 |
| 14 | `fruit_load/jp_tokai_before_picking` | JP, before picking | 23 / 1.5 / 5.5 | 0.7 | 43 | 33 | - | 0.65 |
| 15 | `fruit_load/jp_shikoku_bed_from_below` | JP pick-your-own | 22 / 3 / 7 | 0.75 | 43 | 29 | 6.5 | 0.9 |
| 16 | `fruit_load/jp_maruchiba_row` | JP pick-your-own | 14 / 2 / 17 | 0.55 | 60 | 25 | - | 0.85 |
| 17 | `plant_habit/elevated_bed_trusses_over_lip_taiwan` | TW, white bed | 5 / 5 / 5 | 0.55 | 27 | 9 | 7 | 0.8 |
| 18 | `fruit_load/nl_gsd_front_2021_0901` and data set | NL Bleiswijk | no stage labels | about 0.73 | 31 to 50 (median frame) | - | - | 0.4 to 0.5, computed |
| 19 | own video frame | own video | 1 ripe, 2 to 3 white, 10 to 14 fruitlets, 1 flower | one plant | - | - | - | - |
| 20 | target picture | reference picture (looks synthetic) | 15 to 17 fruits in the front part, trusses of 1 to 3 | - | - | - | - | mostly single |

Summary:

- Korean beds: **median 37 fruits/m** (18 to 60, n = 7) and **median 7 ripe/m** (2 to 16, n = 7). **[CHECKED 2026-12-25]** Both medians stay the same with the corrected photo 2. Without photo 2, where ripe was only roughly counted, 10 ripe/m.
- Korean stage share (photos 1, 3 to 7, 9; 191 fruits): **ripe 25 %, turning 15 %, white and green 60 %**. Japanese pick-your-own (photos 10 to 16; 248 fruits): 46 / 11 / 43 %.
- Visible fruits per truss: 3 to 5 in Korea (3, 2, 3, 4.5 in photo 1; mean 4.3 in photo 4; mean 4.8 in photo 5; 5 in `farm_reality/kr_cluster_four_to_five`), 1 to 10 in Japan (mean 4.0 in photo 13, 6.4 in photo 15).
- Truss shape: 9 trusses measured in photos 5, 10, 11 and 17. Fruit centres spread over **60 to 110 mm sideways (median 84) and 30 to 150 mm in height (median 85)**. Real trusses are as tall as they are wide.
- Hang depth: in photo 2 some fruit tips hang about 275 mm (EST) below the lip while others hang at 100 mm, on the same bed.
- **Picked pedicels stay on the truss** without fruit: about 6 on one truss in photo 7, also in photos 10, 15 and 18. Nearly every truss in harvest shows this. The simulation has none.
- Fruits are uneven along the bed: dense bundle, then 10 to 20 cm with almost nothing (photos 4, 8, 13, 16, 18).
- The youngest truss (flowers, fruitlets) stands above the lip or lies on it (photos 1, 10, 11, 12, 15).

### Data set check of touching

Growing Strawberries Dataset, 6 fixed cameras in front of Dutch gutters, 2021 and 2022 [SOURCED https://doi.org/10.4121/e3b31ece-cc88-4638-be10-8ccdd4c5f2f7.v1]. Two boxes "touch" when the gap is below 10 % of the smaller width. The same code was run on the simulated plants, front view, 0.73 m windows.
**[CHECKED 2026-12-25]** The four shares were recomputed and are identical. They come from only 12 plants, hourly frames and 2D boxes, so the 2,266 frames are not independent. Licence CC BY-NC-ND.

| | fruits in view | share touching | largest clump | mean clump |
|---|---|---|---|---|
| NL, frames with 18 to 26 fruits (n = 721) | - | 0.46 | 4 | 1.4 |
| NL, 27 to 37 (n = 697) | - | 0.47 | 5 | 1.5 |
| NL, 38 to 50 (n = 480) | - | 0.52 | 7 | 1.5 |
| NL, 51 to 70 (n = 368) | - | 0.51 | 7 | 1.5 |
| Sim, plants of the renders | 58 | **0.95** | **18** | 7.4 |
| Sim, generator of 18:37 | 46 | 0.88 | 13 | 4.1 |

The simulation counts hidden fruits too, the data set mostly does not, so part of the gap is method. Boxes also overstate contact. In 3D, 42 % of the rendered plants' fruits have a neighbour closer than 5 mm.

## 4. What the yield says about load at one moment [DERIVED]

- Thinned: 25 fruits over 147 harvest days = 0.17 fruits per plant and day. Times 32 to 50 days on the plant = **5.5 to 8.5 growing and ripe fruits**. **[CHECKED 2026-12-25]** The 25 fruits are trusses 1 to 4 only; trusses 5 and 6 also fruited, so this is a lower bound for spring.
- Not thinned: 55 fruits over 157 days = 0.35 per day = 11 to 17. The renders (14.0) sit here.
- Ripe on a picking day: 0.17 x 2 to 3.5 days = **0.35 to 0.6 per plant, 2 to 3.4 per metre** of bed side. Yamamoto measured 2.3 (**[CHECKED 2026-12-25]** picking regime unknown, so no proof). With weekly picking about 7 per metre.
- Most plants have no ripe fruit on a given day in a working farm.

## 5. Counts in the simulation, and ratio

12 files `out/strawberry/plants/plant_*_lod1.json`, mean per plant (min to max):
ripe 4.33 (2 to 7), turning 2.42 (1 to 5), white and green 7.25 (3 to 12), flowers 1.42, buds 0.75, trusses 2.08 (1 to 3), 6.7 fruits per truss. **No plant without ripe fruit** [SIM].

| Render | Fruits per metre (projected from the scene) | Counted by eye |
|---|---|---|
| `strawberry_lite_work_pt.png` | 67 (12 trusses/m) | left part: 7 trusses, 31 fruits, 6 ripe. Next to it one truss of 11 and a merged clump of 3 to 4 trusses with 26 fruits, 12 ripe, all touching |
| `strawberry_lite_photo_pt.png` | right bed 78 to 88, left bed 70 to 79 | near right: clumps of about 18 (2 trusses, 6 ripe) and 17 (7 ripe), nearly all touching |
| `strawberry_hero_hero_pt.png` | 81 (11.5 trusses/m) | about 65 of 71 visible, 21 ripe; clumps of 13, 11, 12, 8 |

| Quantity | Real | Sim, renders | ratio | Sim, 18:37 generator | ratio |
|---|---|---|---|---|---|
| Fruits per metre, KR median 37 | 37 | 80 | **2.2** | 63 | 1.7 |
| same, densest KR bed | 60 | 80 | 1.3 | 63 | 1.05 |
| same, JP pick-your-own median | 43 | 80 | 1.9 | 63 | 1.5 |
| Ripe per metre, KR median 7 to 10 | 7 to 10 | 24.8 | **2.5 to 3.5** | 21.9 | 2.2 to 3.1 |
| Ripe per metre, JP pick-your-own | 25 | 24.8 | 1.0 | 21.9 | 0.9 |
| Ripe per metre, regular picking | 2 to 3.4 | 24.8 | 7 to 12 | 21.9 | 6 to 11 |
| Fruits per truss | 4.5 | 6.7 | 1.5 | 5.8 | 1.3 |
| Trusses per metre | 9 to 12.5 KR, 6 to 7 JP | 11.9 | 1.0 to 1.9 | 10.8 | 0.9 to 1.7 |
| Touching share, front view | 0.52 | 0.95 | 1.8 | 0.88 | 1.7 |
| Truss width / height, mm | 84 / 85 | 98 / 53 | 1.2 / 0.6 | 110 / 56 | 1.3 / 0.7 |

The sim values are physical counts, the photo values are visible counts. Allowing for 15 % hidden fruit, the first ratio is about 1.8 instead of 2.2.

## 6. Recommendation

The counts alone point to about -45 % (37 visible per metre, 15 % hidden, 5.71 plants per metre = 7.6 fruits per plant). The number of fruits was reduced only a little on purpose: the default stays at the full end of what Korean photos show (59 per metre against 53 to 60 in photos 5 and 6). Red fruit must fall more than the total.

### 6.1 Truss age instead of random stage lists

Tested in a temporary copy, 4,000 plants per preset [SIM test]. Days are [ASSUMED] within the sourced 32 to 50 day range.

```
# stage limits in days after the flower opens: flower 4, green 22, white 33, pink 35.5, turning 38.5, then ripe
def stages(rng, age, n, since, dt):                                  # age of first flower, since = days since the bed was picked
    out, t = [], 0.0
    for i in range(n):
        a = age - t + rng.normal(0, 1.2); t += rng.uniform(.6, 1.4) * dt * (1.5 if i == 0 else 1)
        if a < -9: continue
        out.append("bud" if a < 0 else "flower" if a < 4 else "green" if a < 22 else "white" if a < 33 else "pink" if a < 35.5
                   else "turning" if a < 38.5 else ("ripe" if a < 42.5 else "deep") if a < 38.5 + since else "picked")
    return out
# plant: period = N(P, .12 P); first age = U(0, period) - 6; then age += period while age < 83; n = clip(round(N(n, sd)), 2, 11) per truss
# a truss with only "picked" is cut off and disappears
```

**[CHECKED 2026-12-25]** Model rebuilt with separate code: 10.4 fruits, 1.86 ripe, 1.34 turning, 7.2 white and green, 31 % without ripe, so the table below holds. **One fault: 1.05 of the 1.86 ripe fruits (56 %) come out as `deep`.** Seolhyang is picked at 80 %
colour, and the gap analysis allows `deep` for at most 5 % of ripe. Draw them as `ripe`, with `deep` at 5 to 10 % of ripe. v3 has the same fault (45 % in `normal`, 48 % in `heavy`).

| Preset | n, sd | period P | dt | days since picking | fruits | ripe | turning | white+green | flower+bud | fruits/m | ripe/m | no ripe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `commercial` (thinned, picked every 2 to 3 days) | 4.8, 1.2 | 32 | 2.6 | 35 %: 0 to 1, 65 %: 1 to 3.5 | 5.5 | 0.2 | 0.9 | 4.4 | 1.9 | 32 | 1.3 | 80 % |
| **`default`** | 6.4, 1.7 | 26.5 | 2.4 | 20 %: 0 to 1, 45 %: 3 to 10, 35 %: 10 to 16 | **10.3** (2 to 22) | **1.9** | **1.3** | **7.1** | 3.1 | 59 | 10.7 | 31 % |
| `heavy` (pick-your-own before opening) | 8.0, 1.8 | 24 | 2.0 | 10 %: 0 to 1, 40 %: 4 to 10, 50 %: 10 to 16 | 14.8 | 3.2 | 1.8 | 9.8 | 4.2 | 84 | 18 | 15 % |

`since` should be drawn per bed section of 1 to 3 m, not per plant, because people pick along the row [ASSUMED]. Then one stretch is freshly picked and the next is red.
The periods are shorter than the sourced 36 to 53 days, so that the default stays "a little" below today's load. This is a choice, not a measurement.

Default by state: just picked 8.7 fruits, 0.1 ripe; normal 10.1 and 1.6; before picking 11.6 and 3.2.
Ripe per plant: 0: 31 %, 1: 19 %, 2: 17 %, 3: 14 %, 4: 11 %, 5 or more: 9 %.

### 6.2 Same result as a simple table

Trusses with fruit per plant: 1: 7 %, 2: 70 %, 3: 22 %, 4: 1 %. Half of the plants have a third truss that is mostly buds and flowers.

| Truss | fruits | picked | ripe+deep | turning+pink | white | green | flower | bud |
|---|---|---|---|---|---|---|---|---|
| oldest | 4.9 | 1.8 | 1.7 | 1.2 | 1.5 | 0.5 | 0 | 0 |
| second | 4.8 | 0 | 0.1 | 0.2 | 1.2 | 3.3 | 0.6 | 0.8 |
| youngest (51 % of plants) | 1.2 | 0 | 0 | 0 | 0 | 1.2 | 0.8 | 2.4 |

### 6.3 Truss shape

| Item in `truss()` | now | new | why |
|---|---|---|---|
| side node, sideways factor | U(.5, 1.0) | U(.10, .50) | trusses are 84 mm wide, not 98 to 110 |
| side node distance | 26 to 66 mm | 15 to 100 mm | nodes at different heights |
| pedicel length | 35 to 75 mm | 30 to 120 mm | hang heights differ |
| push-apart direction, vertical part | .55 | 2.0 | fruits slide past each other in height instead of forming a flat plate |
| push-apart distance | 1.10 for all | 1.08 for 40 % of pairs, U(1.15, 1.35) for the rest | about half should touch |
| stalk length L | 0.13 to 0.20 m | 0.12 to 0.26 m | depth varies on one bed (photo 2) |
| base azimuth | linspace(-.75, .75) + N(0, .15) | linspace(-.95, .95), shuffled, + N(0, .22), clipped to +-1.3; one truss: N(0, .55) | dense bundles next to gaps |

Test with the default load: truss 85 mm wide and 91 mm tall (real 84 and 85), touching share **0.67** (from 0.95), largest clump 8 (from 18). Load change alone gives 0.83, so both changes are needed. 0.67 is still above the Dutch 0.52 and inside the 0.5 to 0.9 counted by eye. **[CHECKED 2026-12-25]** It also fits the 68 % of Yamamoto 2014, so 0.70 is a fair upper limit and 0.5 is not needed. Fruit tips reach 262 mm below the plant base (5 % lowest), before 190 mm. Shorten L to 0.22 if the lower rail is in the way.

### 6.4 Details that sell it

- Draw "picked" as a bare pedicel, 5 to 20 mm shorter than normal (**[CHECKED 2026-12-25]** bare length about 35 to 70 mm in photo 7), with a dry brown tip and no calyx [PHOTO: photo 7, 15, 18; lengths ASSUMED].
- Youngest truss: L 0.08 to 0.14 m, kept above or on the lip, not hanging [PHOTO: 1, 10, 11; lengths ASSUMED].
- About 40 % of ripe fruits fully visible from the aisle, the rest partly behind a green fruit of the next truss or a leaf [SOURCED Yamamoto 2014]. Check this in the label images after the change.

## 7. Not found or weak

- Fruits kept per truss for Geumsil. Use the RDA rule.
- Measured fruits per plant by stage on one day in a Korean farm. Table 3 of the Sacheon paper is the closest (fruits only, no stage).
- Day count from flower to ripe for Seolhyang by month.
- Truss sideways spread in the literature. Only my 9 photo measurements.
- Hidden by leaf versus hidden by fruit, as separate shares.
- Scale of the photos: no ruler in any of them. Touching shares in the photo table are eye estimates to about +-0.1.
- The recommendation was tested on geometry only.
