# Old leaves inside the strawberry canopy (2026-12-25)

> Background study, written before the present generator. Statements about "our plants", "the generator" and "[SIM]" refer to earlier versions (v1 to v3) and not to the plants in this package.

Purpose: where old leaves (노엽) sit in the canopy of an elevated bed, how much of them can be seen, how people take them out, and how to build this in
`sfgen/strawberry_plant.py`. Colours, stages S0 to S6 and the detachment mechanics are in `research_strawberry_plant.md` section 2 and are not repeated.
Photos: `refs/strawberry/canopy_old_leaf/` (18 files, `SOURCES.csv`).

Tags: **[SOURCED n]** = read in source n (URL list in section 10). **[PHOTO file]** = counted or measured in that picture. **[DERIVED]** = calculated, the way is given.
**[ASSUMED]** = engineering guess. **[SIM]** = [DERIVED] by ray casting in our own plant geometry (section 5), so it says something about our model, not about a farm.
KR / JP / NL / NO = country of the source.

**Second pass, 2026-12-25:** sources 1, 2, 7, 9, 10, 12, 13, 15, 16, 17 and the key photos were opened a second time; 4, 5, 6, 8, 11, 14 and 18 to 21 were not. Every changed statement carries **[CHECKED 2026-12-25]**. "v3" = an earlier version of `strawberry_plant.py`; the version after it, called "19:13" below, had 14 to 19 leaves and a new `drape()`, and its values are given where they differ.

## 1. Short answer

1. Texts and photos put old leaves at the plant base, under and between fresh leaves, not only in front of the wall. In the one photo where
   the unwanted leaves were marked by hand (**[CHECKED 2026-12-25]** the report does not say by whom, so not "by growers"), 57 to 67 % of the marked area is above the lip line (60 to 73 % in the second measurement; one large leaf alone is 53 % of the area) [PHOTO `jp_elevated_unwanted_leaves_mask.png`, JP].
2. **No source gives a measured share of hidden and visible old leaves, or a count of old leaves per plant per visit.** The placement table in section 4 is therefore [ASSUMED], built
   on phyllotaxy, a few photos and the texts. Treat the shares as uncertain by about +-10 points each.
3. Most leaves that growers remove are not brown. They are dull or mottled green to yellow with a brown tooth rim (S1, S2). Dry brown ones are the minority.
4. Our plants (18:37) carry about 2,700 cm2 of fresh leaf [SIM]; Seolhyang in single pots has 1,250 to 1,550 cm2 [SOURCED 1]. **[CHECKED 2026-12-25]** Raised-bed Seolhyang spans 555 to 1,764 cm2 (section 3), and with the old-leaf poses of v3
   **14 leaves with about 1,650 to 1,750 cm2 (LOD2) hide old leaves nearly as well as 17 to 18 leaves do** (rule 6). Default: 14 leaves (12 to 16), not 17.
5. The generator has an `OLD_PLACE` table that puts leaves inside. An earlier version had a geometry fault: `drape()` pulled parts of the inner old leaves through the gutter wall (section 7).

## 2. What is known about position and number

### 2.1 Position

| Finding | Value | Tag |
|---|---|---|
| Phyllotaxy 2/5: leaf 6 stands over leaf 1, so an old leaf lies directly under a leaf 5 ranks younger | 144 deg | [SOURCED 4 KR, 9 JP] |
| Direction of the oldest leaf: aisle side (within 50 deg) / along the row / to the bed centre | 28 / 44 / 28 % | [DERIVED] uniform azimuth; every direction is equally likely with 144 deg steps |
| Growers' wording | "lower leaves that have sagged down and are shaded" (밑으로 쳐져 그늘진 하엽) | [SOURCED 2 KR] |
| | old leaves "spread out at the plant base" (株元で広がっている老化葉) | [SOURCED 12 JP] |
| | the outermost leaf that has fallen to the ground is the old one | [SOURCED 14 JP, hobby] |
| Unwanted leaves marked by hand (annotator not stated **[CHECKED 2026-12-25]**), one picture of about one bed section | 8 visible pieces: 4 fully in the canopy above the lip, 1 large leaf at the lip edge, 3 at or below the lip | [PHOTO `jp_elevated_unwanted_leaves_mask.png`] |
| Share of the marked area above the lip line | 61.6 % (57 to 67 % depending on where the lip line is drawn) | [PHOTO, same] |
| Same farm, second picture | yellow-tan leaf inside the canopy, dry leaves on the substrate under it, several half green leaves in front of the wall | [PHOTO `jp_elevated_runner_photo.jpg`] |
| Upper part of the canopy | one yellow leaf between fresh ones near the bed middle | [PHOTO `kr_seolhyang_yellow_leaf_upper_middle.jpg`] |
| Middle of the canopy | one dark dry shrivelled leaf; none in front of about 2.5 m of gutter | [PHOTO `kr_nonsan_white_gutter_dry_leaf_mid_canopy.jpg`] |
| At the lip, covered by a fresh leaf | one brown leaf, only a small patch visible | [PHOTO `farm_reality/jp_truss_support_one_band_hidden_old_leaf.jpg`] |
| Own video frames | **[CHECKED 2026-12-25]** 2 old leaves in one spot about 0.3 m wide: a brown leaf end under fresh leaves and a dull wilted leaf behind a truss. All 7 frames show the same spot (was: about 3 in 0.6 m) | [PHOTO, own video] |
| Before / after removal, about 2 front plants | **[CHECKED 2026-12-25]** 2 lip leaves (green-yellow, brown tooth rim) and at least 1 to 2 leaves on the substrate or inside were taken: about 2 per plant, about half at the lip | [PHOTO `old_leaf/position_before_after_removal.jpg`, JP] |
| Radius from the crown and height above the substrate, measured on a farm | **not found** | |

### 2.2 How many can be seen from the aisle

| Place | Old leaves visible | Tag |
|---|---|---|
| Nonsan KR, 23 Mar 2024, about 2.5 m of bed | 1 dry leaf in the canopy, 1 scrap at the lip, 0 hanging | [PHOTO] |
| Pyeongtaek KR, 29 Mar 2025, closed spring canopy | 0 | [PHOTO `kr_spring_canopy_*.jpg`] |
| Cheonan KR, 14 Mar 2026 | 0 | [PHOTO `kr_cheonan_*.jpg`] |
| Japan, elevated, about 1 m | 0 yellow or brown, several dull lower leaves | [PHOTO `jp_elevated_about_1m_no_old_leaf_visible.jpg`] |
| Own video | **[CHECKED 2026-12-25]** 2 in one chosen spot; no rate per plant can be derived (was: 0.9 per front plant) | [PHOTO] |
| Gimje KR, white gutter, about 1.2 m | **[CHECKED 2026-12-25]** 1 pale leaf with a wide dry brown rim in front of the wall | [PHOTO `greenhouse_strawberry/bed_detail/02`] |
| Kingsberry KR, 0.68 m | **[CHECKED 2026-12-25]** 1 pale leaf with a brown edge behind the trusses | [PHOTO `fruit_load/kr_rda_kingsberry_white_bed.jpg`] |

The three Korean farms receive visitors, so they are probably cleaner than normal. **[CHECKED 2026-12-25]** With the added photos the range is 0 to about 1 hanging leaf per front plant (upper end: JP before/after photo), so the farm matters more than any average.

A blogger who took out mainly inner leaves writes that the amount of leaves looks unchanged from outside [SOURCED 11 JP, hobby; PHOTO `jp_garden_before_removal.jpg`, `jp_garden_after_removal.jpg`].

### 2.3 Number per plant and visit

| Parameter | Value | Tag |
|---|---|---|
| New leaves | 1 per about 8 days at 17 to 20 degC | [SOURCED 4 KR] |
| | 8 to 9 days at 15 to 20 degC, 6 to 7 days at 20 to 30 degC, per bud | [SOURCED 9 JP] |
| Leaves on plants from which leaves are not thinned, Seolhyang, 18 cm x 11 cm, **[CHECKED 2026-12-25]** **single 1/5000 a pots standing on a raised bed, planted late (10 Oct)**, not a normal elevated-bed crop | 9.7 (Nov), 12.1 (Dec), 14.1 (Jan), 15.5 (Feb), 15.0 (Mar), 18.3 (Apr) | [SOURCED 1 KR] |
| Old leaves falling due in 14 days | 0.7 to 1.0 per bud, 2.1 to 2.8 for a plant with 2 buds | [DERIVED] leaf appearance minus growth of the leaf count |
| Upper limit per visit | 2 to 3 leaves | [SOURCED 12 JP] |
| | 1 or 2 oldest leaves every 2 weeks. **[CHECKED 2026-12-25]** This is a trial treatment (everbearing 'Favori', open tunnel, May to Oct), not a limit; 2 leaves cost yield | [SOURCED 15 NO, tabletop trial] |
| Interval | every 2 weeks in winter, up to 3 weeks in spring; some farms every 1 to 2 weeks, some never from Sep to May; many stop at first harvest | [SOURCED 9 JP] |
| Winter rule | take only diseased or yellowed leaves; stronger thinning in spring | [SOURCED 4 KR] |
| Leaves to keep | 5 at first truss, 6 to 7 at flowering, 7 to 8 at first harvest | [SOURCED 1 KR] |
| Count of old leaves per plant at a visit | **not found** | |

Build value for a two-week interval: P(0, 1, 2, 3, 4) = .15, .35, .32, .14, .04, mean 1.6 [ASSUMED from the rows above]. The generator uses .15, .27, .30, .18, .10, mean 1.8. That is also
plausible (interval nearer 3 weeks). No change needed.

## 3. Canopy around the old leaves

| Parameter | Winter (Dec to Feb) | Spring (Mar to May) | Tag |
|---|---|---|---|
| Fresh leaf area per plant, not thinned | 1,416 / 1,326 / 1,386 cm2 | 1,259 / 1,554 cm2 (Mar, Apr) | [SOURCED 1 KR, single pots on a raised bed] |
| **[CHECKED 2026-12-25]** Raised-bed Seolhyang, other trials | 555 to 956 cm2 (young plants); 1,667 and 1,764 with CO2 at 1,000 / 1,500 ppm | 1,058 to 1,398 cm2 | [SOURCED https://koreascience.kr/article/JAKO202208774085900.pdf , JAKO202009863557377, JAKO202011863198244, JAKO201435640763603, all KR] |
| Same with 9 leaves kept | 693 / 676 / 523 cm2 | 898 cm2 | [SOURCED 1 KR] |
| **[CHECKED 2026-12-25]** Leaf number the same paper advises | 12 in December, 14 from January | 14 (Mar) | [SOURCED 1 KR] |
| Other cultivar, Yumenoka, untreated | 1,859 to 2,251 cm2 | 2,643 cm2 (Mar) | [SOURCED 13 JP, elevated] |
| Mean area of a whole leaf | 89 to 117 cm2 | 84 to 85 cm2 | [DERIVED] area / leaf count of [1] |
| Plant height | 174 mm (Feb) | 392 mm (May) | [SOURCED 2 KR, soil] |
| **[CHECKED 2026-12-25]** Plant height, raised beds | 226 to 252 mm (25 Feb, petiole 128 to 141 mm); 320 to 330 mm (mid Jan, petiole 197 to 208 mm) | 315 to 345 mm (mid Mar) | [SOURCED https://koreascience.kr/article/JAKO201310457142847.pdf ; https://koreascience.kr/article/JAKO202232055725395.pdf , KR] |
| Target height in harvest | 15 to 25 cm; more than 25 cm is called overgrown | | [SOURCED 4 KR] |
| Petiole | 91 mm (Feb) | 209 to 229 mm (May) | [SOURCED 2 KR, soil] |
| Leaflet length x width | 69 x 56 mm | 107 x 84 mm | [SOURCED 2 KR, soil] |
| Leaf area index over a 0.55 m wide canopy | 2.9 | 3.1 (2.7 over 0.65 m) | [DERIVED] from [1], 11.1 plants per m of bed; canopy width [ASSUMED] |
| Target LAI for leaf picking | 3.0. **[CHECKED 2026-12-25]** Target of one 2006 glasshouse trial with everbearing cultivars, not a general grower rule | | [SOURCED 16 NL] |
| **[CHECKED 2026-12-25]** **Petiole** angle above the substrate (not the blade), November, n = 10, rank 1 (young) to 6 | 82, 80, 75, 66, 64, 49 deg | | [SOURCED 17 JP] |

So a line of sight straight down meets about 3 fresh leaves on average.

Petioles on the lip lie flat and turn down over it; dull lower leaves hang under the fresh ones [PHOTO `kr_cheonan_petioles_over_lip.jpg`, `kr_spring_canopy_close.jpg`].

## 4. Placement table for the generator

Angles as in `leaf_organ`: `az` = 0 towards the aisle, both signs; `elev` = start angle from the vertical; `length` = petiole; `tilt` = blade below horizontal; `k` = bending under gravity.
All shares, ranges and stage mixes are **[ASSUMED]**; the last three columns are **[SIM]** for the recommended canopy (17 leaves, about 1,970 cm2), two beds, 100 leaves per class.

| Class | Share | az (rad) | elev (rad) | length (m) | tilt (rad) | k (rad/m) | Visible to a worker, mean | Less than 10 % visible | Fresh leaves over it, median (10 to 90 %) |
|---|---|---|---|---|---|---|---|---|---|
| lip: over the lip, in front of the wall | .20 | 0 to 0.9 | 1.10 to 1.40 | .110 to .160 | from the petiole | 11 to 19 | .85 | 0 % | 0 (0 to 2) |
| under: on the substrate or lip, aisle side | .20 | 0 to 1.1 | 1.30 to 1.50 | .060 to .100 | 0 to 0.5 | 6 to 14 | .55 | 6 % | 2 (0 to 4) |
| midlow: between petioles, under the fresh blades | .22 | 0 to 3.14 | 0.60 to 1.05 | .085 to .135 | 0.3 to 1.2 | 2 to 7 | .27 | 42 % | 4 (1 to 7) |
| midhigh: yellowing leaf still held up among fresh ones | .08 | 0 to 3.14 | 0.30 to 0.60 | .120 to .170 | 0.2 to 0.9 | 2 to 5 | .19 | 47 % | 5 (2 to 7) |
| side: towards the neighbour plant | .18 | 1.2 to 2.0 | 0.90 to 1.30 | .085 to .130 | 0.2 to 1.0 | 4 to 12 | .14 | 57 % | 4 (2 to 6) |
| inner: towards the bed centre | .12 | 2.44 to 3.14 | 0.80 to 1.30 | .075 to .125 | 0.2 to 1.0 | 4 to 12 | .12 | 62 % | 5 (2 to 7) |
| **all, weighted** | 1.00 | | | | | | **.39** | **32 %** | mean 3.0; 68 % have 2 or more |

| Class | Petiole end: radius from crown / height (mm, median) | Blade centre height (mm) | Stage S1-S2 / S3-S4 / S5-S6 | `dead` share |
|---|---|---|---|---|
| lip | 128 / -4 | -25 | 30 / 40 / 30 % | .30 |
| under | 86 / 29 | 8 | 25 / 35 / 40 % | .40 |
| midlow | 100 / 59 | 37 | 40 / 45 / 15 % | .15 |
| midhigh | 92 / 116 | 92 | 60 / 35 / 5 % | .05 |
| side | 110 / 15 | 7 | 35 / 45 / 20 % | .20 |
| inner | 101 / 15 | 8 | 35 / 40 / 25 % | .25 |

Positions are [SIM] medians; stage mixes are [ASSUMED]. Blade scale .78 to 1.05, dry ones x .82 (as in the generator).

Why these shares:
- Azimuth alone gives 28 / 44 / 28 % (section 2.1). The aisle side gets more (.20 + .20 + part of the middle classes) because leaves lean to the light and fall over the open edge [ASSUMED].
- Check with the marked photo: the table predicts that 29 % of the old leaves a worker can see (more than 10 % visible) are lip leaves [SIM]. The photo has 3 or 4 of 8 (38 to 50 %). The generator's lip share of .36 predicts
  59 %. With only 8 pieces both are possible; the photo sits between them. **Any lip share from .20 to .30 can be defended.**
- The table gives 0.3 lip leaves per plant. The farm photos give 0 to about 1. So make it depend on the farm (rule 4 in section 8).

Comparison with `OLD_PLACE` of 18:37 (lip .36, middle .30, between .18, under .16), same canopy, blades clamped correctly: mean visible .33, hidden 41 %, 2 or more leaves over it 67 % [SIM]. **The present table is
already close.** **[CHECKED 2026-12-25]** v3 now has all six classes (lip .24, under .18, middle .22, high .08, between .17, inner .11). This lies between the reports and is the merged choice. What the 18:37 version lacked was the upper yellowing leaf (midhigh) and a distinct leaf on the aisle side under the canopy; its `under` starts at 0.6 rad and goes mostly backwards.

## 5. Visibility calculation

Method [SIM]: 9 plants x 2 rows from `SP.plant` (pitch 0.175 m, rows +-0.10 m) without old leaves, gutter wall and flat substrate, then one test leaf at a time, 120 points on its blade, rays to the viewpoint (Blender BVH, CPU).
Visible = share of the points not hidden by the plants or the gutter; points hidden by the leaf itself are left out. Worker = best of 3 eye positions 0.55 m above the bed and 0.45 m in front of the wall.
Level = 0.15 m above the bed, 0.38 m in front. Low = 0.12 m below the bed surface, 0.35 m in front. Top = 0.75 m above the bed centre.

Control without plants: worker .90 to 1.00 for all classes, so the numbers below come from the canopy. Sampling error of the means is .01 to .03. The larger error is the model itself.

| Class | Worker, dense (19 leaves, 2,660 cm2) | Worker, recommended (17, 1,970) | Worker, winter (13, 1,240) | Level, recommended | Low, recommended | Top, recommended |
|---|---|---|---|---|---|---|
| lip | .78 | .85 | .89 | .94 | .97 | .06 |
| under | .36 | .55 | .66 | .84 | .89 | .08 |
| midlow | .15 | .27 | .41 | .74 | .51 | .04 |
| midhigh | .10 | .19 | .35 | .48 | .64 | .08 |
| side | .09 | .14 | .43 | .65 | .08 | .01 |
| inner | .05 | .12 | .24 | .73 | .00 | .01 |
| all, weighted | .29 | .39 | .54 | | | |

Useful for the robot:
- From straight above almost no old leaf is visible, in all three canopies (.18 or less).
- A camera at canopy height that looks in horizontally sees much more of the inner leaves (.48 to .74) than a standing worker (.12 to .27).
- In the winter canopy only 13 % of the old leaves are hidden (less than 10 % visible), in the recommended one 32 %, in the dense one 44 %.

Not included: string, trusses of the neighbour bed, leaves moved by hand, light and contrast.

## 6. How people do it

| Step | What sources say | Tag |
|---|---|---|
| Find | look from straight above and take the lower one of two overlapping leaves | [SOURCED 9 JP] |
| Decide | take the oldest if it is discoloured or comes off easily when the petiole is held and shaken; leave the ones that do not | [SOURCED 9 JP] |
| | leaves that do not come off easily are still young | [SOURCED 11 JP, hobby] |
| Part the leaves | **not found**: no text says which hand, how many leaves are held, or from which side | |
| Hold the plant | one hand presses the plant base down, the other pulls | [SOURCED 14 JP, question page] |
| Grip | petiole close to the crown, thumb and index finger, about 4 to 6 cm from it | [PHOTO `jp_garden_grip_near_petiole_base.jpg`, garden, EST] |
| | about the middle of the petiole | [PHOTO, Fig. 5 of 7, JP robot study] |
| | petiole diameter 1 to 5 mm; do not crush or break it | [SOURCED 7 JP] |
| Pull | push the base of the stalk down and swing left and right | [SOURCED 11 JP, hobby] |
| | lightly obliquely downwards, with a light twist | [SOURCED 14 JP, question page] |
| Clean | the sheath (ハカマ) must come off with the petiole | [SOURCED 12 JP] |
| After | spray against anthracnose on the same day, wounds are infection sites | [SOURCED 4 KR] |
| | push substrate back to the crown | [SOURCED 8 JP] |

Time:
- Old leaves, diseased leaves and runners together, elevated beds, October to May: 125 h per 10 a with 7,800 to 8,700 plants [SOURCED 10 JP] = 52 to 58 s per plant and season = **about 3.6 s per plant** at 15 rounds [DERIVED; number of rounds ASSUMED].
- Nursery: 93.6 min per 720 plants = 7.8 s per plant [search summary only, the journal site was closed; KR].
- Time for parting alone: **not found**.

Build sequence for a robot demonstration [ASSUMED, put together from the rows above]: look in at canopy height; push 2 to 5 fresh leaves up and sideways by their petioles, not their blades; follow the old petiole down to the crown; pinch it 3 to 5 cm
from the crown; bend outwards and down, small left-right swing; pull; check that the sheath came with it; let the fresh leaves go slowly.

Damage to avoid: fresh petioles snapped at the lip, trusses and flowers torn off with the leaf, the crown lifted out of the substrate, more than 2 to 3 leaves per visit [first three ASSUMED, last SOURCED 12]. Too much removal costs yield: taking 2 leaves
every 2 weeks reduced it [SOURCED 15 NO]. Pulling off sheaths makes the crown thinner [SOURCED 1 KR].

What remains: a clean scar if the sheath comes off; otherwise stubs of a few cm [PHOTO `kr_seolhyang_petiole_stubs.jpg`]. Remains rot and cause disease [SOURCED 14 JP, question page].

### Robots and papers

| Work | What it does | Reported | Tag |
|---|---|---|---|
| Hokkaido, elevated bed, two remote controlled arms | removes unwanted leaves and runners; soft wavy 2-finger hand, grip then pull | segmentation of unwanted leaves 71.3 % to 79.7 %, runners 64.4 % to 75.4 %, about 3 frames/s. **[CHECKED 2026-12-25]** The two values of each pair are two models on the example picture, not a range. The report does not say that the missed parts were hidden: the large missed leaf is almost fully visible and dull green, so **colour** is as likely a cause | [SOURCED 7 JP] |
| SARAL-Bot, student contest, model plants | finds dead leaves by colour, removes them | more than 95 % detection, about 12 s per leaf | [SOURCED 18] |
| Safe Leaf Manipulation, sweet pepper | plans how to push one leaf to see the fruit | visibility before .44 +- .23, more than 1 min of computing | [SOURCED 19] |
| WSU, strawberry harvest | fan moves the leaves | picking 58 % to 74 % | [SOURCED 20] |
| SROI | hand-held gripper that records human work, includes leaf and runner removal | data collection, no hidden-leaf figure | [SOURCED 21] |

**Not found:** a robot or paper that parts strawberry leaves to find and remove hidden old leaves, and an open dataset with old-leaf masks. This was a limited search.

## 7. Fault in an earlier version of the generator (version of 18:37)

`drape()` had the condition `(z < -0.004) & (y > w)`. It was true for every blade point below the substrate anywhere in the bed, and moved that point to the outside of the front wall. The blade was then stretched through the gutter. The present `drape()` is a different function.

**[CHECKED 2026-12-25]** Fault confirmed with separate code. In v3 it is gone for lip, middle, high, between, inner and the fresh lip leaves (median longest edge 12 to 14 mm, 40 leaves each). **It remains for `under`: 31 mm, 70 % of the leaves
have an edge over 25 mm, and 88 % have more than 2 % of their faces inside the wall.** Version of 19:13: 23 mm, 40 % and 82 %, so better but not gone. Look at `under` leaves in a close-up.

| Place | Longest triangle edge, median, version of 18:37 | Without `drape` | Leaves with vertices moved more than 10 mm sideways |
|---|---|---|---|
| lip | 13 mm | 13 mm | 50 % (expected there, median 10 mm) |
| middle | 95 mm | 12 mm | 53 % |
| between | 95 mm | 12 mm | 93 % |
| under | 137 mm | 11 mm | 100 % |

Measured on 40 leaves per place at LOD2. Fix that was tried: use this condition only near the wall, `near = (y > w) & (y < -LIP_Y + .004); fr = near & (z < LIP_Z + .002)`, so that all other low points are set to z = 4 mm. Result: median edge 12, 13 and
11 mm for middle, between and under. Side effect: lip leaves with an edge over 25 mm go from 15 % to 30 %, so look at the lip leaves again after the change. Fresh leaves are not affected (38 of 121 long edges without `drape`, 39 with it).

## 8. Build rules

1. No part of a leaf may pass through the gutter wall (section 7).
2. Placement: use the table in section 4. Smallest change: keep `OLD_PLACE`, lower `lip` to .20 to .30, add `midhigh` (.08), split `under` into an aisle side (az 0 to 1.1) and an inner side (az 2.44 to 3.14).
3. Number per plant: keep the present draw (mean 1.8) or use .15, .35, .32, .14, .04 (mean 1.6).
4. Farm state per bed: clean (0 to 0.3 old leaves per plant), normal (1.6), neglected (3 to 4, more at the lip) [ASSUMED]. This covers the spread seen in the photos.
5. **[CHECKED 2026-12-25]** **Fresh canopy: 14 leaves (12 to 16, lip leaves included) at the v3 blade size, about 1,650 to 1,750 cm2 at LOD2.** v3 draws 15 to 20 (about 2,110 cm2), the 19:13 version 14 to 19 (about 1,900 cm2). The latter is acceptable; 15 to 20 is the dense variant. Earlier text: 16 to 18 leaves with leaf scale x .92 gives about 1,950 cm2 [SIM]. Winter variant: 12 to 14 leaves, scale x .84, about 1,240 cm2. At 18:37 it was 19 to 20 leaves and about 2,700 cm2, more than any measured Seolhyang figure found (highest: 1,764 cm2).
6. **[CHECKED 2026-12-25]** The limit of 1,900 cm2 does not hold for v3. Same ray casting, two beds each, v3 poses: 18 leaves 31 % hidden (less than 10 % visible), mean visible .33, 74 % with 2 or more fresh leaves over them;
   14 leaves 29 %, .37, 64 %. Version of 19:13: 17 leaves 28 %, .34, 70 %; 14 leaves 27 %, .39, 63 %. Sampling error of the hidden share is about .02 per bed. Do not go down to the winter variant (about 1,240 cm2), where only 13 % are hidden.
7. Place an old leaf directly under a fresh one: draw the azimuth from the table, then move it to the nearest fresh leaf +-0.25 rad (5 ranks younger, 2/5 phyllotaxy).
   This was not part of the calculation in section 5; it will hide a little more.
8. Colour: about 40 % S1-S2 (dull or mottled green with a 1 to 3 mm brown tooth rim, **[CHECKED 2026-12-25]** up to 10 mm on some leaves, `bed_detail/02`), 40 % S3-S4, 20 % S5-S6 over all classes [ASSUMED]. Brown everywhere is wrong.
9. Petiole: yellow-green at S1 to S5, tan to brown at S6. It starts at the lowest part of the crown, below all fresh petioles, with a brown sheath.
10. Remains: **[CHECKED 2026-12-25]** merged with the gap analysis: 0 to 5 stubs per plant, mean 2, 10 to 40 mm, and brown sheaths at the crown [ASSUMED] (was: 1 to 3 stubs on 20 to 40 % of the plants).
11. Test per bed: 25 to 45 % of the old leaves less than 10 % visible for the worker view, at least 60 % with 2 or more fresh leaves over them. `work["visible"]` counts only the own plant; neighbours hide more, so measure in the bed.
12. For the robot: store the crown attachment, a grip point 30 to 50 mm from the crown, and the names of the covering leaves (`covered_by` already exists). Fresh petioles must be able to bend, or parting cannot be trained.

## 9. Not found, weak points

- Measured share of hidden old leaves, radius and height of old leaves, old leaves per plant and visit: not found.
- How the leaves are parted (hand, number of leaves, side, time): not found in text. Best source: film one worker for 5 minutes and count.
- The marked photo is one picture with 8 pieces from one farm in Hokkaido. The Korean photos are visitor farms in March.
- Hand technique comes mostly from hobby and question pages in Japanese.
- Seolhyang leaf size, height and petiole [2] come from soil culture. No such table was found for Geumsil on elevated beds.
- The visible fractions depend on our plant model and on the ASSUMED placement ranges.
- Not opened (blocked, closed or missing): the nursery labour paper, a Dutch crop manual, an "old_leaf" dataset page.

## 10. Sources

1. Lee et al. 2019, Seolhyang, elevated bed, leaf removal. https://koreascience.kr/article/JAKO201912261947391.pdf
2. Kim et al. 2016, Seolhyang, soil, leaf number. https://koreascience.or.kr/article/JAKO201610235350148.pdf
3. (not used)
4. RDA guide Strawberry 2019. https://www.jbares.go.kr/board/view.jbares?boardId=BBS_0000045&menuCd=DOM_000000103001003003&paging=ok&startPage=1&dataSid=166812
5. RDA nongsaro field visit, Seolhyang (photos). https://www.nongsaro.go.kr/portal/ps/psz/psza/contentSub.ps?menuId=PS00077&cntntsNo=208162
6. DVIDS photos, public domain. https://www.dvidshub.net/image/8312668 , /8312666 , /9582172 , /8966446
7. Hokkaido Research Organization, report 322. https://www.hro.or.jp/upload/50718/322_03.pdf
8. NARO strawberry manual, p. 23. https://www.naro.go.jp/publicity_report/publication/files/Large-scale_facility_gardening_manual_Strawberry.pdf
9. ichigo-tech, leaf removal. https://ichigo-tech.co.jp/hakaki/
10. Tottori prefecture, labour table. https://www.pref.tottori.lg.jp/secure/434374/030.pdf
11. Blog with photo sequence, 2016. https://ameblo.jp/maroo-maro/entry-12163134726.html
12. Hyogo prefecture manual. https://hyogo-nourinsuisangc.jp/_99nouka/20161209I-3,4manual.pdf
13. Nagasaki prefecture, Yumenoka. https://www.pref.nagasaki.jp/e-nourin/nougi/theme/result/R2seika-jouhou/shidou/S-02-23.pdf (sister sheet for Koiminori: https://www.pref.nagasaki.jp/e-nourin/nougi/theme/result/R5seika-jouhou/fukyu/F-05-13.pdf)
14. Hobby and question pages (weak): https://detail.chiebukuro.yahoo.co.jp/qa/question_detail/q13137372743 , https://pokozu.com/strawberry-leaf-pruning-side-shoots , https://balcofarm.com/strawberry-1044/
15. Norway, tabletop, 'Favori', 2021. https://www.mdpi.com/2311-7524/7/8/215/htm
16. Wageningen UR / DLV. https://edepot.wur.nl/291491
17. Tsubota et al. 2022. https://www.jstage.jst.go.jp/article/jsamfe/84/4/84_229/_pdf
18. SARAL-Bot. https://arxiv.org/abs/2506.06798
19. Safe Leaf Manipulation. https://arxiv.org/abs/2409.17389
20. Washington State University, article. https://www.growingproduce.com/fruits/berries/strawberry-harvesting-robot-succeeds-at-hide-and-seek/
21. SROI. https://arxiv.org/abs/2501.16717
