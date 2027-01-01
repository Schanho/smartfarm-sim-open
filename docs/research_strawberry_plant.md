# Strawberry plant: morphology and look (2026-12-25)

Purpose: numbers and photographs for modelling the plant organs, with most weight on old leaves and runners. Photos are in
`refs/strawberry/<group>/` (40 photos, `SOURCES.csv`, one `_contact_<group>.jpg` per group). The `use` column in `SOURCES.csv` says which
few photos have a licence that allows use in an asset. All others are for looking only.

This adds to our literature notes (not included, called LIT below), which already has the Seolhyang
sizes, fruit weights, stiffness and detachment numbers. Those were not searched again.

Status words: `[n]` = read in that source (list in section 11). **PHOTO** = seen or colour-sampled in a photo. **EST** = size estimated from a photo with a
flower or fruit as scale. **ASSUMED** = no source, engineering guess.

Two warnings about the numbers:
- Leaflet, petiole, stipule, calyx and achene statistics come mostly from US plant patents [1, 2] (foreign cultivars). No such table was found for Seolhyang or Geumsil.
- sRGB values are camera values from photos with unknown white balance. They are targets for the rendered picture, not albedo.

## 1. Build table

### 1.1 Leaf

| Parameter | Default | Range | Source |
|---|---|---|---|
| Leaflet length x width, winter (Feb) | 70 x 58 mm | 60 to 80 x 50 to 65 | Seolhyang, LIT [23] |
| Leaflet length x width, spring (May) | 110 x 87 mm | 107 to 115 x 84 to 90 | Seolhyang, LIT [23] |
| Geumsil leaf length x width, day 175 to 210 | 130 x 110 mm | 120 to 141 x 99 to 118 | [3, 4]. Papers do not say leaf or leaflet. The photo with a scale bar gives largest leaflets of 11 to 13 cm (EST) |
| Leaflet length / width | 1.12 | 0.89 to 1.47 | [1]; Geumsil 1.20 to 1.30 [3] |
| Teeth, terminal leaflet | 21 (10 per side + 1 at the tip) | 17 to 26 | [1] mean 21.6; [2] 22 to 25 |
| Teeth, lateral leaflet | 19 (more on the outer side) | 17 to 28 | [2] 17 and 28 in two cultivars; default ASSUMED |
| Tooth shape | broad, rounded, small pale pointed tip | crenate to serrate | [1], PHOTO `leaf_top/leaflet_detached_flat`, `guttation_teeth_macro` |
| Tooth pitch / depth | 0.12 L / 0.045 L | depth 0.03 to 0.06 L | EST on one detached leaflet |
| Margin without teeth | lowest 25 to 30 % of each side | | EST, same leaflet |
| Tip / base of leaflet | rounded tip; wedge base (terminal), oblique base (lateral) | base obtuse in most US cultivars | [1, 2] |
| Secondary veins | 7 per side | 6 to 8 | own count in photos and farm video |
| Vein angle to midrib | 55 deg at the base, 30 deg near the tip | 25 to 60 | EST |
| Vein ends | each runs into a tooth, some fork near the margin | | PHOTO |
| Relief | veins sunken on top, raised below, tissue between them domed | "blistering" medium to strong | [1], PHOTO |
| Cross-section | folded up along the midrib (concave) | flat to concave | [1] |
| Gloss | medium when young, dull when old | | [1], [5] |
| Petiole length | 120 mm winter, 220 mm spring | 65 to 250 | LIT; Geumsil 211 to 252 [3, 4]; US 131 to 281 [1] |
| Petiole diameter | 3.6 mm (Geumsil 4.5) | 2.4 to 5.1 | [1]; Geumsil 4.3 to 5.0 [4] |
| Petiole hairs | medium density, straight out, 1.5 mm long | | density, direction [1]; length ASSUMED |
| Petiolule, terminal / lateral | 9 mm / 5 mm, diameter 1.9 mm | 5 to 23 / 4 to 8 | [1] / [2] |

Leaflet outline measured on one detached leaflet (`leaf_top/leaflet_detached_flat.jpg`, L/W 1.03). Distance from the tip as a fraction of the
length, and width as a fraction of the maximum width:

| from tip | 0.02 | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 | 0.97 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| width | 0.12 | 0.46 | 0.66 | 0.84 | 0.94 | 0.99 | 0.98 | 0.96 | 0.87 | 0.64 | 0.35 | 0.12 |

### 1.2 Crown, stipules, whole plant

| Parameter | Default | Range | Source |
|---|---|---|---|
| Crown diameter | 19 mm | 15 to 24 | LIT; Geumsil 15.5 to 19.2 [3, 4]; transplants 10.5 mm [3] |
| Crown shoots | 1 to 3 side by side | | PHOTO `crown/crown_two_shoots_side`; number ASSUMED |
| Stipule length x base width | 34 x 12 mm | 25 to 45 x 7 to 29 | [1, 2] |
| Stipule colour | pale green base, bright pink to red tips; old ones brown and papery | anthocyanin absent to strong | [1], PHOTO `crown/` |
| Leaves per plant | 9 (Seolhyang), 18 to 21 (Geumsil, late season) | 6 to 23 | LIT; [3, 4] |
| Plant height from the crown | 200 mm winter, 400 mm Geumsil late season | Geumsil 367 to 441 | winter EST; [3, 4] |
| Small basal leaves | 1 to 3, leaflets 40 to 45 mm, smoother, petiole 80 to 120 mm | | EST, `plant_habit/kuemsil_whole_plants_10cm_scale` |
| New leaf interval | 8 days | 7 to 10 | [6] |

Leaf angle by age, measured on Tochiotome in November, n = 10 [7]. Angle is from the substrate surface, 90 deg = upright. Leaf 1 is the youngest.

| Leaf | 1 | 2 | 3 | 4 | 5 | 6 | 7 and older |
|---|---|---|---|---|---|---|---|
| Angle (deg) | 82 ± 3 | 80 ± 5 | 75 ± 8 | 66 ± 11 | 64 ± 9 | 49 ± 10 | 10 to 40, ASSUMED |
| Petiole (mm) | 67 | 112 | 137 | 126 | 123 | 108 | 100 to 120, ASSUMED |
| Leaf area (cm2) | 37 | 112 | 149 | 150 | 137 | 140 | |

On a raised bed the old leaves on the aisle side do not stop at the substrate. The petiole bends over the lip and the blade hangs almost
vertically against the gutter wall, tip 140 to 160 mm below the lip (EST, `old_leaf/position_before_after_removal`).

### 1.3 Truss, flower, fruit

| Parameter | Default | Range | Source |
|---|---|---|---|
| Axis at the base | 4.9 mm | 3.2 to 7 (one patent says 12, doubtful) | [1] |
| Truss length | 225 mm | 144 to 531 | [1] |
| Pedicel | diameter 2 to 3 mm | | [2] |
| Berries per truss | 5 (median of patents) | 3 to 10 | [1], LIT |
| Fruit size by rank | primary 100 %, secondary 80 %, tertiary 60 % | ovules 350 / 260 / 180 | [8]; 60 % ASSUMED from the ovule ratio |
| Hang depth of fruit | centres 45 to 130 mm below the lip | lowest fruitlet 135 mm | EST from two photos (flower 28 to 30 mm or fruit 33 mm as scale) |
| Flower diameter | 28 mm | 17 to 35 | [1, 2] |
| Petals | 5 or 6, 11 x 11 mm, nearly round, overlapping or just touching | 5 to 7, 9 to 17 mm | [1]; king flower often 6 [6] |
| Stamens / pistils | 25 / 100 to 400 | 20 to 35 | extension page [9] |
| Calyx parts in total | 12 = 6 sepals + 6 epicalyx | 10 to 16 | [1] median 11.6 |
| Sepal length x width | 12 x 5.4 mm | 8 to 29 x 3.4 to 12 | [1] |
| Calyx diameter at the flower | 35 mm | 25 to 65 | [1] |
| Calyx attitude on ripe fruit | outwards or curled up | outwards 9, up 5, down 4 cultivars | [1] |
| Sepal margin | entire, epicalyx sometimes toothed | the reference farm shows long, toothed, up-curled sepals: follow the video | [1], PHOTO |
| Achenes per fruit | 275 | 76 to 622 | [1] median 274, n = 15 |
| Achene position | level with the skin | 12 level, 5 below, out of 17 | [1] |
| Achene size | 1.4 x 0.9 mm | | ASSUMED |
| Achene layout | spiral, golden angle 137.5 deg, about 14/15 visible rows | | search result only, page not opened |
| Achene colour | red to brown on the sun side, yellow-green in the shade | | [1] |

Branching (measured on *F. vesca* [10], used as the rule for the garden strawberry):
1. The main axis ends in the primary flower. Below it are 2 side branches (72 %) or 3 (27 %).
2. The first side branch comes from a leaf-like 3-lobed bract. It is the strongest, takes over the main direction and pushes the primary flower
   aside. The gap between the first and second bract is long, between the second and third short.
3. Every side branch repeats the pattern: one terminal flower and a pair of opposite branches, up to order 5 or 6. At high orders one of the pair is
   missing.
4. Bracts shrink with order: three-lobed leaf, single lobe, small scale.

## 2. Old leaves

### 2.1 Stages

Colours are medians of patches in the photos (PHOTO). Leaves are often in two stages at once: one leaflet yellow, the other two still green.

| Stage | Look | sRGB | Photo in `old_leaf/` |
|---|---|---|---|
| S0 healthy | dark green, semi-gloss | 65,84,57 to 119,147,110 (reference video) | farm_video_* |
| S1 dark, dull | loses gloss, dark margin spots, some dust and specks | 42,77,15 / 61,100,33 / 84,125,54 | `s1_dark_dull` |
| S2 yellow between veins | mottled yellow-green, green along the veins | yellow 148,159,75; green 122,143,62 | `s2_yellow_between_veins` |
| S3 half yellow | yellow from one side or from the margin | 94,125,37 to 207,158,29 | (not stored) |
| S4a full yellow | yellow, brown rim, small brown specks, dead corner | 207,158,29 | `s4_full_yellow_brown_edge` |
| S4b red or orange | orange-tan or red patches | 197,161,83; red 216,107,86 | (not stored) |
| S4c red-brown | red-purple tissue between green veins | 104,83,37; dark 65,57,16 | `s4_red_brown_green_veins` |
| S4d tan | tan-brown, midrib still green | 157,142,96 | `s4_tan_green_midrib` |
| S5 rust brown | all rust brown, margin curls | 154,126,45 | `s5_rust_brown` |
| S6 dry | papery, crumpled, pale tan to mid brown | 178,152,87 / 142,101,49; reference video 103,80,56, dark 75,64,46 | `s6_dry_papery`, farm_video_* |

Rules seen in the photos:
- Brown starts at the tooth tips and margin and moves inwards. Veins and midrib stay green the longest.
- The old leaf before removal shows green in the middle, yellow-green near the margin and a 5 to 10 mm brown rim at the tip (EST). It folds along the midrib so the pale underside is visible.
- Dry leaves lose 30 to 50 % of their projected area by curling (ASSUMED). Edges curl to the underside or up, both occur.
- The petiole stays yellow-green long after the blade is brown (`petiole_gripped_and_pulled`); tan to brown only at S6 (ASSUMED).

### 2.2 Position, number and removal

- Position: the outermost and lowest leaves of the rosette. On the aisle side they hang over the lip, in front of the fruit [6, PHOTO].
- Which leaves: browned, yellowed, dry-edged and curled lower leaves are taken off early; spent trusses are always removed; no strong leaf removal in low light or cold [6].
- How many: with one new leaf every 7 to 10 days [6] and a constant leaf count, about 1 old leaf per plant falls due every 7 to 10 days, 3 to 4 per month (derived). In the
  photo pair about 3 old leaves are gone from two plants (count by eye). Removing 2 or more at once can hurt nursery plants (copy of an RDA text on a forum [11], weak source).
- How: grip the petiole, Ø 1 to 5 mm, firmly without crushing it, and pull the whole petiole out from the plant base. The same motion is used for runners [12].
- Why it comes off: the lowest part of the petiole is a fan-shaped membrane wrapped round the crown. It is pressed on rather than grown together and loosens with age.
  Bent outwards, the side edge cracks first, the crack runs across, then the fan tears off [7]. Damage starts at a moment of 4.3 N mm per mm2 of petiole section [7, LIT],
  about 36 N mm for 3.4 x 3.1 mm. No source states "peel sideways" in words: it is the inference from [7]. LIT came to the same result.
- What stays behind: if the petiole breaks or is cut, a 10 to 25 mm stub or a brown sheath stays on the crown (stub length EST). Growers remove these sheaths because grey mould and mites live there [6].
  Photo: `crown/crown_dead_sheaths`.

### 2.3 Disease and stress as light variation

| Problem | Look | Suggested share | Source |
|---|---|---|---|
| Powdery mildew | thin white powder patches, leaflet edges curl up | 1 to 3 % of leaves | [13], PHOTO `disease_powdery_mildew`; share ASSUMED |
| Leaf spot | round spots 2 to 5 mm, purple rim, pale centre | 1 to 2 % | [13]; size and share ASSUMED |
| Angular leaf spot | small angular see-through or yellow flecks, red-brown margin | below 1 % | [13]; share ASSUMED |
| Tip burn | brown dry tips of new leaves and sepals, in low light and cold | 3 to 5 % of plants | [14]; share ASSUMED |
| Dry margin patch | tan patch 10 to 25 mm with a sharp edge on a green leaf | 3 to 5 % of older leaves | PHOTO `brown_dry_patches_korea`; size, share ASSUMED |

## 3. Runners

| Parameter | Default | Range | Source |
|---|---|---|---|
| Diameter | 2.5 mm (hanging Seolhyang 1.9) | 1.7 to 4.9 | hanging Seolhyang about 1.9, Maehyang 1.7 [15]; 2.6 to 3.8 [16]; US median 3.5 at the bract [1] |
| Crown to first daughter | 450 mm | 380 to 495 | 409 to 494 [16]; internode about 380 Seolhyang, 480 Maehyang [15] |
| Total length after 30 days hanging | 660 mm | 600 to 660 | [15], read from a chart |
| Number per plant, propagation | 2.7 (30 days) to 6 to 8 | 3 to 10 | [15, 16, 17] |
| Number per plant, harvest season | 0.3 (0 to 2) | | ASSUMED. Source says only "little runnering while fruiting" [5] |
| Daughter plants per mother (30 days) | 3.7 | | Seolhyang hanging [15], chart |
| Daughter leaf | 63 x 44 mm | | [15], chart |
| Fresh weight | 7 g per runner system; 2.3 to 3.7 g for the first stolon piece | | [15], [16] |
| Hairs | sparse to medium, pointing forwards | | [1] |
| Structure | two long internodes per unit: node 1 has only a small sheath bract (sleeping bud), node 2 carries the daughter plant, then it repeats | | [18] |
| Bract at node 1 | 10 to 15 mm, clasping, green to red-brown | | ASSUMED from photos |
| Root pegs under a daughter | 3 to 8 pegs, 1 to 13 mm, white then brown tips | up to 13 mm | length [19], number ASSUMED, PHOTO `daughter_root_pegs_macro` |

Colour (PHOTO): fresh light green 131,147,97; yellow-green 179,201,84; pink-red 189,143,145; red-brown 132,97,73, dark 102,55,39. Both green and red occur on Korean plants.
Rule: green at the growing tip, redder towards the crown and on the lit side (ASSUMED direction, only the colours are sampled).

Emergence and hanging:
- It comes out of a leaf axil at the crown, between a petiole and its stipule, almost horizontally [18, PHOTO].
- On a bed it first grows outwards, passes over the lip and then hangs down in a smooth curve. The last 30 to 60 mm turn up again, with a folded young leaf at the tip (`runner/runner_over_white_trough`, `runner_hanging_bent_tip`; 30 to 60 mm EST).
- Old hanging runners are close to vertical, with daughters 380 to 480 mm apart and leaves turned up to the light (`seolhyang_maehyang_hanging`, `runner_curtain_cornell`).

Daughter stages for the asset library (split ASSUMED, sizes from the sources above): D0 = pointed bud 10 to 20 mm; D1 = one folded leaf, no pegs; D2 = 2 open leaves 60 to 100 mm long, pegs 1 to 5 mm (the size taken as a cutting [19]);
D3 = 3 to 4 leaves, pegs to 13 mm or short roots, next runner growing out.

Removal: taken off as soon as it is seen [6], gripped and pulled or cut at the crown [12]. For propagation the daughter is cut with about 2 cm of runner left on it [11, weak source].
Default cut target for the simulation: within 20 mm of the crown (ASSUMED).

## 4. Ripening colours (PHOTO)

| Stage | sRGB | Achenes and other signs |
|---|---|---|
| Fruitlet after petal fall | 122,129,55 | achenes touch each other, dried stamens round the base |
| Green | 114,125,18 (video 133,134,75 to 161,162,84) | green achenes, brown thread-like styles still attached |
| Green-white | 200,204,145 | swollen skin between the achenes |
| White | 201,196,161 | |
| White-pink | 198,175,128 | |
| Turning | tip 155,154,106; middle 183,136,96; red shoulder 187,75,61 | border is soft, 10 to 15 mm wide (EST) |
| 3/4 ripe | 195,19,25 | pale ring under the calyx |
| Ripe | 228,41,45 (video 245,44,40, highlight 255,85,83) | near the calyx 251,56,24 to 238,115,64 |

- Colour can start at the shoulder (`fruit_unripe/turning_from_shoulder`) or at the tip. For Seolhyang follow our reference video.
- Seolhyang by colorimeter (Hunter Lab, ripe): L 36.5 to 37.7, a 36.5 to 37.2, b 17.1 to 17.6 in December to February, which is about sRGB 176,72,57 [20]. This is closer to a base colour than the photo values.
- Hue angle: 70 % ripe 79 to 98 deg, 80 % 54 to 71, 90 % 46 to 61, 100 % 36 to 45 [20].

## 5. Other organ colours

| Organ | sRGB | Source |
|---|---|---|
| Leaf upper side, colorimeter | 68 to 75, 84 to 94, 54 to 60 | [2] values converted |
| Leaf underside, colorimeter | 108 to 114, 123 to 128, 80 to 84 | [2] converted |
| Leaf upper side in the farm video | 119,147,110 lit; 65,84,57 to 89,112,81 shaded | PHOTO |
| Leaf underside in the farm video | 124 to 128, 140 to 144, 96 to 101 | PHOTO |
| Young leaf, bract | 132,172,81 | PHOTO |
| Petiole | 111,130,56 to 122,135,61 | [2] converted |
| Main truss axis | 120,137,60 | PHOTO |
| Sepal upper / lower | 73 to 79, 92 to 103, 51 to 54 / 119,134,95; lit in the video 165,188,118 | [2] converted, PHOTO |
| Petal / stamen disc | 200,202,192 / 208,182,11 | [2] converted / PHOTO |
| Stipule, not red | 173,177,122 to 176,179,143 | [2] converted |

## 6. Modelling notes

- A 21-tooth outline with pale tooth tips and 7 vein pairs is needed for the 7 to 50 cm wrist camera. A smooth oval with a normal map will look wrong at the silhouette.
- Make petiole bases as separate wrapped sheaths round the crown, youngest inside. This gives the right crown look and a natural detachment point.
- Old leaves need their own meshes: S4 with rim curl, S6 fully crumpled. Recolouring a flat healthy leaf is not enough.
- Fruit hangs in front of the wall below the lip, old leaves hang in the same zone. This occlusion is the reason growers remove them.

## 7. Photo groups

| Group | Photos | Best one |
|---|---|---|
| plant_habit | 3 | `elevated_bed_trusses_over_lip_taiwan.jpg` |
| leaf_top | 3 | `leaflet_detached_flat.jpg` |
| leaf_bottom | 2 | `leaf_underside_hairs.jpg` (the second photo is a pointed, possibly wild leaf: use it for vein relief only) |
| old_leaf | 11 | `position_before_after_removal.jpg`, `s4_full_yellow_brown_edge.jpg` |
| runner | 6 | `seolhyang_maehyang_hanging.jpg`, `red_brown_runners_korea.jpg` |
| fruit_ripe | 4 | `skin_achenes_macro.jpg`, `calyx_from_above.jpg` |
| fruit_unripe | 4 | `fruitlet_green_white_styles.jpg`, `turning_from_shoulder.jpg` |
| truss | 2 | `truss_hanging_taiwan.jpg` |
| flower | 2 | `flower_front.jpg` |
| crown | 3 | `crown_red_stipules.jpg`, `crown_dead_sheaths.jpg` |

## 8. How the photos and colours were checked

Every stored photo was viewed. Colours are medians of hand-placed boxes. The automatic tooth detector gave false teeth at the leaflet base, so the count was corrected by eye. An automatic
achene-spacing measurement failed and is not used.

## 9. Not found

- Tooth count, sepal count, stipule size and leaf angles for Seolhyang or Geumsil.
- Number of runners per plant on Korean raised beds during harvest.
- Force for complete removal of an old leaf or a runner (only the moment where damage starts).
- Achene size, hair length, bract size.
- A grower's text that says "peel sideways".
- Flickr/Openverse photos: the anonymous search quota ran out, so this source was not searched fully.

## 10. Weak points

- Runner values from [15] were read from bar charts, error about 5 %. In [16] the cultivar was not checked.
- The branching rule is from the woodland strawberry.
- The old-leaf photos S1 to S5 are from soil beds with black mulch, not from a Korean raised bed.
- EST sizes assume a flower of 28 to 30 mm or a fruit of 33 mm. Error can be 20 %.

## 11. Sources

1. 17 US plant patents of one breeder (Driscoll's), between PP33738 and PP36911, e.g. https://patents.google.com/patent/USPP36911P2/en
2. Patents with colorimeter or extra leaf data: 'Florida127' PP25574, 'Redstart' PP30491, 'FL 20.80-4' PP36334, 'FL 20.34-183' PP36347, e.g. https://patents.google.com/patent/USPP36347P2/en
3. Jeong et al., PeerJ 21637, 'Kuemsil', drippers, table 2 (day 210). https://pmc.ncbi.nlm.nih.gov/articles/PMC13525745/
4. Frontiers in Plant Science 2025, 1685755, 'Kuemsil', nutrient strength, table 4 (day 175). https://pmc.ncbi.nlm.nih.gov/articles/PMC12740755/
5. Ohio State University, pruning basics. https://ohceac.osu.edu/CEBPI-Pruning-Basics
6. NARO strawberry manual (Japanese). https://www.naro.go.jp/publicity_report/publication/files/Large-scale_facility_gardening_manual_Strawberry.pdf
7. Tsubota et al. 2022, J. JSAM 84(4):229. https://www.jstage.jst.go.jp/article/jsamfe/84/4/84_229/_pdf
8. arXiv 2210.14522 (fruit rank, ovules, weight = 0.05 x achenes + 2 g). https://arxiv.org/abs/2210.14522
9. Manitoba Agriculture, strawberries (stamen and pistil counts). https://gov.mb.ca/agriculture/crops/crop-management/fruit-crops/strawberry-the-plant.html
10. Lembinen et al. 2023, Plant Cell, koad086. https://doi.org/10.1093/plcell/koad086
11. Forum copy of an RDA text (secondary). https://m.cafe.daum.net/azqqazqq/YFvC/3
12. Hokkaido Research Organization, report 322. https://www.hro.or.jp/upload/50718/322_03.pdf
13. Afzaal et al. 2021, Sensors 21:6565 (photos from South Korean greenhouses). https://www.mdpi.com/1424-8220/21/19/6565
14. RDA notice 2191 (Korean). https://www.rda.go.kr/middlePopOpenPopNongsaroDBView.do?no=2191
15. Protected Horticulture and Plant Factory 29(3):231, 2020 (Seolhyang, Maehyang). https://koreascience.kr/article/JAKO202022449681483.pdf
16. Park 2016, J. Environ. Sci. Int. 25(1):147. koreascience JAKO201606050645724
17. koreascience JAKO202031064817686 (Seolhyang mothers, 6.2 to 8.3 runners)
18. Guo et al., runner development review. https://par.nsf.gov, record 10211383
19. Utah State University / SARE, Strawberry Plug Plant Production. https://sare.org/wp-content/uploads/Strawberry-Plug-Plant-Production.pdf
20. Hong and Eum 2020. koreascience JAKO202006533664627
