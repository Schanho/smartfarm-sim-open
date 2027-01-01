# Cucumber: plant and high-wire greenhouse (2026-12-25)

Purpose: numbers and photographs for modelling the cucumber plant and the greenhouse around it. Photos are in `refs/cucumber/<group>/`
(45 photos, `SOURCES.csv`, 4 contact sheets `sheet_*.jpg`). The column `asset_use_allowed` says which photos may be used in an asset
(CC0, public domain, CC BY). All others are for looking only.

Status words: `[n]` = read in that source (list in section 9). **PHOTO** = seen in a photo, not measured. **EST** = estimated by me from a
photo. **DERIVED** = computed from sourced numbers. **ASSUMED** = no source, engineering guess.

Warnings
- Leaf, petiole and stem numbers come from European, Chinese and Korean trials with different cultivars. No full organ table was found for
  Baekdadagi (백다다기) or Chwicheong (취청) in lowering culture.
- sRGB values are camera values or converted colorimeter values. They are targets for the rendered picture, not albedo.
- No freely licensed photo of a Korean Baekdadagi or Gasi fruit on the plant was found. The fruit photos show other types.

## 1. Best photos to copy

| Photo | What to copy | Licence |
|---|---|---|
| `row_overview/kz_aisle_fruit`, `kz_aisle_leaves` (4K) | robot view from the aisle: rail, white floor, fruit under the leaves, drooping blades | CC BY 4.0 |
| `stem_base/kz_stems_slab_stakes` (4K) | bare stems with string, slab, block, black stakes, white crop pipe | CC BY 4.0 |
| `stem_base/kz_bundled_stems_dried_leaf` (4K) | bundle of old stems at the floor, dried leaf, litter, slab print | CC BY 4.0 |
| `old_leaf/kz_yellow_brown_margin`, `kz_old_leaf_fruit_rail` (4K) | old leaves next to ripe fruit | CC BY 4.0 |
| `leaf_top/kz_leaf_relief` (4K) | blistered leaf relief, petiole posture | CC BY 4.0 |
| `row_overview/wur_highwire_gutter` | hanging gutter, white slabs, wire hangers, red clips, zigzag stems, dense fruit | refs only |
| `leaf_top/leaf_top_ruler` + `leaf_bottom/leaf_bottom_ruler` | outline and colour of both sides, with a 10 cm ruler | refs only |

The `kz_*` files come from one open dataset of 500 phone photos (3840x2160 and 4608x3456) taken in commercial cucumber greenhouses in
Kazakhstan [1]. I looked at 62 of them. It is the closest free match to what a wrist camera sees and may be used for textures with credit.

## 2. Plant parameter table

### 2.1 Stem

| Parameter | Default | Range | Source |
|---|---|---|---|
| Diameter, bare lower stem | 10.5 mm | 8.8 to 13.6 | 8.8 to 11.6 [2], 10.1 to 13.6 [3], both at the base |
| Diameter, near the top (7th leaf) | 8 mm | 6.7 to 9.9 | [2] |
| Diameter from fresh weight | 9 to 11 mm | | DERIVED: 500 to 760 g per 7.8 m stem [4] |
| Internode length | 85 mm | 70 to 110 | 7 to 8 cm [5], 10 cm [4], 8.6 and 11 cm (DERIVED) Baekdadagi [6] |
| Shape | bends at every node (zigzag), lean about 3.5 deg | | [7], PHOTO |
| Leaf arrangement | 144 deg per node (2/5) | | [7] |
| Cross-section | 5 ridges, coarse hairs mostly on the ridges | | [8] |
| Hairs | 1.5 to 2.5 mm long, stiff, white, spacing about 0.2 stem diameters along the outline | | EST `stem_base/stem_hairs` |
| Old bare stem | pale green to straw, hair worn off, petiole stub or scar at each node | | PHOTO |
| Total stem length at the end of the crop | 8 m, 80 nodes | 7.3 to 8.3 m, 72 to 94 nodes | [2, 4] |

### 2.2 Leaf and petiole

Leaf order x is counted from the top (x = 1 is the youngest). Measured curves for one Chinese greenhouse cultivar [9], valid for x = 1 to 10:

- petiole length (cm) = -0.1433 x^2 + 2.9855 x - 0.277
- petiole diameter (mm) = -0.0713 x^2 + 1.4364 x + 0.944
- blade length (cm) = -0.1968 x^2 + 3.9223 x + 1.328
- blade width (cm) = -0.2377 x^2 + 4.7643 x + 0.762

| x | petiole length | petiole diameter | blade length | blade width |
|---|---|---|---|---|
| 1 | 2.6 cm | 2.3 mm | 5.1 cm | 5.3 cm |
| 3 | 7.4 | 4.6 | 11.3 | 12.9 |
| 5 | 11.1 | 6.3 | 16.0 | 18.6 |
| 8 | 14.4 | 7.9 | 20.1 | 23.7 |
| 10 | 15.2 | 8.2 | 20.9 | 24.6 |

Below leaf 10 keep the size of leaf 10 with random variation. The paper's curve falls again after leaf 10 because its lowest leaves were
small early leaves. In high-wire crops those are already removed, and leaves are full grown from about the 10th leaf down (34 leaves up to the wire, top 10 not yet full grown) [7].

| Parameter | Default | Range | Source |
|---|---|---|---|
| Full-grown blade length x width | 21 x 25 cm | 17 to 26 x 20 to 35 | 7th leaf [2], largest leaf [3], [9] |
| Leaf area, full grown | 390 cm2 | 330 to 550 | 330 [7], 386 [9], 500 to 550 DERIVED [4, 6] |
| Fresh weight, picked leaf with petiole | 27 g | 25 to 30 | [11] |
| Outline | 5 shallow lobes, middle lobe longest, base heart-shaped with a narrow, nearly closed sinus | | [8], PHOTO |
| Example leaf with ruler | width 22 cm, midrib 15.7 cm, tip to lowest lobe 23.4 cm | | EST `leaf_top_ruler` (camera slightly tilted) |
| Main veins | 5 from the petiole; side veins 55 to 73 deg from the midrib | | [8]; angle EST, same photos |
| Teeth | small, one every 5 to 8 mm, 2 to 3 mm deep, larger one at each lobe end | | EST |
| Relief on top | veins sunken, tissue between them domed (10 to 20 mm cells, 1 to 3 mm high) | | sunken [8]; size EST `kz_leaf_relief` |
| Relief below | veins strongly raised, hairs along the veins | | [8], PHOTO |
| Colour top | sRGB about (70, 135, 105), darker in shade; old healthy leaf dark grey-green | | PHOTO, ruler photo in shade |
| Colour below | sRGB about (142, 196, 165), clearly lighter and matt | | PHOTO, same light |
| Backlit | bright yellow-green, all veins down to the finest net visible as pale lines | | PHOTO `leaf_backlit_veins` |
| Petiole length, full grown | 16 cm | 15 to 18.4 | [2, 9] |
| Petiole diameter, full grown | 8 mm | 6.5 to 9 | [9]; 6.7 to 7.3 DERIVED from petiole weight |
| Petiole angle to the stem | 50 deg | 42 to 56 | [12]; 40 deg above horizontal [7] |
| Blade posture | hangs 20 deg below horizontal; old blades hang nearly vertical | | [7]; old blades PHOTO |
| Petiole look | channel on top, ridged, hairy, thicker base | | [8] |

### 2.3 Tendrils and flowers

| Parameter | Default | Range | Source |
|---|---|---|---|
| Tendrils | 1 per node, unbranched, beside the petiole base, points slightly up | | [5, 8] |
| Tendril length | 150 mm stretched | 80 to 250 | "to 80 mm" in a wild-grown plant [8]; greenhouse value ASSUMED |
| Tendril diameter | 1.5 mm at the base, 0.8 mm at the tip | | ASSUMED |
| Coil | flat spiral of 2 to 4 turns at the free tip; if attached, two opposite helices of 5 to 8 turns, 5 to 8 mm wide | | form PHOTO and [13]; numbers EST |
| Female flower | 5 yellow lobes, about 40 mm wide (16 to 19 in small wild plants), ovary below it already looks like a small spiny cucumber | | small value [8]; greenhouse value ASSUMED |
| Male flower | no ovary, thin hairy stalk, several per node. Leave out for modern all-female cultivars (ASSUMED) | | form [8] |
| Open flowers | 40 to 50 cm below the growing point | | [5] |
| Withered flower | stays on the fruit tip as a beige-orange dry tuft on young fruit, often still there at harvest | | PHOTO |

### 2.4 Fruit

| Type | Length | Diameter | Mass | Look | Source |
|---|---|---|---|---|---|
| Baekdadagi (백다다기) | 27 cm (23 to 30) | 41 to 43 mm | 216 to 285 g | green at the stem end, fading to pale green-white at the flower end | 28.2 cm / 41 mm / 215.7 g [14]; 26.2 cm / 43 mm / 285.5 g [15]; look [16] |
| Gasi (가시오이) | 28 to 33 cm | 37 mm | 206 g | dark green, spiny | [15], see note |
| Cheongjang / Chwicheong (청장, 취청) | 23 to 28 cm (harvest from 20) | 33 to 45 mm | 134 to 204 g | green over the whole length | size [3], look ASSUMED |
| Dutch long | 27 to 34 cm | 43 mm | 276 to 400 g | dark green, smooth, shallow ribs | [2, 4] |
| Dutch mid-size | 18 cm | 37 mm | 140 g | dark green, smooth | [2] |

Note on Gasi: the table in [15] gives the ordinary Gasi sample 33.3 cm, 13.1 +/- 16.94 cm circumference and 179 g. These do not fit together
(typing error in the source is likely), so diameter and mass above are from its organic Gasi sample (27.8 cm, 205.6 g).

| Parameter | Default | Range | Source |
|---|---|---|---|
| Mass from size | m (g) = 0.70 x pi/4 x D^2 x L (cm) | factor 0.55 to 0.76 | DERIVED from the rows above |
| Skin colour Baekdadagi (mean) | L 51.0, a -8.2, b 16.4 = sRGB (118, 125, 93) | | [15] |
| Skin colour Gasi | L 29.7, a -2.5, b 6.8 = sRGB (70, 71, 59) | | [15] |
| Curvature | arc / straight length 1.02 to 1.08 | < 1.15 still marketable | limit [6]; default ASSUMED |
| Neck | narrower first 10 to 15 % at the stem end, few spines | | PHOTO; number EST |
| Young fruit | dense warts, each with one spine, spines crowded because the fruit is not yet stretched | | PHOTO `flower/young_fruit_withered_flower` |
| Ripe Korean type | low warts about 10 to 15 mm apart, spine 1 to 2 mm, many broken off | | ASSUMED |
| Surface | thin wax bloom, dull in patches, glossy where rubbed, faint pale stripes from the flower end | | PHOTO, partly ASSUMED |
| Bloom to harvest | 12 days | 10.5 to 15 | [2, 4] |

### 2.5 Peduncle (fruit stalk)

| Parameter | Default | Range | Source |
|---|---|---|---|
| Length | 5 cm | 3 to 7 | 5.6 to 6.9 Dutch types in Korea [2]; lines with 0.5 to 3.5 and 4.5 to 7.5 [17]; Korean cultivars not found |
| Diameter | 5 mm, widening to 9 mm at the fruit | below 8 | below 8 mm was the limit used by a Japanese harvest hand [18]; default ASSUMED |
| Position | in the leaf axil, beside petiole and tendril | | PHOTO |

### 2.6 How many, and where

| Parameter | Default | Range | Source |
|---|---|---|---|
| Leaves on the plant | 18 | 15 to 25 | Baekdadagi 15 to 16 [6]; Dutch 20 to 25 [19] |
| New leaves per week | 7 | 6 to 8.5 | [2, 4, 7] |
| Fruit after thinning | 1 fruit per 2 axils | | [11] |
| Axils without fruit at the start | first 5 | 4 to 6 | first 5 thinned [4], first fruit in the 5th axil [7], none up to the 6th node [34] |
| Harvest-ready node below the growing point | 1.45 m | 1.1 to 2.0 | DERIVED: 45 cm to the flower + 12 days x 8.5 cm growth per day |
| Fruit stages on one stem | about 6 growing (flower to 80 %), 1 or 2 ready | | DERIVED from the rows above |
| Tip height | 0 to 0.6 m below the wire, rising between lowerings | | DERIVED: one week of growth |

## 3. Old and sick leaves (what the robot must recognise)

Seen in the `kz_*` photos, in order of ageing:

1. **Interveinal yellowing.** The tissue between the veins turns yellow-green, the main and side veins stay dark green with a green seam of 3 to
   6 mm. The pattern looks like a green fishbone. It starts at the lower (tip) end.
2. **Brown tip and margin.** Brown dead tissue in a wedge from the tip and one side, with a yellow border. The margin curls.
3. **Dry leaf.** The blade folds along the veins into a hanging bag, grey-brown to ochre, veins longest green. The petiole stays green and
   turgid for a while.
4. **Dead leaf.** Dark brown, shrivelled to a third of the size, hangs from a yellow or dry petiole, or lies on the floor or slab.

Also present: small holes and tears, pale scratches, dust.

| Disease | Look | Photo |
|---|---|---|
| Downy mildew | yellow spots with straight edges, bounded by veins, later brown | `old_leaf/downy_angular`, `downy_ccby` |
| Leaf spots | small round yellow to pale spots | `old_leaf/leaf_spot_a` |
| Powdery mildew | round white floury patches on top | no good free photo kept |

Suggested mix for a well-kept Korean row (ASSUMED): lowest 2 leaves stage 1 or 2 on 40 % of the plants, stage 3 or 4 on 10 %, disease spots on 5 %
of all leaves.

## 4. What workers remove

| Task | Rule | Source |
|---|---|---|
| Old leaves (적엽) | 3 to 4 leaves, twice a week (up to 3 rounds a week), from the bottom up to the fruit that is nearly ready [11]. Korean guide: keep about 3 leaves below the fruit | [11, 20] |
| Side shoots (측지) | all, while small, at the axil; leave the growing tip alone as a reserve in case the leader breaks | [34]; 2 to 3 times a week is ASSUMED |
| Fruit thinning | leave 1 fruit per 2 axils; remove bent, thin-ended and aborted fruit early | thinning [11]; deformed fruit ASSUMED |
| Tendrils | cut or pinched in the top so that they do not grab other plants | ASSUMED, common practice |
| Twisting the top round the string or clipping | twice a week | [11] |
| Lowering | once a week | [11] |
| Harvest | 3 times a week | [11] |

Cut and work points

- **Fruit:** cut the peduncle 5 to 10 mm above the fruit shoulder (ASSUMED). Hand pickers bend the stalk and press it with the thumb.
- **Old leaf:** cut the petiole close to the stem and leave no long stub. In one trial, cutting leaves gave 5 % dead stems and *not removing* leaves
  25 % [21]. Model a clean cut 5 to 10 mm from the stem (distance ASSUMED).
- **Side shoot:** at the axil, 3 to 10 cm long when removed (length ASSUMED).

## 5. Forces

| Quantity | Value | Source |
|---|---|---|
| Cutting a peduncle | 12 N | [18] |
| Gripping the fruit, 3 cm below its top | 6 N | [18] |
| Pulling the fruit off (pickling cucumber, about 1,675 fruits) | mean 9.7 to 20.3 N, single values 1 to 56.5 N; no effect of fruit size; most break with the stalk still attached | [22] |
| Pulling off a petiole or side shoot | **no source found** | ASSUMED 15 N (8 to 25) for the petiole, 5 N for a small side shoot |

An earlier simulation of our own (not published) used a break force of 9 to 13 N. That is the lower half of the measured pull range and
close to the cutting force. Its stem (18 mm) is too thick, its petiole (6 to 14 cm) too short and its peduncle (2 to 4 cm) at the short end.

## 6. Greenhouse parts table

### 6.1 Rows and heights

| Part | Default | Range | Source |
|---|---|---|---|
| Row pitch | 1.6 m | 1.4 to 1.8 | [7]; Korean soil rows 1.6 to 2.0 [5, 20] |
| V system | one gutter, plants led alternately to two wires; tops 0.90 m apart over the gutter, 0.70 m over the path (pitch 1.6 m) | | [7] |
| Crop wire height | 3.0 m (low house) or 3.65 m (high-wire) | 2.2 to 3.65 | 3 m [23], 3.5 m [11], 3.65 m with 3 wires per gutter [21], 2.2 m umbrella system [24] |
| Gutter height | top 0.60 m (low) or underside 1.0 m (high) | 0.5 to 1.35 | 0.60 [23], 1.0 [21], 1.35 tried and too high [21], 0.5 [24] |
| Top of the propagation block | 1.01 m | | [25] |
| Stem density | 2.5 per m2 | 1.6 (Baekdadagi, coir) to 3.6 | [6, 7, 9] |
| Plant distance in the slab | 20 cm (3 plants per 110 cm slab in [6]) | 20 to 40 cm | [6, 5] |
| Glasshouse | gutter 6.96 m, ridge 8.09 m, bay 4 x 5.6 m, posts every 5.6 m, roof 22 deg | | [26] |
| Korean house | film multi-span, picking lift up to 5 m | 2 m normal houses | [6, 27] |

Two consistent set-ups: **A (recommended for a floor robot)** gutter top 0.60 m, wire 3.0 m; ready fruit nodes at 0.9 to 1.5 m, fruit tips 0.3 m
lower. **B (Dutch high-wire)** gutter underside 1.0 m, wire 3.65 m; ready fruit nodes at 1.6 to 2.2 m. Fruit heights are DERIVED.

### 6.2 Gutter, slab, watering

| Part | Default | Range | Source |
|---|---|---|---|
| Gutter | white-coated folded steel, 24 cm wide, slight slope | | width [21]; colour PHOTO |
| Gutter hangers | bent galvanised wire or rod from the roof, about every 1.5 m | | PHOTO; spacing ASSUMED |
| Rockwool slab | 100 x 20 x 7.5 cm | 130 or 133 x 20 x 7.5; 15 cm wide | [28], [21, 24], [11] |
| Coir slab | 100 x 20 x 10 cm | 110 x 25 x 10, 100 x 20 x 8 | [2], [6], [29] |
| Slab film | white outside, green or blue print, folded and heat-sealed ends, wrinkles, algae at the cuts, open black holes where plants were | | PHOTO |
| Block | 10 x 10 x 6.5 cm, white film with small print, green algae and moss on top | | size [29]; look PHOTO |
| Drip stake | 1 or 2 per block, black (or blue), 15 to 20 cm, bent white 3 to 5 mm tube | | PHOTO; size EST |
| Drain | gutter lip and drain pipe with coloured plugs | | PHOTO |

### 6.3 Plant support

| Part | Default | Range | Source |
|---|---|---|---|
| Hook | bent 3 mm steel wire, 220 to 260 mm wide for cucumber | 180 to 260 | [30] |
| String | white or red twine, 14 m on the hook + 3.5 or 4 m free, about 1.5 mm thick | | [30]; thickness ASSUMED |
| Clip | plastic ring 14 mm inside, 8 mm high, one clip per 7 to 10 days of growth (every 60 to 80 cm) | 14 to 26 mm | [31]; distance DERIVED |
| Clip colour | red or black, sometimes white | | red PHOTO, black [31] |
| Stem support under the gutter | bracket every 1.35 m with two levels, 30 and 50 cm below the gutter | | [21] |
| Crop pipe | white 40 to 50 mm pipe along the row, about 40 cm above the slab, stems lean on it, rust spots | | PHOTO; size EST |
| Stored bare stem | runs along the row, then up. Stems in a bundle = stems per metre and side x stored length: 2 x 4 m = 8 stems per side | up to 12 | DERIVED |

### 6.4 Heating, floor, light, transport

| Part | Default | Range | Source |
|---|---|---|---|
| Pipe rail | 2 steel pipes, 51 mm, 550 mm between centres, one pair per path | 420 to 600 between centres | 51 mm [21, 24]; 550 mm [32] |
| Rail supports | flat steel cross-bar with foot, every 1.5 m, rail centre 10 cm above the floor | | PHOTO; numbers ASSUMED |
| Grow pipes | 2 per gutter, 31 to 35 mm, one about 40 cm below the plant tops, one 40 cm under the gutter | | [21, 24] |
| Floor | white woven cloth or film, wavy, yellow-brown stains, fallen leaves, water marks | | PHOTO |
| Main path | concrete, 3 m wide | | [26]; concrete PHOTO |
| Lamps | HPS above the crop, or LED on top plus LED bars between the plants | | [33]; LED height 4.25 m [19] |
| Screens | energy screen of aluminium strips under the roof, folded into a packet when open | | [6, 24, 27] |
| Fog nozzles | high-pressure fog line | | [24, 27] |
| Yellow sticky trap | yellow strip 10 to 25 cm wide with black insects, 1 per 5 to 10 m of row | | PHOTO; numbers EST |
| Harvest cart | rail or wheel cart, tube frame, 2 levels of crates, about 60 x 40 x 20 cm | | PHOTO; crate size ASSUMED |
| Lift trolley | rides on the 51 mm rail, platform up to 3 m | | type [32]; height ASSUMED |

Daylight in the aisle is bright at the end and dark under the leaves. Low sun gives yellow light on the floor and blue skylight on the leaf tops
(PHOTO `kz_aisle_*`).

## 7. Rules for the models

1. Leaves: at least 12 meshes in 4 age groups, blade 5 to 27 cm wide by leaf order, bent down over the midrib, no flat blade.
2. Old leaf set: 3 meshes for each of the 4 stages in section 3. Vein-aligned colour must follow the vein map of the same leaf.
3. Stem: bend 5 to 15 deg at each node (ASSUMED angle), 5 ridges, 2 mm hair cards on the top 1.5 m only.
4. Each axil can carry petiole, tendril, peduncle or flower, and side shoot, side by side. They must not grow through each other.
5. Fruit hangs straight down from the peduncle and often touches a petiole, leaf or the stem. Keep these contacts. They are the hard part of the task.
6. A baked fruit needs a colour gradient along its axis for Baekdadagi. Spines are geometry on hero fruit and a normal map elsewhere.
7. Work point sidecar: fruit mass from the formula in 2.4, peduncle force 12 N (SOURCED for cutting), petiole and side shoot force ASSUMED.

## 8. Not found

- Forces to detach or cut a petiole, tendril or side shoot.
- Measured peduncle thickness, and peduncle length of Korean cultivars.
- Tendril length and thickness in a greenhouse, hair length, wart distance: only estimates.
- Drawings of a Korean high-wire cucumber house (gutter and wire height, rail pitch). The heights here are Dutch and Canadian.
- Freely licensed photos of Baekdadagi or Gasi on the plant, of powdery mildew, of clips and hooks close up, and of a cucumber lift trolley.
- Refused or not readable by script: journal.fi, extension.psu.edu, journals.ashs.org, core.ac.uk. Openverse stopped at its daily limit.

## 9. Sources

1. Annotated cucumber leaf image dataset, Mendeley Data, DOI 10.17632/mb3vnhpk8z.1, CC BY 4.0; described in PMC13673411
2. European long and mid-size cucumber in Korea, KSBEC 31(2):125-132, 2022, DOI 10.12791/KSBEC.2022.31.2.125
3. Shading and summer cucumber in the greenhouse, KSBEC 32(3):226-233, 2023, DOI 10.12791/KSBEC.2023.32.3.226
4. Wageningen report WPR-1343, https://edepot.wur.nl/670275
5. Jeju cucumber growing guide (agricultural office PDF)
6. Gyeonggi-do Agricultural Research report 2025, horticulture 09 (Baekdadagi, coir), nongup.gg.go.kr
7. Wageningen report WPR-725 (row distance and light in high-wire cucumber), https://edepot.wur.nl/428673
8. Vascular Plants of Williamson County, *Cucumis sativus*, University of Texas
9. Leaf position effects in cucumber, Plants 15:3662, DOI 10.3390/plants15233662, PMC13861082, CC BY
10. (not used)
11. Wageningen report on labour and crop work, https://edepot.wur.nl/461294
12. Petiole angle in cucumber, Genes 13:2216, PMC9777852, CC BY
13. Gerbode et al. 2012, How the cucumber tendril coils and overwinds, Science 337:1087 (summary page read, not the paper)
14. Baekdadagi storage study, KOPAST 27(2), 2021, JAKO202129557734273
15. Cucumber quality and preference, Korean J Food Nutr 28(6):1071, 2015, JAKO201503264233294
16. itwiki.kr entry on Baekdadagi cucumber
17. Peduncle length genetics, PLoS ONE, PMC5148027, CC BY
18. Arima, Kondo, Nakamura, JARQ 30:233-238, 1996
19. Wageningen report WPR-1403, https://edepot.wur.nl/687363
20. Rural Development Administration (농촌진흥청) cucumber guide, no. 1999 and 2117
21. Janse and Elgersma 2000, PBG report 246, cucumber on hanging gutters, https://edepot.wur.nl/294608
22. Jakob and Geyer 2021, Int. Agrophysics 35:25-30
23. High-wire cucumber trial, Harrow, Canada, PMC7921946
24. Janse et al., report GTB-1183, https://edepot.wur.nl/233158
25. Wageningen report WPR-1196, https://edepot.wur.nl/588733
26. Wageningen report WPR-1113 (greenhouse description), https://edepot.wur.nl/566962
27. Seoul Shinmun, 2025-07-24, cucumber smart farm in Cheonan
28. PMC9573875 (rockwool and coir slabs)
29. PMC9459925 (coir slab and block), CC BY
30. Royal Brinkman, tomato and cucumber hooks (product pages)
31. ARaymond Easy Clip 14 (data sheet)
32. Royal Brinkman, pipe rail trolleys and spray robots (product "c.t.c. 55 cm, pipe 51 mm"; other parts for 42 to 60 cm)
33. PMC8539192 (HPS, LED and LED between the plants), CC BY
34. Johnny's Selected Seeds 2025, trellising and pruning cucumbers (lower-and-lean, lower-and-coil)
