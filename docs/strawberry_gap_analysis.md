# Strawberry greenhouse: our scene against real farms

> Background study, written before the present generator. Statements about "our plants", "the generator" and "[SIM]" refer to earlier versions (v1 to v3) and not to the plants in this package.

Gap analysis of 2026-12-25. New photos: `refs/strawberry/farm_reality/` (27 files, sources in `SOURCES.csv` there), short form `FR/` below.
Older photos: `refs/greenhouse_strawberry/` = `GS/`, `refs/strawberry/` = `ST/`. The renders that are compared here show older plants and are not in this package.

Tags: [SOURCED n] = source n in section 7, [PHOTO] = counted or measured in the named file, [MEASURED] = measured on our own plants or renders,
[DERIVED], [ASSUMED]. KR = Korea, JP = Japan, NL = Netherlands. "Seen" always means that I looked at the picture.

**Second pass, 2026-12-25:** sources 1 to 5, 7 and 8, the key photos and the main measurements were checked a second time; the hue figures, the light table and sources 6, 9, 10 and 12 were not. Every changed statement carries **[CHECKED 2026-12-25]**. "v3" = a later version of `strawberry_plant.py`, which already has many of the changes below.
Three pictures exist twice under two names and must not count as two pieces of evidence: `FR/kr_fresh_leaves_hang_over_lip` = `ST/fruit_load/kr_buan_seolhyang_from_below`; `FR/us_runners_over_film` = `ST/runner/runner_over_white_trough`; `GS/overview/09_jp_gamagori` = `ST/plant_habit/greenhouse_row_gamagori`.

**Two states of our plants.** The nine final pictures show the first version of the plants, called **v1** here. `sfgen/strawberry_plant.py` was changed afterwards
(`OLD_PLACE`, `old_leaf`, `occlusion`, fewer fruits), called **v2**. No picture of v2 existed when this was written, so v2 was only measured, not looked at.

## 1. Short answer

1. Old leaves were placed wrongly in v1: there, 16 of 16 old leaves lie outside the gutter lip, 15 of them almost completely and one with 70 % of its points [MEASURED]. Real ones also sit under and behind fresh leaves.
   v2 already puts 64 % of them elsewhere by design. Amount, stages and hiding still need work.
2. **New finding: no fresh leaf hangs over the lip in our scene, 0 of 717 leaflets [MEASURED, v2, 12 plants]. In Korean photos this is normal.** In our pictures
   "leaf in front of the white gutter" therefore always means "old leaf". A policy can learn this shortcut and will then fail, or pull off healthy leaves.
3. Old leaves are too brown. Real ones are mostly still green, with a yellow zone and a brown rim.
4. There are too many ripe fruits rather than too many fruits: 4.3 ripe per plant in v1, 3.8 in v2 [MEASURED; **[CHECKED 2026-12-25]** 3.3 over 180 plants]. The yield data allow about 0.5 to 1.2 [DERIVED].
   Cut pedicel ends, which real trusses in harvest have, are missing.
5. Our plants carry about twice the leaf area of Korean trial plants (**[CHECKED 2026-12-25]** of single-pot plants; the highest raised-bed value found is 1,764 cm2, so 1.5 times that), all blades lie flat, and the crown is clean.

## 2. What was measured in our scene

| Quantity | Ours | Real, Korean Seolhyang | Real source |
|---|---|---|---|
| Fresh leaves per plant | 19.9 (16 to 22), v1 and v2 | 9.7 end Nov, 12.1 Dec, 14.1 Jan, 15.5 Feb, 15.0 Mar, 18.3 Apr, without leaf removal (**[CHECKED 2026-12-25]** plants in single pots on a raised bed, planted 10 Oct; the paper advises 12 leaves in December and 14 from January to March); 11 to 12 with normal care | [SOURCED 5 table 3], [SOURCED 4] |
| Leaf area per plant | 2900 cm2 (2280 to 3300), v2. **[CHECKED 2026-12-25]** About 2,700 over 120 plants; v3 about 2,110, at 19:13 about 1,900 | 980 to 1550 cm2 without removal (single pots). **[CHECKED 2026-12-25]** Raised beds: 555 to 1,764 | [SOURCED 5 table 3]; https://koreascience.kr/article/JAKO202208774085900.pdf |
| Leaflet length x width | 78 x 70 mm (mean, bank x scale) | 69 x 56 mm in February, 107 to 115 x 84 to 90 mm in May | [SOURCED 3] |
| Width / length of a leaflet | 0.84 to 0.97 | 0.81 February, about 0.78 May | [DERIVED from 3] |
| Petiole length | 165 mm | 91 mm February, 209 to 229 mm May | [SOURCED 3] |
| Top of the canopy above the crown | 220 mm | 174 mm February, 388 to 393 mm May; other farms 150 to 345 mm | [SOURCED 3, 6, 7] |
| Fresh leaflets that hang below the lip | 0 of 717 | about 13 leaflets (count ± 3) on **[CHECKED 2026-12-25]** about 6 to 7 plants (the picture shows 1.15 to 1.3 m, not 5 plants), so about 0.7 leaf per plant | [PHOTO `GS/bed_detail/02`] |
| Leaflets steeper than 60 deg | 1.1 % (4 of 363) | many, by eye about a quarter to a third | [PHOTO `GS/bed_detail/02`], rough |
| Old and dead leaves per plant | 1.3 in v1, 2.3 in v2 (12 plants) | about 2.4 per plant and month fall due | [DERIVED], see 3.3 |
| Old leaves outside the lip | 16 of 16 in v1, 12 of 27 in v2 | a part of them | photos in 3.3 |
| Fruits and flowers per truss | 7.8 in v1, 6.4 in v2 | 7 / 5 / 3 advised by truss order; 20 to 25 per plant and season | [SOURCED 1], [SOURCED 4] |
| Ripe fruits per plant | 4.3 in v1, 3.8 in v2 (**[CHECKED 2026-12-25]** 3.3 over 180 plants) | 0.5 to 1.2 on average, more in a flush | [DERIVED], see 3.4 |
| Cut pedicel ends per truss | 0 | about 6 on one truss, 2 on another | [PHOTO `FR/kr_truss_six_cut_pedicels`, `ST/farm_video_013`, `_015`] |
| Spread of leaf hue in a picture (sd of leaf-sized patches) | 2.8 to 8.5 deg, median 5.5, five renders | 6.9 to 11.1 deg, median 9.8, nine Korean pictures | [MEASURED], method below |

Hue method: green pixels, patches of 30 px at 1200 px picture width, median colour per patch in CIELAB, standard deviation of the hue angle. Green fruit and stalks are inside
both sets, and cameras and light differ. Use it as a rough comparison only. The five renders are top, work, wrist, hero and photo. The nine real pictures are `GS/bed_detail/02`,
`FR/kr_truss_six_cut_pedicels`, `kr_working_distance_harvest`, `kr_aisle_two_tier_led_dirty_floor`, `kr_leaves_held_by_white_string`, `kr_fresh_leaves_hang_over_lip`,
`kr_shade_screen_closed_summer`, `ST/farm_target_picture` and `ST/farm_video_005`, chosen because leaves fill most of the picture.
`GS/bed_detail/01` was left out: its grey-blue leaves make the hue angle meaningless (sd 52 deg).

**Not a gap:** visible leaf undersides. Seen from the aisle slightly from above, 13 % of our visible fresh blade area is underside, 34 % at bed height, 80 % from below [MEASURED].
That fits `GS/bed_detail/02` by eye. Only the look from above differs (4 %, all blades like plates).

## 3. What real farms look like

### 3.1 Through the season (Korea, forcing culture)

| Time | Canopy | Leaf work | Fruit |
|---|---|---|---|
| Sep to mid Oct | small plants with gaps, film or coir well visible, crates of removed green leaves [PHOTO `FR/kr_after_planting_crate_of_removed_leaves`] | about 4 leaves kept [SOURCED 1] | none |
| Nov to Dec | 7 to 12 leaves, height 180 to 200 mm in one trial [SOURCED 4, 5, 6] | after heating starts only diseased leaves are taken until spring [SOURCED 1] | first truss from 12 Dec |
| Jan to Feb | 12 to 15 leaves, short: 91 mm petioles, height 174 mm [SOURCED 3, 5]; mature lower leaves dry up in low light, cold and a wet root zone [SOURCED 2] | old leaves only; farmers also clear drooping, shaded lower leaves for light, mildew and mites [SOURCED 3] | trusses 1 and 2 overlap |
| Mar | 11 to 15 leaves; in one hydroponic trial all plots were cleaned once, on 8 March [SOURCED 4] | strong removal of downward-pointing old leaves [SOURCED 3] | trusses 2 and 3 overlap |
| Apr to May | tall: height 388 to 393 mm, petioles 209 to 229 mm, leaflets 107 to 115 mm [SOURCED 3], but only 150 to 160 mm on another farm [SOURCED 6] | removal in April [SOURCED 5] | trusses 3 and 4, smaller fruit |

Canopy height differs between farms by more than a factor of two at the same time of year. That justifies a wide range in randomisation.

### 3.2 Leaves: posture and colour

- **Fresh leaves drape over the lip** and hang in front of the gutter or film, between the trusses: `FR/kr_fresh_leaves_hang_over_lip` (at least 10 leaflets on the nearest bed),
  `GS/bed_detail/02`, `GS/bed_detail/01`, `FR/kr_working_distance_harvest`, `FR/nl_aisle_low_flowers_in_canopy_strap`, `ST/farm_video_*`.
- Blades point in all directions. Many are folded along the midrib, cupped, or hang almost vertically (`GS/bed_detail/02`). From above, plants with 6 to 9 leaves show cupped blades and
  open gaps; with 12.7 leaves the ground is almost covered (`FR/kr_canopy_top_6_9_12_leaves`).
- One bed carries pale yellow-green, middle green and dull blue-green leaves side by side (`FR/kr_aisle_two_tier_led_dirty_floor`, `GS/bed_detail/01`). Leaves near the light are clipped to pale yellow in sun.
- Tooth edges are often reddish or brown on healthy leaves (`GS/bed_detail/01`, `/02`).
- Dust and whitish spray or water residue on old blades (`GS/bed_detail/01`), brown dust on the lip (`GS/bed_detail/04`, NL).
- Drops at the leaf teeth in the morning are only covered by a macro picture (`ST/leaf_top/guttation_teeth_macro`). No whole-row photo and no Korean number found. The same holds for wilting at noon.

### 3.3 Old leaves

- **Hidden places.** Brown leaf under fresh leaves (`FR/jp_truss_support_one_band_hidden_old_leaf`, JP). Dead leaf at the crown between petioles (`FR/jp_truss_support_two_bands`, JP). Red-brown dead leaves behind the
  strap, below the blades (`FR/nl_dead_leaves_behind_strap`, NL). A green old leaf with a brown tip and a dull wilted one, both behind a truss and fresh leaves (own video frames). Dark dead remains on the substrate (`GS/bed_detail/04`, NL).
- A Japanese grower names, besides yellow and brown leaves, "leaves that overlap inside the plant and get no light", and says dead leaves pile up at the plant base and cause grey mould [SOURCED 12].
- **Colour.** Removed leaves in a cart are almost all still green (`GS/aisle/03`, KR; the crate after planting too). Those can include healthy leaves taken for light. Before removal, old leaves are mostly green with a yellow zone and a 5 to 10 mm brown rim (`ST/old_leaf/position_before_after_removal`, JP).
- **How many.** From 29 November to 30 March undefoliated plants went from 9.7 to 15.0 leaves [SOURCED 5]. At one new leaf per 8 days about 15 leaves appear in 121 days, so about 10 leaves die off per plant, 2.4 per month [DERIVED].
  With monthly cleaning 0 to 2.4 stand on a plant; if a farm waits until March, clearly more. A count on real plants was **not found**.
- **After removal**: petiole stubs, red to brown stipules, dark dry sheaths, brown fan-shaped bases (`ST/crown/crown_dead_sheaths`, `FR/kr_crown_stubs_algae_perlite_ccby`, `FR/us_crown_black_dead_sheaths`).

### 3.4 Fruit

- Advice in Korea: thin to 7 flowers on the first truss, 5 on the second, 3 on later ones [SOURCED 1]; 20 to 25 fruits per plant and season in elevated beds [SOURCED 4]. Without thinning 20 / 18 / 10 / 7 [SOURCED 4] or 15 / 18 / 12 / 10 [SOURCED 5].
- One or two trusses are in harvest at the same time [SOURCED 4: truss 1 from 12 Dec to 21 Feb, truss 2 from 24 Jan to 19 Mar].
- **Ripe fruit is scarce.** 25 fruits per plant from 12 December to 8 May (147 days) are 0.17 per day. Picking every 3 to 7 days [ASSUMED] leaves 0.5 to 1.2 ripe per plant just before picking [DERIVED]. **[CHECKED 2026-12-25]** Source 4 states picking every 2 to 3 days, which gives 0.35 to 0.6. Seolhyang should be picked at 80 % colour [SOURCED 8], so dark overripe fruit is rare.
- `GS/bed_detail/01` (KR): the nearest trusses carry 1 to 3 red fruits and many small green ones. `FR/kr_fresh_leaves_hang_over_lip`: about 1 ripe to 3 unripe. Press photos are taken before picking, so real beds have less red on average.
- Trusses in harvest carry cut ends: about 6 cut ends and 4 to 5 fruits (`FR/kr_truss_six_cut_pedicels`). Clusters of 8 to 11 exist too (`FR/kr_harvest_before_sunrise_headlamp`).
- Flowers and small green fruit stand at lip height and inside the canopy, not only at the bottom of the truss (`GS/bed_detail/01`, `FR/nl_aisle_low_flowers_in_canopy_strap`). Dry petals and stamens stay on young fruit.

### 3.5 Bed, supports, floor

- Bed top: open coir (`GS/bed_detail/02`), perlite with green algae (`FR/kr_crown_stubs_algae_perlite_ccby`), white film with planting holes (`FR/kr_white_film_holes_red_runners`), black/silver, green or dark film. White perforated film is the set-up in [SOURCED 5]. Film changes the look of the crown zone completely.
- Leaves held back: light blue flat string in our own video, white string at Seosan (`FR/kr_leaves_held_by_white_string`): a bare zone of petioles shows under the string. Truss supports in Japan: one band on wire holders, two bands, or a net [SOURCED 10]; a strap in the Netherlands.
- Floor: green algae and dark dirt on white cloth (`FR/kr_aisle_two_tier_led_dirty_floor`), leaf remains and dirt (`FR/nl_glasshouse_floor_debris`), black cloth (`FR/kr_after_planting...`), reddish cloth (`FR/kr_rda_film_cover_summer`).
- Weak and small plants next to strong ones: `FR/kr_aisle_two_tier_led_dirty_floor`, `FR/kr_after_planting...`. The share of missing plants was **not found**.

### 3.6 Light

| Situation | Seen in | Note |
|---|---|---|
| Clear, low winter sun | `GS/aisle/03`, `FR/kr_truss_six_cut_pedicels` | stripes on the floor, clipped leaves. Noon sun at 36.2 deg N is 30 deg high on 21 Dec, 41 in mid Feb, 54 on 20 Mar, 68 at the end of April [DERIVED]. Our only sun is 47.9 deg, an early March noon |
| Diffuse | `GS/bed_detail/01` | no hard shadows |
| Shade screen closed | `FR/kr_shade_screen_closed_summer` | flat, warm, leaves paler |
| Before sunrise, head lamp | `FR/kr_harvest_before_sunrise_headlamp` | near light, black background |
| White and red LED bars | `FR/kr_aisle_two_tier_led_dirty_floor` (KR) | mixed with daylight |
| Pink LED | `FR/nl_far_red_light_trusses_over_strap` (NL) | green turns dark purple; red and green are hard to tell apart |

### 3.7 What a wrist camera at 20 to 50 cm sees

- **From the side at bed height**: fresh leaves over the lip in front, trusses crossing them, then a 50 to 100 mm band [ASSUMED] with a petiole forest, and darkness behind (`FR/nl_dead_leaves_behind_strap`, `GS/bed_detail/04`). Old petioles run flat and yellow-green over the lip, under the fresh ones.
- **From above**: blades only. Old leaves appear as small brown or yellow pieces in the gaps, rarely as a whole leaf.
- **Under parted leaves**: green to red petiole bases, red and brown stipules, dark sheaths, cut stubs, drip tube, crumbs, algae, dead leaf pieces flat on the substrate (`ST/crown/crown_dead_sheaths`, `FR/kr_crown_stubs_algae_perlite_ccby`, `FR/jp_crown_from_above_withered_petiole`). A held leaf shows its pale underside right in front of the camera (`ST/farm_video_*`).

I found no licensed photo series taken through a wrist camera into a canopy. This part is put together from hand-held photos.

## 4. Ranked differences

Effort: small = parameters or a few lines, medium = new geometry or textures with a rebuild, large = new system. Numbers in "Change" are proposals: the basis is given, the rest is [ASSUMED].

### Must-do

| # | Difference | Real | Ours | Change | Effort | Gain |
|---|---|---|---|---|---|---|
| 1 | **Fresh leaves never hang over the lip** | 3.2 | `work`, `hero`, `photo`: wall shows only brown leaves; 0 of 717 leaflets | `plant()`: 0.8 (**[CHECKED 2026-12-25]** 0.7) fresh leaves per plant (0 to 2) on the aisle side: `az` ±0.9, `elev` .95 to 1.25, `length` .13 to .18, `k` 6 to 12, `scale` .80 to 1.10. **Dry run on 24 single leaves per range, without other organs: 86 % (k 6 to 9) and 94 % (k 8 to 12) of the blade below the lip, lowest point 55 and 75 mm below the crown level (medians).** Must be drawn after the trusses so that some cover fruit and old leaves | small | very high: removes the shortcut "on the wall = old", gives natural occlusion |
| 2 | **Old leaves only in front** (v1) | 3.3 | `work`: 8 to 9 old leaves in one line on the wall | Keep `OLD_PLACE` of v2, shift to lip .28, middle .36, between .20, under .16. Mean 1.8 per plant, 3.5 to 4 before the spring cleaning. 30 % of old leaves in pairs with nearly the same `az` (±0.2). Check with `work["visible"]["aisle"]` in the full bed: about one third each below .3, .3 to .7, above .7. **[CHECKED 2026-12-25]** This split cannot be reached, because most leaves are either well hidden or open. Use instead: 40 to 60 % below .3, 25 to 45 % below .1 (v3 bed: 53 % and 31 %). Shares: take those of v3 (lip .24, under .18, middle .22, high .08, between .17, inner .11). v2 alone, one plant without neighbours, 27 old leaves, gives means of .47 (middle, n 6), .73 (between, n 7), .84 (under, n 2), .91 (lip, n 12), so "between" and "under" are still easy to see. **[CHECKED 2026-12-25]** True for a single plant only: in a bed with neighbours the v2 classes give .11 (between) and .17 (under) | small | very high: this is the task |
| 3 | **Old leaves too brown** | 3.3 | `work`, `hero`: all rust brown or dry. v2: about 44 % rust or dead [DERIVED from its shares] | `strawberry_bank.build`: old textures 4 to 8. Shares per leaf: 35 % dull green with 3 to 10 mm (**[CHECKED 2026-12-25]** 1 to 10 mm) brown rim or tip (severity .08 to .18, new style `rim`), 30 % yellow-green, 20 % yellow or red-brown, 15 % rust or dry. Leaflets of one leaf may differ by one stage. `OLD_PLACE.dead` .12 lip, .10 middle, .12 between, .35 under | medium | very high: hard cases are green old leaves |
| 4 | **Too much ripe fruit, no cut pedicels** | 3.4 | `photo`, `aisle`: closed red band; `work` right half: fruits touch | New stage `cut` in `truss()`: bare pedicel 10 to 35 mm with a pale flat end (**[CHECKED 2026-12-25]** wrong length: in `FR/kr_truss_six_cut_pedicels` the bare pedicels are about 35 to 70 mm, green, with a small cut or brown tip. Use a normal pedicel minus 5 to 20 mm). Truss in harvest: 2 to 4 cut, 1 to 2 ripe, 1 turning, 2 white, 2 to 3 green. Next truss: 1 white, 3 to 4 green, 2 flowers or buds. Per plant about 2 ripe, 1.2 turning, 7 unripe = 10 fruits, against 14.0 in v1 and 11.8 in v2 (-27 % and -13 %, "a little"). `deep` at most 5 % of ripe | small to medium | high: realistic target density, stubs as distractors |
| 5 | **Too many and too large leaves** | 2 | `top`, `aisle`: closed even roof | `plant()`: `n_leaves` 12 to 16 (mean 13.5) instead of 16 to 22, leaf `scale` .78 to 1.02. 12 / 14 leaves gave 1720 / 2050 cm2 at the present size [MEASURED], so about 1400 cm2 when the mean scale falls from 1.05 to .90 [DERIVED]. **[CHECKED 2026-12-25]** The scale of .78 to 1.02 comes from soil-grown plants. Keep the v3 blade size (.82 to 1.08) and take 14 leaves (12 to 16): 1,650 to 1,750 cm2, and 27 to 29 % of the old leaves stay hidden (less than 10 % visible). Bank: width .76 to .88 L for Seolhyang | small (bank: medium) | high: right contact load, real gaps |
| 6 | **All blades flat** | 3.2 | `top`: plates facing up | `leaf_organ`: 25 % of mature leaves with `tilt` +.5 to +1.1, blade roll sd .22 to .45 rad (`strawberry_organs.leaf`, line 45). `fold` .5 to 1.1 for 20 % of leaflets, lateral leaflets raised 10 to 40 deg. Target: 20 to 30 % of leaflets steeper than 60 deg | small | high: shape cues, grasp of petiole against blade |
| 7 | **Clean crown zone** | 3.3, 3.7 | `wrist`, `under`: even green fan, nothing on the substrate | `crown()`: 2 to 6 petiole stubs, 10 to 25 mm [length EST in the plant research], 2.5 to 3.5 mm thick, tan to dark end, pointing outwards; 3 to 6 dry brown sheaths. On the substrate per plant: 1 to 3 dead leaf pieces, crumbs, dry petals. Algae mask on 5 to 25 % of the surface in 1 of 3 beds. Own label `petiole_stub` | medium | high: the camera looks here when it parts leaves, stubs are false grasp targets |
| 8 | **All plants alike** | 3.2, 3.5 | `photo`, `wide`: same colour and height, no gaps | `scene.bed_plants`: scale .80 to 1.15 per plant instead of 1; 3 % empty places, 6 % weak plants (5 to 8 leaves, scale .6 to .8, 0 to 1 truss). Tint per plant (hue ±6 deg, value ±12 %) and per leaf (hue ±5 deg, older = duller) by a primvar. `NV` 12 to 24, `NH` 4 to 8. Target: hue sd 8 to 11 deg | medium | high: domain spread, less repetition |

### Nice-to-have

| # | Difference | Real | Ours | Change | Effort | Gain |
|---|---|---|---|---|---|---|
| 9 | **One light only** | 3.6 | all nine: clear sun 47.9 deg | `render_isaac.py` already has `--sun el,az,lux`, `--sun off`, `--hdri`, `--sky-lux`. Add presets of section 5; the training scene needs LED bars and a head lamp as lights | small, LED medium | high for perception; cheap, do it early |
| 10 | **One season size** | 3.1 | 220 mm everywhere | `plant(season=)`: winter petioles 80 to 120 mm, height 150 to 200 (**[CHECKED 2026-12-25]** soil values; raised beds in winter: petioles 128 to 208 mm, height 226 to 330 mm, so 220 mm is a good default); spring petioles 190 to 240, leaflets x 1.4 to 1.5, height 330 to 400 | small | medium to high: reach and collision space |
| 11 | **String does not hold leaves** | 3.5, `ST/farm_video_*` | `wrist`: twisted blue rope, leaves pass it freely | `greenhouse.bench`: flat ribbon 3 to 5 x 0.3 mm [ASSUMED], light blue or white. In `march()` a stop for petioles at the string plane, so that leaves bend over it; 1 to 2 leaves per metre really hooked. Variant with truss band | medium | medium: contact with string, visible undersides |
| 12 | **Flowers only at truss ends** | 3.4 | `top`: no flower | 25 % of young trusses short and upright (`length` .06 to .12, end 20 to 80 mm above the lip); dry petals on 30 % of green fruits | small | medium |
| 13 | **Leaves too clean** | 3.2 | `close`, `wrist` | Overlay on roughness and colour: dust 0 to .3, spray spots on 10 % of plants, mildew on 1 to 3 % of leaves, drops at the teeth in the morning variant | medium | medium |
| 14 | **Clean floor, one bed type** | 3.5 | `aisle`, `wide`: white floor, even litter | `greenhouse.floor`: algae and dirt masks strongest at the bed legs and drain; `litter()`: fresh green leaflets and red fruits (1 to 2 per 4 m), heaps after leaf work. Bed variants: white film with 60 to 80 mm holes, film skirt | medium | low to medium |
| 15 | **Small faults** | `GS/bed_detail/02` | `top`: pleats too strong; `close`: pedicels run through flowers and fruit | `pleat` .9 to 1.5 down to .5 to 1.0 for mature leaves; in `truss()` test pedicel curves against fruit bodies and redraw | small | low, but visible to an expert |

**Order of work:** 1, 2, 4, 5, 6 are parameters and can go into one rebuild together. Then 3 and 7, then 8 with 9. Items 1 and 2 belong together: fresh leaves on the wall hide the old ones there.

**Design decision:** fruit is reduced only a little. The yield data would allow 0.5 to 1.2 ripe per plant, far less than any render. The proposal keeps about 10 fruits per plant but moves the mix from ripe to unripe and cut. Variant F covers the denser case, variant C the sparse one.

## 5. Scene variants for domain randomisation

Counts are per plant, mean (range). "Old places" = lip / middle / between / under in %. Basis: section 3; shares, ripe counts, light levels and weights are [ASSUMED] unless a source is named above.

| Variant | Weight | Fresh leaves, leaflet scale, height | Fresh over the lip | Old leaves, places | Fruits, of these ripe; cut ends | Runners | Light outside |
|---|---|---|---|---|---|---|---|
| **A Winter, normal** (Dec to Feb) | 25 % | 13 (11 to 15), .78 to 1.0, 150 to 200 mm. **[CHECKED 2026-12-25]** Raised bed: 14 (12 to 16), .82 to 1.08, 200 to 260 mm | .8 (0 to 2) | 1.8 (0 to 4), 28/36/20/16 | 10 (7 to 13), 2; 2 | .1 | sun 28 to 41 deg, 45 to 65 klx direct |
| **B Before the spring cleaning** (end Feb to mid Mar) | 20 % | 15 (13 to 17), .8 to 1.05, 170 to 220 mm | 1.2 (0 to 3) | 3.8 (2 to 6), 22/38/20/20 | 10 (7 to 13), 1.8; 4 | .2 | sun 41 to 54 deg, 60 to 75 klx |
| **C Just cleaned** | 8 % | 9 (7 to 10), .8 to 1.0, 150 to 200 mm | .3 (0 to 1) | .3 (0 to 1), 10/40/20/30; 4 to 6 stubs; leaves on the floor | 7 (4 to 10), .7; 4 | 0 | as A or B |
| **D Spring, tall** (Apr to May) | 15 % | 14 (11 to 18), 1.35 to 1.5, 330 to 400 mm | 1.5 (0 to 3) | 2.0 (0 to 5), 30/35/20/15 | 8 (5 to 11) smaller, 1.5; 4 | .7 (0 to 2) | sun 54 to 68 deg, 75 to 85 klx, half of them with shade screen |
| **E Weak, uneven bed** | 8 % | 9 (5 to 14), .6 to 1.0; 8 % empty, 20 % weak plants | .5 | 2.5 (0 to 5), 25/30/20/25; mildew 3 %, dust .3, algae 25 % | 6 (0 to 10), 1; 2 | .2 | overcast or as A |
| **F Dense fruit, not thinned** | 8 % | as A | .8 | 1.5 (0 to 3), as A | 15 (12 to 18), 3; 2 | .1 | as A |
| **G Overcast or screen closed** | 10 % | as A or B | as A or B | as A or B | as A or B | as A or B | no direct sun, 5 to 25 klx diffuse |
| **H Early morning, lamps** | 6 % | as A, drops at the teeth | .8 | as A | as A | .1 | below 500 lx sky, with head lamp or white and red LED; 1 of 4 pink |

In every variant: 10 % of plants without any old leaf, and at least one plant per metre with an old leaf that is less than 30 % visible from the aisle, except in C. Scenes with nothing to do are needed so that the policy learns to stop.

## 6. Checks for the next build

All can be done on the CPU with `SP.plant(bank, fruits, seed, 2)`.

| Check | v2 now | Target, variant A |
|---|---|---|
| Fresh leaf area per plant (LOD2) | 2900 cm2 | 1200 to 1600. **[CHECKED 2026-12-25]** 1,500 to 1,900 |
| Fresh leaves with most of the blade below the lip, per plant | 0 | .5 to 1.2 |
| Leaflets steeper than 60 deg | 1.1 % | 20 to 30 % |
| Old leaves outside the lip | 12 of 27 | 25 to 35 % |
| Old leaves less than 30 % visible from the aisle, in the bed | not measured (own plant only). **[CHECKED 2026-12-25]** v3: 53 % | about one third. **[CHECKED 2026-12-25]** 40 to 60 % |
| Ripe fruits per plant | 3.8 | 1.5 to 2.2 |
| Cut pedicel ends per plant | 0 | 1.5 to 3 |
| Hue sd in `work` and `photo` | 5.5 and 2.8 deg (v1) | 8 to 11 deg |

## 7. Sources

1. RDA strawberry manual 2011, KR, numbers read from page images: https://www.nongsaro.go.kr/cms_contents/937/100188_MF_ATTACH_01.pdf
2. RDA page on lower leaves drying up, KR: https://www.rda.go.kr/middlePopOpenPopNongsaroDBView.do?no=2191
3. Kim et al. 2016, KSBEC 25(4):283, Seolhyang in soil, KR: https://koreascience.or.kr/article/JAKO201610235350148.pdf
4. Lee et al. 2014, KSBEC 23(3):205, Seolhyang, elevated hydroponic, KR: https://koreascience.kr/article/JAKO201435640763603.pdf
5. Lee et al. 2019, KSBEC 28(1):9, Seolhyang, elevated, KR, table 3 read as a picture: https://www.ksbec.org/articles/xml/8J21/
6. KIST 2024, Frontiers in Plant Science 15:1418383, CC BY, Seolhyang, raised bed, KR, values read from a chart: https://www.frontiersin.org/articles/10.3389/fpls.2024.1418383/full
7. KSBEC 31(4) 2022, Seolhyang, KR: https://koreascience.kr/article/JAKO202232055725395.pdf
8. RDA page on harvest and colour, KR: https://www.rda.go.kr/middlePopOpenPopNongsaroDBView.do?no=2010
9. Nagasaki 2023, JP, Koiminori, elevated: 6.8 leaves on 31 Oct, 9.4 on 5 Dec, 10.5 on 27 Dec, advice to remove dead leaves only: https://www.pref.nagasaki.jp/e-nourin/nougi/theme/result/R5seika-jouhou/fukyu/F-05-13.pdf
10. Miyagi 2023, JP, truss supports: https://www.pref.miyagi.jp/documents/52206/r05sankou08.pdf
11. Photos: see `refs/strawberry/farm_reality/SOURCES.csv` and the `SOURCES.csv` files of the older folders.
12. Grower blog niwa-ichigo.com, JP, read as text; weak source.

## 8. Not found or not certain

- Count of old leaves per plant, or their positions, on real Korean beds. The placement shares are assumptions that follow single photos.
- Share of missing or weak plants, share of leaves with mildew or mites. **[CHECKED 2026-12-25]** The picking interval is in source 4: every 2 to 3 days.
- Row photos of morning drops or wilting at noon.
- Wrist-camera pictures into a real canopy. Own pictures with the farm's permission would settle most open numbers: 20 plants, side, top, and leaves parted.
- Source 3 is soil culture. Heights and leaf sizes of elevated beds vary (sources 6, 7), and the cultivar in our own video is not known.
- Counts in photos are by eye, and steepness was only estimated. The country of `FR/nl_or_uk_tunnel...` and `FR/nl_glasshouse_floor_debris` was not checked; the names are guesses.
