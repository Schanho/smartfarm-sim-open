# Strawberry smart greenhouse: environment research (2026-12-25)

Purpose: numbers and photographs for modelling the greenhouse around the strawberry beds. Photos are in
`refs/greenhouse_strawberry/` (40 photos, 4 government drawings, `SOURCES.csv`, 3 contact sheets). All of them are **refs only**, none may
be used as a texture.

Status words: a source tag such as [S1] = read in that source. **PHOTO** = seen in a photograph, not measured.
**EST** = estimated by me from a photo with a body part as scale. **ASSUMED** = no source, engineering guess.

## 1. What to build (recommendation)

Our reference video decides whenever it disagrees with anything below. It shows only the gutter, the string, the substrate and the floor, so the
rest of the house is taken from other Korean farms. The closest public photos are from a Gimje smart farm (`bed_detail/02`, `aisle/03`,
`equipment/01`, `floor/01`): white rigid gutters, white posts, white floor cloth, white twin-wall side wall.

| Choice | Value | Why |
|---|---|---|
| House | plastic film multi-span, 3 spans of 8.0 m, eave 5.4 m, ridge 7.4 m | government type 10-automation-1 [S1] |
| Smaller variant | 7.0 m spans, eave 2.8 m, ridge 4.7 m, R6000 arch | 07-automation-1 [S1], common on older farms [S2] |
| Posts | 75 x 75 x 2.3 mm square, every 3.0 m along the row, painted white | size and spacing [S1], white = PHOTO |
| Beds | 6 per 8 m span, pitch 1.33 m | between 1.20 [S3] and 1.27 to 1.30 [S4, S10] |
| Bed height | top of the lip 1.05 m above the floor | sources 0.80 to 1.10 [S3], 0.95 to 1.20 for fruit to the outside [S2] |
| Gutter | white, 0.25 m wide outside, 0.17 m high face | width [S2]; height EST, see section 3 |
| Floor | white cloth, seams parallel to the beds, brown stains, crumbs | reference video, PHOTO |

With pitch 1.33 m and a 0.25 m gutter the clear aisle is 1.08 m between gutters and about 0.8 m between leaf canopies (ASSUMED canopy
overhang 0.12 to 0.15 m per side).

## 2. Structure

Government disaster-resistant standard drawings [S1], read from the drawings (`refs/greenhouse_strawberry/drawings/`):

| Item | 07-automation-1 (arch) | 08-automation-1 (Venlo-type plastic) | 10-automation-1 (wide arch) |
|---|---|---|---|
| Span x number | 7.0 m x 3 | 8.0 m x 3, two 4 m arches per span | 8.0 m x 3 |
| Length | 50 m | 96 m | 99 m |
| Eave / ridge | 2.8 / 4.7 m | 4.5 / 5.7 m | 5.4 / 7.4 m |
| Main post | 60x60x2.3 @3000 | 75x75x2.3 @4000 | 75x75x2.3 @3000 |
| Main rafter | d31.8x1.7 @3000, R6000 | d25.4x1.5 @600, R3000 | d59.9x3.2 @3000 |
| Secondary rafter | d31.8x1.5 @600 | none | d19.1x1.2 @1000 |
| Roof purlins | 9 x d25.4x1.5 | 3 per arch, d25.4x1.5 | 7 x d48.1x2.3 |
| Cross member | beam 60x60x2.1 at 2.2 m, 600 mm knee braces | truss: chords 50x30x2.3, web d22x1.5 | truss: chords 60x40x2.3, web d13 rod, depth 400 |
| Second layer | rafters d25.4x1.2 @1500, about 350 mm below | screens | screens, 600 mm space above the truss |
| Film | PE/EVA 0.10 outside, 0.06 inside | functional film 0.13 | film |
| Valley gutter | colour steel 0.5 or clear PC 1.0, slope 1/600 | colour steel 0.8 | (not read) |
| Downpipe | PVC d100 | PVC d100 | PVC d100 |
| End wall | d31.8 grid, 700 mm rows, sliding door 3000x2200, fan 600x600 in each gable | hanger door | girts at 1.0 / 3.0 / 4.4 / 5.4 m, mullions d19.1 @1000, hanger door 2600x2600 |
| Side vents | roll-up, 1200 high from 400 | 600 / 1200 vent / 600 / 1200 vent / 900 | two tiers, outer side arch 1.5 m outside the posts |

- There is no strawberry-specific multi-span standard, farms use the general types [S2]. Surveyed multi-spans: span 7 to 7.7 m, eave 2.5 to 5 m [S5].
- Single strawberry house: width 7.6 or 8.9 m, eave 1.7 m, ridge 3.7 or 3.9 m, 6 or 7 beds, length 97 m [S4]. Photo: `overview/03`.
- Glasshouse (Venlo): bay 3.2 to 4.8 m, posts every 4.0 or 4.5 m, gutter height 4 to 6 m, roof pitch 22 deg. These come from search summaries only,
  the pages were not opened. Korean glasshouses with strawberries: `overview/04` (Gimje), `overview/05` (Sangju, white lattice trusses).
- PO film 0.10 to 0.15 mm, light transmission 85 to 92 % [S4]. In photos it looks milky white to light cyan, never crystal clear. Shadows of the
  rafters stay visible through it, water drops and dust streaks run downwards along the rafters (PHOTO).
- Side wall: roll-up film with a horizontal pipe, black insect net behind it, crank or 24 V motor with a hanging cable loop (`roof/04`). In Gimje a
  ribbed or twin-wall white panel with horizontal ribs and a black pipe along it (`aisle/03`).
- Steel: galvanised in most plastic houses (sampled leg colour 144,146,133), painted white in the newer farms (post 231,226,221 in sun).

## 3. Bed system

### Gutter
Two families exist in Korea: a film or cloth trough hung between two pipes (dark green, blue, or white; `bed_detail/01`, `07`) and a rigid white
profile (`bed_detail/02`, `03`, `05`). **The reference farm has the rigid white profile.**

Outer face of the reference gutter, measured as image proportions on `farm_video_013.png` (left edge, top to bottom):

| Zone | Share of the visible height | At 0.17 m | Colour (sRGB median) |
|---|---|---|---|
| Rolled lip, convex, warm white | 26 % | 44 mm | 229,228,218 |
| Recessed step, darker | 15 % | 26 mm | 185,186,173 |
| Bright narrow ridge | 8 % | 14 mm | 210,211,206 |
| Upper flat face, cool grey-white | 32 % | 54 mm | 193,200,197 |
| Crease, then lower flat face, tilted slightly inward | 19 % | 32 mm | 185,194,198 |

The camera looks down on it, so the lower zones are foreshortened and the shares are not true lengths.
Height 0.17 m is EST: gloved hand width in `farm_video_001.png` gives about 0.14 to 0.17 m, the head of the person in `bed_detail/02` gives about 0.17 to
0.21 m (another farm). Products sold are in the same range: PVC gutter 13 x 17.5 x 19 cm with a 4.0 mm wall, end caps, lengths 3 / 5 / 5.8 m [S6];
Bato trough 16.3 cm high (search summary only). Width, height and lip of the reference gutter were not measured.

- Dirt on the face: small black specks of 0.5 to 2 mm in loose groups of 5 to 30, single ones elsewhere, thin grey drip marks, brown dust in the recess (reference video).
- Joints between profile lengths every 3 to 5.8 m [S6]. Slightly visible overlap, 1 to 2 mm step (ASSUMED).
- Inside: 4 to 6 slots in a drain board, cross ties with a hose clip in the middle (`bed_detail/08`, a product photo, not the reference farm).
- End: cap plate with a round spigot, or grey corrugated drain hose (`bed_detail/01`). Dutch: metal end cap over a separate narrow drain gutter (`aisle/06`).
- Slope along the row for drainage: about 0.3 to 0.5 % (ASSUMED).

### Support
- Standing bench: galvanised pipe 22 mm for legs and rails [S3], leg pairs every 1.5 m [S2]. Round black floor caps under each leg, about 60 to 80 mm (PHOTO, size EST).
  Types X, H, Y, U (`bed_detail/07`), the RDA manual recommends H [S4].
- Hanging: Y-shaped bent galvanised wire hangers above the canopy, with chain or turnbuckle up to the truss (`overview/04`, `aisle/05`). Spacing about 1.5 to 2 m (ASSUMED).
- Sizes in the literature: bench width 0.25 / 0.30 / 0.35 m, height 1.0 m, leg spacing 1.5 m [S2] (the abstract prints the width in "cm", clearly mm); Jeju farms 0.20 m wide, 0.90 m
  high, 4 beds per span [S7]; summer farms 1.1 and 1.3 m high, 30 to 50 m long [S8].

### Plants and substrate
- Two rows per bed, 15 cm [S7] to 20 cm [S4] in the row, about 10 plants per metre of bed (970 plants on a 97 m bed [S4]). Summer crop 30 to 40 cm [S3].
- Substrate: coir recommended, also peat, perlite, vermiculite, rice hull [S4]. In our reference video almost black-brown (about 11,10,10 in shade) with white perlite grains. Level 10 to 30 mm
  under the lip, uneven, algae-green patches near the drippers (ASSUMED).
- Mulch film, black below and white on top, is laid over the substrate on some farms [S3]. Our reference video shows bare substrate, so leave it out by default.
- Alternative: white coir slab bags 100 x 20 x 10 to 15 cm with printed brand (`bed_detail/06`). Do not copy the brand.

### Irrigation
- Two drip lines per bed [S3]. Black 16 mm hose or tape lying on the substrate, half covered by leaves. Button drippers: 2 l/h red, 4 l/h grey, 8 l/h green [S4].
- Spaghetti lines: white or black, about 3 x 5 mm (ASSUMED), loops hanging under the gutter in one Korean farm (`bed_detail/05`), over pots in `overview/10`.
- Bed head: black PVC riser 50 mm (ASSUMED), disc filter, solenoid valve with purple and black wires, two pressure gauges (`equipment/01`).

### Blue string
Seen only in our reference video. Light blue (median 138,186,214; range 102,151,171 to 169,214,239), slightly flat, with lengthwise fibres like PP twine. Width about 3 to 4 mm (EST). It runs
parallel to the bed about 0.08 to 0.13 m above the lip and a little outside it (EST) and presses the leaves back. **Holder, end fixing and spacing: no source found.** ASSUMED: thin wire or plastic hooks
on the gutter lip every 1.5 to 2 m, tied to a post at the ends, sag 5 to 15 mm. Dutch farms use metal wire loops at the bed ends (`aisle/06`).

## 4. Floor

- White non-woven or woven weed cloth. Shops list widths 0.5 to 3 m, one white product 2.7 m wide at 40 g/m2 (search summary only).
- Overlap seams parallel to the beds every 1.5 to 2.7 m, 100 mm overlap (ASSUMED), a crisp dark line with a thin bright rim (`floor/01`, `floor/02`).
- `farm_video_001.png` has such a line parallel to the bed about 0.5 m in front of the gutter (EST). Behind it lies the stained cloth, in front of it a smoother light grey-white sheet with soft waves and
  black specks. I cannot tell whether this is a second floor sheet or another object. Model it as a second sheet.
- Colours from our reference video: clean 236,237,232; faint stain 227,221,207 on about 6 % of the area; strong stain 213,198,153 on about 0.8 %.
  Stains are round yellow-brown drops of 5 to 20 mm in clusters, plus wide pale brown smears.
- Litter: soil crumbs, coir fibres, dry petals, dead leaflets, mostly under the lip line and along the legs. Little in the walking lane. Much more litter in `floor/03`.
- Also seen: black weed mat with printed lines, concrete centre corridor 2.5 m wide and 0.12 m thick [S1].

## 5. Equipment

| Item | Facts |
|---|---|
| Circulation fan | d250 to 350 mm, every 12 m, 2 rows 3 to 3.5 m apart, 0.6 to 1 m above the crop, about 15 per house [S4] |
| Roof exhaust | fan every 15 m or vent d600 every 6 m [S4] |
| Screens | upper shade and lower thermal, support wires @400 mm, drive shaft d34 [S1]; two horizontal curtains 0.3 m apart in the 07 type [S1] |
| Pipe rail heating | steel 40A, OD 48.6 x 2.3 mm [S9]; Japan: two rails 0.3 m apart; brackets on the floor (`aisle/04`) |
| Crown heating | white LDPE tube nominal 16 mm (ID 18, OD 22), two runs along the crowns [S8, S11] |
| Warm air | fan coil units with a double plastic film duct under the beds (`equipment/04`) [S11]. Duct diameter not found, ASSUMED 0.3 to 0.4 m |
| CO2 | no strawberry source with dimensions. ASSUMED clear perforated PE tube d50 under the gutter |
| LED | 1.7 m above, 3.5 m x 1.3 m grid, 90 to 140 umol m-2 s-1, 08:00 to 17:00 (`roof/06`) [S10] |
| Traps | yellow 150 x 250 mm, centre 0.30 m above the canopy, 5 m apart in a trial [S7]; in farms far denser, about 1 to 2 m (PHOTO), printed grid, hung on wire, twisted at random angles. Lit 253,242,99, shaded 198,192,85. Blue ones for thrips |
| Sensors | in the middle of the house, 10 to 25 m from the end [S4]; white louvred shield or fan-aspirated box at canopy height (form ASSUMED) |
| Bumblebee box | 20 m from the entrance or in the middle, on a 0.3 to 1.0 m stand, shaded by a board [S12]. White plastic crate with a yellow-taped lid (`equipment/06`), about 0.28 x 0.22 x 0.20 m (EST from hands) |
| Control cabinet | mounted at 1.0 to 1.8 m [S4], light grey-beige steel, rows of green and red lamps and switches; inside: `equipment/02` |
| Nutrient unit | blue PE tanks, foil-insulated round tank, black PVC pipes, mixing unit (`equipment/03`). Outside the crop area |
| Sprayer | overhead rail sprayer across the beds, one small photo (`roof/02`), dimensions not found |
| Harvest cart | rail cart with seat and yellow perforated crate (`aisle/05`); floor cart with four blue wheels (`aisle/03`) |
| Crates | green plastic tray with white foam liner, white EPS boxes (`equipment/05`); Japanese tray 535 x 255 x 80 mm [S13] |
| Row labels | orange laminated number card on the bed end (`overview/01`), yellow row tag (Dutch) |

## 6. Light

Measured values that I found:
- Korean elevated strawberry beds in November: daytime mean 50 to 320, mostly 200 to 300 umol m-2 s-1 [S14].
- Hand-held readings in shaded lower tiers: 2186 lx at 4110 K, 3640 lx at 4799 K, 4591 lx at 4658 K (37, 61, 81 umol) [S14], so 1 umol is about 57 to 59 lx. The daytime mean is then about 12 to 18 klx (my conversion).
- Loss from outside to inside 30 to 50 % [S15].

Seen in photos (display values, highlights are clipped, so the real ratios are higher):
- Sun to shade on the white floor: 1.3 (`aisle/03`), 1.5 (`equipment/01`), 2.1 (farm_target_picture).
- The roof is clipped white over 68 % of its area in `equipment/01`. Exposure is set for the plants, not for the sky.

| Setup | Key light | Floor | Settings (ASSUMED unless noted) |
|---|---|---|---|
| A. Bright diffuse (use this for our reference video look) | film as a large soft source | no sharp shadows, soft dark zone under the gutter | 12 to 18 klx at the canopy, 5500 to 6500 K, EV100 about 12.5 |
| B. Winter sun through film | sun 30 deg (Dec) to 43 deg (Feb) at noon, computed for 36 deg N | bands from rafters every 0.6 to 1.0 m and wide bands from posts and beds, soft edges | 25 to 40 klx in sun patches, sun 5000 to 5500 K, sun to shade 2 to 4, EV100 about 13 to 14 |
| C. Overcast or screens closed | even | almost none | 3 to 6 klx, 6500 to 7500 K, EV100 about 10 to 11 |

- The white floor lights the undersides of leaves and fruit. Without this bounce the fruit looks too dark and the image looks like CG.
- EV100 = log2(lux / 2.5), incident light. None of the farm photos has usable EXIF data, so no exposure was measured.

## 7. Parts list

Priority: must = visible in nearly every robot camera view; should = visible in aisle views; nice = background or variation.

| Part | Size | Spacing | Material | Colour (sRGB) | Priority | Source |
|---|---|---|---|---|---|---|
| Gutter profile | 0.25 wide, 0.17 high, wall 3 to 4 mm | bed pitch 1.33 m (1.0 to 1.33) | rigid PVC or coated steel, semi-gloss | 229,228,218 lip; 193,200,197 face | must | reference video, S2, S6; height EST |
| Gutter joints | 1 to 2 mm step | every 3 to 5.8 m | same | thin dark line | should | S6; step ASSUMED |
| End cap with spigot | profile size, spigot d32 | bed ends | PVC | white | should | `bed_detail/08`; d ASSUMED |
| Substrate | fills to 10 to 30 mm under the lip | | coir, peat, perlite | about 11,10,10 to 60,45,35, white grains | must | reference video, S4; level ASSUMED |
| Drip line | d16 | 2 per bed | PE | black | must | S3; d ASSUMED |
| Dripper buttons | d15 to 20 | 100 to 200 mm | plastic | red, grey or green | nice | S4 colours; size ASSUMED |
| Spaghetti lines | OD 5 | per plant pair | PE | white or black | nice | PHOTO; size ASSUMED |
| Crown tube | OD 22 | 2 per bed | LDPE | white | nice | S8, S11 |
| Blue string | 3 to 4 mm, flat | 1 per side, 0.08 to 0.13 above the lip | PP twine | 138,186,214 | must | reference video, EST |
| String hooks | 2 to 3 mm wire | 1.5 to 2 m | wire or plastic | grey or white | should | ASSUMED |
| Bench legs | d22 pipe, 1.0 m | pairs every 1.5 m | galvanised steel | 144,146,133 | must (standing type) | S2, S3 |
| Cross pieces and rails | d22 pipe | every leg pair | galvanised steel | same | must (standing type) | S3 |
| Leg floor caps | d60 to 80 | every leg | rubber or plastic | black | should | PHOTO, EST |
| Wire hangers | rod d5 to 6, Y shape | 1.5 to 2 m | galvanised | 170,172,170 | should (hanging type) | PHOTO; size ASSUMED |
| Drain hose or pipe | d25 to 50 | bed ends, along the bed | PVC, PE | grey or white | should | PHOTO; size ASSUMED |
| Floor cloth | 1.5 to 2.7 wide strips | seams parallel to the beds | PP non-woven or woven | 236,237,232 with stains | must | reference video; width from shop listings in search results, pages not opened |
| Floor litter | 1 to 40 mm | denser under the beds | soil, coir, petals, leaflets | brown, black | must | reference video, PHOTO |
| Main posts | 75x75x2.3 | 3.0 m x 8.0 m | steel | white 231,226,221 or galvanised | must | S1, PHOTO |
| Post base | 200 to 300 mm block | every post | concrete | grey | nice | ASSUMED |
| Truss | chords 60x40x2.3, web d13, depth 0.40 | every 3.0 m | steel | white or galvanised | must | S1 |
| Rafters | d59.9 main, d19.1 secondary | 3.0 m, 1.0 m | steel | galvanised | must | S1 |
| Purlins | d48.1x2.3 | 7 per span | steel | galvanised | should | S1 |
| Roof film | 0.10 to 0.15 mm | whole roof | PO film, 85 to 92 % transmission, diffuse | milky white to light cyan | must | S4 |
| Film cords | d3 to 4 | 1.2 m | PP or PE | white or black | nice | S1; d ASSUMED |
| Valley gutter | about 0.3 to 0.5 wide | every span | colour steel | white or grey | should | S1; width ASSUMED |
| Side wall | film with roll-up vents 1.2 high, or white twin-wall panel | full length | film, PC | white, bluish | should | S1, PHOTO |
| Insect net | behind the vents | | PE net | white or black | nice | PHOTO |
| End wall and door | door 2.6 x 2.6, mullions d19.1 @1.0 | one per house | steel and film | white, translucent | should | S1 |
| Shade screen | folded bundle 0.2 to 0.3 | at every truss | aluminium strip fabric | silver-white | should | S1; bundle ASSUMED |
| Thermal screen | folded or closed | 0.3 below the shade screen | non-woven or PE | white | should | S1 |
| Screen wires | d2.8 to 3.2 | 0.4 m | steel or polyester | clear or black | should | S1 |
| Circulation fan | d0.25 to 0.35 | 12 m, 2 rows | steel, plastic | white or silver | should | S4 |
| Pipe rail | OD 48.6x2.3, two rails 0.3 apart (Japan) to 0.5 (Dutch, ASSUMED) | every aisle | steel | white or grey, rust spots | should (glasshouse), nice (film house) | S9, PHOTO |
| Warm-air duct | d0.3 to 0.4 | under every second bed | PE film | clear or white, wrinkled | nice | S11; d ASSUMED |
| CO2 tube | d50 | under the bed | PE film | clear | nice | ASSUMED |
| Yellow traps | 0.15 x 0.25 | 1 to 5 m | plastic card, glue | 253,242,99 | must | S7, PHOTO |
| Blue traps | 0.15 x 0.25 | every 5th trap | plastic card, glue | 40,110,190 | nice | S4; share and colour ASSUMED |
| LED bars | 1.2 m x 0.08 | 3.5 x 1.3 m, 1.7 m high | aluminium | white | nice | S10; bar size ASSUMED |
| Sensor box | 0.15 x 0.15 x 0.25 | 1 per house or zone | plastic | white | nice | S4 position; size ASSUMED |
| Cables and black pipe | d10 to 50 | along trusses and side wall | PVC, PE | black, grey | should | PHOTO; size ASSUMED |
| Filter and valve group | about 0.6 x 0.6 x 0.9 | per zone, bed head | PVC | black, red label | nice | PHOTO, EST |
| Control cabinet | 0.8 x 0.3 x 1.2 | at the entrance, centre 1.0 to 1.8 m high | steel | 215,212,200 | nice | S4; size ASSUMED |
| Rail sprayer | across one span | one per span | aluminium, hoses | silver, black | nice | PHOTO |
| Harvest cart | 0.5 x 1.0 x 0.8 | one | steel | silver, blue wheels | nice | PHOTO; size ASSUMED |
| Crates | 0.54 x 0.26 x 0.08 | on the cart | PP | green with white foam, or yellow | nice | S13 size, PHOTO colour |
| Bumblebee box | 0.28 x 0.22 x 0.20 | one, stand 0.3 to 1.0 m | plastic, cardboard | white, yellow | nice | S12, EST |
| Row number card | 0.15 x 0.20 | every bed end | laminated paper | orange, white digits | nice | PHOTO, EST |

## 8. Common mistakes to avoid
1. Spotless plastic. Every white surface in our reference video has specks, drip marks or dust.
2. One clean cloth without seams. The seams are the strongest line on the floor.
3. A blue sky seen sharply through the roof. Film shows a bright, milky, partly clipped roof.
4. Traps all parallel and evenly spaced. They hang twisted, at different heights, some faded and dirty.
5. Perfectly straight string, hoses and gutters. Give the string sag, hoses waviness, gutters 2 to 5 mm of offset (ASSUMED amounts).

## 9. Not found or not verified
- Cross section of the reference gutter, holder of the blue string, spec of the reference floor cloth, type of the reference house.
- Diameters of the CO2 tube and warm-air duct, dimensions of the rail sprayer and of a bumblebee box.
- Venlo glasshouse dimensions from a primary source, a Korean glasshouse standard.
- Lux in direct sun inside a strawberry house, EXIF exposure data.
- Only refs with restricted licences show the closest farms (KOGL type 4 or press copyright).
- `farm_target_picture.png` looks synthetic to me (impression only), so dimensions should not be taken from it.

## 10. Sources
- S1 Korean government disaster-resistant greenhouse standard drawings, https://www.law.go.kr/LSW/flDownload.do?flSeq=17880777 (PDF pages 23 to 105)
- S2 Study on strawberry houses and elevated benches, abstract only, https://kiss.kstudy.com/Detail/Ar?key=3593852
- S3 Nongsaro (RDA) page on elevated beds for summer strawberries, https://www.nongsaro.go.kr/portal/ps/psb/psby/vodPlay.ps?menuId=PS65512&mvpNo=448
- S4 RDA NIHHS smart greenhouse manual, strawberry, 2024, https://www.daejeon.go.kr/far/community/DataView.do?ntatcSeq=1457529255&menuSeq=217
- S5 koreascience JAKO202006533661625 (survey of multi-spans)
- S6 GN Fortune product pages, https://gnhydroponics.com/product/white-strawberry-gutter-4mm/ and .../greenhouse-strawberry-gutter-25x32x28cm/
- S7 koreascience JAKO201919362371438 (Jeju farms, traps)
- S8 koreascience JAKO201435648479101 (summer strawberry, crown tubes)
- S9 koreascience JAKO201932365651656 (tube rail)
- S10 RDA press release on LED light, https://m.korea.kr/briefing/pressReleaseView.do?newsId=156787344
- S11 koreascience JAKO201932365651708 and JAKO202131452617655 (fan coil, duct, crown heating)
- S12 RDA press release on bumblebees, https://m.korea.kr/briefing/pressReleaseView.do?newsId=156548574
- S13 JARQ 48(3), Japanese harvesting robot and bench system
- S14 Gyeonggi-do ARS report 2018_R_028
- S15 Ohio State University Indoor Berry, https://u.osu.edu/indoorberry/
- Dutch 1.0 m gutter pitch: https://hortidaily.com/article/9829161/new-gutter-system-helps-mechanization-at-strawberry-grower/
