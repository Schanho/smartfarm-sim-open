# Materials, HDRIs and props (smartfarm_sim)

Date 2026-12-25. Everything here is CC0 (checked on polyhaven.com/license and docs.ambientcg.com/license); rows are in `assets_src/LICENSES.csv`.
Pictures: `docs/images/materials_library.jpg` (all library materials rendered from the USD),
`materials_derived_tiles.jpg` (repeat test), `materials_substrate_closeup.jpg`, `materials_pbr_albedo.jpg`, `materials_masks.jpg`, `materials_hdri.jpg`, `materials_props.jpg`.

The pictures listed above were rendered in Blender 5.2 Cycles. The scenes use these materials in Isaac Sim RTX.

**In the shared package** there are only the materials, HDRIs (`abandoned_greenhouse`, `kloofendal_48d_partly_cloudy_puresky`, `kloofendal_overcast_puresky`) and props that the scenes and generators use, not everything in the tables below. The other source materials, HDRIs and props can be downloaded from the addresses in `assets_src/LICENSES.csv`; textures that were derived in this project and are not used by a scene are left out, and so are the material library file and the scripts `tex_groundcloth.py`, `tex_gutter.py` and `build_material_library.py`.

## 1. How to use

- **Material library**: `assets_src/prepared/materials_library.usda`, prims `/Looks/<name>`, UsdPreviewSurface. Give the mesh a primvar `st` in METRES; the scale is inside the material. Reference it and bind.
- **Props**: use the wrappers `assets_src/prepared/props/<id>.usda` (default prim `/<id>`, `_3DCucumber001` for the cucumber). They reference the original geometry and replace the MaterialX graphs with UsdPreviewSurface and JPG/PNG maps. Metres, Z up.
- Normal maps are OpenGL (green up). Colour maps are sRGB, all others raw/linear.
- Rebuild: `.venv/bin/python sfgen/tex_groundcloth.py`, `tex_gutter.py`, `tex_substrate.py` (all take `--seed`, `--dirt` or `--perlite`), `sfgen/wrap_props.py`, `sfgen/build_material_library.py`.

## 2. Derived materials (`assets_src/prepared/materials/`)

Each has `_albedo`, `_normal` (8 bit, dithered), `_roughness`, `_height` (16 bit) PNG and a `.json` with size, seed and height range in mm. The substrate also has `_ao`; the gutter also has `_normal16`.

| name | size (m) | pixels | mm/px | seamless | content |
|---|---|---|---|---|---|
| ground_cloth_white/ground_cloth_white_v1 | 2.0 x 2.0 | 4096 x 4096 | 0.49 | U and V | plain weave of 2.44 mm tapes, hemmed overlap seam along U, beige smears along U, dried water marks, ochre drops 4-20 mm, crumbs, 3 faint sole prints |
| ground_cloth_white/ground_cloth_white_v2 | 2.0 x 2.0 | 4096 x 4096 | 0.49 | U and V | no seam, 45 % more dirt, 5 sole prints |
| ground_cloth_white/ground_cloth_white_detail | 0.25 x 0.25 | 2048 x 2048 | 0.12 | U and V | same cloth for cameras closer than about 0.4 m |
| gutter_white_plastic/gutter_white_trim_v1 | 1.0 x 0.5 | 4096 x 2048 | 0.24 | U only | V = developed height, image bottom = lower edge with algae, image top = yellowed lip; specks 0.3-2.8 mm, splash clusters, water runs |
| gutter_white_plastic/gutter_white_trim_v2 | 1.0 x 0.5 | 4096 x 2048 | 0.24 | U only | dirtier, other seed |
| gutter_white_plastic/gutter_white_tile | 1.0 x 0.5 | 4096 x 2048 | 0.24 | U and V | no algae and no yellowing: inside faces, end caps, other white plastic |
| substrate_coco_peat/substrate_coco_peat_v1 | 0.5 x 0.5 | 4096 x 4096 | 0.12 | U and V | crumbs, chips, fibres, 1.8 % of the area perlite; height range 14.9 mm |
| substrate_coco_peat/substrate_coco_peat_v2 | 0.5 x 0.5 | 4096 x 4096 | 0.12 | U and V | 4.0 % perlite, other seed; height range 16.2 mm |

Rules that matter:
1. Map 1:1 in metres. Do not stretch the gutter map to the profile height, the specks become flat. Run V from the lower edge upwards; for the lip faces shift V so that the lip top is at V = 0.5 m, and hide the jump in a fold.
2. U runs along the bed row for cloth and gutter.
3. The seam, the sole prints and the largest stain are visible when `v1` repeats. Lay 2 m wide strips, change v1 / v2 and shift U by a random amount per strip; put the seam where two strips meet. Offset U per gutter piece too.
4. Displace the substrate by `_height` on a real mesh (vertex spacing 1-2 mm near the camera); a flat plane looks like asphalt at a grazing angle.
5. Soil, leaf litter and post feet need real geometry on top; the maps only carry fine dirt.

Compared with the photographs (looked at side by side): dirt type, speck size and direction of the smears agree. The ochre drops are still a little weaker and the cloth a little greyer than in our reference video, where the cloth is over-exposed.
The gutter colour is neutral; the warm lip in the video comes partly from the light. Speck density was set from one video crop with a scale estimated from leaf size (about 3.4 px/mm), so it is ASSUMED.

## 3. Material library (`/Looks/...`)

| prim | tile (m) | made from |
|---|---|---|
| ground_cloth_white_detail | 0.25 x 0.25 | derived, section 2 |
| ground_cloth_white_v1 | 2 x 2 | derived, section 2 |
| ground_cloth_white_v2 | 2 x 2 | derived, section 2 |
| gutter_white_tile | 1 x 0.5 | derived, section 2 |
| gutter_white_trim_v1 | 1 x 0.5 | derived, section 2 |
| gutter_white_trim_v2 | 1 x 0.5 | derived, section 2 |
| substrate_coco_peat_v1 | 0.5 x 0.5 | derived, section 2 |
| substrate_coco_peat_v2 | 0.5 x 0.5 | derived, section 2 |
| galvanised_new | 0.4 x 0.4 | pbr/Metal037 (colour baked in prepared/materials/metal/) |
| galvanised_plain | 0.4 x 0.4 | pbr/Metal038 (colour baked in prepared/materials/metal/) |
| galvanised_matt | 0.4 x 0.4 | pbr/Metal039 (colour baked in prepared/materials/metal/) |
| galvanised_weathered | 0.6 x 0.6 | pbr/Metal014 (colour baked in prepared/materials/metal/) |
| zinc_water_marked | 0.6 x 0.6 | pbr/Metal061C (colour baked in prepared/materials/metal/) |
| aluminium_worn | 0.5 x 0.5 | pbr/Metal044B (colour baked in prepared/materials/metal/) |
| aluminium_patchy | 0.5 x 0.5 | pbr/Metal050C (colour baked in prepared/materials/metal/) |
| steel_brushed | 0.3 x 0.3 | pbr/Metal009 |
| painted_white_chipped | 1 x 1 | pbr/PaintedMetal012 |
| painted_white_rusty | 1 x 1 | pbr/PaintedMetal010 |
| plastic_white_clean | 0.3 x 0.3 | pbr/Plastic013A |
| plastic_white_scratched | 0.3 x 0.3 | pbr/Plastic013B |
| plastic_black_pipe | 0.3 x 0.3 | pbr/Plastic012A |
| plastic_black_worn | 0.3 x 0.3 | pbr/Plastic012B |
| plastic_black_glossy | 0.3 x 0.3 | pbr/Plastic006 |
| polystyrene | 0.3 x 0.3 | pbr/Styrofoam001 |
| polystyrene_beads | 0.3 x 0.3 | pbr/Styrofoam005 |
| cardboard | 0.5 x 0.5 | pbr/Cardboard002 |
| rubber | 0.3 x 0.3 | pbr/Rubber004 |
| woven_flat_tape | 0.1 x 0.1 | pbr/Fabric010 |
| gravel_white | 1 x 1 | pbr/Gravel023 |
| concrete_floor_worn_001 | 3 x 3 | pbr/concrete_floor_worn_001 |
| concrete_floor_02 | 2 x 2 | pbr/concrete_floor_02 |
| dirty_concrete | 3 x 3 | pbr/dirty_concrete |
| gravel_floor_02 | 2 x 2 | pbr/gravel_floor_02 |
| weathered_pvc_tank | 0.985 x 0.985 | pbr/weathered_pvc_tank |
| corrugated_iron | 1.12 x 1.12 | pbr/corrugated_iron |
| worn_corrugated_iron | 1.8 x 1.8 | pbr/worn_corrugated_iron |
| farm_soil | 2 x 2 | pbr/farm_soil |

## 4. Source materials (`assets_src/pbr/<id>/`)

2K unless noted. Tile size: "stated" comes from the site, "assumed" is my estimate from the picture. Mean colour is sRGB 0-255, measured. ambientCG 1K-JPG previews (`<id>.png`), `.mtlx` and `.usdc` files are kept next to the maps.

| id | tile (m) | mean colour | mean rough. | use |
|---|---|---|---|---|
| brown_mud_02 | 1.30 stated | 76 68 55 | 0.95 | wet mud: outside |
| brushed_concrete | 2.50 stated | 106 98 88 | 0.78 | concrete: work area |
| Cardboard002 | 0.5 assumed | 186 143 76 | 0.68 | cardboard, clean: harvest boxes |
| Cardboard003 | 0.5 assumed | 184 143 79 | 0.66 | cardboard, torn |
| Concrete034 | 1.10 stated | 184 184 184 | 0.52 | light smooth concrete: main path |
| concrete_floor_02 | 2.00 stated | 119 110 90 | 0.52 | old stained concrete |
| concrete_floor_worn_001 | 3.00 stated | 85 86 84 | 0.54 | worn smooth concrete: centre aisle |
| corrugated_iron | 1.12 stated | 169 178 174 | 0.7 | galvanised corrugated sheet, clean: walls, skirting |
| CorrugatedSteel003 | 1 assumed | 205 205 205 | 0.45 | corrugated sheet, stained white paint |
| CorrugatedSteel005 | 1 assumed | 153 154 157 | 0.41 | corrugated sheet, bare; its height map can serve corrugated plastic |
| dirty_concrete | 3.00 stated | 136 130 119 | 0.86 | concrete with stains and debris |
| Fabric010 | 0.1 assumed | 83 78 59 | 0.58 | flat-tape basket weave with opacity: shade cloth, woven sack, tape pattern for ground cover |
| Fabric060 | 0.3 assumed | 243 246 250 | 0.79 | very fine white weave: screens, work clothes |
| Fabric062 | 0.40 stated | 197 191 183 | 0.82 | white coarse weave (size 0.40 m stated by ambientCG) |
| Fabric081C | 0.3 assumed | 201 201 201 | 0.74 | coated white fabric: tarpaulin, side curtain |
| Fabric082A | 0.3 assumed | 181 183 184 | 0.85 | coated grey-white fabric, rough: tarpaulin |
| farm_soil | 2.00 stated | 87 63 39 | 0.98 | tilled farm soil: outside, soil beds |
| Fingerprints002 | 0.3 assumed | 37 38 36 | 0.16 | overlapping prints |
| Fingerprints004 | 0.2 assumed | 29 31 29 | - | one hand print, decal |
| Fingerprints008 | 0.75 stated | 13 13 13 | 0.28 | handling grease: grips, crates |
| Foil001 | 0.5 assumed | 127 127 127 | 0.1 | strongly wrinkled foil: normal map for PE film (set metallic 0) |
| Foil003 | 0.5 assumed | 127 127 127 | 0.2 | softly wrinkled foil: normal map for PE film, reflective mulch |
| Footsteps001 | 2.5 assumed | 234 234 234 | - | shoe outlines in soft ground (outline used in ground cloth) |
| Footsteps003 | 1 assumed | 155 155 155 | 0.35 | walking track, strip |
| Gravel022 | 1.50 stated | 127 122 111 | 0.46 | grey-brown gravel: outside paths |
| Gravel023 | 1.50 stated | 217 214 206 | 0.47 | white gravel; at about 0.25 m also a perlite bed |
| Gravel026 | 1.50 stated | 159 148 137 | 0.56 | mixed gravel |
| gravel_floor_02 | 2.00 stated | 170 166 155 | 0.47 | white-grey gravel: greenhouse floor strips |
| gravel_stones | 2.00 stated | 78 78 76 | 0.78 | dark crushed stone |
| Ground048 (4K) | 1.40 stated | 83 62 50 | 0.67 | dark brown soil scan, 4K (1.40 m stated by ambientCG): soil under the cloth edge, pots |
| Ground082L | 2 assumed | 129 91 58 | 0.56 | same at larger scale |
| Ground082S (4K) | 1 assumed | 128 91 58 | 0.56 | bark and chip soil, 4K: coarse coir chips |
| hessian_380 | 0.27 stated | 175 144 106 | 0.59 | jute cloth: sacks |
| LeafSet008 | 0.4 assumed | 48 36 21 | 0.51 | yellowing leaf cards with opacity: colour reference for old leaves |
| LeafSet011 | 0.4 assumed | 44 31 25 | 0.51 | dead brown leaf cards with opacity: litter, colour reference for old leaves |
| LeafSet015 | 0.30 stated | 131 64 60 | 0.5 | red-purple leaf cards with opacity: colour reference for red old leaves |
| Leaking001 | 1 assumed | 23 23 20 | 0.61 | grime hanging from an upper edge (used in gutter) |
| Leaking003 | 1 assumed | 38 38 30 | 0.51 | same, other pattern (used in gutter) |
| Leaking006 | 0.1 assumed | 131 118 83 | 0.24 | single sandy run, decal |
| Leaking007 | 1 assumed | 47 54 19 | 0.3 | green-brown dirt rising from a lower edge (used in gutter): post feet, walls |
| Leaking009 | 1 assumed | 57 63 32 | 0.28 | same, lower (used in gutter) |
| Leaking010C | 0.3 assumed | 101 87 55 | 0.41 | single brown run, decal: bolt holes |
| Leaking011C | 0.3 assumed | 98 99 55 | 0.42 | single green run, decal |
| Leaking012B | 1 assumed | 251 251 251 | 0.1 | water film runs, roughness and normal: film, glass |
| Leaking013C | 0.3 assumed | 242 242 242 | 0.13 | condensation drops, dense: film, glass |
| Leaking014C | 0.3 assumed | 247 247 247 | 0.09 | condensation drops starting to run |
| Leaking015C | 1 assumed | 253 253 253 | 0.13 | fine water runs (used in gutter) |
| Leaking016B | 1 assumed | 253 253 253 | 0.13 | meandering water runs |
| Leaking018C | 1 assumed | 251 251 251 | 0.11 | dense water runs |
| Metal009 | 0.3 assumed | 146 148 151 | 0.47 | brushed steel: tools, shafts |
| Metal014 | 0.6 assumed | 196 205 217 | 0.46 | galvanised steel, weathered, mottled: old posts |
| Metal037 | 0.4 assumed | 114 116 115 | 0.51 | galvanised steel, visible spangle: posts, gutter brackets (library: galvanised_new) |
| Metal038 | 0.4 assumed | 95 97 97 | 0.37 | galvanised steel, plain with a few scratches: thin tubes |
| Metal039 | 0.4 assumed | 124 127 126 | 0.64 | galvanised steel, matt: trusses, tubes |
| Metal044B | 0.5 assumed | 235 235 231 | 0.53 | aluminium, rough and stained: glazing bars, gutters |
| Metal049A | 0.5 assumed | 251 250 246 | 0.03 | polished metal, roughness 0.03: fittings only |
| Metal050C | 0.5 assumed | 244 246 245 | 0.24 | aluminium, worn: greenhouse glazing bars |
| Metal051A | 0.5 assumed | 246 248 247 | 0.18 | brushed aluminium with circular marks, clean: profiles, plates |
| Metal051B | 0.5 assumed | 247 248 247 | 0.24 | same, slightly dirty |
| Metal061C | 0.6 assumed | 167 175 178 | 0.28 | zinc with water marks: base plates, lower part of posts |
| PaintedMetal010 | 1 assumed | 213 210 204 | 0.34 | white painted steel with rust chips: heating rails, old frames |
| PaintedMetal012 | 1 assumed | 213 212 210 | 0.28 | white painted steel, chipped to metal: frames, cart rails |
| Paper006 | 0.3 assumed | 164 135 103 | 0.44 | brown paper: labels, bags |
| Plastic006 | 0.3 assumed | 6 7 9 | 0.25 | glossy black plastic with streaks: PE pipe, film |
| Plastic010 | 0.3 assumed | 163 166 171 | 0.36 | light grey plastic: electrical boxes, PVC pipe |
| Plastic011 | 0.3 assumed | 49 50 52 | 0.37 | dark grey plastic: drippers, fittings |
| Plastic012A | 0.3 assumed | 44 43 41 | 0.39 | black plastic, fine grain: irrigation pipe |
| Plastic012B | 0.3 assumed | 43 41 39 | 0.45 | black plastic, worn: irrigation pipe on the floor |
| Plastic013A | 0.3 assumed | 237 233 232 | 0.4 | clean white plastic: clips, trays, boxes |
| Plastic013B | 0.3 assumed | 235 231 230 | 0.45 | scratched white plastic: crates, boxes |
| Plastic018B | 0.3 assumed | 119 119 119 | 0.43 | dirty grey plastic: tint for pipe, covers |
| Rope001 | 0.03 assumed | 121 105 77 | 0.65 | twisted fibre rope; tint light blue for the leaf string |
| Rope002 | 0.03 assumed | 85 84 81 | 0.65 | steel wire rope: gutter hanging wires |
| Rubber001 | 0.75 stated | 26 27 29 | 0.59 | speckled rubber mat |
| Rubber004 | 0.75 stated | 41 43 49 | 0.59 | rubber: wheels, hose, feet |
| ScatteredLeaves006 | 2 assumed | 34 24 16 | 0.5 | dry leaves with opacity: outside |
| Scratches001 | 0.5 assumed | 23 23 23 | - | parallel fine scratches |
| Scratches002 | 0.5 assumed | 8 8 8 | - | curved deep scratches |
| Scratches003 | 0.5 assumed | 7 7 7 | - | random fine scratches (used in gutter) |
| Scratches004 | 0.5 assumed | 15 15 15 | - | parallel hairlines |
| Scratches005 | 0.5 assumed | 9 9 9 | - | hairlines with a few long ones (used in gutter) |
| Smear002 | 0.5 assumed | 18 18 18 | 0.2 | oily smear, roughness only |
| Smear004 | 0.5 assumed | 13 13 13 | 0.14 | wipe marks, roughness only: glass |
| StickSet001 | 0.4 assumed | 143 122 104 | 0.5 | small sticks with opacity: litter |
| Styrofoam001 | 0.3 assumed | 233 234 239 | 0.76 | polystyrene, smooth: EPS beds and boxes (also for EPS gutters) |
| Styrofoam003 | 0.3 assumed | 233 234 239 | 0.76 | polystyrene with dents |
| Styrofoam005 | 0.3 assumed | 182 183 186 | 0.61 | polystyrene with visible beads |
| SurfaceImperfections001 | 1 assumed | 40 40 40 | - | round water-drop dirt |
| SurfaceImperfections002 | 1 assumed | 91 91 91 | - | round water-drop dirt, dense |
| SurfaceImperfections003 | 1 assumed | 34 34 34 | - | vertical wipe streaks |
| SurfaceImperfections007 | 0.25 assumed | 7 7 7 | - | dried drop rings (used in gutter) |
| SurfaceImperfections008 | 2 assumed | 89 89 89 | - | large cloudy grime (used in ground cloth) |
| SurfaceImperfections009 | 0.5 assumed | 39 39 39 | - | dense splatter |
| SurfaceImperfections010 | 1 assumed | 61 61 61 | - | long runs: glass, film |
| SurfaceImperfections011 | 0.5 assumed | 55 55 55 | - | smeared drops: glass, film |
| SurfaceImperfections012 | 0.5 assumed | 30 30 30 | - | fine splatter: gutters, posts |
| SurfaceImperfections013 | 0.5 assumed | 28 29 28 | - | hair, dust, crumbs |
| SurfaceImperfections014 | 0.65 stated | 80 81 82 | 0.7 | grunge (used in ground cloth) |
| SurfaceImperfections015 | 0.65 stated | 83 83 85 | 0.69 | grunge (used in gutter) |
| SurfaceImperfections016 | 0.65 stated | 78 79 80 | 0.69 | grunge (used in ground cloth) |
| SurfaceImperfections017 | 0.40 stated | 38 35 25 | 0.38 | dust with run-off (used in gutter) |
| SurfaceImperfections018 | 0.40 stated | 41 36 23 | 0.39 | light dust with drops |
| SurfaceImperfections019 | 0.40 stated | 48 43 30 | 0.41 | dense dust: horizontal faces |
| Tape004 | 0.3 assumed | 151 133 123 | 0.19 | brown tape strips with opacity: boxes |
| weathered_pvc_tank | 0.99 stated | 200 191 178 | 0.9 | dirty cream PVC with seams: water tank, second reference for old white plastic |
| worn_corrugated_iron | 1.80 stated | 120 118 116 | 0.62 | old painted corrugated sheet: shed |
| WrinklesBrush001 | 0.5 assumed | - | - | wrinkle height stamp: film, cloth, bags |
| WrinklesBrush002 | 0.5 assumed | - | - | wrinkle height stamp |
| WrinklesBrush003 | 0.5 assumed | - | - | wrinkle height stamp |
| WrinklesBrush004 | 0.5 assumed | - | - | wrinkle height stamp |

## 5. HDRIs (`assets_src/hdri/<id>/<id>_4k.hdr`, 4096 x 2048)

Measured from the files. "Sun share" = part of the horizontal irradiance that comes from pixels above 200. With a sun, light the scene with the HDRI plus nothing else, or remove the sun and use a distant light at the same elevation. In all files with a sun, the sun is about 35 degrees right of the image centre.

| id | brightest value | sun share | elevation of the peak (deg) | use |
|---|---|---|---|---|
| abandoned_greenhouse | 10 | 0.00 | 55 | glass greenhouse interior, overcast: best reflection and fill map, distant background |
| aloe_farm_shade_house | 13772 | 0.09 | 40 | green net house with rows of plants: background (greenish light) |
| cloudy_netted_nursery | 13304 | 0.10 | 50 | nursery under net: background, side light |
| roof_garden | 12 | 0.00 | 34 | planted hall under a transparent roof: soft indoor daylight, green reflections |
| IndoorEnvironmentHDRI005 | 2 | 0.00 | - | hall with glass roof: reflections only, source is clipped at 2.0 |
| kloofendal_43d_clear_puresky | 114863 | 0.76 | 43 | clear sky with sun |
| qwantani_noon_puresky | 136998 | 0.91 | 50 | clear sky, hard sun |
| qwantani_morning_puresky | 147822 | 0.71 | 20 | clear low morning sun |
| kloofendal_48d_partly_cloudy_puresky | 74609 | 0.67 | 48 | sun between clouds: closest to farm_target_picture |
| farm_field_puresky | 58 | 0.00 | 51 | bright, thin cloud, no hard sun |
| kloofendal_overcast_puresky | 6 | 0.00 | 23 | overcast: closest to our reference video |
| kloofendal_misty_morning_puresky | 2 | 0.00 | 44 | soft misty morning, very even |
| farmland_overcast | 20 | 0.00 | 9 | overcast farmland with horizon: background outside the walls |

`*_4k_nosun.hdr` files in some of these folders were made later. `glasshouse_interior` (Poly Haven) was left out: it is a living room with a bed and a kitchen, not a greenhouse.

## 6. Props (`assets_src/props/<id>/`, wrappers in `assets_src/prepared/props/`)

Size and triangles measured from the USD files. Plant sets and pipe kits lie side by side in one file; pick the child meshes you need.

| id | size x, y, z (m) | triangles | note |
|---|---|---|---|
| 3DCucumber001 | 0.30 x 0.06 x 0.04 | 5000 | SCANNED CUCUMBER 0.30 m, 5000 triangles, 4K: reference and possible fruit for the cucumber scene |
| Barrel_02 | 0.49 x 0.48 x 0.88 | 2688 | blue drum: nutrient tank (original USD points to a missing roughness file, the wrapper does not) |
| cardboard_box_01 | 0.39 x 0.52 x 0.34 | 16952 | used box |
| clipboard | 0.23 x 0.34 x 0.04 | 6176 | clipboard |
| compost_bag_02 | 0.54 x 0.47 x 0.43 | 12096 | open bag with substrate |
| compost_bags | 1.85 x 0.95 x 0.77 | 18708 | substrate bags, 4 pieces, fictional brand text |
| dry_quiver_leaf | 0.40 x 0.19 x 0.42 | 78720 | dry shrivelled leaves: example for hanging old leaves |
| dustpan | 0.33 x 0.37 x 0.10 | 4332 | dustpan |
| garden_gloves_01 | 0.23 x 0.30 x 0.08 | 6822 | work gloves |
| garden_hose_wall_mounted_01 | 0.47 x 0.25 x 0.56 | 11684 | coiled hose |
| garden_sprinkler_01 | 0.36 x 0.25 x 0.22 | 8192 | sprinkler |
| hand_truck | 0.59 x 0.69 x 1.40 | 13220 | hand truck |
| industrial_pastic_container | 0.48 x 0.63 x 0.42 | 7118 | blue lidded container |
| industrial_storage_cart | 1.60 x 1.10 x 1.38 | 18902 | work cart, large |
| korean_fire_extinguisher_01 | 0.28 x 0.37 x 0.66 | 9913 | extinguisher with Korean base |
| lightbulb_led | 0.06 x 0.06 x 0.10 | 6420 | LED bulb |
| modular_electric_cables | 2.08 x 0.21 x 0.76 | 42078 | 49 cable and conduit parts |
| modular_pipes | 4.19 x 0.46 x 2.44 | 94856 | 106 PVC and metal pipe parts |
| modular_pipes_plastic_01 | 0.88 x 0.36 x 0.08 | 49708 | 19 garden pipe parts, taps, hose |
| moss_01 | 0.21 x 0.03 x 0.04 | 204 | moss tufts |
| mounted_fluorescent_lights | 0.91 x 0.65 x 0.04 | 17820 | light fittings |
| multi_cleaner_5_litre | 0.22 x 0.11 x 0.30 | 4332 | 5 l canister, label text is a cleaner |
| plastic_bottle_gallon | 0.17 x 0.13 x 0.27 | 13728 | nutrient bottle |
| plastic_broom | 0.42 x 0.57 x 1.20 | 18736 | broom |
| plastic_container | 0.90 x 0.63 x 0.43 | 4070 | storage box with lid |
| plastic_crate_01 | 0.30 x 0.41 x 0.26 | 18320 | red crate, has a fictional brand text |
| plastic_crate_02 | 0.51 x 0.41 x 0.25 | 5840 | harvest crate 0.51 x 0.41 x 0.25 m, white in the wrapper (yellow in the MaterialX original) |
| plastic_crate_03 | 0.48 x 0.27 x 0.27 | 21740 | red crate |
| plastic_monobloc_chair_01 | 0.64 x 0.63 x 0.88 | 3356 | chair |
| power_box_01 | 0.51 x 0.36 x 0.51 | 21272 | electric box, open |
| root_cluster_02 | 2.38 x 2.71 x 0.20 | 339641 | roots on soil |
| rubber_boots | 0.89 x 0.27 x 0.37 | 56128 | boots, clean and dirty pair |
| security_camera_01 | 0.17 x 0.88 x 0.36 | 13571 | camera housing |
| seeding_tray_01 | 0.22 x 0.22 x 0.06 | 8334 | black 3 x 3 seeding tray |
| tool_cart | 1.27 x 0.75 x 0.96 | 29394 | work cart |
| trashbag | 0.53 x 0.46 x 0.57 | 4482 | black bag: leaf waste, also a model for wrinkled film |
| trowel_01 | 0.10 x 0.35 x 0.10 | 5242 | trowel |
| worn_metal_rack | 0.92 x 0.60 x 1.90 | 6372 | steel rack |
| calathea_orbifolia_01 | 2.49 x 1.19 x 0.42 | 16688 | PLANT EXAMPLE |
| celandine_01 | 2.24 x 0.31 x 0.19 | 8966 | PLANT EXAMPLE, weed |
| dandelion_01 | 4.21 x 0.26 x 0.17 | 54764 | PLANT EXAMPLE, weed |
| nettle_plant | 1.08 x 0.10 x 0.22 | 31304 | PLANT EXAMPLE: serrated, pleated leaves, closest to strawberry; has a dry colour map |
| periwinkle_plant | 1.24 x 0.32 x 0.41 | 34350 | PLANT EXAMPLE |
| potted_plant_01 | 0.59 x 0.63 x 1.35 | 176226 | PLANT EXAMPLE: 176k triangles, dense foliage |
| potted_plant_02 | 0.70 x 0.66 x 0.84 | 69806 | PLANT EXAMPLE: large leaves |
| weed_plant_02 | 2.12 x 0.29 x 0.07 | 11116 | PLANT EXAMPLE: leaves with holes, brown spots, one dying leaf |

## 7. Not found (CC0, on these two sites)

- Pruning shears / secateurs, plastic bucket, wheelbarrow, harvest trolley on rails, gutter clips, drip tape and drip stakes: model them.
- Corrugated or twin-wall plastic (polycarbonate), clear PE film, woven white ground cover, coco-peat as ready materials: the last two are derived here; film = low roughness, `Foil003` or `WrinklesBrush*` as normal/height, `Leaking013C/014C` for condensation, metallic 0.
- A clean modern greenhouse interior HDRI: `abandoned_greenhouse` is the closest.
