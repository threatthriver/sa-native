# SA Native roadmap

Order is by visual and playable payoff. `[x]` = done and verified, `[ ]` = not started, `[~]` = partly done.

## Done
- [x] Data loaders: IMG, IDE, IPL, DFF, TXD, water.dat
- [x] Map rendering, LOD switching, streaming on background threads
- [x] Collision (COL2/COL3), on-foot controller, third-person camera
- [x] 60 fps benchmark mode and physics test

## Done today
1. [x] Game clock, time of day lighting and sky colours from `timecyc.dat`
2. [x] Animated water with waves, sky reflection and sun glint (shoreline fade still to do)
3. [x] Sun, moon and stars, clouds
4. [x] Skinned character: skeleton, bone weights, `ped.ifp` animations (idle, walk, run, sprint, jump, fall, land) with cross-fades
5. [x] Soft blob shadow under the player + 2048² sun shadow map (±40 m, 3x3 PCF, alpha-tested casters; GPU 5.7 ms at Grove St)
6. [x] Grass tufts from the game's grass models, placed on grass-type ground (collision surface ids) and on green lawn areas of the radar map
7. [x] HUD: clock, rotating minimap from the 144 radar tiles with player arrow and north marker, coordinates

## Done (comparison with the original, round 1)
8. [x] CJ as the player, from his default clothing pieces (was the fam1 ped)
9. [x] Original HUD layout with the game's fonts and sprites: clock, fist, health bar, money, radar ring and
   blips, area names from the GXT text (wanted stars and armour bar are drawn when those values are set)
10. [x] Pedestrians from pedgrp.dat walking on pavement, with walk styles per ped type
11. [x] Parked cars from the car generators, with wheels, carcols.dat paint and paint shading; characters
    are pushed out of their boxes

12. [x] Title screen, main menu, pause menu with map, options (display, controls), quit confirmation,
    using the game's art, fonts and GXT text

The full list of what the original has and the port lacks is in TODO.md.

## Next session (in this order)
- [x] Enter and drive cars (`handling.cfg`)
- [x] Moving traffic on paths (`NODES*.DAT`)
- [x] Peds reacting to the player: stagger or fall when run/sprinted into (then get up), flee with
  panic gaits, panic spreads to bystanders, dive or run out of the way of a speeding car, knocked
  down by the car; gang members stand their ground and face you; ped-to-ped avoidance (keep right)
  and body separation; traffic brakes for peds on the road
- [x] Save and load: save pickup (game's pickupsave model) on CJ's front steps opens an 8-slot
  Save Game page; Start Game > Load Game lists the slots (zone + date). Saves are text files in
  ~/Library/Application Support/SANative/GTASAsf1-8.txt (position, heading, camera, time, health,
  armour, money, wanted). Other safehouses still to add.
- [x] Grass type, colour, size and density per ground surface from `plants.dat` (63 covers on 39
  surface types, the game's txgrass textures on grass{slot}_{model} meshes); lawns keep the radar-gated
  grass. Bushes, rocks, cacti and trees from `procobj.dat` (95 rules) scattered on P_* surfaces
  around the player. Still missing: collision for procedural objects, wind bending.
- [x] Shoreline fade on water (opaque pass writes camera distance to a memoryless R32Float target; water reads it in-tile)
- [x] F / Enter only enter or exit cars (2 m from the car's footprint; exit on the driver's side,
  passenger side if walled in); the debug free camera moved to 0. A car left while moving rolls on.
- [x] Car-vs-car collision, rigid-body car physics from handling.cfg, traffic on real lanes with lights and
  junction rules, peds on the ped path network, wheels/lights, loading screens, one cursor (Batch 1 in TODO.md)
- [ ] Ped variety: load more of the generic ped models (needed for pedestrians anyway)

## Later
- [ ] Vehicles: models, colours, handling.cfg physics, enter and exit
- [ ] Car enter/exit animations (ped.ifp CAR_* clips, doors opening), drivers in traffic cars and carjacking
- [ ] Pedestrians and traffic (paths*.ipl, popcycle.dat)
- [ ] Combat, weapons, health, wanted level
- [x] Sound effects and radio: SFX banks + software mixer on CoreAudio; menus, loading tune, footsteps
  by surface, car engines/doors/horn/skids/crashes/road noise, traffic engines, ped pain, ambience, wind;
  radio stations from audio/streams (system Vorbis decoder), BEATS fallback for stripped copies.
  Still missing: ped speech (SPC_* banks), police scanner, weapon sounds, interior ambience streams,
  per-vehicle sounds for bikes/boats/aircraft, Doppler, reverb in tunnels
- [ ] Particles and effects (effects.fxp)
- [ ] Weather (rain, fog, storms)
- [ ] Interiors
- [x] Audio setup page (radio/SFX volume, station)
- [ ] Save points at the other safehouses
- [ ] Mission script VM (main.scm), cutscenes
- [ ] Gamepad support
