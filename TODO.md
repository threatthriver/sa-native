# SA Native: what the original game has that the port doesn't (yet)

Legend: [ ] not started, [~] partly done, [x] done. "Batch 1" is the work in progress now; each
workstream runs on its own branch and is merged after its tests pass.

## Batch 1 (in progress)
### W1 Vehicle physics (src/vehicle.*, handling.cfg)
- [ ] Rigid-body car: mass, turn mass, centre of mass, drag, from the full handling.cfg line
- [ ] Per-wheel raycast suspension (force, damping, upper/lower limits, bias) and weight transfer
- [ ] Tyre model: traction multiplier/loss/bias, slip-based grip, handbrake slides, wheelspin
- [ ] Gearbox (gear count, drive type F/R/4, engine inertia), brakes with brake bias, reverse
- [ ] Body roll/pitch from the simulation, flipping over, landing from jumps
- [ ] Car-vs-car collision (driven and rolling car against parked and traffic cars), impulses
- [ ] Wall collision with a box instead of three spheres
### W2 Traffic AI (updateTraffic in src/main.mm, src/paths.*)
- [x] Load the full path files: ped nodes, navi nodes (lanes, direction, traffic lights), link lengths, crossings
- [ ] Drive in real lanes from navi nodes (lane count per direction, right-hand traffic), smooth curves
- [ ] Speed-dependent steering (no turning on the spot), speed by road type (highway, streets)
- [ ] Junctions: traffic lights from the navi light phases, yielding, no driving through cross traffic
- [ ] Following distance, braking for cars/peds/player, no stacking or overlapping
- [ ] Spawn and remove out of the player's view; density by traffic level and time of day
### W3 Pedestrian AI (stepPed / updatePeds in src/main.mm)
- [ ] Spawn on ped path nodes; walk along the ped network instead of random turns
- [ ] Wait at road crossings / ped lights, then cross
- [ ] Idle behaviour: stop, look around, chat in pairs, phone, smoke (ped.ifp clips)
- [ ] Smoother avoidance of other peds and objects, no zig-zag
### W4 Frontend (src/main.mm)
- [x] One cursor only: syncCursor() hides the macOS cursor over the view while a menu or loading screen is up
  (the game pointer is drawn instead, also on the map page) and shows it outside the view, when the app is
  in the background and on quit (tracking area + activation notifications + a per-frame check)
- [x] Loading screens: window opens at once, loadsc1-14 picture + progress bar + loading tune while init runs
  on a loader thread; New Game / Load Game / Start New Game stream the start area behind the loading screen
  (>= 1.75 s), then fade in; `--menu loading` snapshot hook reports late-streamed models
- [x] Debug toggles moved off the original controls: F5-F10 or Control+key (HUD, grass, peds, cars, clock,
  free camera), Ctrl+1-5 teleport, Ctrl+[ ] draw distance, Ctrl+, . time
- [~] Startup: title fades like the original (0.8 s in, hold, 0.8 s out, 5 s). american.gxt has no PC
  "press any key" text, so no prompt. The original shows title_pc_us before the loading pictures; here it
  comes after them. Videos need an own MPEG-1 decoder: later
- [ ] Loading screen: cycle pictures every 5 s on long loads (the original's splash change); progress bar
  inside world.load / collision.build for finer steps
### W5 Vehicle visuals (src/formats.cpp vehicle DFF, car drawing in src/main.mm)
- [ ] Wheels as separate parts: spin with speed, front wheels steer, follow the suspension
- [ ] Head lights, tail lights, brake lights, reversing lights (light materials, night glow)

## Batch 2
- [ ] Car enter/exit animations (ped.ifp CAR_* clips, doors opening), drivers in traffic cars, carjacking
- [ ] Health, damage, fall damage, Wasted -> hospital, Busted -> police station
- [ ] Fist fighting (punch, kick, block), then weapons: aiming, firing, reload, ammo, pickups
- [ ] Wanted level: crimes add stars, police on foot / in cars, chases, roadblocks, Pay 'n' Spray
- [ ] Vehicle damage: dents (damage atomics), parts falling off, smoke, fire, explosions, burst tyres
- [ ] Bikes, bicycles, boats, helicopters, planes (handling.cfg bike/boat/flying lines)
- [ ] Ped speech (SPC_* banks), police scanner, weapon sounds

## Batch 3
- [ ] Mission script VM (data/script/main.scm + script.img), mission markers, pass/fail
- [ ] Cutscenes (anim/cuts.img, models/cutscene.img)
- [ ] Interiors (gta_int.img), entry/exit markers
- [ ] Weather (rain, fog, sandstorm, heat haze), per-region weather from timecyc.dat
- [ ] Particles and effects (models/effects.fxp): smoke, dust, sparks, blood, splashes, fire
- [ ] Night: time-of-day objects, lit windows, street lights and coronas, neon
- [ ] Breakable and movable objects, gates and garage doors
- [ ] popcycle.dat ped and car density / types per zone and time; emergency services; boats and planes as traffic
- [ ] Gang territories and wars, recruiting
- [ ] CJ stats (fat, muscle, stamina, lung, skills), swimming, diving, climbing, crouching
- [ ] Shops: clothes, barber, tattoo, food, Ammu-Nation, mod garages
- [ ] Side jobs, races, schools, minigames, collectibles, 100% completion stats
- [ ] HUD: map blips, waypoint, help boxes, subtitles, mission titles, timers, ammo, breath; Stats and Brief pages
- [ ] Original save file format, key remapping, gamepad, resolution/widescreen options
- [ ] Intro videos (own MPEG-1 decoder)

## Known data limits of this copy
- 1906 of 1922 radio/stream tracks are 1.2 s placeholders (stations play the BEATS songs instead)
