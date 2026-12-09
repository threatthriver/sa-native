# SA Native

A from-scratch native macOS (Apple Silicon, Metal) engine that loads the original GTA San Andreas PC
data files and renders the world. No Wine, no emulation, no third-party code or libraries: only clang
and Apple's system frameworks.

**Game files are not included.** You need your own copy of GTA San Andreas (PC). This repository holds only
the engine source; no Rockstar data, art or text is committed.

## Build and run

    ./build.sh
    open build/SANative.app

The app looks for a `GTA San Andreas` folder next to (or above) itself. Otherwise pass
`--data "/path/to/GTA San Andreas"`.

## Frontend

The game opens like the original: the window appears at once with a loading screen (a random loadsc1-14
picture from loadscs.txd, the light grey progress bar, the loading tune) while the world loads on a
background thread, then the title screen (`title_pc_us`), then the main menu with the game's menu art
(fronten2/3.txd), fonts and text from american.gxt. New Game, Load Game and Start New Game show the
loading screen again until everything around the start position has streamed in (at least 1.75 s), then
fade into the game.

- Main menu: Start Game (New Game; Load Game is greyed out until saving exists), Options, Quit Game
- Esc in game opens the pause menu: Resume, Map (full radar map with the player blip, zoom with + / - or
  the scroll wheel), Start New Game, Options, Quit Game (with the original confirmation text)
- Options: Display Setup (brightness, draw distance, frame limiter, HUD, grass, pedestrians, parked cars),
  Controller Setup (key list) and Audio Setup (radio volume, SFX volume, radio station)
- Keyboard (arrows or W/S, Enter, Esc) and mouse (hover and click) both work. Over the game window the
  menus show only the game's own pointer; the macOS cursor comes back when the mouse leaves the window
  or the app is in the background

`--nomenu` skips straight into the game. `--snapshot out.png --menu main|pause|options|display|controls|map|quit|title`
renders a menu page offscreen. `--snapshot out.png --menu loading` starts a new game behind the loading screen,
saves the screen when the bar is half full and prints how long loading took and what still streamed in during
the first 1.5 s of play.

## Controls

Plain letter and digit keys only do what they do in the original game. The debug toggles are on F5-F10
(hold fn on a Mac keyboard) or Control plus a key.

| Key | On foot (default) | Flying (debug free camera) |
| --- | --- | --- |
| Click | Capture mouse look | same |
| Esc | Pause menu | same |
| W A S D / arrows | Run, relative to camera | Fly |
| Shift | Sprint | Fast |
| Option | Walk | |
| Space | Jump | Up (E also) |
| Q / C | | Down |
| Enter / F | Enter the car within 2 m, or get out (W/S drive, A/D steer, Space handbrake); a car left while moving rolls on; away from cars does nothing | |
| H (in a car) | Horn | |
| R / mouse wheel (in a car) | Next / previous radio station (wheel), next station (R) | |

Debug keys:

| Key | Action |
| --- | --- |
| F5 or Ctrl+H | HUD on or off |
| F6 or Ctrl+G | Grass on or off |
| F7 or Ctrl+P | Pedestrians on or off |
| F8 or Ctrl+V | Parked cars on or off |
| F9 or Ctrl+T | Freeze or resume the clock |
| F10 or Ctrl+0 | Free camera (fly); again to land on foot under the camera |
| Ctrl+1 to Ctrl+5 | Teleport: Grove Street, Downtown LS, San Fierro, Las Venturas, Mount Chiliad |
| Ctrl+[ / Ctrl+] | Draw distance |
| Ctrl+, / Ctrl+. | Time back / forward one hour |

## Offscreen test render

    build/SANative.app/Contents/MacOS/SANative --snapshot out.png --spot 1
    build/SANative.app/Contents/MacOS/SANative --snapshot out.png --cam X Y Z YAW PITCH --size 1600 900

    build/SANative.app/Contents/MacOS/SANative --bench 900 --walk   # paced 60 Hz run, prints frame times
    build/SANative.app/Contents/MacOS/SANative --snapshot out.png --walk --player 2465 -1673 --yaw 1.5 --hour 12.5

Other flags: `--player X Y` (start on foot there), `--yaw R`, `--hour H`, `--nohud`, `--nograss`, `--nopeds`,
`--nocars`. Close the live game window before benchmarking; it competes for the CPU and GPU.

`--audio out.wav` (with `--snapshot` or `--bench`) runs the sound offline and writes what a player would
hear to a WAV, with counts of footsteps, engines, horns, crashes, pain, doors, skids and radio audio.
`--horn` holds the horn for a moment during `--drivetest`. `tools/audiotest.cpp` checks the sound banks,
the mixer and the radio decoder on their own.

`--pedlog` (with `--snapshot --walk --steps N`) prints pedestrian statistics: distance from the ped
path network, sharp reversals, time standing in the road, crossings, kerb and light waits, chats,
pauses, and the ped update time per frame, then one line per ped. `--pedsold` switches the network
walking off (the old pavement roaming) for before/after comparisons. `--pedcam kerb|cross|chat|pause|walk`
frames a ped doing that at the end of the run (running on up to 30 s until one does).

`tools/selftest.cpp` parses every map file, model and texture. `tools/phystest.cpp` drops the player at
Grove Street and checks standing, running and jumping against the real collision data. `tools/poptest.cpp`
checks the vehicle, ped, colour, car-generator, zone and GXT loaders, and that every car model gets its wheels.
Vehicle visuals hooks (with `--drivetest`): `--drivemodel NAME` drives that model, `--throttle T` / `--steer S` hold
the inputs (default full throttle, no steer), `--brakeat N` brakes from step N, `--camorbit A` turns the follow camera
A radians around the car and `--pitch P` tilts it (it only swings back behind the car above 1.5 m/s). `--camtraffic`
frames the traffic car that steers hardest. Each snapshot prints a `car visuals:` line (traffic braking/steering/lamps,
player car steer, wheel spin, lights).

## What is implemented
- Sound from the game's own files: SFX banks (audio/SFX packages via BankLkup.dat, 16-bit PCM), mixed in
  software and played through CoreAudio. Menu highlight/select/back/error sounds, the loading tune on the
  title screen, footsteps by ground surface for CJ and pedestrians (found from the walk animations), car
  ignition, doors, engine idle/rev loops per model with a 5-gear rpm model, lift-off, road noise, skids,
  horns, crashes, nearby traffic engines, ped pain/screams, CJ landing, city background and wind. Radio:
  the encrypted audio/streams tracks are decoded with the system Ogg Vorbis codec; each car tunes its
  original default station, R / wheel retunes, the station name shows at the top. If a copy's station
  tracks are stripped placeholders (as in the copy this was built with: 1,906 of 1,922 tracks are 1.2 s
  stubs), the stations play the full songs from BEATS instead.

- IMG v2 archives (memory-mapped), gta.dat, IDE (objs, tobj, anim, txdp), text and binary IPL
- RenderWare DFF models (geometry, prelighting, UVs, materials, bin-mesh strips)
- RenderWare TXD textures (DXT1/3/5 used directly on the GPU, plus palette and raw formats)
- LOD switching, draw distances, time-of-day objects (fixed at noon), water from water.dat
- Collision from the game's COL2/COL3 data, on-foot character controller, third-person camera with wall avoidance
- Time of day from timecyc.dat, sky with sun, moon, stars and clouds, animated water
- CJ built from his default clothing pieces in player.img (head, vest, hands, jeans, sneakers), with IFP
  animations (idle, walk, run, sprint, jump, fall, land) and a blob shadow
- Pedestrians from pedgrp.dat (Families members in Ganton) that spawn on pavement and wander with walk styles
  per ped type
- Parked cars from the map's car generators: vehicles.ide models with wheels, carcols.dat paint, paint shading
- Moving AI traffic driving on the road network from data/Paths/NODES*.DAT
- Entering, driving, and exiting cars using handling.cfg parameters, 4-wheel ground slope/pitch/roll, and wall collision
- Grass from the game's grass models
- HUD in the original layout with the game's fonts and hud.txd sprites: clock, fist icon, health bar, money,
  radar ring with player and north blips, and area names from info.zon + american.gxt
- Three background loader threads, re-prioritised every frame by distance
- Distance-sorted streaming, frustum culling, reverse-Z depth, fog, alpha-tested and blended materials

## Not implemented yet

Saving and loading, audio options, ped reactions (they ignore the player), clothes shopping, combat and
weapons, the mission script VM (main.scm), audio, menus, weather (rain, storms), shadow maps, interiors, saving.
