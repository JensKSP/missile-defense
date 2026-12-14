# Missile Defense · Player manual

[Downloads](../README.md#download) · [First game](#your-first-game) ·
[Controls](#controls) · [Scoring](#scoring) · [Watch AI](#watch-ai) ·
[Replays](#replays-and-matches) · [Troubleshooting](#troubleshooting)

## Installation

Choose your platform in the [download table](../README.md#download).
Download the game and `SHA256SUMS` from the same release. Compare the
hash for the exact filename you downloaded. On Linux use `sha256sum`, on
macOS use `shasum -a 256`, or in Windows PowerShell use `Get-FileHash`,
followed by the path to your file.

- **Debian and Ubuntu.** Use the package for your distribution and version.
  In the download directory, run `sudo apt install ./filename.deb` with
  the actual game filename. Open **Missile Defense** in your applications
  menu or run `missile-defense`. The `-dbgsym` packages are for debugging.
- **Windows.** Run the installer or extract the entire portable ZIP.
  Keep the executable, Qt libraries, plugins and models together.
  See [Windows installation](WINDOWS.md#the-installer).
- **macOS.** Open the disk image and copy the app to Applications.
  The Apple silicon build is ad-hoc signed and has limited testing.
  Read the [macOS notes](MACOS.md#signing-it-for-other-people) before opening it.

The game includes scripted and learned players. You only need the
[optional trainer](BUILDING.md#trainer-and-python-tools) to work on your own models.

## Your first game

1. Choose **START** with a click, or select it with the arrow keys and press
   **Enter**. The round begins immediately.
2. Move the mouse and watch the white crosshair follow it. Click once to send
   a shot to the crosshair. The game picks the nearest available battery.
   The shot takes time to arrive, then expands into a ring of light.
3. Keep at least one of the six cities on the skyline. Each wave starts with
   three batteries and ten shots in each. The next wave restores every battery
   and refills its supply. Lost cities return through [score bonuses](#scoring).
4. Press **Esc** to pause. Choose **RESUME** to continue or **NEW GAME** to
   start over. Opening **HELP** gives you a quick reminder of the controls.

![The main menu offers Start, Watch AI, Train AI, Help, Options, Highscores, About and Exit](images/menu.png)

### Read the screen

![Wave 10 with a white crosshair, three green markers above the left battery and orange bursts](images/intercept.png)

The white number at the top left is your score. The gold number at the top
right is the wave. Each green square above a battery represents one shot.
The left battery in this example has three shots remaining.

Wave 1 starts with eight incoming objects. Later waves get faster and add
more objects. From wave 2, some can split into three. From wave 5, smart
bombs can appear and change direction near an expanding blast.

## Controls

| In the game | Action |
| --- | --- |
| Mouse · left click | Move the crosshair · request one shot |
| **Esc** or **P** | Pause and open the menu |
| **Esc** from the main pause menu | Resume the current game |
| **↑** / **↓** or **W** / **S**, then **Enter** | Select and activate a menu item |
| **F** | Toggle fullscreen |
| **M** | Toggle music |
| **A** | Toggle sound effects |

**OPTIONS** saves the audio, music and fullscreen settings between sessions.
The letter shortcuts are suspended while you enter initials.

## Scoring

| Event | Base points |
| --- | ---: |
| Clear an ordinary object | 25 |
| Clear a smart bomb | 125 |
| Each city left at the end of a wave | 100 |
| Each unused shot in a surviving battery at wave end | 5 |

The multiplier applies to all four rows. Waves 1–2 pay **1×**, waves 3–4
pay **2×** and so on, up to **6×** from wave 11. For example, ending wave 3
with four cities and six unused shots earns `(4 × 100 + 6 × 5) × 2 = 860`
bonus points.

Every 10,000 points earns a city. If all six are standing, the game saves
the credit for the next loss. The game ends when no cities remain.

**NEW HIGH SCORE** invites you to enter three initials for the local top ten.
Type the letters, use **←** or **Backspace** to correct one, then press
**Enter**. Check **HIGHSCORES** from the main menu. Only games you played
entirely yourself qualify, even if you took over very early in a watched run.

## Watch AI

From **WATCH AI**, select **SCRIPTED LOW**, **SCRIPTED MEDIUM** or
**SCRIPTED HIGH** to watch the hand-written player. For the neural network,
choose **MODELS**, then **LEARNED LOW**, **LEARNED MEDIUM** or **LEARNED HIGH**.

- Use `]` to double playback speed up to 8× and `[` to slow down to 1×.
- Press **T** to continue the game yourself at normal speed. The score,
  wave and cities carry over. Start a fresh run to watch the agent again.
- Press **Esc** to pause. **RESUME** continues where you stopped.

### Compare two runs

From the checkout after a [Linux build](../README.md#quick-start), run
these commands one at a time. Close the first game before launching the second.

```sh
./build/release/app/md_app --watch-scripted high --seed 42
./build/release/app/md_app --watch-model models/learned-high.mdp --seed 42
```

The same seed gives both players the same starting conditions. Try watching
the end of the first wave and comparing how many cities each kept.
For a larger sample, see the [32-seed comparison](../README.md#ai-training).

## Replays and matches

The trainer can save a game as a `.mdr` recording. The game opens recordings
from the command line. Substitute your own paths for the examples below.

```sh
missile-defense --replay runs/update-00100.mdr
missile-defense --match matches/a-b/match.json
missile-defense --match-left left.mdr --match-right right.mdr
```

Two recordings must share a seed for a side-by-side match. The
[Model League](TRAINING.md#ranking-models-against-each-other) can produce
a matched pair for you.

| Key | Single replay | Side-by-side match |
| --- | --- | --- |
| **←** / **→** | Seek back or forward five seconds | Seek both together |
| **R** | Restart | Restart both |
| `[` / `]` | Slower or faster | Change both speeds |
| **P** | Open the pause menu | Pause or resume both |
| **Esc** | Open the pause menu | Return to the menu |
| **T** | Take over at the current position | — |
| **W** | — | Toggle wave sync |

With wave sync on, the player who reaches the next wave first waits for the
other player. Turn sync off to compare equal elapsed time instead.

## Troubleshooting

| Symptom | Try this |
| --- | --- |
| The game reports a Vulkan error | Check your GPU driver. On Linux, run `vulkaninfo --summary` from `vulkan-tools`. See [Wayland](WAYLAND.md) for session issues. |
| A click seems to disappear | The crosshair has a speed limit. The game samples clicks 15 times a second and enforces a brief delay between shots. Check the green squares for remaining shots. |
| **MODELS** is missing | Check that the bundled `.mdp` files are present. Restore the complete game package. The menu hides this item when it finds no compatible models. |
| **TRAIN AI** shows a setup prompt | Follow the [trainer setup](BUILDING.md#trainer-and-python-tools). You can still play or watch the bundled agents. |
| A recording will not open | Try the game version that made the recording. See [file locations and compatibility](PACKAGING.md#where-a-runs-files-go). |

[Back to Missile Defense](../README.md)
