# Missile Defense

[![CI](https://github.com/JensKSP/missile-defense/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/JensKSP/missile-defense/actions/workflows/ci.yml)
[![Nightly](https://github.com/JensKSP/missile-defense/actions/workflows/nightly.yml/badge.svg)](https://github.com/JensKSP/missile-defense/actions/workflows/nightly.yml)

**Play an arcade game, watch a neural network play it, then take over mid-wave.**
Missile Defense runs the same deterministic C++23 simulation for human,
scripted and learned players. The Qt 6 and Vulkan game runs offline,
including all three bundled models.

[Download](#download) · [Player manual](docs/PLAYING.md) · [Build from source](#quick-start) · [Train an agent](#ai-training) · [Results](docs/FINDINGS.md)

![A game in progress, with glowing trails and expanding bursts above the skyline](docs/images/gameplay.png)

## Download

Open [GitHub Releases](https://github.com/JensKSP/missile-defense/releases)
and choose a numbered build such as
[v0.9.2](https://github.com/JensKSP/missile-defense/releases/tag/v0.9.2)
(pre-release). Expand **Assets** and pick the file for your platform.
The [nightly build](https://github.com/JensKSP/missile-defense/releases/tag/nightly)
tracks development on `master`.

| Platform | Game download |
| --- | --- |
| Ubuntu 26.04 LTS or 24.04 LTS, x86-64 | `missile-defense_*` ending in `-ubuntu-26.04.deb` or `-ubuntu-24.04.deb` |
| Debian 13 (Trixie), x86-64 | `missile-defense_*` ending in `-debian-trixie.deb` |
| Windows 10 or 11, x64 | `*-win64.exe` installer or `*-win64.zip` portable build |
| macOS 14 or newer, Apple silicon | `*-macos-arm64.dmg` · [Signing and testing status](docs/MACOS.md) |

## System requirements

You need a mouse, a keyboard and a Vulkan 1.0 graphics driver. The macOS
bundle includes MoltenVK. Sound is optional. The game and replay viewer run
without Python. See [installation and troubleshooting](docs/PLAYING.md#installation)
for checksums, first launch and the optional trainer.

## How to play

Select **START**. Move the white crosshair with the mouse and click once per shot.
Keep at least one of the six cities standing as the waves get faster.
Press **Esc** to pause.

Curious how the computer plays? Choose **WATCH AI → SCRIPTED HIGH** or
**WATCH AI → MODELS → LEARNED HIGH**. Press `]` to speed up and **T** to
take over. The [player manual](docs/PLAYING.md) explains the display, scoring,
high scores, replay controls and side-by-side matches.

## AI training

Can a learned policy outscore a hand-written one under the same input limits?
The learned agent reached later waves despite fewer hits per shot.
Both agents played the same 32 held-out seeds with a 15 Hz decision rate
and identical limits on crosshair speed and click frequency.

| Agent | Mean score | Mean wave reached | Kills per shot |
| --- | ---: | ---: | ---: |
| Scripted high | 13,687 | 7.16 | 0.73 |
| Learned high | 23,067 | 8.91 | 0.61 |

The ranking reversed when the input limits were removed.
[Read the findings](docs/FINDINGS.md) or
[try both agents on one seed](docs/PLAYING.md#compare-two-runs).

![Trainer window with evaluation scores, learning curves and system load](docs/images/trainer.png)

**TRAIN AI** opens the optional trainer or offers setup instructions.
It uses PySide6 and PyTorch to train a policy with proximal policy
optimization (PPO). Promote a checkpoint into the Model League to run it in
the game with native C++ inference.

[Set up the trainer](docs/BUILDING.md#trainer-and-python-tools) ·
[First training run](docs/TRAINING.md#your-first-run) ·
[Environment API](docs/API.md) · [Multiple seeds](docs/MULTI_SEED.md)

## Quick start

Build the game on **Debian 13 or Ubuntu 26.04 LTS**. For Ubuntu 24.04,
see [Requirements](#requirements) before configuring. Other platforms have
their own guides for [Windows](docs/WINDOWS.md) and [macOS](docs/MACOS.md).
Start with Git installed. If you already have a clone, run the commands
from its root and skip the clone and directory change.

```bash
# 1 — dependencies (a few hundred MB: Qt 6, Vulkan, a C++23 compiler)
sudo apt update
sudo apt install -y g++ cmake ninja-build \
  qt6-base-dev qt6-base-dev-tools \
  libvulkan-dev glslang-tools mesa-vulkan-drivers libminiaudio-dev \
  nlohmann-json3-dev

# 2 — build (no Python needed anywhere in this)
git clone https://github.com/JensKSP/missile-defense.git
cd missile-defense
cmake --preset release && cmake --build --preset release

# 3 — install it, then play
sudo cmake --install build/release --component game
missile-defense
```

Step 3 installs under `/usr/local` by default. To try the game without
installing it, run `./build/release/app/md_app` after step 2. Add `--watch`
for a scripted game.

## Requirements

The desktop build uses C++23 (GCC 14+ or Clang 19+ on Linux), CMake 3.25+,
Ninja, Qt 6, Vulkan, glslang, miniaudio and nlohmann/json.
**Ubuntu 24.04** ships GCC 13 by default. Install `g++-14` and use
`CXX=g++-14 cmake --preset release` on the first configure.
For package details, headless builds and tests see the [build guide](docs/BUILDING.md).

## Project layout

A fixed-step simulation drives the graphics, synthesized sound effects and
training environment. A [checksum test](core/tests/e2e/test_smoke_e2e.cpp)
checks that a fixed sequence of actions gives the same result across
builds. [Native inference tests](agent/tests/unit/test_policy.cpp) compare
the C++ model reader with a Python reference.

| Area | Source and further reading |
| --- | --- |
| Simulation | [Core](core/) · [Rules and reward design](docs/DESIGN.md) · [Throughput](docs/PERFORMANCE.md) |
| Desktop game | [Qt and Vulkan](app/) · [Replay format](replay/) · [Wayland](docs/WAYLAND.md) |
| Agents | [Scripted and learned policies](agent/) · [Bundled models](models/) · [Python bindings](bindings/) |
| Training | [Python package](python/missile_defense/) · [Training guide](docs/TRAINING.md) · [NVIDIA setup](docs/NVIDIA.md) |

## Development

[Build and test](docs/BUILDING.md) · [Quality checks](docs/TESTING.md) ·
[Acceptance criteria](docs/ACCEPTANCE.md) · [Roadmap](docs/ROADMAP.md)

## Packaging

[Build local packages](docs/BUILDING.md#packaging) ·
[File locations](docs/PACKAGING.md#where-a-runs-files-go) ·
[Release process](docs/RELEASING.md)

## License & credits

Copyright © 2026 Jens Köhler. Released under the [MIT license](LICENSE).
See [third-party licenses](THIRD_PARTY_LICENSES.md) for libraries and notices.

Jens Köhler designed and wrote Missile Defense with
[Claude Code](https://claude.com/claude-code) as an AI pair programmer.
This is an independent, non-commercial homage to *Missile Command* (1980),
a trademark of Atari.
