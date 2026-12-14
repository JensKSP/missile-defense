# Building Missile Defense

[Quick start](../README.md#quick-start) · [Windows](WINDOWS.md) ·
[macOS](MACOS.md) · [Trainer](#trainer-and-python-tools) ·
[Tests](#development) · [Packages](#packaging)

The desktop game, the headless simulation and the trainer use the same
[simulation code](../core/). Choose the build that fits your work.

## Requirements

These are the Debian 13 packages for a desktop build. The
[quick start](../README.md#quick-start) installs them and builds the game.

| Purpose | Package or tool |
| --- | --- |
| C++23 | GCC 14+ (`g++`) or Clang 19+ |
| Build system | `cmake` 3.25+, `ninja-build`, `git` |
| Window and input | `qt6-base-dev`, `qt6-base-dev-tools` |
| Vulkan headers and loader | `libvulkan-dev` |
| Vulkan driver | `mesa-vulkan-drivers` or the GPU vendor's driver |
| Shader compiler | `glslang-tools` for `glslangValidator` |
| Sound and music | `libminiaudio-dev` |
| Model and match manifests | `nlohmann-json3-dev` |

CMake can fetch miniaudio, nlohmann/json and the Catch2 test framework
when system copies are missing. Allow network access for the first
configure. Set `-DMD_FETCH_MINIAUDIO=OFF` to require a local audio header.

The release preset uses the system compiler. To choose another, set
`CXX` before the first configure. Ubuntu 24.04 needs `g++-14` for the
desktop game. For example, from a fresh checkout with the dependencies
installed, run

```sh
CXX=g++-14 cmake --preset release
cmake --build --preset release
./build/release/app/md_app
```

The Python extension is optional. A message that nanobind is missing
can be ignored for a game-only build. To request just the desktop game
at installation time, use `cmake --install build/release --component game`
with a writable prefix. The default executable on Linux is
`/usr/local/games/missile-defense`.

### Headless only

To work on the simulation and scripted evaluation without Qt, Vulkan or
Python, keep a separate build directory so the desktop preset stays intact.

```sh
cmake --preset release -B build/headless -DMD_BUILD_APP=OFF -DMD_BUILD_BINDINGS=OFF
cmake --build build/headless
ctest --test-dir build/headless --output-on-failure
./build/headless/agent/md_agent_eval --skill medium
```

The [benchmark](../bench/) measures throughput. See the
[performance notes](PERFORMANCE.md) for the test conditions.

## Trainer and Python tools

**From a downloaded game**, choose **TRAIN AI**. Follow the setup prompt if
the trainer is missing. On Debian 13 and Ubuntu 26.04, choose the matching
`missile-defense-trainer_*.deb` from the same release. The Ubuntu 24.04
package contains only the game. The Windows and macOS trainer installers
expect CPython 3.12 or newer for their bundled wheel. See
[Windows setup](WINDOWS.md#reaching-the-trainer-from-an-installed-game)
and [platform packaging](PACKAGING.md#the-same-split-on-windows-and-macos).

**From source**, use Python 3.11+ with development headers, pip and venv.
You also need the C++ toolchain above. On Debian install `python3-dev`,
`python3-pip` and `python3-venv`. From the checkout on Linux, run

```sh
python3 -m tools.bootstrap
source .venv/bin/activate
poe bindings
poe ui
```

[Bootstrap](../tools/bootstrap.py) creates the development environment,
installs tooling and trainer dependencies, and attempts a separate CPU
PyTorch download for tests. The trainer window uses PySide6. Training uses
PyTorch, with a choice of runtime through **Set up training…**. GPU support
depends on the platform and driver. Allow several gigabytes for a GPU
runtime plus space for recordings and checkpoints.

- [First training run](TRAINING.md#your-first-run) covers `poe train` and
  interpreting scores. [PyTorch setup](TRAINING.md#getting-pytorch) and
  [NVIDIA notes](NVIDIA.md) cover runtimes.
- [Model League](TRAINING.md#the-library-and-promoting-a-model) explains
  how to promote a checkpoint and compare models.
- [Player manual](PLAYING.md#replays-and-matches) lists controls for
  recordings and side-by-side matches.

### Python package

To use just the Python environment in your own virtual environment, run
`python -m pip install .` from the repository root. This builds the native
extension with scikit-build-core and nanobind. It does not build the
Qt/Vulkan game. Use `python -m pip install ".[trainer]"` to include the UI
or `python -m pip install ".[train]"` for the PyTorch dependency.

The [package definition](../pyproject.toml) declares both
`missile-defense-train` and `missile-defense-trainer`.
The [environment API](API.md) describes the observations, actions and file
formats. A standalone wheel is not required for a source install.

## Development

To run the native tests after the desktop build, use `ctest --preset release`.
For the full development tools, set up and activate the environment above.
The debug, profile and coverage presets prefer Clang on Linux. Install the
matching LLVM tools for formatting, static analysis and coverage. The app
tests use Xvfb on Linux. Vulkan checks need a driver and validation layers.

On Linux, build the debug game and the release Python extension separately
before running the application tests. Otherwise the debug build can overwrite
the extension with a version that expects AddressSanitizer in Python. If an
import fails with an undefined `__asan_` symbol, repeat these steps.

```sh
cmake --preset debug -DMD_BUILD_BINDINGS=OFF
poe bindings
poe test-app
```

| Task | Command |
| --- | --- |
| Build and launch the game | `poe app` |
| Run Python tests | `poe pytest` |
| Run the application end-to-end suite | `poe test-app` |
| Measure core line coverage | `poe coverage` |
| Run the local quality checks | `poe check` |
| Include Vulkan runtime and application tests | `poe check-all` |
| Capture a screenshot or video | `poe shot` or `poe rec` |

See [testing and code quality](TESTING.md) for prerequisites, test layers
and coverage thresholds.

> [!IMPORTANT]
> Before cleaning a checkout, back up your experiments. Git ignores
> `runs/`, promoted models under `models/<name>/` and `matches/`. The
> bundled `models/*.mdp` files are tracked. Check the
> [data locations](PACKAGING.md#where-a-runs-files-go) for your setup.

## Packaging

For a local game-only Debian package, run `poe deb` in the active development
environment. CPack writes the result in `build/release/`. To build the
distribution packages with debhelper instead, run these from the root of
a clean checkout on a supported Debian or Ubuntu system.

```sh
sudo apt build-dep .
dpkg-buildpackage -us -uc -b
```

See [packaging](PACKAGING.md) for install paths and
[release assets](RELEASING.md#what-comes-out) for platform-specific files.

[Back to Missile Defense](../README.md)
