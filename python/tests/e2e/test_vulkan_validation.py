# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jens Köhler
# Assisted-by: Claude Code (Anthropic)
"""The renderer against `VK_LAYER_KHRONOS_validation`, with nothing excused.

The game must render cleanly on every Qt version. A separate bare QVulkanWindow
checks the semaphore reuse defect on older Qt, and its fix on Qt 6.10 and later.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from .harness import (
    PROJECT_ROOT,
    _display_wrapper,
    app_environ,
    assert_clean,
    needs_app,
    needs_display,
    run_app,
    validation_errors,
)

pytestmark = [pytest.mark.e2e, needs_app, needs_display]


def _baseline_binary() -> Path | None:
    """The bare-QVulkanWindow witness, if this build produced one.

    Built only under `MD_VULKAN_VALIDATION`, which is the same condition that
    makes the game's own messages observable — so when it is missing, there is
    nothing for this file to check either.
    """
    for build in ("build/debug/app", "build/release/app"):
        candidate = PROJECT_ROOT / build / "md_vulkan_baseline"
        if candidate.exists():
            return candidate
    return None


# The scenarios the 1.0 plan requires the runtime check to cover. Written as
# flags rather than as a list of screens because the flags are the contract the
# game actually exposes; a screen can be renamed without this going stale.
RENDERING_SCENARIOS = pytest.mark.parametrize(
    ("args", "what"),
    [
        ((), "the menu"),
        (("--play",), "gameplay"),
        (("--watch-scripted", "low"), "watching the scripted agent"),
        (("--watch-scripted", "high"), "watching the expert scripted agent"),
    ],
    ids=["menu", "play", "watch-low", "watch-high"],
)


@RENDERING_SCENARIOS
def test_no_scenario_raises_a_validation_message(
    args: tuple[str, ...], what: str, tmp_path: Path
) -> None:
    run = run_app(*args, frames=240, sandbox=tmp_path)
    assert_clean(run)
    assert not validation_errors(run), f"{what} raised Vulkan validation messages"


def test_the_bundled_model_renders_clean(tmp_path: Path) -> None:
    """The learned-policy path, which is the one a first-time user is shown.

    Skipped rather than failed when no model is bundled: `models/*.mdp`
    is optional by design (see `app/CMakeLists.txt`), and a source tree without
    one is a legitimate state.
    """
    models = sorted((PROJECT_ROOT / "models").glob("*.mdp"))
    if not models:
        pytest.skip("no bundled model in this tree — nothing to render")
    model = models[-1]  # learned-high: the strongest, and the one the HUD names
    run = run_app("--watch-model", str(model), frames=240, sandbox=tmp_path)
    assert_clean(run)
    assert not validation_errors(run)


def test_qt_acquire_semaphore_lifetime(tmp_path: Path) -> None:
    """Check Qt's frame synchronization independently of the game's workaround."""
    baseline = _baseline_binary()
    if baseline is None:
        pytest.skip("md_vulkan_baseline not built — configure with -DMD_VULKAN_VALIDATION=ON")

    # Through the same virtual X server the game gets: the witness needs a real
    # surface for a real swapchain, which is the whole point of it.
    wrapper = _display_wrapper()
    assert wrapper is not None, "no way to render this invisibly"
    result = subprocess.run(
        [*wrapper, str(baseline)],
        capture_output=True,
        text=True,
        timeout=180.0,
        env=app_environ(tmp_path),
        check=False,
    )
    assert result.returncode == 0, f"witness failed:\n{result.stdout}\n{result.stderr}"
    reported = next(
        (json.loads(line) for line in reversed(result.stdout.splitlines()) if line.startswith("{")),
        None,
    )
    assert reported is not None, f"no report from the witness:\n{result.stdout}\n{result.stderr}"

    # Zero violations because nothing was listening is not zero violations.
    assert reported["messenger_installed"], (
        f"the witness could not install a debug messenger, so it heard nothing "
        f"and proves nothing: {reported}"
    )
    # And zero because no layer is loaded is not zero either. `setLayers` on an
    # absent layer is silently ignored, so a machine without the layer package
    # reports every renderer perfectly clean — which is how this suite's
    # `assert_clean` was inert in CI until the witness caught it.
    assert reported["validation_layer_available"], (
        f"VK_LAYER_KHRONOS_validation is not available to the loader, so every "
        f"validation assertion in this suite is vacuous here: {reported}. Install "
        f"it (Debian/Ubuntu: `sudo apt install vulkan-validationlayers`)."
    )

    # Qt 6.10 moved the fence wait before acquire (qtbase 8fc3bc67df,
    # QTBUG-135645). Use the runtime of the witness, which can differ from
    # both the C++ build headers and the Python trainer's bundled Qt.
    qt_version = tuple(map(int, reported["qt_version"].split(".")[:2]))
    if qt_version >= (6, 10):
        assert reported["vuid_01779_reports"] == 0, (
            f"Qt regressed after the QVulkanWindow synchronization fix: {reported}"
        )
        return

    if reported["concurrent_frames"] >= reported["swapchain_images"]:
        pytest.skip(f"this swapchain cannot reproduce the older Qt reuse hazard: {reported}")

    assert reported["vuid_01779_reports"] > 0, (
        f"older Qt no longer reproduces VUID-vkAcquireNextImageKHR-semaphore-01779. "
        f"Check for a backport of QTBUG-135645 before changing Renderer::submit: {reported}"
    )
    assert reported["distinct_semaphores"] <= reported["concurrent_frames"], reported
