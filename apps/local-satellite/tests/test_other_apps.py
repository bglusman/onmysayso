"""Which programs count as a call."""

from __future__ import annotations

import sys

import pytest

from local_satellite.other_apps import SYSTEM_LISTENERS, UNKNOWN, first_not_ignored, microphone_user, names_of

SYSTEM = "/usr/libexec/historicalaudiod"
ZOOM = "/Applications/zoom.us.app/Contents/MacOS/zoom.us"
TEAMS = "/Applications/Microsoft Teams.app/Contents/Helpers/Microsoft Teams Helper.app/Contents/MacOS/Helper"


def test_the_name_shown_is_the_app_and_not_its_helper() -> None:
    assert names_of(TEAMS) == ("Microsoft Teams", "Helper")
    assert names_of(SYSTEM) == ("historicalaudiod",)


@pytest.mark.parametrize("paths, ignored, expected", [
    ([], (), None),
    ([SYSTEM], (), None),
    ([SYSTEM, ZOOM], (), "zoom.us"),
    ([ZOOM, SYSTEM], (), "zoom.us"),
    ([TEAMS], ("microsoft teams",), None),
    ([TEAMS], ("Helper",), None),
    ([TEAMS, ZOOM], ("Microsoft Teams",), "zoom.us"),
    ([TEAMS], ("Teams",), "Microsoft Teams"),  # whole names only
    ([""], ("Teams",), UNKNOWN),
])
def test_only_ignored_programs_do_not_count(paths: list[str], ignored: tuple[str, ...], expected: str | None) -> None:
    assert first_not_ignored(paths, SYSTEM_LISTENERS.union(ignored)) == expected


@pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS")
def test_macos_answers() -> None:
    assert microphone_user() is None or isinstance(microphone_user(), str)
