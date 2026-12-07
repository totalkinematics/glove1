"""Regression tests for 2026-12-07 audit findings (GLOVE1-FWA-1..14, CROSS-03, CROSS-07)."""

from __future__ import annotations

import json

import pytest

from app import main as cli
from app.link import GloveClient, GloveError, ManualClock, SimLink
from app.sim import SimGlove
from cad import parameters as P

N = len(P.JOINTS)


def _rig(operator=None, execution_mode: bool = False, size: str = "M"):
    clock = ManualClock(5_000_000_000)
    sim = SimGlove(operator, size, execution_mode)
    link = SimLink(sim, clock)
    glove = GloveClient(link, clock)
    return clock, sim, link, glove


# --- GLOVE1-FWA-5: Z immediate angle refresh, bus=down refusal, home --arm & info --home ----------------
def test_fwa5_set_home_updates_angles_immediately_without_tick():
    """Z and Z <counts> must refresh angle_ immediately so present_counts() never double-counts."""
    clock, sim, link, glove = _rig(None)
    # Move joint 0 by +100 counts (index_abd, sign=+1) and tick once so controller sees it.
    sim.deg[0] = 100.0 * 360.0 / P.SERVO_COUNTS_PER_REV
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert sim.bus.servo[0].position == 2148
    # Exact home --arm sequence: set_home(start) immediately followed by present_counts() with ZERO ticks elapsed!
    start = [2148] + [2048] * (N - 1)
    glove.set_home(start)
    assert glove.heartbeat().angles[0] == pytest.approx(0.0, abs=0.01)
    assert glove.present_counts()[0] == 2148  # previously 2248 (double-counted +100!)


def test_fwa5_present_counts_and_bare_z_refuse_bus_down():
    """present_counts() (used by home --arm) and bare Z must fail when hub power is off (bus=down)."""
    clock, sim, link, glove = _rig(None)
    sim.bus.power = False
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    assert glove.query()["bus"] == "down"
    with pytest.raises(GloveError, match="bus"):
        glove.present_counts()
    with pytest.raises(GloveError):
        glove.set_home()  # bare Z


def test_fwa5_info_with_home_file_reflects_home_immediately(tmp_path, capsys, monkeypatch):
    """main.py info --home FILE must display post-home angles immediately without waiting for a 10 ms tick."""
    home = tmp_path / "home.json"
    home.write_text(json.dumps([2148] + [2048] * (N - 1)))
    clock, sim, link, _ = _rig(None)
    sim.deg[0] = 100.0 * 360.0 / P.SERVO_COUNTS_PER_REV
    clock.advance_ms(P.CONTROL_PERIOD_MS)
    link.poll()
    monkeypatch.setattr(cli, "SimLink", lambda *a, **kw: link)
    assert cli.main(["info", "--sim", "--home", str(home)]) == 0
    out = capsys.readouterr().out
    # With zero=2148 and servo[0]=2148, index_abd should read 0 deg, not 9 deg!
    assert "'index_abd': 0" in out
