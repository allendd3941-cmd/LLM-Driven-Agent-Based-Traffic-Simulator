"""Parsing natural-language interventions: keywords first, the LLM only to resolve a district name.

"avoid East District" matches the avoid keyword but no Chinese district name. The LLM must then supply the
district; otherwise an avoid command would not apply and a surge would add vehicles from every district.
Runs offline with a fake LLM.
"""

from __future__ import annotations

import json

import pytest

from llm_server import sim_intervene

TOWNS = ["東區", "安南區", "永康區"]


@pytest.fixture
def fake_llm(monkeypatch):
    calls: list[str] = []
    reply: dict = {}

    def generate(prompt, **kw):
        calls.append(prompt)
        if "exc" in reply:
            raise reply["exc"]
        return json.dumps(reply["json"], ensure_ascii=False)

    monkeypatch.setattr(sim_intervene.llm_client, "generate", generate)
    return calls, reply


def test_english_avoid_uses_llm_for_district(fake_llm):
    calls, reply = fake_llm
    reply["json"] = {"action": "avoid_area", "town": "東區", "count": 0}
    act = sim_intervene.run_intervene("avoid East District", TOWNS)
    assert calls, "keyword matched an action without a district → must ask the LLM for the district"
    assert act == {"action": "avoid_area", "town": "東區", "count": 0}


def test_english_surge_uses_llm_for_district(fake_llm):
    calls, reply = fake_llm
    reply["json"] = {"action": "demand_surge", "town": "東區", "count": 200}
    act = sim_intervene.run_intervene("send 200 vehicles from East District", TOWNS)
    assert calls
    assert act == {"action": "demand_surge", "town": "東區", "count": 200}


def test_chinese_command_with_district_skips_llm(fake_llm):
    calls, _ = fake_llm
    assert sim_intervene.run_intervene("避開東區", TOWNS) == {"action": "avoid_area", "town": "東區", "count": 0}
    assert sim_intervene.run_intervene("從安南區湧入 300 台", TOWNS) == {
        "action": "demand_surge", "town": "安南區", "count": 300}
    assert calls == []  # action and district found by keywords: deterministic, no LLM latency


@pytest.mark.parametrize("bad", [
    {"exc": RuntimeError("vLLM down")},
    {"json": {"action": "none"}},
    {"json": {"action": "avoid_area", "town": "Mars"}},
    # A different action without a district must not turn into a citywide surge.
    {"json": {"action": "demand_surge", "town": "", "count": 100}},
])
def test_llm_unhelpful_keeps_keyword_result(fake_llm, bad):
    """If the LLM is down, undecided or names an invalid district, the keyword result is kept."""
    _, reply = fake_llm
    reply.update(bad)
    assert sim_intervene.run_intervene("avoid East District", TOWNS) == {
        "action": "avoid_area", "town": "", "count": 0}


def test_llm_only_supplies_district_keyword_action_and_count_kept(fake_llm):
    """Action and count come from the keywords; the LLM only adds the district and cannot override them."""
    _, reply = fake_llm
    reply["json"] = {"action": "demand_surge", "town": "東區"}  # no count
    assert sim_intervene.run_intervene("send 200 vehicles from East District", TOWNS) == {
        "action": "demand_surge", "town": "東區", "count": 200}
    reply["json"] = {"action": "demand_surge", "town": "東區", "count": 100}  # wrong action
    assert sim_intervene.run_intervene("avoid East District", TOWNS) == {
        "action": "avoid_area", "town": "東區", "count": 0}


@pytest.mark.parametrize("text,count", [("增加 500 台車", 500), ("send 300 more vehicles", 300)])
def test_command_naming_no_district_stays_all_districts_without_llm(fake_llm, text, count):
    """A surge without a district means all districts; the LLM is not asked, as it would always pick one."""
    calls, reply = fake_llm
    reply["json"] = {"action": "demand_surge", "town": "東區", "count": count}
    assert sim_intervene.run_intervene(text, TOWNS) == {"action": "demand_surge", "town": "", "count": count}
    assert calls == []


# Frontend examples (chips, placeholder): English with Chinese district names, parsed without the LLM

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SIM_JS = (_ROOT / "simulation_web" / "frontend" / "simulation.js").read_text(encoding="utf-8")
_ALL_TOWNS = [ln.split(",")[0].strip() for ln in
              (_ROOT / "data" / "gis" / "town_population.csv").read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.lstrip().startswith("#") and not ln.startswith("town_name")]
_CJK = re.compile(r"[㐀-鿿　-〿＀-￯]")


def _act_chip_commands() -> list[str]:
    line = next(ln for ln in _SIM_JS.splitlines() if ln.strip().startswith("act: ["))
    return [q for q, _label in re.findall(r'\["([^"]+)",\s*"([^"]+)"\]', line)]


def _act_placeholder_examples() -> list[str]:
    ph = re.search(r'placeholder = m === "act" \? "([^"]+)"', _SIM_JS).group(1)
    assert ph.startswith("e.g. ")
    return [s.strip() for s in ph[len("e.g. "):].split(" / ")]


def _no_llm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("範例指令必須靠關鍵字判出，不可呼叫 LLM")
    monkeypatch.setattr(sim_intervene.llm_client, "generate", boom)


def test_town_list_loaded():
    assert len(_ALL_TOWNS) == 37 and {"東區", "北區", "永康區", "安南區"} <= set(_ALL_TOWNS)


@pytest.mark.parametrize("source", ["chips", "placeholder"])
def test_intervene_examples_are_english_with_chinese_districts(source):
    cmds = _act_chip_commands() if source == "chips" else _act_placeholder_examples()
    assert len(cmds) >= 1
    for c in cmds:
        rest = c
        for t in sorted(_ALL_TOWNS, key=len, reverse=True):
            rest = rest.replace(t, "")
        assert not _CJK.search(rest), f"除區名外不可有中文：{c!r}"
        assert any(t in c for t in _ALL_TOWNS), f"要用中文區名（不靠 LLM 翻譯區名）：{c!r}"


@pytest.mark.parametrize("source", ["chips", "placeholder"])
def test_intervene_examples_parse_without_llm(monkeypatch, source):
    _no_llm(monkeypatch)
    cmds = _act_chip_commands() if source == "chips" else _act_placeholder_examples()
    for c in cmds:
        act = sim_intervene.run_intervene(c, _ALL_TOWNS)
        town = next(t for t in sorted(_ALL_TOWNS, key=len, reverse=True) if t in c)
        assert act["town"] == town, c
        if c.lower().startswith("avoid"):
            assert act == {"action": "avoid_area", "town": town, "count": 0}, c
        else:
            n = int(re.search(r"\d+", c).group())
            assert act == {"action": "demand_surge", "town": town, "count": n}, c


@pytest.mark.parametrize("text,expected", [
    ("Avoid 東區", {"action": "avoid_area", "town": "東區", "count": 0}),
    ("avoid 南區", {"action": "avoid_area", "town": "南區", "count": 0}),
    ("Avoid 安南區", {"action": "avoid_area", "town": "安南區", "count": 0}),  # must not match 南區 first
    ("Avoid the 北區 area", {"action": "avoid_area", "town": "北區", "count": 0}),
    ("Block 中西區", {"action": "avoid_area", "town": "中西區", "count": 0}),
    ("Send 300 vehicles from 永康區", {"action": "demand_surge", "town": "永康區", "count": 300}),
    ("send 50 cars from 善化區", {"action": "demand_surge", "town": "善化區", "count": 50}),
    ("Add 200 vehicles from 安平區", {"action": "demand_surge", "town": "安平區", "count": 200}),
    ("Surge 150 vehicles from 新市區", {"action": "demand_surge", "town": "新市區", "count": 150}),
])
def test_english_commands_with_chinese_districts_parse_without_llm(monkeypatch, text, expected):
    _no_llm(monkeypatch)
    assert sim_intervene.run_intervene(text, _ALL_TOWNS) == expected


# The frontend offers only interventions that take effect on UXsim. There avoid_area is recorded but does
# not change routing (see uxsim_engine.apply_intervention), so avoid examples and a clear button are left out.

_INDEX_HTML = (_ROOT / "simulation_web" / "frontend" / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("source", ["chips", "placeholder"])
def test_frontend_examples_only_working_surge(monkeypatch, source):
    _no_llm(monkeypatch)
    cmds = _act_chip_commands() if source == "chips" else _act_placeholder_examples()
    for c in cmds:
        assert sim_intervene.run_intervene(c, _ALL_TOWNS)["action"] == "demand_surge", c


def test_frontend_act_chip_labels_have_no_avoid():
    line = next(ln for ln in _SIM_JS.splitlines() if ln.strip().startswith("act: ["))
    assert "avoid" not in line.lower(), line


def test_frontend_act_hint_mentions_only_surge():
    hint = re.search(r'\? "(Intervention:[^"]+)"', _SIM_JS).group(1)
    assert "avoid" not in hint.lower(), hint
    assert "vehicles" in hint, hint


def test_frontend_has_no_clear_intervention_button():
    assert "btn-clear-intervene" not in _INDEX_HTML


def test_no_match_reply_suggests_only_surge():
    ws_src = (_ROOT / "src" / "llm_abm_simulator" / "web" / "websocket.py").read_text(encoding="utf-8")
    line = next(ln for ln in ws_src.splitlines() if "No actionable intervention matched" in ln)
    assert "avoid" not in line.lower(), line
