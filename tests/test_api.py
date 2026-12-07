"""The JSON API: what a web page asks of the compiler, and what it may not ask."""

from __future__ import annotations

import base64
import json

import pytest

from scanline import api

from .programs import PROGRAMS

RINGS = PROGRAMS["rings"]


def call(command: str, **request) -> dict:
    return json.loads(api.handle(command, json.dumps(request)))


def test_gallery_describes_the_programs_and_the_switches():
    data = call("gallery")
    assert [p["id"] for p in data["programs"]] == list(api.GALLERY_ORDER)
    assert {note["key"] for note in data["options"]} == set(data["defaults"])
    assert data["defaults"]["simd"] is False and data["defaults"]["inline"] is True
    assert data["format"] == api.FORMAT_VERSION


def test_compile_returns_a_module_and_the_record_of_the_passes():
    data = call("compile", source=RINGS)
    assert data["ok"] and data["cached"] is False
    module = base64.b64decode(data["wasm"])
    assert module[:4] == b"\x00asm" and len(module) == data["bytes"] == data["stages"]["wasm_bytes"]
    assert data["uniforms"] == [{"name": "speed", "type": "f32", "slot": 16, "default": [1.0],
                                 "min": 0.0, "max": 4.0}]
    assert data["passes"][0]["name"] == "inline"
    assert data["stages"]["instructions_lowered"] == data["passes"][0]["before"]
    plain = call("compile", source=RINGS, options={key: False for key in data["options"]})
    assert plain["passes"] == []
    assert plain["stages"]["instructions_final"] == plain["stages"]["instructions_lowered"] > 50
    assert "ir" not in data and "wat" not in data
    assert call("compile", source=RINGS)["cached"] is True


def test_explain_adds_the_listings():
    data = call("compile", source=RINGS, explain=True, options={"simd": True})
    assert data["simd"] and data["options"]["inline"]
    assert data["ir_lowered"].startswith("fn render(y0: i32, y1: i32)")
    assert "f32x4" in data["ir"] and "f32x4.mul" in data["wat"]
    assert any(p["name"] == "vectorize" for p in data["passes"])


def test_built_serves_a_gallery_program_ready_to_draw():
    data = call("built", program="plasma", simd=False)
    assert data["ok"] and data["id"] == "plasma" and not data["simd"]
    assert data["title"] == "Plasma" and "fn pixel" in data["source"]
    assert call("built", program="plasma")["simd"] is True
    assert "no bundled program" in call("built", program="nope")["error"]


def test_a_program_that_does_not_compile_is_an_answer_not_a_failure():
    data = call("compile", source=RINGS.replace("length(p)", "length(p"))
    assert data["ok"] is False and set(data) == {"ok", "error", "cached"}
    error = data["error"]
    assert error["line"] == 4 and error["message"].startswith("expected `)`")
    assert error["start"] < error["end"]
    too_big = call("compile", source="fn pixel(p: vec2) -> vec3 { var s = 0.0; "
                   + "for a in 0..16 { for b in 0..16 { for c in 0..16 { for d in 0..16 { "
                   + "s += sin(p.x + s); } } } } vec3(s) }")
    assert too_big["ok"]  # nested loops are simply not unrolled past the budget


def test_check_returns_the_interpreters_bytes():
    data = call("check", source=RINGS, width=32, height=18, time=0.5, mouse=[0.1, 0.2],
                params={"speed": 2.0}, pixels=[[0, 0], [16, 9], [31, 17]])
    assert data["ok"] and data["complete"] and len(data["pixels"]) == 3
    assert all(len(pixel) == 4 and pixel[3] == 255 for pixel in data["pixels"])
    assert data["steps"] <= data["budget"]


def test_check_stops_at_its_budget_and_says_how_far_it_got():
    spin = ("fn pixel(p: vec2) -> vec3 { var s = 0.0; var n = 0; "
            "while n < 30000 { s += 0.001; n += 1; } vec3(s) }")
    data = call("check", source=spin, width=8, height=8, pixels=[[x, 0] for x in range(8)])
    assert data["ok"] and data["complete"] is False
    assert 0 < len(data["pixels"]) < 8


@pytest.mark.parametrize(("command", "request_", "message"), [
    ("compile", {}, "'source' must be a string"),
    ("compile", {"source": 7}, "'source' must be a string"),
    ("compile", {"source": RINGS, "extra": 1}, "unknown field 'extra'"),
    ("compile", {"source": RINGS, "options": {"turbo": True}}, "unknown option 'turbo'"),
    ("compile", {"source": RINGS, "options": {"simd": "yes"}}, "must be true or false"),
    ("compile", {"source": RINGS, "options": {"simd": True, "inline": False}},
     "simd needs inline"),
    ("compile", {"source": "x" * 70_000}, "the limit is 64,000"),
    ("check", {"source": RINGS, "width": 0, "height": 4, "pixels": [[0, 0]]}, "between 1 and"),
    ("check", {"source": RINGS, "width": 4, "height": 4, "pixels": []}, "between 1 and 64"),
    ("check", {"source": RINGS, "width": 4, "height": 4, "pixels": [[4, 0]]}, "inside the frame"),
    ("check", {"source": RINGS, "width": 4, "height": 4, "pixels": [[0, 0]],
               "params": {"nope": 1}}, "no param named 'nope'"),
    ("check", {"source": RINGS, "width": 4, "height": 4, "pixels": [[0, 0]],
               "time": float("inf")}, None),
    ("nope", {}, "unknown command 'nope'"),
])
def test_malformed_requests_are_refused_with_a_reason(command, request_, message):
    if message is None:   # JSON cannot carry infinity; the request never parses
        raw = api.handle(command, '{"source": "", "time": Infinity}')
        assert "error" in json.loads(raw)
        return
    answer = json.loads(api.handle(command, json.dumps(request_)))
    assert list(answer) == ["error"] and message in answer["error"]


def test_bad_json_is_refused_too():
    answer = json.loads(api.handle("compile", "{not json"))
    assert answer["error"] == "the request is not valid JSON"
    assert "must be a JSON object" in json.loads(api.handle("compile", "[1, 2]"))["error"]
