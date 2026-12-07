"""The command line."""

from __future__ import annotations

import pytest

from scanline import cli, png

from .programs import PROGRAMS


@pytest.fixture
def program(tmp_path):
    path = tmp_path / "rings.sl"
    path.write_text(PROGRAMS["rings"], encoding="utf-8")
    return str(path)


def test_compile_prints_what_each_pass_did(program, capsys):
    assert cli.main(["compile", program]) == 0
    report = capsys.readouterr().err
    assert "bytes of WebAssembly" in report and "inline" in report and "simplify" in report


def test_compile_writes_a_module_and_can_print_it(program, tmp_path, capsys):
    out = tmp_path / "rings.wasm"
    assert cli.main(["compile", program, "-o", str(out), "--simd", "--wat"]) == 0
    assert out.read_bytes()[:4] == b"\x00asm"
    listing = capsys.readouterr().out
    assert listing.startswith("(module") and "f32x4" in listing
    assert cli.main(["compile", program, "--ir", "-O0"]) == 0
    assert "call sin" in capsys.readouterr().out


def test_render_writes_a_png_with_either_engine(program, tmp_path, capsys):
    pytest.importorskip("wasmtime")
    fast, slow = tmp_path / "fast.png", tmp_path / "slow.png"
    assert cli.main(["render", program, "-o", str(fast), "--size", "32x20", "--simd",
                     "--time", "0.5", "--param", "speed=2"]) == 0
    assert cli.main(["render", program, "-o", str(slow), "--size", "32x20", "--engine", "interp",
                     "--time", "0.5", "--param", "speed=2"]) == 0
    assert fast.read_bytes() == slow.read_bytes()
    assert fast.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "32x20" in capsys.readouterr().out
    smooth = tmp_path / "smooth.png"
    assert cli.main(["render", program, "-o", str(smooth), "--size", "32x20",
                     "--samples", "4"]) == 0
    assert smooth.read_bytes() != fast.read_bytes()


def test_check_compares_every_build(program, capsys):
    pytest.importorskip("wasmtime")
    assert cli.main(["check", program, "--size", "16x8"]) == 0
    report = capsys.readouterr().out
    assert report.count("identical") == len(cli.CONFIGURATIONS)
    assert "every build matches the interpreter bit for bit" in report


def test_fuzz_and_gallery(capsys):
    pytest.importorskip("wasmtime")
    assert cli.main(["fuzz", "--count", "3", "--start", "900"]) == 0
    assert "all identical" in capsys.readouterr().out
    assert cli.main(["fuzz", "--show", "5"]) == 0
    assert "fn pixel(p: vec2) -> vec3" in capsys.readouterr().out
    assert cli.main(["gallery"]) == 0
    assert "blackhole" in capsys.readouterr().out


def test_a_bad_program_is_reported_with_its_line(tmp_path):
    path = tmp_path / "bad.sl"
    path.write_text("fn pixel(p: vec2) -> vec3 {\n    vec3(q)\n}\n", encoding="utf-8")
    with pytest.raises(SystemExit) as caught:
        cli.main(["compile", str(path)])
    message = str(caught.value)
    assert "bad.sl:2:10: error: `q` is not defined" in message and "^" in message


def test_png_writer_round_trips_the_header():
    data = png.encode(2, 1, bytes([255, 0, 0, 255, 0, 255, 0, 255]))
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    assert int.from_bytes(data[16:20], "big") == 2 and int.from_bytes(data[20:24], "big") == 1
    with pytest.raises(ValueError):
        png.encode(2, 2, b"\x00" * 4)
