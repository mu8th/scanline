"""The bundled programs: each compiles every way and draws what the interpreter draws."""

from __future__ import annotations

import pytest

import scanline
from scanline.api import GALLERY_ORDER, gallery_programs
from scanline.compiler import Options, compile_checked
from scanline.host import Frame
from scanline.interp import Interpreter

PROGRAMS = {program["id"]: program for program in gallery_programs()}


def test_the_gallery_is_complete_and_described():
    assert tuple(PROGRAMS) == GALLERY_ORDER
    for program in PROGRAMS.values():
        assert program["title"] and program["title"] != program["id"]
        assert program["about"].endswith(".") and len(program["about"]) < 120


@pytest.mark.parametrize("name", GALLERY_ORDER)
def test_each_program_compiles_and_declares_sensible_params(name):
    checked = scanline.frontend(PROGRAMS[name]["source"], f"{name}.sl")
    for uniform in checked.uniforms:
        if uniform.ty.name in ("f32", "i32"):
            assert uniform.lo is not None, f"{name}: param {uniform.name} needs a range"
    for options in (Options.none(), Options(), Options(simd=True)):
        compiled = compile_checked(checked, options)
        assert compiled.wasm[:4] == b"\x00asm"
        assert compiled.ms < 5000


@pytest.mark.parametrize("name", GALLERY_ORDER)
def test_each_build_matches_the_interpreter(name):
    pytest.importorskip("wasmtime")
    from scanline.runtime import Runner

    checked = scanline.frontend(PROGRAMS[name]["source"], f"{name}.sl")
    # A small frame: the interpreter is the slow side of this comparison.
    frame = Frame(checked, 16, 9, time=1.25, mouse=(0.3, 0.1))
    expected = Interpreter(checked, frame).render()
    assert len(set(expected[i:i + 4] for i in range(0, len(expected), 4))) > 4, \
        "the frame should not be one flat color"
    for label, options in (("unoptimized", Options.none()), ("optimized", Options()),
                           ("SIMD", Options(simd=True)),
                           ("SIMD unoptimized", Options.none(simd=True))):
        assert Runner(compile_checked(checked, options)).render(frame) == expected, label
