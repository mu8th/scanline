"""The WebAssembly back end: the encoder's bytes, and the module's behaviour."""

from __future__ import annotations

import pytest

import scanline
from scanline.compiler import Options, compile_checked, compile_source
from scanline.wasm import encoder

from .programs import HEIGHT, PROGRAMS, WIDTH, reference

wasmtime = pytest.importorskip("wasmtime")

from scanline.runtime import Runner  # noqa: E402

#: Every switch on its own, and the combinations that matter.
CONFIGURATIONS: dict[str, Options] = {
    "nothing": Options.none(),
    "trees only": Options(inline=False, simplify=False, if_convert=False, unroll=False,
                          licm=False, dce=False),
    "no inlining": Options(inline=False),
    "everything": Options(),
    "no if-conversion": Options(if_convert=False),
    "no hoisting": Options(licm=False),
    "no unrolling": Options(unroll=False),
    "no simplify": Options(simplify=False),
    "no dead-code removal": Options(dce=False),
    "locals for everything": Options(trees=False),
    "simd, nothing else": Options.none(simd=True),
    "simd": Options(simd=True),
    "simd, no hoisting": Options(simd=True, licm=False),
    "simd, no unrolling": Options(simd=True, unroll=False),
    "simd, no simplify": Options(simd=True, simplify=False, if_convert=False),
}


def test_leb128():
    assert encoder.uleb(0) == b"\x00" and encoder.uleb(127) == b"\x7f"
    assert encoder.uleb(128) == b"\x80\x01" and encoder.uleb(624485) == b"\xe5\x8e\x26"
    assert encoder.sleb(0) == b"\x00" and encoder.sleb(-1) == b"\x7f"
    assert encoder.sleb(63) == b"\x3f" and encoder.sleb(64) == b"\xc0\x00"
    assert encoder.sleb(-64) == b"\x40" and encoder.sleb(-65) == b"\xbf\x7f"
    assert encoder.sleb(-123456) == b"\xc0\xbb\x78"
    assert encoder.sleb(-2147483648) == b"\x80\x80\x80\x80\x78"


def test_instruction_encoding():
    encode = encoder.encode_instruction
    assert encode(("f32.add",)) == b"\x92"
    assert encode(("local.get", 300)) == b"\x20\xac\x02"
    assert encode(("i32.const", -1)) == b"\x41\x7f"
    assert encode(("f32.const", 1.0)) == b"\x43\x00\x00\x80\x3f"
    assert encode(("if",)) == b"\x04\x40" and encode(("br_if", 1)) == b"\x0d\x01"
    assert encode(("i32.store", 2, 0)) == b"\x36\x02\x00"
    assert encode(("i32.trunc_sat_f32_s",)) == b"\xfc\x00"
    assert encode(("f32x4.mul",)) == b"\xfd\xe6\x01"            # SIMD opcodes are LEB128 too
    assert encode(("f32x4.extract_lane", 3)) == b"\xfd\x1f\x03"
    assert encode(("v128.const", "mask", (True, False, True, False))) == (
        b"\xfd\x0c" + b"\xff\xff\xff\xff\x00\x00\x00\x00" * 2)
    assert encode(("select_v128",)) == b"\x1c\x01\x7b"


def test_the_module_has_one_export_and_no_imports():
    compiled = compile_source(PROGRAMS["rings"])
    assert compiled.wasm[:8] == b"\x00asm\x01\x00\x00\x00"
    store = wasmtime.Store()
    module = wasmtime.Module(store.engine, compiled.wasm)
    assert [e.name for e in module.exports] == ["memory", "render"]
    assert list(module.imports) == []
    text = compiled.wat()
    assert text.startswith(
        '(module\n  (memory (export "memory") 1)\n  (func $render (export "render")')
    assert "f32.sqrt" in text and text.rstrip().endswith(")")


@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("label", CONFIGURATIONS)
def test_every_build_draws_what_the_interpreter_draws(name, label):
    checked, frame, expected = reference(PROGRAMS[name])
    compiled = compile_checked(checked, CONFIGURATIONS[label])
    runner = Runner(compiled)
    assert runner.render(frame) == expected
    # A band of the frame is the same bytes as that band of the whole frame.
    assert runner.render(frame, 3, 6) == expected[3 * WIDTH * 4:6 * WIDTH * 4]


def test_a_frame_too_large_for_the_first_page_grows_memory():
    checked, frame, expected = reference(PROGRAMS["rings"], width=200, height=120)
    assert len(expected) > 65536
    assert Runner(compile_checked(checked, Options(simd=True))).render(frame) == expected


def test_params_reach_the_program_through_the_uniform_block():
    source = """
    param level: f32 = 0.25 in 0.0..1.0;
    param steps: i32 = 2 in 0..9;
    param on: bool = false;
    param tone: vec3 = vec3(0.2, 0.4, 0.6);
    fn pixel(p: vec2) -> vec3 { if on { tone * f32(steps) * level } else { vec3(level) } }
    """
    for params in ({}, {"on": True}, {"on": True, "steps": 7, "level": 0.5,
                                      "tone": (1.0, 0.5, 0.25)}):
        checked, frame, expected = reference(source, params=params)
        for options in (Options(), Options(simd=True)):
            assert Runner(compile_checked(checked, options)).render(frame) == expected
    assert len(set(reference(source, params=p)[2] for p in ({}, {"level": 0.9}))) == 2


def test_optimizing_changes_the_code_not_the_meaning():
    checked, frame, expected = reference(PROGRAMS["noise"])
    plain = compile_checked(checked, Options.none())
    fast = compile_checked(checked, Options())
    assert plain.wasm != fast.wasm
    assert [record.name for record in plain.passes] == []
    names = [record.name for record in fast.passes]
    assert names[0] == "inline" and "unroll" in names and "licm" in names
    # The naive build keeps every function; the optimized one is a single loop.
    assert plain.wat().count("(func $") > 5 and fast.wat().count("(func $") == 1
    assert "call $" in plain.wat() and "call $" not in fast.wat()


def test_simd_needs_inlining_and_says_so():
    with pytest.raises(ValueError, match="simd needs inline"):
        Options.from_dict({"simd": True, "inline": False})
    with pytest.raises(ValueError, match="unknown option"):
        Options.from_dict({"fast_math": True})
    assert Options.none(simd=True).inline


def test_a_compile_error_reaches_the_caller_with_its_place():
    with pytest.raises(scanline.CompileError) as caught:
        compile_source("fn pixel(p: vec2) -> vec3 {\n  vec3(p.x +)\n}")
    assert caught.value.located(scanline.Source("fn pixel(p: vec2) -> vec3 {\n  vec3(p.x +)\n}"))[
        "line"] == 2
    assert HEIGHT  # (imported for the band test above)
