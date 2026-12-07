"""Random programs, every build, one right answer.

The seeds here are a sample; ``python -m scanline fuzz --count 5000`` is the
same check at any size. ``SCANLINE_SOAK=1`` makes this file run many more.
"""

from __future__ import annotations

import os

import pytest

import scanline
from scanline import fuzz

pytest.importorskip("wasmtime")

SEEDS = 1500 if os.environ.get("SCANLINE_SOAK") else 120
CHUNK = 20


def test_the_generator_is_deterministic_and_always_type_checks():
    assert fuzz.generate(42) == fuzz.generate(42)
    assert fuzz.generate(42) != fuzz.generate(43)
    for seed in range(300):
        scanline.frontend(fuzz.generate(seed))   # raises CompileError if the generator is wrong


def test_generated_programs_exercise_the_language():
    text = "\n".join(fuzz.generate(seed) for seed in range(200))
    for feature in ("while ", "for ", "break;", "if ", " else ", "var ", ">>>", "<<", "vec3(",
                    ".x", "mix(", "sin(", "f32(", "i32(", "+=", "&&", "fn fn"):
        assert feature in text, feature


@pytest.mark.parametrize("start", range(0, SEEDS, CHUNK))
def test_every_build_matches_the_interpreter(start):
    for seed in range(start, start + CHUNK):
        mismatch = fuzz.check_seed(seed)
        assert mismatch is None, mismatch.describe()
