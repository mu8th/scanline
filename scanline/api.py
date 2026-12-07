"""The JSON API: what a web page asks of ScanLine.

A page that lets visitors edit a program needs three things from the compiler,
and each is a function here that takes a request decoded from JSON and returns
a dict :func:`json.dumps` accepts. :func:`handle` puts them behind one call
that takes a string and returns one.

===========  ==============================================================
``gallery``  the bundled programs, and the switches the compiler has
``built``    one bundled program, compiled: what a page needs to draw it
``compile``  program text in; a WebAssembly module (base64) and a record of
             what each pass did out. With ``explain``, the IR and the
             module's text as well
``check``    the reference interpreter's bytes for a handful of pixels, so
             the page can hold its own WebAssembly output to them
===========  ==============================================================

The compiled code never runs here. It runs in the visitor's browser, on their
processor, which is what makes it reasonable to offer on a small server: a
compilation costs tens of milliseconds, and the frames cost this machine
nothing.

Requests come from the internet, so every field is checked before anything
runs, and every cost is bounded: the length of a program, the size it may grow
to under inlining and unrolling, the time a compilation may take, and the
number of steps the interpreter may spend on a ``check``. A request that fails
a check raises ``ValueError`` and comes back as ``{"error": ...}``. A program
that does not compile is not an error of the request: it comes back as
``{"ok": false, "error": {...}}`` with the place and a hint, because a page
with an editor sends half-typed programs all day.
"""

from __future__ import annotations

import base64
import json
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from . import CompileError, Source, __version__, frontend
from .compiler import Options, compile_checked
from .host import Frame
from .interp import BudgetExceeded, Interpreter
from .lexer import MAX_SOURCE_CHARS, tokenize

#: Version of the response format. It changes when a field changes meaning.
FORMAT_VERSION = 1
#: Pixels one ``check`` may ask for.
MAX_CHECK_PIXELS = 64
#: Interpreter steps one ``check`` may spend (about a second of pure Python).
CHECK_BUDGET = 700_000
#: Longest listing (IR or module text) returned by ``explain``, in characters.
MAX_LISTING = 300_000
#: Largest frame a ``check`` may describe.
MAX_DIMENSION = 8192
#: Compilations remembered. The gallery's programs are compiled once, not per visitor.
CACHE_ENTRIES = 96

GALLERY_DIR = Path(__file__).with_name("gallery")
#: The gallery, in the order it is shown.
GALLERY_ORDER = ("blackhole", "julia", "contours", "orbs", "plasma")

#: The compiler's switches, described for a control panel.
OPTION_NOTES = [
    {"key": "inline", "label": "Inline calls",
     "about": "Replace each call with the body of the function it calls."},
    {"key": "simplify", "label": "Fold and reuse",
     "about": "Compute constants now, apply exact identities, reuse repeated work."},
    {"key": "unroll", "label": "Unroll fixed loops",
     "about": "Turn a loop that runs a known number of times into that many copies."},
    {"key": "licm", "label": "Hoist out of loops",
     "about": "Compute once per frame or per row what does not change per pixel."},
    {"key": "if_convert", "label": "Branches to selects",
     "about": "Replace tiny if/else pairs with a conditional move."},
    {"key": "dce", "label": "Remove dead code",
     "about": "Drop computations whose result is never used."},
    {"key": "trees", "label": "Stack expressions",
     "about": "Keep single-use values on the stack instead of in locals."},
    {"key": "simd", "label": "SIMD, 4 pixels at once",
     "about": "Vectorize the program so each instruction computes four pixels."},
]


def _fail(message: str) -> NoReturn:
    raise ValueError(message)


def _text(request: dict, key: str, limit: int) -> str:
    value = request.get(key)
    if not isinstance(value, str):
        _fail(f"{key!r} must be a string")
    if len(value) > limit:
        _fail(f"{key!r} is {len(value):,} characters; the limit is {limit:,}")
    return value


def _integer(request: dict, key: str, low: int, high: int, default: int | None = None) -> int:
    value = request.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{key!r} must be a whole number")
    if not low <= value <= high:
        _fail(f"{key!r} must be between {low} and {high}")
    return value


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail(f"{what} must be a number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        _fail(f"{what} must be finite")
    return number


def _only(request: dict, allowed: tuple[str, ...]) -> None:
    if not isinstance(request, dict):
        _fail("the request must be a JSON object")
    extra = sorted(set(request) - set(allowed))
    if extra:
        _fail(f"unknown field {extra[0]!r}")


# ── gallery ──────────────────────────────────────────────────────────────────


def gallery_programs() -> list[dict[str, str]]:
    """The bundled programs. Each file starts with ``// title:`` and ``// about:`` lines."""
    programs = []
    for name in GALLERY_ORDER:
        path = GALLERY_DIR / f"{name}.sl"
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        meta = {"title": name, "about": ""}
        for line in source.splitlines():
            if not line.startswith("//"):
                break
            key, _, value = line[2:].partition(":")
            if key.strip() in meta and value.strip():
                meta[key.strip()] = value.strip()
        programs.append({"id": name, "title": meta["title"], "about": meta["about"],
                         "source": source})
    return programs


def gallery(request: dict) -> dict:
    _only(request, ())
    return {
        "version": __version__,
        "format": FORMAT_VERSION,
        "programs": gallery_programs(),
        "options": OPTION_NOTES,
        "defaults": Options().to_dict(),
        "limits": {"source_chars": MAX_SOURCE_CHARS, "check_pixels": MAX_CHECK_PIXELS},
    }


# ── compile ──────────────────────────────────────────────────────────────────

_cache: OrderedDict[tuple, dict] = OrderedDict()


def _clip(text: str) -> str:
    if len(text) <= MAX_LISTING:
        return text
    return text[:MAX_LISTING] + f"\n... ({len(text) - MAX_LISTING:,} more characters)"


def compile_(request: dict) -> dict:
    _only(request, ("source", "options", "explain"))
    source = _text(request, "source", MAX_SOURCE_CHARS)
    raw = request.get("options") or {}
    if not isinstance(raw, dict):
        _fail("'options' must be an object")
    options = Options.from_dict({**Options().to_dict(), **raw})
    explain = request.get("explain", False)
    if not isinstance(explain, bool):
        _fail("'explain' must be true or false")

    key = (source, tuple(sorted(options.to_dict().items())), explain)
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return {**hit, "cached": True}

    try:
        checked = frontend(source, "program.sl")
        compiled = compile_checked(checked, options)
    except CompileError as error:
        response: dict[str, Any] = {"ok": False, "error": error.located(Source(source))}
    else:
        final = compiled.passes[-1].after if compiled.passes else 0
        first = compiled.passes[0].before if compiled.passes else final
        response = {
            "ok": True,
            "wasm": base64.b64encode(compiled.wasm).decode("ascii"),
            "bytes": len(compiled.wasm),
            "simd": options.simd,
            "options": options.to_dict(),
            "uniforms": [uniform.to_dict() for uniform in compiled.uniforms],
            "passes": [record.to_dict() for record in compiled.passes],
            "stages": {
                "characters": len(source),
                "tokens": len(tokenize(Source(source))) - 1,
                "functions": len(checked.program.functions),
                "instructions_lowered": first,
                "instructions_final": final,
                "wasm_bytes": len(compiled.wasm),
            },
            "ms": round(compiled.ms, 2),
        }
        if explain:
            response["ir_lowered"] = _clip(compiled.ir_initial)
            response["ir"] = _clip(compiled.ir_text())
            response["wat"] = _clip(compiled.wat())
    _cache[key] = response
    while len(_cache) > CACHE_ENTRIES:
        _cache.popitem(last=False)
    return {**response, "cached": False}


def built(request: dict) -> dict:
    """A bundled program, compiled with every optimization: one request, ready to draw."""
    _only(request, ("program", "simd"))
    name = request.get("program")
    simd = request.get("simd", True)
    if not isinstance(simd, bool):
        _fail("'simd' must be true or false")
    for program in gallery_programs():
        if program["id"] == name:
            answer = compile_({"source": program["source"], "options": {"simd": simd}})
            return {**answer, "id": program["id"], "title": program["title"],
                    "about": program["about"], "source": program["source"]}
    _fail(f"there is no bundled program named {name!r}")


# ── check ────────────────────────────────────────────────────────────────────


def check(request: dict) -> dict:
    """What the reference interpreter draws at a few pixels of a frame."""
    _only(request, ("source", "width", "height", "time", "mouse", "jitter", "params", "pixels"))
    source = _text(request, "source", MAX_SOURCE_CHARS)
    width = _integer(request, "width", 1, MAX_DIMENSION)
    height = _integer(request, "height", 1, MAX_DIMENSION)
    time = _number(request.get("time", 0), "'time'")
    pairs = {}
    for key in ("mouse", "jitter"):
        value = request.get(key, [0, 0])
        if not isinstance(value, list) or len(value) != 2:
            _fail(f"{key!r} must be a list of two numbers")
        pairs[key] = (_number(value[0], f"{key!r}"), _number(value[1], f"{key!r}"))
    pixels = request.get("pixels")
    if not isinstance(pixels, list) or not 1 <= len(pixels) <= MAX_CHECK_PIXELS:
        _fail(f"'pixels' must list between 1 and {MAX_CHECK_PIXELS} [x, y] pairs")
    points = []
    for pixel in pixels:
        if (not isinstance(pixel, list) or len(pixel) != 2
                or any(isinstance(c, bool) or not isinstance(c, int) for c in pixel)
                or not (0 <= pixel[0] < width and 0 <= pixel[1] < height)):
            _fail("each pixel must be [x, y], inside the frame")
        points.append((pixel[0], pixel[1]))
    raw_params = request.get("params") or {}
    if not isinstance(raw_params, dict):
        _fail("'params' must be an object")

    try:
        checked = frontend(source, "program.sl")
    except CompileError as error:
        return {"ok": False, "error": error.located(Source(source))}
    params: dict[str, object] = {}
    known = {uniform.name: uniform for uniform in checked.uniforms}
    for name, value in raw_params.items():
        if name not in known:
            _fail(f"the program has no param named {name!r}")
        if isinstance(value, list):
            params[name] = tuple(_number(v, f"param {name!r}") for v in value)
        elif isinstance(value, bool):
            params[name] = value
        else:
            params[name] = _number(value, f"param {name!r}")
    frame = Frame(checked, width, height, time=time, mouse=pairs["mouse"],
                  jitter=pairs["jitter"], params=params)
    interpreter = Interpreter(checked, frame, budget=CHECK_BUDGET)
    answers: list[list[int]] = []
    complete = True
    for x, y in points:
        try:
            answers.append(list(interpreter.pixel(x, y)))
        except BudgetExceeded:
            complete = False
            break
    return {"ok": True, "pixels": answers, "complete": complete, "steps": interpreter.steps,
            "budget": CHECK_BUDGET}


# ── One entry point ──────────────────────────────────────────────────────────

COMMANDS: dict[str, Callable[[dict], dict]] = {
    "gallery": gallery,
    "built": built,
    "compile": compile_,
    "check": check,
}


def handle(command: str, payload: str) -> str:
    """Answer one request: a command name and a JSON object in, JSON out."""
    try:
        function = COMMANDS.get(command)
        if function is None:
            _fail(f"unknown command {command!r}")
        try:
            request = json.loads(payload) if payload else {}
        except json.JSONDecodeError:
            _fail("the request is not valid JSON")
        return json.dumps(function(request), allow_nan=False)
    except ValueError as error:
        return json.dumps({"error": str(error)})
