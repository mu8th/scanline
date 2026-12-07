"""The command line.

    scanline render  program.sl -o frame.png --size 960x540 --simd
    scanline compile program.sl -o program.wasm --simd --stats
    scanline check   program.sl
    scanline fuzz    --count 500
    scanline bench
    scanline gallery

``render`` draws a frame, with the reference interpreter or with the compiled
module under wasmtime. ``compile`` writes the module, or prints its text or
its IR. ``check`` is the project's claim as a command: it compiles the program
every way the compiler can and confirms each build draws, byte for byte, what
the interpreter draws. ``fuzz`` does the same for programs nobody wrote: it
generates them at random, as many as asked for.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

from . import CompileError, Source, __version__, frontend, png
from .compiler import Options, compile_checked
from .host import Frame
from .interp import Interpreter


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = text.lower().split("x")
        return int(width), int(height)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "a size is written WIDTHxHEIGHT, such as 640x360") from None


def _halton(index: int, base: int) -> float:
    """The ``index``-th point of a low-discrepancy sequence in [0, 1)."""
    result, fraction = 0.0, 1.0
    while index > 0:
        fraction /= base
        result += fraction * (index % base)
        index //= base
    return result


def _pair(text: str) -> tuple[float, float]:
    try:
        x, y = text.split(",")
        return float(x), float(y)
    except ValueError:
        raise argparse.ArgumentTypeError("write two numbers as X,Y") from None


def _params(pairs: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        if not value:
            raise SystemExit(f"--param takes name=value, got {pair!r}")
        parts = [float(v) for v in value.split(",")]
        out[name] = parts[0] if len(parts) == 1 else tuple(parts)
    return out


def _options(args: argparse.Namespace) -> Options:
    if args.O0:
        return Options.none(simd=args.simd)
    return Options(simd=args.simd)


def _load(path: str):
    text = Path(path).read_text(encoding="utf-8")
    try:
        return frontend(text, path)
    except CompileError as error:
        raise SystemExit(error.render(Source(text, path))) from None


#: The builds `check` compares against the interpreter.
CONFIGURATIONS: dict[str, Options] = {
    "unoptimized": Options.none(),
    "optimized": Options(),
    "optimized, no inlining": Options(inline=False),
    "SIMD, unoptimized": Options.none(simd=True),
    "SIMD, optimized": Options(simd=True),
}


def cmd_render(args: argparse.Namespace) -> int:
    checked = _load(args.program)
    width, height = args.size
    params = _params(args.param)
    frame = Frame(checked, width, height, time=args.time, mouse=args.mouse, params=params)
    start = perf_counter()
    if args.engine == "interp":
        pixels = Interpreter(checked, frame).render()
    else:
        from .runtime import Runner

        if args.simd and width % 4:
            raise SystemExit("with --simd the width must be a multiple of 4")
        runner = Runner(compile_checked(checked, _options(args)))
        if args.samples == 1:
            pixels = runner.render(frame)
        else:
            # Anti-aliasing by accumulation: draw the frame several times, each
            # shifted by a different fraction of a pixel, and average.
            total = [0] * (width * height * 4)
            for sample in range(args.samples):
                jitter = (_halton(sample + 1, 2) - 0.5, _halton(sample + 1, 3) - 0.5)
                shifted = Frame(checked, width, height, time=args.time, mouse=args.mouse,
                                jitter=jitter, params=params)
                for index, byte in enumerate(runner.render(shifted)):
                    total[index] += byte
            half = args.samples // 2
            pixels = bytes((value + half) // args.samples for value in total)
    elapsed = (perf_counter() - start) * 1e3
    Path(args.output).write_bytes(png.encode(width, height, pixels))
    print(f"{args.output}: {width}x{height} in {elapsed:,.0f} ms ({args.engine})")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    checked = _load(args.program)
    try:
        compiled = compile_checked(checked, _options(args))
    except CompileError as error:
        raise SystemExit(f"error: {error.message}") from None
    if args.wat:
        print(compiled.wat())
    elif args.ir:
        print(compiled.ir_text())
    if args.output:
        Path(args.output).write_bytes(compiled.wasm)
    if args.stats or not (args.wat or args.ir or args.output):
        print(f"{args.program}: {len(compiled.wasm):,} bytes of WebAssembly "
              f"in {compiled.ms:.0f} ms", file=sys.stderr)
        for record in compiled.passes:
            print(f"  {record.name:<15} {record.before:>6} -> {record.after:<6} instructions"
                  f"  {record.ms:6.1f} ms", file=sys.stderr)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from .runtime import Runner

    checked = _load(args.program)
    width, height = args.size
    if width % 4:
        raise SystemExit("the width must be a multiple of 4 (the SIMD builds draw 4 at a time)")
    frame = Frame(checked, width, height, time=args.time, mouse=args.mouse,
                  params=_params(args.param))
    start = perf_counter()
    reference = Interpreter(checked, frame).render()
    print(f"reference interpreter: {width}x{height}, {len(reference):,} bytes "
          f"in {(perf_counter() - start) * 1e3:,.0f} ms")
    failures = 0
    for label, options in CONFIGURATIONS.items():
        compiled = compile_checked(checked, options)
        runner = Runner(compiled)
        start = perf_counter()
        got = runner.render(frame)
        elapsed = (perf_counter() - start) * 1e3
        same = got == reference
        failures += not same
        differing = sum(1 for i in range(0, len(got), 4) if got[i:i + 4] != reference[i:i + 4])
        verdict = "identical" if same else f"DIFFERS in {differing:,} pixels"
        print(f"  {label:<24} {len(compiled.wasm):>7,} bytes  {elapsed:8.2f} ms  {verdict}")
    print("every build matches the interpreter bit for bit" if not failures
          else f"{failures} build(s) differ from the interpreter")
    return 1 if failures else 0


def cmd_fuzz(args: argparse.Namespace) -> int:
    from . import fuzz

    if args.show is not None:
        print(fuzz.generate(args.show))
        return 0
    start = perf_counter()
    for seed in range(args.start, args.start + args.count):
        mismatch = fuzz.check_seed(seed)
        if mismatch is not None:
            print(mismatch.describe())
            return 1
        done = seed - args.start + 1
        if done % 50 == 0 or done == args.count:
            print(f"  {done:>6,} programs, {len(fuzz.BUILDS)} builds each: all identical "
                  f"({perf_counter() - start:.0f} s)")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Time three builds of each program on one thread; report the best frame."""
    from .api import gallery_programs
    from .runtime import Runner

    width, height = args.size
    if width % 4:
        raise SystemExit("the width must be a multiple of 4")
    builds = {"as written": Options.none(), "optimized": Options(), "SIMD": Options(simd=True)}
    wanted = set(args.programs)
    programs = [p for p in gallery_programs() if not wanted or p["id"] in wanted]
    print(f"{width}x{height}, one thread, best of {args.frames} frames, in milliseconds")
    print(f"  {'program':<12}" + "".join(f"{label:>13}" for label in builds) + "   speedup")
    for program in programs:
        checked = frontend(program["source"], program["id"])
        frame = Frame(checked, width, height, time=1.0)
        times = []
        for options in builds.values():
            runner = Runner(compile_checked(checked, options))
            runner.render(frame, 0, 4)  # the first call pays for wasmtime's own compile
            best = float("inf")
            for _ in range(args.frames):
                start = perf_counter()
                runner.render(frame)
                best = min(best, perf_counter() - start)
            times.append(best * 1e3)
        print(f"  {program['id']:<12}" + "".join(f"{t:>13.1f}" for t in times)
              + f"   {times[0] / times[-1]:.1f}x")
    return 0


def cmd_gallery(args: argparse.Namespace) -> int:
    from .api import gallery_programs

    for program in gallery_programs():
        print(f"{program['id']:<14} {program['title']}: {program['about']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scanline", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=f"scanline {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    def frame_arguments(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--size", type=_size, default=(320, 180), metavar="WxH")
        sub.add_argument("--time", type=float, default=0.0, help="the value of `time`, in seconds")
        sub.add_argument("--mouse", type=_pair, default=(0.0, 0.0), metavar="X,Y",
                         help="the value of `mouse`")
        sub.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                         help="set a param (a vec3 as r,g,b); may be repeated")

    def build_arguments(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--simd", action="store_true", help="four pixels per instruction")
        sub.add_argument("-O0", action="store_true", help="no optimization")

    render = commands.add_parser("render", help="draw a frame to a PNG")
    render.add_argument("program")
    render.add_argument("-o", "--output", default="frame.png")
    render.add_argument("--engine", choices=("wasm", "interp"), default="wasm")
    render.add_argument("--samples", type=int, default=1, metavar="N",
                        help="average N sub-pixel-shifted frames (anti-aliasing)")
    frame_arguments(render)
    build_arguments(render)
    render.set_defaults(run=cmd_render)

    compile_ = commands.add_parser("compile", help="compile to WebAssembly")
    compile_.add_argument("program")
    compile_.add_argument("-o", "--output")
    compile_.add_argument("--wat", action="store_true", help="print the module as text")
    compile_.add_argument("--ir", action="store_true", help="print the optimized IR")
    compile_.add_argument("--stats", action="store_true", help="print what each pass did")
    build_arguments(compile_)
    compile_.set_defaults(run=cmd_compile)

    check = commands.add_parser("check", help="compare every build with the interpreter")
    check.add_argument("program")
    frame_arguments(check)
    check.set_defaults(run=cmd_check, size=(64, 36))

    fuzz = commands.add_parser("fuzz", help="compare every build on random programs")
    fuzz.add_argument("--count", type=int, default=200, help="how many programs")
    fuzz.add_argument("--start", type=int, default=0, help="the first seed")
    fuzz.add_argument("--show", type=int, metavar="SEED", help="print one seed's program")
    fuzz.set_defaults(run=cmd_fuzz)

    bench = commands.add_parser("bench", help="time the bundled programs under wasmtime")
    bench.add_argument("programs", nargs="*", help="which programs (default: all)")
    bench.add_argument("--size", type=_size, default=(480, 270), metavar="WxH")
    bench.add_argument("--frames", type=int, default=12)
    bench.set_defaults(run=cmd_bench)

    gallery = commands.add_parser("gallery", help="list the bundled programs")
    gallery.set_defaults(run=cmd_gallery)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
