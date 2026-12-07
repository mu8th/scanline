"""The WebAssembly binary format, written by hand.

A ``.wasm`` file is a header and a handful of sections: the function
signatures, which signature each function has, the memory, the exports, and
the code. Everything is length-prefixed, and integers are LEB128: seven bits
per byte, the high bit saying "more follows". This file is the whole of it;
there is no assembler or toolkit underneath.

Instructions are kept as tuples, ``("f32.add",)`` or ``("local.get", 3)``,
until the last moment. The same list is encoded to bytes by :func:`encode`
and printed as text by :func:`listing`, so the text shown to a reader is, by
construction, the module that runs.
"""

from __future__ import annotations

from struct import pack, unpack

I32, F32, V128 = 0x7F, 0x7D, 0x7B
TYPE_NAMES = {I32: "i32", F32: "f32", V128: "v128"}

_SIMD = 0xFD

# mnemonic -> opcode bytes. Instructions with operands are listed here too and
# given their operands in `encode_instruction`.
OPCODES: dict[str, bytes] = {
    "block": b"\x02", "loop": b"\x03", "if": b"\x04", "else": b"\x05", "end": b"\x0b",
    "br": b"\x0c", "br_if": b"\x0d", "call": b"\x10", "select": b"\x1b", "select_v128": b"\x1c",
    "local.get": b"\x20", "local.set": b"\x21", "local.tee": b"\x22",
    "i32.load": b"\x28", "f32.load": b"\x2a", "i32.store": b"\x36",
    "i32.const": b"\x41", "f32.const": b"\x43",
    "i32.eqz": b"\x45", "i32.eq": b"\x46", "i32.ne": b"\x47",
    "i32.lt_s": b"\x48", "i32.gt_s": b"\x4a", "i32.le_s": b"\x4c", "i32.ge_s": b"\x4e",
    "f32.eq": b"\x5b", "f32.ne": b"\x5c", "f32.lt": b"\x5d", "f32.gt": b"\x5e",
    "f32.le": b"\x5f", "f32.ge": b"\x60",
    "i32.add": b"\x6a", "i32.sub": b"\x6b", "i32.mul": b"\x6c",
    "i32.and": b"\x71", "i32.or": b"\x72", "i32.xor": b"\x73",
    "i32.shl": b"\x74", "i32.shr_s": b"\x75", "i32.shr_u": b"\x76",
    "f32.abs": b"\x8b", "f32.neg": b"\x8c", "f32.ceil": b"\x8d", "f32.floor": b"\x8e",
    "f32.trunc": b"\x8f", "f32.nearest": b"\x90", "f32.sqrt": b"\x91",
    "f32.add": b"\x92", "f32.sub": b"\x93", "f32.mul": b"\x94", "f32.div": b"\x95",
    "f32.min": b"\x96", "f32.max": b"\x97",
    "f32.convert_i32_s": b"\xb2", "i32.reinterpret_f32": b"\xbc", "f32.reinterpret_i32": b"\xbe",
    "i32.trunc_sat_f32_s": b"\xfc\x00",
}

# The SIMD instructions used, by their number after the 0xFD prefix.
_SIMD_OPCODES: dict[str, int] = {
    "v128.store": 0x0B, "v128.const": 0x0C,
    "i32x4.splat": 0x11, "f32x4.splat": 0x13,
    "i32x4.extract_lane": 0x1B, "i32x4.replace_lane": 0x1C,
    "f32x4.extract_lane": 0x1F, "f32x4.replace_lane": 0x20,
    "i32x4.eq": 0x37, "i32x4.ne": 0x38, "i32x4.lt_s": 0x39, "i32x4.gt_s": 0x3B,
    "i32x4.le_s": 0x3D, "i32x4.ge_s": 0x3F,
    "f32x4.eq": 0x41, "f32x4.ne": 0x42, "f32x4.lt": 0x43, "f32x4.gt": 0x44,
    "f32x4.le": 0x45, "f32x4.ge": 0x46,
    "v128.not": 0x4D, "v128.and": 0x4E, "v128.or": 0x50, "v128.xor": 0x51,
    "v128.bitselect": 0x52, "v128.any_true": 0x53,
    "f32x4.ceil": 0x67, "f32x4.floor": 0x68, "f32x4.trunc": 0x69, "f32x4.nearest": 0x6A,
    "i32x4.abs": 0xA0, "i32x4.shl": 0xAB, "i32x4.shr_s": 0xAC, "i32x4.shr_u": 0xAD,
    "i32x4.add": 0xAE, "i32x4.sub": 0xB1, "i32x4.mul": 0xB5,
    "f32x4.abs": 0xE0, "f32x4.neg": 0xE1, "f32x4.sqrt": 0xE3,
    "f32x4.add": 0xE4, "f32x4.sub": 0xE5, "f32x4.mul": 0xE6, "f32x4.div": 0xE7,
    "f32x4.min": 0xE8, "f32x4.max": 0xE9,
    "i32x4.trunc_sat_f32x4_s": 0xF8, "f32x4.convert_i32x4_s": 0xFA,
}


def uleb(value: int) -> bytes:
    """An unsigned integer in LEB128."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def sleb(value: int) -> bytes:
    """A signed integer in LEB128."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7  # arithmetic shift: keeps the sign
        done = (value == 0 and not byte & 0x40) or (value == -1 and byte & 0x40)
        out.append(byte if done else byte | 0x80)
        if done:
            return bytes(out)


for _name, _number in _SIMD_OPCODES.items():
    OPCODES[_name] = bytes([_SIMD]) + uleb(_number)


def _vector(items: list[bytes]) -> bytes:
    return uleb(len(items)) + b"".join(items)


def _name(text: str) -> bytes:
    raw = text.encode("utf-8")
    return uleb(len(raw)) + raw


def _section(number: int, payload: bytes) -> bytes:
    return bytes([number]) + uleb(len(payload)) + payload


def v128_bytes(ty: str, lanes: tuple) -> bytes:
    """The 16 bytes of a four-lane constant. Mask lanes are all ones or all zeros."""
    if ty == "f32x4":
        return pack("<4f", *lanes)
    if ty == "mask":
        return pack("<4i", *[-1 if lane else 0 for lane in lanes])
    return pack("<4i", *lanes)


def encode_instruction(instr: tuple) -> bytes:
    name = instr[0]
    code = OPCODES[name]
    if name in ("block", "loop", "if"):
        return code + b"\x40"  # no block results: values leave regions through locals
    if name == "select_v128":
        return code + b"\x01" + bytes([V128])  # select with an explicit result type
    if len(instr) == 1:
        return code
    if name in ("local.get", "local.set", "local.tee", "br", "br_if", "call"):
        return code + uleb(instr[1])
    if name == "i32.const":
        return code + sleb(instr[1])
    if name == "f32.const":
        return code + pack("<f", instr[1])
    if name == "v128.const":
        return code + v128_bytes(instr[1], instr[2])
    if name in ("i32.load", "f32.load", "i32.store", "v128.store"):
        return code + uleb(instr[1]) + uleb(instr[2])  # log2(alignment), offset
    if name.endswith("_lane"):
        return code + bytes([instr[1]])
    raise AssertionError(name)  # pragma: no cover


def encode(instrs: list[tuple]) -> bytes:
    return b"".join(map(encode_instruction, instrs))


class Function:
    def __init__(self, name: str, params: list[int], results: list[int],
                 local_types: list[int], code: list[tuple], local_names: list[str]) -> None:
        self.name = name
        self.params = params
        self.results = results
        #: Types of the locals after the parameters, already grouped by type.
        self.local_types = local_types
        self.code = code
        #: A printable name for every local, parameters first.
        self.local_names = local_names


class Module:
    """A module with one memory, some functions, and ``render`` exported."""

    def __init__(self) -> None:
        self.functions: list[Function] = []
        self.exports: list[str] = []
        #: Initial memory size, in 64 KiB pages. The host grows it to fit a frame.
        self.pages = 1

    def add(self, function: Function, export: bool = False) -> int:
        self.functions.append(function)
        if export:
            self.exports.append(function.name)
        return len(self.functions) - 1

    def to_bytes(self) -> bytes:
        signatures: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        type_index: list[int] = []
        for fn in self.functions:
            signature = (tuple(fn.params), tuple(fn.results))
            if signature not in signatures:
                signatures.append(signature)
            type_index.append(signatures.index(signature))

        types = _vector([
            b"\x60" + _vector([bytes([t]) for t in params]) + _vector([bytes([t]) for t in results])
            for params, results in signatures
        ])
        functions = _vector([uleb(i) for i in type_index])
        memory = _vector([b"\x00" + uleb(self.pages)])
        exports = [_name("memory") + b"\x02" + uleb(0)]
        for index, fn in enumerate(self.functions):
            if fn.name in self.exports:
                exports.append(_name(fn.name) + b"\x00" + uleb(index))

        bodies = []
        for fn in self.functions:
            runs: list[tuple[int, int]] = []
            for ty in fn.local_types:
                if runs and runs[-1][1] == ty:
                    runs[-1] = (runs[-1][0] + 1, ty)
                else:
                    runs.append((1, ty))
            body = (_vector([uleb(count) + bytes([ty]) for count, ty in runs])
                    + encode(fn.code) + OPCODES["end"])
            bodies.append(uleb(len(body)) + body)

        # The "name" custom section: lets browser tools show function names.
        names = _vector([uleb(i) + _name(fn.name) for i, fn in enumerate(self.functions)])
        name_section = _name("name") + bytes([1]) + uleb(len(names)) + names

        return b"".join([
            b"\x00asm", pack("<I", 1),
            _section(1, types),
            _section(3, functions),
            _section(5, memory),
            _section(7, _vector(exports)),
            _section(10, _vector(bodies)),
            _section(0, name_section),
        ])


def listing(module: Module) -> str:
    """The module as text, in the linear style of the WebAssembly text format."""
    lines = ["(module", f'  (memory (export "memory") {module.pages})']
    for fn in module.functions:
        header = f"  (func ${fn.name}"
        if fn.name in module.exports:
            header += f' (export "{fn.name}")'
        for index, ty in enumerate(fn.params):
            header += f" (param ${fn.local_names[index]} {TYPE_NAMES[ty]})"
        if fn.results:
            header += " (result " + " ".join(TYPE_NAMES[t] for t in fn.results) + ")"
        lines.append(header)
        offset = len(fn.params)
        row: list[str] = []
        for index, ty in enumerate(fn.local_types):
            row.append(f"(local ${fn.local_names[offset + index]} {TYPE_NAMES[ty]})")
            if len(row) == 6:
                lines.append("    " + " ".join(row))
                row = []
        if row:
            lines.append("    " + " ".join(row))
        depth = 2
        for instr in fn.code:
            name = instr[0]
            if name in ("end", "else"):
                depth -= 1
            lines.append("  " * depth + _text(instr, fn, module))
            if name in ("block", "loop", "if", "else"):
                depth += 1
        lines.append("  )")
    lines.append(")")
    return "\n".join(lines)


def _text(instr: tuple, fn: Function, module: Module) -> str:
    name = instr[0]
    if len(instr) == 1:
        return "select" if name == "select_v128" else name
    if name in ("local.get", "local.set", "local.tee"):
        return f"{name} ${fn.local_names[instr[1]]}"
    if name == "call":
        return f"call ${module.functions[instr[1]].name}"
    if name == "f32.const":
        return f"f32.const {_float(instr[1])}"
    if name == "v128.const":
        ty, lanes = instr[1], instr[2]
        if ty == "f32x4":
            return "v128.const f32x4 " + " ".join(_float(lane) for lane in lanes)
        if ty == "mask":
            return "v128.const i32x4 " + " ".join("-1" if lane else "0" for lane in lanes)
        return "v128.const i32x4 " + " ".join(str(lane) for lane in lanes)
    if name in ("i32.load", "f32.load", "i32.store", "v128.store"):
        return f"{name} offset={instr[2]}" if instr[2] else name
    if name in ("block", "loop", "if"):
        return name
    return f"{name} {instr[1]}"


def _float(value: float) -> str:
    """The shortest decimal that names this 32-bit float exactly."""
    if value != value:
        return "nan"
    if value in (float("inf"), float("-inf")):
        return "inf" if value > 0 else "-inf"
    for digits in range(1, 10):
        text = f"{value:.{digits}g}"
        if unpack("<f", pack("<f", float(text)))[0] == value:
            break
    return text
