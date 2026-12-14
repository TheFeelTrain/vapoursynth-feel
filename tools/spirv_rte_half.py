#!/usr/bin/env python3
"""Declare round-to-nearest-even for the entry point's 16-bit conversions.

Usage: spirv_rte_half.py <module.spv> [<out.spv>]

glslc lowers `float16_t(v)` to a bare OpFConvert, and a driver may implement
that as a truncating conversion: NVIDIA's does, so half output lost its low bit
against every reference there. The choice is expressible in SPIR-V but not in
GLSL: the FPRoundingMode decoration only attaches to an OpStore object (most
sites pack the value first), while `OpExecutionMode RoundingModeRTE 16` applies
to the whole entry point. Both require shaderRoundingModeRTEFloat16.

A module with no f32 -> f16 conversion is left byte-identical, and one that
already carries both the capability and the mode is not patched twice.
"""

import struct
import sys

MAGIC = 0x07230203
OP_CAPABILITY = 17
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_F_CONVERT = 115
EXECUTION_MODE_ROUNDING_MODE_RTE = 4462
CAPABILITY_ROUNDING_MODE_RTE = 4467
HALF_WIDTH = 16


def _instructions(words):
    """Yield (word offset, opcode, operands) for every instruction."""
    offset = 5
    while offset < len(words):
        count = words[offset] >> 16
        if count == 0 or offset + count > len(words):
            raise SystemExit(f"malformed SPIR-V at word {offset}")
        yield offset, words[offset] & 0xFFFF, words[offset + 1 : offset + count]
        offset += count


def _instruction(opcode, *operands):
    return [opcode | ((len(operands) + 1) << 16), *operands]


def patch(words):
    """Return the patched module, or None when nothing needs to change."""
    floats = {}
    vectors = {}
    for _, opcode, ops in _instructions(words):
        if opcode == OP_TYPE_FLOAT:
            floats[ops[0]] = ops[1]
        elif opcode == OP_TYPE_VECTOR:
            vectors[ops[0]] = ops[1]

    def width(type_id):
        if type_id in floats:
            return floats[type_id]
        if type_id in vectors:
            return floats.get(vectors[type_id])
        return None

    entry = None
    last_capability = 0
    last_header = 0
    narrows = False
    has_capability = False
    has_mode = False
    for offset, opcode, ops in _instructions(words):
        if opcode == OP_CAPABILITY:
            if ops[0] == CAPABILITY_ROUNDING_MODE_RTE:
                has_capability = True
            last_capability = offset + (words[offset] >> 16)
        elif opcode == OP_ENTRY_POINT:
            entry = ops[1]
            last_header = offset + (words[offset] >> 16)
        elif opcode == OP_EXECUTION_MODE:
            if len(ops) > 2 and ops[1] == EXECUTION_MODE_ROUNDING_MODE_RTE and ops[2] == HALF_WIDTH:
                has_mode = True
            # Execution modes follow the entry points; keep the insert after both.
            if entry is not None:
                last_header = offset + (words[offset] >> 16)
        elif opcode == OP_F_CONVERT and width(ops[0]) == HALF_WIDTH:
            narrows = True

    if not narrows or (has_capability and has_mode):
        return None
    if entry is None or last_capability == 0:
        raise SystemExit("malformed SPIR-V: no entry point or capability section")

    patched = list(words)
    # Later offset first, so the earlier insertion cannot shift it.
    if not has_mode:
        patched[last_header:last_header] = _instruction(
            OP_EXECUTION_MODE, entry, EXECUTION_MODE_ROUNDING_MODE_RTE, HALF_WIDTH
        )
    if not has_capability:
        patched[last_capability:last_capability] = _instruction(
            OP_CAPABILITY, CAPABILITY_ROUNDING_MODE_RTE
        )
    return patched


def main(argv):
    if not argv:
        print("usage: spirv_rte_half.py <module.spv> [<out.spv>]", file=sys.stderr)
        return 2
    source = argv[0]
    target = argv[1] if len(argv) > 1 else source
    data = open(source, "rb").read()
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    if not words or words[0] != MAGIC:
        raise SystemExit(f"{source}: not a SPIR-V module")
    patched = patch(words)
    if patched is None:
        return 0
    open(target, "wb").write(struct.pack(f"<{len(patched)}I", *patched))
    print(f"{source}: half conversions declared round-to-nearest-even")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
