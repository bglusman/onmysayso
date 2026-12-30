"""A QR code for a short link: byte mode, versions 1 to 10, error correction M. Made here so that no code leaves the house to be
drawn, and no library is needed for it. After ISO/IEC 18004."""

from __future__ import annotations

# version -> (error correction bytes per block, data bytes of each block), level M
_BLOCKS: dict[int, tuple[int, tuple[int, ...]]] = {
    1: (10, (16,)), 2: (16, (28,)), 3: (26, (44,)), 4: (18, (32, 32)), 5: (24, (43, 43)), 6: (16, (27,) * 4), 7: (18, (31,) * 4),
    8: (22, (38, 38, 39, 39)), 9: (22, (36, 36, 36, 37, 37)), 10: (26, (43, 43, 43, 43, 44)),
}
_ALIGN = {1: (), 2: (6, 18), 3: (6, 22), 4: (6, 26), 5: (6, 30), 6: (6, 34), 7: (6, 22, 38), 8: (6, 24, 42), 9: (6, 26, 46), 10: (6, 28, 50)}
_EXP, _LOG = [0] * 512, [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i], _LOG[_x] = _x, _i
    _x = (_x << 1) ^ (0x11D if _x & 0x80 else 0)
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a: int, b: int) -> int:
    return _EXP[_LOG[a] + _LOG[b]] if a and b else 0


def correction(data: list[int], count: int) -> list[int]:
    """Reed-Solomon bytes for one block."""
    gen = [1]
    for i in range(count):
        gen = [a ^ _mul(b, _EXP[i]) for a, b in zip([*gen, 0], [0, *gen], strict=True)]
    rest = [*data, *[0] * count]
    for i in range(len(data)):
        if factor := rest[i]:
            for j, g in enumerate(gen):
                rest[i + j] ^= _mul(g, factor)
    return rest[len(data):]


def _bits(value: int, count: int) -> list[int]:
    return [value >> i & 1 for i in range(count - 1, -1, -1)]


def _bch(value: int, poly: int, bits: int) -> int:
    rest = value << bits
    while rest.bit_length() > bits:
        rest ^= poly << (rest.bit_length() - bits - 1)
    return value << bits | rest


def _codewords(raw: bytes, version: int) -> list[int]:
    count, blocks = _BLOCKS[version]
    bits = [0, 1, 0, 0, *_bits(len(raw), 8 if version < 10 else 16)]
    for b in raw:
        bits += _bits(b, 8)
    room = sum(blocks) * 8
    bits += [0] * min(4, room - len(bits))
    bits += [0] * (-len(bits) % 8)
    data = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    data += [(0xEC, 0x11)[i % 2] for i in range(sum(blocks) - len(data))]
    parts, at = [], 0
    for size in blocks:
        parts.append(data[at:at + size])
        at += size
    checks = [correction(p, count) for p in parts]
    out = [p[i] for i in range(max(blocks)) for p in parts if i < len(p)]
    return out + [c[i] for i in range(count) for c in checks]


MASKS = (lambda r, c: (r + c) % 2 == 0, lambda r, c: r % 2 == 0, lambda r, c: c % 3 == 0, lambda r, c: (r + c) % 3 == 0,
         lambda r, c: (r // 2 + c // 3) % 2 == 0, lambda r, c: r * c % 2 + r * c % 3 == 0, lambda r, c: (r * c % 2 + r * c % 3) % 2 == 0,
         lambda r, c: ((r + c) % 2 + r * c % 3) % 2 == 0)


def _frame(version: int) -> list[list[int | None]]:
    """Everything but the data: None where data goes."""
    n = version * 4 + 17
    m: list[list[int | None]] = [[None] * n for _ in range(n)]
    for top, left in ((0, 0), (0, n - 7), (n - 7, 0)):
        for r in range(-1, 8):
            for c in range(-1, 8):
                if 0 <= top + r < n and 0 <= left + c < n:
                    ring = max(abs(r - 3), abs(c - 3))
                    m[top + r][left + c] = int(ring != 2 and ring != 4)
    for i in range(8, n - 8):
        m[6][i] = m[i][6] = int(i % 2 == 0)
    for r in _ALIGN[version]:
        for c in _ALIGN[version]:
            if not (r < 9 and c < 9 or r < 9 and c > n - 10 or r > n - 10 and c < 9):  # not over a corner
                for y in range(-2, 3):
                    for x in range(-2, 3):
                        m[r + y][c + x] = int(max(abs(y), abs(x)) != 1)
    for i in range(9):  # kept for the format
        for r, c in ((8, i), (i, 8), *(((8, n - 1 - i), (n - 1 - i, 8)) if i < 8 else ())):
            if m[r][c] is None:
                m[r][c] = 0
    m[n - 8][8] = 1
    if version >= 7:
        info = _bch(version, 0x1F25, 12)
        for i in range(18):
            m[n - 11 + i % 3][i // 3] = m[i // 3][n - 11 + i % 3] = info >> i & 1
    return m


def _penalty(m: list[list[int]]) -> int:
    n, score = len(m), 0
    for lines in (m, [list(col) for col in zip(*m, strict=True)]):
        for line in lines:
            text = "".join(map(str, line))
            run = 1
            for a, b in zip(text, text[1:] + "x", strict=True):
                if a == b:
                    run += 1
                else:
                    score += run - 2 if run >= 5 else 0
                    run = 1
            score += 40 * sum(text.startswith(p, i) for i in range(n - 10) for p in ("10111010000", "00001011101"))
    score += 3 * sum(m[r][c] == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1] for r in range(n - 1) for c in range(n - 1))
    dark = sum(map(sum, m)) * 100 // (n * n)
    return score + 10 * (abs(dark - 50) // 5)


def qr(text: str) -> list[list[int]]:
    """Rows of 0 and 1, without the quiet edge."""
    raw = text.encode()
    version = next((v for v, (_, blocks) in _BLOCKS.items() if len(raw) + (2 if v < 10 else 3) <= sum(blocks)), None)
    if version is None:
        raise ValueError("too long for a QR code here")
    bits = [b for word in _codewords(raw, version) for b in _bits(word, 8)]
    frame = _frame(version)
    n = len(frame)
    path, up = list[tuple[int, int]](), True
    for right in (*range(n - 1, 6, -2), 5, 3, 1):  # two columns at a time, from the right, around the timing column
        path += [(r, right - side) for r in (range(n - 1, -1, -1) if up else range(n)) for side in (0, 1)]
        up = not up
    best: tuple[int, list[list[int]]] | None = None
    for number, mask in enumerate(MASKS):
        m = [list(row) for row in frame]
        stream = iter(bits)
        for r, c in path:
            if m[r][c] is None:
                m[r][c] = next(stream, 0) ^ int(mask(r, c))
        info = _bch(0b00 << 3 | number, 0x537, 10) ^ 0x5412  # 00: level M
        for i in range(15):
            bit = info >> i & 1
            m[(i if i < 6 else i + 1 if i < 8 else n - 15 + i)][8] = bit
            m[8][(n - 1 - i if i < 8 else 7 if i == 8 else 14 - i)] = bit
        m[n - 8][8] = 1
        done = [[int(v or 0) for v in row] for row in m]
        score = _penalty(done)
        if best is None or score < best[0]:
            best = (score, done)
    assert best is not None
    return best[1]
