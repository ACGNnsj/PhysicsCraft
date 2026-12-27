"""Read-only inspection helper: print COMSOL icon PNGs as coloured ASCII art.

Only reads PNG bytes from the installed data/icons folder and prints text.
Usage: python tools/icon_ascii.py geometry/box_32.png physics/heat_transfer_32.png ...
"""
import sys, zlib, struct, os

BASE = r"C:\Program Files\COMSOL\COMSOL64\Multiphysics\data\icons"

def read_png(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = b""
    plte = None
    trns = None
    w = h = bit = ctype = None
    while pos < len(data):
        ln, = struct.unpack(">I", data[pos:pos+4])
        tag = data[pos+4:pos+8]
        body = data[pos+8:pos+8+ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bit, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if interlace:
                raise ValueError("interlaced PNG not supported")
        elif tag == b"PLTE":
            plte = [tuple(body[k:k+3]) for k in range(0, len(body), 3)]
        elif tag == b"tRNS":
            trns = body
        elif tag == b"IDAT":
            idat += body
            if w is None:
                raise ValueError("IDAT before IHDR")
        elif tag == b"IEND":
            break
    raw = zlib.decompress(idat)
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    if bit != 8:
        # Expand 1/2/4-bit sub-byte samples to one byte each.
        if ctype not in (0, 3) or bit not in (1, 2, 4):
            raise ValueError("bit depth %d not supported" % bit)
        bpp = 1
        stride = (w * bit + 7) // 8
        prev = bytearray(stride)
        rows = []
        i = 0
        for _ in range(h):
            ft = raw[i]; i += 1
            line = bytearray(raw[i:i+stride]); i += stride
            if ft == 1:
                for x in range(bpp, stride):
                    line[x] = (line[x] + line[x-bpp]) & 255
            elif ft == 2:
                for x in range(stride):
                    line[x] = (line[x] + prev[x]) & 255
            elif ft == 3:
                for x in range(stride):
                    a = line[x-bpp] if x >= bpp else 0
                    line[x] = (line[x] + ((a + prev[x]) >> 1)) & 255
            elif ft == 4:
                for x in range(stride):
                    a = line[x-bpp] if x >= bpp else 0
                    b = prev[x]
                    c = prev[x-bpp] if x >= bpp else 0
                    p = a + b - c
                    pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    line[x] = (line[x] + pr) & 255
            prev = line
            bits = "".join(format(b, "08b") for b in line)
            row = []
            mask = (1 << bit) - 1
            for x in range(w):
                v = int(bits[x*bit:(x+1)*bit], 2) & mask
                if ctype == 3:
                    r, g, b = plte[v]
                    a = trns[v] if (trns is not None and v < len(trns)) else 255
                else:
                    s = v * 255 // mask
                    r = g = b = s; a = 255
                row.append((r, g, b, a))
            rows.append(row)
        return w, h, rows
    stride = w * ch
    out = []
    prev = bytearray(stride)
    i = 0
    for _ in range(h):
        ft = raw[i]; i += 1
        line = bytearray(raw[i:i+stride]); i += stride
        if ft == 1:
            for x in range(ch, stride):
                line[x] = (line[x] + line[x-ch]) & 255
        elif ft == 2:
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 255
        elif ft == 3:
            for x in range(stride):
                a = line[x-ch] if x >= ch else 0
                line[x] = (line[x] + ((a + prev[x]) >> 1)) & 255
        elif ft == 4:
            for x in range(stride):
                a = line[x-ch] if x >= ch else 0
                b = prev[x]
                c = prev[x-ch] if x >= ch else 0
                p = a + b - c
                pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        prev = line
        row = []
        for x in range(w):
            px = line[x*ch:(x+1)*ch]
            if ctype == 6:
                r, g, b, a = px
            elif ctype == 2:
                r, g, b = px; a = 255
            elif ctype == 0:
                r = g = b = px[0]; a = 255
            elif ctype == 4:
                r = g = b = px[0]; a = px[1]
            else:
                (r, g, b) = plte[px[0]]
                a = trns[px[0]] if (trns is not None and px[0] < len(trns)) else 255
            row.append((r, g, b, a))
        out.append(row)
    return w, h, out

def classify(r, g, b, a):
    if a < 40:
        return " "
    mx, mn = max(r, g, b), min(r, g, b)
    sat = mx - mn
    lum = (0.299*r + 0.587*g + 0.114*b)
    if sat < 28:
        if lum > 235: return "W"
        if lum > 180: return "w"
        if lum > 110: return "-"
        if lum > 55: return "d"
        return "#"
    if r > g and g > b:
        if r > 200 and g > 150: return "Y" if lum > 170 else "y"
        return "O" if g < 170 else "A"
    if r > 150 and g < 110 and b < 110:
        return "R"
    if g >= r and g >= b:
        if r > 150 and g > 180 and b < 140: return "L"   # lime/yellow-green
        if r > 140 and g > 170: return "L"
        return "G" if lum > 90 else "g"
    if b >= r and b >= g:
        if g > 150 and b > 180: return "C"  # cyan
        if r > 110 and g > 110: return "p"  # purple/lavender
        return "B" if lum > 80 else "b"
    if r > 150 and b > 150:
        if g < 140: return "M"  # magenta
        return "p"
    return "?"

def show(name, full=False):
    path = name if os.path.isabs(name) else os.path.join(BASE, name)
    if not os.path.exists(path) and not os.path.isabs(name):
        here = os.path.dirname(os.path.abspath(__file__))
        alt = os.path.join(here, name)
        if os.path.exists(alt):
            path = alt
    p = path if os.path.exists(path) else os.path.join(BASE, name.replace(".png", "_32.png"))
    if not os.path.exists(p):
        print("MISSING", name); return
    w, h, px = read_png(p)
    step = 1 if w <= 32 else 2
    print("=== %s  %dx%d ===" % (os.path.relpath(p, BASE), w, h))
    for y in range(0, h, step):
        line = ""
        for x in range(0, w, step):
            r, g, b, a = px[y][x]
            line += classify(r, g, b, a)
        print(line)
    # dominant opaque colours
    from collections import Counter
    c = Counter()
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[y][x]
            if a >= 200 and max(r, g, b) - min(r, g, b) >= 28:
                c[(r//24*24, g//24*24, b//24*24)] += 1
    top = c.most_common(5)
    print("top colours:", ", ".join("#%02x%02x%02x x%d" % (k[0], k[1], k[2], v) for k, v in top))

def crop(name, x0, y0, w, h, step=2):
    path = name if os.path.exists(name) else os.path.join(BASE if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)) else os.path.dirname(os.path.abspath(__file__)), name)
    pw, ph, px = read_png(path)
    print("=== crop %s @%d,%d %dx%d step %d (img %dx%d) ===" % (name, x0, y0, w, h, step, pw, ph))
    for y in range(y0, min(y0 + h, ph), step):
        line = ""
        for x in range(x0, min(x0 + w, pw), step):
            r, g, b, a = px[y][x]
            line += classify(r, g, b, a)
        print(line)

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "crop":
        crop(args[5], int(args[1]), int(args[2]), int(args[3]), int(args[4]), int(args[6]) if len(args) > 6 else 2)
    else:
        for n in args:
            show(n)
