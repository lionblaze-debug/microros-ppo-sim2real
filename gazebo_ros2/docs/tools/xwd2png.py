#!/usr/bin/env python3
"""Convert an XWD (ZPixmap, 32bpp) window dump to PNG using numpy + cv2."""
import struct
import sys

import cv2
import numpy as np


def convert(src, dst):
    data = open(src, "rb").read()
    hdr = struct.unpack(">25I", data[:100])
    size, width, height = hdr[0], hdr[4], hdr[5]
    byte_order, bpp, bpl = hdr[7], hdr[11], hdr[12]
    rmask, gmask, bmask = hdr[14], hdr[15], hdr[16]
    off = size
    while data[off] != 0:
        off += 1
    off += 1
    need = bpl * height
    pix_off = len(data) - need
    if pix_off < off:
        raise SystemExit("bad xwd: file=%d need=%d name_end=%d" % (len(data), need, off))
    pixels = np.frombuffer(data, np.uint8, count=need, offset=pix_off).reshape(height, bpl)
    if bpp == 32:
        words = pixels[:, : width * 4].copy()
        words = words.view(np.uint32)
        if byte_order == 1:
            words = words.astype(">u4")
        else:
            words = words.astype("<u4")
        shift = lambda m: (m & -m).bit_length() - 1
        r = ((words & rmask) >> shift(rmask)).astype(np.uint8)
        g = ((words & gmask) >> shift(gmask)).astype(np.uint8)
        b = ((words & bmask) >> shift(bmask)).astype(np.uint8)
        img = np.dstack([b, g, r])
    elif bpp == 24:
        img = pixels[:, : width * 3].reshape(height, width, 3)
    else:
        raise SystemExit("unsupported bpp %d" % bpp)
    cv2.imwrite(dst, img)
    print("wrote", dst, img.shape, "bpp", bpp, "bpl", bpl, "masks %x %x %x order %d" % (rmask, gmask, bmask, byte_order))


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
