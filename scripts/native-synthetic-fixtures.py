#!/usr/bin/env python3
"""Generate deterministic private decoder and resize fixtures for reference capture."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('output must be fresh')
    args.output.mkdir(parents=True)
    rows = []
    def record(path, category):
        rows.append(dict(raw_local_path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         model_version='fast-v2.2:a1a8f655', preprocessing_version='fast-v2.2-coordinate:96410800',
                         waviness='', error_code='', category=category))
    def pattern(w, h):
        y, x = np.indices((h, w), dtype=np.uint32)
        return np.stack(((x*7+y*3)%256, (x+y*11)%256, (x*13+y)%256), axis=2).astype(np.uint8)
    base = Image.fromarray(pattern(449, 317))
    for orientation in range(1, 9):
        path = args.output / f'exif-{orientation}.jpg'
        exif = Image.Exif(); exif[274] = orientation
        base.save(path, quality=95, subsampling=0, exif=exif)
        record(path, f'exif-{orientation}')
    for w,h in [(1,1),(7,513),(513,7),(447,447),(448,448),(449,449),(225,111)]:
        path=args.output / f'size-{w}-{h}.png'; Image.fromarray(pattern(w,h)).save(path); record(path,'size-boundary')
    for mode, extension in [('L','png'),('RGBA','png'),('P','png'),('CMYK','jpg'),('RGB','bmp'),('RGB','tiff'),('P','gif'),('RGB','webp')]:
        path=args.output / f'mode-{mode}.{extension}'; base.convert(mode).save(path); record(path,f'mode-{mode}-{extension}')
    path=args.output/'multiframe.gif'
    base.convert('P').save(path,save_all=True,append_images=[Image.fromarray(pattern(449,317)[::-1]).convert('P')])
    record(path,'first-frame')
    for name,data in [('invalid.bin',b'not an image'),('truncated.jpg',(args.output/'exif-1.jpg').read_bytes()[:100])]:
        path=args.output/name; path.write_bytes(data); record(path,'invalid')
    (args.output/'inventory.json').write_text(json.dumps({'photos':rows},indent=2)+'\n')
    print(json.dumps({'fixtures':len(rows),'inventory':str(args.output/'inventory.json')}))


if __name__ == '__main__':
    main()
