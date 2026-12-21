"""Extract three front-view frames per clip and render screening grids."""

import csv, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import av
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / "frames"


def rows():
    with (ROOT / "input.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def extract(r):
    name = r["clip_name"]
    out = FRAMES / (name + ".jpg")
    if out.exists():
        return ""
    video = Path(r["video_path"]) / (name + "_front_wide_110_5hz.mp4")
    for trial in range(3):
        try:
            with av.open(str(video)) as v:
                s = v.streams.video[0]
                s.thread_count = 1
                n = s.frames
                assert n > 0
                indices = [round((n - 1) * p) for p in (0.12, 0.50, 0.88)]
                strip = Image.new("RGB", (1536, 256))
                for i, frame in enumerate(v.decode(video=0)):
                    if i in indices:
                        strip.paste(
                            frame.to_image().resize((512, 256)), (indices.index(i) * 512, 0)
                        )
                    if i >= indices[-1]:
                        break
                assert i >= indices[-1]
                strip.save(out, quality=90)
                return ""
        except Exception as e:
            msg = str(e)
            time.sleep(0.3)
    return name + " " + msg


def render(ids, frames=(1,), width=170, cols=10, count=100, prefix="grid"):
    data = rows()
    folder = ROOT / "grids"
    folder.mkdir(exist_ok=True)
    h = width // 2
    w = width * len(frames)
    for start in range(0, len(ids), count):
        part = ids[start : start + count]
        sheet = Image.new("RGB", (w * cols, (h + 2) * ((len(part) + cols - 1) // cols)))
        draw = ImageDraw.Draw(sheet)
        for j, k in enumerate(part):
            x = j % cols * w
            y = j // cols * (h + 2)
            path = FRAMES / (data[k - 1]["clip_name"] + ".jpg")
            if path.exists():
                with Image.open(path) as im:
                    for a, b in enumerate(frames):
                        pic = im.crop((b * 512, 18, b * 512 + 512, 229)).resize((width, h))
                        pic = ImageOps.autocontrast(pic, cutoff=0.25)
                        sheet.paste(pic, (x + a * width, y))
            draw.rectangle([x, y, x + 29, y + 11], fill="black")
            draw.text((x + 1, y), str(k), fill="yellow")
        sheet.save(folder / f"{prefix}{start//count:02}.jpg", quality=91)


if __name__ == "__main__":
    data = rows()
    FRAMES.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for i, err in enumerate(pool.map(extract, data)):
            if err:
                print(err, flush=True)
            if i % 100 == 99:
                print(i + 1, flush=True)
    render(list(range(1, len(data) + 1)))
