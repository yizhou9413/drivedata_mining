"""Seven equally spaced frames for mixed scenes."""

from frames import *

IDS = [
    275,
    311,
    359,
    466,
    467,
    483,
    485,
    490,
    492,
    495,
    503,
    520,
    682,
    896,
    899,
    901,
    902,
    903,
    907,
    910,
    911,
    930,
    933,
    936,
    937,
    941,
    942,
    943,
    944,
    947,
    948,
    952,
    953,
    958,
    959,
    965,
    966,
    976,
    980,
    981,
    982,
    1002,
    1003,
    1034,
    1040,
    1048,
    1049,
    1056,
    1057,
    1061,
    1062,
    1104,
    1122,
    1124,
]


def detail(r):
    name = r["clip_name"]
    path = Path(r["video_path"]) / (name + "_front_wide_110_5hz.mp4")
    with av.open(str(path)) as v:
        s = v.streams.video[0]
        s.thread_count = 1
        idx = [round((s.frames - 1) * j / 6) for j in range(7)]
        strip = Image.new("RGB", (7 * 224, 112))
        for i, frame in enumerate(v.decode(video=0)):
            if i in idx:
                im = ImageOps.autocontrast(frame.to_image().resize((224, 112)), cutoff=0.5)
                strip.paste(im, (224 * idx.index(i), 0))
    return strip


if __name__ == "__main__":
    data = rows()
    with ProcessPoolExecutor(8) as pool:
        for i, strip in enumerate(pool.map(detail, [data[k - 1] for k in IDS])):
            y = i % 12 * 114
            if not y:
                sheet = Image.new("RGB", (1568, 114 * min(12, len(IDS) - i)))
                draw = ImageDraw.Draw(sheet)
            sheet.paste(strip, (0, y))
            draw.rectangle([0, y, 30, y + 12], fill="black")
            draw.text((1, y), str(IDS[i]), fill="yellow")
            if i % 12 == 11 or i + 1 == len(IDS):
                sheet.save(ROOT / f"grids/check{i//12}.jpg", quality=91)
