"""Side camera supplements for ambiguous roads, left and right at 32% and 73%."""

from frames import ROOT, rows, Image, ImageDraw, ImageOps, av, Path, ProcessPoolExecutor

IDS = [
    204,
    254,
    275,
    311,
    359,
    385,
    466,
    467,
    472,
    483,
    484,
    485,
    490,
    492,
    495,
    503,
    518,
    520,
    640,
    646,
    682,
    683,
    790,
    822,
    896,
    899,
    901,
    902,
    903,
    907,
    908,
    910,
    911,
    918,
    930,
    933,
    936,
    937,
    940,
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
    984,
    990,
    995,
    1002,
    1003,
    1005,
    1012,
    1013,
    1034,
    1039,
    1040,
    1048,
    1049,
    1056,
    1057,
    1061,
    1062,
    1063,
    1069,
    1099,
    1101,
    1104,
    1122,
    1123,
    1124,
]


def pair(args):
    k, r = args
    name = r["clip_name"]
    sheet = Image.new("RGB", (800, 110))
    for j, view in enumerate(["left_front_99", "right_front_99"]):
        path = Path(r["video_path"]) / f"{name}_{view}_5hz.mp4"
        try:
            with av.open(str(path)) as v:
                s = v.streams.video[0]
                s.thread_count = 1
                idx = [round((s.frames - 1) * p) for p in (0.32, 0.73)]
                for i, frame in enumerate(v.decode(video=0)):
                    if i in idx:
                        im = ImageOps.autocontrast(frame.to_image().resize((200, 110)), cutoff=1)
                        sheet.paste(im, (200 * (2 * idx.index(i) + j), 0))
                    if i >= idx[-1]:
                        break
        except Exception as e:
            print(k, view, e, flush=True)
    return sheet


if __name__ == "__main__":
    data = rows()
    with ProcessPoolExecutor(8) as pool:
        for i, strip in enumerate(pool.map(pair, [(k, data[k - 1]) for k in IDS])):
            if i % 20 == 0:
                sheet = Image.new("RGB", (1600, 1120))
                draw = ImageDraw.Draw(sheet)
            x = i % 2 * 800
            y = i % 20 // 2 * 112
            sheet.paste(strip, (x, y))
            draw.rectangle([x, y, x + 30, y + 12], fill="black")
            draw.text((x + 1, y), str(IDS[i]), fill="yellow")
            if i % 20 == 19 or i + 1 == len(IDS):
                sheet.save(ROOT / f"grids/side{i//20}.jpg", quality=90)
