"""Apply the confirmed 48 + 29 names to the live manifest without replacing other labels."""

import os
import tempfile
from screen import ROOT, SOURCE, SELECT, latest, parse, index, load, save, io, csv, hashlib, json

COL = "乡村道路复筛"
ARCHIVE = ROOT / "初筛存档"


def original(name):
    return parse((ARCHIVE / name).read_bytes())


def confirmed():
    base = original("乡村道路.csv")
    pending = original("待复核.csv")
    ids = index(base + pending)
    if len(base) != 48 or len(pending) != 29:
        raise ValueError("初筛记录不符")
    return ids


def apply():
    before = latest()
    rows = parse(before)
    names = confirmed()
    data = index(rows)
    keys = ["clip_name", "source_table", "clip_path", "gt_path", "egopose_path", "video_path"]
    if (
        len(data) != 1131
        or not names.keys() <= data.keys()
        or [[r[k] for k in keys] for r in rows]
        != [[r[k] for k in keys] for r in original("input.csv")]
    ):
        raise ValueError("批次不匹配")
    result = []
    changes = []
    for row in rows:
        r = row.copy()
        r.setdefault(COL, "")
        if r["clip_name"] in names:
            if r[COL] not in ("", SELECT):
                raise ValueError("乡村标注冲突")
            r[COL] = SELECT
            if not r["场景分类"].strip():
                r["场景分类"] = SELECT
            changes.append(
                dict(
                    clip_name=r["clip_name"],
                    原场景分类=row["场景分类"],
                    写入后场景分类=r["场景分类"],
                    乡村道路复筛=r[COL],
                )
            )
        result.append(r)
    if rows == result:
        print("全部已写入")
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)
    output = stream.getvalue().encode("utf-8-sig")
    if parse(output) != result:
        raise ValueError("CSV 序列化异常")
    digest = hashlib.sha256(before).hexdigest()
    backup = ROOT / ("回写前备份_" + digest[:12] + ".csv")
    if not backup.exists():
        backup.write_bytes(before)
    if backup.read_bytes() != before:
        raise ValueError("备份不匹配")
    # Replace only after validating the staged CSV and rechecking for concurrent edits.
    stat = SOURCE.stat()
    with tempfile.NamedTemporaryFile(
        dir=SOURCE.parent, prefix=".rural-", suffix=".tmp", delete=False
    ) as f:
        stage = type(SOURCE)(f.name)
        f.write(output)
        f.flush()
        os.fsync(f.fileno())
    try:
        stage.chmod(stat.st_mode & 0o777)
        if stage.read_bytes() != output or SOURCE.read_bytes() != before:
            raise RuntimeError("上游版本变化，未提交")
        os.replace(stage, SOURCE)
    finally:
        stage.unlink(missing_ok=True)
    if latest() != output:
        raise RuntimeError("回读发现外部更新，请核查")
    save("回写记录.csv", changes, changes[0].keys())
    print(
        backup.name,
        len(changes),
        sum(not r["原场景分类"] for r in changes),
        hashlib.sha256(output).hexdigest(),
    )


if __name__ == "__main__":
    apply()
