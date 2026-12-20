#!/usr/bin/env python3
"""项目全部录音清单（钢板 + 棱柱 + 扩展 + 测试）。

一份清单回答三个问题：有哪些录音、每条录音现在在哪、哪些被换下来或没用上。

数据来源全部走 ``diffphys/paths.py``（本机由 data.local.json 指到外部目录）:

* 钢板原始录音 ``paths.steel_dir()/<批次>recordings/``，切片 ``paths.steel_datasets()``；
* 棱柱 ``paths.prism_dir()/Recordings/`` 与同级的 ``Recordings_extra/``。

输出::

    experiments/recordings_inventory.md            主清单
    experiments/recordings_inventory_steel.csv     钢板逐条（124 条原始录音）
    experiments/recordings_inventory_prism.csv     棱柱逐条（383 + 14 条）

设备判定沿用 ``experiments/recordings_by_device.md``：原始采集 M4A = A，
WAV = B；同批次同时有 M4A 和 WAV 时 WAV 是本机转码，不计第二台设备。

“在当前快照”指 ``expanded_1211_retake``（2026-12-11 补录替换后的 1,918 条
切片）。上一版指 ``expanded_1209_210sq08_selected``（1,896 条）。
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import wave
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "diffphys"))
sys.path.insert(0, str(ROOT / "diffphys" / "scripts"))
import paths  # noqa: E402
if __package__:
    from .steel_dataset_search.device_data import file_hash, recording_id
else:
    from steel_dataset_search.device_data import file_hash, recording_id

CURRENT = "expanded_1211_retake"
PREVIOUS = "expanded_1209_210sq08_selected"
PAPER = "expanded"

TH = {"5": "0.5", "8": "0.8", "08": "0.8", "10": "1.0", "15": "1.5"}
SHAPE = {
    "100sq": "100sq", "150sq": "150sq", "210sq": "210sq",
    "110_70": "110x70", "150_100": "150x100", "180_120": "180x120",
    "200_80": "200x80", "210_140": "210x140", "280_130": "280x130",
}
SHAPE_ORDER = ["100sq", "150sq", "210sq", "110x70", "150x100",
               "180x120", "200x80", "210x140", "280x130"]

#: 批次目录 -> (日期, 原始设备, 原始格式)
STEEL_BATCHES = [
    ("927recordings", "0927", "B", "wav"),
    ("1018recordings", "1018", "A", "m4a"),
    ("1020recordings", "1020", "A", "m4a"),
    ("1021recordings", "1021", "A", "m4a"),
    ("1206recordings", "1206", "B", "wav"),
    ("1207recordings", "1207", "A", "m4a"),
    ("1207_210sq56recordings", "1207", "B", "wav"),
    ("1207_08_halfrecordings", "1207", "B", "wav"),
    ("1209_210sq08_candidatesrecordings", "1209", "A", "m4a"),
    ("1209_teammaterecordings", "1209", "A", "m4a"),
    ("1211recordings", "1211", "A", "m4a"),
]

#: 已从当前快照换下的录音 -> 换成了哪几条（用于写“已被替换”）
REPLACED = {}
for shape in ("210sq", "280x130"):
    for take in (1, 2):
        REPLACED[f"1207_{shape}_0.8_{take}"] = f"1209_{shape}_0.8_{5 + take - 1}"
for take in (1, 2):
    REPLACED[f"1206_210sq_1.5_{take}"] = f"1209_210sq_1.5_{4 + take}"
    REPLACED[f"1207_210sq_1.5_{4 + take}"] = f"1209_210sq_1.5_{4 + take}"
    REPLACED[f"0927_150x100_1.0_{take}"] = "1211_150x100_1.0_5/6"
    REPLACED[f"1021_110x70_1.0_{take}"] = "1211_110x70_1.0_5–8"
for take in (1, 2):
    REPLACED[f"1207_110x70_0.8_{take}"] = "1211_110x70_0.8_5–7"
for take in (3, 4):
    REPLACED[f"1209_110x70_0.8_{take}"] = "1211_110x70_0.8_5–7"
REPLACED["1209_210sq_0.8_5"] = "1209_210sq_0.8_7"
CONTROL_ONLY = {"1209_210sq_0.8_8": "expanded_1209_210sq08_b"}
#: 未进入 paths.steel_datasets() 登记的任何快照
UNUSED = {
    "1209_280x130_1.5_5": "只收到候选第 5 段，原第 1、2 段识别已较好，未采用",
}
#: 只在备用目录出现、没有落在任何批次目录里的候选录音
RESERVE_ONLY = [
    ("备用recordings/1209_本次未采用/280_130rec15_5.m4a", "1209", "A"),
]

def parse_stem(stem: str):
    """``1207_100sq15_3`` -> (100sq, 1.5, 3, 备注)。"""
    s = stem.replace("(1)", "").replace(" ", "").replace("-", "_")
    m = re.search(r"^(?P<prefix>.+?)(?P<th>15|10|08|8|5)_(?P<take>\d+)$", s)
    if not m:
        return None
    prefix = re.sub(r"[_-]*rec[_-]*$", "", m.group("prefix")).strip("_")
    note = ""
    if prefix == "220sq":
        prefix, note = "210sq", "文件名写 220sq，按 210sq 计"
    shape = SHAPE.get(prefix)
    th = TH.get(m.group("th"))
    if shape is None or th is None:
        return None
    return shape, th, int(m.group("take")), note


_DUR: dict[str, float] = {}


def duration(path: Path) -> float:
    key = str(path)
    if key in _DUR:
        return _DUR[key]
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as f:
                sec = f.getnframes() / f.getframerate()
        except wave.Error:
            sec = 0.0
    else:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, check=True)
        sec = float(out.stdout.strip())
    _DUR[key] = sec
    return sec


def fmt_dur(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}" if sec >= 60 else f"{sec:.1f}s"


# ------------------------------------------------------------------ steel


def steel_rows():
    steel = paths.steel_dir()
    rows = []
    for dirname, date, device, fmt in STEEL_BATCHES:
        root = steel / dirname
        if not root.is_dir():
            raise FileNotFoundError(root)
        files = [p for p in root.rglob("*")
                 if p.suffix.lower() in (".wav", ".m4a") and "decoded_wav" not in p.parts]
        decoded = set()
        for wav in (root / "decoded_wav").glob("*.wav"):
            parsed = parse_stem(wav.stem.removeprefix(f"{date}_"))
            if parsed is None:
                raise ValueError(f"无法解析转码文件 {wav}")
            decoded.add(parsed[:3])
        for path in sorted(files):
            ext = path.suffix.lower()
            stem = path.stem
            if fmt == "m4a" and ext == ".wav":
                continue  # 本机转码
            if fmt == "wav" and ext == ".m4a":
                continue
            parsed = parse_stem(stem)
            if parsed is None:
                raise ValueError(f"无法解析: {path}")
            shape, label, take, note = parsed
            rid = f"{date}_{shape}_{label}_{take}"
            if any(r["recording"] == rid for r in rows):
                raise ValueError(f"重复录音 {rid}: {path}")
            transcode = fmt == "m4a" and (
                path.with_suffix(".wav").is_file() or parsed[:3] in decoded)
            rows.append({
                "recording": rid, "date": date, "batch": dirname, "device": device,
                "format": fmt, "shape": shape, "thickness": label, "take": take,
                "duration_s": duration(path), "size_mb": path.stat().st_size / 1e6,
                "path": str(path), "transcode": transcode,
                "note": note,
            })
    # 只落在备用目录里的候选录音：正式批次目录里没有它，但文件确实收到过
    for rel, date, device in RESERVE_ONLY:
        path = paths.steel_dir() / rel
        if not path.is_file():
            continue
        shape, label, take, note = parse_stem(path.stem)
        rows.append({
            "recording": f"{date}_{shape}_{label}_{take}", "date": date,
            "batch": str(Path(rel).parent.as_posix()), "device": device,
            "format": "m4a", "shape": shape, "thickness": label, "take": take,
            "duration_s": duration(path), "size_mb": path.stat().st_size / 1e6,
            "path": str(path), "transcode": False, "note": note,
        })
    return rows


def apply_status(rows):
    import diffphys_experiments as dx  # noqa: E402  (需要外部包 import，放这里)

    sources = {r["recording"]: r for r in rows}
    if len(sources) != len(rows):
        raise ValueError("原始录音 ID 重复")
    hashes = {rid: file_hash(Path(r["path"])) for rid, r in sources.items()}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("原始录音存在同内容副本，请在汇总前核对")
    counts = {}
    clips = {}
    for ds in paths.steel_datasets():
        scanned = dx.scan_steel(ds)
        counts[ds] = Counter(recording_id(r) for r in scanned)
        unknown = counts[ds].keys() - sources.keys()
        if unknown:
            raise ValueError(f"{ds} 有清单外录音 {sorted(unknown)}")
        if ds in (PREVIOUS, CURRENT):
            clips[ds] = {r["sample_id"]: r for r in scanned}
            if len(clips[ds]) != len(scanned):
                raise ValueError(f"{ds} 切片 ID 重复")

    folder = ROOT / "experiments" / "steel_dataset_search"
    panel = json.loads((folder / "评测清单.json").read_text(encoding="utf-8-sig"))
    training = json.loads((folder / "训练候选设备清单.json").read_text(encoding="utf-8-sig"))
    mix = training["candidates"]["mix_c"]
    old, new = clips[PREVIOUS], clips[CURRENT]
    union = old | new
    if (any(old[s] != new[s] for s in old.keys() & new.keys())
            or list(union) != [r["sample_id"] for r in panel["rows"]]
            or dx.steel_fingerprint(list(union.values())) != panel["fingerprint"]):
        raise ValueError("固定面板与两版切片并集的内容或顺序不符")
    expected = {}
    for item in panel["rows"]:
        sid = item["sample_id"]
        rid = recording_id(union[sid])
        src = sources[rid]
        cohort = "shared" if sid in old and sid in new else "old_only" if sid in old else "new_only"
        expected[sid] = [sid, rid, src["device"], hashes[rid]]
        if ([sid, item["recording"], item["device"], item["recording_sha256"]] != expected[sid]
                or (item["shape"], item["thickness"], item["cohort"])
                != (src["shape"], src["thickness"], cohort)):
            raise ValueError(f"评测清单与原始录音或分组不符 {sid}")
    mix_ids = [row[0] for row in mix["rows"]]
    if (len(mix_ids) != mix["n"] or len(set(mix_ids)) != len(mix_ids)
            or any(expected.get(row[0]) != row for row in mix["rows"])
            or dx.steel_fingerprint([union[s] for s in mix_ids]) != mix["fingerprint"]):
        raise ValueError("mix_c 清单与固定面板或快照指纹不符")
    n_panel = Counter(r["recording"] for r in panel["rows"])
    n_mix = Counter(row[1] for row in mix["rows"])
    for r in rows:
        rid = r["recording"]
        r["n_current"] = counts[CURRENT][rid]
        r["n_previous"] = counts[PREVIOUS][rid]
        r["n_paper"] = counts[PAPER][rid]
        r["n_panel"] = n_panel[rid]
        r["n_mix_c"] = n_mix[rid]
        used = [ds for ds in counts if counts[ds][rid]]
        if r["n_current"]:
            r["status"] = "在用"
        elif rid in REPLACED and used:
            r["status"] = "已替换"
            r["note"] = join(r["note"], f"已换为 {REPLACED[rid]}")
        elif rid in CONTROL_ONLY and used == [CONTROL_ONLY[rid]]:
            ds = used[0]
            r["status"] = "仅对照"
            r["note"] = join(r["note"], f"仅进入 {ds}（{counts[ds][rid]} 片），当前用第 7 段")
        elif rid in UNUSED and not used:
            r["status"] = "未采用"
            r["note"] = join(r["note"], UNUSED[rid])
        else:
            raise ValueError(f"{rid} 的历史使用记录与状态说明不符 {used}")
        if r["transcode"]:
            r["note"] = join(r["note"], "原始 M4A，本机另有 WAV 转码")
        if r["date"] == "1211":
            r["note"] = join(r["note"], "文件名为下载副本，带 (1) 后缀")
    return rows


def join(*parts):
    return "；".join(p for p in parts if p)


def reserve_copies():
    """备用目录有 8 个副本和 1 个仅存于该目录的候选。"""
    reserve = paths.steel_dir() / "备用recordings"
    manifest = json.loads((reserve / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for item in manifest:
        src = Path(item["source"])
        if file_hash(reserve / item["file"]) != item["sha256"]:
            raise ValueError(f"备用录音与归档哈希不符 {item['file']}")
        out.append({
            "file": item["file"].replace("\\", "/"),
            "source": item["source"],
            "source_name": src.name,
            "reason": item["reason"],
            "size_mb": (reserve / item["file"]).stat().st_size / 1e6 if (reserve / item["file"]).is_file() else 0.0,
        })
    return out


# ----------------------------------------------------------------- prism


def prism_rows():
    root = paths.prism_recordings()
    name = re.compile(r"^(?P<shape>\d+)_(?P<pos>[a-z0-9]+)_(?P<gear>\d+)_(?P<mat>[a-z]+)")
    folders = OrderedDict([
        ("recordings", "c"), ("recordings_l", "l"), ("recordings_r", "r"),
        ("recordings_u1", "u1"), ("recordings_u2", "u2"),
        ("recodings_obs", "c_blocked"),
    ])
    rows = []
    for folder, position in folders.items():
        for path in sorted((root / folder).glob("*.wav")):
            m = name.match(path.stem)
            if not m:
                raise ValueError(f"无法解析: {path}")
            rows.append({
                "file": f"{folder}/{path.name}", "folder": folder, "position": position,
                "shape": int(m.group("shape")), "gear": int(m.group("gear")),
                "duration_s": duration(path), "size_mb": path.stat().st_size / 1e6,
                "kind": "主数据",
            })
    extra = paths.prism_dir() / "Recordings_extra"
    if extra.is_dir():
        extra_name = re.compile(
            r"^(?P<shape>\d+)_(?P<pos>[a-z0-9]+)_(?P<gear>\d+)_(?P<mat>[a-z]+)"
            r"_(?P<ecc>[a-z]+)_(?P<defect>[a-z]+)(?:_(?P<detail>[a-z0-9]+))?$")
        for path in sorted(extra.glob("*.wav")):
            m = extra_name.match(path.stem)
            if not m:
                raise ValueError(f"无法解析: {path}")
            rows.append({
                "file": f"Recordings_extra/{path.name}", "folder": "Recordings_extra",
                "position": m.group("pos"), "shape": int(m.group("shape")),
                "gear": int(m.group("gear")),
                "duration_s": duration(path), "size_mb": path.stat().st_size / 1e6,
                "kind": "扩展",
                "ecc": m.group("ecc"), "defect": m.group("defect"),
                "detail": m.group("detail") or "",
            })
    return rows


# -------------------------------------------------------------------- md


def main():
    steel = apply_status(steel_rows())
    prism = prism_rows()
    reserve = reserve_copies()

    steel.sort(key=lambda r: (r["date"], SHAPE_ORDER.index(r["shape"]),
                              float(r["thickness"]), r["take"], r["device"]))
    main_prism = [r for r in prism if r["kind"] == "主数据"]
    extra_prism = [r for r in prism if r["kind"] == "扩展"]

    # ---------------- CSV
    steel_csv = ROOT / "experiments" / "recordings_inventory_steel.csv"
    keys = ["recording", "date", "batch", "device", "format", "shape", "thickness",
            "take", "duration_s", "size_mb", "n_current", "n_previous", "n_paper",
            "status", "transcode", "note", "path", "n_mix_c", "n_panel"]
    with steel_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(steel)

    prism_csv = ROOT / "experiments" / "recordings_inventory_prism.csv"
    pkeys = ["file", "folder", "position", "shape", "gear", "duration_s", "size_mb",
             "kind", "ecc", "defect", "detail"]
    with prism_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=pkeys, extrasaction="ignore")
        w.writeheader()
        w.writerows(prism)

    md = []
    a = md.append

    a("# 项目全部录音清单\n")
    a("本表盘点钢板闪光、棱柱旋转和扩展测试录音。钢板逐条列出当前使用、历史替换、"
      "对照采用和固定开发面板的情况。\n")
    a("| 项目 | 值 |")
    a("|---|---|")
    for title, name, key in (("当前快照", CURRENT, "n_current"), ("上一版快照", PREVIOUS, "n_previous"),
                             ("第二批训练池", "mix_c", "n_mix_c"), ("固定开发面板", "old ∪ new", "n_panel"),
                             ("论文二分类", PAPER, "n_paper")):
        a(f"| {title} | `{name}`，{sum(r[key] > 0 for r in steel)} 段录音，"
          f"{sum(r[key] for r in steel):,} 条切片 |")
    a(f"| 钢板原始录音 | {len(steel)} 条（设备 A {sum(r['device']=='A' for r in steel)} / "
      f"设备 B {sum(r['device']=='B' for r in steel)}） |")
    a(f"| 棱柱主数据 | {len(main_prism)} 条 wav |")
    a(f"| 棱柱扩展 | {len(extra_prism)} 条 wav（不在主数据目录内） |")
    a("")
    a("设备判定沿用 [设备清单](recordings_by_device.md)：原始采集 **M4A = A**、"
      "**WAV = B**。同批次同时有 M4A 和 WAV 时，WAV 是本机转码，不算第二台设备；"
      "只有 WAV 的四个批次（`927recordings`、`1206recordings`、"
      "`1207_08_halfrecordings`、`1207_210sq56recordings`）才是设备 B。\n")
    a("钢板状态以 1211 快照为准，历史采用范围为 `paths.steel_datasets()` 登记的全部版本。")
    a("")
    for state, meaning in (("在用", "在 1211 快照中有切片"), ("已替换", "曾采用，现已整段换下"),
                           ("仅对照", "只进入过候选对照版本"), ("未采用", "没有进入登记的任何快照")):
        a(f"- **{state}** {sum(r['status'] == state for r in steel)} 段，{meaning}。")
    a("")
    a("逐条数据同时写成 CSV："
      f"[钢板]({steel_csv.name}) · [棱柱]({prism_csv.name})。\n")
    a("**如何选材**　固定面板保留两版共有的 1,742 片、旧版独有的 154 片和新版独有的 176 片。"
      "`mix_c` 训练池分别取 1,742、102 和 121 片。每折还要剔除留出板形。"
      "查第二批模型用过哪些录音，请看 §4 的 `mix_c` 列，单看“在用”会漏掉部分旧录音。\n")

    # ---------------- 1 总览
    a("## 1. 总览\n")
    a("| 类别 | 位置 | 条数 | 备注 |")
    a("|---|---|---:|---|")
    a(f"| 钢板 · 原始录音 | `{paths.steel_dir() / '*recordings'}` | {len(steel)} | "
      f"11 个批次目录 123 条，另有 1 条候选只在备用目录 |")
    a(f"| 钢板 · 备用归档 | `备用recordings/` | {len(reserve)} | 8 个副本和 1 个仅存这里的候选，均已计入原始录音 |")
    a(f"| 钢板 · 测试录音 | `test_recordings/` | 6 | 非正式，未进数据集 |")
    cut_n = sum(len(list((ROOT / "experiments" / s).rglob("*.wav")))
                for s in ("steel_1209_retake", "steel_1211_retake",
                          "steel_1207_08_half", "steel_1209_210sq08"))
    a(f"| 钢板 · 仓库内复核切口 | `experiments/steel_*/` | {cut_n} | 解码/候选切口，与源录音同源，见 §7.2 |")
    a(f"| 棱柱 · 主数据 | `Recordings/` | {len(main_prism)} | 6 个安装位置 × 8 边数 × 8 转速档，缺 1 条 |")
    a(f"| 棱柱 · 扩展 | `Recordings_extra/` | {len(extra_prism)} | 偏心/故障扩展格式，未进数据集 |")
    pretest = paths.steel_dir() / "pretest_out"
    a(f"| 钢板 · 预实验 | `pretest_out/` | {len(list(pretest.glob('*_clips/*.wav')))} 片"
      f" + {len(list((pretest / 'demo').glob('*.wav')))} 个演示音频 | 生成物，单独计数 |")
    a("")
    a("钢板切片目录见 §8；棱柱基带缓存只读 `Recordings/`，不含 `Recordings_extra/`。\n")

    # ---------------- 2 钢板批次
    a("## 2. 钢板 · 批次总表\n")
    a("| 批次目录 | 日期 | 设备 | 原始格式 | 条数 | 时长合计 | 当前快照切片 | 状态 |")
    a("|---|---|---|---|---:|---:|---:|---|")
    for dirname, date, device, fmt in STEEL_BATCHES:
        part = [r for r in steel if r["batch"] == dirname]
        n = len(part)
        total = sum(r["duration_s"] for r in part)
        clips = sum(r["n_current"] for r in part)
        states = Counter(r["status"] for r in part)
        state = " / ".join(f"{states[s]} {s}" for s in ("在用", "已替换", "仅对照", "未采用") if states[s])
        a(f"| `{dirname}` | {date} | {device} | {fmt.upper()} | {n} | {fmt_dur(total)} | "
          f"{clips:,} | {state} |")
    reserve_only = [r for r in steel if r["batch"].startswith("备用recordings")]
    if reserve_only:
        a(f"| `备用recordings/1209_本次未采用` | 1209 | A | M4A | {len(reserve_only)} | "
          f"{fmt_dur(sum(r['duration_s'] for r in reserve_only))} | 0 | 未采用（候选） |")
    a(f"| **合计** | | | | **{len(steel)}** | **{fmt_dur(sum(r['duration_s'] for r in steel))}** | "
      f"**{sum(r['n_current'] for r in steel):,}** | |")
    a("")
    a("1209 的 `210sq8_7` 在 `1209_210sq08_selectedrecordings/` 另有一份拷贝，"
      "与候选目录同源，清单里只计一条。1211 批次的文件名带下载副本的 `(1)` 后缀。\n")

    # ---------------- 3 状态与替换
    a("## 3. 钢板 · 状态分解\n")
    a("§3.1 和 §3.2 每格为 **全部原始录音段数 / 当前快照切片数**。分子含已替换及候选录音。\n")
    a("### 3.1 设备 × 厚度\n")
    a("| 设备 | 0.5 | 0.8 | 1.0 | 1.5 |")
    a("|---|---:|---:|---:|---:|")
    for dev in ("A", "B"):
        cells = []
        for th in ("0.5", "0.8", "1.0", "1.5"):
            part = [r for r in steel if r["device"] == dev and r["thickness"] == th]
            cells.append(f"{len(part)}/{sum(r['n_current'] for r in part)}")
        a(f"| {dev} | " + " | ".join(cells) + " |")
    a("")
    a("### 3.2 设备 × 日期\n")
    dates = sorted({r["date"] for r in steel})
    a("| 设备 | " + " | ".join(dates) + " |")
    a("|---|" + "---:|" * len(dates))
    for dev in ("A", "B"):
        cells = []
        for d in dates:
            part = [r for r in steel if r["device"] == dev and r["date"] == d]
            cells.append(f"{len(part)}/{sum(r['n_current'] for r in part)}" if part else "—")
        a(f"| {dev} | " + " | ".join(cells) + " |")
    a("")
    a("### 3.3 已替换（17 条）\n")
    a("这些录音都进入过更早的快照（`paths.steel_datasets()` 里的某一版），"
      "当前快照 `expanded_1211_retake` 不再使用。“上一版”为 0 表示上一版 "
      "`expanded_1209_210sq08_selected` 时已换下，最后一次使用在更早的快照。"
      "210sq / 0.8 有两次替换：第 1 段先换到 1209 第 5 段，第 5 段又单独换成第 7 段，"
      "所以第 1 段最终对应的是第 7 段。\n")
    a("| 录音 | 设备 | 厚度 | 上一版切片 | 换为 | 归档副本 |")
    a("|---|---|---:|---:|---|---|")
    steel_by_path = {str(Path(r["path"]).resolve()).lower(): r["recording"] for r in steel}
    steel_by_name = {Path(r["path"]).name: r["recording"] for r in steel}
    reserve_rids = {}
    for item in reserve:
        rid = (steel_by_path.get(str(Path(item["source"]).resolve()).lower())
               or steel_by_name.get(Path(item["file"]).name))
        if rid:
            reserve_rids[rid] = item["file"]
    for r in steel:
        if r["status"] != "已替换":
            continue
        prev = str(r["n_previous"]) if r["n_previous"] else "0（更早）"
        a(f"| {r['recording']} | {r['device']} | {r['thickness']} | {prev} | "
          f"{REPLACED[r['recording']]} | {'有' if r['recording'] in reserve_rids else '—'} |")
    a("")
    a("### 3.4 仅对照与未采用（各 1 段）\n")
    a("| 录音 | 设备 | 厚度 | 所在目录 | 说明 |")
    a("|---|---|---:|---|---|")
    for r in steel:
        if r["status"] in ("仅对照", "未采用"):
            a(f"| {r['recording']} | {r['device']} | {r['thickness']} | `{r['batch']}` | "
              f"{r['status']}，{r['note']} |")
    a("")
    a("第 7、8 段都参与过[候选比较](steel_1209_210sq08/结果.md)，不能再当作未见过的封存数据。")
    a("")
    a("### 3.5 备用归档（9 个文件）\n")
    a("`备用recordings/` 是归档目录：8 个文件在同名批次目录有原件，"
      "另 1 个（`280_130rec15_5.m4a`）的原件就在备用目录；sha256 见该目录的 "
      "`manifest.json`。归档原因：\n")
    a("| 文件 | 对应录音 | 归档原因 |")
    a("|---|---|---|")
    for item in reserve:
        rid = (steel_by_path.get(str(Path(item["source"]).resolve()).lower())
               or steel_by_name.get(Path(item["file"]).name, item["source_name"]))
        a(f"| `{item['file']}` | {rid} | {item['reason']} |")
    a("")

    # ---------------- 4 全部钢板录音
    a("## 4. 钢板 · 全部录音\n")
    a("按日期、板形、厚度、段号排序。各版本列为切片数，版本名见页首。"
      "“—”表示该版本没有这条录音的切片。“状态”仅相对 1211 快照。\n")
    a("| # | 录音 | 设备 | 格式 | 板形 | 厚度 | 段 | 时长 | 当前 | 上一版 | 论文 | mix_c | 固定面板 | 状态 | 备注 |")
    a("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for i, r in enumerate(steel, 1):
        a(f"| {i} | {r['recording']} | {r['device']} | {r['format']} | {r['shape']} | "
          f"{r['thickness']} | {r['take']} | {fmt_dur(r['duration_s'])} | "
          f"{r['n_current'] or '—'} | {r['n_previous'] or '—'} | {r['n_paper'] or '—'} | "
          f"{r['n_mix_c'] or '—'} | {r['n_panel'] or '—'} | "
          f"{r['status']} | {r['note']} |")
    a("")

    # ---------------- 5 棱柱
    a("## 5. 棱柱 · 383 条主数据\n")
    a("常规文件名为 `{边数}_{位置}_{转速档}_p.wav`，遮挡组沿用 `recodings_obs` 目录和原文件名。"
      "位置 6 个，边数 8 档，转速 8 档，组合 6×8×8 = 384，实到 383，缺 `recordings_l/8_l_160_p.wav`。"
      "表中数字为时长（秒），`—` 为缺。\n")
    gears = [80, 100, 120, 140, 160, 180, 200, 220]
    shapes = [3, 4, 5, 6, 7, 8, 10, 12]
    by_pos = defaultdict(dict)
    for r in main_prism:
        by_pos[r["position"]][(r["shape"], r["gear"])] = r["duration_s"]
    pos_label = {"c": "c（中）", "l": "l", "r": "r", "u1": "u1", "u2": "u2",
                 "c_blocked": "c_blocked（遮挡）"}
    for pos in ("c", "l", "r", "u1", "u2", "c_blocked"):
        a(f"### 位置 {pos_label[pos]}\n")
        a("| 边数 \\ 转速 | " + " | ".join(str(g) for g in gears) + " |")
        a("|---|" + "---:|" * len(gears))
        for shape in shapes:
            cells = []
            for g in gears:
                d = by_pos[pos].get((shape, g))
                cells.append(f"{d:.1f}" if d else "—")
            a(f"| {shape} | " + " | ".join(cells) + " |")
        a("")
    a(f"合计 {len(main_prism)} 条，"
      f"{sum(r['duration_s'] for r in main_prism) / 3600:.2f} 小时，"
      f"{sum(r['size_mb'] for r in main_prism) / 1000:.2f} GB。"
      "按 [441 Hz 基带生成脚本](../diffphys/prism/cache_baseband.py) 的扫描范围统计，未读取二进制缓存。\n")

    # ---------------- 6 扩展
    a("## 6. 棱柱 · 扩展录音（14 条）\n")
    a("`Recordings_extra/` 用扩展命名 `{边数}_{位置}_{转速}_{材料}_{偏心}_{故障}[_细节]`，"
      "原仓库只在本项目 README 里登记了字段顺序，没有给出 `f`/`t` 与 `c/h` 的取值含义；"
      "该批不在主数据扫描目录内。`4_c_200_p_f_f_1.wav` 的尾号 `1` 按原文件名保留，未推断含义。\n")
    a("| 文件 | 边数 | 位置 | 转速 | 偏心 | 故障 | 细节 | 时长 |")
    a("|---|---:|---|---:|---|---|---|---:|")
    for r in extra_prism:
        a(f"| `{Path(r['file']).name}` | {r['shape']} | {r['position']} | {r['gear']} | "
          f"{r['ecc']} | {r['defect']} | {r['detail'] or '—'} | {r['duration_s']:.1f}s |")
    a("")

    # ---------------- 7 测试
    a("## 7. 测试录音与仓库内复核切口\n")
    a("### 7.1 测试录音（6 条）\n")
    a("`test_recordings/` 是早期随手录的对照件，没有日期/板形命名，未进任何快照。\n")
    a("| 文件 | 时长 |")
    a("|---|---:|")
    test_dir = paths.steel_dir() / "test_recordings"
    for path in sorted(test_dir.glob("*.wav")):
        a(f"| `{path.name}` | {fmt_dur(duration(path))} |")
    a("")
    a("钢板目录 `pretest_out/` 下有预实验切片（56 条）、峰值图和两个演示音频，均不重复计入原始录音。\n")
    a("### 7.2 仓库内复核切口\n")
    a("`experiments/steel_*/` 下的 wav 是复核时的解码与候选切口"
      "（同名切片或同源解码），不是新录音，因此不在上面 124 条里重复计数。\n")
    a("| 目录 | wav 数 | 是什么 |")
    a("|---|---:|---|")
    for sub, what in [
        ("steel_1209_retake", "210sq 1.5 与 280×130 0.8 换录音复核：解码与候选切口"),
        ("steel_1211_retake", "1211 补录复核：解码与候选切口"),
        ("steel_1207_08_half", "0.8 首批初切复核"),
        ("steel_1209_210sq08", "210sq 0.8 第 7/8 段候选复核"),
    ]:
        n = len(list((ROOT / "experiments" / sub).rglob("*.wav")))
        a(f"| `experiments/{sub}` | {n} | {what} |")
    a("")

    # ---------------- 8 切片目录
    a("## 8. 切片目录 ↔ 数据集\n")
    a("钢板训练读的是切片；下表说明每个切片目录进了哪些快照"
      "（目录清单见 `diffphys/paths.py:steel_datasets`）。\n")
    datasets = paths.steel_datasets()
    abbr = {
        "0927": "0927", "expanded": "exp", "expanded_1206": "1206",
        "expanded_1206_all": "1206a", "expanded_1207": "1207",
        "expanded_1207_210sq56": "56", "expanded_1207_08_half": "08h",
        "expanded_1209_team": "team", "expanded_1209_210sq08_a": "a",
        "expanded_1209_210sq08_b": "b", "expanded_1209_210sq08_selected": "sel",
        "expanded_1209_210sq08_selected_right_extended": "ext",
        "expanded_1211_retake": "1211",
    }
    order = list(abbr)
    seen = OrderedDict()
    for ds, roots in datasets.items():
        for root in roots:
            seen.setdefault(root, set()).add(ds)
    a("| 切片目录 | 切片数 | " + " | ".join(abbr[d] for d in order) + " |")
    a("|---|---:|" + ":-:|" * len(order))
    for root, names in seen.items():
        if not root.is_dir():
            continue
        rel = root.relative_to(paths.steel_dir()).as_posix()
        cells = ["✓" if d in names else "" for d in order]
        a(f"| `{rel}` | {len(list(root.rglob('*.wav'))):,} | " + " | ".join(cells) + " |")
    a("")
    a("列名：`exp`=`expanded`（论文 943 条），`1206a`=`expanded_1206_all`，"
      "`56`=`expanded_1207_210sq56`，`08h`=`expanded_1207_08_half`，"
      "`team`=`expanded_1209_team`，`a/b/sel`=`expanded_1209_210sq08_{a,b,selected}`，"
      "`ext`=`expanded_1209_210sq08_selected_right_extended`，`1211`=`expanded_1211_retake`。\n")
    a("表中勾号表示扫描该目录，目录总数含可能被过滤的文件。"
      "从 `team` 的 1,895 片中去掉 210sq/0.8 第 5 段的 14 片，加入第 7 段的 15 片，得到 `sel` 的 1,896 片。"
      "随后将 110×70 的 0.8、1.0 和 150×100 的 1.0 三组旧切片全部换为 1211 补录，"
      "得到 1,896 − 154 + 176 = 1,918 片。\n")

    # ---------------- 9 复现
    a("## 9. 核对与复现\n")
    a("```powershell")
    a("python experiments/recordings_inventory.py   # 重新生成本清单和两个 CSV")
    a("python diffphys/paths.py                     # 确认数据目录解析")
    a("```\n")
    a("生成时用 `diffphys_experiments.scan_steel()` 扫描已登记的全部钢板快照，检查原始录音 SHA-256、"
      "两版并集、面板及 `mix_c` 的切片顺序、设备映射和快照指纹。"
      "录音时长对 WAV 读文件头，对 M4A 调 `ffprobe`。设备归属沿用采集批次，未逐条重解频谱。"
      "设备与通道差异见 [设备审计](steel_dataset_search/报告.md) §5。\n")
    a("已知限制：")
    a("")
    a("- `1211recordings/` 的文件名是下载副本名（`…(1).m4a`），清单已去掉 `(1)` 再解析；")
    a("- `1207recordings/220sq15_4` 文件名写 220sq，按 210sq 计（沿用手工修正）；")
    a("- `1209_teammaterecordings/decoded_wav/` 是 M4A 的本机转码，不重复计数；")
    a("- 150×100 mm 的 1.0 mm 当前仍只有 2 段（1211 第 5/6 段替换了 0927 的两段），"
      "110×70 的 0.8 mm 从 4 段减到 3 段（1211 第 5–7 段）。"
      "实验团队已确认测量和标记。清单核对文件与元数据，不对声学对齐作判断。")

    out = ROOT / "experiments" / "recordings_inventory.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out)
    print("wrote", steel_csv)
    print("wrote", prism_csv)
    print("steel", len(steel), "prism", len(prism), "reserve", len(reserve))
    print("status", Counter(r["status"] for r in steel))
    print("current clips", sum(r["n_current"] for r in steel),
          "prev", sum(r["n_previous"] for r in steel))


if __name__ == "__main__":
    main()
