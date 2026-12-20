#!/usr/bin/env python3
"""数据位置：全部脚本的唯一入口。别在别处写本机绝对路径。

打包给别人时，别人拿到的应该是下面这个布局（`<包根>` 就是本文件的上两级）::

    <包根>/
    ├── diffphys/                        代码：dpf/ scripts/ prism/ paper/ slides/ results_*
    ├── data/
    │   ├── steel/                       钢板：闪光激励的 943 条切片
    │   │   ├── recording_clips/             0927 那批，304 条
    │   │   ├── recordings_clips_1018/       1018 那批，319 条
    │   │   ├── recordings_clips_1020/       1020 那批，218 条
    │   │   ├── recordings_clips_1021/       1021 那批，102 条
    │   │   ├── recordings_clips_1206/       1206 那批，1.5 mm 切片
    │   │   ├── recordings_clips_1207/       1207 新录的 1.5 mm 切片
    │   │   ├── recordings_clips_1209_210sq08/   0.8 mm 方板第 5 段的候选与选定切片
    │   │   ├── recordings_clips_1211_retake/    110×70 和 150×100 矩形板补录切片
    │   │   ├── 1206recordings/、1207recordings/   原录音，用于录音复核
    │   │   └── baselines/                   原基线代码，须含 scripts/baseline_experiments.py
    │   └── prism/                       棱柱：383 条 wav
    │       └── Recordings/                  6 个安装位置子目录
    │           ├── recordings/               位置 c，       64 条
    │           ├── recordings_l/             位置 l，       63 条（缺 8 边 / 160 档那一条）
    │           ├── recordings_r/             位置 r，       64 条
    │           ├── recordings_u1/            位置 u1，      64 条
    │           ├── recordings_u2/            位置 u2，      64 条
    │           └── recodings_obs/            位置 c_blocked，64 条（目录名少个 r，原仓库如此）
    └── data.local.json                  （可选）本机开发用，**打包前删掉**

解析顺序，先命中先用：

1. 环境变量 ``DPF_DATA`` / ``DPF_STEEL`` / ``DPF_BASELINES`` / ``DPF_PRISM``
2. ``<包根>/data.local.json`` 里的同名字段 ``data`` / ``steel`` / ``baselines`` / ``prism``
3. 上面的默认布局

第 2 条用于数据不在默认布局时，用一个不随包发布的 ``data.local.json`` 指向本机位置。

自查（换机器时先跑这个）::

    python diffphys/paths.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_LOCAL_FILE = PACKAGE_ROOT / "data.local.json"

#: 钢板四个切片目录，`expanded` 数据集就是这四份的并集（共 943 条）。
STEEL_CLIP_DIRS = (
    "recording_clips",
    "recordings_clips_1018",
    "recordings_clips_1020",
    "recordings_clips_1021",
)
STEEL_1206_ALL = "expanded_1206_all"
STEEL_210SQ_RETAKE = "expanded_1207_210sq56"
STEEL_08_HALF = "expanded_1207_08_half"
STEEL_TEAM_RETAKE = "expanded_1209_team"
STEEL_210SQ08_RETAKES = {variant: f"expanded_1209_210sq08_{variant}" for variant in ("a", "b", "selected")}
#: Right-extended snapshot for the window-length experiment: same 1,896 events,
#: right edge extended from the source recordings (see
#: experiments/steel_band_study/followup_window/build_extended.py).
STEEL_210SQ08_EXTENDED = "expanded_1209_210sq08_selected_right_extended"
STEEL_1211_RETAKE = "expanded_1211_retake"
STEEL_1211_REPLACEMENTS = frozenset({("110x70", "0.8"), ("110x70", "1.0"), ("150x100", "1.0")})


def _local_config() -> dict:
    """读 <包根>/data.local.json；没有就返回空。格式坏了要明确报错，不静默回落。"""
    if not _LOCAL_FILE.is_file():
        return {}
    try:
        return json.loads(_LOCAL_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{_LOCAL_FILE} 不是合法 JSON：{exc}") from exc


def _pick(env: str, key: str, default: Path) -> Path:
    """环境变量 > data.local.json > 默认布局。"""
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser().resolve()
    raw = _local_config().get(key)
    if raw:
        return Path(raw).expanduser().resolve()
    return default


def data_root() -> Path:
    """data/ 的根。"""
    return _pick("DPF_DATA", "data", PACKAGE_ROOT / "data")


def steel_dir() -> Path:
    """钢板切片目录所在的那一层。"""
    return _pick("DPF_STEEL", "steel", data_root() / "steel")


def baselines_dir() -> Path:
    """原基线仓库（只被 import，不修改）。"""
    return _pick("DPF_BASELINES", "baselines", steel_dir() / "baselines")


def prism_dir() -> Path:
    """棱柱仓库根，下面要有 Recordings/。"""
    return _pick("DPF_PRISM", "prism", data_root() / "prism")


def steel_1206_clips() -> Path:
    """1206 批次的人工筛选切片（其中含复制件）。"""
    return steel_dir() / "recordings_clips_1206"


def steel_1207_clips() -> Path:
    """1207 批次的人工筛选切片。"""
    return steel_dir() / "recordings_clips_1207"


def steel_210sq_retake_clips() -> Path:
    """210sq 1.5 mm takes 5 and 6, cut separately from the archived batches."""
    return steel_dir() / "recordings_clips_1207_210sq56"


def steel_08_half_clips() -> Path:
    """First set of 0.8 mm clips, kept as a separate source batch."""
    return steel_dir() / "recordings_clips_1207_08_half"


def steel_team_clips() -> Path:
    """Reviewed 0.8 mm supplement and team-device replacements."""
    return steel_dir() / "recordings_clips_1209_teammate"


def steel_210sq08_clips(variant: str) -> Path:
    """One candidate or the selected replacement for 210sq 0.8 mm take 5."""
    if variant not in STEEL_210SQ08_RETAKES:
        raise ValueError(f"Unknown 210sq 0.8 mm replacement: {variant}")
    return steel_dir() / "recordings_clips_1209_210sq08" / variant


def steel_210sq08_extended_clips() -> Path:
    """Same 1,896 events with the right edge extended from the source recordings."""
    return steel_dir() / "recordings_clips_1209_210sq08_right_extended"


def steel_1211_retake_clips() -> Path:
    """Reviewed replacement clips for the three 1211 shape/thickness groups."""
    return steel_dir() / "recordings_clips_1211_retake"


def steel_reserve_recordings() -> Path:
    """Source recordings reserved from the team-device snapshot."""
    return steel_dir() / "备用recordings"


def steel_raw_recordings(batch: str) -> Path:
    """Original steel WAVs and source media for a recording batch."""
    return steel_dir() / f"{batch}recordings"


def steel_datasets() -> dict[str, tuple[Path, ...]]:
    """与 ``diffphys_experiments.DATASETS`` 同形：数据集名 -> 若干切片目录。

    - ``0927``：最早那批 304 条；
    - ``expanded``：四批并集 943 条（论文用的就是这个）。
    - ``expanded_1206``：前四批加 1206 的 1.5 mm 切片。
    - ``expanded_1206_all``：使用相同目录，保留 1206 的全部切片文件。
    - ``expanded_1207``：前四批加 1206、1207 的去重切片。
    - ``expanded_1207_210sq56``：210sq 的第 5、6 段替换 1206 的第 1、2 段。
    - ``expanded_1207_08_half``：在第 5、6 段替换版上加入首批 0.8 mm。
    - ``expanded_1209_team``：补齐 0.8 mm 第 3、4 段，三对组员第 5、6 段替换对应第 1、2 段。
    - ``expanded_1209_210sq08_a/b/selected``：各自替换 1209 快照中 210sq 的 0.8 mm 第 5 段。
    - ``expanded_1209_210sq08_selected_right_extended``：与 selected 同一批 1,896 个事件，
      右端按源录音补齐到支持 300 ms 观测，左端、对齐帧与峰值幅度保持不变。
    - ``expanded_1211_retake``：以 selected 为底，整组替换 110×70 的 0.8/1.0 mm 和 150×100 的 1.0 mm。
    """
    expanded = tuple(steel_dir() / name for name in STEEL_CLIP_DIRS)
    expanded_1206 = (*expanded, steel_1206_clips())
    expanded_1207 = (*expanded_1206, steel_1207_clips())
    retake = (*expanded_1207, steel_210sq_retake_clips())
    team = (*expanded_1207, steel_08_half_clips(), steel_team_clips())
    return {"0927": expanded[:1], "expanded": expanded,
            "expanded_1206": expanded_1206, STEEL_1206_ALL: expanded_1206,
            "expanded_1207": expanded_1207,
            STEEL_210SQ_RETAKE: retake, STEEL_08_HALF: (*retake, steel_08_half_clips()),
            STEEL_TEAM_RETAKE: team,
            **{name: (*team, steel_210sq08_clips(variant)) for variant, name in STEEL_210SQ08_RETAKES.items()},
            STEEL_210SQ08_EXTENDED: (steel_210sq08_extended_clips(),),
            STEEL_1211_RETAKE: (*team, steel_210sq08_clips("selected"), steel_1211_retake_clips())}


def prism_recordings() -> Path:
    """棱柱 383 条 wav 的目录。"""
    return prism_dir() / "Recordings"


def spec_cache(dataset: str = "expanded") -> Path:
    """钢板谱图缓存（约 490 MB）。**生成物**，首次训练/画图时自动重建。"""
    name = "spec_44k.pt" if dataset in ("0927", "expanded") else f"spec_44k_{dataset}.pt"
    return PACKAGE_ROOT / "diffphys" / "cache" / name


def prism_baseband() -> Path:
    """棱柱基带缓存（约 25 MB）。**生成物**，由 prism/cache_baseband.py 写出。"""
    return PACKAGE_ROOT / "diffphys" / "prism" / "cache" / "baseband.pt"


def describe() -> str:
    """一行一项，给换机器的人和交接的人看。"""
    lines = [
        f"包根          {PACKAGE_ROOT}",
        f"数据根        {data_root()}",
        f"钢板切片      {steel_dir()}    {'OK' if steel_dir().is_dir() else '缺失'}",
        f"钢板 1206     {steel_1206_clips()}    {'OK' if steel_1206_clips().is_dir() else '缺失（1206/1207 数据集需要）'}",
        f"钢板 1207     {steel_1207_clips()}    {'OK' if steel_1207_clips().is_dir() else '缺失（仅 expanded_1207 需要）'}",
        f"原基线代码    {baselines_dir()}    {'OK' if (baselines_dir() / 'scripts').is_dir() else '缺失'}",
        f"棱柱仓库      {prism_dir()}    {'OK' if prism_dir().is_dir() else '缺失'}",
        f"棱柱录音      {prism_recordings()}    {'OK' if prism_recordings().is_dir() else '缺失'}",
        f"钢板谱图缓存  {spec_cache()}    {'OK' if spec_cache().is_file() else '缺（首次训练自动重建）'}",
        f"棱柱基带缓存  {prism_baseband()}    {'OK' if prism_baseband().is_file() else '缺（跑 prism/cache_baseband.py）'}",
    ]
    if _LOCAL_FILE.is_file():
        lines.append(f"本机覆盖      {_LOCAL_FILE}（打包前删掉）")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
