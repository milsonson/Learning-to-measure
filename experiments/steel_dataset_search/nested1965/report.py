"""Generate the Chinese report, paper-data comparison, acceptance JSON and file hashes."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import common as C
import npaths as P
import preflight as pre
import fit as F
import choice as chooser
import score as S
import verify as V

CN = C.C
G = C.G
T = C.T


def f2(x):
    return f"{float(x):.2f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def old_joint_structure():
    old = C.read_json(P.OLD_SELECT_LOCK)
    vals = [old["results"][g]["choices"]["joint"]["first"] for g in G]
    struct = Counter()
    state = Counter()
    comp = Counter()
    for m in vals:
        t = S.traits(m)
        struct[(t["band"], t["compression"])] += 1
        state[t["state"]] += 1
        comp[t["compression"]] += 1
    return struct, state, comp


def new_joint_structure(selection):
    vals = [selection[g]["choices"]["joint"]["first"] for g in G]
    struct = Counter()
    state = Counter()
    comp = Counter()
    for m in vals:
        t = S.traits(m)
        struct[(t["band"], t["compression"])] += 1
        state[t["state"]] += 1
        comp[t["compression"]] += 1
    return struct, state, comp


def main():
    protocol = C.read_json(P.PROTOCOL_LOCK)
    selection = chooser.validate()
    totals = {r["menu"]: r for r in C.csv_rows(P.TOTALS)}
    s4 = C.csv_rows(P.S4)
    struct = C.csv_rows(P.STRUCT_FREQ)
    paper = C.read_json(P.PAPER_COMPARE_JSON)
    tasks = F.rows()
    fit_rows = []
    for t in tasks:
        j = C.read_json(C.fit_ref(t["candidate"], t["outer_g"], t["validation_shape"]))
        fit_rows.append(j)
    sum_fit_seconds = sum(j["seconds"] for j in fit_rows)
    max_gpu = max(j["gpu_max_memory_allocated"] for j in fit_rows)
    workers = []
    wdir = P.AUD / "工作进程"
    if wdir.exists():
        for p in sorted(wdir.glob("*.json")):
            workers.append(C.read_json(p))
    pilot = C.read_json(P.PILOT)
    pilot_text = (
        "两项试跑均复现原训练哈希、步数、初始化、批序、随机状态、训练损失摘要及旧 331 片四格计数"
        if pilot["all_reproduced"] and pilot["all_reloaded"]
        else "试跑存在未复现或重载不一致，详见审计/试跑.json"
    )
    created = datetime.fromisoformat(protocol["created"])
    elapsed_minutes = (datetime.now().astimezone() - created).total_seconds() / 60

    old_struct, old_state, old_comp = old_joint_structure()
    new_struct, new_state, new_comp = new_joint_structure(selection)
    top_count = max(new_struct.values())
    top_structs = [f"{b}/{c}" for (b, c), n in sorted(new_struct.items()) if n == top_count]
    gaussian_log_count = new_struct.get(("gaussian", "log"), 0)
    joint = selection
    log_folds = sum(S.traits(joint[g]["choices"]["joint"]["first"])["compression"] == "log" for g in G)
    learned_folds = sum(S.traits(joint[g]["choices"]["joint"]["first"])["state"] == "learned" for g in G)
    frozen_folds = 9 - learned_folds
    used_old_struct, _, _ = old_joint_structure()
    old_top = max(used_old_struct.values())

    # Preliminary read-only checks (file-hash check is added after the manifest is written).
    checks_pre = V.collect(with_file_hashes=False)
    passed = checks_pre["passed"]
    failed = checks_pre["failed"]

    # Joint per-fold selection table.
    outer_by_menu_g = {(r["menu"], r["g"]): r for r in C.csv_rows(P.OUTER)}
    joint_fold_rows = []
    for g in G:
        sel = selection[g]["choices"]["joint"]
        joint_fold_rows.append(
            [
                g,
                sel["first"],
                sel["second"],
                f2(100 * float(__import__("fractions").Fraction(sel["gap"]))),
                f2(outer_by_menu_g[("joint", g)]["outer"]),
                sel["ties"] == [sel["first"]] and "否" or ",".join(sel["ties"]),
            ]
        )

    # Structure frequency table, all menus.
    struct_rows = []
    for r in struct:
        struct_rows.append(
            [r["menu"], r["band"], r["compression"], int(r["n"]), "是" if str(r["is_top"]) == "True" else "否"]
        )

    # Menu result table.
    menu_rows = []
    for name in ("joint", "frozen", "learned", "same6", "fixed_L8", "fixed_F8"):
        r = totals[name]
        menu_rows.append(
            [
                name,
                f2(r["score"]),
                f2(float(r["score"]) - float(totals["fixed_L8"]["score"])),
                f2(float(r["score"]) - float(totals["fixed_F8"]["score"])),
                f2(r["minimum"]),
                r["min_cell"],
                f2(r["last3"]),
            ]
        )

    # S4 rows.
    s4_rows = []
    for r in s4:
        s4_rows.append(
            [
                r["left"],
                r["right"],
                f2(r["estimate"]),
                f"[{f2(r['low'])}, {f2(r['high'])}]",
                f"{r['wins']}/{r['ties']}/{r['losses']}",
                f"{float(r['p']):.4g}",
                f"{float(r['holm']):.4g}",
            ]
        )

    # Old-vs-new joint selection per fold.
    old_sel = C.read_json(P.OLD_SELECT_LOCK)
    change_rows = []
    for g in G:
        old_m = old_sel["results"][g]["choices"]["joint"]["first"]
        new_m = selection[g]["choices"]["joint"]["first"]
        change_rows.append([g, old_m, new_m, "不变" if old_m == new_m else "变化"])

    file_links = (
        "[外折.csv](外折.csv) · [总表.csv](总表.csv) · [逐格.csv](逐格.csv) · "
        "[混淆.csv](混淆.csv) · [频次.csv](频次.csv) · [结构频次.csv](结构频次.csv) · "
        "[配对.csv](配对.csv) · [S4检验.csv](S4检验.csv) · "
        "[外层逐片.csv](外层逐片.csv) · [候选逐片.csv](候选逐片.csv) · "
        "[候选外折.csv](候选外折.csv) · [候选逐格.csv](候选逐格.csv) · "
        "[候选总表.csv](候选总表.csv) · "
        "[内层排序.csv](内层排序.csv) · [菜单选择.csv](菜单选择.csv) · "
        "[选择锁.json](选择锁.json) · [内层计数.csv](内层计数.csv) · "
        "[复用来源.csv](复用来源.csv) · [重算来源.csv](重算来源.csv) · "
        "[复用拟合.csv](审计/复用拟合.csv)"
    )

    top_text = "、".join(top_structs)
    log_text = f"联合菜单 9 折中 log 被选中 {log_folds} 折；学习态 {learned_folds} 折、冻结态 {frozen_folds} 折。高斯频带与对数的组合 {gaussian_log_count} 折，是否仍为最高频：{'是' if gaussian_log_count == top_count else '否'}。"
    top_text = f"最高频结构为 {top_text}，各 {top_count} 折。" if len(top_structs) > 1 else f"最高频结构为 {top_text}，{top_count} 折。"
    if len(top_structs) > 1:
        top_text += " 最高频出现并列，以上全部列出。"

    report = f"""# 钢板四分类 1,965 片嵌套交叉验证补做报告

{protocol['created']} 开始 · 仅限钢板嵌套补做 · 种子 42 · 训练池 T = 1,965 片

## 一、先回答计划中的问题

{log_text} {top_text}

联合菜单相对两个固定参照的差及配对区间（百分数，单位为百分点；差值为未舍入分数的差；95% 分位区间来自 20,000 次板形配对重采样）：

{md_table(['左', '右', '差值', '95% 区间', '胜/平/负', '符号翻转 p', 'S4 Holm'], s4_rows)}

固定参照取种子 42 的 route_0 学习 L8 与冻结 F8。固定 L8 为 {f2(totals['fixed_L8']['score'])}%，固定 F8 为 {f2(totals['fixed_F8']['score'])}%。沿用旧 plan6 联合选择、但只换 T 外测的诊断分为 {f2(paper['new_T_1965']['nested_old_selection_on_T'])}%。旧选择九折均为学习态。

## 二、口径与结果

- 内层验证和外层测试都只使用 T；原 2,072 片面板中的 107 片不再进入正式内验或外测。它们全部属于 110×70，其中 0.8 mm 新录音 55 片、1.0 mm 旧录音 52 片，共 5 段。
- 内层每折 32 格等权，外层每折 36 格等权；九外折等权。
- 120 个新双留出拟合只补 110×70 的内层验证；其余 420 个内层拟合和 135 个外层候选折按原文件复用。新内层计数 4,320 行，其中 240 行替换、4,080 行复用。每个新拟合另保存于 `拟合/<model>/<key>/result.json` 独立子目录（硬链接或副本），平铺 JSON 保留为兼容旧路径的规范入口。
- 每折训练身份、候选、配置和旧文件 SHA-256 已核验；{pilot_text}。

{md_table(['选择规则/固定参照', '外层 %', '相对固定 L8', '相对固定 F8', '最低格 %', '最低格', '最低三格均值 %'], menu_rows)}

逐折选择、每菜单频次、结构频次、混淆矩阵、逐格召回、外层逐片和配对数据见：{file_links}。

### 联合菜单的逐折选择

{md_table(['外留板形', '首位', '次位', '内层差 / 点', '外层 %', '首位并列'], joint_fold_rows)}

### 结构频次（学习与冻结合并）

{md_table(['菜单', '频带', '压缩', '折数', '最高频'], struct_rows)}

## 三、复现入口、依赖与耗时

新增代码全部位于 `experiments/steel_dataset_search/nested1965/`，实际入口为：

```powershell
python -B experiments/steel_dataset_search/nested1965/preflight.py
python -B experiments/steel_dataset_search/nested1965/pilot.py
python -B experiments/steel_dataset_search/nested1965/fit.py --part 0 --count 6
python -B experiments/steel_dataset_search/nested1965/fit.py --part 1 --count 6
python -B experiments/steel_dataset_search/nested1965/fit.py --part 2 --count 6
python -B experiments/steel_dataset_search/nested1965/fit.py --part 3 --count 6
python -B experiments/steel_dataset_search/nested1965/fit.py --part 4 --count 6
python -B experiments/steel_dataset_search/nested1965/fit.py --part 5 --count 6
python -B experiments/steel_dataset_search/nested1965/merge.py
python -B experiments/steel_dataset_search/nested1965/choice.py
python -B experiments/steel_dataset_search/nested1965/score.py
python -B experiments/steel_dataset_search/nested1965/report.py
python -B experiments/steel_dataset_search/nested1965/verify.py
```

环境：Python 3.12.4、PyTorch 2.5.1+cu121、CUDA 12.1、NVIDIA GeForce RTX 4060 Laptop GPU、NumPy 2.1.3；线程数 {protocol['threads']}，deterministic={protocol['deterministic']}，cudnn.deterministic={protocol['cudnn_deterministic']}，cudnn.benchmark={protocol['benchmark']}，tf32={protocol['tf32']}。与旧锁环境一致：{protocol['environment_matches_old']}。

120 个新拟合的进程内累计耗时 {sum_fit_seconds:.1f} 秒（约 {sum_fit_seconds/60:.1f} 分钟）；每项包含 40 轮训练、T 预测、重载检查与训练侧读数统计。试跑两项拟合耗时 {pilot['elapsed_seconds']:.1f} 秒，平均每项 {pilot['observed_mean_seconds_per_fit']:.1f} 秒。实际并发为 {len(workers) if workers else '按试跑结果决定'} 个 worker；各 worker 记录见 `审计/工作进程/`。GPU 单进程显存峰值最大值约 {max_gpu/1024**2:.0f} MiB（仅记录分配峰值，不是总显存占用）。从协议锁写入至报告生成共 {elapsed_minutes:.1f} 分钟。

任何偏差：本次保留旧 2,072 行会话索引和旧谱图缓存只读，不写入旧目录；正式训练、内验和外测均按 T 取样。试跑后只修复汇总脚本对缺失 `train_seconds` 字段的读取，并把 worker 会话环境改写到 `审计/运行环境.json`，避免覆盖协议审计的环境快照；训练代码未改，两项已完成的试跑拟合未重训。协议源哈希已按修正后的汇总脚本和公共辅助模块更新，训练结果身份仍按旧 key 核验。没有重训外层，没有改旧源码、旧锁、旧验收、论文或图件。

## 四、验收

预验收（不含文件哈希校验）通过 {passed} 项，失败 {failed} 项。最终验收以 [验收.json](验收.json) 为准；文件哈希见 [文件哈希.json](文件哈希.json)，运行 `python -B experiments/steel_dataset_search/nested1965/verify.py` 可独立复验。本次未修改论文正文或图件。

论文数据对照见 [论文数据对照.md](论文数据对照.md)。
"""
    P.REPORT.write_text(report, encoding="utf-8")

    # Paper data comparison markdown and JSON enrichment.
    paper["joint_structure_old"] = {f"{b}/{c}": n for (b, c), n in sorted(old_struct.items())}
    paper["joint_structure_new"] = {f"{b}/{c}": n for (b, c), n in sorted(new_struct.items())}
    paper["joint_state_old"] = dict(old_state)
    paper["joint_state_new"] = dict(new_state)
    paper["joint_compression_old"] = dict(old_comp)
    paper["joint_compression_new"] = dict(new_comp)
    paper["joint_log_folds_new"] = log_folds
    paper["joint_learned_folds_new"] = learned_folds
    paper["joint_frozen_folds_new"] = frozen_folds
    paper["joint_top_structures_new"] = top_structs
    paper["line_number_note"] = (
        "计划引用中文 V3 main.tex 第391行和图3a；当前输出/paper_zh_v3/paper_zh/main.tex 共623行，"
        "嵌套主结果段落在第374行，图3a为 fig:contrib 的 a 面板。"
        "当前第391行是“学习频带、冻结时间窗 88.45”的消融行，不属于本轮补做；"
        "第628行不存在，局限段落在第615行。"
    )
    C.write_json(P.PAPER_COMPARE_JSON, paper)
    paper_md = f"""# 论文数据对照｜1,965 片嵌套补做

本轮只做数据核对，不改论文正文或图件。

## 1. 主结果

{md_table(['量', '旧值（plan6，2,072 片）', '新值（T，1,965 片）', '变化'], [
    ['固定 L8（种子 42，学习 lr 1e-3）', f2(old_plan := paper['old_plan6_2072']['fixed_L8_seed42']), f2(paper['new_T_1965']['fixed_L8_seed42']), f2(paper['new_T_1965']['fixed_L8_seed42'] - old_plan)],
    ['固定 F8（种子 42，冻结 lr 0）', f2(old_plan := paper['old_plan6_2072']['fixed_F8_seed42']), f2(paper['new_T_1965']['fixed_F8_seed42']), f2(paper['new_T_1965']['fixed_F8_seed42'] - old_plan)],
    ['嵌套 joint', f2(old_plan := paper['old_plan6_2072']['joint']), f2(paper['new_T_1965']['joint']), f2(paper['new_T_1965']['joint'] - old_plan)],
    ['嵌套 frozen', f2(old_plan := paper['old_plan6_2072']['frozen']), f2(paper['new_T_1965']['frozen']), f2(paper['new_T_1965']['frozen'] - old_plan)],
    ['嵌套 learned', f2(old_plan := paper['old_plan6_2072']['learned']), f2(paper['new_T_1965']['learned']), f2(paper['new_T_1965']['learned'] - old_plan)],
    ['嵌套 same6', f2(old_plan := paper['old_plan6_2072']['same6']), f2(paper['new_T_1965']['same6']), f2(paper['new_T_1965']['same6'] - old_plan)],
    ['joint − L8', f2(old_plan := paper['old_plan6_2072']['joint_minus_L8']), f2(paper['new_T_1965']['joint_minus_fixed_L8']), f2(paper['new_T_1965']['joint_minus_fixed_L8'] - old_plan)],
    ['joint − F8', f2(old_plan := paper['old_plan6_2072']['joint_minus_F8']), f2(paper['new_T_1965']['joint_minus_fixed_F8']), f2(paper['new_T_1965']['joint_minus_fixed_F8'] - old_plan)],
    ['same6 − frozen', f2(old_plan := paper['old_plan6_2072']['same6_minus_frozen']), f2(paper['new_T_1965']['same6_minus_frozen']), f2(paper['new_T_1965']['same6_minus_frozen'] - old_plan)],
])}

旧选择只换 T 外测的诊断分为 {f2(paper['new_T_1965']['nested_old_selection_on_T'])}%。计划校验参照约为：固定 L8 90.81%、固定 F8 85.85%、旧选择换外测 88.62%；实际值如上，三者均应按未舍入结果核对。

## 2. 图 3a 的联合选择

旧 plan6 联合选择九折均为学习态；结构计数（合并学习/冻结）为 {', '.join(f'{k}: {v}' for k, v in sorted(paper['joint_structure_old'].items()))}。

新补做联合选择：log 选中 {log_folds}/9 折，学习 {learned_folds}/9 折、冻结 {frozen_folds}/9 折；结构计数为 {', '.join(f'{k}: {v}' for k, v in sorted(paper['joint_structure_new'].items()))}。最高频结构：{'、'.join(top_structs)}（各 {top_count} 折）{('；出现并列，全部列出' if len(top_structs) > 1 else '')}。

若最高频结构与旧稿不同或并列，图 3a 的文字表述和图件需要另行核对；本轮不替换图件，固定 L8 仍保留为原有参照。

### 联合选择的逐折旧/新

{md_table(['外留板形', '旧 plan6 joint 首位', '新 joint 首位', '变化'], change_rows)}

## 3. 受影响的论文事实

{md_table(['论文位置（计划行号）', '当前中文 V3 语义位置', '旧事实', '新事实/本轮影响'], [
    ['391', '当前第 391 行是消融表“学习频带、冻结时间窗 88.45”，不是嵌套主结果；嵌套主结果在当前第 374 行', '88.45% 为固定 2,072 片三 seed 口径', '不因本轮嵌套补做变化；不要把 88.45 当作嵌套结果'],
    ['图 3a', 'fig:contrib a，九折联合选择的结构频数', f"高斯/对数 {old_struct.get(('gaussian','log'),0)} 折，其余为升余弦/对数 {old_struct.get(('cosine','log'),0)} 折、矩形/对数 {old_struct.get(('rectangle','log'),0)} 折", f"新计数：{'、'.join(f'{k}={v}' for k,v in sorted(paper['joint_structure_new'].items()))}；最高频 {('、'.join(top_structs))}"],
    ['151', '当前第 151 行为空行；对应第 150–155 行的系统/钢板段，评估口径陈述见第 261 行', '训练池 1,965、评测并集 2,072、107 片仅在评估集', '本轮内验和外测都只用 T=1,965；107 片退出嵌套计分；固定三 seed 主表仍是 2,072 口径'],
    ['266', '当前第 266 行为空行；训练与统计段在第 265/267 行', '嵌套只使用种子 42、其余八种板形 32 格', '训练设置不变；变化的是内验 110×70 由 331 片改为 T 的 224 片，外测 110×70 同样只取 T'],
    ['354', '当前第 354 行为路线表分隔线；路线表在第 355–367 行', '主表为固定 2,072 片的三种子均值', '本轮不替换路线表；若新增 T-only 嵌套对照，应与三 seed 主表分开写'],
    ['372', '当前第 372 行为路线比较段；嵌套结果段落在第 374 行', '88.08、89.87、84.49、−1.79、−4.34 至 −0.24、+3.59', '嵌套主结果改为本轮 T-only 结果；固定 L8/F8 参照仍按种子 42 保留'],
    ['628', '当前文件仅 623 行；局限段落在第 615 行', '嵌套选择与评测的边界说明', '需补充“内验和外测同为 T、107 片不进入嵌套”的范围说明；不能把本轮结果当作独立新数据验证'],
])}

## 4. 数值边界

本轮只复核固定 mix_c、已定候选和超参数下的结构选择；它不重新验证训练池、候选库、学习率或非专家使用。内验和外测都限定为 T 后，嵌套结果与旧 2,072 片结果不可直接混报。
"""
    P.PAPER_COMPARE.write_text(paper_md, encoding="utf-8")

    # Write a manifest of all new files except the two self-referential meta files.
    files = {}
    for path in sorted(P.O.rglob("*")):
        if not path.is_file():
            continue
        if path in (P.FILE_HASHES, P.ACCEPTANCE):
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        files[C.rel(path)] = C.sha(path)
    C.write_json(
        P.FILE_HASHES,
        {
            "when": C.now(),
            "files": files,
            "excluded": [C.rel(P.FILE_HASHES), C.rel(P.ACCEPTANCE), "__pycache__"],
        },
    )

    # Final acceptance includes the file-hash check. The acceptance file itself is
    # intentionally not in the manifest to avoid a self-referential hash.
    checks = V.collect(with_file_hashes=True)
    C.write_json(P.ACCEPTANCE, checks)
    print(
        "report complete",
        "checks",
        checks["passed"],
        "/",
        len(checks["checks"]),
        "failed",
        checks["failed"],
        "files",
        len(files),
        C.now(),
        flush=True,
    )
    if not checks["all_ok"]:
        print("FAILED CHECKS", [c["name"] for c in checks["checks"] if not c["ok"]], flush=True)


if __name__ == "__main__":
    main()
