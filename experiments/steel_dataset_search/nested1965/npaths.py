"""Paths and constants for the isolated 1,965-panel nested cross-validation rerun.

This module deliberately imports only the standard library.  The selector can
therefore use it without importing any data, model or outer-prediction module.
"""
from __future__ import annotations

from pathlib import Path

O = Path(__file__).resolve().parent
D = O.parent
ROOT = D.parents[1]

PLAN = ROOT / "钢板四分类_1965片_嵌套交叉验证补做计划.md"
OLD_PROTOCOL = D / "plan5" / "protocol.json"
OLD_TRAIN_POOL = D / "diagnostics" / "plan4" / "训练池.json"
OLD_PANEL = D / "评测清单.json"
PANEL_CSV = ROOT / "data" / "manifests" / "panel.csv"
OLD_INNER = D / "plan6" / "嵌套"
OLD_COUNTS = OLD_INNER / "内层计数.csv"
OLD_REFS = D / "plan6" / "审计" / "内折引用.csv"
OLD_CAND_REFS = OLD_INNER / "候选引用.csv"
OLD_FITS = OLD_INNER / "拟合"
OLD_LOCK = D / "plan6" / "协议锁.json"
OLD_FILE_HASH = D / "plan6" / "文件哈希.json"
OLD_INNER_ACCEPTANCE = D / "plan6" / "审计" / "内层验收.json"
OLD_SELECT_LOCK = OLD_INNER / "选择锁.json"
OLD_ACCEPTANCE = D / "plan6" / "验收.json"
OLD_CACHE = D / "diagnostics" / "plan4" / "scratch" / "spec.pt"

AUD = O / "审计"
FITS = O / "拟合"
PROTOCOL_LOCK = O / "协议锁.json"
COUNTS = O / "内层计数.csv"
REUSE = O / "复用来源.csv"
RECOMPUTED = O / "重算来源.csv"
RANKING = O / "内层排序.csv"
MENU_CHOICES = O / "菜单选择.csv"
SELECT_LOCK = O / "选择锁.json"
OUTER = O / "外折.csv"
TOTALS = O / "总表.csv"
FREQ = O / "频次.csv"
STRUCT_FREQ = O / "结构频次.csv"
CELLS = O / "逐格.csv"
CONFUSION = O / "混淆.csv"
PAIRS = O / "配对.csv"
S4 = O / "S4检验.csv"
OUTER_ROWS = O / "外层逐片.csv"
CANDIDATE_ROWS = O / "候选逐片.csv"
CANDIDATE_FOLDS = O / "候选外折.csv"
CANDIDATE_CELLS = O / "候选逐格.csv"
CANDIDATE_TOTAL = O / "候选总表.csv"
REPORT = O / "结果报告.md"
PAPER_COMPARE = O / "论文数据对照.md"
PAPER_COMPARE_JSON = O / "论文数据对照.json"
ACCEPTANCE = O / "验收.json"
FILE_HASHES = O / "文件哈希.json"
PILOT = AUD / "试跑.json"
PREFLIGHT = AUD / "预检.json"
TASKS = AUD / "任务清单.csv"
SPLITS = AUD / "划分.csv"
SOURCE_TABLE = AUD / "来源表.csv"
EXCLUSION_TABLE = AUD / "排除清单.csv"
OLD_FIT_AUDIT = AUD / "旧拟合核对.csv"
OLD_SELECTION = AUD / "旧选择复现.json"
ENVIRONMENT = AUD / "环境.json"
SESSION_CACHE = O / "缓存"

# Candidate order from plan5/protocol.json, frozen before learned.
FROZEN_INDICES = (0, 1, 2, 6, 7, 9)
LEARNED_INDICES = (0, 1, 2, 3, 5, 6, 7, 8, 9)
MENU_ORDER = tuple([f"route_{i}/frozen" for i in FROZEN_INDICES] + [f"route_{i}/learned" for i in LEARNED_INDICES])
# The 120 new fits are indexed by outer shape g != 110x70.
PILOT_OUTER = "150x100"
PILOT_CANDIDATES = ("route_0/frozen", "route_3/learned")
PILOT_PAIR = ("110x70", "150x100")
TARGET_SHAPE = "110x70"
SEED = 42
