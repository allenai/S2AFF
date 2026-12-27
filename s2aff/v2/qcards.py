"""Query-conditioned, dynamically trimmed ROR cards with in-list relationship tags.

The reader packs the position and relationship tags separately from the 64-token body.

    [j] display | city, admin1, CC | type [| inactive] [| ACR1 | ACR2] [| name1 | name2] [| child of [k] ...]

* ``admin1`` (first-level subdivision) is left out when empty or equal to the city; ``type`` is the first ROR type,
  with ``funder`` used only when it is the record's only type; ``inactive`` is printed only for inactive records.
* Up to two acronyms: those the string contains as a word first, then ROR order; at most ``ACRONYM_CHARS`` long.
* Up to two other names, ranked by their match to the string: whole folded name inside the folded string (tier 3)
  over distinctive-token overlap (tier 2) over character 4-gram overlap (tier 1, for other scripts and typos).
  Only names with a match are kept; when none matches, the first Latin-script name of at most ``FALLBACK_CHARS``
  characters is kept instead.
* Relationship tags name the other cards of the same list that are the record's ROR parent, child or related record
  (``child of [k]``: card k is this record's parent). At most three, parents first, then children, then related,
  each by position.

The body (everything but the position label and the tags) depends only on the string and the record, so it is built
once per (string, record) pair; tags depend on the list and are added when a list is packed.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .io import rows, unique

MAX_ACRONYMS = 2
MAX_TAGS = 3
ACRONYM_CHARS = 15
FALLBACK_CHARS = 40
GRAM = 4


def _words(vocabulary: str) -> frozenset[str]:
    return frozenset(vocabulary.split())


# Common organization words count one fifth as much as distinctive words.
GENERIC = _words(
    """
    university universidad universidade universite universita universitat universiteit uniwersytet univerzita
    universitas univ institute institut instituto istituto institutet hospital hopital hospitais ospedale klinikum
    college school department dept faculty center centre centro centrum research national nacional nazionale
    medical medicine science sciences technology technological laboratory laboratories lab state academy foundation
    society association company ltd inc corporation group clinic clinical general federal royal international
    """
)
STOP = _words(
    """
    of the and for at in on de la le les du des del della di da do dos das der die das fur und y e et i a an van
    von zu al el au aux en
    """
)
TAG_WORDS = {"parents": "child of", "children": "parent of", "related": "related"}


def fold(text: str) -> str:
    """Fold case, accents and punctuation (same as ``cards_v2.fold``)."""
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text if not unicodedata.combining(ch)).split())


def latin(text: str) -> bool:
    """Whether every letter is Latin (basic, extended or Vietnamese additions)."""
    return all(ord(ch) < 0x250 or 0x1E00 <= ord(ch) <= 0x1EFF for ch in text if ch.isalpha())


def grams(text: str) -> set[str]:
    """Character 4-grams of a folded text without spaces (the whole text if shorter)."""
    t = text.replace(" ", "")
    if len(t) < GRAM:
        return {t} if t else set()
    return {t[i : i + GRAM] for i in range(len(t) - GRAM + 1)}


def weight(token: str) -> float:
    """Weight of one name token in overlap scoring."""
    if token in STOP:
        return 0.0
    if token in GENERIC:
        return 0.2
    return 1.0


@dataclass
class Query:
    """Folded views of one affiliation string."""

    text: str
    folded: str = field(init=False)
    padded: str = field(init=False)
    tokens: frozenset[str] = field(init=False)
    _grams: set[str] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.folded = fold(self.text)
        self.padded = f" {self.folded} "
        self.tokens = frozenset(self.folded.split())

    @property
    def grams(self) -> set[str]:
        """Character 4-grams, computed on first use."""
        if self._grams is None:
            self._grams = grams(self.folded)
        return self._grams


@dataclass(frozen=True)
class Name:
    """One other name with its folded forms."""

    value: str
    folded: str
    needle: str
    whole: float
    distinctive: frozenset[str]
    generic: frozenset[str]
    total: float
    is_latin: bool

    @cached_property
    def grams(self) -> set[str]:
        """Materialize only for names that actually reach the cross-script check."""
        return grams(self.folded)


def prepare(value: str) -> Name | None:
    """Precompute only registry-dependent parts of the matching rule."""
    f = fold(value)
    if not f:
        return None
    tokens = frozenset(f.split())
    is_latin = latin(value)
    needle = (f" {f} " if is_latin else f) if len(f) >= 2 else ""
    return Name(
        value,
        f,
        needle,
        3.0 + min(len(f), 100) / 100,
        frozenset(t for t in tokens if weight(t) == 1),
        frozenset(t for t in tokens if weight(t) == 0.2),
        math.fsum(weight(t) for t in tokens),
        is_latin,
    )


def score(name: Name, q: Query, *, check_grams: bool = True) -> float:
    """Match one alias, preserving exact sums for stable ties between reordered names."""
    if name.needle and name.needle in (q.padded if name.is_latin else q.folded):
        return name.whole
    if not name.distinctive.isdisjoint(q.tokens):
        count = len(name.distinctive & q.tokens)
        generic = len(name.generic & q.tokens)
        credit = math.fsum([float(count)] + [0.2] * generic) if generic else count
        return 2.0 + credit / name.total
    if check_grams and (not name.is_latin or not q.text.isascii()):
        g = name.grams
        if len(g) >= 2:
            hit = len(g & q.grams)
            if hit >= 2 and hit / len(g) >= 0.34:
                return 1.0 + hit / len(g)
    return 0.0


def primary_type(types: list[str]) -> str:
    """First ROR type, with ``funder`` only when it is the only one."""
    for t in types:
        if t and t != "funder":
            return t
    return types[0] if types else ""


class Table:
    """The compact ROR table with prepared names, loaded once."""

    def __init__(self, path: Path, only: Iterable[str] | None = None) -> None:
        keep = set(only) if only is not None else None
        self.meta = unique(r for r in rows(path) if r["status"] != "withdrawn" and (keep is None or r["id"] in keep))
        if keep is not None and len(self.meta) != len(keep):
            raise ValueError(f"{len(keep) - len(self.meta)} records missing from {path}")
        self._names: dict[str, list[Name]] = {}
        self._acr: dict[str, list[tuple[str, str]]] = {}
        self._head: dict[str, str] = {}
        # Each record's relatives once, keyed by tag word.
        self.links: dict[str, dict[str, str]] = {}
        for rid, r in self.meta.items():
            links: dict[str, str] = {}
            for key in ("parents", "children", "related"):
                for other in r[key]:
                    links.setdefault(other, key)
            self.links[rid] = links

    def head(self, rid: str) -> str:
        """``display | city, admin1, CC | type [| inactive]``."""
        h = self._head.get(rid)
        if h is None:
            r = self.meta[rid]
            place = [r["city"]] if r["city"] else []
            if r["admin1"] and r["admin1"].casefold() != r["city"].casefold():
                place.append(r["admin1"])
            if r["cc"]:
                place.append(r["cc"])
            parts = [r["display"], ", ".join(place)]
            t = primary_type(r["types"])
            if t:
                parts.append(t)
            if r["status"] == "inactive":
                parts.append("inactive")
            h = " | ".join(p for p in parts if p)
            self._head[rid] = h
        return h

    def names(self, rid: str) -> list[Name]:
        """Prepared other names in table order."""
        got = self._names.get(rid)
        if got is None:
            got = [n for n in map(prepare, self.meta[rid]["names"]) if n is not None]
            self._names[rid] = got
        return got

    def acronyms(self, rid: str) -> list[tuple[str, str]]:
        """Short acronyms with their folded forms."""
        got = self._acr.get(rid)
        if got is None:
            got = [(a, fold(a)) for a in self.meta[rid]["acronyms"] if len(a) <= ACRONYM_CHARS and fold(a)]
            self._acr[rid] = got
        return got

    def body(self, rid: str, q: Query) -> str:
        """The card text for this string, without position label and tags."""
        parts = [self.head(rid)]
        acr = self.acronyms(rid)
        if len(acr) == 1:
            parts.append(acr[0][0])
        elif acr:
            ranked = sorted(acr, key=lambda a: f" {a[1]} " not in q.padded)
            parts.extend(a[0] for a in ranked[:MAX_ACRONYMS])
        # Maintain the first two best names in registry order. A gram match is
        # always <= 2 and cannot beat two token or whole-name matches.
        first = second = 0.0
        best = runner_up = fallback = None
        for name in self.names(rid):
            if fallback is None and name.is_latin and len(name.value) <= FALLBACK_CHARS:
                fallback = name.value
            value = score(name, q, check_grams=second < 2)
            if value > first:
                second, runner_up = first, best
                first, best = value, name.value
            elif value > second:
                second, runner_up = value, name.value
        if best is not None:
            parts.append(best)
            if runner_up is not None:
                parts.append(runner_up)
        elif fallback is not None:
            parts.append(fallback)
        return " | ".join(parts)

    def tags(self, ids: list[str]) -> list[list[tuple[str, int]]]:
        """Per card, the (tag word, 1-based position) of related cards in the same list, at most ``MAX_TAGS``."""
        pos = {rid: k for k, rid in enumerate(ids, 1)}
        order = {"parents": 0, "children": 1, "related": 2}
        out = []
        for rid in ids:
            links = self.links.get(rid, {})
            found = [(order[kind], pos[other], kind) for other, kind in links.items() if other in pos and other != rid]
            found.sort()
            out.append([(TAG_WORDS[kind], k) for _, k, kind in found[:MAX_TAGS]])
        return out


def render(table: Table, string: str, ids: list[str], numbered: bool = True) -> list[str]:
    """Full card texts of one list as the reader sees them (for inspection and tests; packing uses tokens)."""
    q = Query(string)
    cards = []
    for j, (rid, tags) in enumerate(zip(ids, table.tags(ids), strict=True), 1):
        text = table.body(rid, q) + "".join(f" | {word} [{k}]" for word, k in tags)
        cards.append(f"[{j}] {text}" if numbered else text)
    return cards


TAG_RE = re.compile(r" \| (child of|parent of|related) \[(\d+)\]")

# Compact standard CJK Traditional/Kyujitai -> Simplified/Shinjitai orthographic folding table.
_CJK_FOLD = str.maketrans(
    {
        "學": "学",
        "醫": "医",
        "藥": "药",
        "總": "总",
        "綜": "综",
        "総": "综",
        "國": "国",
        "際": "际",
        "會": "会",
        "開": "开",
        "發": "发",
        "實": "实",
        "驗": "验",
        "術": "术",
        "體": "体",
        "衛": "卫",
        "廣": "广",
        "東": "东",
        "華": "华",
        "經": "经",
        "濟": "济",
        "電": "电",
        "氣": "气",
        "機": "机",
        "關": "关",
        "農": "农",
        "業": "业",
        "師": "师",
        "範": "范",
        "藝": "艺",
        "鐵": "铁",
        "礦": "矿",
        "資": "资",
        "訊": "讯",
        "網": "网",
        "絡": "络",
        "數": "数",
        "據": "据",
        "圖": "图",
        "書": "书",
        "館": "馆",
        "團": "团",
        "隊": "队",
        "區": "区",
        "縣": "县",
        "廳": "厅",
        "處": "处",
        "廠": "厂",
        "聯": "联",
        "專": "专",
        "門": "门",
        "設": "设",
        "計": "计",
        "產": "产",
        "進": "进",
        "運": "运",
        "動": "动",
        "環": "环",
        "報": "报",
        "導": "导",
        "統": "统",
        "戰": "战",
        "軍": "军",
        "療": "疗",
        "診": "诊",
        "護": "护",
        "婦": "妇",
        "兒": "儿",
        "腫": "肿",
        "腦": "脑",
        "臟": "脏",
        "齒": "齿",
        "歯": "齿",
        "舊": "旧",
        "萬": "万",
        "與": "与",
        "為": "为",
        "於": "于",
        "從": "从",
        "對": "对",
        "將": "将",
        "應": "应",
        "當": "当",
        "無": "无",
        "點": "点",
        "線": "线",
        "邊": "边",
        "達": "达",
        "過": "过",
        "還": "还",
        "這": "这",
        "個": "个",
        "們": "们",
        "來": "来",
        "時": "时",
        "間": "间",
        "長": "长",
        "風": "风",
        "飛": "飞",
        "馬": "马",
        "魚": "鱼",
        "鳥": "鸟",
        "龍": "龙",
        "齊": "齐",
        "齋": "斋",
        "臺": "台",
        "灣": "湾",
        "慶": "庆",
        "義": "义",
        "濱": "滨",
        "浜": "滨",
        "澤": "泽",
        "沢": "泽",
        "櫻": "樱",
        "桜": "樱",
        "辺": "边",
        "広": "广",
        "嶋": "岛",
        "﨑": "崎",
        "髙": "高",
        "芸": "艺",
        "薬": "药",
        "鉄": "铁",
        "鑛": "矿",
        "鉱": "矿",
        "傳": "传",
        "伝": "传",
        "轉": "转",
        "転": "转",
        "獨": "独",
        "気": "气",
        "発": "发",
        "実": "实",
        "験": "验",
        "経": "经",
        "済": "济",
        "図": "图",
        "団": "团",
        "県": "县",
        "庁": "厅",
        "処": "处",
        "専": "专",
        "連": "连",
        "児": "儿",
        "脳": "脑",
        "臓": "脏",
        "応": "应",
        "條": "条",
        "榮": "荣",
        "栄": "荣",
        "營": "营",
        "営": "营",
        "壓": "压",
        "圧": "压",
        "鹽": "盐",
        "塩": "盐",
        "奧": "奥",
        "樂": "乐",
        "楽": "乐",
        "勸": "劝",
        "勧": "劝",
        "觀": "观",
        "観": "观",
        "関": "关",
        "歸": "归",
        "帰": "归",
        "戲": "戏",
        "戯": "戏",
        "拠": "据",
        "舉": "举",
        "挙": "举",
        "峽": "峡",
        "狹": "狭",
        "曉": "晓",
        "暁": "晓",
        "驅": "驱",
        "駆": "驱",
        "勳": "勋",
        "勲": "勋",
        "徑": "径",
        "繼": "继",
        "継": "继",
        "擊": "击",
        "撃": "击",
        "獻": "献",
        "權": "权",
        "権": "权",
        "檢": "检",
        "検": "检",
        "險": "险",
        "険": "险",
        "顯": "显",
        "顕": "显",
        "嚴": "严",
        "厳": "严",
        "顧": "顾",
        "號": "号",
        "斎": "斋",
        "劑": "剂",
        "剤": "剂",
        "雜": "杂",
        "雑": "杂",
        "參": "参",
        "慘": "惨",
        "産": "产",
        "殘": "残",
        "絲": "丝",
        "辭": "辞",
        "濕": "湿",
        "寫": "写",
        "釋": "释",
        "釈": "释",
        "壽": "寿",
        "収": "收",
        "従": "从",
        "澁": "涩",
        "渋": "涩",
        "獸": "兽",
        "獣": "兽",
        "縱": "纵",
        "縦": "纵",
        "肅": "肃",
        "粛": "肃",
        "獎": "奖",
        "奨": "奖",
        "燒": "烧",
        "焼": "烧",
        "稱": "称",
        "證": "证",
        "証": "证",
        "乗": "乘",
        "淨": "净",
        "狀": "状",
        "疊": "叠",
        "畳": "叠",
        "讓": "让",
        "譲": "让",
        "釀": "酿",
        "醸": "酿",
        "觸": "触",
        "寢": "寝",
        "愼": "慎",
        "眞": "真",
        "盡": "尽",
        "粋": "粹",
        "酔": "醉",
        "隨": "随",
        "樞": "枢",
        "聲": "声",
        "斉": "齐",
        "靜": "静",
        "攝": "摄",
        "摂": "摄",
        "節": "节",
        "戦": "战",
        "淺": "浅",
        "潛": "潜",
        "纖": "纤",
        "繊": "纤",
        "踐": "践",
        "錢": "钱",
        "銭": "钱",
        "禪": "禅",
        "雙": "双",
        "壯": "壮",
        "爭": "争",
        "聰": "聪",
        "莊": "庄",
        "荘": "庄",
        "裝": "装",
        "騷": "骚",
        "騒": "骚",
        "増": "增",
        "蔵": "藏",
        "贈": "赠",
        "卽": "即",
        "屬": "属",
        "續": "续",
        "続": "续",
        "墮": "堕",
        "対": "对",
        "帶": "带",
        "帯": "带",
        "滯": "滞",
        "擇": "择",
        "択": "择",
        "單": "单",
        "単": "单",
        "擔": "担",
        "膽": "胆",
        "彈": "弹",
        "弾": "弹",
        "斷": "断",
        "癡": "痴",
        "遲": "迟",
        "遅": "迟",
        "晝": "昼",
        "蟲": "虫",
        "鑄": "铸",
        "鋳": "铸",
        "徵": "征",
        "聴": "听",
        "聽": "听",
        "懲": "惩",
        "鎭": "镇",
        "鎮": "镇",
        "遞": "递",
        "逓": "递",
        "黨": "党",
        "盜": "盗",
        "燈": "灯",
        "闘": "斗",
        "鬪": "斗",
        "徳": "德",
        "讀": "读",
        "読": "读",
        "屆": "届",
        "繩": "绳",
        "縄": "绳",
        "貳": "贰",
        "弐": "贰",
        "惱": "恼",
        "悩": "恼",
        "廢": "废",
        "廃": "废",
        "賣": "卖",
        "売": "卖",
        "麥": "麦",
        "髮": "发",
        "髪": "发",
        "蠻": "蛮",
        "祕": "秘",
        "賓": "宾",
        "頻": "频",
        "膚": "肤",
        "變": "变",
        "変": "变",
        "辯": "辩",
        "弁": "辩",
        "鋪": "铺",
        "舗": "铺",
        "寶": "宝",
        "豐": "丰",
        "豊": "丰",
        "沒": "没",
        "飜": "翻",
        "滿": "满",
        "満": "满",
        "麵": "面",
        "黙": "默",
        "彌": "弥",
        "譯": "译",
        "訳": "译",
        "豫": "予",
        "餘": "余",
        "譽": "誉",
        "搖": "摇",
        "様": "样",
        "樣": "样",
        "謠": "谣",
        "謡": "谣",
        "賴": "赖",
        "頼": "赖",
        "亂": "乱",
        "覽": "览",
        "覧": "览",
        "竜": "龙",
        "兩": "两",
        "両": "两",
        "獵": "猎",
        "猟": "猎",
        "綠": "绿",
        "緑": "绿",
        "鄰": "邻",
        "隣": "邻",
        "壘": "垒",
        "塁": "垒",
        "淚": "泪",
        "勵": "励",
        "禮": "礼",
        "隸": "隶",
        "隷": "隶",
        "靈": "灵",
        "霊": "灵",
        "齡": "龄",
        "齢": "龄",
        "曆": "历",
        "暦": "历",
        "歷": "历",
        "歴": "历",
        "戀": "恋",
        "爐": "炉",
        "勞": "劳",
        "労": "劳",
        "樓": "楼",
        "錄": "录",
        "録": "录",
    }
)


def _is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return (
        0x3040 <= o <= 0x30FF
        or 0x3400 <= o <= 0x4DBF
        or 0x4E00 <= o <= 0x9FFF
        or 0xAC00 <= o <= 0xD7AF
        or 0xF900 <= o <= 0xFAFF
    )


def _has_cjk(text: str) -> bool:
    return any(_is_cjk_char(ch) for ch in text)


def _fold_cjk(text: str) -> str:
    return text.translate(_CJK_FOLD)


def _script_bucket(text: str) -> str:
    if latin(text):
        return "latin"
    counts: dict[str, int] = defaultdict(int)
    for ch in text:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if _is_cjk_char(ch):
            counts["cjk"] += 1
        elif 0x0400 <= o <= 0x052F:
            counts["cyrillic"] += 1
        elif 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F:
            counts["arabic"] += 1
        elif 0x0370 <= o <= 0x03FF:
            counts["greek"] += 1
        elif 0x0590 <= o <= 0x05FF:
            counts["hebrew"] += 1
        elif 0x0900 <= o <= 0x0DFF:
            counts["indic"] += 1
        elif 0x0E00 <= o <= 0x0E7F:
            counts["thai"] += 1
        elif 0x0530 <= o <= 0x058F:
            counts["armenian"] += 1
        elif 0x10A0 <= o <= 0x10FF:
            counts["georgian"] += 1
    return max(counts, key=lambda k: counts[k]) if counts else "other"


def _bigrams(folded: str) -> frozenset[str]:
    t = folded.replace(" ", "")
    if len(t) < 2:
        return frozenset()
    return frozenset(t[i : i + 2] for i in range(len(t) - 1))


class TableV21(Table):
    """v2.1 card table: novel-token alias scoring, CJK/same-script matching, and top alias first."""

    card_format = "qcards-v21"

    def __init__(self, path: Path, only: Iterable[str] | None = None) -> None:
        super().__init__(path, only=only)
        self._v21_cache: dict[
            str, tuple[frozenset[str], list[tuple[Name, str, bool, str, frozenset[str], frozenset[str]]]]
        ] = {}

    def _prepared_v21(
        self, rid: str
    ) -> tuple[frozenset[str], list[tuple[Name, str, bool, str, frozenset[str], frozenset[str]]]]:
        got = self._v21_cache.get(rid)
        if got is None:
            r = self.meta[rid]
            head_toks = frozenset(fold(f"{r['display']} {r['city']}").split())
            entries = []
            for n in self.names(rid):
                sb = _script_bucket(n.value)
                cjk = sb == "cjk" or _has_cjk(n.folded)
                f_cjk = _fold_cjk(n.folded) if cjk else n.folded
                bg = _bigrams(f_cjk) if cjk else frozenset()
                stems = frozenset(t[:6] for t in n.distinctive if len(t) >= 6)
                entries.append((n, sb, cjk, f_cjk, bg, stems))
            got = (head_toks, entries)
            self._v21_cache[rid] = got
        return got

    def body(self, rid: str, q: Query) -> str:
        """Build a query-conditioned card placing the top matched alias immediately after ``head``."""
        head = self.head(rid)
        acr = self.acronyms(rid)
        acr_parts: list[str] = []
        if len(acr) == 1:
            acr_parts.append(acr[0][0])
        elif acr:
            ranked = sorted(acr, key=lambda a: f" {a[1]} " not in q.padded)
            acr_parts.extend(a[0] for a in ranked[:MAX_ACRONYMS])

        is_nl_q = not (q.text.isascii() or latin(q.text))
        q_script = _script_bucket(q.text) if is_nl_q else "latin"
        q_cjk = is_nl_q and (q_script == "cjk" or _has_cjk(q.folded))
        q_fcjk = _fold_cjk(q.folded) if q_cjk else q.folded
        q_bg = _bigrams(q_fcjk) if q_cjk else frozenset()
        q_stems = frozenset(t[:6] for t in q.tokens if len(t) >= 6)

        head_toks, entries = self._prepared_v21(rid)

        first = second = 0.0
        best = runner_up = None
        best_script = ""
        fallback_latin = fallback_same = None
        best_same_score = 0.0
        best_same_val = None

        for name, n_script, n_cjk, f_cjk, n_bg, n_stems in entries:
            if fallback_latin is None and name.is_latin and len(name.value) <= FALLBACK_CHARS:
                fallback_latin = name.value
            if is_nl_q and fallback_same is None and n_script == q_script and len(name.value) <= FALLBACK_CHARS:
                fallback_same = name.value

            val = 0.0
            needle = f_cjk if n_cjk else name.needle
            hay = q_fcjk if n_cjk else (q.padded if name.is_latin else q.folded)
            if needle and len(f_cjk) >= 2 and needle in hay:
                val = name.whole
            else:
                exact_dist = name.distinctive & q.tokens
                stem_dist = (n_stems & q_stems) if n_stems and q_stems else frozenset()
                if exact_dist or stem_dist:
                    # Exact integer weight units (100=1.0, 20=0.2, 85=0.85, 17=0.85*0.2) for hash-seed determinism.
                    novel_hit = 0
                    denom = 0
                    for t in name.distinctive:
                        tw = 20 if t in head_toks else 100
                        denom += tw
                        if t in exact_dist:
                            novel_hit += tw
                        elif len(t) >= 6 and t[:6] in stem_dist:
                            novel_hit += 17 if t in head_toks else 85
                    for t in name.generic:
                        denom += 20
                        if t in q.tokens:
                            novel_hit += 20
                    if novel_hit > 0 and denom > 0:
                        has_novel = any(
                            (t not in head_toks) and (t in exact_dist or (len(t) >= 6 and t[:6] in stem_dist))
                            for t in name.distinctive
                        )
                        val = (2.2 if has_novel else 2.0) + novel_hit / denom
                elif second < 2.0 or (is_nl_q and n_script == q_script):
                    if n_cjk and q_cjk and n_bg:
                        hit = len(n_bg & q_bg)
                        nlen = len(f_cjk.replace(" ", ""))
                        if (nlen <= 4 and hit >= 1) or (hit >= 2 and hit / len(n_bg) >= 0.40):
                            val = 1.0 + hit / len(n_bg)
                    elif not name.is_latin or is_nl_q:
                        g = name.grams
                        if len(g) >= 2:
                            hit = len(g & q.grams)
                            if hit >= 2 and hit / len(g) >= 0.34:
                                val = 1.0 + hit / len(g)

            if is_nl_q and n_script == q_script and val > best_same_score:
                best_same_score = val
                best_same_val = name.value

            if val > first:
                second, runner_up = first, best
                first, best, best_script = val, name.value, n_script
            elif val > second:
                second, runner_up = val, name.value

        parts = [head]
        chosen_names: list[str] = []
        if best is not None:
            chosen_names.append(best)
            if is_nl_q and best_script != q_script:
                nl_pick = best_same_val if best_same_val is not None else fallback_same
                if nl_pick is not None and nl_pick != best:
                    chosen_names.append(nl_pick)
                elif runner_up is not None:
                    chosen_names.append(runner_up)
            elif runner_up is not None:
                chosen_names.append(runner_up)
        elif is_nl_q and (best_same_val is not None or fallback_same is not None):
            chosen_names.append(best_same_val if best_same_val is not None else fallback_same)
        elif fallback_latin is not None:
            chosen_names.append(fallback_latin)

        if chosen_names:
            parts.append(chosen_names[0])
        parts.extend(acr_parts)
        if len(chosen_names) > 1:
            parts.append(chosen_names[1])
        return " | ".join(parts)


def parse_spec(spec: str) -> tuple[str, int]:
    """Parse a manifest card specification such as ``qcards@64`` or ``qcards-v2.1@96``."""
    if spec == "qcards@64":
        return "qcards", 64
    if spec in ("qcards-v2.1@96", "qcards-v21@96"):
        return "qcards-v21", 96
    raise ValueError(f"Unsupported cards specification: {spec}")


def load_table(path: Path, spec: str = "qcards@64", only: Iterable[str] | None = None) -> tuple[Table, int]:
    """Construct the matching card table and token cap for a manifest card specification."""
    fmt, tokens = parse_spec(spec)
    cls = TableV21 if fmt == "qcards-v21" else Table
    table = cls(path) if only is None else cls(path, only=only)
    return table, tokens
