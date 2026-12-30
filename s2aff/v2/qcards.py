"""Query-conditioned ROR cards with in-list relationship tags.

The display name, location, type and status precede the best matching alias,
up to two acronyms and an optional second alias. Alias selection favors novel
tokens, recognizes CJK variants and retains same-script fallbacks. Readers
truncate the body at 96 tokens and append positions and relationship tags
separately so a long alias cannot erase a link or a readout.
"""

from __future__ import annotations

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
        is_latin,
    )


def primary_type(types: list[str]) -> str:
    """First ROR type, with ``funder`` only when it is the only one."""
    for t in types:
        if t and t != "funder":
            return t
    return types[0] if types else ""


class Table:
    """ROR metadata and query-conditioned aliases for the 96-token cards."""

    card_format = "qcards-v21"

    def __init__(self, path: Path, only: Iterable[str] | None = None) -> None:
        keep = set(only) if only is not None else None
        self.meta = unique(r for r in rows(path) if r["status"] != "withdrawn" and (keep is None or r["id"] in keep))
        if keep is not None and len(self.meta) != len(keep):
            raise ValueError(f"{len(keep) - len(self.meta)} records missing from {path}")
        self._prepared_names: dict[
            str, tuple[frozenset[str], list[tuple[Name, str, bool, str, frozenset[str], frozenset[str]]]]
        ] = {}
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

    def _aliases(
        self, rid: str
    ) -> tuple[frozenset[str], list[tuple[Name, str, bool, str, frozenset[str], frozenset[str]]]]:
        got = self._prepared_names.get(rid)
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
            self._prepared_names[rid] = got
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

        head_toks, entries = self._aliases(rid)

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


# Traditional/Kyujitai to Simplified/Shinjitai. Each source character has one replacement.
_CJK_FOLD = str.maketrans(
    dict(
        zip(
            "學醫藥總綜総國際會開發實驗術體衛廣東華經濟電氣機關"
            "農業師範藝鐵礦資訊網絡數據圖書館團隊區縣廳處廠聯專"
            "門設計產進運動環報導統戰軍療診護婦兒腫腦臟齒歯舊萬"
            "與為於從對將應當無點線邊達過還這個們來時間長風飛馬"
            "魚鳥龍齊齋臺灣慶義濱浜澤沢櫻桜辺広嶋﨑髙芸薬鉄鑛鉱"
            "傳伝轉転獨気発実験経済図団県庁処専連児脳臓応條榮栄"
            "營営壓圧鹽塩奧樂楽勸勧觀観関歸帰戲戯拠舉挙峽狹曉暁"
            "驅駆勳勲徑繼継擊撃獻權権檢検險険顯顕嚴厳顧號斎劑剤"
            "雜雑參慘産殘絲辭濕寫釋釈壽収従澁渋獸獣縱縦肅粛獎奨"
            "燒焼稱證証乗淨狀疊畳讓譲釀醸觸寢愼眞盡粋酔隨樞聲斉"
            "靜攝摂節戦淺潛纖繊踐錢銭禪雙壯爭聰莊荘裝騷騒増蔵贈"
            "卽屬續続墮対帶帯滯擇択單単擔膽彈弾斷癡遲遅晝蟲鑄鋳"
            "徵聴聽懲鎭鎮遞逓黨盜燈闘鬪徳讀読屆繩縄貳弐惱悩廢廃"
            "賣売麥髮髪蠻祕賓頻膚變変辯弁鋪舗寶豐豊沒飜滿満麵黙"
            "彌譯訳豫餘譽搖様樣謠謡賴頼亂覽覧竜兩両獵猟綠緑鄰隣"
            "壘塁淚勵禮隸隷靈霊齡齢曆暦歷歴戀爐勞労樓錄録",
            "学医药总综综国际会开发实验术体卫广东华经济电气机关"
            "农业师范艺铁矿资讯网络数据图书馆团队区县厅处厂联专"
            "门设计产进运动环报导统战军疗诊护妇儿肿脑脏齿齿旧万"
            "与为于从对将应当无点线边达过还这个们来时间长风飞马"
            "鱼鸟龙齐斋台湾庆义滨滨泽泽樱樱边广岛崎高艺药铁矿矿"
            "传传转转独气发实验经济图团县厅处专连儿脑脏应条荣荣"
            "营营压压盐盐奥乐乐劝劝观观关归归戏戏据举举峡狭晓晓"
            "驱驱勋勋径继继击击献权权检检险险显显严严顾号斋剂剂"
            "杂杂参惨产残丝辞湿写释释寿收从涩涩兽兽纵纵肃肃奖奖"
            "烧烧称证证乘净状叠叠让让酿酿触寝慎真尽粹醉随枢声齐"
            "静摄摄节战浅潜纤纤践钱钱禅双壮争聪庄庄装骚骚增藏赠"
            "即属续续堕对带带滞择择单单担胆弹弹断痴迟迟昼虫铸铸"
            "征听听惩镇镇递递党盗灯斗斗德读读届绳绳贰贰恼恼废废"
            "卖卖麦发发蛮秘宾频肤变变辩辩铺铺宝丰丰没翻满满面默"
            "弥译译予余誉摇样样谣谣赖赖乱览览龙两两猎猎绿绿邻邻"
            "垒垒泪励礼隶隶灵灵龄龄历历历历恋炉劳劳楼录录",
            strict=True,
        )
    )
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
