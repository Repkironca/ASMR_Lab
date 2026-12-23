"""Taiwanese Mandarin (TW-G2P) pronunciation override layer and non-verbal script linter for F5-TTS."""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

from pypinyin import Style, lazy_pinyin

_CJK_CHAR_RE = re.compile(r"[\u3100-\u312f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_CLAUSE_SEP_RE = re.compile(r"[，。？！、；：…—\-\.,?!\s～~「」『』（）()]+")

# Longest-match phrase overrides aligned with Taiwan MOE Mandarin (國語辭典) & F5TTS_v1_Base vocab.txt
TW_PHRASE_OVERRIDES: dict[str, list[str]] = {
    # -息: xi2 in compound nouns/verbs (keep 呼吸 -> hu1 xi1)
    "呼吸": ["hu1", "xi1"],
    "深呼吸": ["shen1", "hu1", "xi1"],
    "氣息": ["qi4", "xi2"],
    "喘息": ["chuan3", "xi2"],
    "休息": ["xiu1", "xi2"],
    "消息": ["xiao1", "xi2"],
    "鼻息": ["bi2", "xi2"],
    "嘆息": ["tan4", "xi2"],
    "屏息": ["bing3", "xi2"],
    "停息": ["ting2", "xi2"],
    "平息": ["ping2", "xi2"],
    # 微: wei2 in Taiwan MOE
    "微笑": ["wei2", "xiao4"],
    "微微": ["wei2", "wei2"],
    "稍微": ["shao1", "wei2"],
    "細微": ["xi4", "wei2"],
    "輕微": ["qing1", "wei2"],
    "微妙": ["wei2", "miao4"],
    "危險": ["wei2", "xian3"],
    # 液: yi4 in Taiwan MOE (avoid Mainland ye4)
    "體液": ["ti3", "yi4"],
    "唾液": ["tuo4", "yi4"],
    "愛液": ["ai4", "yi4"],
    "精液": ["jing1", "yi4"],
    "液體": ["yi4", "ti3"],
    "黏液": ["nian2", "yi4"],
    "血液": ["xue3", "yi4"],
    # 期 / 髮 / 質 / 檔 / 企 / 研 / 法 / 滑 / 觸 / 摩
    "星期": ["xing1", "qi2"],
    "期待": ["qi2", "dai4"],
    "期限": ["qi2", "xian4"],
    "時期": ["shi2", "qi2"],
    "頭髮": ["tou2", "fa3"],
    "長髮": ["chang2", "fa3"],
    "髮絲": ["fa3", "si1"],
    "品質": ["pin3", "zhi2"],
    "體質": ["ti3", "zhi2"],
    "質感": ["zhi2", "gan3"],
    "氣質": ["qi4", "zhi2"],
    "垃圾": ["le4", "se4"],
    "企業": ["qi4", "ye4"],
    "企圖": ["qi4", "tu2"],
    "檔案": ["dang3", "an4"],
    "搭檔": ["da1", "dang3"],
    "研究": ["yan2", "jiu4"],
    "法國": ["fa4", "guo2"],
    "成績": ["cheng2", "ji1"],
    "滑順": ["hua2", "shun4"],
    "寂寞": ["ji2", "mo4"],
    "壓力": ["ya1", "li4"],
    "接觸": ["jie1", "chu4"],
    "觸碰": ["chu4", "peng4"],
    "觸感": ["chu4", "gan3"],
    "突然": ["tu2", "ran2"],
    "按摩": ["an4", "mo2"],
    "撫摸": ["fu3", "mo1"],
    # 和: han4 for conjunctions, keep he2 for serene/gentle modifiers
    "溫和": ["wen1", "he2"],
    "柔和": ["rou2", "he2"],
    "和平": ["he2", "ping2"],
    "和緩": ["he2", "huan3"],
    "和我": ["han4", "wo3"],
    "和你": ["han4", "ni3"],
    "和他": ["han4", "ta1"],
    "和她": ["han4", "ta1"],
    "和耳朵": ["han4", "er3", "duo1"],
    "和呼吸": ["han4", "hu1", "xi1"],
    # Taiwan tone / full-syllable preservation (avoid harsh Beijing neutralizations)
    "耳朵": ["er3", "duo1"],
    "耳垂": ["er3", "chui2"],
    "耳廓": ["er3", "kuo4"],
    "耳洞": ["er3", "dong4"],
    "舌頭": ["she2", "tou2"],
    "舒服": ["shu1", "fu2"],
    "暖和": ["nuan3", "huo2"],
    "告訴": ["gao4", "su4"],
    "喜歡": ["xi3", "huan1"],
    "清楚": ["qing1", "chu3"],
    "發現": ["fa1", "xian4"],
    "發抖": ["fa1", "dou3"],
    "發燙": ["fa1", "tang4"],
    "滾燙": ["gun3", "tang4"],
    "出來": ["chu1", "lai2"],
    "進來": ["jin4", "lai2"],
    "過來": ["guo4", "lai2"],
    "起來": ["qi3", "lai2"],
    "下去": ["xia4", "qu4"],
    "進去": ["jin4", "qu4"],
    "射出來": ["she4", "chu1", "lai2"],
    "射進來": ["she4", "jin4", "lai2"],
    "倒數": ["dao4", "shu3"],
    "數到": ["shu3", "dao4"],
    "數完": ["shu3", "wan2"],
    "幫你數": ["bang1", "ni3", "shu3"],
    "慢慢數": ["man4", "man4", "shu3"],
    "待會": ["dai1", "hui3"],
    "等會": ["deng3", "hui3"],
    "憋著": ["bie1", "zhe"],
    "忍著": ["ren3", "zhe"],
    "等著": ["deng3", "zhe"],
    "看著": ["kan4", "zhe"],
    "聽著": ["ting1", "zhe"],
    "抓著": ["zhua1", "zhe"],
    "咬著": ["yao3", "zhe"],
    "壓著": ["ya1", "zhe"],
    "貼著": ["tie1", "zhe"],
    "繞著": ["rao4", "zhe"],
    "好吧": ["hao3", "ba"],
    "忍不住": ["ren3", "bu2", "zhu4"],
    "受不了": ["shou4", "bu4", "liao3"],
    "好不好": ["hao3", "bu4", "hao3"],
    "對不對": ["dui4", "bu2", "dui4"],
    "要不要": ["yao4", "bu2", "yao4"],
    "是不是": ["shi4", "bu2", "shi4"],
    "沒關係": ["mei2", "guan1", "xi4"],
    # High-frequency tone-sandhi & polyphone locks
    "還不能": ["hai2", "bu4", "neng2"],
    "還有": ["hai2", "you3"],
    "還是": ["hai2", "shi4"],
    "還沒": ["hai2", "mei2"],
    "不要": ["bu2", "yao4"],
    "不能": ["bu4", "neng2"],
    "不會": ["bu2", "hui4"],
    "不行": ["bu4", "xing2"],
    "一點": ["yi4", "dian3"],
    "一下": ["yi2", "xia4"],
    "一起": ["yi4", "qi3"],
    "一樣": ["yi2", "yang4"],
    "一直": ["yi4", "zhi2"],
    "一定": ["yi2", "ding4"],
    "全部": ["quan2", "bu4"],
    "羞恥": ["xiu1", "chi3"],
    "敏感": ["min3", "gan3"],
    "緊繃": ["jin3", "beng1"],
    "放鬆": ["fang4", "song1"],
}

# Soft neutral modal particles verified present in SWivid/F5-TTS vocab.txt (no tone-5 lo5/luo5 exists)
TW_FINAL_PARTICLE_MAP: dict[str, str] = {
    "囉": "o",
    "啰": "o",
    "喔": "o",
    "哦": "o",
    "啦": "la",
    "呢": "ne",
    "嘛": "ma",
    "吧": "ba",
    "呀": "ya",
    "啊": "a",
}

_CLAUSE_END_PUNCT = set("，。？！、；：…—-.,?!～~」』）】 \t\n\r")

MODAL_PARTICLES_FOR_DENSITY: tuple[str, ...] = (
    "喔", "哦", "啦", "呢", "嘛", "囉", "呀", "欸", "耶", "吧", "啊", "哦",
)

_FORBIDDEN_ACTION_EXACT: set[str] = {
    "呼", "呼呼", "吹氣", "吸氣", "哈啊", "哈啊哈", "唔", "嗯啊", "嘖", "啾", "啾咪", "咕啾",
}

# Characters that indicate non-verbal onomatopoeia when appearing standalone at clause boundary
_NONVERBAL_START_TOKENS: tuple[str, ...] = ("唔", "嗯啊", "哈啊", "呼～", "呼…", "呼...")

_SORTED_PHRASES: list[str] = sorted(TW_PHRASE_OVERRIDES.keys(), key=len, reverse=True)
_MAX_PHRASE_LEN = len(_SORTED_PHRASES[0]) if _SORTED_PHRASES else 1

_PINYIN_ALIAS_TO_F5_VOCAB: dict[str, str] = {
    "lo": "o",
    "lo5": "o",
    "luo5": "o",
    "wo5": "o",
    "yo": "o",
    "n": "en",
    "ng": "eng",
    "hm": "hen",
    "hng": "heng",
}


def load_vocab_set(vocab_path: str | Path | None) -> set[str] | None:
    """Load vocabulary tokens from an F5-TTS vocab.txt file."""
    if vocab_path is None:
        return None
    p = Path(vocab_path)
    if not p.exists():
        return None
    return set(p.read_text(encoding="utf-8").splitlines())


def _normalize_pinyin_token(py: str, vocab_set: set[str] | None = None) -> str:
    tok = py.strip().lower()
    if tok in _PINYIN_ALIAS_TO_F5_VOCAB:
        tok = _PINYIN_ALIAS_TO_F5_VOCAB[tok]
    if tok.endswith("5") and len(tok) >= 2:
        bare = tok[:-1]
        if vocab_set is None or bare in vocab_set:
            tok = bare
    # Map ü variants like lv3/nv3/nve4 to F5-TTS pinyin form (lve/nve or yu/v preserved if in vocab)
    if vocab_set is not None and tok not in vocab_set:
        if "v" in tok:
            alt = tok.replace("v", "u")
            if alt in vocab_set:
                return alt
        if tok and tok[-1].isdigit():
            bare = tok[:-1]
            if bare in vocab_set:
                return bare
    return tok


def _g2p_cjk_run(run: str, polyphone: bool = True, vocab_set: set[str] | None = None) -> list[str]:
    """Convert a contiguous CJK string into per-character F5-TTS pinyin tokens using longest-match TW overrides."""
    n = len(run)
    out: list[str] = []
    i = 0
    while i < n:
        matched_phrase: str | None = None
        if polyphone:
            max_l = min(_MAX_PHRASE_LEN, n - i)
            for L in range(max_l, 1, -1):
                cand = run[i : i + L]
                if cand in TW_PHRASE_OVERRIDES:
                    matched_phrase = cand
                    break

        if matched_phrase is not None:
            for py in TW_PHRASE_OVERRIDES[matched_phrase]:
                out.append(_normalize_pinyin_token(py, vocab_set=vocab_set))
            i += len(matched_phrase)
            continue

        # Accumulate non-override chunk until next phrase override match so lazy_pinyin sees word context
        j = i + 1
        while j < n:
            if polyphone and any(
                run[j : j + L] in TW_PHRASE_OVERRIDES
                for L in range(min(_MAX_PHRASE_LEN, n - j), 1, -1)
            ):
                break
            j += 1
        sub = run[i:j]
        pys = lazy_pinyin(sub, style=Style.TONE3, tone_sandhi=True)
        for py in pys:
            out.append(_normalize_pinyin_token(py, vocab_set=vocab_set))
        i = j
    return out


def text_to_tw_pinyin_tokens(
    text: str,
    polyphone: bool = True,
    vocab_set: set[str] | None = None,
) -> list[str]:
    """Convert mixed text into flat F5-TTS pinyin/character token list with Taiwanese MOE overrides."""
    # Pre-normalize non-vocab punctuation subtly so F5-TTS never drops pause cues
    norm = (
        text.replace("～", "，")
        .replace("~", "，")
        .replace("：", ",")
        .replace("；", ",")
        .replace("……", "…")
    )
    tokens: list[str] = []
    pos = 0
    n = len(norm)

    while pos < n:
        m = _CJK_RUN_RE.match(norm, pos)
        if m:
            run = m.group(0)
            end_pos = m.end()
            pys = _g2p_cjk_run(run, polyphone=polyphone, vocab_set=vocab_set)

            # Apply soft neutral tone override on clause-final Taiwanese modal particles
            at_clause_end = end_pos >= n or norm[end_pos] in _CLAUSE_END_PUNCT
            if at_clause_end and run[-1] in TW_FINAL_PARTICLE_MAP:
                # Only treat '啦/啊/喔/囉/呢/嘛/吧/呀/哦' as clause-final particle when attached to >= 2-char clause or standalone
                pys[-1] = _normalize_pinyin_token(TW_FINAL_PARTICLE_MAP[run[-1]], vocab_set=vocab_set)

            for py in pys:
                tokens.append(" ")
                tokens.append(py)
            pos = end_pos
        else:
            ch = norm[pos]
            if ch == " " and tokens and tokens[-1] == " ":
                pos += 1
                continue
            tokens.append(ch)
            pos += 1

    return tokens


def tw_convert_char_to_pinyin(
    text_list: list[str],
    polyphone: bool = True,
    vocab_set: set[str] | None = None,
) -> list[list[str]]:
    """Drop-in replacement for F5-TTS `convert_char_to_pinyin(text_list, polyphone=True)`."""
    return [text_to_tw_pinyin_tokens(t, polyphone=polyphone, vocab_set=vocab_set) for t in text_list]


def install_f5tts_tw_g2p_hook(vocab_path: str | Path | None = None) -> set[str] | None:
    """Monkey-patch F5-TTS's `convert_char_to_pinyin` across utils and already-loaded submodules."""
    vocab_set = load_vocab_set(vocab_path)

    def _hook(text_list: list[str], polyphone: bool = True) -> list[list[str]]:
        return tw_convert_char_to_pinyin(text_list, polyphone=polyphone, vocab_set=vocab_set)

    utils_mod = importlib.import_module("f5_tts.model.utils")
    utils_mod.convert_char_to_pinyin = _hook

    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("f5_tts") or mod is None:
            continue
        if hasattr(mod, "convert_char_to_pinyin"):
            setattr(mod, "convert_char_to_pinyin", _hook)

    return vocab_set


def validate_tts_text(
    text: str,
    vocab_set: set[str] | None = None,
    max_particle_per_100: float = 12.0,
) -> dict[str, Any]:
    """Check a TTS dialogue line for recited breath words, high particle spam, and vocab OOVs."""
    errors: list[str] = []
    warnings: list[str] = []

    raw = text.strip()
    if not raw:
        errors.append("empty_text")
        return {"ok": False, "errors": errors, "warnings": warnings, "cjk_chars": 0, "oov_tokens": []}

    # 1. Detect recited non-verbal breath/moan words decoupled into breath_sfx track
    clauses = [c.strip() for c in _CLAUSE_SEP_RE.split(raw) if c.strip()]
    for cl in clauses:
        if cl in _FORBIDDEN_ACTION_EXACT:
            errors.append(f"recited_nonverbal_action:{cl}")
        elif any(cl.startswith(pref) for pref in _NONVERBAL_START_TOKENS):
            errors.append(f"recited_nonverbal_prefix:{cl}")
        elif "唔" in cl:
            errors.append(f"recited_nonverbal_wu:{cl}")
        elif cl.startswith("呼") and not cl.startswith(("呼吸", "呼喚", "呼應", "忽然", "呼喊")):
            errors.append(f"recited_breath_hu:{cl}")

    # 2. Modal particle density check
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", raw))
    particle_hits = sum(raw.count(p) for p in set(MODAL_PARTICLES_FOR_DENSITY))
    # Only count trailing clause particles + standalone particle hits to avoid false hits inside words (吧/呀/呢/啦/啊/喔/嘛/囉)
    trailing_hits = len(re.findall(r"[喔哦啦呢嘛囉呀欸耶吧啊](?=[，。？！、…～~\s]|$)", raw))
    rate_100 = (trailing_hits / max(cjk_chars, 1)) * 100.0
    if cjk_chars >= 6 and rate_100 > max_particle_per_100:
        warnings.append(f"high_modal_particle_rate:{rate_100:.1f}/100 ({trailing_hits}/{cjk_chars})")

    # 3. Pinyin token & F5 vocab check
    py_tokens = text_to_tw_pinyin_tokens(raw, polyphone=True, vocab_set=vocab_set)
    oov_tokens: list[str] = []
    if vocab_set is not None:
        oov_tokens = sorted({tok for tok in py_tokens if tok not in vocab_set})
        if oov_tokens:
            errors.append(f"vocab_oov:{oov_tokens}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "cjk_chars": cjk_chars,
        "trailing_particles": trailing_hits,
        "particle_per_100": round(rate_100, 2),
        "pinyin": [t for t in py_tokens if t != " "],
        "oov_tokens": oov_tokens,
    }


def lint_event_script(
    script_path: Path,
    vocab_path: Path | None = None,
) -> dict[str, Any]:
    """Validate every speech event in an event-driven or legacy ASMR JSON script."""
    vocab_set = load_vocab_set(vocab_path)
    payload = json.loads(script_path.read_text(encoding="utf-8"))
    items = payload.get("events") if "events" in payload else payload.get("lines", [])

    results: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    total_cjk = 0
    total_particles = 0
    for ev in items:
        if not ev.get("enabled", True):
            continue
        if ev.get("type", "speech") != "speech":
            continue
        res = validate_tts_text(ev.get("text", ""), vocab_set=vocab_set)
        row = {"id": ev.get("id", ""), "text": ev.get("text", ""), **res}
        results.append(row)
        total_cjk += res["cjk_chars"]
        total_particles += res.get("trailing_particles", 0)
        if not res["ok"]:
            failed.append(row)

    agg_rate = round((total_particles / max(total_cjk, 1)) * 100.0, 2)
    return {
        "script": str(script_path),
        "speech_lines": len(results),
        "failed_count": len(failed),
        "failed": failed,
        "total_cjk_chars": total_cjk,
        "aggregate_particle_per_100": agg_rate,
        "lines": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Taiwanese Mandarin (TW-G2P) 測試與事件腳本檢查器")
    parser.add_argument("--text", default=None, help="轉換測試句並檢查拼音與非語音禁用詞")
    parser.add_argument("--check-script", default=None, help="檢查腳本 JSON 內所有 speech 事件")
    parser.add_argument("--vocab", default=None, help="可選：F5-TTS vocab.txt 路徑以檢查 OOV")
    parser.add_argument("--self-test", action="store_true", help="執行內建台灣國語發音與禁詞規則自測")
    args = parser.parse_args()

    vocab_set = load_vocab_set(args.vocab)

    if args.self_test:
        checks = [
            ("氣息", ["qi4", "xi2"]),
            ("呼吸", ["hu1", "xi1"]),
            ("微笑", ["wei2", "xiao4"]),
            ("體液", ["ti3", "yi4"]),
            ("發現囉", ["fa1", "xian4", "o"]),
            ("耳朵", ["er3", "duo1"]),
            ("倒數", ["dao4", "shu3"]),
            ("檔案", ["dang3", "an4"]),
            ("垃圾", ["le4", "se4"]),
        ]
        for txt, expected in checks:
            got = [t for t in text_to_tw_pinyin_tokens(txt, vocab_set=vocab_set) if t != " "]
            assert got == expected, f"TW-G2P mismatch for {txt!r}: got={got}, expected={expected}"
        bad = validate_tts_text("呼，熱熱的氣息", vocab_set=vocab_set)
        assert not bad["ok"] and any("recited_nonverbal" in e for e in bad["errors"]), f"Expected '呼' rejection: {bad}"
        good = validate_tts_text("熱熱的氣息在你耳朵旁邊，被我發現囉", vocab_set=vocab_set)
        assert good["ok"], f"Expected valid line, got {good}"
        print(f"TW_G2P_SELF_TEST_OK ({len(checks)} pronunciation checks + nonverbal guard + vocab={'loaded' if vocab_set else 'none'})")
        return

    if args.text:
        res = validate_tts_text(args.text, vocab_set=vocab_set)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["ok"]:
            raise SystemExit(1)
        return

    if args.check_script:
        rep = lint_event_script(Path(args.check_script), vocab_path=Path(args.vocab) if args.vocab else None)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if rep["failed_count"] > 0:
            raise SystemExit(1)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
