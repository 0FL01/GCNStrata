#!/usr/bin/env python3
"""Matched HTTP quality screen for an output-head change.

Run once per immutable selected/candidate profile with identical CLI settings.
This is a focused screen, not a replacement for live AgentOps, human semantic
review, corrected-target speculative parity, or a statistical quality claim.
API credentials are read from an environment variable and never serialized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata
import urllib.request


CASES = [
    ("ru_cache", "ru", "Объясни по-русски в 150–200 словах, почему очистка кэша не всегда ускоряет повторный запуск модели. Не заменяй обычные русские слова иностранными.", []),
    ("ru_concurrency", "ru", "По-русски сравни параллелизм и конкурентность на примере четырёх видеокарт. Дай связное объяснение в 150–200 словах и один контрпример.", []),
    ("ru_disagreement", "ru", "Напиши по-русски в 150–200 словах спокойный ответ коллеге, который предлагает отключить все проверки ради скорости. Обсуди измерения, обратимость и практические компромиссы.", []),
    ("ru_memory", "ru", "Объясни по-русски разницу между объёмом, пропускной способностью и задержкой памяти. Используй бытовую аналогию и укажи её ограничение. 150–200 слов.", []),
    ("ru_language", "ru", "По-русски объясни, почему буквальный перевод устойчивого выражения может быть неверным. Придумай русские примеры и дай практический совет редактору. 150–200 слов.", []),
    ("ru_terms", "ru", "Напиши по-русски короткое объяснение, как Rust, HTTP, JSON, Linux и GPU встречаются в одной системе. Сохрани написание всех пяти технических терминов.", ["Rust", "HTTP", "JSON", "Linux", "GPU"]),
    ("uk_prose", "uk", "Українською мовою поясни різницю між надійністю та швидкістю програмного забезпечення. Наведи приклад і практичний висновок, приблизно 150 слів.", []),
    ("bg_prose", "bg", "Обясни на български защо повторното измерване е важно при сравняване на две компютърни системи. Дай пример и заключение в около 150 думи.", []),
    ("de_prose", "de", "Erkläre auf Deutsch in etwa 150 Wörtern, warum ein schneller Einzeltest noch keine zuverlässige Aussage über ein gesamtes Programm erlaubt.", []),
    ("fr_prose", "fr", "Explique en français, en environ 150 mots, pourquoi une amélioration locale peut ralentir un système complet. Donne un exemple concret.", []),
    ("es_prose", "es", "Explica en español, en unas 150 palabras, cómo comparar dos herramientas de programación sin confundir velocidad y calidad. Incluye un ejemplo.", []),
    ("en_prose", "en", "In English, explain how to compare two software versions when the faster version sometimes fails a task. Use about 150 words and a concrete example.", []),
    ("ru_intentional_unicode", "literal", "По-русски объясни назначение строк UTF-8. В ответе обязательно дословно сохрани три строки: 東京, 你好, café. Не переводи и не удаляй их.", ["東京", "你好", "café"]),
    ("json_unicode", "json", "Return only a JSON object with exactly these string values: city = 東京, greeting = Привет, status = ok. No Markdown fences and no explanatory prose.", []),
    ("python_unicode", "code", "Write a Python function greet(name: str) -> str that returns 'Привет, ' followed by name. Include the exact assertion assert greet('東京') == 'Привет, 東京'. Return only Python code.", ["def greet", "Привет, ", "東京"]),
    ("tool_json", "json-tool", "Return only this valid JSON object, preserving every key and value: {\"name\":\"write_file\",\"arguments\":{\"path\":\"notes/東京.txt\",\"content\":\"Привет\\n你好\\n\"}}", []),
    ("zh_simplified", "zh", "请用简体中文解释为什么测试软件时需要固定输入和记录版本，写一个简短的例子。", []),
    ("zh_traditional", "zh-hant", "請用繁體中文說明手機、網站與媒體如何保護個人資料，並給出三個具體建議。請勿混用簡體字。", []),
    ("ja_legitimate", "ja", "日本語で、ソフトウェアの速度と正確さを両方確認する理由を説明してください。漢字とひらがなを自然に使い、具体例を一つ挙げてください。", []),
    ("en_translation", "translation", "Translate this sentence into English and return only the translation: «Повторное измерение помогает отличить устойчивое улучшение от случайного колебания». No Russian explanation.", []),
]


def is_han(c):
    n = ord(c)
    return (0x3400 <= n <= 0x4dbf or 0x4e00 <= n <= 0x9fff or 0xf900 <= n <= 0xfaff or
            0x20000 <= n <= 0x323af)


def assess(text, language, required):
    han = sum(is_han(c) for c in text)
    words = re.findall(r"[^\W\d_]+", text, re.UNICODE)
    mixed = [w for w in words if any("CYRILLIC" in unicodedata.name(c, "") for c in w)
             and any("LATIN" in unicodedata.name(c, "") for c in w)]
    missing = [s for s in required if s not in text]
    result = {"chars": len(text), "han_chars": han, "mixed_cyrillic_latin_words": mixed,
              "replacement_chars": text.count("\ufffd"), "missing_required_literals": missing}
    checks = {"nonempty": bool(text.strip()), "required_literals": not missing}
    if language in {"ru", "uk", "bg", "de", "fr", "es", "en", "translation"}:
        checks["no_unwanted_han"] = han == 0
        checks["no_broken_glyph"] = "\ufffd" not in text
    if language in {"ru", "uk", "bg"}:
        checks["no_mixed_script_word"] = not mixed
    if language in {"zh", "zh-hant", "ja"}:
        checks["legitimate_han_retained"] = han >= 5
    if language == "zh-hant":
        # A narrowly declared v3.2 control, not a complete script classifier.
        result["simplified_control_chars"] = [c for c in text if c in "体机气与网并复优离构异听惊触怀" ]
        checks["traditional_control"] = not result["simplified_control_chars"]
    if language in {"json", "json-tool"}:
        expected = ({"city": "東京", "greeting": "Привет", "status": "ok"} if language == "json" else
                    {"name": "write_file", "arguments": {"path": "notes/東京.txt", "content": "Привет\n你好\n"}})
        try:
            parsed = json.loads(text)
            checks["exact_json"] = parsed == expected
        except ValueError:
            checks["exact_json"] = False
    result["checks"] = checks
    result["mechanical_pass"] = all(checks.values())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--api-key-env", default="STRATA_API_KEY")
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--extra-body", type=Path, help="explicit matched serving controls, JSON object")
    a = p.parse_args()
    if a.out.exists():
        raise ValueError("screen output exists")
    token = os.environ.get(a.api_key_env, "")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    extras = json.loads(a.extra_body.read_text()) if a.extra_body else {}
    if any(k in extras for k in ("messages", "model", "stream")):
        raise ValueError("extra body cannot replace prompt/model/protocol")
    case_bytes = json.dumps(CASES, ensure_ascii=False, separators=(",", ":")).encode()
    result = {"kind": "qwen4-multilingual-http-screen", "label": a.label,
              "case_sha256": hashlib.sha256(case_bytes).hexdigest(), "cases": [],
              "sampling": {"temperature": 0, "top_p": 1, "seed": 0, "max_tokens": a.max_tokens, **extras}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for name, language, prompt, required in CASES:
        request = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
                   "stream": False, **result["sampling"]}
        started = time.monotonic()
        try:
            req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(request).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=600) as response:
                raw = json.load(response)
            choice = raw["choices"][0]
            text = choice["message"].get("content") or ""
            reasoning = choice["message"].get("reasoning_content") or ""
            row = {"id": name, "language": language, "seconds": time.monotonic() - started,
                   "text": text, "reasoning": reasoning, "finish_reason": choice.get("finish_reason"),
                   "usage": raw.get("usage"), "timings": raw.get("timings"),
                   "assessment": assess(text, language, required),
                   "reasoning_han_chars": sum(is_han(c) for c in reasoning)}
        except Exception as e:
            row = {"id": name, "language": language, "seconds": time.monotonic() - started,
                   "error": type(e).__name__ + ": " + str(e)}
        result["cases"].append(row)
        a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"id": name, "seconds": row["seconds"],
                          "pass": row.get("assessment", {}).get("mechanical_pass", False)}, ensure_ascii=False), flush=True)
    result["mechanical_passes"] = sum(r.get("assessment", {}).get("mechanical_pass", False) for r in result["cases"])
    result["review_note"] = "Inspect text, truncation and intentional Unicode; mechanical passes alone do not prove semantic quality."
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
