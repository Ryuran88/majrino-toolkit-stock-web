"""
Majrino Toolkit Web (Streamlit Edition)
Suite Produksi Stok Komersial untuk Komunitas:
  1. Prompt Generator   (Visual DNA, Smart Context 2-Jalur, Referensi Gambar/URL/Judul, Copy Space, Universal & Midjourney)
  2. Metadata Generator (Adobe Stock 4 Kolom CSV + JSON Mode + Paralel Multi-Key, 100% In-Memory)

Jalankan lokal:
    pip install -r requirements.txt
    streamlit run app.py
"""

import csv
import io
import ipaddress
import json
import math
import random
import re
import socket
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import streamlit as st
from PIL import Image, ImageOps
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from google import genai as genai_new
    from google.genai import types as genai_types
    SDK_MODE = "google-genai"
except ImportError:
    genai_new = None
    genai_types = None
    SDK_MODE = None

if SDK_MODE is None:
    st.error("Library `google-genai` belum terpasang. Pastikan `google-genai` ada di `requirements.txt`.")
    st.stop()

# ======================================================================
# KONFIGURASI & KONSTANTA
# ======================================================================
APP_VERSION = "1.0 Web"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MODEL_PRESETS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
]
CUSTOM_MODEL_LABEL = "Custom (ketik manual)"

MAX_WEB_META_BATCH = 30
MAX_WEB_PROMPTS = 100
MAX_REF_URL_BYTES = 20 * 1024 * 1024
_BLOCKED_URL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}

KEY_ERROR_HELP = (
    "API Key ditolak oleh Google (tidak valid, kedaluwarsa, atau sudah dinonaktifkan). "
    "Buat key baru di https://aistudio.google.com/apikey lalu tempel ulang tanpa spasi."
)
QUOTA_HELP = (
    "Semua API key kehabisan kuota. Coba lagi nanti, atau tambahkan beberapa API key "
    "dari project Google yang berbeda (pisahkan dengan koma)."
)

# ======================================================================
# DETEKSI ERROR & ROTASI MULTI-KEY (BYOK)
# ======================================================================
_CLIENT_LOCK = threading.Lock()
_GENAI_CLIENTS = {}


class ApiKeyError(Exception):
    """API Key ditolak server."""


class QuotaExhaustedError(Exception):
    """Semua API key kehabisan kuota."""


def is_fatal_key_error(err) -> bool:
    low = str(err).lower()
    return any(t in low for t in (
        "api_key_invalid", "api key not valid", "api key expired",
        "reported as leaked", "invalid api key",
    ))


def is_transient_error(err) -> bool:
    low = f"{type(err).__name__} {err}".lower()
    if re.search(r"\b(500|502|503|504)\b", low):
        return True
    return any(t in low for t in (
        "deadlineexceeded", "deadline exceeded", "serviceunavailable",
        "unavailable", "overloaded", "timed out", "timeout",
        "connection reset", "connection aborted", "temporarily",
    ))


def is_quota_error(err) -> bool:
    msg = str(err)
    low = msg.lower()
    return ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in low or "rate limit" in low)


def is_daily_quota(err) -> bool:
    low = str(err).lower()
    return any(t in low for t in ("perday", "per day", "daily"))


def quota_retry_seconds(err, default=60.0) -> float:
    msg = str(err)
    m = re.search(r"retry in ([\d.]+)\s*s", msg, re.IGNORECASE) or re.search(r"seconds:\s*(\d+)", msg)
    if m:
        try:
            return min(max(float(m.group(1)), 5.0) + 2.0, 300.0)
        except ValueError:
            pass
    return default


def parse_api_keys(raw_text: str) -> list:
    keys = []
    for k in re.split(r"[,;\s]+", raw_text or ""):
        k = k.strip().strip("\"'").strip()
        if k and k not in keys:
            keys.append(k)
    return keys


def get_genai_client(api_key: str):
    with _CLIENT_LOCK:
        client = _GENAI_CLIENTS.get(api_key)
        if client is None:
            client = genai_new.Client(api_key=api_key)
            _GENAI_CLIENTS[api_key] = client
        return client


def _build_new_sdk_config(generation_config):
    if not generation_config:
        return None
    if isinstance(generation_config, dict):
        return genai_types.GenerateContentConfig(**generation_config)
    return generation_config


def _call_model_with_key(key: str, model_name: str, contents, generation_config=None, log_cb=None):
    client = get_genai_client(key)
    if generation_config:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=_build_new_sdk_config(generation_config),
            )
        except Exception as cfg_err:
            low_err = str(cfg_err).lower()
            if (
                isinstance(generation_config, dict)
                and "response_mime_type" in generation_config
                and any(t in low_err for t in ("mime", "json", "unsupported", "invalid argument"))
            ):
                fallback_cfg = {k: v for k, v in generation_config.items() if k != "response_mime_type"}
                if log_cb:
                    log_cb("Model tidak mendukung JSON Mode, beralih ke mode teks standar...")
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=_build_new_sdk_config(fallback_cfg) if fallback_cfg else None,
                )
            raise
    return client.models.generate_content(model=model_name, contents=contents)


def test_single_key_api(key: str):
    client = get_genai_client(key)
    next(iter(client.models.list()))


def test_model_availability_api(key: str, model_name: str):
    client = get_genai_client(key)
    client.models.get(model=model_name)


class KeyPool:
    DAILY_BLOCK_SECONDS = 30 * 60

    def __init__(self, keys):
        self.keys = list(dict.fromkeys(k for k in keys if k))
        self.idx = 0
        self.invalid = set()
        self.daily_until = {}
        self.cooldown = {}
        self.lock = threading.Lock()

    def label(self, key):
        return f"#{self.keys.index(key) + 1} ({key[:4]}...{key[-4:]})"

    def pick(self, stop_check=None, log_cb=None):
        announced = False
        while True:
            if stop_check and stop_check():
                return None
            with self.lock:
                now = time.time()
                alive = [k for k in self.keys if k not in self.invalid]
                if not alive:
                    raise ApiKeyError(KEY_ERROR_HELP)
                avail = [k for k in alive if self.daily_until.get(k, 0) <= now]
                if not avail:
                    raise QuotaExhaustedError(QUOTA_HELP)
                ready = [k for k in avail if self.cooldown.get(k, 0) <= now]
                if ready:
                    n = len(self.keys)
                    key = min(ready, key=lambda k: (self.keys.index(k) - self.idx) % n)
                    self.idx = (self.keys.index(key) + 1) % n
                    return key
                wait = min(self.cooldown[k] for k in avail) - now
            if log_cb and not announced:
                log_cb(f"Semua key sedang limit per menit, menunggu ~{int(wait) + 1} detik...")
                announced = True
            time.sleep(min(1.0, max(wait, 0.2)))

    def report_invalid(self, key):
        with self.lock:
            self.invalid.add(key)

    def report_exhausted(self, key, err):
        with self.lock:
            if is_daily_quota(err):
                self.daily_until[key] = time.time() + self.DAILY_BLOCK_SECONDS
                return True
            self.cooldown[key] = time.time() + quota_retry_seconds(err)
            return False


def generate_with_pool(pool, model_name, contents, generation_config=None, stop_check=None, log_cb=None):
    for _ in range(200):
        key = pool.pick(stop_check, log_cb)
        if key is None:
            return None
        try:
            return _call_model_with_key(key, model_name, contents, generation_config, log_cb)
        except Exception as e:
            if is_fatal_key_error(e):
                pool.report_invalid(key)
                if log_cb:
                    log_cb(f"Key {pool.label(key)} ditolak Google, dilewati.")
                continue
            if is_quota_error(e):
                daily = pool.report_exhausted(key, e)
                if log_cb:
                    log_cb(f"Key {pool.label(key)} kena limit {'harian' if daily else 'per menit'}, pindah key...")
                continue
            raise
    raise QuotaExhaustedError(QUOTA_HELP)


def extract_response_text(response) -> str:
    if not response:
        return ""
    try:
        txt = response.text
        if txt and txt.strip():
            return txt
    except Exception:
        pass
    try:
        candidates = getattr(response, "candidates", None) or []
        chunks = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                if getattr(part, "thought", False):
                    continue
                t = getattr(part, "text", None)
                if t:
                    chunks.append(t)
        if chunks:
            joined = "".join(chunks)
            if joined.strip():
                return joined
    except Exception:
        pass
    return ""


def _try_parse_json_object(text: str):
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    candidates = [s]
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m and m.group(0) != s:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


# ======================================================================
# CORE: METADATA GENERATOR (ADOBE STOCK 4 KOLOM)
# ======================================================================
MAX_KEYWORDS = 49
TITLE_MAX = 200
CUSTOM_TITLE_MAX = 120
META_WORKER_CHOICES = ["Auto (sesuai key)", "1 (Antre)", "2", "3", "4", "5"]

ADOBE_CATEGORIES_LIST = (
    "1=Animals, 2=Buildings and Architecture, 3=Business, 4=Drinks, 5=The Environment, "
    "6=States of Mind, 7=Food, 8=Graphic Resources, 9=Hobbies and Leisure, 10=Industry, "
    "11=Landscapes, 12=Lifestyle, 13=People, 14=Plants and Flowers, 15=Culture and Religion, "
    "16=Science, 17=Social Issues, 18=Sports, 19=Technology, 20=Transport, 21=Travel"
)

PHOTOGRAPHY_PROMPT = f"""Generate highly optimized Adobe Stock metadata in English.
Return ONLY one valid JSON object (no markdown fences, no extra commentary) with exact keys:
- "title": string — detailed and SEO-friendly title of 150 to 190 characters including spaces (HARD LIMIT: never exceed 190 characters; if too long, shorten the final 'Perfect for' list) including subject, emotions, scene, concept, and functionality. Start with strong adjectives and follow:
  [Subject] + [Scene] + [concept or symbolizing] + [Ideal, represent, or perfect for Functionality]
  Rules: no copyrighted elements (brand names, logos, characters, celebrities); natural sentence structure; NEVER use the words "vector", "design" or "digital" anywhere in the title or keywords.
- "keywords": array of 49 unique lowercase English strings. The first 10 must be highly relevant and frequently searched. Avoid any brand names, character names, or trademarks.
- "category": integer from 1 to 21 choosing the best match from Adobe Stock categories ({ADOBE_CATEGORIES_LIST})."""

ILLUSTRATION_PROMPT = f"""Generate highly optimized Adobe Stock metadata for illustration in English.
Return ONLY one valid JSON object (no markdown fences, no extra commentary) with exact keys:
- "title": string — creative and SEO-friendly title of 150 to 190 characters including spaces (HARD LIMIT: never exceed 190 characters; if too long, shorten the final 'Perfect for' list) including illustration style, subject, concept, and commercial use cases:
  [Style/Technique] + [Main Subject] + [Concept/Theme] + [Perfect for Use Cases]
  Rules: specify illustration style (flat style, watercolor, line art, isometric, doodle, etc.) and commercial use cases; no copyrighted elements; NEVER use the word "vector" anywhere; NEVER use "design", "designs", or "digital" EXCEPT if the subject is a profession/job related to digital or design work.
- "keywords": array of 49 unique lowercase English strings covering style/technique, main subject, theme/concept, and use cases.
- "category": integer from 1 to 21 choosing the best match from Adobe Stock categories ({ADOBE_CATEGORIES_LIST})."""

BANNED_KEYWORD_RE = re.compile(r"vector", re.IGNORECASE)
_TRAILING_WORDS = {
    "and", "or", "for", "with", "in", "on", "of", "to", "the", "a", "an", "&",
    "perfect", "ideal", "suitable", "great", "use", "as", "by", "from", "at",
}
_CLAUSE_WORDS = {
    "and", "or", "with", "in", "on", "of", "to", "above", "under", "over", "beside",
    "behind", "near", "across", "through", "into", "by", "from", "at", "for", "beyond",
    "against", "among", "between", "toward", "towards", "while", "as", "during", "around",
}
_PHRASE_FIXES = [
    (r"\bgraphic\s+designs?\s+projects?\b", "graphic projects"),
    (r"\bweb\s+designs?\b", "websites"),
    (r"\bgraphic\s+designs?\b", "graphics"),
    (r"\binterior\s+designs?\b", "interior decor"),
    (r"\bpackaging\s+designs?\b", "packaging"),
    (r"\blogo\s+designs?\b", "logos"),
    (r"\bpattern\s+designs?\b", "patterns"),
    (r"\btextile\s+designs?\b", "textile prints"),
    (r"\bposter\s+designs?\b", "posters"),
    (r"\bflat\s+design\b", "flat style"),
    (r"\bdesigns?\s+(projects?|elements?|templates?|resources?)\b", r"\1"),
]
PROFESSION_RE = re.compile(
    r"\b(designers?|developers?|programmers?|coders?|marketers?|marketing|illustrators?|animators?|"
    r"freelancers?|engineers?|specialists?|consultants?|professionals?|workers?|entrepreneurs?|"
    r"startups?|agency|careers?|jobs?|professions?|occupations?|workspace|workplace|office)\b",
    re.IGNORECASE,
)
DESIGN_WORD_RE = re.compile(r"\b(designs?|digital(?:ly)?)\b", re.IGNORECASE)
_USECASE_RE = re.compile(r"\b(?:perfect|ideal|great|suitable)\s+for\b", re.IGNORECASE)


def sanitize_field(text: str) -> str:
    return re.sub(r'[\"\n\r\\]', '', text).strip()


def normalize_custom_ending(text: str) -> str:
    return re.sub(r"\s+", " ", sanitize_field(text or "")).strip()


def subject_clause(title: str) -> str:
    return _USECASE_RE.split(title, maxsplit=1)[0]


def avoid_design_words(title: str, content_style: str) -> bool:
    return content_style == "illustration" and not PROFESSION_RE.search(subject_clause(title))


def get_metadata_prompt(style: str, custom_ending: str = "") -> str:
    base = ILLUSTRATION_PROMPT if style == "illustration" else PHOTOGRAPHY_PROMPT
    ending = normalize_custom_ending(custom_ending)
    if not ending:
        return base
    budget = max(30, 190 - len(ending) - 2)
    return base + f"""

**CUSTOM TITLE ENDING MODE:**
The user supplied this custom ending for the title: "{ending}"
- Write "title" as ONLY the opening part ([Subject] + [Scene] + [concept or symbolizing]).
- Do NOT write the custom ending yourself; it is appended automatically.
- Your opening part must be at most {budget} characters including spaces.
- Keep the exact JSON output format with "title", "keywords", and "category"."""


def remove_banned_words(title: str, strip_design: bool = False) -> str:
    t = re.sub(r"\bvector[\s-]*based\b[\s-]*", "", title, flags=re.IGNORECASE)
    t = re.sub(r"\bvector(?:s|ial|ized|ised)?\b[\s-]*", "", t, flags=re.IGNORECASE)
    if strip_design:
        for pat, repl in _PHRASE_FIXES:
            t = re.sub(pat, repl, t, flags=re.IGNORECASE)
        t = re.sub(r"\bdigital(?:ly)?\b[\s-]*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\bdesigns?\b[\s-]*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s{2,}", " ", t)
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    t = re.sub(r"\b(for)\s*,\s*", r"\1 ", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(for|with|in|on|of|to)\s+(and|or)\s+", r"\1 ", t, flags=re.IGNORECASE)
    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"^[\s,;:.\-]+", "", t).strip()
    if t != title.strip():
        m = re.match(r"^(.*?)([.!]?)$", t)
        words = m.group(1).rstrip(" ,;:-").split(" ")
        while len(words) > 1 and words[-1].lower() in _TRAILING_WORDS:
            words.pop()
        t = " ".join(words).rstrip(" ,;:-")
        if m.group(2) and not t.endswith(m.group(2)):
            t += m.group(2)
    return t[:1].upper() + t[1:] if t else t


def fit_title(title: str, limit: int = TITLE_MAX) -> str:
    title = re.sub(r"\s{2,}", " ", title).strip()
    if len(title) <= limit:
        return title
    ended_with_period = title.endswith(".")
    parts = [p.strip() for p in re.split(r",\s*", title) if p.strip()]
    while len(parts) > 1 and len(", ".join(parts)) > limit - 1:
        parts.pop()
    result = ", ".join(parts)
    if len(result) > limit - 1:
        result = result[:limit - 1].rsplit(" ", 1)[0]
        tail = result.split(" ")
        for i in range(len(tail) - 1, max(len(tail) - 5, 0), -1):
            if tail[i].lower() in _CLAUSE_WORDS:
                result = " ".join(tail[:i])
                break
    words = result.rstrip(" ,;:-.").split(" ")
    while len(words) > 1 and words[-1].lower().strip(",.;:") in _TRAILING_WORDS:
        words.pop()
    result = " ".join(words).rstrip(" ,;:-.")
    if (ended_with_period or "." in title) and result and not result.endswith("."):
        result += "."
    return result[:limit]


def compose_title(opening: str, ending: str) -> str:
    ending = normalize_custom_ending(ending)
    opening = opening.strip()
    if not ending:
        return fit_title(opening)
    if _USECASE_RE.search(ending):
        opening = subject_clause(opening)
    opening = opening.rstrip(" ,;:-.")
    joiner = ". " if ending[:1].isupper() else ", "
    limit = max(20, TITLE_MAX - len(joiner) - len(ending))
    if len(opening) > limit:
        opening = fit_title(opening, limit).rstrip(" ,;:-.")
    return f"{opening}{joiner}{ending}" if opening else ending


def clean_keyword_list(raw: str, existing=None, avoid_design=False):
    seen = set(existing or [])
    out = []
    for kw in re.split(r",|\n", raw or ""):
        kw = re.sub(r"[^a-z0-9\- ]", "", kw.strip().lower()).strip()
        if not kw or BANNED_KEYWORD_RE.search(kw) or kw in seen:
            continue
        if avoid_design and DESIGN_WORD_RE.search(kw):
            continue
        seen.add(kw)
        out.append(kw)
    return out


def parse_category(val) -> str:
    if val is None or isinstance(val, bool):
        return ""
    if isinstance(val, (int, float)):
        n = int(val)
        return str(n) if 1 <= n <= 21 else ""
    m = re.search(r"\b(\d{1,2})\b", str(val))
    if m:
        n = int(m.group(1))
        if 1 <= n <= 21:
            return str(n)
    return ""


def parse_metadata_response(response_text: str, content_style: str = "photography", custom_ending: str = ""):
    try:
        obj = _try_parse_json_object(response_text)
        if obj is not None:
            lower_map = {str(k).strip().lower(): v for k, v in obj.items()}
            raw_title = sanitize_field(str(lower_map.get("title") or ""))
            avoid = avoid_design_words(raw_title, content_style) if raw_title else (content_style == "illustration")
            title = (
                compose_title(remove_banned_words(raw_title, strip_design=avoid), custom_ending)
                if raw_title else compose_title("Professional content", custom_ending)
            )
            kw_val = lower_map.get("keywords") or lower_map.get("keyword") or ""
            raw_kw = ",".join(str(x) for x in kw_val) if isinstance(kw_val, list) else str(kw_val)
            kw_list = clean_keyword_list(raw_kw, avoid_design=avoid)[:MAX_KEYWORDS]
            category = parse_category(lower_map.get("category") or lower_map.get("categories"))
            if kw_list:
                return {"title": title, "keywords": ",".join(kw_list), "category": category, "avoid_design": avoid}

        clean = re.sub(r"[*\"']", "", response_text).strip()
        t = re.search(r"Title:\s*(.+?)(\s*Keywords:|$)", clean, re.IGNORECASE | re.DOTALL)
        avoid = False
        if t:
            raw_title = sanitize_field(t.group(1))
            avoid = avoid_design_words(raw_title, content_style)
            title = compose_title(remove_banned_words(raw_title, strip_design=avoid), custom_ending)
        else:
            title = compose_title("Professional content", custom_ending)
        k = re.search(r"Keywords?\s*(?:\([^)]*\))?\s*:\s*(.+?)(\s*Categor(?:y|ies)\s*:|$)", clean, re.IGNORECASE | re.DOTALL)
        raw_kw = k.group(1) if k else ""
        if not raw_kw:
            lines = [ln for ln in clean.splitlines() if ln.count(",") >= 10]
            if lines:
                raw_kw = max(lines, key=lambda ln: ln.count(","))
        kw_list = clean_keyword_list(raw_kw, avoid_design=avoid)[:MAX_KEYWORDS]
        c = re.search(r"Categor(?:y|ies)\s*:\s*([^\n]+)", clean, re.IGNORECASE)
        category = parse_category(c.group(1)) if c else ""
        if not kw_list:
            return None
        return {"title": title, "keywords": ",".join(kw_list), "category": category, "avoid_design": avoid}
    except Exception:
        return None


def top_up_keywords(pool, model_name, title, kw_list, content_style, max_rounds=4, avoid_design=False):
    kw_list = list(kw_list)
    kind = "illustration" if content_style == "illustration" else "stock photo"
    for round_no in range(max_rounds):
        missing = MAX_KEYWORDS - len(kw_list)
        if missing <= 0:
            break
        temp = min(0.5 + 0.1 * round_no, 1.0)
        ask = (
            f'Adobe Stock {kind} titled: "{title}"\n'
            f"Keywords already used: {', '.join(kw_list)}\n\n"
            f"Give {missing + 12} NEW and different SEO-friendly keywords for this {kind}, in English, "
            "lowercase, single words or short phrases, separated by commas. "
            'Do not repeat any used keyword. Never use the word "vector". '
            + ('Never use the words "design" or "digital". ' if avoid_design else "")
            + "No brand names, character names, or trademarks. Output ONLY the comma-separated keywords."
        )
        try:
            resp = generate_with_pool(pool, model_name, ask, {"temperature": temp})
        except (ApiKeyError, QuotaExhaustedError):
            raise
        except Exception:
            continue
        if resp is None:
            break
        kw_list.extend(clean_keyword_list(extract_response_text(resp), existing=kw_list, avoid_design=avoid_design)[:missing])
    return kw_list[:MAX_KEYWORDS]


def process_single_metadata_in_memory(filename: str, raw_bytes: bytes, pool, model_name: str,
                                      content_style: str, custom_ending: str = ""):
    for attempt in range(1, 5):
        try:
            with Image.open(io.BytesIO(raw_bytes)) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                img.thumbnail((1024, 1024), Image.LANCZOS)
                img.load()
            resp = generate_with_pool(
                pool,
                model_name,
                [get_metadata_prompt(content_style, custom_ending), img],
                {"temperature": min(0.3 + 0.2 * (attempt - 1), 0.9), "response_mime_type": "application/json"},
            )
            if resp is None:
                return None, "Dibatalkan"
            res_text = extract_response_text(resp)
            if not res_text.strip():
                raise ValueError("Respons kosong dari API")
            meta = parse_metadata_response(res_text, content_style, custom_ending)
            if not meta:
                raise ValueError("Format metadata tidak valid")
            kw_list = meta["keywords"].split(",")
            if len(kw_list) < MAX_KEYWORDS:
                kw_list = top_up_keywords(
                    pool, model_name, meta["title"], kw_list, content_style,
                    avoid_design=meta.get("avoid_design", False),
                )
                meta["keywords"] = ",".join(kw_list)
            return {
                "Filename": sanitize_field(filename),
                "Title": meta["title"],
                "Keywords": meta["keywords"],
                "Category": meta.get("category", ""),
            }, None
        except (ApiKeyError, QuotaExhaustedError):
            raise
        except Exception as e:
            if is_transient_error(e) and attempt < 4:
                time.sleep(min(4 * attempt, 15))
                continue
            if attempt >= 3:
                return None, f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(2)
    return None, "Gagal setelah beberapa percobaan"


def build_adobe_csv_bytes(rows: list) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["Filename", "Title", "Keywords", "Category"])
    for r in rows:
        writer.writerow([r["Filename"], r["Title"], r["Keywords"], r["Category"]])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


# ======================================================================
# CORE: PROMPT GENERATOR (VISUAL DNA + SMART CONTEXT 2-JALUR + URL)
# ======================================================================
EXTRA_DEFAULT = "no text, no logo, no watermark, no trademark or copyright element"

QUICK_EXTRA_TAGS = {
    "Pure white background": "pure white background",
    "Looking at camera": "looking at camera",
    "No people": "no people",
    "Natural daylight": "natural daylight",
    "Studio lighting": "studio lighting",
    "Isolated object": "isolated on clean background",
}

PROMPT_OUTPUT_FORMATS = [
    "Universal (Flow / Firefly / Gemini / ChatGPT)",
    "Midjourney",
]

REF_VARIATION_MODES = {
    "Seimbang": {
        "key": "balanced",
        "desc": "Kunci niche & Visual DNA referensi, variasikan sudut, objek serumpun & adegan (anti-kloning).",
    },
    "Ketat": {
        "key": "strict",
        "desc": "Dekat dengan referensi (komposisi, palet, elemen inti). Cocok untuk seri background & banner.",
    },
    "Gaya Saja": {
        "key": "style_only",
        "desc": "Ambil gaya visual, warna & cahaya dari gambar referensi, terapkan ke tema/judul baru Anda.",
    },
}

COPY_SPACE_OPTIONS = {
    "Tidak Diatur": ("none", ""),
    "Variasi Otomatis (Kiri / Kanan / Atas)": (
        "auto",
        "Rotate clean, uncluttered negative copy space placement across prompts in this batch "
        "(alternate between left side, right side, and upper area) so buyers can easily place headlines.",
    ),
    "Ruang Kosong di Kiri": (
        "left",
        "Place the main subject on the right third of the frame, leaving generous clean, uncluttered "
        "negative copy space on the left side for text or advertising headlines.",
    ),
    "Ruang Kosong di Kanan": (
        "right",
        "Place the main subject on the left third of the frame, leaving generous clean, uncluttered "
        "negative copy space on the right side for text or advertising headlines.",
    ),
    "Ruang Kosong di Atas": (
        "top",
        "Position the main subject in the lower portion of the frame, leaving generous clean, open "
        "copy space across the upper area (plain wall, sky, or soft background) for titles.",
    ),
    "Ruang Kosong di Bawah": (
        "bottom",
        "Position the main subject in the upper portion of the frame, leaving generous clean, uncluttered "
        "copy space across the lower area for captions or call-to-action text.",
    ),
    "Ruang Kosong di Tengah (Bingkai)": (
        "center",
        "Arrange visual elements neatly around the outer edges as a natural frame, leaving a clean, "
        "uncluttered open copy space right in the center.",
    ),
}

ILLUSTRATION_TYPES = [
    "", "Flat Illustration", "Line Art Illustration", "3D Illustration", "Manga-style",
    "Cute kawaii-style", "Graffiti-style cartoon", "Ultra-detailed Digital Painting",
    "ultra-realistic digital artwork", "Blender 3D Render", "Watercolor Illustration",
    "Semi-Realistic Illustration", "Sketch & Hand-drawn Illustration",
    "Cartoon & Comic Illustration", "Vintage & Retro Illustration", "Bold typographic design",
    "Dark gothic-style illustration", "Geometric Illustration", "Collage Illustration",
    "Cyberpunk & Futuristic Illustration", "Pixel art illustration Style",
    "Papercut Illustration Style", "Epic Fantasy Illustration",
    "Psychedelic surreal illustration", "Graffiti & street art illustration",
]

CAMERA_TECHNIQUES = [
    "", "Medium close-up shot", "Tight-medium shot", "Medium Shot", "Close-up Shot", "Extreme Close-Up",
    "Wide Angle Shot", "Overhead shot", "Top-down view", "Birds Eye Shot", "Aerial View",
    "Tilted Angle View Shot", "Over-the-Shoulder Shot", "Point of View Shot", "Vertical shot",
    "Dining Perspective Shot", "Dynamic & Action Food Photography",
    "Minimalist Food Photography", "Flat Lay Food Photography", "Portrait Photography",
    "Silhouette Photography", "Candid Photography", "Travel Photography", "Street Photography",
    "Fashion Photography", "Event Photography", "Sports Photography",
]

PARAM_PRESETS = [
    "", " --ar 1:1 --v 7", " --ar 4:5 --v 7", " --ar 4:3 --v 7", " --ar 16:9 --v 7",
    " --niji 6 --ar 16:9", " --ar 9:16 --v 7", " --ar 4:1 --v 7 --stylize 400",
]

MJ_FLAG_RE = re.compile(
    r"\s*--(?:ar|v|version|niji|stylize|s|chaos|c|q|quality|seed|style|weird|w|tile|raw|no)\b(?:\s+[^\s-]+(?:\s+[^\s-]+)*)?",
    re.IGNORECASE,
)
NO_PEOPLE_RE = re.compile(
    r"\b(no|without|zero|exclude|excluding|avoid)\s+(any\s+)?"
    r"(human|humans|people|person|persons|man|men|woman|women|figure|figures)\b"
    r"|--no\s+[^\n]*\b(human|humans|people|person)\b",
    re.IGNORECASE,
)
PEOPLE_WORDS_RE = re.compile(
    r"\b(people|person|persons|human|humans|man|men|woman|women|boy|boys|girl|girls|child|children|"
    r"kid|kids|baby|babies|couple|family|crowd|farmer|worker|workers|traveler|traveller|tourist|"
    r"portrait|silhouette|silhouettes|hand|hands|finger|fingers|face|faces|lady|gentleman|student|"
    r"students|chef|customer|someone|pedestrian|passenger|friends|audience|athlete|figure|figures)\b",
    re.IGNORECASE,
)

_ZODIAC_ANIMALS = [
    "Rat", "Ox", "Tiger", "Rabbit", "Dragon", "Snake",
    "Horse", "Goat", "Monkey", "Rooster", "Dog", "Pig",
]
_ZODIAC_ELEMENTS = ["Wood", "Fire", "Earth", "Metal", "Water"]
_ZODIAC_ELEMENT_MOTIFS = {
    "Fire": [
        "stylized golden-orange flames",
        "glowing floating embers and warm sparks",
        "flowing fiery flame-shaped mane or tail accents",
        "swirling crimson-gold fire-cloud patterns",
        "radiant warm flame aura harmonized with the color palette",
    ],
    "Wood": [
        "blossoming plum and spring branches",
        "delicate botanical leaves and tender shoots",
        "organic flowing wood-grain and vine ornaments",
        "jade-green and warm gold nature accents",
    ],
    "Earth": [
        "layered stylized mountain peaks and rocky ridges",
        "warm amber, ochre, and terracotta stone accents",
        "auspicious golden-earth cloud scrollwork",
        "grounded natural landscape ornaments",
    ],
    "Metal": [
        "crisp forged metallic gold and silver filigree",
        "gleaming engraved ornamental metalwork details",
        "sharp geometric luminous trim and metallic sheen",
        "refined polished gold highlights",
    ],
    "Water": [
        "flowing stylized wave patterns and swirling ripples",
        "fluid ink-like water ribbons and mist trails",
        "luminous droplets and graceful aquatic curves",
        "shimmering moonlit water reflections",
    ],
}
_LUNAR_TRIGGER_RE = re.compile(
    r"\b(?:chinese\s+new\s+year|lunar\s+new\s+year|imlek|cny|spring\s+festival|zodiac)\b",
    re.IGNORECASE,
)


def infer_lunar_zodiac_hint(text: str):
    if not text or not _LUNAR_TRIGGER_RE.search(text):
        return None
    m = re.search(r"\b(19\d{2}|20\d{2}|2100)\b", text)
    if not m:
        return None
    year = int(m.group(1))
    offset = (year - 1984) % 60
    animal = _ZODIAC_ANIMALS[offset % 12]
    element = _ZODIAC_ELEMENTS[(offset % 10) // 2]
    alt_names = {"Goat": "Goat / Sheep / Ram"}.get(animal, animal)
    return {
        "year": year,
        "animal": animal,
        "element": element,
        "label": f"Chinese New Year {year} — Year of the {element} {animal}",
        "fact": (
            f"VERIFIED CALENDAR FACT: {year} is the Year of the {element} {animal} ({alt_names}). "
            f"Its signature element is {element.upper()}, so visual variations should creatively weave "
            f"{element.lower()}-element motifs into the subject and ornaments while staying harmonious with the visual style."
        ),
        "motifs": list(_ZODIAC_ELEMENT_MOTIFS.get(element, [])),
        "anchors": [animal.lower(), element.lower(), "new year", "lunar", "chinese", "festive"],
    }


def _is_private_or_local_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
        return (
            addr.is_private or addr.is_loopback or addr.is_link_local
            or addr.is_reserved or addr.is_multicast or addr.is_unspecified
        )
    except ValueError:
        return False


def validate_reference_image_url(url: str) -> str:
    cleaned = (url or "").strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("URL gambar referensi kosong.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Link gambar harus diawali http:// atau https://.")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in _BLOCKED_URL_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("Alamat host pada link gambar tidak diizinkan.")
    if _is_private_or_local_ip(host):
        raise ValueError("Alamat IP lokal/privat tidak diizinkan.")
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        for info in infos:
            if _is_private_or_local_ip(info[4][0]):
                raise ValueError("Tujuan link gambar mengarah ke jaringan lokal/privat.")
    except socket.gaierror:
        raise ValueError(f"Domain '{host}' tidak dapat ditemukan.")
    return cleaned


def load_pil_from_bytes(raw_bytes: bytes, max_side: int = 1024) -> Image.Image:
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(raw_bytes)) as im:
        img = ImageOps.exif_transpose(im)
        if img.mode in ("RGBA", "LA") or "transparency" in img.info:
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.getchannel("A"))
            img = bg
        else:
            img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        return img.copy()


def download_reference_image_bytes(url: str, timeout: int = 18, max_bytes: int = MAX_REF_URL_BYTES) -> bytes:
    valid_url = validate_reference_image_url(url)
    ctx = ssl.create_default_context()
    req = urllib.request.Request(
        valid_url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    buf = io.BytesIO()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/xhtml" in ctype:
                raise RuntimeError("Link mengarah ke halaman web/HTML, bukan file gambar langsung (.jpg/.png/.webp).")
            read_total = 0
            while True:
                chunk = resp.read(128 * 1024)
                if not chunk:
                    break
                read_total += len(chunk)
                if read_total > max_bytes:
                    raise RuntimeError(f"Ukuran gambar melebihi batas {max_bytes // (1024 * 1024)} MB.")
                buf.write(chunk)
    except RuntimeError:
        raise
    except Exception as e:
        msg = str(e)
        if "403" in msg or "401" in msg:
            raise RuntimeError("Situs tujuan menolak akses otomatis (HTTP 403/401). Unduh gambar lalu gunakan Upload Gambar.") from e
        if "404" in msg:
            raise RuntimeError("Gambar pada link tidak ditemukan (HTTP 404).") from e
        raise RuntimeError(f"Gagal mengunduh gambar dari link: {e}") from e

    payload = buf.getvalue()
    if not payload:
        raise RuntimeError("Konten gambar dari link kosong.")
    try:
        with Image.open(io.BytesIO(payload)) as check_im:
            check_im.verify()
    except Exception as e:
        raise RuntimeError("Link tidak berisi file gambar yang valid (JPG/PNG/WEBP).") from e
    return payload


def _flatten_prompt_items(node) -> list:
    """Bongkar struktur JSON bersarang (mis. dict di dalam list) menjadi daftar string bersih."""
    out = []
    if isinstance(node, str):
        s = re.sub(r"\s+", " ", node).strip()
        s = re.sub(r"^\s*(\d+[\.\)]|[-•])\s*", "", s).strip()
        if len(s) >= 15:
            out.append(s)
    elif isinstance(node, list):
        for elem in node:
            out.extend(_flatten_prompt_items(elem))
    elif isinstance(node, dict):
        for key in ("prompts", "prompt", "text", "description", "items", "results"):
            if key in node:
                out.extend(_flatten_prompt_items(node[key]))
                return out
        for val in node.values():
            out.extend(_flatten_prompt_items(val))
    return out


def bersihkan_prompt(text):
    raw = (text or "").strip()
    if not raw:
        return []
    obj = _try_parse_json_object(raw)
    if isinstance(obj, dict):
        items = obj.get("prompts") or obj.get("items") or obj.get("results") or obj
        cleaned = _flatten_prompt_items(items)
        if cleaned:
            return cleaned
    elif raw.startswith("["):
        try:
            arr = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE))
            if isinstance(arr, list):
                cleaned = _flatten_prompt_items(arr)
                if cleaned:
                    return cleaned
        except ValueError:
            pass

    unwanted = [r"^(here are|here is|sure|certainly)\b", r"^\[.*\]\s*:", r"^(prefix|suffix|prompts?):?\s*$", r"^```"]
    prompts = []
    for line in raw.split("\n"):
        line = line.strip()
        line = re.sub(r"^\s*(\d+[\.\)]|#+|[-•])\s*", "", line)
        line = line.replace("*", "").strip().strip('"').strip()
        if not line or any(re.match(p, line, re.IGNORECASE) for p in unwanted):
            continue
        line = re.sub(r"\[|\]", "", line)
        line = re.sub(r"^,\s*", "", line).strip()
        if len(line) >= 15:
            prompts.append(line)
    return prompts


def split_extra_for_midjourney(extra_details: str):
    positives, negatives = [], []
    for part in re.split(r",|;", extra_details or ""):
        item = part.strip()
        if not item:
            continue
        m = re.match(r"^(?:no|without|avoid)\s+(.+)$", item, re.IGNORECASE)
        if m:
            for sub in re.split(r"\s+or\s+|\s+and\s+", m.group(1), flags=re.IGNORECASE):
                sub = sub.strip(" .")
                if sub and sub.lower() not in {n.lower() for n in negatives}:
                    negatives.append(sub)
        else:
            positives.append(item)
    return ", ".join(positives), ", ".join(negatives)


def filter_duplicates(new_prompts, existing_prompts, threshold=85):
    if not new_prompts:
        return []
    corpus = list(existing_prompts) + list(new_prompts)
    try:
        tfidf = TfidfVectorizer().fit_transform(corpus)
    except ValueError:
        return list(new_prompts)
    n_old = len(existing_prompts)
    new_mat = tfidf[n_old:]
    sim_old = cosine_similarity(new_mat, tfidf[:n_old]) * 100 if n_old else None
    sim_new = cosine_similarity(new_mat) * 100
    kept = []
    for i in range(len(new_prompts)):
        if sim_old is not None and sim_old[i].max() > threshold:
            continue
        if any(sim_new[i][j] > threshold for j in kept):
            continue
        kept.append(i)
    return [new_prompts[i] for i in kept]


def _match_choice(value, choices, default=""):
    v = (value or "").strip().lower()
    if not v:
        return default
    for c in choices:
        if c and c.lower() == v:
            return c
    for c in choices:
        if c and (c.lower() in v or v in c.lower()):
            return c
    return default


def generate_content_with_retry(pool, model_name, prompt, log_cb=None, generation_config=None):
    last_err = None
    for attempt in range(1, 5):
        if attempt > 1:
            time.sleep(min(2 ** attempt, 12))
        try:
            return generate_with_pool(pool, model_name, prompt, generation_config, log_cb=log_cb)
        except (ApiKeyError, QuotaExhaustedError):
            raise
        except Exception as e:
            last_err = e
            if log_cb:
                log_cb(f"Percobaan {attempt}/4 gagal: {e}")
    raise last_err


def analyze_reference_web(pool, model_name, ref_pil, ref_title, theme, ref_variation_mode="balanced", log_cb=None):
    notes = []
    if ref_title:
        notes.append(f'Image title / target concept given by the user: "{ref_title}"')
    if theme:
        notes.append(f'Extra description given by the user: "{theme}"')

    combined_text = f"{ref_title or ''} {theme or ''}".strip()
    zodiac_hint = infer_lunar_zodiac_hint(combined_text)

    mode_note = ""
    if ref_variation_mode == "style_only" and ref_pil is not None and (ref_title or theme):
        mode_note = (
            "IMPORTANT (STYLE TRANSFER MODE): Extract ONLY the visual style, art/photo medium, "
            "color palette, lighting mood, and texture from the attached image. "
            "Set 'concept', 'subject', 'core_elements', 'anchors', and context strictly from the USER'S "
            "title/description above — NOT from the objects shown in the image.\n"
        )
    elif ref_title or theme:
        mode_note = "The user's title/description is the PRIMARY THEME; the image shows the visual look and niche.\n"

    zodiac_note = (zodiac_hint["fact"] + "\n") if zodiac_hint else ""
    valid_illu = [x for x in ILLUSTRATION_TYPES if x]
    valid_cam = [x for x in CAMERA_TECHNIQUES if x]

    instruction = (
        "You analyse a reference for a commercial stock-image prompt generator.\n"
        + ("\n".join(notes) + "\n" if notes else "")
        + ("Study the attached reference image carefully.\n" if ref_pil is not None else
           "There is no image; work only from the title/description above.\n")
        + mode_note
        + zodiac_note
        + "ANTI-IP RULE: Completely ignore any visible brand names, logos, trademarks, watermarks, "
        "readable text, or recognizable celebrity/character faces in the reference. Never include them.\n"
        "CONDITIONAL 2-PATH CONTEXT ENRICHMENT:\n"
        "First classify the theme into ONE of two exact categories in 'theme_category':\n"
        '1. "seasonal_cultural": Holidays, cultural/religious celebrations, zodiac/calendar years (e.g. Chinese New Year 2027 = Fire Goat, Ramadan, Christmas), or seasonal festivals.\n'
        "   - Fill 'cultural_context' and 'enrichment_motifs' (4-6 concrete symbolic visual motifs). Leave 'real_world_scenarios' as [].\n"
        '2. "general_commercial": Everyday professions, industries, business, medical/doctor, courier/logistics, food, lifestyle, architecture, products.\n'
        '   - MUST leave \'cultural_context\' as "" and \'enrichment_motifs\' as [] (NEVER invent fantasy, fire, magic, or holograms).\n'
        "   - Fill 'real_world_scenarios' with 4-6 authentic, unbranded real-world props and micro-scenarios.\n\n"
        "Return ONLY one JSON object (no markdown) with exact keys:\n"
        '"theme_category", "cultural_context", "enrichment_motifs", "real_world_scenarios", '
        '"concept", "core_elements", "anchors", "subject", "brief", '
        '"lighting_mood", "color_palette", "composition_style", "background_type", '
        '"style" ("realistic" or "illustration"), '
        f'"illustration_type" (best match from {json.dumps(valid_illu)} or ""), '
        f'"camera_technique" (best match from {json.dumps(valid_cam)} or "").'
    )
    contents = [instruction]
    if ref_pil is not None:
        contents.append(ref_pil)

    resp = generate_content_with_retry(
        pool, model_name, contents, log_cb=log_cb,
        generation_config={"response_mime_type": "application/json"},
    )
    if resp is None:
        return None
    raw = extract_response_text(resp)
    data = _try_parse_json_object(raw) or {}

    style = str(data.get("style", "")).strip().lower()
    if style not in ("realistic", "illustration"):
        style = "realistic"

    def _as_list(v, limit=12, lower=True):
        if isinstance(v, str):
            v = v.split(",")
        out = []
        for x in (v or []):
            s = str(x).strip()
            if lower:
                s = s.lower()
            if s and s not in out:
                out.append(s)
        return out[:limit]

    theme_category = str(data.get("theme_category", "")).strip().lower()
    if theme_category not in ("seasonal_cultural", "general_commercial"):
        theme_category = "seasonal_cultural" if zodiac_hint else "general_commercial"

    cultural_context = str(data.get("cultural_context", "")).strip()
    enrichment_motifs = _as_list(data.get("enrichment_motifs"), limit=6, lower=False)
    real_world_scenarios = _as_list(data.get("real_world_scenarios"), limit=6, lower=False)
    anchors = _as_list(data.get("anchors"), limit=12, lower=True)
    core_elements = _as_list(data.get("core_elements"), limit=6, lower=False)
    concept = str(data.get("concept", "")).strip()

    if zodiac_hint:
        theme_category = "seasonal_cultural"
        real_world_scenarios = []
        el_low = zodiac_hint["element"].lower()
        an_low = zodiac_hint["animal"].lower()
        if not cultural_context or el_low not in cultural_context.lower() or an_low not in cultural_context.lower():
            cultural_context = zodiac_hint["label"]
        if not concept or el_low not in concept.lower():
            concept = zodiac_hint["label"]
        if not any(el_low in m.lower() or "flame" in m.lower() or "ember" in m.lower() for m in enrichment_motifs):
            merged = list(zodiac_hint["motifs"])
            for m in enrichment_motifs:
                if m not in merged:
                    merged.append(m)
            enrichment_motifs = merged[:6]
        for a in zodiac_hint["anchors"]:
            if a not in anchors:
                anchors.append(a)
        anchors = anchors[:12]
    elif theme_category == "general_commercial":
        cultural_context = ""
        enrichment_motifs = []
    else:
        real_world_scenarios = []

    return {
        "theme_category": theme_category,
        "cultural_context": cultural_context,
        "enrichment_motifs": enrichment_motifs,
        "real_world_scenarios": real_world_scenarios,
        "concept": concept,
        "core_elements": core_elements,
        "anchors": anchors,
        "subject": str(data.get("subject", "")).strip(),
        "brief": str(data.get("brief", "")).strip() or (raw.strip()[:500] if not data else ""),
        "visual_dna": {
            "lighting_mood": str(data.get("lighting_mood", "")).strip(),
            "color_palette": str(data.get("color_palette", "")).strip(),
            "composition_style": str(data.get("composition_style", "")).strip(),
            "background_type": str(data.get("background_type", "")).strip(),
        },
        "style": style,
        "illustration_type": _match_choice(data.get("illustration_type"), valid_illu, "Flat Illustration"),
        "camera_technique": _match_choice(data.get("camera_technique"), valid_cam, "Medium Shot"),
    }


def generate_prompts_in_batches_web(
    pool, theme, style, illustration_type, illustration_position,
    camera_technique, params, jumlah, camera_position, extra_details,
    model_name=DEFAULT_MODEL, progress_cb=None, log_cb=None,
    reference_brief="", theme_concept="", core_elements=None, theme_anchors=None,
    visual_dna=None, ref_variation_mode="balanced", copy_space_mode="none",
    output_format="universal", theme_category="", cultural_context="",
    enrichment_motifs=None, real_world_scenarios=None,
):
    is_illustration = (style or "").lower() == "illustration"
    is_midjourney = (output_format or "universal").lower() == "midjourney"
    batch_size = 12
    no_people = bool(NO_PEOPLE_RE.search(f"{extra_details} {params} {theme}"))

    extra_clean = (extra_details or "").strip().strip(",").strip()
    params_clean = (params or "").strip() if is_midjourney else ""

    if is_midjourney:
        pos_extra, neg_extra = split_extra_for_midjourney(extra_clean)
        mj_params = params_clean
        if neg_extra and "--no " not in mj_params.lower():
            mj_params = (f"{mj_params} --no {neg_extra}").strip()
        tail = (f", {pos_extra}" if pos_extra else "") + (f" {mj_params}" if mj_params else "")
    else:
        tail = f", {extra_clean}" if extra_clean else ""

    illustration_prefix = f"{illustration_type} of " if illustration_type and illustration_position == "Prefix" else ""
    illustration_suffix = f", {illustration_type}" if illustration_type and illustration_position == "Suffix" else ""
    camera_prefix = f"{camera_technique} of " if camera_technique and camera_position == "Prefix" else ""
    camera_suffix = f", {camera_technique}" if camera_technique and camera_position == "Suffix" else ""

    def assemble(body):
        body = re.sub(r"\s+", " ", (body or "")).strip()
        body = MJ_FLAG_RE.sub("", body).strip().rstrip(" ,").strip()
        body_no_dot = body.rstrip(" .")
        if extra_clean and body_no_dot.lower().endswith(extra_clean.lower()):
            body = body_no_dot[:-len(extra_clean)].rstrip(" ,.")
        illu_in_body = bool(illustration_type) and illustration_type.lower() in body.lower()
        cam_in_body = bool(camera_technique) and camera_technique.lower() in body.lower()
        active_illu_pre = "" if illu_in_body else illustration_prefix
        active_illu_suf = "" if illu_in_body else illustration_suffix
        active_cam_pre = "" if cam_in_body else camera_prefix
        active_cam_suf = "" if cam_in_body else camera_suffix
        if (active_illu_pre or active_cam_pre) and len(body) > 1 and body[0].isupper() and not body[1].isupper():
            body = body[0].lower() + body[1:]
        if active_cam_suf or active_illu_suf:
            body = body.rstrip(" ,.")
        assembled = (active_illu_pre + active_cam_pre + body + active_cam_suf + active_illu_suf).rstrip(" ,")
        if tail:
            if tail.startswith(", ") and assembled.endswith("."):
                assembled = assembled[:-1] + tail
            else:
                assembled = assembled + tail
        return assembled.strip()

    core_elements = core_elements or []
    theme_anchors = [a.lower() for a in (theme_anchors or []) if a]
    visual_dna = visual_dna or {}
    dna_parts = [
        f"{lbl}: {visual_dna[k]}"
        for k, lbl in (
            ("lighting_mood", "Lighting & Mood"),
            ("color_palette", "Color Palette"),
            ("composition_style", "Composition Feel"),
            ("background_type", "Background Feel"),
        )
        if visual_dna.get(k)
    ]
    dna_summary = "; ".join(dna_parts)

    enrichment_motifs = list(enrichment_motifs or [])
    real_world_scenarios = list(real_world_scenarios or [])
    theme_category = (theme_category or "").strip().lower()

    direct_zodiac = infer_lunar_zodiac_hint(f"{theme} {theme_concept}")
    if direct_zodiac and not cultural_context:
        theme_category = "seasonal_cultural"
        cultural_context = direct_zodiac["label"]
        if not enrichment_motifs:
            enrichment_motifs = list(direct_zodiac["motifs"])

    is_seasonal_symbolic = (theme_category == "seasonal_cultural")

    context_enrichment_rule = ""
    if is_seasonal_symbolic and (cultural_context or enrichment_motifs):
        if is_illustration:
            context_enrichment_rule = (
                f'CULTURAL / SEASONAL SYMBOLIC ENRICHMENT ({cultural_context or theme}):\n'
                + (f"- Weave these authentic symbolic motifs naturally: {', '.join(enrichment_motifs)}.\n" if enrichment_motifs else "")
                + "- Blend the year/holiday's signature element seamlessly into the reference's palette and illustration style.\n"
            )
        else:
            context_enrichment_rule = (
                f'CULTURAL / SEASONAL CONTEXT ({cultural_context or theme}):\n'
                + (f"- Incorporate authentic festive details photographically (inspired by: {', '.join(enrichment_motifs)}).\n" if enrichment_motifs else "")
            )
    elif real_world_scenarios:
        context_enrichment_rule = (
            "INDUSTRY / PROFESSION AUTHENTIC SCENARIOS:\n"
            f"- Rotate across authentic real-world props and micro-scenarios: {'; '.join(real_world_scenarios)}.\n"
            "- Keep all uniforms, parcels, vehicles, and devices PLAIN and UNBRANDED. NEVER add fantasy, fire, magic, or holograms.\n"
        )

    scene_nature_phrase = (
        "expressive, commercially sellable symbolic stock artwork"
        if (is_illustration and is_seasonal_symbolic)
        else ("clean, commercially sellable stock illustrations" if is_illustration else "authentic real-world commercial scenes")
    )

    reference_rules = ""
    if reference_brief or theme_concept or dna_summary:
        concept = theme_concept or theme
        if ref_variation_mode == "strict":
            reference_rules = (
                f'REFERENCE MODE — STRICT LAYOUT/BACKGROUND ("{concept}"):\n'
                + (f"- Reference: {reference_brief}\n" if reference_brief else "")
                + (f"- Visual DNA: {dna_summary}\n" if dna_summary else "")
                + (f"- Keep at least 2-3 signature elements: {', '.join(core_elements)}.\n" if core_elements else "")
                + "- Stay very close to the reference niche, mood, and aesthetic.\n"
            )
        elif ref_variation_mode == "style_only":
            reference_rules = (
                f'REFERENCE MODE — STYLE TRANSFER onto "{concept}":\n'
                + (f"- Apply Visual DNA: {dna_summary}\n" if dna_summary else "")
                + (f"- Style inspiration: {reference_brief}\n" if reference_brief else "")
                + f'- Every prompt MUST depict {scene_nature_phrase} strictly about "{concept}" using the reference style and color harmony.\n'
            )
        else:
            layer1 = (
                "Stay strictly inside this holiday/cultural theme and artistic style."
                if (is_illustration and is_seasonal_symbolic)
                else "Stay strictly inside this exact niche and grounded commercial setting. Never introduce unrelated niches, sci-fi, or fantasy."
            )
            reference_rules = (
                f'REFERENCE MODE — BALANCED COMMERCIAL SERIES ("{concept}"):\n'
                + (f"- Context: {reference_brief}\n" if reference_brief else "")
                + (f"- Visual DNA: {dna_summary}\n" if dna_summary else "")
                + (f"- Niche elements: {', '.join(core_elements)}.\n" if core_elements else "")
                + f"- LAYER 1 (ANTI-DRIFT): {layer1}\n"
                "- LAYER 2 (ANTI-CLONING): Vary framing/angles, poses or sub-scenes, and composition.\n"
            )

    copy_space_rule = ""
    for _lbl, (cs_key, cs_instr) in COPY_SPACE_OPTIONS.items():
        if cs_key == copy_space_mode and cs_instr:
            copy_space_rule = f"COPY SPACE RULE: {cs_instr}\n"
            break

    user_priority_rule = (
        f'USER PRIORITY MODIFIERS (appended automatically): "{extra_clean}".\n'
        "Always honor these user modifiers over conflicting background/lighting/pose from the reference. Do NOT repeat them verbatim.\n"
        if extra_clean else ""
    )

    new_bodies = []
    final_prompts = []
    max_rounds = ((jumlah + batch_size - 1) // batch_size) + 4
    rounds = 0

    while len(final_prompts) < jumlah and rounds < max_rounds:
        rounds += 1
        remaining = jumlah - len(final_prompts)
        current_batch_size = min(batch_size, remaining)
        ask_count = min(current_batch_size + 2, 15) if remaining > 1 else 1

        recent_summary = ""
        if new_bodies:
            recent = [b[:95] for b in new_bodies[-18:]]
            recent_summary = "ALREADY GENERATED (do NOT repeat these angles/scenes):\n- " + "\n- ".join(recent) + "\n"

        medium_line = (
            f"Illustration style: {illustration_type or 'commercial stock illustration'}"
            if is_illustration else
            ("Commercial editorial photography"
             + (f" (composition hint: {camera_technique})" if camera_technique else " (vary camera angles naturally)"))
        )
        format_rule = (
            "Write each prompt as 2-3 vivid, natural English sentences (40 to 70 words) ready for "
            "Google Flow, Adobe Firefly, Gemini, ChatGPT, and Meta AI. Never include --ar or --v."
            if not is_midjourney else
            "Write each prompt as a dense visual description (35 to 65 words) for Midjourney. Do NOT write --ar, --v, or --no."
        )
        if is_illustration and is_seasonal_symbolic:
            tone_rule = "COMMERCIAL STOCK ARTWORK RULES: Craft expressive, visually striking symbolic artwork faithful to the holiday/zodiac element. "
        elif is_illustration:
            tone_rule = "COMMERCIAL STOCK ARTWORK RULES: Craft clean, purposeful commercial illustrations without random fantasy clichés. "
        else:
            tone_rule = "COMMERCIAL STOCK PHOTOGRAPHY RULES: Keep all scenes grounded, authentic, and realistic. "

        commercial_guard = (
            tone_rule
            + "Never mention brand names, logos, readable text, watermarks, or copyrighted characters.\n"
            + ("STRICT NO-PEOPLE RULE: Never mention or imply any human, person, face, hand, or silhouette.\n" if no_people else "")
        )

        prompt_template = (
            f"Generate {ask_count} unique commercial stock image prompts in English.\n"
            f"Theme: {theme}\n"
            f"Medium: {medium_line}\n"
            f"Variation seed: {random.randint(1000, 9999)}\n\n"
            f"{format_rule}\n"
            f"{commercial_guard}"
            f"{context_enrichment_rule}"
            f"{reference_rules}"
            f"{copy_space_rule}"
            f"{user_priority_rule}"
            f"{recent_summary}\n"
            'Return ONLY one valid JSON object with exact key: {"prompts": ["prompt 1", "prompt 2", ...]}'
        )

        resp = generate_content_with_retry(
            pool, model_name, prompt_template, log_cb=log_cb,
            generation_config={"temperature": 0.85, "response_mime_type": "application/json"},
        )
        if resp is None:
            break

        batch_prompts = bersihkan_prompt(extract_response_text(resp))
        if no_people:
            batch_prompts = [b for b in batch_prompts if not PEOPLE_WORDS_RE.search(b)]
        if theme_anchors:
            filtered = [b for b in batch_prompts if any(a in b.lower() for a in theme_anchors)]
            if filtered:
                batch_prompts = filtered

        unique = filter_duplicates(batch_prompts, new_bodies, threshold=85)
        for body in unique[:current_batch_size]:
            new_bodies.append(body)
            final_prompts.append(assemble(body))

        if progress_cb:
            progress_cb(len(final_prompts), jumlah)

    return final_prompts[:jumlah]


# ======================================================================
# ANTARMUKA WEB STREAMLIT (SLATE & INDIGO, BYOK)
# ======================================================================
def main():
    st.set_page_config(
        page_title="Majrino Toolkit Web",
        page_icon="✨",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Session state defaults
    st.session_state.setdefault("generated_prompts", [])
    st.session_state.setdefault("prompt_context_summary", "")
    st.session_state.setdefault("metadata_rows", [])
    st.session_state.setdefault("metadata_errors", [])
    st.session_state.setdefault("model_name_input", DEFAULT_MODEL)

    # ---------------- SIDEBAR: BYOK API & MODEL ----------------
    with st.sidebar:
        st.title("Majrino Toolkit")
        st.caption(f"v{APP_VERSION} · Suite Stok Komersial")
        st.divider()

        st.subheader("⚙ Pengaturan API & Model")
        api_keys_raw = st.text_input(
            "Gemini API Key (BYOK)",
            type="password",
            placeholder="AIza..., pisahkan koma jika >1 key",
            help="API Key hanya dipakai di sesi browser Anda dan tidak disimpan di server.",
        )
        keys = parse_api_keys(api_keys_raw)
        if keys:
            st.success(f"● {len(keys)} API Key terdeteksi")
        else:
            st.warning("● Masukkan API Key Gemini Anda")
        st.markdown("[Cara buat API Key gratis ↗](https://aistudio.google.com/apikey)")

        preset_choice = st.selectbox(
            "Preset Cepat Model",
            options=MODEL_PRESETS + [CUSTOM_MODEL_LABEL],
            index=0,
        )
        if preset_choice != CUSTOM_MODEL_LABEL:
            st.session_state["model_name_input"] = preset_choice

        model_name = st.text_input(
            "Nama Model (bisa ketik manual)",
            key="model_name_input",
            placeholder="Mis. gemini-3.5-flash-lite",
        ).strip() or DEFAULT_MODEL

        if st.button("Test Koneksi API", use_container_width=True):
            if not keys:
                st.warning("Masukkan minimal 1 API Key terlebih dahulu.")
            else:
                with st.spinner(f"Menguji {len(keys)} key & model '{model_name}'..."):
                    ok_any = False
                    first_ok = None
                    lines = []
                    for i, k in enumerate(keys, 1):
                        tag = f"Key #{i} ({k[:4]}...{k[-4:]})"
                        try:
                            test_single_key_api(k)
                            lines.append(f"✓ {tag}: DITERIMA")
                            ok_any = True
                            first_ok = first_ok or k
                        except Exception as e:
                            lines.append(f"✕ {tag}: {str(e)[:90]}")
                    if first_ok:
                        try:
                            test_model_availability_api(first_ok, model_name)
                            lines.append(f"✓ Model '{model_name}' siap dipakai.")
                        except Exception as e:
                            lines.append(f"✕ Model '{model_name}': {str(e)[:120]}")
                    if ok_any:
                        st.success("\n\n".join(lines))
                    else:
                        st.error("\n\n".join(lines))

        st.divider()
        st.caption("Privasi: Gambar diproses 100% di memori (RAM) dan tidak disimpan di server.")

    # ---------------- HALAMAN UTAMA (2 TAB) ----------------
    tab_prompt, tab_meta = st.tabs(["✨ Prompt Generator", "🏷 Metadata Generator (Adobe Stock)"])

    # ==========================================================
    # TAB 1: PROMPT GENERATOR
    # ==========================================================
    with tab_prompt:
        col_left, col_right = st.columns([5, 7], gap="large")

        with col_left:
            st.subheader("1. Tema, Gaya & Format")
            theme_text = st.text_input(
                "Deskripsi / Tema",
                placeholder="Contoh: cozy minimalist living room interior",
            )
            prompt_style_label = st.segmented_control(
                "Gaya Visual",
                options=["Realistis", "Ilustrasi", "Otomatis"],
                default="Realistis",
            ) or "Realistis"

            prompt_format_label = st.selectbox("Format Output Target", options=PROMPT_OUTPUT_FORMATS)
            copy_space_label = st.selectbox("Posisi Copy Space (Ruang Teks Iklan)", options=list(COPY_SPACE_OPTIONS.keys()))
            num_prompts = st.number_input("Jumlah Prompt (1–100)", min_value=1, max_value=MAX_WEB_PROMPTS, value=10, step=1)

            st.divider()
            st.subheader("2. Referensi Gambar / Link / Judul (Opsional)")
            ref_upload = st.file_uploader("Upload Gambar Referensi", type=["jpg", "jpeg", "png", "webp"])
            ref_url = st.text_input("Link Gambar / URL", placeholder="https://.../gambar.jpg atau .png / .webp")
            ref_title = st.text_input("Judul / Konsep Gambar", placeholder="Contoh: Chinese new year 2027")
            ref_mode_label = st.segmented_control(
                "Mode Variasi Referensi",
                options=list(REF_VARIATION_MODES.keys()),
                default="Seimbang",
            ) or "Seimbang"
            st.caption(REF_VARIATION_MODES[ref_mode_label]["desc"])

            st.divider()
            st.subheader("3. Modifikator & Quick Tags")
            selected_quick = st.multiselect(
                "Quick Tags (klik untuk tambah)",
                options=list(QUICK_EXTRA_TAGS.keys()),
                default=[],
            )
            extra_base = st.text_input("Extra Details (Template Anda)", value=EXTRA_DEFAULT)

            with st.expander("Pengaturan Lanjutan (Kamera, Ilustrasi, Parameter)"):
                camera_tech = st.selectbox("Teknik Kamera (Realistis)", options=CAMERA_TECHNIQUES)
                camera_pos = st.selectbox("Posisi Kamera", options=["Suffix", "Prefix"])
                illu_type = st.selectbox("Tipe Ilustrasi", options=ILLUSTRATION_TYPES)
                illu_pos = st.selectbox("Posisi Ilustrasi", options=["Prefix", "Suffix"])
                mj_params = st.selectbox(
                    "Parameter Midjourney",
                    options=PARAM_PRESETS,
                    disabled=(prompt_format_label != "Midjourney"),
                )

            run_prompt_btn = st.button("▶ Generate Prompt", type="primary", use_container_width=True)

        with col_right:
            st.subheader("Pratinjau Hasil Prompt")

            if run_prompt_btn:
                if not keys:
                    st.error("Masukkan API Key Gemini terlebih dahulu di sidebar kiri.")
                else:
                    has_theme = bool(theme_text.strip())
                    has_title = bool(ref_title.strip())
                    has_upload = ref_upload is not None
                    has_url = bool(ref_url.strip())
                    has_any_ref = has_upload or has_url or has_title
                    ref_mode_key = REF_VARIATION_MODES[ref_mode_label]["key"]
                    style_map = {"Realistis": "realistic", "Ilustrasi": "illustration", "Otomatis": ""}
                    style_val = style_map[prompt_style_label]

                    if not (has_theme or has_any_ref):
                        st.error("Isi minimal salah satu: Deskripsi / Tema, Gambar Referensi, Link Gambar, atau Judul.")
                    elif (has_upload or has_url) and ref_mode_key == "style_only" and not (has_theme or has_title):
                        st.error("Mode 'Gaya Saja' membutuhkan Deskripsi / Tema atau Judul Gambar untuk subjek baru.")
                    elif not has_any_ref and not style_val:
                        st.error("Pilih gaya 'Realistis' atau 'Ilustrasi' jika tidak memakai referensi.")
                    else:
                        # Gabungkan Extra Details + Quick Tags tanpa duplikat
                        extra_parts = [p.strip() for p in extra_base.split(",") if p.strip()]
                        for lbl in selected_quick:
                            phrase = QUICK_EXTRA_TAGS[lbl]
                            if phrase.lower() not in {p.lower() for p in extra_parts}:
                                extra_parts.append(phrase)
                        final_extra = ", ".join(extra_parts)

                        pool = KeyPool(keys)
                        prog_bar = st.progress(0.0, text="Memulai generasi prompt...")
                        status_box = st.empty()

                        try:
                            ref_pil = None
                            if has_upload:
                                ref_pil = load_pil_from_bytes(ref_upload.getvalue())
                            elif has_url:
                                status_box.info("Mengunduh & memvalidasi gambar dari link...")
                                url_bytes = download_reference_image_bytes(ref_url.strip())
                                ref_pil = load_pil_from_bytes(url_bytes)

                            gen_kwargs = dict(
                                pool=pool,
                                theme=theme_text.strip(),
                                style=style_val,
                                illustration_type=illu_type if style_val == "illustration" else "",
                                illustration_position=illu_pos if style_val == "illustration" else "",
                                camera_technique="" if style_val == "illustration" else camera_tech,
                                params=mj_params if prompt_format_label == "Midjourney" else "",
                                jumlah=int(num_prompts),
                                camera_position="" if style_val == "illustration" else camera_pos,
                                extra_details=final_extra,
                                model_name=model_name,
                                ref_variation_mode=ref_mode_key,
                                copy_space_mode=COPY_SPACE_OPTIONS[copy_space_label][0],
                                output_format="midjourney" if prompt_format_label == "Midjourney" else "universal",
                            )

                            ctx_summary = ""
                            if has_any_ref:
                                status_box.info("Menganalisis Visual DNA & konteks referensi...")
                                ana = analyze_reference_web(
                                    pool, model_name, ref_pil, ref_title.strip(), theme_text.strip(),
                                    ref_variation_mode=ref_mode_key,
                                )
                                if ana:
                                    eff_style = style_val or ana["style"]
                                    is_illu = eff_style == "illustration"
                                    eff_illu = (illu_type or ana["illustration_type"]) if is_illu else ""
                                    eff_cam = "" if is_illu else (camera_tech or (ana["camera_technique"] if ref_mode_key == "strict" else ""))
                                    theme_parts = [t for t in (theme_text.strip(), ref_title.strip()) if t]
                                    gen_kwargs.update(
                                        theme=", ".join(theme_parts) or ana["subject"],
                                        style=eff_style,
                                        illustration_type=eff_illu,
                                        illustration_position=illu_pos if is_illu else "",
                                        camera_technique=eff_cam,
                                        camera_position="" if is_illu else camera_pos,
                                        reference_brief=ana["brief"],
                                        visual_dna=ana["visual_dna"],
                                        theme_concept=ana["concept"] or ", ".join(theme_parts),
                                        core_elements=ana["core_elements"],
                                        theme_anchors=ana["anchors"],
                                        theme_category=ana["theme_category"],
                                        cultural_context=ana["cultural_context"],
                                        enrichment_motifs=ana["enrichment_motifs"],
                                        real_world_scenarios=ana["real_world_scenarios"],
                                    )
                                    if ana["theme_category"] == "seasonal_cultural":
                                        motifs_prev = ", ".join(ana["enrichment_motifs"][:3])
                                        ctx_summary = f"Konteks [Musiman/Budaya]: {ana['cultural_context'] or ana['concept']}" + (f" · Motif: {motifs_prev}" if motifs_prev else "")
                                    else:
                                        scen_prev = ", ".join(ana["real_world_scenarios"][:3])
                                        ctx_summary = f"Konteks [Industri/Umum]: {ana['concept']}" + (f" · Skenario: {scen_prev}" if scen_prev else "")
                            else:
                                direct_z = infer_lunar_zodiac_hint(theme_text.strip())
                                if direct_z:
                                    ctx_summary = f"Konteks [Kalender/Shio]: {direct_z['label']} · Motif: {', '.join(direct_z['motifs'][:3])}"

                            def _on_prog(done, total):
                                prog_bar.progress(min(done / max(total, 1), 1.0), text=f"Membuat prompt: {done}/{total} unik...")

                            status_box.info("Menghasilkan prompt unik dengan Gemini...")
                            prompts = generate_prompts_in_batches_web(**gen_kwargs, progress_cb=_on_prog)
                            st.session_state["generated_prompts"] = prompts
                            st.session_state["prompt_context_summary"] = ctx_summary
                            prog_bar.progress(1.0, text=f"Selesai! {len(prompts)} prompt unik siap disalin.")
                            status_box.empty()
                        except Exception as e:
                            prog_bar.empty()
                            status_box.empty()
                            st.error(f"Gagal menghasilkan prompt: {e}")

            if st.session_state["prompt_context_summary"]:
                st.info(st.session_state["prompt_context_summary"])

            prompts_out = st.session_state["generated_prompts"]
            if prompts_out:
                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    st.download_button(
                        "⬇ Download .txt",
                        data="\n\n".join(prompts_out).encode("utf-8"),
                        file_name="majrino_prompts.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                with dl_c2:
                    st.download_button(
                        "⬇ Download .json",
                        data=json.dumps(prompts_out, indent=2, ensure_ascii=False).encode("utf-8"),
                        file_name="majrino_prompts.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                st.caption("Tips: Klik ikon salin di pojok kanan setiap kotak prompt untuk langsung copy-paste ke Google Flow / Firefly.")
                for idx, p in enumerate(prompts_out, 1):
                    st.markdown(f"**Prompt #{idx}**")
                    st.code(p, language=None, wrap_lines=True)
            else:
                st.info("Belum ada prompt. Isi tema atau referensi di panel kiri lalu klik **Generate Prompt**.")

    # ==========================================================
    # TAB 2: METADATA GENERATOR (ADOBE STOCK)
    # ==========================================================
    with tab_meta:
        m_left, m_right = st.columns([5, 7], gap="large")

        with m_left:
            st.subheader("1. Upload Gambar Batch")
            uploaded_imgs = st.file_uploader(
                f"Pilih gambar JPG/PNG (maks. {MAX_WEB_META_BATCH} file per batch)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            if uploaded_imgs and len(uploaded_imgs) > MAX_WEB_META_BATCH:
                st.warning(f"Batas web adalah {MAX_WEB_META_BATCH} gambar per batch. Hanya {MAX_WEB_META_BATCH} gambar pertama yang akan diproses.")
                uploaded_imgs = uploaded_imgs[:MAX_WEB_META_BATCH]

            meta_style_label = st.segmented_control(
                "Gaya Konten",
                options=["Fotografi", "Ilustrasi"],
                default="Fotografi",
            ) or "Fotografi"

            custom_ending = st.text_input(
                "Akhiran Judul Kustom (Opsional, maks. 120 karakter)",
                placeholder="Contoh: Perfect for interior design blogs and ads.",
            )
            worker_choice = st.selectbox("Worker Paralel", options=META_WORKER_CHOICES)
            run_meta_btn = st.button("▶ Proses Metadata", type="primary", use_container_width=True)

        with m_right:
            st.subheader("Hasil Metadata & Export CSV")

            if run_meta_btn:
                if not keys:
                    st.error("Masukkan API Key Gemini terlebih dahulu di sidebar kiri.")
                elif not uploaded_imgs:
                    st.error("Upload minimal 1 gambar JPG/PNG terlebih dahulu.")
                elif len(normalize_custom_ending(custom_ending)) > CUSTOM_TITLE_MAX:
                    st.error(f"Akhiran judul melebihi batas {CUSTOM_TITLE_MAX} karakter.")
                else:
                    pool = KeyPool(keys)
                    content_style = "illustration" if meta_style_label == "Ilustrasi" else "photography"
                    n_files = len(uploaded_imgs)
                    if worker_choice.startswith("Auto"):
                        workers = max(1, min(len(keys), 5, n_files))
                    else:
                        m_w = re.match(r"(\d+)", worker_choice)
                        workers = max(1, min(int(m_w.group(1)) if m_w else 1, 5, n_files))

                    prog_bar = st.progress(0.0, text=f"Memproses 0/{n_files} gambar ({workers} worker)...")
                    items = [(f.name, f.getvalue()) for f in uploaded_imgs]
                    results = []
                    errors = []
                    done_count = 0

                    try:
                        with ThreadPoolExecutor(max_workers=workers) as ex:
                            fut_map = {
                                ex.submit(
                                    process_single_metadata_in_memory,
                                    fname, raw_b, pool, model_name, content_style, custom_ending,
                                ): fname
                                for fname, raw_b in items
                            }
                            for fut in as_completed(fut_map):
                                fname = fut_map[fut]
                                try:
                                    row, err = fut.result()
                                    if row:
                                        results.append(row)
                                    elif err:
                                        errors.append(f"{fname}: {err}")
                                except Exception as exc:
                                    errors.append(f"{fname}: {exc}")
                                done_count += 1
                                prog_bar.progress(done_count / n_files, text=f"Memproses {done_count}/{n_files} gambar...")

                        results.sort(key=lambda r: r["Filename"].lower())
                        st.session_state["metadata_rows"] = results
                        st.session_state["metadata_errors"] = errors
                        prog_bar.progress(1.0, text=f"Selesai! {len(results)} berhasil, {len(errors)} gagal.")
                    except Exception as e:
                        prog_bar.empty()
                        st.error(f"Proses berhenti: {e}")

            rows = st.session_state["metadata_rows"]
            errs = st.session_state["metadata_errors"]
            if rows:
                csv_bytes = build_adobe_csv_bytes(rows)
                st.download_button(
                    "⬇ Download adobe_submission.csv (4 Kolom)",
                    data=csv_bytes,
                    file_name="adobe_submission.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.info("Upload gambar di panel kiri lalu klik **Proses Metadata** untuk menghasilkan `adobe_submission.csv`.")

            if errs:
                with st.expander(f"Lihat {len(errs)} file yang gagal"):
                    for e in errs:
                        st.write(f"- {e}")


if __name__ == "__main__":
    main()
