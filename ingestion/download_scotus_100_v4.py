import os
import json
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

BASE = "https://www.courtlistener.com/api/rest/v4/"
COURT = "scotus"
TARGET_N = 100

OUT_DIR = Path("data")
RAW_DIR = OUT_DIR / "raw_opinions"
TXT_DIR = OUT_DIR / "texts"
OUT_JSONL = OUT_DIR / "corpus.jsonl"

RAW_DIR.mkdir(parents=True, exist_ok=True)
TXT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

token = os.getenv("CL_TOKEN")
if not token:
    raise SystemExit("Missing CL_TOKEN. In zsh: export CL_TOKEN='...'")

headers = {
    "Authorization": f"Token {token}",
    "Accept": "application/json",
}

# cache לשמות שופטים (People endpoint)
PEOPLE_CACHE = {}

def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)

def best_text_field(op: dict):
    for k in ["html_with_citations", "html", "plain_text", "xml_harvard"]:
        v = op.get(k)
        if isinstance(v, str) and v.strip():
            return k, v
    return None, ""

def fetch_json(url: str, params: dict | None = None) -> dict:
    r = requests.get(url, headers=headers, params=params, timeout=60)
    r.raise_for_status()
    return r.json()

def resolve_person_name(person_field):
    """
    person_field יכול להיות:
    - None
    - URL של people endpoint
    - dict (במקרים מסוימים)
    - int/id (נדיר)
    נחזיר שם אם אפשר, אחרת נחזיר את הערך הגולמי.
    """
    if not person_field:
        return None

    # אם זה dict ויש בו name
    if isinstance(person_field, dict):
        for key in ["name", "full_name", "name_full"]:
            if person_field.get(key):
                return person_field.get(key)
        # fallback
        return person_field.get("resource_uri") or str(person_field)

    # אם זה URL
    if isinstance(person_field, str) and person_field.startswith("http"):
        if person_field in PEOPLE_CACHE:
            return PEOPLE_CACHE[person_field]
        try:
            p = fetch_json(person_field)
            name = p.get("name") or p.get("name_full") or p.get("name_first_last") or p.get("name_last") or person_field
            PEOPLE_CACHE[person_field] = name
            return name
        except Exception:
            return person_field

    return str(person_field)

def list_opinion_ids_scotus(limit: int):
    """
    מושכים רשימת Opinions מה־Opinions endpoint (Case Law API),
    עם פילטר cluster__docket__court=scotus ומתקדמים לפי next עד שיש limit.
    """
    url = BASE + "opinions/"
    params = {
        "cluster__docket__court": COURT,
        "page_size": 20,  # אם המערכת מאפשרת יותר, זה בסדר; אם לא, נגלול עם next.
        # אפשר לצמצם שדות כדי להאיץ:
        "fields": "id,resource_uri,cluster,author,joined_by,type,download_url,date_filed,case_name,citation",
    }

    ids = []
    seen = set()

    while url and len(ids) < limit:
        data = fetch_json(url, params=params if "opinions/" in url else None)
        results = data.get("results", [])
        for item in results:
            oid = item.get("id")
            if oid and oid not in seen:
                ids.append(oid)
                seen.add(oid)
                if len(ids) >= limit:
                    break
        url = data.get("next")  # URL מלא
        params = None  # אחרי העמוד הראשון – ה-next כבר כולל פרמטרים

    return ids

def fetch_opinion(opinion_id: int) -> dict:
    return fetch_json(BASE + f"opinions/{opinion_id}/")

def main():
    # 1) נביא IDs
    opinion_ids = list_opinion_ids_scotus(TARGET_N)
    print(f"Found {len(opinion_ids)} opinion ids to fetch.")

    if not opinion_ids:
        raise SystemExit("Got 0 IDs. Connectivity/auth/filter problem.")

    # 2) נוריד ונכתוב JSONL תמיד (גם אם טקסט חסר)
    with OUT_JSONL.open("w", encoding="utf-8") as out:
        for oid in tqdm(opinion_ids, desc="Fetching opinion details"):
            raw_path = RAW_DIR / f"{oid}.json"
            txt_path = TXT_DIR / f"{oid}.txt"

            op = fetch_opinion(oid)
            raw_path.write_text(json.dumps(op, ensure_ascii=False, indent=2), encoding="utf-8")

            field, content = best_text_field(op)
            if content:
                text = html_to_text(content) if field and field.startswith("html") else content.strip()
            else:
                text = ""  # נשאיר ריק, אבל עדיין נכתוב רשומה עם metadata

            txt_path.write_text(text, encoding="utf-8")

            # שופט/ים
            author_name = resolve_person_name(op.get("author"))
            joined = op.get("joined_by") or []
            joined_names = [resolve_person_name(x) for x in joined] if isinstance(joined, list) else None

            record = {
                "opinion_id": oid,
                "court": COURT,

                # מה יש במודל:
                "case_name": op.get("case_name") or op.get("caseName"),
                "date_filed": op.get("date_filed") or op.get("dateFiled"),
                "citation": op.get("citation"),
                "type": op.get("type"),  # lead/majority/dissent/concurrence וכו' (אם קיים אצלך)
                "author": author_name,
                "joined_by": joined_names,
                "per_curiam": op.get("per_curiam"),
                "download_url": op.get("download_url"),

                # טקסט:
                "source_field_used": field,
                "text": text,
            }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")

            time.sleep(0.2)

    print(f"Done. Raw JSON: {RAW_DIR}/, Texts: {TXT_DIR}/, Corpus: {OUT_JSONL}")

if __name__ == "__main__":
    main()
