"""Collect retracted PLOS ONE papers with the text of their retraction notices, to label for the real-paper benchmark.

    python tools/collect_cases.py --n 250 --seed 11 --out candidates.jsonl
    python tools/collect_cases.py --epmc "Sci Rep:100,Oncotarget:60" --seed 11 --out candidates.jsonl
    python tools/collect_cases.py --controls labels.json --seed 11 --out controls.json

The first form draws retracted PLOS ONE articles from OpenAlex, finds each retraction notice through Crossref
("updated-by") and reads the notice from Europe PMC.  The second draws open-access retracted articles of other
journals from Europe PMC itself (by its journal abbreviation), with the notice its record links to.  Notices name
what was wrong (which figure, which panels, what kind of problem), so they can be turned into labels (see
real_cases_more_truth.json).  The output holds the notice texts, which name authors: keep it out of the
repository.

The third form draws one non-retracted article per labelled case: for PLOS ONE from the same year and the same
field (OpenAlex), for a case with a journal from the same journal and year (Europe PMC), so retracted papers and
controls differ in their history, not in their subject, venue or age.

All requests are keyless and polite: one at a time, with a pause, and no e-mail address unless one is set.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from paperinspector.fetch import user_agent  # noqa: E402

PLOS_ONE = "S202381698"
HERE = Path(__file__).resolve().parent


def _get(cl: httpx.Client, url: str, **params) -> httpx.Response:
    for attempt in range(4):
        try:
            r = cl.get(url, params=params or None, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError("busy", request=r.request, response=r)
            time.sleep(0.15)
            return r
        except httpx.HTTPError:
            time.sleep(5 * (attempt + 1))
    return cl.get(url, params=params or None, timeout=60)      # the caller decides what a failure costs


def known_dois() -> set[str]:
    """DOIs already in a benchmark list, so a new draw never repeats them."""
    out = set()
    for p in HERE.glob("real_cases*_dois.json"):
        d = json.loads(p.read_text())
        for v in d.values():
            if isinstance(v, list):
                out |= {x.lower() for x in v}
    return out


def retracted(cl: httpx.Client, n: int, seed: int) -> list[dict]:
    rows, page = [], 1
    while len(rows) < n:
        r = _get(cl, "https://api.openalex.org/works", filter=f"is_retracted:true,primary_location.source.id:{PLOS_ONE},"
                 "type:article", sample=n, seed=seed, page=page, **{"per-page": 200},
                 select="doi,publication_year,primary_topic,title")
        res = r.json().get("results", [])
        if not res:
            break
        for w in res:
            if w.get("doi"):
                topic = w.get("primary_topic") or {}
                rows.append({"doi": w["doi"].replace("https://doi.org/", "").lower(), "year": w.get("publication_year"),
                             "field": ((topic.get("field") or {}).get("id") or "").rsplit("/", 1)[-1],
                             "field_name": (topic.get("field") or {}).get("display_name", "")})
        page += 1
    return rows[:n]


def notice_doi(cl: httpx.Client, doi: str) -> str:
    r = _get(cl, f"https://api.crossref.org/works/{doi}")
    if r.status_code != 200:
        return ""
    ups = [u for u in r.json()["message"].get("updated-by") or [] if u.get("type") == "retraction" and u.get("DOI")]
    ups.sort(key=lambda u: u.get("source") != "publisher")         # the publisher's own deposit first
    return ups[0]["DOI"].lower() if ups else ""


def notice_text(cl: httpx.Client, ndoi: str) -> str:
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest"
    r = _get(cl, f"{base}/search", query=f'DOI:"{ndoi}"', format="json", resultType="lite")
    res = r.json().get("resultList", {}).get("result", []) if r.status_code == 200 else []
    pmcid = next((x.get("pmcid") for x in res if x.get("pmcid")), "")
    if not pmcid:
        return ""
    x = _get(cl, f"{base}/{pmcid}/fullTextXML")
    if x.status_code != 200:
        return ""
    body = x.text.split("<body>", 1)[1].split("</body>", 1)[0] if "<body>" in x.text else x.text
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).strip()


EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
NOT_ARTICLE = re.compile(r"^\s*(retraction|retracted|correction|erratum|corrigendum|expression of concern|withdrawn|"
                         r"editorial|comment|reply|response)\b", re.I)


def epmc_retracted(cl: httpx.Client, journal: str, n: int, seed: int) -> list[dict]:
    """A seeded sample of the open-access articles of one journal that Europe PMC marks as retracted, with the DOI of
    the notice their record links to ("Retraction in")."""
    q = f'PUB_TYPE:"retracted publication" AND JOURNAL:"{journal}" AND OPEN_ACCESS:Y'
    rows, cursor = [], "*"
    while True:
        js = _get(cl, f"{EPMC}/search", query=q, format="json", pageSize=500, resultType="core",
                  cursorMark=cursor).json()
        res = js.get("resultList", {}).get("result", [])
        for x in res:
            if not x.get("doi"):
                continue
            notes = (x.get("commentCorrectionList") or {}).get("commentCorrection") or []
            ref = next((c.get("reference", "") for c in notes if "Retraction in" in (c.get("type") or "")), "")
            m = re.search(r"doi:\s*(10\.\S+?)\.?\s*$", ref)
            rows.append({"doi": x["doi"].lower(), "year": int(x.get("pubYear") or 0), "journal": journal,
                         "notice_doi": m.group(1).lower() if m else ""})
        nxt = js.get("nextCursorMark")
        if not res or not nxt or nxt == cursor:
            break
        cursor = nxt
    rows.sort(key=lambda r: r["doi"])
    random.Random(f"{seed}:{journal}").shuffle(rows)
    return rows[:n]


def epmc_control(cl: httpx.Client, case: dict, seed: int, taken: set[str]) -> str:
    """One open-access research article of the case's journal and year that is not retracted: the articles of a
    random week of that year, one of them picked by a seed."""
    rng = random.Random(f"{seed}:{case['doi']}")
    for _ in range(8):
        start = datetime.date(case["year"], 1, 1) + datetime.timedelta(days=rng.randrange(358))
        q = (f'JOURNAL:"{case["journal"]}" AND OPEN_ACCESS:Y AND FIRST_PDATE:[{start} TO '
             f'{start + datetime.timedelta(days=6)}] AND NOT PUB_TYPE:"retracted publication"')
        res = _get(cl, f"{EPMC}/search", query=q, format="json", pageSize=100, resultType="lite").json()
        res = [x for x in res.get("resultList", {}).get("result", []) if x.get("doi") and x.get("pmcid")
               and not NOT_ARTICLE.match(x.get("title") or "") and x["doi"].lower() not in taken]
        if res:
            return rng.choice(sorted(res, key=lambda x: x["doi"]))["doi"].lower()
    return ""


def control_for(cl: httpx.Client, case: dict, seed: int, taken: set[str]) -> str:
    """One non-retracted PLOS ONE article from the case's year and field (Europe PMC for other journals)."""
    if case.get("journal"):
        return epmc_control(cl, case, seed, taken)
    f = f"is_retracted:false,primary_location.source.id:{PLOS_ONE},type:article,publication_year:{case['year']}"
    if case.get("field"):
        f += f",primary_topic.field.id:{case['field']}"
    s = int(hashlib.sha256(f"{seed}:{case['doi']}".encode()).hexdigest()[:8], 16) % 100000
    r = _get(cl, "https://api.openalex.org/works", filter=f, sample=10, seed=s, select="doi", **{"per-page": 10})
    for w in r.json().get("results", []):
        d = (w.get("doi") or "").replace("https://doi.org/", "").lower()
        if d and d not in taken:
            return d
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    ap.add_argument("--controls", help="a labels file (JSON: doi -> {year, field, ...}): draw one control for each")
    ap.add_argument("--epmc", help='journals from Europe PMC instead of PLOS ONE from OpenAlex, with how many to draw: '
                                   '"Sci Rep:100,Oncotarget:60"')
    a = ap.parse_args()
    with httpx.Client(headers={"User-Agent": user_agent()}, follow_redirects=True) as cl:
        if a.controls:
            cases = json.loads(Path(a.controls).read_text())
            taken = known_dois() | set(cases)
            out = {}
            for doi, c in cases.items():
                if not isinstance(c, dict) or "year" not in c:
                    continue
                d = control_for(cl, {"doi": doi, **c}, a.seed, taken)
                if d:
                    out[doi] = d
                    taken.add(d)
            Path(a.out).write_text(json.dumps(out, indent=1))
            print(f"{len(out)} controls for {len(cases)} cases")
            return
        skip = known_dois()
        out = Path(a.out)
        done = {json.loads(line)["doi"] for line in out.read_text().splitlines() if line.strip()} if out.exists() else set()
        if a.epmc:
            drawn = []
            for part in a.epmc.split(","):
                journal, _, k = part.rpartition(":")
                drawn += epmc_retracted(cl, journal.strip(), int(k), a.seed)
        else:
            drawn = retracted(cl, a.n, a.seed)
        rows = [r for r in drawn if r["doi"] not in skip and r["doi"] not in done]
        got = failed = 0
        with open(out, "a") as fh:                  # resumable: papers already in the file are not fetched again
            for i, r in enumerate(rows):
                try:
                    nd = r.get("notice_doi") or notice_doi(cl, r["doi"])
                    text = notice_text(cl, nd) if nd else ""
                except httpx.HTTPError as e:
                    failed += 1
                    print(f"skipped {r['doi']}: {type(e).__name__} (run again to retry)", flush=True)
                    continue
                fh.write(json.dumps({**r, "notice_doi": nd, "notice": text}) + "\n")
                fh.flush()
                got += bool(text)
                if i % 25 == 0:
                    print(f"{i + 1}/{len(rows)}: {got} notices read", flush=True)
        print(f"{len(rows)} retracted papers drawn now ({len(done)} already in the file), {got} new notice texts, "
              f"{failed} skipped")


if __name__ == "__main__":
    main()
