"""Source-specific discovery/extraction with a source-neutral candidate boundary."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from urllib.parse import urljoin

from .provenance import digest


def limitless_paste(text: str) -> str:
    match=re.search(r"\bconst teamlist\s*=\s*`([^`]+)`",text)
    if not match: raise ValueError("Public sheet has no supported explicit team export")
    # Extract a literal string; never execute page JavaScript.
    return html.unescape(match[1]).replace("\r\n","\n")


def table_rows(text: str) -> list[list[dict]]:
    rows=[]
    for row in re.finditer(r"<tr\b([^>]*)>(.*?)</tr>",text,re.S|re.I):
        published_date=re.search(r'\bdata-date="([^"]+)"',row.group(1))
        tr=row.group(2)
        cells=[]
        for cell in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>",tr,re.S|re.I):
            cells.append({"text":html.unescape(re.sub(r"<[^>]+>"," ",cell)).strip(),
                "row_date":html.unescape(published_date.group(1)) if published_date else None,
                "links":re.findall(r'href="([^"]+)"',cell)})
        if cells: rows.append(cells)
    return rows


def metavgc_records(text: str) -> list[dict]:
    chunks=[json.loads(m.group(1)) for m in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)',text)]
    joined="".join(chunks); marker='"initialTeams":'
    start=joined.find(marker)
    if start<0: raise ValueError("Unsupported MetaVGC public hydration schema")
    value,_=json.JSONDecoder().raw_decode(joined[start+len(marker):])
    if not isinstance(value,list): raise ValueError("MetaVGC initialTeams is not a list")
    return [row.get("_doc",row) for row in value]


def read_paste_candidate(receipt: dict, sources: list[dict], *, structured: list[dict] | None=None) -> dict:
    raw=Path(receipt["path"]).read_text(encoding="utf-8")
    is_sheet="play.limitlesstcg.com" in receipt["url"]
    paste=limitless_paste(raw) if is_sheet else raw
    evidence=[]
    for source in sources:
        event_id=source.get("event_id"); player_id=source.get("player_id")
        evidence.append({"source_url":receipt["url"].removesuffix("/raw"),"parent_family_id":None,"parent_split":None,
            "source":source,"original_rules":source.get("source_rules_label"),"source_retrieved_at":receipt["retrieved_at"],
            "original_paste":receipt,"lineage_id":f"limitless:{event_id}:{player_id}" if event_id and player_id else None,
            "stat_system":"champions_points", "original_kind":"public_ots_html" if is_sheet else "public_paste",
            "claimed_stat_system":"not_published_in_OTS" if is_sheet else "source_reported_points_unverified",
            "extractor":"limitless-literal-export-v1" if is_sheet else "utf8-pokepaste-v1"})
    return {"candidate_id":digest([receipt["url"],receipt["sha256"]]),"paste":paste,"original_paste":paste,
        "raw_receipt":receipt,"sources":evidence,"stat_system":"champions_points", "secondary_records":structured or []}


def discover_expansion(index: dict, capture, config: dict) -> tuple[list[dict],dict]:
    sources={}; structured={}; receipts=[]; quarantine=[]; failures=[]
    def add(url,metadata,record=None):
        if not re.fullmatch(r"https://pokepast\.es/[a-f0-9]{16}",url):
            failures.append({"url":url,"reason":"not a supported complete public paste URL"}); return
        sources.setdefault(url,[]).append(metadata)
        if record: structured.setdefault(url,[]).append(record)
    records=[]
    for collection in ("metavgc-current","metavgc-louisville"):
        receipt=next(r for r in index["source_receipts"] if r["key"]==collection)
        captured=capture.get(receipt["url"],category="discovery"); receipts.append(captured)
        raw=Path(captured["path"]).read_text(encoding="utf-8")
        for record in metavgc_records(raw):
            records.append((collection,record,captured))
    for c in index["candidates"]:
        if c["discovery_status"]=="quarantined_page_wide_link":
            quarantine.append(c); continue
        allowed=[s for s in c["sources"] if s["collection"]!="victoryroad-replicas"]
        if not allowed: quarantine.append(c); continue
        for s in allowed: add(c["url"],s)
    # Published client uses POST /api/vgc/teams with limit/offset; read-only public catalog.
    for page in range(config["discovery"]["metavgc_additional_pages"]):
        body={"isActiveFormat":True,"noSlugsLimit":True,"limit":100,"offset":page*100}
        r=capture.get("https://metavgc.com/api/vgc/teams",category="discovery",request_body=body); receipts.append(r)
        if not r.get("path"): failures.append(r); break
        payload=json.loads(Path(r["path"]).read_text(encoding="utf-8"))
        batch=payload.get("data",[]) if isinstance(payload,dict) else []
        if not batch: break
        records.extend(("metavgc-public-catalog",record.get("_doc",record),r) for record in batch)
    for collection,record,receipt in records:
        meta={"collection":collection,"source_record_id":record.get("_id"),"source_rules_label":record.get("regulation"),
            "event":record.get("tournament"),"event_id":record.get("tournamentId"),"event_date":record.get("tournamentDate"),
            "player":record.get("player"),"player_id":record.get("playerId"),"structured_receipt":receipt,"structured_record_sha256":digest(record)}
        add(record.get("pokepaste", ""),meta,record)
    listing=capture.get("https://play.limitlesstcg.com/tournaments/completed?game=VGC",category="discovery"); receipts.append(listing)
    sheet_sources={}; selected=[]
    if listing.get("path"):
        rows=table_rows(Path(listing["path"]).read_text(encoding="utf-8"))
        seen_organizers=set()
        for row in rows:
            event_cell=next((cell for cell in row if cell["text"] and any(re.fullmatch(r"/tournament/[a-f0-9]+(?:/standings)?",u) for u in cell["links"])),None)
            organizer_cell=next((cell for cell in row if any("/organizer/" in u for u in cell["links"])),None)
            if not event_cell or not organizer_cell: continue
            organizer=organizer_cell["text"]
            if organizer in seen_organizers: continue
            seen_organizers.add(organizer)
            event_url=next(u for u in event_cell["links"] if re.fullmatch(r"/tournament/[a-f0-9]+(?:/standings)?",u)).removesuffix("/standings")
            selected.append({"event":event_cell["text"],"event_id":event_url.rsplit("/",1)[-1],"organizer":organizer,
                "event_date":row[0]["row_date"],"collection":"limitless-public-ots","source_rules_label":"not extracted; exact rules retained in event HTML"})
            if len(selected)>=config["discovery"]["limitless_events"]: break
        for meta in selected:
            url=f"https://play.limitlesstcg.com/tournament/{meta['event_id']}"
            event=capture.get(url,category="discovery"); receipts.append(event)
            if not event.get("path"): failures.append(event); continue
            text=Path(event["path"]).read_text(encoding="utf-8")
            description=re.search(r'<meta name="description" content="([^"]*)"',text)
            published_rules=re.search(r" - (.+?) format - ",html.unescape(description.group(1))) if description else None
            if published_rules: meta["source_rules_label"]=published_rules.group(1)
            sheet_links=set(re.findall(r'href="([^\"]+/player/[^\"]+/teamlist)"',text))
            if not sheet_links:
                links=re.findall(r'href="([^"]+/standings)"',text)
                if links:
                    standings=capture.get(urljoin(url,links[0]),category="discovery"); receipts.append(standings)
                    if standings.get("path"): text=Path(standings["path"]).read_text(encoding="utf-8")
                    sheet_links=set(re.findall(r'href="([^\"]+/player/[^\"]+/teamlist)"',text))
            # Explicit player links are public sheet candidates; failures remain visible.
            if not sheet_links:
                players=set(re.findall(r'href="([^\"]+/player/[^\"/?]+)"',text))
                sheet_links={u+"/teamlist" for u in players}
            for link in sorted(sheet_links)[:config["discovery"]["sheets_per_event"]]:
                full=urljoin(url,html.unescape(link)); player=full.split("/player/",1)[1].split("/",1)[0]
                sheet_sources[full]=[{**meta,"player_id":player,"event_receipt":event}]
    raw=capture.many([u+"/raw" for u in sources]+list(sheet_sources))
    receipts.extend(raw); candidates=[]
    for receipt in raw:
        if not receipt.get("path"): failures.append(receipt); continue
        url=receipt["url"].removesuffix("/raw")
        try: candidates.append(read_paste_candidate(receipt,sheet_sources.get(url) or sources[url],structured=structured.get(url)))
        except ValueError as exc: failures.append({"url":url,"reason":str(exc)})
    return candidates,{"receipts":receipts,"quarantined_discovery_links":quarantine,"failures":failures,
        "selected_limitless_events":selected,"metavgc_records":len(records),"paste_urls":len(sources),"sheet_urls":len(sheet_sources),
        "request_counts_this_process":capture.requests,"discovery_truncated":True,
        "truncation_reason":"Explicit recipe page/event/sheet caps; advertised collection totals are not acquired counts"}
