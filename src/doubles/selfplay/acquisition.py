"""Bounded, resumable capture of public corpus inputs; exact bytes remain authoritative."""
from __future__ import annotations

import json
import shutil
import ssl
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .provenance import digest, file_hash, write_json

PUBLIC_HOSTS={"pokepast.es","metavgc.com","play.limitlesstcg.com","docs.google.com"}


class PublicCapture:
    def __init__(self, cache: Path, *, limits: dict, allow_fetch: bool):
        self.cache=cache; cache.mkdir(parents=True,exist_ok=True)
        self.limits=limits; self.allow_fetch=allow_fetch
        self.lock=threading.Lock(); self.requests={"team":0,"discovery":0}
        import certifi
        self.context=ssl.create_default_context(cafile=certifi.where())

    def seed(self, receipt: dict) -> None:
        if not receipt.get("path") or not receipt.get("sha256"): return
        url=receipt["url"]; src=Path(receipt["path"])
        if file_hash(src)!=receipt["sha256"]: raise ValueError("Seed receipt input changed")
        body=self.cache/f"{digest(url)}.body"; dest=body.with_suffix(".json")
        if dest.exists():
            self.get(url,allow_cache_only=True); return
        shutil.copyfile(src,body)
        write_json(dest,{**receipt,"status":"retrieved","path":str(body.resolve()),"seed_origin_path":str(src)})

    def get(self,url: str, *, category: str="team",allow_cache_only: bool=False, request_body: dict | None=None) -> dict:
        parsed=urllib.parse.urlsplit(url)
        if parsed.scheme!="https" or parsed.hostname not in PUBLIC_HOSTS or parsed.username or parsed.password:
            raise ValueError("Only declared public HTTPS sources are allowed")
        body=self.cache/f"{digest(url if request_body is None else [url,request_body])}.body"; receipt=body.with_suffix(".json")
        if receipt.exists():
            row=json.loads(receipt.read_text(encoding="utf-8"))
            if row["url"]!=url or file_hash(body)!=row["sha256"]: raise ValueError("Capture cache integrity mismatch")
            return {**row,"path":str(body.resolve())}
        if not self.allow_fetch or allow_cache_only: return {"url":url,"status":"missing_original","path":None}
        last=None
        for attempt in range(self.limits["attempts"]):
            with self.lock:
                cap=self.limits["uncached_team_requests"] if category=="team" else self.limits["discovery_requests"]
                if self.requests[category]>=cap: return {"url":url,"status":"request_cap_reached","path":None}
                self.requests[category]+=1
            try:
                request=urllib.request.Request(url,data=None if request_body is None else json.dumps(request_body).encode("utf-8"),
                    headers={"User-Agent":"PokemonChampBot/1.0 public offline corpus research","Content-Type":"application/json"})
                with urllib.request.urlopen(request,context=self.context,timeout=self.limits["timeout_seconds"]) as response:
                    final=urllib.parse.urlsplit(response.url)
                    if final.scheme!="https" or final.hostname not in PUBLIC_HOSTS: raise ValueError("Unapproved public redirect")
                    byte_cap=self.limits.get("max_discovery_bytes",self.limits["max_bytes"]) if category=="discovery" else self.limits["max_bytes"]
                    data=response.read(byte_cap+1)
                    if len(data)>byte_cap: raise ValueError("Public source exceeds byte cap")
                    content_type=response.headers.get("Content-Type")
                data.decode("utf-8"); body.write_bytes(data)
                row={"url":url,"status":"retrieved","path":str(body.resolve()),"sha256":file_hash(body),"bytes":len(data),
                    "retrieved_at":datetime.now(timezone.utc).isoformat(),"content_type":content_type,"request_body":request_body}
                write_json(receipt,row); return row
            except (OSError,ValueError) as exc:
                last=str(exc)
                if attempt+1<self.limits["attempts"]: time.sleep(min(2**attempt,4))
        return {"url":url,"status":"retrieval_failed","path":None,"error":last}

    def many(self,urls: list[str],*,category="team") -> list[dict]:
        urls=sorted(set(urls)); results=[]
        with ThreadPoolExecutor(max_workers=min(4,self.limits["workers"])) as pool:
            for i,row in enumerate(pool.map(lambda u:self.get(u,category=category),urls),1):
                results.append(row)
                if i%100==0 or i==len(urls): print(f"Captured public {category} inputs: {i}/{len(urls)}",flush=True)
        return results
