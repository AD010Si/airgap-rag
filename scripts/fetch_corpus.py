"""Download the public US Army field manuals listed in corpus.csv and verify each one.

For each publication: read its armypubs details page, find the PDF, download with resume
until the size matches the server's Content-Length, and keep it only if its first pages
carry the statement "Approved for public release; distribution is unlimited".
Writes data/raw/<number>.pdf and data/raw/manifest.json (URL, bytes, pages, sha256).

    python scripts/fetch_corpus.py
"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

BASE = "https://armypubs.army.mil"
UA = {"User-Agent": "Mozilla/5.0"}
OUT = "data/raw"


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def pdf_url(pub_id):
    html = get(f"{BASE}/ProductMaps/PubForm/Details.aspx?PUB_ID={pub_id}").decode("utf-8", "ignore")
    links = re.findall(r"(epubs/DR_pubs/[^'\"]+?\.pdf)", html)
    if not links:
        raise RuntimeError(f"no PDF link on details page {pub_id}")
    return f"{BASE}/{links[0]}"


def download(url, path, tries=8):
    """curl with resume (-C -) until the file has the server's Content-Length."""
    head = urllib.request.urlopen(urllib.request.Request(url, headers=UA, method="HEAD"), timeout=60)
    size = int(head.headers["Content-Length"])
    for t in range(tries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == size:
            return size
        subprocess.run(["curl", "-s", "-A", UA["User-Agent"], "--max-time", "900", "-C", "-", "-o", path, url])
        time.sleep(2 * t)
    raise RuntimeError(f"incomplete download {url}: {os.path.getsize(path)} of {size} bytes")


def verify(path):
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", path], capture_output=True, text=True).stdout).group(1))
    front = subprocess.run(["pdftotext", "-f", "1", "-l", "6", path, "-"], capture_output=True, text=True).stdout
    public = re.search(r"approved\s+for\s+public\s+release", front, re.I) is not None
    return pages, public


def main():
    os.makedirs(OUT, exist_ok=True)
    mpath = os.path.join(OUT, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for row in csv.DictReader(open("corpus.csv")):
        num = row["number"]
        if num in manifest and manifest[num].get("public"):
            continue
        path = os.path.join(OUT, num.replace(" ", "_") + ".pdf")
        try:
            url = pdf_url(row["pub_id"])
            size = download(url, path)
            pages, public = verify(path)
        except Exception as e:  # keep going; report at the end
            print(f"FAILED {num}: {e}", flush=True)
            continue
        if not public:
            os.remove(path)
            print(f"REJECTED {num}: no public-release statement", flush=True)
            continue
        sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
        manifest[num] = dict(title=row["title"], pub_id=row["pub_id"], url=url, bytes=size, pages=pages,
                             sha256=sha, public=True, file=os.path.basename(path))
        json.dump(manifest, open(mpath, "w"), indent=1)
        print(f"ok {num}: {pages} pages, {size / 1e6:.1f} MB", flush=True)
    print(f"{len(manifest)} manuals, {sum(m['pages'] for m in manifest.values())} pages", flush=True)
    sys.exit(0 if len(manifest) else 1)


if __name__ == "__main__":
    main()
