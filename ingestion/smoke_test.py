import os, requests

BASE = "https://www.courtlistener.com/api/rest/v4/"
token = os.getenv("CL_TOKEN")
if not token:
    raise SystemExit("Missing CL_TOKEN. In zsh: export CL_TOKEN='...'" )

headers = {
    "Authorization": f"Token {token}",
    "Accept": "application/json",
}

url = BASE + "opinions/?cluster__docket__court=scotus&page_size=1"
r = requests.get(url, headers=headers, timeout=60)
print("status:", r.status_code)
print("content-type:", r.headers.get("content-type"))
print("body preview:", r.text[:300])
