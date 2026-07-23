import requests, json, sys

terms = ["製糖", "砂糖", "糖業", "甘蔗", "甜菜", "糖蜜"]
start = int(sys.argv[1])
end = int(sys.argv[2])
found = []

for pid in range(start, end):
    try:
        r = requests.get(f"https://dl.ndl.go.jp/api/iiif/{pid}/manifest.json", timeout=3)
        if r.status_code == 200:
            label = r.json().get("label", "")
            if any(t in label for t in terms):
                d = r.json()
                ri = next((m["value"] for m in d.get("metadata",[]) if m.get("label")=="Access Restrictions"), "")
                p = len(d.get("sequences", [{}])[0].get("canvases", []))
                found.append({"pid":pid,"title":label,"rights":ri,"pages":p})
                print(f"FOUND: {pid} {label} [{ri}] ({p}p)", flush=True)
    except:
        pass

with open(f"/tmp/ndl_sugar_{start}_{end}.json","w") as f:
    json.dump(found, f, ensure_ascii=False, indent=2)
print(f"\nDONE: {len(found)} sugar books in range {start}-{end}")
