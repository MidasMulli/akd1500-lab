"""Recount the front-page visual-memory numbers from the recorded Explorer profile.
Run from the repository root: python3 evidence/visual-memory-20261026/counts.py
"""
import json, ast, hashlib, sys
P = "instruments/explorer/generated/20261026-visual-memory-v4.json"
raw = open(P, "rb").read()
d = json.loads(raw)
ev = d["arms"]["adaptive"]["events"]
def edits(e):
    c = e["counts"]; c = ast.literal_eval(c) if isinstance(c, str) else c
    return sum(x["added"] for x in c), sum(x["removed"] for x in c)
def ok(e): return int(e["prediction"]) == int(e["evaluation_target"])
out = {"profile_sha256": hashlib.sha256(raw).hexdigest(), "events": len(ev)}
for ph in ("old", "before", "after", "retention"):
    q = [e for e in ev if e["phase"] == ph]
    out[ph] = {"correct": sum(ok(e) for e in q), "total": len(q), "events_that_changed_connections": sum(1 for e in q if edits(e) != (0, 0))}
mug = [e for e in ev if e["image_id"].endswith("_o8")]
t = next(e for e in mug if e["index"] == "64" or int(e["index"]) == 64)
out["mug_teach_event"] = {"index": int(t["index"]), "image": t["image_id"], "label": int(t["teaching_label"]), "predicted_class": int(t["prediction"]), "replaced": edits(t)}
q = next(e for e in mug if int(e["index"]) == 178)
out["mug_recall_event"] = {"index": 178, "image": q["image_id"], "correct": ok(q), "edits": edits(q)}
for ph in ("old", "before", "after", "retention"):
    m = [e for e in mug if e["phase"] == ph]
    out["mug_" + ph] = {"correct": sum(ok(e) for e in m), "total": len(m)}
teach=[e for e in ev if e["role"]=="teach"]
out["teach_events"]={"total":len(teach),"changed_connections":sum(1 for e in teach if edits(e)!=(0,0))}
out["class_0_name_in_film_data"] = "plug adapter (object 0), mug is object 8"
print(json.dumps(out, indent=1))
