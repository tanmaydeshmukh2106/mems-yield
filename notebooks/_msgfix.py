"""Make the repair message read correctly in both branches."""
import ast
import json
import pathlib

p = pathlib.Path(__file__).parent / "demo.ipynb"
nb = json.load(open(p, encoding="utf-8"))
cell = [c for c in nb["cells"] if c["cell_type"] == "code"][0]
lines = cell["source"]

start = next(i for i, l in enumerate(lines) if "raise SystemExit(" in l)
end = next(i for i, l in enumerate(lines[start:], start) if l.rstrip().endswith('reopen this notebook.\\n")'))

replacement = [
    "    raise SystemExit(\n",
    "        (\"\\n  numpy has been reinstalled and now imports cleanly.\"\n",
    "         if ok else\n",
    "         \"\\n  numpy was reinstalled but is STILL broken on this runtime.\")\n",
    "        + \"\\n\\n  NEXT STEP -- one click:\\n\"\n",
    "        \"    Runtime -> Restart session,  then  Runtime -> Run all\\n\\n\"\n",
    "        \"  If that still fails, get a clean machine:\\n\"\n",
    "        \"    Runtime -> Disconnect and delete runtime,  then reopen this notebook.\\n\")\n",
]

cell["source"] = lines[:start] + replacement + lines[end + 1:]
json.dump(nb, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

bad = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if s.lstrip().startswith("!"):
        continue
    try:
        ast.parse(s)
    except SyntaxError as e:
        bad += 1
        print(f"  cell {i} SYNTAX ERROR: {e}")
print("message fixed;", "all cells parse" if not bad else f"{bad} broken")
