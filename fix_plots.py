#!/usr/bin/env python3
"""
Run this script in the same folder as your app.py to apply the fixes.
It will create a patched app.py with larger, readable info boxes.
"""

import shutil
import os

src = "app.py"
backup = "app.py.backup"

if not os.path.exists(src):
    print("ERROR: app.py not found in current directory")
    exit(1)

# Backup original
shutil.copy(src, backup)
print(f"Backed up original to {backup}")

with open(src, "r") as f:
    code = f.read()

patches = [
    # 1. Bigger figure
    (
        "fig = plt.figure(figsize=(22, 18))",
        "fig = plt.figure(figsize=(24, 24))"
    ),
    # 2-8. Upgrade 5-row grid to 6-row grid for all main subplots
    ("fig.add_subplot(5, 4, (1, 2))", "fig.add_subplot(6, 4, (1, 2))"),
    ("fig.add_subplot(5, 2, 3)",      "fig.add_subplot(6, 2, 3)"),
    ("fig.add_subplot(5, 2, 4)",      "fig.add_subplot(6, 2, 4)"),
    ("fig.add_subplot(5, 2, 5)",      "fig.add_subplot(6, 2, 5)"),
    ("fig.add_subplot(5, 2, 6)",      "fig.add_subplot(6, 2, 6)"),
    ("fig.add_subplot(5, 2, 7)",      "fig.add_subplot(6, 2, 7)"),
    ("fig.add_subplot(5, 2, 8)",      "fig.add_subplot(6, 2, 8)"),
    # 9-10. Move bottom info boxes to full-width slots in new row 6
    ("fig.add_subplot(5, 4, (17, 18))", "fig.add_subplot(6, 2, 11)"),
    ("fig.add_subplot(5, 4, (19, 20))", "fig.add_subplot(6, 2, 12)"),
    # 11. Bigger font + padding in Spoof Segment Statistics box
    (
        'ha="center", va="center", fontsize=10,\n                  bbox=dict(boxstyle="round,pad=0.8", facecolor=bg_color,\n                            edgecolor=edge_color, linewidth=2),',
        'ha="center", va="center", fontsize=14,\n                  bbox=dict(boxstyle="round,pad=1.2", facecolor=bg_color,\n                            edgecolor=edge_color, linewidth=3),'
    ),
    # 12. Bigger font + padding in Model Information box
    (
        'ha="center", va="center", fontsize=9,\n                    bbox=dict(boxstyle="round,pad=0.8", facecolor="#e3f2fd",\n                              edgecolor="#2196f3", linewidth=2),',
        'ha="center", va="center", fontsize=13,\n                    bbox=dict(boxstyle="round,pad=1.2", facecolor="#e3f2fd",\n                              edgecolor="#2196f3", linewidth=3),'
    ),
]

applied = 0
for find, replace in patches:
    # Handle both escaped and literal newlines
    find_actual = find.replace("\\n", "\n")
    replace_actual = replace.replace("\\n", "\n")
    if find_actual in code:
        code = code.replace(find_actual, replace_actual, 1)
        applied += 1
        print(f"  ✓ Applied: {find_actual[:55].strip()}...")
    else:
        print(f"  ✗ Not found: {find_actual[:55].strip()}...")

with open(src, "w") as f:
    f.write(code)

print(f"\n✅ Done! Applied {applied}/{len(patches)} patches to app.py")
print(f"   Original backed up to {backup}")
if applied < len(patches):
    print(f"   ⚠ {len(patches)-applied} patches not applied — check output above")
