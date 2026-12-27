"""
patch_fig2_fixed.py
Run from anywhere — paths are hardcoded to your pcg_era desktop folder.
"""

import zipfile, shutil, os

BASE     = r"C:\Users\turningpointKS#\Desktop\pcg_era"
DOCX_IN  = os.path.join(BASE, "PCG_ERA_Revised_IEEE_Manuscript.docx")
WFC_IMG  = os.path.join(BASE, "c62a2e09-image.png")
DCGAN_IMG= os.path.join(BASE, "8ac60cc8-image.png")
DOCX_OUT = os.path.join(BASE, "PCG_ERA_Revised_v2.docx")
TMP      = os.path.join(BASE, "_tmp_patch_docx")

# ── If the image files have different names, change them here ──────────────
# Check what you actually have in the folder and update if needed.
# The WFC figure  (Mario—WFC Levels, Platformer.png training) → image2.png
# The DCGAN figure (DCGAN: 10 Mario Levels)                   → image3.png
# ──────────────────────────────────────────────────────────────────────────

for label, p in [("DOCX", DOCX_IN), ("WFC img", WFC_IMG), ("DCGAN img", DCGAN_IMG)]:
    if not os.path.exists(p):
        print(f"[NOT FOUND] {label}: {p}")
        print("  → Check the filename in your pcg_era folder and update this script.")
    else:
        print(f"[OK] {label}: {p}")

if not all(os.path.exists(p) for p in [DOCX_IN, WFC_IMG, DCGAN_IMG]):
    print("\nFix the missing files above, then re-run.")
    input("Press Enter to exit.")
    raise SystemExit

# 1. Unpack
if os.path.exists(TMP):
    shutil.rmtree(TMP)
os.makedirs(TMP)
with zipfile.ZipFile(DOCX_IN) as z:
    z.extractall(TMP)
print("\nUnpacked:", DOCX_IN)

# 2. Replace images
shutil.copy(WFC_IMG,   os.path.join(TMP, "word", "media", "image2.png"))
shutil.copy(DCGAN_IMG, os.path.join(TMP, "word", "media", "image3.png"))
print("Images replaced")

# 3. Patch XML
xmlpath = os.path.join(TMP, "word", "document.xml")
with open(xmlpath, "r", encoding="utf-8") as f:
    xml = f.read()

n_cy = xml.count('cy="3086100"')
xml  = xml.replace('cy="3086100"', 'cy="1614835"')
print(f"cy height replacements: {n_cy}")

replacements = [
    ('are the first 20 levels of the corpus',
     'are ten representative levels'),
    ('(b) DCGAN: 20 levels from a model retrained',
     '(b) DCGAN: ten representative levels from a model retrained'),
    ('GAN tile arrays were not stored',
     'GAN tile arrays were not saved from the original run'),
    ('Labels give leniency (bottom-row gap fraction) and compressibility.',
     'Labels give leniency (bottom-row gap fraction), density, tile entropy (H) and solvability.'),
    ('Fig. 2b shows levels from a GAN retrained with the same code',
     'Fig. 2b shows ten representative levels from a GAN retrained with the same code'),
]

for old, new in replacements:
    if old in xml:
        xml = xml.replace(old, new, 1)
        print(f"  Updated: {old[:55]}...")
    else:
        print(f"  [skip — not found]: {old[:55]}")

with open(xmlpath, "w", encoding="utf-8") as f:
    f.write(xml)
print("XML saved")

# 4. Repack
if os.path.exists(DOCX_OUT):
    os.remove(DOCX_OUT)
with zipfile.ZipFile(DOCX_OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(TMP):
        for file in files:
            fp      = os.path.join(root, file)
            arcname = os.path.relpath(fp, TMP)
            z.write(fp, arcname)
print("Packed:", DOCX_OUT)

shutil.rmtree(TMP)
print("\nDone! Open PCG_ERA_Revised_v2.docx in Word to verify Fig 2.")
input("Press Enter to exit.")
