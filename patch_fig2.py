"""
patch_fig2.py  —  Run this in VS Code from your project root.

What it does:
  1. Unpacks PCG_ERA_Revised_IEEE_Manuscript.docx
  2. Replaces Fig 2(a) image with the new WFC 10-level grid
  3. Replaces Fig 2(b) image with the new DCGAN 10-level grid
  4. Fixes image display height in the XML (new images are shorter)
  5. Updates the Fig 2 caption and Section IV-A body text
  6. Repacks everything to PCG_ERA_Revised_v2.docx

Before running, set the three paths below.
Requires only Python 3 standard library (zipfile, shutil, os).
"""

import zipfile, shutil, os, re

# ── SET THESE THREE PATHS ────────────────────────────────────────────────────
# Path to the manuscript you uploaded (the revised IEEE docx)
DOCX_IN  = "PCG_ERA_Revised_IEEE_Manuscript.docx"

# Path to the WFC 10-level figure (the second image you attached: c62a2e09-image.png)
# This is Fig 2(a) — WFC levels
WFC_IMG  = "c62a2e09-image.png"

# Path to the DCGAN 10-level figure (the first image you attached: 8ac60cc8-image.png)
# This is Fig 2(b) — DCGAN levels
DCGAN_IMG = "8ac60cc8-image.png"

# Output path
DOCX_OUT = "PCG_ERA_Revised_v2.docx"
# ─────────────────────────────────────────────────────────────────────────────

TMP = "_tmp_patch_docx"

# 1. Unpack
if os.path.exists(TMP):
    shutil.rmtree(TMP)
os.makedirs(TMP)
with zipfile.ZipFile(DOCX_IN) as z:
    z.extractall(TMP)
print("Unpacked:", DOCX_IN)

# 2. Replace images
#    image2.png = Fig 2(a) = WFC
#    image3.png = Fig 2(b) = DCGAN
shutil.copy(WFC_IMG,   os.path.join(TMP, "word/media/image2.png"))
shutil.copy(DCGAN_IMG, os.path.join(TMP, "word/media/image3.png"))
print("Images replaced")

# 3. Patch XML
xmlpath = os.path.join(TMP, "word/document.xml")
with open(xmlpath, "r", encoding="utf-8") as f:
    xml = f.read()

# 3a. Fix image display height in XML.
#     New images are ~1050px tall (old were ~2141px); width stays the same.
#     Old EMU height: 3086100  →  New: 1614835  (same width / new aspect ratio)
#     There are 4 occurrences (2 per image): wp:extent cy and a:ext cy.
#     We replace all 4 — both images get the same new height.
n_cy = xml.count('cy="3086100"')
xml = xml.replace('cy="3086100"', 'cy="1614835"')
print(f"cy height replacements: {n_cy}")

# 3b. Caption / body text updates
replacements = [
    # Caption: WFC count
    ('are the first 20 levels of the corpus',
     'are ten representative levels'),

    # Caption: DCGAN count
    ('(b) DCGAN: 20 levels from a model retrained',
     '(b) DCGAN: ten representative levels from a model retrained'),

    # Caption: GAN arrays note
    ('GAN tile arrays were not stored',
     'GAN tile arrays were not saved from the original run'),

    # Caption: label description
    ('Labels give leniency (bottom-row gap fraction) and compressibility.',
     'Labels give leniency (bottom-row gap fraction), density, tile entropy (H) and solvability.'),

    # Section IV-A body text
    ('Fig. 2b shows levels from a GAN retrained with the same code',
     'Fig. 2b shows ten representative levels from a GAN retrained with the same code'),
]

for old, new in replacements:
    if old in xml:
        xml = xml.replace(old, new, 1)
        print(f"Updated: {old[:60]}...")
    else:
        print(f"[NOT FOUND — may already be updated]: {old[:60]}")

with open(xmlpath, "w", encoding="utf-8") as f:
    f.write(xml)
print("XML saved")

# 4. Repack to docx
if os.path.exists(DOCX_OUT):
    os.remove(DOCX_OUT)
with zipfile.ZipFile(DOCX_OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(TMP):
        for file in files:
            filepath = os.path.join(root, file)
            arcname  = os.path.relpath(filepath, TMP)
            z.write(filepath, arcname)
print("Packed:", DOCX_OUT)

# 5. Clean up
shutil.rmtree(TMP)
print("\nDone! Open", DOCX_OUT, "in Word to verify Fig 2.")
