"""Turn any image into test_image.h.  Usage: python make_image_header.py photo.jpg"""
import sys
 
from PIL import Image

FILE_PATH = "Final_Split/train/glass/0a605c05f76eac32be46207b114670b8730aeee1c92befd35f93b1ae4d870f51.jpg"
 
img = Image.open(FILE_PATH).convert("RGB").resize((100, 100), Image.BILINEAR)
data = img.tobytes()  # row by row, R G B
assert len(data) == 100 * 100 * 3
 
with open("imagedata.h", "w") as f:
    f.write("#pragma once\n#include <Arduino.h>\n\n")
    f.write(f"const uint8_t test_image[{len(data)}] PROGMEM = {{\n")
    for i in range(0, len(data), 20):
        f.write("  " + ",".join(str(b) for b in data[i:i + 20]) + ",\n")
    f.write("};\n")
 
print("Wrote test_image.h")
 