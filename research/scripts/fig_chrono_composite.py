"""Multi-exposure composite for Fig. 4 (illustration only). Robot pixels are selected by colour (white/grey body, orange
disabled leg) and by difference to the robot-free background, so the floor's moving light spot, the robot's shadow and its
mirror image in the floor are not pasted. Poses are pasted opaque in time order (later on top)."""
import numpy as np, sys
from PIL import Image
from scipy import ndimage
d, tag, steps, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], sys.argv[4]
bg = np.load(f'{d}/{tag}_bg.npy').astype(float)
img = bg.copy()
FLOOR_BOX = [(76, 328, 362, 895, 952)]                       # (step, rows, cols), checked by eye
for t in steps:
    f = np.load(f'{d}/{tag}_c{t:04d}.npy').astype(float)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    luma = 0.3 * r + 0.59 * g + 0.11 * b
    body = (b - r < 18) & (luma > 75)                       # white / grey, not blue floor or blue-tinted reflection
    orange = (r > 150) & (r - b > 70) & (r - g > 30)
    diff = np.abs(f - bg).sum(-1) > 40
    m = (body | orange) & diff
    m = ndimage.binary_opening(m, iterations=1)
    for (tt, y0, y1, x0, x1) in FLOOR_BOX:                 # mirror image of a leg touching a foot (below the floor line)
        if tt == t:
            m[y0:y1, x0:x1] = False
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == 1 + int(np.argmax(sizes))                  # the robot; drops specks and the leg's mirror image
    m = ndimage.binary_closing(m, iterations=2)
    m = ndimage.binary_fill_holes(m)
    soft = ndimage.gaussian_filter(m.astype(float), 0.6).clip(0, 1)
    img = img * (1 - soft[..., None]) + f * soft[..., None]
Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out)
