"""Step 3: the 2.5D prior. The cut-out objects are fitted in their boxes and stacked from far to near."""
import numpy as np
import torch
from PIL import Image

SIZE = 1024
GRAY = (125, 125, 125)


def fit(cutout, box):
    """Resize a cut-out to its box, with the proportions kept. Returns it with its top left corner."""
    cutout = cutout.crop(cutout.getchannel("A").getbbox())
    x1, y1, x2, y2 = box
    scale = min((x2 - x1) / cutout.width, (y2 - y1) / cutout.height)
    cutout = cutout.resize((max(1, round(cutout.width * scale)), max(1, round(cutout.height * scale))), Image.LANCZOS)
    return cutout, ((x1 + x2 - cutout.width) // 2, (y1 + y2 - cutout.height) // 2)


def make_prior(cutouts, objects):
    """Returns the prior image, the object masks [K, H, W] from far to near, and the order of the objects in them."""
    placed = []
    for cutout, obj in zip(cutouts, objects):
        cutout, corner = fit(cutout, obj["box"])
        mask = Image.new("L", (SIZE, SIZE))
        mask.paste(cutout.getchannel("A").point(lambda a: 255 * (a > 127)), corner)
        layer = Image.new("RGB", (SIZE, SIZE))
        layer.paste(cutout.convert("RGB"), corner)
        placed.append((layer, mask))

    # Far first. At the same depth, large first.
    order = sorted(range(len(objects)), key=lambda i: (objects[i]["depth"], np.count_nonzero(placed[i][1])), reverse=True)
    prior = Image.new("RGB", (SIZE, SIZE), GRAY)
    for i in order:
        layer, mask = placed[i]
        prior.paste(layer, mask=mask)
    masks = torch.from_numpy(np.stack([np.array(placed[i][1]) > 0 for i in order]))
    return prior, masks, order
