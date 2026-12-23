"""Step 2: each object is generated alone with SD3 and cut out with BiRefNet."""
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor
from transformers import AutoModelForImageSegmentation


def generate_objects(pipe, prompts, seeds, steps=28):
    """One batch of objects."""
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    return pipe(prompts, num_inference_steps=steps, guidance_scale=7.0, generator=generators).images


def load_segmenter(device):
    net = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
    return net.to(device).half().eval()


@torch.no_grad()
def cut_out(segmenter, image):
    """Returns the image with a transparent background."""
    image = image.convert("RGB")
    pixels = normalize(to_tensor(image.resize((1024, 1024))), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    alpha = segmenter(pixels[None].to(segmenter.device).half())[-1].sigmoid()[0, 0].float().cpu().numpy()
    if (alpha > 0.5).mean() < 0.01:  # nothing found, for example in a texture: keep the whole image
        alpha = np.ones_like(alpha)
    image.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)).resize(image.size))
    return Image.alpha_composite(Image.new("RGBA", image.size), image)  # clears the hidden background
