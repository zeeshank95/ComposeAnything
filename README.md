<h1 align="center">ComposeAnything</h1>
<p align="center"><b>Composite Object Priors for Text-to-Image Generation</b><br>WACV 2027</p>
<p align="center">
  <a href="https://zeeshank95.github.io">Zeeshan Khan</a> · <a href="https://cshizhe.github.io">Shizhe Chen</a> · <a href="https://cordeliaschmid.github.io">Cordelia Schmid</a>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2505.24086">Paper</a> · <a href="https://zeeshank95.github.io/composeanything/ca.html">Project page</a> · <a href="https://www.youtube.com/watch?v=fG9bjnOMSb4">Video</a>
</p>

<p align="center"><img src="assets/kitchen.jpg" width="90%"><br><i>two apples, one bag, two dogs, four clocks and three microwaves</i></p>

An LLM plans the scene, each object is generated alone, and the objects are stacked by depth into a **2.5D prior**: a rough RGB image that you can edit. Stable Diffusion 3 then turns the prior into a real image. No training, it works at inference time.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/zeeshank95/ComposeAnything && cd ComposeAnything
pip install -r requirements.txt
hf auth login    # first accept the licence of Stable Diffusion 3 on its Hugging Face page
```

One GPU with 24 GB is enough. The models are [Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers) and [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet), and they are downloaded at the first run.

## Generate

Five examples from the paper and the video come with everything: the prompt, the object prompts, the cut-out objects, their masks, the prior and the seed. They need no LLM:

```bash
python compose.py examples/*
```

<table>
<tr>
<td width="50%" align="center"><img src="assets/turtle.jpg"><br><i>a bicycle on the top of a turtle</i></td>
<td width="50%" align="center"><img src="assets/chicken.jpg"><br><i>a chicken behind a clock</i></td>
</tr>
<tr>
<td width="50%" align="center"><img src="assets/butterfly.jpg"><br><i>a backpack hidden by a butterfly</i></td>
<td width="50%" align="center"><img src="assets/ships.jpg"><br><i>three ships sailed alongside one swan</i></td>
</tr>
</table>

Left: the prior. Right: the image. Small details can change with the GPU and the PyTorch version. The objects are the original ones, so they are kept until you change their `prompt` or `seed`.

For your own prompts, use any LLM behind an OpenAI-compatible API. We recommend the open [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), which plans as well as GPT-4.1 in our experiments:

```bash
vllm serve Qwen/Qwen3.6-27B --reasoning-parser qwen3    # in its own environment, on another GPU
export OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=none

python compose.py "a chicken behind a clock" --seeds 1 2 3
python compose.py prompts.txt                           # one prompt per line
accelerate launch compose.py prompts.txt                # on all GPUs, also for the objects of a single prompt
```

Each prompt gets a folder:

```
outputs/a_chicken_behind_a_clock/
    layout.json      the plan: edit this file
    objects/         the objects, each one generated alone and cut out
    masks/           their masks in the prior
    prior.png        the 2.5D prior
    image_1.png      the images, one per seed
```

## Edit

Everything about the scene is in `layout.json`:

```json
{
  "prompt": "a chicken behind a clock",
  "scene": "A large round clock dominates the foreground, while behind it a white chicken stands visible at the top edge.",
  "background": "a simple neutral wall",
  "objects": [
    {"name": "chicken", "prompt": "A white-feathered chicken stands and faces slightly left.", "box": [340, 290, 820, 710], "depth": 2, "seed": 0},
    {"name": "clock", "prompt": "A large round clock with bold numbers rests upright.", "box": [220, 400, 800, 950], "depth": 1, "seed": 1}
  ]
}
```

Change it and run `python compose.py outputs/a_chicken_behind_a_clock` again. Only what changed is generated.

| To | change |
|---|---|
| move or resize an object | `box`: left, top, right, bottom, on a 1024 × 1024 canvas |
| put it in front or behind | `depth`: 1 is the nearest |
| change how it looks | `prompt` |
| get another version of it, for example if the cut-out is not clean | `seed` |
| use your own picture of it | `"image": "my_dog.jpg"` |
| add or remove an object | the list, and mention it in `scene` |

The image also follows `scene`. If you put the chicken in front of the clock, say so there too.

`--prior-only` stops at `prior.png`, to check the prior first. `--seeds` gives other images of the same prior; without it, the `seed` in `layout.json` is used. `--opr` sets how closely the image follows the prior, `--scd` how strictly each region follows its own prompt. The defaults are the ones of the paper: 6 steps (down to 91% noise) and 3 steps (down to 96%).

## Code

| Step | File |
|---|---|
| 1. The LLM plans a caption, a box and a depth for each object | [`plan.py`](composeanything/plan.py), [`prompt.txt`](composeanything/prompt.txt) |
| 2. Each object is generated alone and cut out | [`objects.py`](composeanything/objects.py) |
| 3. The objects are stacked by depth into the 2.5D prior | [`prior.py`](composeanything/prior.py) |
| 4. SD3 with Object Prior Reinforcement and Spatial-Controlled Denoising | [`pipeline.py`](composeanything/pipeline.py) |

[`compose.py`](compose.py) runs the four steps. The pipeline also works alone, with your own prior and masks:

```python
import torch
from composeanything import ComposeAnythingPipeline

pipe = ComposeAnythingPipeline.from_pretrained("stabilityai/stable-diffusion-3-medium-diffusers", dtype=torch.bfloat16).to("cuda")
image = pipe.compose(prior, masks, scene, [*object_captions, background_caption])    # masks and captions from far to near
```

## Citation

```bibtex
@inproceedings{khan2027composeanything,
  title     = {ComposeAnything: Composite Object Priors for Text-to-Image Generation},
  author    = {Khan, Zeeshan and Chen, Shizhe and Schmid, Cordelia},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Licence

The code is under the [Apache 2.0](LICENSE) licence. Stable Diffusion 3 has its own licence. We build on [diffusers](https://github.com/huggingface/diffusers) and [BiRefNet](https://github.com/ZhengPeng7/BiRefNet).
