"""ComposeAnything: from a prompt to a 2.5D prior to an image.

python compose.py "a chicken behind a clock"          one prompt
python compose.py prompts.txt                         one prompt per line
python compose.py outputs/a_chicken_behind_a_clock    again, after you edited its layout.json
accelerate launch compose.py prompts.txt              on all GPUs
"""
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import torch
from accelerate import PartialState
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from composeanything import ComposeAnythingPipeline, cut_out, generate_objects, load_segmenter, make_prior, plan

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("inputs", nargs="+", help="prompts, .txt files with one prompt per line, or folders with a layout.json")
parser.add_argument("--out", default="outputs", type=Path)
parser.add_argument("--seeds", type=int, nargs="+", help="one image per seed (the seed of the layout.json, else 41)")
parser.add_argument("--llm", default="Qwen/Qwen3.6-27B", help="the planner, on an OpenAI-compatible server")
parser.add_argument("--opr", default=6, type=int, help="steps with Object Prior Reinforcement: more = closer to the prior")
parser.add_argument("--scd", default=3, type=int, help="steps with Spatial-Controlled Denoising: more = stricter regions")
parser.add_argument("--object-steps", default=28, type=int, help="denoising steps for the single objects")
parser.add_argument("--batch", default=4, type=int, help="objects generated together")
parser.add_argument("--prior-only", action="store_true", help="stop after prior.png")


def find_folders(inputs, out):
    """The folder of each input, and the prompts that still need a plan."""
    folders, unplanned = [], {}
    for item in inputs:
        if os.path.isfile(os.path.join(item, "layout.json")):
            folders.append(Path(item))
            continue
        prompts = Path(item).read_text().splitlines() if item.endswith(".txt") else [item]
        for prompt in filter(str.strip, prompts):
            folder = out / re.sub(r"\W+", "_", prompt.lower()).strip("_")[:100]
            folders.append(folder)
            if not (folder / "layout.json").is_file():
                unplanned[folder] = prompt.strip()
    return folders, unplanned


def write_plan(folder, prompt, llm):
    try:
        layout = plan(prompt, llm)
    except ValueError as error:
        return print(f"skipped {prompt!r}: {error}")
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(layout, indent=2, ensure_ascii=False)
    text = re.sub(r"\[\s+(\d+),\s+(\d+),\s+(\d+),\s+(\d+)\s+\]", r"[\1, \2, \3, \4]", text)  # each box on one line
    (folder / "layout.json").write_text(text)


def cutout_path(folder, i, obj):
    return folder / "objects" / f"{i:02d}_{re.sub(r'[^a-z0-9]+', '_', obj['name'].lower())}.png"


def recipe(obj, steps):
    """What a cut-out was made from. It is stored in the PNG, so that only changed objects are made again."""
    return json.dumps([obj["image"]] if "image" in obj else [obj["prompt"], obj["seed"], steps])


def is_current(path, obj, steps):
    return path.is_file() and Image.open(path).text.get("recipe") == recipe(obj, steps)


def save_cutout(path, cutout, obj, steps):
    info = PngInfo()
    info.add_text("recipe", recipe(obj, steps))
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(".part")  # an interrupted run never leaves a broken file
    cutout.save(part, "PNG", pnginfo=info)
    part.replace(path)


def main():
    args = parser.parse_args()
    state = PartialState(timeout=timedelta(hours=2)) if torch.cuda.device_count() > 1 else PartialState()
    share = lambda items: items[state.process_index :: state.num_processes]

    # 1. Plan a layout for each prompt.
    folders, unplanned = find_folders(args.inputs, args.out)
    state.wait_for_everyone()  # every GPU lists the missing files before any GPU writes one, so that all share the same list
    with ThreadPoolExecutor(64) as pool:
        list(pool.map(lambda item: write_plan(*item, args.llm), share(list(unplanned.items()))))
    state.wait_for_everyone()
    folders = [folder for folder in folders if (folder / "layout.json").is_file()]
    layouts = {folder: json.loads((folder / "layout.json").read_text()) for folder in folders}

    pipe = ComposeAnythingPipeline.from_pretrained("stabilityai/stable-diffusion-3-medium-diffusers", dtype=torch.bfloat16)
    pipe.to(state.device).set_progress_bar_config(disable=True)
    segmenter = load_segmenter(state.device)

    # 2. Generate each object alone and cut it out. An object with an "image" is cut out of that picture instead.
    objects = [(cutout_path(folder, i, obj), obj) for folder in folders for i, obj in enumerate(layouts[folder]["objects"])]
    objects = share([(path, obj) for path, obj in objects if not is_current(path, obj, args.object_steps)])
    state.wait_for_everyone()
    for path, obj in objects:
        if "image" in obj:
            save_cutout(path, cut_out(segmenter, Image.open(obj["image"])), obj, args.object_steps)
    objects = [(path, obj) for path, obj in objects if "image" not in obj]
    for i in range(0, len(objects), args.batch):
        batch = objects[i : i + args.batch]
        images = generate_objects(pipe, [obj["prompt"] for _, obj in batch], [obj["seed"] for _, obj in batch], args.object_steps)
        for (path, obj), image in zip(batch, images):
            save_cutout(path, cut_out(segmenter, image), obj, args.object_steps)
    state.wait_for_everyone()

    for folder, seed in share([(folder, seed) for folder in folders for seed in args.seeds or [layouts[folder].get("seed", 41)]]):
        layout = layouts[folder]
        if not layout["objects"]:  # only a background, for example "a snowy landscape": plain SD3
            pipe(layout["scene"], generator=torch.Generator().manual_seed(seed)).images[0].save(folder / f"image_{seed}.png")
            continue
        # 3. Stack the objects by depth.
        cutouts = [Image.open(cutout_path(folder, i, obj)) for i, obj in enumerate(layout["objects"])]
        prior, masks, order = make_prior(cutouts, layout["objects"])
        prior.save(folder / "prior.png")
        (folder / "masks").mkdir(exist_ok=True)
        for i, mask in zip(order, masks):
            Image.fromarray(mask.numpy()).save(folder / "masks" / f"{i:02d}.png")
        if args.prior_only:
            continue
        # 4. Turn the prior into an image.
        captions = [layout["objects"][i]["prompt"] for i in order] + [layout["background"]]
        image = pipe.compose(prior, masks, layout["scene"], captions, seed, args.opr, args.scd)
        image.save(folder / f"image_{seed}.png")
        print(folder / f"image_{seed}.png", flush=True)


if __name__ == "__main__":
    main()
