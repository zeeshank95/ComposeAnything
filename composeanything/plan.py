"""Step 1: an LLM turns the prompt into a layout: a caption, a box and a depth for each object."""
import re
from pathlib import Path

from openai import OpenAI

INSTRUCTIONS = (Path(__file__).parent / "prompt.txt").read_text()


def plan(prompt, model, tries=3):
    """Works with any OpenAI-compatible server: set OPENAI_BASE_URL and OPENAI_API_KEY."""
    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": f"Caption: {prompt}"}]
    client = OpenAI()
    for attempt in range(tries):
        answer = client.chat.completions.create(model=model, messages=messages).choices[0].message.content
        try:
            return {"prompt": prompt, **parse(answer)}
        except ValueError:
            if attempt == tries - 1:
                raise


def parse(answer):
    text = re.sub(r"[*#`]", "", answer.split("</think>")[-1])
    find = lambda pattern: [match.strip() for match in re.findall(pattern, text)]
    names = re.findall(r"^\s*\d+\.\s*(.+?)\s*$", text.split("Object_Descriptions")[0].split("Objects")[-1], re.M)
    captions = find(r"Caption_object_\d+\s*\(isolated\):\s*(.+)")
    depths = find(r"Relative_depth_\d+:\s*(\d+)")
    boxes = [[min(max(int(float(v)), 0), 1024) for v in box.split(",")] for box in find(r"Box_object_\d+:\s*\[([\d., ]+)\]")]
    scene, background = find(r"Compositional_caption:\s*(.+)"), find(r"Background_caption:\s*(.+)")

    if not len(names) == len(captions) == len(depths) == len(boxes):
        raise ValueError(f"{len(names)} names, {len(captions)} captions, {len(depths)} depths, {len(boxes)} boxes")
    if not all(len(box) == 4 and box[0] < box[2] and box[1] < box[3] for box in boxes):
        raise ValueError(f"wrong box in {boxes}")
    if not scene or not background:
        raise ValueError("no scene or background caption")
    objects = [
        {"name": name, "prompt": caption, "box": box, "depth": int(depth), "seed": seed}
        for seed, (name, caption, box, depth) in enumerate(zip(names, captions, boxes, depths))
    ]
    return {"scene": scene[-1], "background": background[-1], "objects": objects}
