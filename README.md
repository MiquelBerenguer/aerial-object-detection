# DroneFind: finding people and vehicles in drone footage

Upload a photo or a video taken from a drone, choose what to look for, and get the matches circled and counted.
From high up, people and cars are only a few pixels wide, so general detectors miss them. DroneFind runs a model
fine-tuned on aerial footage and also offers a zero-shot mode for objects it was never trained on.

Team project from the Tallinn Summer School (2026).

## Two models

| Mode | Model | What you type |
|---|---|---|
| **Fine-tuned** | YOLO11s fine-tuned on the [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) dataset, exported to ONNX (`best.onnx`) | Pick classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor |
| **Zero-shot** | YOLO-World (`yolov8s-world`) | Any text, e.g. `boat`, `red car`, `tent` |

In zero-shot mode, large images are cut into overlapping 640 px tiles (20 % overlap), each tile is searched, and
duplicate boxes along the tile seams are merged with non-maximum suppression. Tiny objects survive this, while a
single downscaled pass would lose them.

## Readable results

Drawing hundreds of boxes on a crowded street makes the result unreadable, so the renderer was designed around
that:

- An ellipse per object, with one stable colour per class.
- Labels with class, reading-order number and confidence, e.g. `car #3 0.91`.
- Overlapping detections of the same class merge into one shape with a count, e.g. `person x12`.
- Fainter shapes for less confident detections.
- A count badge on every result, including `0 found`.
- Line width and text size adapt to the image resolution.

Videos are processed frame by frame at a chosen sample rate and returned as an annotated MP4.

## Run it

Requirements: Python 3.9+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
python app.py
```

The Gradio interface opens in the browser. The fine-tuned model (`best.onnx`) is included. The YOLO-World weights
are downloaded the first time zero-shot mode is used.

## Code

```
app.py       Gradio interface: image and video tabs, model choice, confidence slider
detector.py  picks the model and returns detections in one common format
decoder.py   zero-shot pipeline: tiling, per-tile inference, NMS across seams
render.py    draws ellipses, labels, clusters and the count badge
video.py     samples video frames, runs detection and writes the annotated MP4
best.onnx    fine-tuned YOLO11s weights
```
