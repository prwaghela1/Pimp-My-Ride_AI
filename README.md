# Pimp My Ride AI

Upload a photo of a car, describe a new look, and the app repaints the car. It is built to keep the car's shape and the background the same.

**Applied Machine Learning course project (EE 595), team of 2.** Stevens Institute of Technology, spring 2026.

## How it works

```mermaid
flowchart LR
    A[Car photo] --> B[SAM finds the car]
    B --> C[Canny finds its edges]
    C --> D[ControlNet and Stable Diffusion repaint it]
    D --> E[New car is blended into the original photo]
```

1. **Find the car.** Segment Anything (SAM) splits the photo into objects. The app takes the largest one as the car.
2. **Keep the shape.** Canny edge detection traces the body lines, and ControlNet makes the new image follow them.
3. **Repaint.** Stable Diffusion inpainting changes only the pixels inside the car mask.
4. **Blend.** A soft mask edge hides the join between the new car and the old background.

## Features

- Five ready-made styles, such as matte black and cyberpunk neon, or write your own
- Shows every step: the cut-out car, the mask and the edge map
- Controls for strength, guidance, steps, edge thresholds and seed

## Files

| File | What it does |
| --- | --- |
| `app.py` | Web page, built with Gradio |
| `pipeline.py` | Loads the models and runs the four steps |
| `utils.py` | Masks, edges, resizing and blending |

## Run it

You need an NVIDIA GPU. On a free CPU server, one image took about 18 minutes and came out wrong.

```bash
pip install -r requirements.txt
pip install xformers
python app.py
```

The first run downloads the SAM model, about 2.4 GB.

## Known limit

If something else in the photo is larger than the car, the app picks the wrong object.

## Use of AI

An AI assistant (Claude) helped write the code.
