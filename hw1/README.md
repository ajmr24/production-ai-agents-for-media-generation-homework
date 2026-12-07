# Homework 1: GPU Media Worker

![Ten feelings cards with one ginger cat in a red scarf: happy, sad, angry, scared, surprised, calm, proud, shy, frustrated and excited](run/cards/feelings-cards-grid.jpg)

## The idea

My wife teaches preschool, and she thought feelings cards could help the toddlers in her class name what they're feeling. So I made a set: one original class cat (a ginger tabby with green eyes and a red scarf) showing ten feelings. Keeping the same cat on all ten cards was the interesting part: a prompt describes a character, it doesn't hold one fixed.

## The run

| | |
|---|---|
| Model | [Sana 1600M](https://huggingface.co/Efficient-Large-Model/Sana_1600M_1024px_diffusers), 512×512, 20 steps, seed 7 |
| Modality | Image |
| How | Nebius Serverless AI Endpoint from the Sana template, called from my laptop |
| GPU | One preemptible H100, eu-north1 |
| Date | 2026-12-07 |

10 images in one run: one startup, one model load, ten generations. The prompts, settings, times and image hashes are in [run/metrics.json](run/metrics.json).

| Measurement | Time |
|---|---:|
| Create → model ready (startup and model load) | 460.3 s |
| First image (warm-up) | 5.00 s |
| Median per image | **1.38 s** |

## Cost per image

Split the way lesson 05 does it: a fixed cost per run `F` and a cost per image `c`, at the H100 preemptible spot price of **$1.26 per hour** (eu-north1, effective 2026-12-07 18:06 UTC).

- `F` = 460.3 s × $1.26 / 3600 s = **$0.1611** per run
- `c` = 1.38 s × $1.26 / 3600 s = **$0.000482** per image
- Cost per image at N images = `F / N + c`

| Images per run | Cost per image |
|---:|---:|
| 1 | $0.1616 |
| 10 | $0.0166 |
| 1,000 | **$0.000643** |

The startup costs as much as about 330 images, so the cost per image depends almost entirely on how many images share one start. The projection leaves out disk, idle time on the Endpoint and retries. On an Endpoint the client can't separate machine startup from model load, so the 460 s covers both.

## Files

- [hw1.py](hw1.py): generates the 10 images through the Endpoint (or on a DevLab GPU with `--mode local`), records the times, and prints the cost split
- [label_cards.py](label_cards.py): adds the feeling's name under each image with Pillow, on the CPU after the run (image models misspell words)
- [run/images/](run/images/): the 10 images exactly as Sana made them
- [run/cards/](run/cards/): the labeled cards and the grid

## Run it yourself

The scripts use the course's Module 1 code (`common.py`, `image.py`, `models.py`). Clone the course repo, then point `COURSE_REPO` at it:

```bash
git clone https://github.com/DataTalksClub/production-ai-agents-for-media-generation.git
cd production-ai-agents-for-media-generation && uv sync && cd ..
export COURSE_REPO=$PWD/production-ai-agents-for-media-generation

# Create a Sana Endpoint, then straight away (it asks for the URL and token):
uv run --project "$COURSE_REPO" python hw1/hw1.py run --gpu H100 --price-per-hour 1.26 \
    --created-at 2026-12-07T22:05:00
uv run --project "$COURSE_REPO" python hw1/label_cards.py "$COURSE_REPO"/runs/hw1/<run>
```

Stop the Endpoint when the script says so: it bills while it's RUNNING.
