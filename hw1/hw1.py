"""Homework 1: GPU Media Worker.

Generates 10 images with Sana in ONE run (one startup, one model load, ten generations),
records the times, and projects the cost per asset the way lesson 05 does: F / N + c.

Two ways to run it:

  Endpoint (default, from your laptop). Click Create on the Sana template, copy the URL, and
  start this script straight away. It polls until the model answers, then generates:

      uv run python my-homework/hw1.py run --mode endpoint --gpu L40S --price-per-hour 0.75

  DevLab (inside JupyterLab on a GPU; loads Sana into this process). Copy this file into the
  repo clone on the DevLab, then pass the startup you read from the console:

      uv run python my-homework/hw1.py run --mode local --gpu L40S --price-per-hour 1.55 \
          --startup-s 120

Recompute the cost later with another price (the run is saved in metrics.json):

      uv run python my-homework/hw1.py cost runs/hw1/<run>/metrics.json --price-per-hour 0.75
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

# The course repo clone: this file's parent folder, or set COURSE_REPO to point at it.
REPO = Path(os.environ.get("COURSE_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(REPO / "01-consistent-media-generation-on-serverless-gpus" / "code"))

from common import (  # noqa: E402
    asset_record,
    calculate_cost,
    metrics,
    setup_endpoint,
    wait_ready,
    write_json,
)
from models import SANA  # noqa: E402

# --- Your creative idea -------------------------------------------------------------------
# One idea, ten variations. Change these to your own. Keep them free of real people, brands
# and known characters (the course rule). Q1 of the homework asks for the idea behind them.
IDEA = "Preschool feelings cards: one original class cat showing ten emotions"
# The full character description goes in every prompt: a prompt doesn't hold a character
# fixed on its own (lesson 02), so repeating every trait is the best a prompt alone can do.
CHARACTER = (
    "a small round ginger tabby kitten with big green eyes, a white chest "
    "and a red knitted scarf"
)
STYLE = (
    "children's picture book illustration, simple shapes, thick soft outlines, flat bright "
    "colors, plain cream background, full body, centered, no text, no letters"
)
FEELINGS = {  # feeling -> how a preschooler would recognise it
    "happy": "smiling wide with both arms up in the air",
    "sad": "sitting with drooping ears, head down, one tear on its cheek",
    "angry": "frowning with red cheeks, paws clenched, stomping one foot",
    "scared": "wide eyes, ears flat, hiding half under a blanket",
    "surprised": "mouth open in a round O, eyebrows up, paws on its cheeks",
    "calm": "eyes closed, sitting cross-legged, taking a slow deep breath",
    "proud": "chest puffed out, holding up a colorful painting it made",
    "shy": "peeking out from behind a door with a small smile, looking down",
    "frustrated": "scrunched-up face next to a tower of wooden blocks that fell over",
    "excited": "bouncing on its toes with sparkly eyes, clapping its paws",
}
PROMPTS = [f"{STYLE}: {CHARACTER} feeling {feeling}, {cue}" for feeling, cue in FEELINGS.items()]
SEED = SANA.seed  # one seed for all ten: only the feeling changes
# -------------------------------------------------------------------------------------------


def parse_time(value: str) -> datetime:
    """ISO 8601 time, e.g. 2026-12-07T18:42:10Z. Without a timezone, it's your local time."""
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return t if t.tzinfo else t.astimezone()


def now() -> datetime:
    return datetime.now(UTC)


def run(args: argparse.Namespace) -> None:
    from image import ImageGenerator, image_comparison

    folder = Path(args.out or REPO / "runs" / "hw1" / now().strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    started = now()

    if args.mode == "endpoint":
        created = parse_time(args.created_at) if args.created_at else started
        if not args.created_at:
            print("No --created-at: counting startup from now. Start this right after Create.")
        base, token = setup_endpoint(REPO / "01-consistent-media-generation-on-serverless-gpus"
                                     / "code" / ".env")
        print("Waiting for the model to answer on /v1/models (502s are normal while it loads)...")
        wait_ready(base, token, deadline_s=args.ready_deadline)
        ready = now()
        fixed_s = (ready - created).total_seconds()
        if args.running_at:  # from the console: when the status turned RUNNING
            startup_s = (parse_time(args.running_at) - created).total_seconds()
            load_s = fixed_s - startup_s
        else:  # the client can't tell the two apart: book it all as startup
            startup_s, load_s = fixed_s, 0.0
        print(f"Ready {fixed_s:.1f} s after Create (startup {startup_s:.1f} s, load {load_s:.1f} s)")
        gen = ImageGenerator(base, token)
    else:
        if args.startup_s is None:
            sys.exit("--mode local needs --startup-s: DevLab Create -> JupyterLab up, in seconds")
        startup_s = args.startup_s
        gen = ImageGenerator.local()  # prints the load time and VRAM
        load_s = gen.load_s
        ready = now()

    paths, latencies = [], []
    for i, prompt in enumerate(PROMPTS):
        print(f"[{i + 1}/{len(PROMPTS)}] ", end="")
        path = gen.generate_image(prompt, out=folder / f"asset-{i:03d}.png", seed=SEED)
        paths.append(path)
        latencies.append(round(gen.last_s, 4))
    finished = now()

    (folder / "contact-sheet.jpg").write_bytes(image_comparison(paths[:5], height=256))
    (folder / "contact-sheet-2.jpg").write_bytes(image_comparison(paths[5:], height=256))

    m = metrics({"model": gen.model, "idea": IDEA, "prompts": PROMPTS, "seed": SEED,
                 "params": SANA.params}, mode=args.mode)
    m.update(
        startup_s=round(startup_s, 3),
        load_s=round(load_s, 3),
        latency_s=latencies,
        ready_wait_s=round((ready - started).total_seconds(), 3),
        assets=[asset_record(p) for p in paths],
        status="completed",
        started_at=started.isoformat(),
        ready_at=ready.isoformat(),
        finished_at=finished.isoformat(),
        price_per_hour=args.price_per_hour,
        billing=args.billing,
        billing_basis="projection",
    )
    m["env"]["gpu"] = args.gpu
    if gen.peak_vram_gb is not None:
        m["env"]["peak_vram_gb"] = round(gen.peak_vram_gb, 2)
    write_json(folder / "metrics.json", m)
    print(f"\nSaved 10 assets, contact sheets and metrics.json to {folder}")
    if args.mode == "endpoint":
        print("\n>>> STOP THE ENDPOINT NOW in the console (it bills while RUNNING). <<<")
    else:
        print("\n>>> Download the run folder, then DELETE the DevLab (a stopped one bills disk). <<<")
    report(m, args.price_per_hour, args.api_price)


def report(m: dict, price: float, api_price: float | None) -> None:
    lat = m["latency_s"]
    cost = calculate_cost(m["startup_s"], m["load_s"], lat, price,
                          counts=(1, 10, 1000), api_price=api_price)
    t_gen = statistics.median(lat)
    print(f"""
Run: {m['config']['model']} on {m['env'].get('gpu')}, mode {m['mode']}, {len(lat)} assets
  startup            {m['startup_s']:9.1f} s   (paid once per run)
  model load         {m['load_s']:9.1f} s   (paid once per run)
  first asset        {lat[0]:9.2f} s   (warm-up; the median keeps it out)
  median per asset   {t_gen:9.2f} s
  price              ${price:.4f} per hour ({m.get('billing', '?')})

  fixed cost per run  F = ${cost['fixed_run_usd']:.5f}
  cost per asset      c = ${cost['marginal_compute_usd']:.6f}""")
    for n, usd in cost["projected_compute_usd_per_asset"].items():
        print(f"  projected per asset at N = {n:>4}: ${usd:.6f}")
    if api_price is not None:
        b = cost["breakeven_assets"]
        print(f"  breakeven vs API at ${api_price}/asset: "
              + (f"{b} assets per run" if b else "never (0)"))
    print(f"""
Homework answers from this run:
  Q6 median generation time per asset: {t_gen:.2f} s
  Q7 projected cost per asset at N = 1000: ${cost['projected_compute_usd_per_asset']['1000']:.6f}""")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate 10 assets in one run and report the cost")
    r.add_argument("--mode", choices=["endpoint", "local"], default="endpoint")
    r.add_argument("--gpu", required=True, help="the GPU you picked, e.g. L40S (the client can't see it)")
    r.add_argument("--price-per-hour", type=float, required=True,
                   help="USD per hour your run paid: preemptible price, or regular on a DevLab")
    r.add_argument("--billing", choices=["preemptible", "regular"], default="preemptible")
    r.add_argument("--created-at", help="endpoint: when you clicked Create (ISO time); default: now")
    r.add_argument("--running-at", help="endpoint, optional: when the console showed RUNNING (ISO time)")
    r.add_argument("--startup-s", type=float, help="local: DevLab Create -> ready, seconds")
    r.add_argument("--api-price", type=float, help="optional: per-call API price per asset, for breakeven")
    r.add_argument("--ready-deadline", type=int, default=1800, help="seconds to wait for the model")
    r.add_argument("--out", help="run folder (default runs/hw1/<UTC time>)")

    c = sub.add_parser("cost", help="recompute the cost of a saved run with another price")
    c.add_argument("metrics", type=Path)
    c.add_argument("--price-per-hour", type=float, required=True)
    c.add_argument("--api-price", type=float)

    args = p.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        import json
        report(json.loads(args.metrics.read_text()), args.price_per_hour, args.api_price)


if __name__ == "__main__":
    main()
