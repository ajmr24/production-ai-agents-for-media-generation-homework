# Homework 2: Media Agent

Notebooks with outputs from the runs, plus the helper modules they import.

- `03-gpu-tools.ipynb`: 2.3. The agent starts and stops a Sana Endpoint (Q1), then makes keyframe options in a Job (Q2, Q3), using Leo's bicycle idea.
- `04-judge-loop.ipynb`: 2.4. The image judge and the review-and-retry loop. The HW2 cells at the end answer Q4–Q6.

| Q | Answer |
|---|---|
| 1. Tool calls with an Endpoint | 3 |
| 2. Images from the Jobs | 4 |
| 3. Cost per image (Job) | $0.03 (210 s × $2.07/h ÷ 4) |
| 4. PASS with the shorter brief | 2 |
| 5. Verdicts matching the reference | 15 of 15 |
| 6. Reviews with one batch | 2 (no clip) |

To rerun: put a `.env` with `NEBIUS_API_KEY` and `BUCKET` next to the notebooks, and the course's `judge-fixtures/` folder for 2.4.
