# 🎥 Video ML Explorer

A Streamlit app for exploring video content frame-by-frame using classic
computer-vision techniques.

Upload a video and choose an analysis mode:

- **Face detection** — Haar-cascade face detection, annotated per sampled frame.
- **Edge detection** — Canny edge maps and edge-density scoring.
- **Motion / scene change** — frame-to-frame pixel-difference score to spot
  motion spikes and scene cuts.

The app samples a configurable number of frames across the video's duration,
runs the selected analysis on each, and shows the results as an annotated
frame gallery plus a chart of the metric over time. Results can be exported
as a CSV.

### How to run it on your own machine

1. Install the requirements

   ```
   $ pip install -r requirements.txt
   ```

2. Run the app

   ```
   $ streamlit run streamlit_app.py
   ```
