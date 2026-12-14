# Background Subtraction and People Counting

**Course:** MA-INF 2201 / MA-MOROB-M04 Computer Vision, University of Bonn (WS 2025/26).

An educational computer-vision implementation that separates moving foreground objects from a learned background and estimates the number of people in a 15-frame image sequence. The background model is based on the adaptive Gaussian mixture approach of C. Stauffer and W. E. L. Grimson, *Adaptive Background Mixture Models for Real-Time Tracking*, CVPR 1999.

## Pipeline

~~~mermaid
flowchart TD
    A["Image frames"] --> B["Per-pixel Gaussian mixture"]
    B --> C["Foreground mask"]
    C --> D["Median filtering"]
    D --> E["Contours and centroids"]
    E --> F["Kalman prediction and matching"]
    F --> G["Track count"]
~~~

### Task 1 — Background subtraction

Three isotropic Gaussian components per pixel are updated with a learning rate of 0.01 and background weight threshold of 0.5. The model consumes three-channel images (OpenCV BGR order) and produces a single-channel mask: 0 for background and 255 for foreground. The first three frames are saved as foreground-mask images.

### Task 2 — Counting

The first five frames use a faster learning rate (0.5), followed by 0.05. Median filtering removes some mask noise. Contours with area greater than 400 pixels are converted to centroids and associated with Kalman-filter tracks using a distance threshold of 70 pixels. Unmatched detections create new tracks.

The final output is an estimated count of tracks created, not a verified count of unique individuals. The tracker does not currently expire stale tracks or prevent all ID switches and duplicate counts.

## Structure

| Path | Description |
| --- | --- |
| [background_model.py](background_model.py) | Reusable NumPy Gaussian mixture model and initialization. |
| [task1.py](task1.py) | Foreground mask generation for frames 1–3. |
| [task2.py](task2.py) | Foreground detection, Kalman tracking and count for frames 1–15. |
| [imgs/](imgs/) | Original 15 input image frames. |
| [report.pdf](report.pdf) | Original exercise report. |
| [tests/](tests/) | Small numerical tests for mask generation and model invariants. |

## Run

~~~bash
git clone https://github.com/youssefghazali80/Persons_counting.git
cd Persons_counting
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell (instead of source):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python task1.py --no-show
python task2.py --no-show
~~~

By default the scripts use the bundled images relative to their own location. Task 1 writes masks to `results/`. Use `--input-dir` to specify another directory with consecutively numbered JPEGs (`0001.jpg` through `0015.jpg`), and `--output-dir` for alternative Task 1 output. Omit `--no-show` to view OpenCV windows, pressing a key to advance.

For a headless-only machine, use `opencv-python-headless` instead of `opencv-python` and always pass `--no-show`.

Run the background-model checks with `python -m unittest discover -s tests -v`.

## Limitations

This is a fixed-sequence foreground-tracking exercise, not a production people detector. Moving shadows, occlusion, stationary people, merged contours and track association errors can affect the count. The reported count should be evaluated against labeled ground truth before making accuracy claims.
