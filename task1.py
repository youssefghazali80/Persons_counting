"""Generate foreground masks for the first three frames."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from background_model import MOG, create_model

DEFAULT_INPUT = Path(__file__).resolve().parent / "imgs"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"


def load_frame(directory, index):
    path = Path(directory) / f"{index:04d}.jpg"
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read frame: {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-show", action="store_true", help="Do not open OpenCV windows.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    first_image = load_frame(args.input_dir, 1)
    model = create_model(first_image, learning_rate=0.01)
    for index in range(1, 4):
        image = load_frame(args.input_dir, index)
        if image.shape != first_image.shape:
            raise ValueError("All frames must have the same dimensions and channel count.")
        mask = model.updateParam(image, np.ones(image.shape[:2]))
        path = args.output_dir / f"label{index:04d}.jpg"
        if not cv2.imwrite(str(path), mask):
            raise OSError(f"Could not write foreground mask: {path}")
        if not args.no_show:
            cv2.imshow("Foreground Mask", mask)
            cv2.waitKey(0)
    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
