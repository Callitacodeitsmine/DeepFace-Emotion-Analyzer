from pathlib import Path
from typing import Any
import cv2
import matplotlib.pyplot as plt
from deepface import DeepFace


def analyze_emotion(
    image_path: str,
    show_plot: bool = True,
    enforce_detection: bool = True,
) -> Any:
    """Load an image, optionally display it in RGB, and run DeepFace emotion analysis."""
    source_file = Path(image_path)
    if not source_file.exists():
        raise FileNotFoundError(
            f"Image file '{source_file}' was not found. "
            "Update 'IMAGE_PATH' with the name or path of your image file (e.g., 'face.jpg')."
        )

    img_bgr = cv2.imread(str(source_file))
    if img_bgr is None:
        raise ValueError(
            f"Unable to read image '{source_file}'. "
            "Provide a valid image file such as .jpg, .jpeg, or .png."
        )

    # OpenCV loads images as BGR, whereas Matplotlib expects RGB.
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if show_plot:
        plt.imshow(img_rgb)
        plt.axis("off")
        plt.title(source_file.name)
        plt.show()

    return DeepFace.analyze(
        img_path=img_rgb,
        actions=["emotion"],
        enforce_detection=enforce_detection,
    )


if __name__ == "__main__":
    # Replace "your_image.jpg" with the actual file name or path of your target image.
    IMAGE_PATH = "your_image.jpg"

    analysis_result = analyze_emotion(
        image_path=IMAGE_PATH,
        show_plot=True,
        enforce_detection=True,
    )
    print(analysis_result)
