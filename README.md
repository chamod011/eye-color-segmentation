# 👁️ Iris Color Segmentation

> A complete end-to-end Python system for detecting and segmenting iris colors from eye images using advanced computer vision techniques.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8.1-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## ✨ Features

- 👁️ **Face & Eye Detection** - Multi-scale detection using Haar Cascades
- 🎯 **Iris Localization** - Accurate iris circle detection via Hough Transform
- 🌈 **Color Segmentation** - HSV-based iris color classification (brown, blue, green, hazel, gray)
- 📊 **Confidence Scoring** - Get probability scores for each color category
- 📹 **Real-time Processing** - Live camera stream iris detection
- 📈 **Batch Processing** - Process multiple images or video files
- 🎨 **Rich Visualization** - Color masks, overlays, and detection visualization
- 📓 **Jupyter Notebook** - Interactive examples with live plots

## Project Structure

```
eye-color-segmentation/
├── src/
│   ├── config.py              # Configuration and color ranges
│   ├── eye_detector.py        # Face and eye detection
│   ├── iris_segmentation.py   # Iris color segmentation
│   └── utils.py               # Utility functions
├── data/
│   └── input/                 # Place input images here
├── output/                    # Segmentation results
├── models/                    # Pre-trained models (if any)
├── main.py                    # Main pipeline
├── camera_demo.py             # Real-time camera demo
├── examples.py                # Example usage
└── requirements.txt           # Dependencies
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/eye-color-segmentation.git
cd eye-color-segmentation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Process Static Image

```python
from main import IrisColorSegmentationPipeline

pipeline = IrisColorSegmentationPipeline(output_dir='./output/')
results = pipeline.process_image('./data/input/eye_image.jpg', visualize=True, save_results=True)
```

### Option 2: Real-time Camera Demo

```bash
python camera_demo.py
```

Press 'q' to exit.

### Option 3: Run Examples

```bash
python examples.py
```

## Configuration

Edit `src/config.py` to adjust:

- **Iris Color Ranges**: HSV color thresholds for different iris colors
- **Image Processing Parameters**: Blur kernel sizes, edge detection thresholds
- **Detection Parameters**: Cascade classifier parameters

### Iris Color Ranges (HSV)

```python
'brown': {
    'lower': (0, 25),              # Hue range
    'saturation': (30, 255),
    'value': (40, 255)
}
```

HSV Ranges Reference:
- **Hue**: 0-180 (0=Red, 60=Green, 120=Blue)
- **Saturation**: 0-255 (color intensity)
- **Value**: 0-255 (brightness)

## Modules

### `eye_detector.py`
- `EyeDetector` class: Face/eye detection and iris localization
- Methods: `detect_faces()`, `detect_eyes()`, `detect_iris_circle()`

### `iris_segmentation.py`
- `IrisSegmentation` class: Color-based iris segmentation
- Methods: `segment_iris()`, `classify_iris_color()`, `extract_iris_region()`

### `utils.py`
- Helper functions for image I/O, resizing, visualization
- Functions: `load_image()`, `save_image()`, `display_image()`, etc.

## Output

Results are saved in the `output/` directory:
- `*_eye.jpg`: Extracted eye region
- `*_iris.jpg`: Extracted iris region
- `*_detected.jpg`: Iris circle visualization
- `*_mask_[color].jpg`: Color-specific masks

## Performance Tips

- Adjust `process_interval` in `camera_demo.py` for faster/slower processing
- Increase image size for better detection accuracy
- Modify color ranges for different lighting conditions
- Use morphological operations to refine masks

## Future Enhancements

- [ ] Deep learning-based iris segmentation (CNN)
- [ ] Eye gaze estimation
- [ ] Iris biometrics matching
- [ ] Texture analysis for iris
- [ ] Multi-person tracking

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## References

- OpenCV Documentation: https://docs.opencv.org/
- Iris Segmentation Techniques: Research papers on iris biometrics
- HSV Color Space: https://en.wikipedia.org/wiki/HSL_and_HSV
