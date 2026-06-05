# Football Object Detection with YOLOv8

Detecting the ball and the referee in real Bundesliga match footage with a custom-trained YOLOv8 model.

![Detection comparison](images/detection_comparison.png)

## Overview

Professional match footage comes with no bounding-box labels, so this project builds the full pipeline from raw video to a working detector:

1. **Frame extraction**: frames sampled from the [DFL Clips Dataset](https://www.kaggle.com/datasets/alejopaullier/dfl-clips) (3,619 short Bundesliga clips) with OpenCV at ~1 frame per second.
2. **Annotation**: 360 frames labelled by hand with LabelImg (classes: `ball`, `referee`), saved in YOLO format, split 80/10/10 into train/validation/test.
3. **Training**: two YOLOv8 configurations compared on the same data: default settings (`train_automatic`) vs manually tuned hyperparameters (`train_manual`, 30 epochs, image size 736 to help with the small ball).
4. **Evaluation**: mAP@0.5 and mAP@0.5:0.95 on the held-out test set, plus frame-by-frame inference on full clips (~18-30 ms per frame).

## Results (test set: 36 images, 72 instances)

| Model | Class | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| Default settings | All | 0.79 | 0.41 |
| | Referee | 0.97 | 0.60 |
| | Ball | 0.61 | 0.23 |
| Tuned hyperparameters | All | 0.72 | 0.37 |
| | Referee | 0.97 | 0.56 |
| | Ball | 0.48 | 0.18 |

Two honest takeaways: the **ball is the hard class** (small, fast, often occluded), and the **default model beat the tuned one** on the test set despite weaker validation numbers, a clear sign of overfitting on a 360-image dataset.

The off-the-shelf pretrained YOLOv8 only sees generic "person" boxes, which is what motivated custom training:

![Pretrained baseline](images/baseline_pretrained.png)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook football_object_detection_yolov8.ipynb
```

The dataset is not committed (size); download the DFL Clips Dataset from Kaggle and point the notebook's data path at it.

## Next steps

More labelled frames and augmentation (scale, motion blur) to raise ball recall; player detection and cross-frame tracking toward full match analysis.

*Course project for Advanced Deep Learning Methods, MSc in Machine Learning and Cybersecurity (UPC). Full write-up in `docs/report.pdf`.*
