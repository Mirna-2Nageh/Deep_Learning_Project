# Medical Image Classification

### Deep Learning Architecture Benchmarking & Resource-Efficient Inference

An applied computer vision research project investigating the trade-offs between classification performance, model complexity, computational efficiency, and generalization through chest X-ray image classification.

The repository combines comparative CNN experiments, historical evaluation artifacts, resource-constrained training strategies, and a standalone PyTorch inference module.

> Research and educational use only. This project is not clinically validated and must not be used for medical diagnosis.

## Engineering Objectives

- Compare lightweight CNNs and established deep learning architectures.
- Investigate training from scratch and transfer learning.
- Evaluate model complexity and computational trade-offs.
- Explore memory-efficient training techniques.
- Analyze classification performance beyond accuracy.
- Separate inference execution from experimental training notebooks.

## System Architecture

```mermaid
flowchart TD
    A[Chest X-ray Dataset] --> B[Image Preprocessing]
    B --> C[Training and Validation]
    C --> D[CNN Architecture Benchmarking]
    D --> E[Model Checkpoints]
    D --> F[Evaluation Metrics]
    F --> G[Comparative Performance Analysis]
    E --> H[Standalone Inference Module]
    H --> I[Research Classification Output]
```

## Experimental Methodology

The original research investigates multiple CNN architectures under different experimental configurations.

Training strategies explored include:

- Transfer learning.
- Training from scratch.
- Mixed precision training.
- Gradient accumulation.
- Early stopping.
- Model checkpointing.
- Sequential architecture evaluation.
- Resource-constrained training.

Evaluation includes accuracy, precision, recall, specificity, F1-score, balanced accuracy, ROC-AUC, PR-AUC, and confusion matrices.

## Experiment A: Resource-Constrained Architecture Benchmark

Historical evaluation results on a recorded test set of 624 images.

| Architecture | Parameters | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| LightVGG | 1.48M | 76.60% | 0.8413 | 0.9067 |
| ResNet-18 | 11.18M | 73.88% | 0.8268 | 0.9098 |
| SimpleInception | 93.5K | 75.00% | 0.8293 | 0.9039 |
| MobileNet-V2 | 2.23M | 75.96% | 0.8384 | 0.8911 |

These are historical experimental results, not newly reproduced accuracy measurements.

The recorded results indicate limited specificity despite relatively strong recall. This highlights the importance of class-specific evaluation, class imbalance analysis, and generalization assessment.

## Experiment B: Transfer Learning and Architecture Comparison

A separate historical notebook experiment reports evaluation on 587 images.

| Architecture | Recorded Test Accuracy |
|---|---:|
| MobileNet-V3 | 96.42% |
| ResNet-50 | 95.74% |
| VGG-19 | 94.38% |
| Inception-V1 | 89.61% |

These results have not been independently reproduced during the repository refactoring.

The two experiments use different experimental configurations and recorded test sets. Their accuracy values should not be interpreted as a controlled head-to-head comparison.

## Standalone Inference

The inference module supports four architectures:

- LightVGG
- SimpleInception
- ResNet-18
- MobileNet-V2

Model definitions are separated from the training notebooks.

The inference implementation includes:

- Explicit architecture selection.
- Strict checkpoint compatibility validation.
- CPU execution without downloading pretrained weights.
- RGB image conversion and normalization.
- Output shape and numerical validation.
- Structured JSON classification output.

```mermaid
flowchart LR
    A[Input Image] --> B[RGB Conversion]
    B --> C[Resize and Normalize]
    C --> D[PyTorch CNN]
    E[Local Checkpoint] --> D
    D --> F[Logits]
    F --> G[Softmax Scores]
    G --> H[JSON Output]
```

## Verified CPU Forward-Pass Benchmark

All four supported architectures successfully loaded their original local checkpoints and completed CPU inference.

| Architecture | Parameters | Median Forward Pass |
|---|---:|---:|
| SimpleInception | 93,506 | 3.078 ms |
| LightVGG | 1,480,594 | 5.067 ms |
| MobileNet-V2 | 2,226,434 | 8.245 ms |
| ResNet-18 | 11,177,538 | 8.758 ms |

Benchmark configuration:

- CPU: Intel Core i7-6820HQ.
- PyTorch CPU execution.
- Four CPU threads.
- Batch size: 1.
- Input: synthetic RGB tensor, 128 x 128.
- Three warm-up iterations.
- Twenty timed forward passes per architecture.
- Median execution time.

These measurements represent model forward-pass latency, not end-to-end application latency or clinical performance.

## Technology Stack

| Layer | Technologies |
|---|---|
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | CNNs, image preprocessing |
| Model Development | Custom CNNs, transfer learning |
| Research | Jupyter Notebook |
| Evaluation | Classification metrics and comparative analysis |
| Inference | Python CLI, JSON |
| Testing | Python unittest |

## Repository Structure

```text
.
├── DL.ipynb
├── Deep_Learning.ipynb
├── src/
│   ├── __init__.py
│   ├── models.py
│   └── inference.py
├── tests/
│   └── test_models.py
├── results/
│   ├── metrics/
│   ├── plots/
│   ├── model_comparison_summary.csv
│   ├── model_comparison.json
│   └── training_summary.json
├── requirements.txt
├── requirements-inference.txt
└── README.md
```

## Getting Started

### Inference Environment

Python 3.10 is recommended.

```bash
git clone https://github.com/Mirna-2Nageh/Deep_Learning_Project.git
cd Deep_Learning_Project

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements-inference.txt
```

For CPU-only installations, use the appropriate official PyTorch CPU package distribution.

### Run Tests

```bash
python -m unittest discover -s tests -v
```

The tests validate model output shapes, numerical stability, preprocessing, the prediction contract, and unsupported architecture handling.

### Run Inference

Compatible trained checkpoints must be supplied separately.

```bash
python -m src.inference \
    --model SimpleInception \
    --checkpoint /path/to/SimpleInception_best.pth \
    --image /path/to/research_image.png
```

The original trained weights are not distributed with this repository.

The CLI currently uses a 128 x 128 RGB input with ImageNet normalization. The exact preprocessing configuration must be matched to the training experiment before reproducing classification accuracy.

### Research Notebooks

The original notebooks preserve the experimental implementation and historical research workflow.

The original requirements.txt is retained as a historical environment snapshot. It may contain platform-specific dependencies and is not guaranteed to reproduce the original training environment without adjustment.

## Evaluation Artifacts

- [Model comparison summary](results/model_comparison_summary.csv)
- [Detailed model comparison](results/model_comparison.json)
- [Training summary](results/training_summary.json)
- [Confusion matrices](results/plots/all_confusion_matrices.png)
- [ROC comparison](results/plots/roc_comparison.png)
- [Comprehensive comparison](results/plots/comprehensive_comparison.png)

## Limitations

- Historical classification metrics have not been independently reproduced.
- Synthetic inference tests do not establish classification accuracy.
- Different experiments use different recorded test configurations.
- Patient-level separation and external validation have not been independently verified.
- Softmax outputs are uncalibrated model scores, not diagnostic probabilities.
- The standalone inference module supports only four architectures.
- Dataset images and trained checkpoints are not required for the unit tests.
- Clinical safety, robustness, and deployment readiness have not been established.

## License

See [LICENSE](LICENSE) for the repository license.

Third-party datasets, medical images, and pretrained model artifacts may be subject to separate usage and redistribution terms.
