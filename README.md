# ProtoCP

Core implementation of Temporal Graph Prototype-conditioned Conformal Prediction for fraud detection.

## Contents

`protocp_core` contains the core method components:

- prototype-conditioned temporal subgraph extraction
- relative nonconformity scoring
- temporal diffusion calibration scores
- prediction-set evaluation

## Requirements

- Python
- PyTorch
- torch-scatter

## Usage

```python
from protocp_core import ConformalPrediction
from protocp_core import EdgeSubgraph
from protocp_core import evaluate_prediction_sets
```
