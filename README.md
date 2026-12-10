## Reproducibility Instructions

For installation, implementation verification and experimental
execution, see the [Reproducibility Guide](reproducibility/README.md).


# Noise-Aware Auxiliary Hamiltonian Selection in Fixed-Parameter-Count QAOA for MaxCut

**Author:** Mohamad Darian  
**Institution:** Lebanese American University (LAU)  
**Course:** CSC689 – Research Methods

## Overview

This repository contains the source code, experimental configurations, verified experimental results and figure-generation script associated with this study.

The study investigates the effect of classical optimizer choice, circuit depth and noise on the performance of QAOA variants for MaxCut and proposes a noise-aware auxiliary-selection mechanism within FPC-QAOA.

## Experimental Campaigns

| Campaign | Description | Algorithm Outcomes |
|---|---|---:|
| C1 | Initial benchmark comparison | 84 |
| C2 | Classical optimizer comparison | 96 |
| C3 | Circuit depth investigation | 312 |
| C4 | Low-depth algorithm comparison | 208 |
| C5 | Matched auxiliary controls | 320 |
| C6 | Auxiliary selection and computational overhead | 352 |
| Total | | 1,372 |

## Repository Structure

- Python files: algorithm implementations, experimental runners, supporting modules and developmental experiments.
- `results/`: frozen experimental protocols, graph configurations and benchmark manifest.
- `verified_results/`: experimental records, statistical analysis, figures and verification report.
- `generate_figures.py`: experimental verification and figure-generation script.
- `requirements.txt`: Python dependencies.

## Installation

Python 3.12 was used in the experimental environment.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Reproducibility

The figure-generation script uses the original experimental archive:

```bash
python generate_figures.py fpc_triangle_alignment_pilot.zip --out verified_results
```

The available experimental outcomes cover 343 paired experimental conditions. A total of 5,680 raw validation distributions were verified across C2–C6. All 84 final outcomes of C1 were available, but 415 of its 420 raw validation files were absent from the audited archive.

The repository retains developmental scripts to preserve potential dependencies and document the experimental development process. Not all scripts are required to reproduce the final campaigns.