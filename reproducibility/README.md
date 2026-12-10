# Reproducibility Guide


## 1. Environment Setup

Clone the repository:

```bash
git clone https://github.com/Mohamad-Deryan/FPC-QAOA-MaxCut.git
cd FPC-QAOA-MaxCut
```

Python 3.12 was used throughout the experimental study.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

All commands below should be executed from the main repository directory.

## 2. Quick Implementation Verification

```bash
python csc689_fpc_reproduction_check.py --quick
```

Expected results from the tested experimental environment:

| Algorithm | Approximation ratio | Parameters |
|---|---:|---:|
| Standard QAOA | 0.928740 | 6 |
| Original FPC-QAOA | 0.889715 | 3 |

This experiment uses a 6-vertex development graph, depth 3, ideal simulation and a maximum of 60 objective evaluations per algorithm.

The results are saved in `results/csc689_ideal_reproduction_dev_v1/summary.csv`.

This is an implementation correctness check and does not reproduce the noisy experimental results reported in the paper.

## 3. Campaign 6 Self-Test

```bash
python csc689_campaign6_runner_v1.py --self-test
```

This checks the experimental allocation, algorithm arms, computational budgets and checkpoint mechanisms without performing quantum simulations.

## 4. Experimental Plan Verification

The following commands inspect the frozen experimental configurations without executing the experiments.

```bash
python csc689_campaign2_queue_v1.py --all --dry-run
python csc689_campaign3_runner_v1.py --queue --size 8 --dry-run
python csc689_campaign3_runner_v1.py --queue --size 10 --dry-run
python csc689_campaign4_runner_v1.py --queue --dry-run
python csc689_campaign5_runner_v1.py --queue --dry-run
python csc689_campaign6_runner_v1.py --queue --dry-run
```

Expected experimental allocations:

| Campaign | Paired conditions | Algorithm outcomes |
|---|---:|---:|
| C1 | 21 | 84 |
| C2 | 24 | 96 |
| C3 | 78 | 312 |
| C4 | 52 | 208 |
| C5 | 80 | 320 |
| C6 | 88 | 352 |
| Total | 343 | 1372 |

## 5. Executing Individual Experiments

Example from Campaign 2:

```bash
python csc689_campaign2_runner_v1.py --run --graph-id c2_n8_seed50519 --optimizer COBYLA --environment ideal --restart 0
```

Example from Campaign 6:

```bash
python csc689_campaign6_runner_v1.py --run --graph-id c6_n10_seed97000 --depth 1 --environment device_noisy --optimizer COBYLA --restart 0
```

Each experimental condition compares four algorithm variants.

## 6. Full Experimental Execution

### Campaign 1

Campaign 1 uses 7 held-out graph instances with 3 restarts per graph and 4 algorithm variants, resulting in 84 algorithm outcomes.

To execute a development-only smoke test:

```powershell
python csc689_checkpointed_benchmark_v1.py --graph-id n8_seed0 --restart 0
```

To execute all held-out experimental conditions using PowerShell:

```powershell
$m = Get-Content results/csc689_benchmark_manifest_v1.json -Raw | ConvertFrom-Json

foreach ($graph in $m.held_out_graphs) {
    foreach ($restart in 0..2) {
        python csc689_checkpointed_benchmark_v1.py --graph-id $graph.id --restart $restart --full
        if ($LASTEXITCODE -ne 0) {
            throw "Campaign 1 execution failed"
        }
    }
}
```

The results are saved in `results/csc689_heldout_checkpoints_v1/`.

The original study also used a recovery implementation following an MPS validation failure. The recovery script is included in the repository.

These execution commands are based on the original runner's interface but have not been independently rerun during repository verification.

### Campaigns 2–6

Campaigns 2–6 use the following queue commands:

```bash
python csc689_campaign2_queue_v1.py --all
python csc689_campaign3_runner_v1.py --queue --size 8
python csc689_campaign3_runner_v1.py --queue --size 10
python csc689_campaign4_runner_v1.py --queue
python csc689_campaign5_runner_v1.py --queue
python csc689_campaign6_runner_v1.py --queue
```

The runners support checkpoint-based execution. Previously completed conditions may be skipped.

The original C5 final records are included because they are required by the frozen C6 protocol. For a fresh C5 rerun, use a separate repository copy and move the existing C5 `new_heldout` directory outside the working repository before execution. Preserve the original records for subsequent C6 verification.

Do not modify the frozen protocols, regenerate timing records or change the original selection mechanism.

Full experimental execution is computationally expensive and requires over 100 hours of recorded training time in the original experimental environment.

## 7. Experimental Results

The `verified_results/` directory contains:

- All 1372 final algorithm outcomes.
- Campaign-level statistical results.
- Approximation ratio summaries.
- Confidence intervals and p-values.
- Experimental figures.
- Data verification report.

The original experimental archive is required to independently reconstruct the sampled outcomes and regenerate the figures using `generate_figures.py`. It is not included in the public repository.

## 8. Verification Scope

The quick implementation check, C6 self-test and experimental queue dry runs for C2–C6 were successfully tested using the original Python environment.

A complete independent rerun of all six campaigns from a fresh installation has not been performed. Execution times may differ across hardware and software environments.


## 9. Verified Reproduction of a Campaign 6 Experimental Condition

An experimental condition from Campaign 6 was independently rerun from a fresh clone of this GitHub repository using the original Python environment.

```bash
python csc689_campaign6_runner_v1.py --run --graph-id c6_n10_seed97000 --depth 1 --environment device_noisy --optimizer COBYLA --restart 0
```

| Algorithm | Original ratio | Reproduced ratio |
|---|---:|---:|
| V1 | 0.747263 | 0.747263 |
| Screened No Auxiliary | 0.747263 | 0.747263 |
| Practical No Auxiliary (72) | 0.747263 | 0.747263 |
| Practical No Auxiliary (81) | 0.747263 | 0.747263 |

All 14 compared fields matched exactly across the 4 algorithm outcomes, including approximation ratios, measurement uncertainty, optimal-solution probabilities, auxiliary selection, circuit resources, parameter counts, evaluation counts and shot counts.

Execution times were excluded from the comparison since they may vary between runs.

This verifies the reproducibility of the selected device-noisy experimental condition, but does not constitute a complete rerun of all six experimental campaigns.