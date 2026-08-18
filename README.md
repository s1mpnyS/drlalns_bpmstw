# DRL-ALNS for BPM Scheduling

This repository solves the batch-processing-machine scheduling problem
`Pm | batch, incompatible, si, time window | Cmax`. It combines a greedy
initializer and adaptive large neighbourhood search (ALNS) with PPO-guided
destroy/repair operator selection.

The repository contains source code and trained checkpoints only. Benchmark
datasets and experiment CSV files are not included.

## Repository structure

```text
agent/                    PPO policy, trainer, and operator selector
alns/                     Greedy, ALNS, destroy/repair, and SA components
data/                     Instance model, synthetic generator, and Excel loader
env/                      DRL-ALNS environment, state, and reward logic
utils/                    Runtime, logging, and plotting helpers
results/
  train_lot15/checkpoint-best.pt
  train_lot20/checkpoint-best.pt
  train_lot100/checkpoint-best.pt

BPM_Trainer.py            PPO training entrypoint
BPM_Tester.py             Greedy, ALNS-RW, and DRL-ALNS evaluation
BPM_Generate_Test_Data.py Generate reproducible Excel test instances
BPM_Gurobi_MIP.py         Nguyen-Sheen formulation using Gurobi
BPM_MIP.py                Exact formulation using IBM CPLEX
requirements.txt
LICENSE
```

## Installation

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The PyTorch package selected by `pip` may not match every CUDA installation.
For GPU training, install the PyTorch build compatible with your CUDA driver,
then verify it with:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

`gurobipy` and `docplex` are included because the two exact-solver entrypoints
import them. Running those solvers also requires a valid Gurobi license or an
IBM CPLEX installation/license. They are not needed for PPO, Greedy, or ALNS-RW.

## Train

Training can generate instances internally, so no dataset download is needed.

```powershell
python BPM_Trainer.py --data-source generated --profile lot15 --total-timesteps 198400 --num-steps 128 --max-iterations 200 --device auto --save-path results/train_lot15/checkpoint-best.pt
```

Available generated profiles are `mixed`, `lot15`, `lot20`, `lot30`, `lot100`,
and `large150`. Use `--device cpu`, `--device cuda`, or `--device auto`.

Training writes the best policy to `--save-path`, the final policy to
`checkpoint-last.pt`, and its configuration, metrics, validation results, and
plots beside the checkpoint.

## Evaluate

Run Greedy and ALNS-RW on generated instances:

```powershell
python BPM_Tester.py --data-source generated --profile lot15 --instances 20 --iterations 200 --seed 1 --device auto --output-path test_results/lot15_baselines.csv
```

Evaluate one of the included PPO checkpoints on generated instances:

```powershell
python BPM_Tester.py --data-source generated --profile lot15 --instances 20 --iterations 200 --seed 1 --policy-path results/train_lot15/checkpoint-best.pt --device auto --output-path test_results/lot15_drl_alns.csv
```

Other included policies are:

```text
results/train_lot20/checkpoint-best.pt
results/train_lot100/checkpoint-best.pt
```

PPO evaluation uses deterministic `argmax` actions by default. Add
`--stochastic-policy` to sample actions instead.

## Generate test data

Create reproducible Excel instances locally when file-based evaluation is
needed:

```powershell
python BPM_Generate_Test_Data.py --lots 100 200 300 --config 10:5 --config 10:20 --config 50:5 --config 50:20 --instances-per-config 10 --seed 2026081100 --output-dir dataset/generated_scalability
```

Then evaluate one or more generated folders:

```powershell
python BPM_Tester.py --data-source dataset --dataset-dir "dataset/generated_scalability/100 lot_10 machine_5 recipe" --instances 10 --iterations 200 --policy-path results/train_lot100/checkpoint-best.pt --device auto --output-path test_results/lot100_m10_e5.csv
```

The dataset and output folders are created locally and are not distributed with
the repository.

## Exact solvers

Gurobi formulation:

```powershell
python BPM_Gurobi_MIP.py "dataset/generated_scalability/100 lot_10 machine_5 recipe" --machines 10 --time-limit 3600 --mip-gap 0 --threads 8 --output-path test_results/gurobi.csv
```

IBM CPLEX formulation:

```powershell
python BPM_MIP.py "dataset/generated_scalability/100 lot_10 machine_5 recipe" --machines 10 --time-limit 3600 --mip-gap 0 --threads 8 --output-path test_results/cplex.csv
```

Use `python <entrypoint>.py --help` for the complete option list.

## License

Released under the MIT License. See [LICENSE](LICENSE).
