# scripts — pipeline, analyses and figures of `wann_snn`

Python and shell scripts around the binaries of [`../apps`](../apps/README.md). They are meant to be run from
anywhere (`python wann_snn/scripts/<script>.py …`): each one creates and enters its **workspace** `runs/wann_snn/`
(`wasnn_paths.py` for Python, `workspace.sh` for shell), where the relative paths used throughout
(`log/`, `screening_reduce/`, `screening_full/`, `eval_results/`, `bootstrap_results/`, `graficos/`, `build/`, `p/`) live.
`python stage_data.py` fills it with the shipped networks. Every script has `--help`; those that simulate say so and
offer `--dry-run`. Dependencies: `requirements.txt` (and `requirements-optional.txt`).

Modules are imported by name from this directory, so keep the scripts together.

## Hyperparameter screening and revalidation (the pipeline)

For each (task, encoder, decoder) there are three phases. Results land in `screening_reduce/<run_key>/`,
`screening_full/<run_key>/` and `log/{reduce,full_p2,full_p3}_<run_key>/`.

| Script | Does |
|---|---|
| `screening_reduce.py` | **Phase 1.** Optuna TPE trials of short trainings; after each round the bins of every hyperparameter that are significantly worse (one-sided Mann-Whitney) are removed, until nothing is eliminated. `--mode analyse` re-reads results without running |
| `screening_full.py` | **Phase 2** (TPE with the full budget in the reduced space) and **Phase 3** (the top K configurations with N seeds each). After phase 3 it runs the revalidation and bootstrap steps (`--no-post-eval` to skip) |
| `run_all.sh`, `run_optuna_discrete.sh`, `run_optuna_acrobot_w8.sh`, `run_optuna_w3.sh` | launchers for whole sweeps. `…_discrete` produced the `*_discrete` run keys of `data/`, `…_acrobot_w8` the Acrobot search with the table `{0.5…8}`, `…_w3` a search with the narrower table `{0.5…3}` (`--weight-vals`) |
| `eval_p3_weights.py` | **revalidation**: for each run key, take the rank with the best training fitness and re-evaluate each of its 11 networks with its own best weight on fresh seeds (`--seeds`, `--nreps`); writes `eval_results/<task>_best.csv` and `_best_episodes.csv` |
| `bootstrap_compare_{car,acrobot,mountain_car}_auto.py`, `bootstrap_auto_lib.py`, `bootstrap_compare_lib.py` | revalidate a run key, pick the winner (seed, weight), evaluate it and compare it with the PPO/DQN baseline by bootstrap (needs `../racing-car-ppo`, `../dqn-Acrobot-v1`, `../ppo-MountainCar-v0`; without them only the WANN CI). Output `bootstrap_results/<run_key>/` |
| `bootstrap_compare.py` | the same comparison for arbitrary reward files |
| `bootstrap_compare_car_odin_{auto,manual}.py` | the same, with the episodes coming from the ODIN chip ([`../hw/README.md`](../hw/README.md)) |

`--jobs` × `--omp` is the total thread count of a screening run. **These are the expensive, training scripts**
(`screening_reduce.py`, `screening_full.py` in a training mode, the launchers). `analyse` modes, `eval_p3_weights.py` and
the bootstrap scripts do not train.

## Single-network analyses and plots

| Script | Does |
|---|---|
| `ablation_study.py` | `check` / `run` / `analyze`: ablation of polarity (no inhibition, inverted inhibition, random-excitatory control) and neuron type (homogeneous, shuffled) on the winning network of each task, with the same episode seeds as the bootstrap (paired). Output `eval_results/ablation/` |
| `weight_agnosticism.py` | reward against the shared weight for all phase-3 networks, including weights outside the training table, to compare with the weight agnosticism of the original WANN paper (Gaier & Ha, 2019) |
| `wmax_check_all.py`, `pareto_wmax.py`, `plot_wmax_check.py`, `plot_wmax_publication.py` | study of the occupancy of `g_max` (how much conductance can be saved before noise degrades the network) and its consumption-vs-robustness Pareto front |
| `weight_sweep_eval.py` | evaluate one saved network at each of the 6 weights over N seeds (single-model version of the revalidation) |
| `replay.py`, `graph.py`, `graph_network.py`, `generate_graphs.sh`, `plot_screening.py` | trajectory animation; training curves, Pareto front and topology of a run (`graph_network.py` needs `pyvis`; `graph.py` needs Graphviz `dot`); `generate_graphs.sh` runs `graph.py` over a task; hyperparameter importances of the screening |
| `prune_dead_neurons.py` | prune hidden neurons that do nothing from an exported network |

## Memristor noise

Described in [`../apps/noise/README.md`](../apps/noise/README.md).

| Script | Does |
|---|---|
| `run_noise_compare.py` | WANN vs. surrogate-gradient networks under noise (and quantized SG), one scheduler for all tasks |
| `run_paper_noise_occupancy.sh`, `run_paper_noise_cmo_mapping.sh`, `run_paper_noise_falcone.sh`, `run_paper_noise_w3.sh`, `run_paper_noise_acrobot_w8.sh` | the sweeps of the paper (`DRY=1` prints the plan; `JOBS`, `JOBS_SGRL`). Cluster-scale |
| `run_car_noise_sweeps.py`, `summarize_car_noise.py`, `plot_car_noise*.py` | intensity / time / grid sweeps of one network, their summary and figures |
| `stats_noise_replicas.py`, `stats_noise_compare.py`, `plot_noise_replicas.py`, `plot_noise_compare.py` | statistics and plots of the 11-network protocol and of the WANN-vs-SG comparison |
| `compare_with_aihwkit.py`, `check_cmo_noise_parity.py` | check the noise models (C++ and PyTorch ports) against aihwkit; needs `--aihwkit-src <clone of IBM/aihwkit>` |
| `apply_sgrl_cmo_mapping.py` | patches `sg/sgrl/noise.py` with the occupancy option and the ReRAM-CMO mapping (idempotent: `python wann_snn/scripts/apply_sgrl_cmo_mapping.py sg`) |

## Paper figures

Each draws one figure from data produced by the steps above (and says what is missing if it is not there). The ones
with `--journal` write the journal-size vector PDF and a 600 dpi PNG. Figure text is in English; captions are not
generated.

| Figure | Script |
|---|---|
| ablation heat maps | `plot_paper_ablation_heatmaps.py` |
| quantization / ODIN loss | `plot_paper_quant_macro.py`, `plot_quant_noisefree.py`, `plot_wann_odin_loss.py`, `plot_sg_odin_loss.py`, `eval_wann_odin_reference.py` (software reference of the networks adapted to ODIN) |
| noise vs. intensity and vs. time | `plot_paper_noise_occ_macro.py`, `plot_paper_noise_occ_single.py`, `plot_paper_noise_occupancy.py`, `plot_paper_noise.py`, `plot_supp_noise_occupancy.py` |
| ANN vs. SNN WANN | `plot_paper_wann_ann_vs_snn.py` (needs the `wann_ann` workspace); the bootstrap figure is in [`../../wann_ann/scripts`](../../wann_ann/scripts/README.md) |
| supplementary: agent trajectories, SG returns | `plot_supp_agent_trajectories.py`, `plot_supp_sg_returns.py` |
| shared style | `plot_style.py`, `supp_caption.py` |
