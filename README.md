# Fruit-Ninja-RL

## Project files

The following files are found in src/ :

- `diagnose.py` — Evaluates greedy, PPO, and SAC policies on fixed seeds and reports aiming, swiping, reward, and episode-ending behavior.
- `fruit_ninja_env.py` — Defines the original Gymnasium Fruit Ninja simulator with discrete and continuous action modes.
- `fruit_ninja_env_edited.py` — Provides the shared V3-style simulator with expanded observations and discrete, continuous, and target-relative action support.
- `record_gif.py` — Runs a greedy or saved PPO/SAC policy and saves an animated GIF of the episode.
- `train_ppo.py` — Trains a PPO agent in the discrete action environment and logs evaluation results to TensorBoard and CSV.
- `train_ppo_target.py` — Trains PPO using the target-relative action space and supports checkpoints, resuming, and VecNormalize state saving.
- `train_sac.py` — Trains a SAC agent in the continuous absolute-action environment with replay buffers and checkpoint support.
- `train_sac_target.py` — Trains SAC using target-relative actions and manages replay buffers and checkpoint pruning.

For submission:

- `project.zip` — The zip file of this repository, which has all the necessary files needed to run the project notebook.
- `project.ipynb` — Python notebook of our experiment and evaluations.
- `project.html` — HTML output of the project notebook.
- `FinalReport.pdf` — Final Report on this experiment, as submitted to Gradescope.
- `README.md` — Markdown file describing our repository.
- `miss3_1M_*.zip` — Pretrained models needed for the Python notebook.
- `miss3_results.csv` — Final results from our 1M training on all four models.
- `IndividualContribution_60204216.pdf` — PDFs describing Ria's contribution
- `IndividualContribution_94801187.pdf` — PDFs describing Sritha's contribution
- `IndividualContribution_68203464.pdf` — PDFs describing Veronic's contribution

## Target-relative experiments

- `target-relative/diagnose.py` — Diagnoses policies using the target-relative environment and reports aiming and execution metrics.
- `target-relative/fruit_ninja_env_target.py` — Contains the target-relative simulator and target, continuous, and discrete action implementations.
- `target-relative/fruit_ninja_env_v3.py` — Adds V3 observations and V2-derived simulator extensions for opt-in experiments.
- `target-relative/phase2_v3.py` — Runs V3 evaluations or PPO/SAC training experiments without overwriting existing run records.
- `target-relative/record.py` — Records target-relative or compatible saved-policy episodes as GIFs with automatic action-mode detection.
- `target-relative/train_ppo_target.py` — Trains PPO in a target-relative environment in the archived target-relative experiment setup.
- `target-relative/train_sac_target.py` — Trains SAC in a target-relative environment with replay-buffer pruning support.

## Generated artifacts

- `models/` — Contains saved Stable-Baselines3 policies and replay/checkpoint artifacts.
- `models/sac_1M.zip` — Saved SAC model produced by the 1-million-step training run.
- `models/sac_empty05_smoke.zip` — Saved SAC smoke-test model using an empty-swipe penalty of `-0.05`.
- `models/checkpoints/` — Stores periodic model and replay-buffer checkpoints during training.
- `runs/` — Contains TensorBoard event logs for completed training runs.
