# OmniRL-Procgen

English | [简体中文](README.zh-CN.md)

**SPPO: A Practical Recipe for Strong PPO in Procgen**

OmniRL-Procgen is a controlled comparison of PPO and SPPO on procedurally generated game environments. It is built on the distributed reinforcement learning framework provided by [OmniRL](https://github.com/MBer123/omnirl); refer to the OmniRL repository for the framework architecture, runtime, and shared interfaces.

## Method

SPPO is a PPO-based recipe for visual on-policy reinforcement learning. It combines random-shift augmentation, policy consistency regularization, and value-target normalization with a shared IMPALA-CNN backbone.

| Component | Role in SPPO |
| --- | --- |
| [PPO](https://arxiv.org/abs/1707.06347) | Provides the clipped surrogate objective and the base actor-critic update. |
| [IMPALA-CNN](https://proceedings.mlr.press/v80/espeholt18a.html) | Shares a convolutional encoder and latent projection between linear actor and critic heads. |
| [SADA](https://rlj.cs.umass.edu/2024/papers/Paper26.html)-actor | Adapts the SADA idea by averaging PPO actor losses computed from the original and random-shift observations. |
| [DrAC](https://proceedings.neurips.cc/paper_files/paper/2021/hash/2b38c2df6a49b97f706ec9148ce48d86-Abstract.html)-actor | Regularizes the augmented policy toward the original policy with KL divergence. |
| [SVEA](https://proceedings.neurips.cc/paper/2021/hash/1e0f65eb20acbfb27ee05ddc000b50ec-Abstract.html)-critic | Adapts the SVEA idea by regressing values from original and augmented observations toward the same return target. |
| ValueNorm | Normalizes return targets with running mean and variance, synchronizes statistics across learners, and denormalizes critic predictions when computing GAE. |

Let $g$ denote random-shift augmentation, $\hat{R}$ the return target normalized by ValueNorm, $V$ the normalized critic prediction, and $\mathrm{sg}$ stop-gradient. GAE is computed in raw reward units using denormalized critic predictions. The PPO clipped surrogate loss is

```math
\begin{aligned}
\mathcal{L}_{\mathrm{PPO}}^{\mathrm{clip}}(x)
&=
-\mathbb{E}_t
\left[
\min\left(
r_t(x)\hat{A}_t,\,
\mathrm{clip}\left(r_t(x),1-\epsilon,1+\epsilon\right)\hat{A}_t
\right)
\right], \\
r_t(x)
&=
\frac{\pi_\theta(a_t \mid x)}
{\pi_{\mathrm{old}}(a_t \mid s_t)},
\qquad
x \in \{s_t,g(s_t)\},
\end{aligned}
```

where $\hat{A}_t$ is the normalized advantage estimate and $\epsilon$ is the PPO clipping range. The augmentation-aware actor and critic losses are

```math
\begin{aligned}
\mathcal{L}_{\mathrm{actor}}
&=
\frac{1}{2}\mathcal{L}_{\mathrm{PPO}}^{\mathrm{clip}}(s)
+
\frac{1}{2}\mathcal{L}_{\mathrm{PPO}}^{\mathrm{clip}}(g(s)), \\
\mathcal{L}_{\mathrm{critic}}
&=
\frac{1}{2}\lVert V(s)-\hat{R}\rVert_2^2
+
\frac{1}{2}\lVert V(g(s))-\hat{R}\rVert_2^2.
\end{aligned}
```

DrAC-actor adds the policy consistency loss

```math
\mathcal{L}_{\mathrm{DrAC}}
=
D_{\mathrm{KL}}
\left(
\mathrm{sg}[\pi(\cdot \mid s)]
\;\middle\|\;
\pi(\cdot \mid g(s))
\right).
```

The complete optimization objective is

```math
\mathcal{L}_{\mathrm{SPPO}}
=
\mathcal{L}_{\mathrm{actor}}
+ c_v\mathcal{L}_{\mathrm{critic}}
- c_H\mathcal{H}(\pi)
+ c_{\mathrm{DrAC}}\mathcal{L}_{\mathrm{DrAC}},
```

The loss coefficients and network dimensions are configured in the agent YAML.

## Environments

Procgen Benchmark is a set of procedurally generated game environments for evaluating the sample efficiency and generalization ability of reinforcement learning algorithms.

The experiments use the `hard` distribution mode. Training and test level ranges are configured independently in each experiment.

| Environment | Description |
| --- | --- |
| `bigfish` | Control a small fish, eat smaller fish to grow, and avoid larger fish. |
| `bossfight` | Control a spaceship, fight the boss, dodge attacks, and find openings to deal damage. |
| `caveflyer` | Fly through a cave to reach the exit while avoiding walls, obstacles, and enemies. |
| `chaser` | A Pac-Man-like maze environment where the agent collects targets and handles chasing enemies. |
| `climber` | A platforming environment where the agent climbs upward and collects rewards. |
| `coinrun` | Reach the coin on the far right by jumping across platforms and avoiding saws, enemies, and gaps. |
| `dodgeball` | Dodge enemies and projectiles in a room, and defeat enemies to finish the level. |
| `fruitbot` | Guide a robot through wall gaps, collect fruit, and avoid non-fruit objects. |
| `heist` | Navigate a maze, collect keys, open matching locks, and obtain the gem. |
| `jumper` | Use a bunny's double jump to reach the carrot while avoiding spikes. |
| `leaper` | Cross roads and a river by dodging cars and hopping between logs. |
| `maze` | Navigate a mouse through a maze to find the cheese. |
| `miner` | Dig through the map, collect diamonds, and avoid hazards such as falling rocks. |
| `ninja` | Use charged jumps and throwing stars to clear bombs and reach the mushroom. |
| `plunder` | Fire cannonballs at enemy pirate ships, spare friendly ships, and manage the time limit. |
| `starpilot` | A side-scrolling shooter where the agent dodges enemies and bullets while destroying targets. |

For detailed game rules, environment options, and the original implementation, refer to [openai/procgen](https://github.com/openai/procgen).

## Installation

OmniRL-Procgen requires 64-bit Python 3.10 because the Procgen 0.10.7 backend does not provide wheels for Python 3.11 or newer. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux and macOS:

```bash
source .venv/bin/activate
```

From the repository root, install the experiment dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches the operating system and CUDA runtime, then verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Getting Started

An OmniRL-Procgen run uses two YAML files:

- The runner configuration defines the Procgen environment, Ray worker counts, device, seeds, checkpoints, and logging.
- The agent configuration defines PPO or SPPO and its learner, memory, policy, and network parameters.

Run the following command from the repository root so OmniRL can import the local algorithms. If the repository root is already on `PYTHONPATH`, you can also use `omnirl` in place of `python -m omnirl.run`.

```bash
python -m omnirl.run --mode train --runner-config experiments/bigfish/sppo-0/train.yaml --agent-config experiments/bigfish/sppo-0/sppo.yaml
```

`omnirl` connects to an existing Ray cluster when available. Otherwise it starts a local Ray runtime. For multi-node execution, start the head node:

```bash
ray start --head --port=6379
```

Join each worker, then run the training command from the repository root on the head node:

```bash
ray start --address=<head-ip>:6379
```

Configurations follow `experiments/<environment>/<algorithm>-<seed>`. When `runner.load_checkpoint` is `true`, restarting the same training command resumes from `checkpoint.ckpt` in `runner.ckpt_dir`.

### Outputs

Each run writes the following artifacts to `runner.ckpt_dir`:

- `checkpoint.ckpt`: complete learner and optimizer state for resuming training.
- `agent_<version>.pth`: exported policy weights.
- `log.csv`: runtime, evaluation, and learner metrics.
- `run_config.yaml`: merged runner and algorithm configuration used by the run.

## Evaluation

Set `runner.ckpt_dir` and `runner.eval_model` in the matching `test.yaml`, then run:

```bash
python -m omnirl.run --mode test --runner-config experiments/bigfish/sppo-0/test.yaml --agent-config experiments/bigfish/sppo-0/sppo.yaml
```

The OmniRL Procgen backend evaluates `env.eval_num_levels` levels from each start in `env.eval_start_levels`. The experiments report return mean, standard deviation, maximum, and minimum separately for training levels 0–99 and held-out levels 1000–1099.

To watch the agent, set `env.render_mode` to `human` and `evaluator.num_evaluators` to `1` in the test configuration.

## Experiments

The experiments compare PPO and SPPO across all 16 Procgen environments:

| Setting | Value |
| --- | --- |
| Algorithms | PPO, SPPO |
| Environments | BigFish, BossFight, CaveFlyer, Chaser, Climber, CoinRun, DodgeBall, FruitBot, Heist, Jumper, Leaper, Maze, Miner, Ninja, Plunder, StarPilot |
| Seeds | 0, 1, 2 |
| Distribution mode | `hard` |
| Training levels | 500 |
| Held-out test levels | 100 |
| Updates per run | 3,052 |
| Total runs | 96 |

Configurations are stored under `experiments/<environment>/<algorithm>-<seed>`, and checkpoints, logs, and merged run configurations are written under `results/<environment>/<algorithm>-<seed>`.

The solid lines show the three-seed mean training score, and the shaded regions show one standard deviation.

<p align="center">
  <img src="docs/images/bigfish.png" alt="PPO and SPPO on BigFish" width="32%">
  <img src="docs/images/caveflyer.png" alt="PPO and SPPO on CaveFlyer" width="32%">
  <img src="docs/images/chaser.png" alt="PPO and SPPO on Chaser" width="32%">
</p>

<p align="center"><em>BigFish (left), CaveFlyer (center), and Chaser (right).</em></p>

<p align="center">
  <img src="docs/images/dodgeball.png" alt="PPO and SPPO on DodgeBall" width="32%">
  <img src="docs/images/leaper.png" alt="PPO and SPPO on Leaper" width="32%">
  <img src="docs/images/miner.png" alt="PPO and SPPO on Miner" width="32%">
</p>

<p align="center"><em>DodgeBall (left), Leaper (center), and Miner (right).</em></p>

<p align="center">
  <img src="docs/images/ninja.png" alt="PPO and SPPO on Ninja" width="32%">
  <img src="docs/images/plunder.png" alt="PPO and SPPO on Plunder" width="32%">
  <img src="docs/images/starpilot.png" alt="PPO and SPPO on StarPilot" width="32%">
</p>

<p align="center"><em>Ninja (left), Plunder (center), and StarPilot (right).</em></p>

Results for the other environments are available in [docs](docs/images).

## Notes

- When training on CPU, set `learner.learner_device` to `cpu` and keep `learner.num_learners` at `1`.
- Size `sampler.num_samplers`, `evaluator.num_evaluators`, and `learner.num_learners` for the available hardware. As a starting point, keep their sum below 90% of the available CPU threads.
- Keep `env.num_stack` consistent between training and evaluation.
- Run the test suite with `python -m unittest discover -s tests -v`.
- OmniRL-Procgen is a research project. Multi-seed results should be treated as experimental evidence rather than production guarantees.

## License

Copyright 2026 Huang Chenbiao (MBer123).

OmniRL-Procgen is licensed under the [Apache License 2.0](LICENSE).
