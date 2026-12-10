![Solaris logo](assets/solaris-icon-light.png)

> [!NOTE]
> This is **Solaris v2**. It is the code for arXiv v3 of the paper ([arXiv](https://arxiv.org/abs/2602.22208)).
> The code for arXiv v1 and v2 is **Solaris v1**. See the [`v1.0` tag](https://github.com/solaris-wm/solaris/tree/v1.0). Its README has the v1 install steps.

# Overview

This repository contains the JAX implementation of the Solaris multiplayer world model for Minecraft. It supports GCP TPU training and inference, and GPU inference. It also contains the source code for the VLM-as-a-judge multiplayer self-consistency metric.

---

## What's new in v2

1. **Co-Movement replaces Memory in the evaluation benchmark.** A model could pass Memory (`eval_both_look_away`) by hallucinating players. Co-Movement (`eval_co_movement`) tests joint action modeling: both players do the same movement action at the same time. In the view of each player, the VLM judges how the other player moved on the screen.
2. **Movement tests translation only.** The Movement eval uses only the translation episodes (`eval_translation`). v2 removes the camera-rotation episodes (`eval_rotation`) for the same reason as Memory.
3. **FVD on test-split videos.** The new [fvd/](fvd/) code computes FVD between generated and ground-truth videos from the `duet` test split. The `config/inference_fvd.yaml` config generates the videos for FVD.
4. **Three-player proof of concept.** The model supports N players with `model.network_config.params.num_players`. The [Three-player model](#three-player-model) section shows the three-player data, training and evaluation.

## Inference (GPU)

### Set up Python env

If `conda env create` fails with `CondaToSNonInteractiveError` (recent Miniconda/Anaconda installs), accept the Terms of Service for the default channels first:

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main --channel https://repo.anaconda.com/pkgs/r
```

```bash
conda env create -f environment.yml
conda activate solaris

pip install -r requirements_gpu.txt
pip install -e .
```

### Download pretrained model weights

```bash
hf download nyu-visionx/solaris --local-dir ./pretrained
```

See the [nyu-visionx/solaris](https://huggingface.co/nyu-visionx/solaris) HF model repo for all available model weights.

### Download eval datasets

```bash
hf download nyu-visionx/solaris-eval-datasets --local-dir ./datasets --repo-type dataset
hf download daohanlu/solaris-eval-comovement --local-dir ./datasets --repo-type dataset
```

The Co-Movement dataset (`coMovementEval`) is in [daohanlu/solaris-eval-comovement](https://huggingface.co/datasets/daohanlu/solaris-eval-comovement). The other evaluation datasets are in [nyu-visionx/solaris-eval-datasets](https://huggingface.co/datasets/nyu-visionx/solaris-eval-datasets).

### Simple inference

For the simplest scenario, run this:

```bash
CUDA_VISIBLE_DEVICES=0 python src/inference.py experiment_name=solaris device.eval_num_samples=1
```

It assumes the datasets are in `./datasets` and uses the pretrained model weights at `./pretrained/solaris.pt`. It will generate `1` video per eval dataset and write generated videos to `./output/`. `device.eval_num_samples` is the number of videos generated per eval dataset; they are generated `device.eval_minibatch_size` at a time (default `1`), so memory use does not grow with `eval_num_samples`. With one sample per GPU at a time, each GPU needs at least `48GB` of memory. If you want to run on multiple GPUs, adjust the `CUDA_VISIBLE_DEVICES` env variable and set `device.eval_minibatch_size` to the number of GPUs (each mini-batch is split across them, so it must be a multiple of the GPU count). Refer to the [sharding](#sharding) section for details.

<details>
<summary>GPU warnings</summary>

You might see the following GPU log messages:

```text
2026-02-25 08:28:29.343101: E external/xla/xla/stream_executor/cuda/cuda_timer.cc:86] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
2026-02-25 08:28:29.472418: E external/xla/xla/stream_executor/cuda/cuda_timer.cc:86] Delay kernel timed out: measured time has sub-optimal accuracy. There may be a missing warmup execution, please investigate in Nsight Systems.
2026-02-25 08:28:34.231109: W external/xla/xla/tsl/framework/bfc_allocator.cc:310] Allocator (GPU_0_bfc) ran out of memory trying to allocate 36.68GiB with freed_by_count=0. The caller indicates that this is not a failure, but this may mean that there could be performance gains if more memory were available.
```

These are warnings and you can disregard them.

</details>

## Evaluation

### VLM metric

The code for the VLM evaluation metric lives under [vlm_eval/](vlm_eval/). Refer to [vlm_eval/README.md](vlm_eval/README.md) for how to run it and the implementation details.

To reproduce the paper's VLM numbers, run `python run_all_evals.py --num-trials 3` from `vlm_eval/`; see [Reproducing the paper's numbers](vlm_eval/README.md#reproducing-the-papers-numbers).

### FID

To get the FID number, check the inference script log file. It outputs FID numbers as log messages by default.

### FVD

The FVD code lives under [fvd/](fvd/). It scores 2,048 test-split generations made with `config/inference_fvd.yaml`; refer to [fvd/README.md](fvd/README.md).

## Training

Only TPU training is supported and requires a device with at least `95GB` of memory (`v5p`) with a per-device batch size of `1`. Refer to the [sharding](#sharding) section for details.

### Set up Python env

If `conda env create` fails with `CondaToSNonInteractiveError` (recent Miniconda/Anaconda installs), accept the Terms of Service for the default channels first:

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main --channel https://repo.anaconda.com/pkgs/r
```

```bash
conda env create -f environment.yml
conda activate solaris

pip install -r requirements_tpu.txt
pip install -e .
```

In a multi-host TPU setting, you will need your conda environment on all hosts, which can be achieved by wrapping your installation instruction with `gcloud alpha compute tpus tpu-vm ssh --command {COMMAND}`.

### TPU Storage Setup

There are many ways to store data on GCP TPUs, such as Persistent Disks or GCS buckets. Refer to the [official guide](https://docs.cloud.google.com/tpu/docs/storage-options) for how to set it up. Note that your storage option will need to support writing as well to save training checkpoints and generated outputs.

### Download pretrained model weights

```bash
hf download nyu-visionx/solaris --local-dir YOUR_STORAGE_PATH/pretrained
```

See the [nyu-visionx/solaris](https://huggingface.co/nyu-visionx/solaris) HF model repo for all available model weights.

### Download eval datasets

```bash
hf download nyu-visionx/solaris-eval-datasets --local-dir YOUR_STORAGE_PATH/datasets --repo-type dataset
hf download daohanlu/solaris-eval-comovement --local-dir YOUR_STORAGE_PATH/datasets --repo-type dataset
```

#### Download training datasets

##### Multiplayer Duet dataset

```bash
hf download nyu-visionx/solaris-training-dataset --local-dir YOUR_STORAGE_PATH/datasets --repo-type dataset
```

The multiplayer `Duet` dataset is stored in a sharded form on HuggingFace. The above command will download it into `YOUR_STORAGE_PATH/datasets/duet_sharded`. Run the below command to unshard it to the original format that this codebase can work with:

```bash
python unshard_dataset.py --shards YOUR_STORAGE_PATH/datasets/duet_sharded --out YOUR_STORAGE_PATH/datasets/duet
```

##### Single player VPT dataset

The full training pipeline requires training on the single-player [VPT](https://github.com/openai/Video-Pre-Training) dataset. Refer to [vpt_datasets/README.md](vpt_dataset/README.md) for instructions on how to set it up.

### Training stages

The training pipeline consists of four stages, each backed by a dedicated [runner](#runners):

1. Stage 1 — Single-player bidirectional pretraining
2. Stage 2 — Multiplayer bidirectional training
3. Stage 3 — Multiplayer causal training
4. Stage 4 — Multiplayer self-forcing training

Below are the four example commands to run each training stage. Edit the folder paths to where you set them up and run the command as part of `gcloud alpha compute tpus tpu-vm ssh --command {COMMAND}` in a multi-host setting.

Note that running training automatically runs inference on the test split of the datasets. The training step and inference are JIT compiled functions which can time when running for the first time so the script might appear hanging at the beginning of the training and at the first evaluation.

### Stage 1 – Single-player bidirectional pretraining

This stage pretrains the initial [Matrix Game 2.0 weights](https://huggingface.co/Skywork/Matrix-Game-2.0/tree/main/base_distilled_model) (available as [matrix-game-init](https://huggingface.co/nyu-visionx/solaris/tree/main/matrix-game-init.pt)) on the VPT dataset, extending the action space.

```bash
python src/train.py \
        runner=trainer_sp \
        model=single_player \
        dataset=vpt \
        +dataset@eval_datasets.vpt=vpt \
        ~dataset@eval_datasets.duet \
        experiment_name=sp_bidirectional_pretrain \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.batch_size=64 \
        device.eval_num_samples=64 \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It will train for 120K steps. The final model weights are the initialization for Stage 2. It will save them to `YOUR_PRETRAINED_MODEL_DIR/sp_bidirectional_pretrain_120000.pt`.

### Stage 2 – Multiplayer bidirectional

This stage trains the multiplayer bidirectional model on the `Duet` datasets obtained from [SolarisEngine](https://github.com/solaris-wm/solaris-engine/tree/v2.0), starting from the pretrained single player model.

```bash
python src/train.py \
        runner=trainer_mp_bidirectional \
        experiment_name=mp_bidirectional \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It starts from the model weights at `YOUR_PRETRAINED_MODEL_DIR/sp_bidirectional_pretrain_120000.pt` and trans for 120k steps. Its final model weights are initialization for Stage 3 and the teacher and critic in Stage 4.
It will save them to `YOUR_PRETRAINED_MODEL_DIR/mp_bidirectional_120000.pt`.

### Stage 3 – Multiplayer causal

This stage converts the multiplayer bidirectional model to causal using the Diffusion Forcing objective and a causal attention mask, training on the same `Duet` dataset.

```bash
python src/train.py \
        runner=trainer_mp_causal \
        experiment_name=mp_causal \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It starts from the model weights at `YOUR_PRETRAINED_MODEL_DIR/mp_bidirectional_120000.pt` and trans for 60k steps. Its final model weights are initialization for the student in Stage 4.
It will save them to `YOUR_PRETRAINED_MODEL_DIR/mp_causal_60000.pt`.

### Stage 4 – Multiplayer self-forcing

This stage finetunes the multiplayer causal model (student) on its own rollouts, distilling from the multiplayer bidirectional model (teacher). This stage removes the test time distribution mismatch and makes the final multiplayer causal model a few-step diffusion model.

```bash
python src/train.py \
        runner=trainer_mp_sf \
        experiment_name=mp_sf \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR" \
        save_model_state_to="YOUR_PRETRAINED_MODEL_DIR/solaris.pt"
```

It initializes the student from `YOUR_PRETRAINED_MODEL_DIR/mp_causal_60000.pt`, and the teacher and critic from `YOUR_PRETRAINED_MODEL_DIR/mp_bidirectional_120000.pt`, and trains for 1.2K steps. It will save the final model weights to `YOUR_PRETRAINED_MODEL_DIR/solaris.pt` which can be used for inference and evaluation.

### TPU inference

TPU Inference requires the same setup as TPU training, except that it doesn't need the [training datasets](#download-training-datasets) part.

Edit the folder paths to where you've set them up and run the below command as part of `gcloud alpha compute tpus tpu-vm ssh --command {COMMAND}` in a multi-host TPU setting:

```bash
python src/inference.py \
        device=tpu \
        experiment_name=solaris \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It will use `YOUR_PRETRAINED_MODEL_DIR/solaris.pt` model weights for inference.

## Three-player model

The codebase also supports a three-player world model. You train it on the `Trio` dataset. The pipeline reuses the [training stages](#training-stages) above. It starts at Stage 2 from the released two-player Solaris bidirectional checkpoint `mp_bidirectional_120000.pt`, which is available in [nyu-visionx/solaris](https://huggingface.co/nyu-visionx/solaris).

The model config sets the number of players with `model.network_config.params.num_players`. The dataset config sets the bot names with `bot_names`. Each episode must have one video and one actions file for each bot. See [config/dataset/trio.yaml](config/dataset/trio.yaml).

### Download the Trio dataset

```bash
hf download daohanlu/solaris-trio --local-dir YOUR_STORAGE_PATH/datasets --repo-type dataset
```

### Stage 2 – Three-player bidirectional

Run Stage 2 on `Trio` for 30K steps. It starts from the two-player bidirectional checkpoint. The two-player checkpoint has a player embedding table with 2 rows, and the three-player model has 3 rows. The flag `runner.params.pretrained_model_strict_load=False` lets the checkpointer load the checkpoint anyway. It copies the 2 rows and fills the third row with zeros.

```bash
python src/train.py \
        runner=trainer_mp_bidirectional \
        runner.params.total_steps=30000 \
        runner.params.pretrained_model_path=YOUR_PRETRAINED_MODEL_DIR/mp_bidirectional_120000.pt \
        runner.params.pretrained_model_strict_load=False \
        dataset=trio \
        ~dataset@eval_datasets.duet \
        +dataset@eval_datasets.trio=trio \
        experiment_name=3_player_bidirectional \
        model.network_config.params.num_players=3 \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It saves the final weights to `YOUR_PRETRAINED_MODEL_DIR/3_player_bidirectional_30000.pt`. This checkpoint is the initialization for Stage 3 and the teacher and critic in Stage 4.

### Stage 3 – Three-player causal

Run Stage 3 on `Trio` for 45K steps. It starts from the Stage 2 three-player checkpoint:

```bash
python src/train.py \
        runner=trainer_mp_causal \
        runner.params.total_steps=45000 \
        runner.params.pretrained_model_path=YOUR_PRETRAINED_MODEL_DIR/3_player_bidirectional_30000.pt \
        dataset=trio \
        ~dataset@eval_datasets.duet \
        +dataset@eval_datasets.trio=trio \
        model.network_config.params.num_players=3 \
        experiment_name=3_player_causal \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It saves the final weights to `YOUR_PRETRAINED_MODEL_DIR/3_player_causal_45000.pt`. This checkpoint is the student initialization for Stage 4.

### Stage 4 – Three-player self-forcing

Run Stage 4 on `Trio` for 1.2K steps. The three-player causal checkpoint initializes the student. The three-player bidirectional checkpoint initializes the teacher and the critic:

```bash
python src/train.py \
        runner=trainer_mp_sf \
        runner.params.total_steps=1200 \
        runner.params.causal_checkpoint_path=YOUR_PRETRAINED_MODEL_DIR/3_player_causal_45000.pt \
        runner.params.bidirectional_checkpoint_path=YOUR_PRETRAINED_MODEL_DIR/3_player_bidirectional_30000.pt \
        dataset=trio \
        ~dataset@eval_datasets.duet \
        +dataset@eval_datasets.trio=trio \
        model.network_config.params.num_players=3 \
        experiment_name=3_player_sf \
        wandb_entity="YOUR_WANDB_ENTITY" \
        device.data_dir="YOUR_DATASETS_DIR" \
        device.pretrained_model_dir="YOUR_PRETRAINED_MODEL_DIR" \
        device.output_dir="YOUR_OUTPUT_DIR" \
        device.checkpoint_dir="YOUR_CHECKPOINT_DIR" \
        device.jax_cache_dir="YOUR_JAX_CACHE_DIR"
```

It saves the final three-player model weights to `YOUR_PRETRAINED_MODEL_DIR/3_player_sf_1200.pt`. Use these weights for inference. The trained weights are also released in [daohanlu/solaris-3player](https://huggingface.co/daohanlu/solaris-3player).

### Three-player inference

The [config/inference_trio.yaml](config/inference_trio.yaml) config runs inference on the test split of `Trio`. It sets `num_players` to `3` and uses the weights at `pretrained/3_player_sf_1200.pt`. Download the released weights and the test split of `Trio` (inference also needs the CLIP and VAE weights from `nyu-visionx/solaris`, see [Download pretrained model weights](#download-pretrained-model-weights)):

```bash
hf download daohanlu/solaris-3player --local-dir ./pretrained
hf download daohanlu/solaris-trio --local-dir ./datasets --repo-type dataset --include "trio/test/*"
```

Then run:

```bash
CUDA_VISIBLE_DEVICES=0 python src/inference.py --config-name inference_trio experiment_name=solaris_trio device.eval_num_samples=1
```

It expects the dataset in `./datasets/trio/test` and writes the generated videos to `./output/solaris_trio/trio/`. Three players use more GPU memory than two players.

## Code dive-in

### Configuration

This project uses Hydra for configuration. The configs live in [config/](config/). They customize runners, model architectures, and datasets.

### Runners

All training stages and inference code are built around runners. They use inheritance to ensure abstraction and code sharing.

| Runner                                              | Description                                                                                                   |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| [Base Runner](src/runners/base_runner.py)           | Abstract base for all runners. Handles common evaluation and utility logic.                                   |
| [Base Trainer](src/runners/base_trainer.py)         | Base trainer for all training stages. Add a training loop, checkpointing, and logging on top of `BaseRunner`. |
| [Base MP Runner](src/runners/base_mp_runner.py)     | Base multiplayer runner with evaluation and utilities (batching, rollouts, FID computation).                  |
| [Base SSL Trainer](src/runners/base_ssl_trainer.py) | Base SSL trainer with utilities used by both SP and MP trainers.                                              |
| [Trainer SP](src/runners/trainer_sp.py)             | Single-player bidirectional training used in Stage 1.                                                         |
| [Trainer MP](src/runners/trainer_mp.py)             | Multiplayer trainer used in Stage 2 and 3.                                                                    |
| [Trainer MP SF](src/runners/trainer_mp_sf.py)       | Multiplayer self-forcing trainer used in Stage 4.                                                             |
| [Inference](src/runners/inference.py)               | Inference-only runner for rollouts and metrics.                                                               |

#### Class diagram

Below is the class inheritance diagram for all runners.

![Class diagram](assets/runners_class_diagram.svg)

#### Training stages and their runners

Here is a summary of what runners each training stage uses:

1. Stage 1 — Single-player bidirectional pretraining: `Trainer SP`
2. Stage 2 — Multiplayer bidirectional training: `Trainer MP` with `bidirectional=True`
3. Stage 3 — Multiplayer causal training: `Trainer MP` with `bidirectional=False`
4. Stage 4 — Multiplayer self-forcing training: `Trainer MP SF`

---

### Model architectures

The codebase supports three model architectures:

| Model           | Description                                                                                                                                                                              | Config file                                                        | JAX Module file                                                                  |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| `Solaris`       | Multiplayer world model using the multiplayer attention multiplayer method                                                                                                               | [config/model/solaris.yaml](config/model/solaris.yaml)             | [src/models/multiplayer/world_model.py](src/models/multiplayer/world_model.py)   |
| `Single Player` | Single-player world model following [Matrix Game 2.0](https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-2) architecture, with the keyboard action dimension increased to 23 | [config/model/single_player.yaml](config/model/single_player.yaml) | [src/models/singleplayer/world_model.py](src/models/singleplayer/world_model.py) |
| `Concat`        | Multiplayer model using the channel concatenation multiplayer method                                                                                                                     | [config/model/concat.yaml](config/model/concat.yaml)               | [src/models/multiplayer/world_model.py](src/models/multiplayer/world_model.py)   |

### Datasets

This repository supports two types of datasets: training and evaluation datasets. The former is used for training and test loss calculation, and the latter for inference and metrics calculation.

`vpt`, `duet`, and `trio` are three datasets that are both training and evaluation datasets, where inference for evaluation happens on their test splits. `trio` is the three-player dataset (see [Three-player model](#three-player-model)). There are `6` evaluation-only datasets: `eval_structure` (Building), `eval_turn_to_look_opposite` (Consistency), `eval_turn_to_look` (Consistency), `eval_one_looks_away` (Grounding), `eval_translation` (Movement), and `eval_co_movement` (Co-Movement). Every dataset has a corresponding config file in [config/dataset/](config/dataset/), and every dataset that is used for evaluation has a dedicated `eval_ids` file in [src/data/eval_ids/](src/data/eval_ids/). The eval ids file together with `EvalBatchSampler()` defined in [src/data/batch_sampler.py](src/data/batch_sampler.py) ensure that evaluation always happens on the same episode segments regardless of the number of GPU/TPU devices used for inference.

Below is a table summarizing all datasets in the codebase:

| Name                         | Config                                                                                           | Training | Evaluation |
| ---------------------------- | ------------------------------------------------------------------------------------------------ | -------- | ---------- |
| `vpt`                        | [config/dataset/vpt.yaml](config/dataset/vpt.yaml)                                               | ✓        | ✓          |
| `duet`                       | [config/dataset/duet.yaml](config/dataset/duet.yaml)                                             | ✓        | ✓          |
| `trio`                       | [config/dataset/trio.yaml](config/dataset/trio.yaml)                                             | ✓        | ✓          |
| `eval_structure`             | [config/dataset/eval_structure.yaml](config/dataset/eval_structure.yaml)                         |          | ✓          |
| `eval_turn_to_look`          | [config/dataset/eval_turn_to_look.yaml](config/dataset/eval_turn_to_look.yaml)                   |          | ✓          |
| `eval_turn_to_look_opposite` | [config/dataset/eval_turn_to_look_opposite.yaml](config/dataset/eval_turn_to_look_opposite.yaml) |          | ✓          |
| `eval_one_looks_away`        | [config/dataset/eval_one_looks_away.yaml](config/dataset/eval_one_looks_away.yaml)               |          | ✓          |
| `eval_translation`           | [config/dataset/eval_translation.yaml](config/dataset/eval_translation.yaml)                     |          | ✓          |
| `eval_co_movement`           | [config/dataset/eval_co_movement.yaml](config/dataset/eval_co_movement.yaml)                     |          | ✓          |

## Sharding

This codebase doesn't implement FSDP and fully replicates the optimizer/model states across all devices. We found that this setup is sufficient for inference on a `48GB` GPU and for training on a `95GB` TPU (`v5p`) with a per-device batch of `1`. However, with this setup, training OOMs on a`80GB` GPU, thus GPU training is not supported.

## Tests

The codebase is covered with tests that live under `src/tests/`. Refer to [src/tests/README.md](src/tests/README.md) for how to run them and what they cover.
