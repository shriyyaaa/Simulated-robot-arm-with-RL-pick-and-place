# Language-Commanded Robot Arm: RL Pick-and-Place with a BERT Command Parser

A simulated Fetch robot arm that carries a block to a target chosen by a typed command such as *"lift it very high on the left"*.

The project combines two learned models:

1. **A reinforcement-learning policy** (SAC + Hindsight Experience Replay) that controls the arm and learned to pick up a block and place it at any target position.
2. **A language model** (fine-tuned DistilBERT) that turns a free-form text command into that target position.

Everything runs in simulation (MuJoCo), so no robot hardware is needed. The policy was trained on Google Colab and the demo runs on a Windows laptop without a GPU.

<!-- Replace with your own recording, cropped to the simulation window only -->
![demo](assets/demo.gif)

---

## How it works

```
 "put it up on the left"
          │
          ▼
 ┌──────────────────────┐
 │ DistilBERT + 4 heads │   language model (nlu.py)
 └──────────────────────┘
          │  forward/back, left/right, height, "is this a command?"
          ▼
   3D target position  ──────────────────────────────┐
                                                     ▼
 arm + block state (25) ──► ┌──────────────────────────┐
 current block position (3) │ SAC actor (MLP 3×512)    │  RL policy (train.py)
 target position (3)    ──► └──────────────────────────┘
                                      │  gripper dx, dy, dz, open/close
                                      ▼
                              MuJoCo Fetch simulation
```

The language model only decides **where** the block should go. The RL policy does all the physical control. The two are connected only through the 3D target position.

---

## Model architecture

### 1. Arm policy: Soft Actor-Critic (SAC) with Hindsight Experience Replay (HER)

All networks are fully connected (MLP) networks built by Stable-Baselines3 in PyTorch.

| Part | Details |
|---|---|
| **Input** | 31-number vector: arm/block state (25) + where the block currently is (3) + target position (3) |
| **Actor** | 3 hidden layers × 512 units, ReLU. Outputs a Gaussian over 4 actions (gripper x, y, z movement and open/close), squashed with tanh. At demo time the mean action is used (deterministic). |
| **Critics** | Two Q-networks with the same 3 × 512 layout, taking state + action. Slowly-updated target copies (`tau = 0.05`). Using two critics reduces overestimation of values. |
| **Entropy** | SAC adjusts its temperature automatically to keep a balance between exploring and exploiting. |
| **Replay** | HER replay buffer (1M transitions). Failed attempts are relabelled with the position the block *actually* reached, so they still give learning signal. |

**Why this combination:** pick-and-place has a *sparse* reward (success or failure only). A plain RL agent almost never succeeds by chance, so it gets nothing to learn from. HER turns every failed attempt into a success for a different goal, which makes the task learnable. SAC is an off-policy algorithm for continuous actions, so it can reuse old experience from the replay buffer. This matters because simulation is the slow part of training.

### 2. Command parser: DistilBERT with four classification heads

| Part | Details |
|---|---|
| **Encoder** | `distilbert-base-uncased`: 6 transformer layers, 12 attention heads, hidden size 768, about 66M parameters |
| **Sentence vector** | The output at the first token (`[CLS]`), followed by dropout 0.1 |
| **Head `x`** | back / centre / forward (3 classes) |
| **Head `y`** | right / centre / left (3 classes) |
| **Head `z`** | on the table / in the air / very high (3 classes) |
| **Head `intent`** | block-moving command / unrelated sentence (2 classes) |
| **Loss** | Sum of the four cross-entropy losses |

At inference the model also reports a **confidence** (the lowest of the four heads' top probabilities). If the intent head says "unrelated" or the confidence is below 0.6, the demo says it didn't understand and does nothing, instead of guessing.

**Why classification heads and not a generative model:** the set of possible targets is small and fixed (3 × 3 × 3 positions). Classification is fast, runs on a CPU, and can reject unclear input with a confidence score. A text-generating model would be larger and harder to make reliable.

**Why DistilBERT:** it keeps most of BERT's language understanding at about half the size, so it fine-tunes in minutes on a laptop CPU.

### From command to target position

The predicted labels become offsets from the centre of the table:

| Label | Offset |
|---|---|
| forward / back | +0.12 m / −0.12 m along x (away from / toward the robot) |
| left / right | +0.12 m / −0.12 m along y |
| table / in the air / very high | 0 m / 0.20 m / 0.35 m above table height |

These stay inside the range of goals the policy saw during training (up to ±0.15 m sideways and 0.45 m above the table), so the policy is asked for things it has practised.

---

## Training

### Arm policy (`train.py`)

- **Environment:** `FetchPickAndPlace-v4` (Gymnasium-Robotics, MuJoCo). I first checked the pipeline on `FetchReach-v4`, then trained on pick-and-place.
- **Algorithm:** SAC with `HerReplayBuffer`, `n_sampled_goal = 4`, goal selection strategy `future`.
- **Main hyperparameters:** learning rate 1e-3, discount 0.95, batch size 512, `tau` 0.05, buffer 1M, 4 parallel environments, one gradient step per environment step, learning starts after 2,000 steps.
- **Evaluation:** every 10,000 steps for 20 episodes. The best model by success rate is saved as `best/best_model.zip`, and checkpoints are saved every 100,000 steps.
- **Where it ran:** Google Colab (the simulation runs on CPU, and the network updates benefit from a GPU).

### Language model (`nlu_data.py`, `train_nlu.py`)

- **Data:** about 6,700 sentences generated from templates (5,695 for training and 1,005 for validation). Each command is built from a lead phrase ("put it", "lift the block"), direction phrases and height phrases, in random order, with several wordings per concept (for example "towards the robot", "closer", "behind" all mean *back*). About 30% of sentences get random typos ("foward", "talbe"). About 700 unrelated sentences ("tell me a joke", "what time is it") teach the intent head to reject non-commands.
- **Optimisation:** AdamW, learning rate 5e-5 with linear decay, weight decay 0.01, batch size 32, 4 epochs, max sequence length 32.
- **Training time:** a few minutes to about half an hour on CPU.

**Why synthetic data:** there's no public dataset of commands for this specific task, and the label set is small enough that templates cover it well. The downside is that validation accuracy is optimistic, because the validation sentences come from the same templates as the training sentences. To check real generalisation, `python nlu.py` runs the model on hand-written phrasings the generator never produced.

---

## Project structure

```
robot-arm-rl/
├── README.md
├── requirements.txt
├── train.py            # trains the arm policy (SAC + HER)
├── evaluate.py         # measures success rate; optional video recording
├── watch.py            # watch a trained policy in a window
├── command_demo.py     # type a command -> BERT -> target -> arm moves the block
├── nlu_data.py         # generates the labelled command dataset
├── train_nlu.py        # fine-tunes DistilBERT on that dataset
├── nlu.py              # model definition + CommandParser used by the demo
├── assets/demo.gif     # demo recording
└── models/             # (optional) trained arm policy: best_model.zip
```

Not committed (see `.gitignore`): `.venv/`, `runs/` (training logs), `nlu_model/` (259 MB, recreate it with `python train_nlu.py`).

---

## Tools used and why

| Tool | Used for | Why |
|---|---|---|
| **MuJoCo** | Physics simulation | Standard, fast, accurate contact physics for manipulation; runs on CPU |
| **Gymnasium + Gymnasium-Robotics** | `FetchPickAndPlace-v4` environment | Ready-made, widely used benchmark, so results are comparable |
| **Stable-Baselines3** (PyTorch) | SAC and the HER replay buffer | Reliable, well-tested implementations, so effort goes into the experiment and not into re-implementing algorithms |
| **Hugging Face Transformers** | DistilBERT and tokenizer | Easy to fine-tune pretrained language models |
| **PyTorch** | Both models | Used by Stable-Baselines3 and Transformers |
| **Google Colab** | Training the arm policy | No local GPU available |
| **TensorBoard** | Learning curves | Built into the training script |

---

## Running it

```bash
# 1. Set up
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Train the arm policy (Colab recommended; Reach is a quick sanity check)
python train.py --env FetchReach-v4 --steps 50000
python train.py --env FetchPickAndPlace-v4 --steps 3000000

# 3. Train the language model (a few minutes on CPU)
python train_nlu.py
python nlu.py                    # tests it on phrasings not seen in training

# 4. Run the demo
python command_demo.py models/best_model.zip
```

Example commands:

- `put the block on the table to the left`
- `lift it very high in the middle`
- `move it towards the robot and to the right`
- `hold it up on the left`

To measure success rate:

```bash
python evaluate.py --model models/best_model.zip --env FetchPickAndPlace-v4 --episodes 100
```

---

## Results

| Measure | Result |
|---|---|
| Pick-and-place success rate (`evaluate.py`, 100 episodes) | **99.0 %** (99 / 100) |
| Language model on hand-written commands (`test_nlu.py`, 20 sentences) | **95 %** fully correct (19 / 20) |
| Unrelated sentences correctly rejected (`test_nlu.py`, 8 sentences) | **100 %** (8 / 8) |
| Training steps for the arm policy | 300000 |

Notes on how to read these numbers:

- The 99 % success rate uses the environment's own random targets (on the table and in the air), not typed commands, and a single trained policy over 100 fresh episodes. The saved model was picked as the best checkpoint during training, so the true rate on new episodes may be slightly lower. A larger number of episodes and several training seeds would give a tighter estimate.
- The one language-model miss (`"carry the block over to the right and raise it"`) was predicted correctly (right, in the air), but its confidence (0.53) fell below the 0.6 threshold, so the demo asked the user to rephrase instead of acting. The test set is small (28 sentences), so treat it as a sanity check, not a benchmark.
- The test sentences were written separately from the training templates, so they are not drawn from the training data.

Add the TensorBoard success-rate curve here: `assets/learning_curve.png`.

---

## Limitations

- **One block and one table.** The command cannot pick between objects or move to another surface.
- **Fixed positions.** Targets come from a small set of offsets, so "a little to the left" and "far to the left" give the same target. Commands are not relative to the block's current position.
- **No rotation.** The simulated gripper's orientation is fixed.
- **Synthetic language data.** The model handles typos and reworded commands it has similar examples of, but free-form language far from the templates can be misread. Plain "high" is less reliable than "very high".
- **Simulation only.** Nothing here has been tested on a real arm.
- **Setup notes.** Gymnasium-Robotics is not officially supported on Windows. MuJoCo 4.x is incompatible with the current Gymnasium-Robotics, so the requirements pin `mujoco<4`.

## Ideas for extending it

- Voice commands: speech recognition (for example Whisper or NeMo ASR) in front of the parser, and text-to-speech replies.
- Multi-turn dialogue: follow-ups like "a bit more to the left" and clarifying questions for unclear commands.
- Multiple objects and a second table, with a parser that extracts the action, object and destination.
- Experiments: HER on vs. off, SAC vs. TD3, and success rate against target distance.

---

## References

- Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning*, 2018
- Andrychowicz et al., *Hindsight Experience Replay*, 2017
- Sanh et al., *DistilBERT, a distilled version of BERT*, 2019
- Plappert et al., *Multi-Goal Reinforcement Learning* (the Fetch environments), 2018
