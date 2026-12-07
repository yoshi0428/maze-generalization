# Training and Evaluation

This document explains why DTNet can generalize to much larger mazes, then walks through the loss function in [src/models/dt_net.py](../src/models/dt_net.py) and the training and evaluation pipeline in [src/runner.py](../src/runner.py).

## Part 0: Why DTNet can solve larger mazes

Trained only on size-15 mazes, DTNet solves perfect test mazes up to size 511 (see finding 1 in [SUMMARY.md](SUMMARY.md)). Trained on the exact same data, the feedforward baseline solves only 28.8% of size-31 mazes and 0% of anything larger. Here is why.

### 0.1 Test-time compute can scale with maze size

Larger mazes have longer paths and require more computation to solve.

A 3 × 3 convolution propagates information by at most 1 pixel. One DTNet iteration applies 5 convolutions (`recall_conv` plus two residual blocks of two convolutions each), so information can travel at most 5 pixels along a passage per iteration. To prune a long dead end, for instance, information from its tip has to propagate all the way back to the main corridor.

- **DTNet** reuses the same weights at every step, so you can run far more iterations at test time than during training. `dtnet_s15_noloops_zeroinit` needs roughly 100 iterations at size 63 and 1000 iterations at sizes 255 and 511.
- **The feedforward model** has 64 convolutions with distinct weights and cannot be unrolled further. Its receptive field is capped at 64 pixels, making long paths in large mazes unreachable.

However, the feedforward baseline already struggles at size 31—where a 64-pixel receptive field is plenty for most paths—so depth alone is not the whole story.

### 0.2 DTNet learns a single repeatable update rule

Because every iteration shares the same weights, DTNet is forced to learn one update step that incrementally improves the state. A natural solution is a local rule that only inspects a small neighborhood around each pixel.

Dead-end filling is a classic example:

1. Find every passage pixel surrounded by walls on three sides (excluding the start and exit).
2. Turn those pixels into walls.
3. Repeat until nothing changes.

In a perfect maze, this leaves behind only the unique path from start to exit. The rule itself is independent of maze size—larger mazes just need more repetitions. The error analysis in [SUMMARY.md](SUMMARY.md) confirms that DTNet learns a dead-end-filling strategy when trained without loops.

By contrast, each block in the feedforward network has its own weights. Rather than discovering an iterable rule, the blocks can specialize into a fixed sequence of operations tailored to size-15 mazes, which fails to transfer to larger grids.

### 0.3 Supporting architectural choices

Several design details keep DTNet's repeated step stable over hundreds or thousands of iterations:

- **Fully convolutional.** Every layer is a convolution, so the same weights apply directly to any grid size.
- **Recall.** Each iteration concatenates the raw input maze to the hidden state (`torch.cat([h, x])`). The network never forgets the maze layout, and the hidden state does not have to waste capacity preserving a copy of it.
- **No batch normalization.** Batch norm relies on training-time activation statistics that drift when unrolled far past the training iteration count.
- **Progressive loss.** Discourages the network from counting iterations, pushing it toward a repeatable incremental update (see section 1.3).
- **Zero-init.** Stabilizes early recurrent training (see section 1.7).

### 0.4 Limitations

A purely local rule like dead-end filling cannot solve mazes with loops: loops have no dead ends, so they remain untouched. Finding the shortest path requires comparing the lengths of competing routes.

Breadth-first search is also local—a wavefront expands outward from the start and exit one pixel per step—but comparing route lengths requires each pixel to track a distance. On larger mazes, those distances exceed anything seen during training, and a fixed-width hidden state has to represent out-of-distribution values. This likely explains why DTNet fails to extrapolate on looped mazes (see findings 4 and 5 in [SUMMARY.md](SUMMARY.md)).

## Part 1: The DTNet loss function (`dt_net.train_step`)

### 1.1 Per-pixel loss (`masked_ce`)

The network predicts two classes per pixel: *path* or *not path*. `masked_ce` computes per-pixel cross-entropy over passage pixels only, ignoring walls.

Wall pixels are trivially *not path* and make up roughly half the grid. Including them would dilute the loss and reward the network for an easy, uninformative task.

### 1.2 Main loss (`loss_max`)

The model runs for 30 iterations and computes `masked_ce` on the final output, backpropagating through all 30 steps.

Used alone, `loss_max` has a failure mode: even with shared weights, the hidden state `h` can encode an iteration counter, allowing the network to learn a procedure that only converges at iteration 30. When run longer on a larger maze, the hidden state drifts out of distribution and predictions degrade—a phenomenon Bansal et al. call *overthinking*.

### 1.3 Progressive loss (`loss_prog`)

To prevent overthinking, `loss_prog` evaluates a random slice of the recurrence:

1. Sample `n` uniformly from `0` to `29`.
2. Run `n` iterations with gradients disabled to obtain state `h`.
3. Sample `k` uniformly from `1` to `30 - n`.
4. Resume from `h` and run `k` more iterations with gradients enabled.
5. Compute the loss on the output.

Detaching gradients at `h` prevents the network from tailoring the first `n` steps to set up the remaining `k`. Because both `n` and `k` are random (with `n + k <= 30`), counting iterations does not help; the best strategy is to make every step move the state closer to the solution, which naturally extends past 30 iterations.

### 1.4 Combined loss

```python
loss = (1 - alpha) * loss_max + alpha * loss_prog
```

`alpha` balances the two terms (default `0.01`), so most of the gradient signal still comes from `loss_max`. Raising `alpha` tends to improve stability past 30 iterations at the expense of 30-iteration accuracy; setting `alpha = 0` disables the progressive loss and leaves the model vulnerable to overthinking.

### 1.5 Gradient clipping

Backpropagating through ~150 weight-tied convolutions without normalization can cause gradients to explode. `clip_grad_norm_` caps the global gradient norm at `2.0` so a single bad batch cannot destabilize the weights.

### 1.6 Checking for overthinking

`solved_by_iters` evaluates accuracy across a range of iteration counts:

- If the progressive loss is working, accuracy plateaus or keeps rising past iteration 30.
- If the model is overthinking, accuracy peaks at iteration 30 and drops afterward.

### 1.7 Zero-init (`zero_init`)

Zero-init is an optional initialization for DTNet (`Config(zero_init=True)`) that leaves the loss function unchanged.

**How it works.** Each `BasicBlock` contains two convolutions and computes:

```
out = relu(conv2(relu(conv1(x))) + x)
```

With zero-init, `conv2` is initialized to all zeros. Because `x` is already post-ReLU, `relu(0 + x) = x`, so every residual block starts out as the identity. At the start of training, an iteration is just `recall_conv` followed by ReLU; the residual blocks only begin modifying the state as their weights move away from zero. This follows the idea behind Fixup and SkipInit for training deep residual networks without batch normalization.

**Why it helps.** Unrolling 30 iterations of 2 unnormalized weight-tied blocks means random initial weights can amplify the hidden state at every step, causing activations and gradients to explode early in training. Starting each block as the identity avoids this initial growth.

**Results.** See finding 5 in [SUMMARY.md](SUMMARY.md) for the full numbers:

- Without loops, zero-init improved size-511 accuracy from 62.5% to 100% and cut the peak loss spike from 8e7 to 118 (single run each).
- With loops, zero-init matched `dtnet_s15_loops` at 30 iterations but collapsed when iterated further, indicating it overfit to 30 steps.

Because zero-init only affects initialization, it does not guarantee stability later in training and does not replace lowering the learning rate to `3e-4` for loop runs (see the training stability section in [SUMMARY.md](SUMMARY.md)).

## Part 2: The runner (`runner.py`)

`runner.py` handles training and evaluating a model from a single `Config` object.

### 2.1 Logging (`_Recorder`)

`_Recorder` tracks output for a run:

- `say` prints a message and, if an output directory is configured, appends it to `log.txt`.
- `save` serializes an object to a JSON file in the output directory.

When no output directory is set, nothing is written to disk.

### 2.2 Learning rate schedule (`_warmup_cosine`)

The learning rate updates after every batch using a multiplier from `_warmup_cosine`:

1. **Warmup:** ramps linearly from near 0 to 1 over the warmup period (default 2 epochs).
2. **Decay:** follows a cosine curve down to 0 by the end of the final epoch.

Because the recurrent network has no normalization, warming up prevents a large initial learning rate from destabilizing early training.

### 2.3 Training loop (`train`)

`train` executes the following loop:

1. Fetches the training and validation splits from `training_data` (reusing the cached tensors if the data settings have not changed).
2. Initializes the Adam optimizer and learning rate schedule.
3. For each epoch:
   1. Runs `train_step` and steps the scheduler on each batch.
   2. Evaluates validation loss and solve rate at `max_iters`.
   3. Appends metrics to `history` and writes `history.json`.
   4. If this is the best epoch so far, snapshots the weights and saves the checkpoint.
   5. Calls `on_epoch` if provided (used by Optuna to prune weak trials early).
4. Restores the best epoch's weights before returning.

Epochs are ranked by `(val_solved, -val_loss)`—highest solve rate first, breaking ties by lower validation loss. If any batch produces a non-finite loss, the epoch's training loss is recorded as `NaN` to flag instability.

On CUDA devices, training uses bfloat16 autocast (`amp`) by default to reduce step time and memory usage.

### 2.4 Full run (`run`)

`run` orchestrates a complete experiment:

1. Selects CUDA if available, otherwise CPU.
2. Seeds PyTorch, NumPy, and Python so identical configs produce identical data and initial weights.
3. Saves `config.json`.
4. Instantiates the model, optionally loading weights from `init_from` (for curriculum training).
5. Trains via `train` and writes `curves.png` (or skips training and loads the existing checkpoint if `skip_train` is set).
6. Evaluates on every set in `eval_sets` (see 2.5), updating `results.json` after each set.
7. Writes `test.png`.

Returns a dictionary with keys `history`, `best`, and `results`.

### 2.5 Evaluation sets

`eval_sets` defines two groups of evaluation datasets:

- `extrap/<size>`: Large mazes from the training generators, safe to use for hyperparameter tuning without touching the test generators.
- `<wall_removal>/<size>`: Mazes from the held-out test generators. Positive `wall_removal` adds loops; loop evaluations stop at `loop_test_max_size` to keep runtime reasonable.

Each set is evaluated with `solved_by_iters` over `test_iters`, mapping iteration counts to solve rates—for example, `results["0.0/63"][1000]` is the fraction of perfect size-63 test mazes solved after 1000 iterations. Sets already present in `results` are skipped.

### 2.6 Resuming runs (`run_or_load`)

`run_or_load` checks `results/<name>/` for prior work:

| State | Action |
| --- | --- |
| `history.json` exists and `results.json` has all evaluation sets | Loads and returns saved results without training or testing. |
| `history.json` and checkpoint exist, but some evaluation sets are missing | Loads the checkpoint and evaluates only the missing sets. |
| Anything else | Trains and evaluates from scratch. |

This lets you stop and restart `notebooks/experiments.ipynb` without losing completed work.

### 2.7 Helper functions

- `normalize_results`: Converts JSON string keys back to integer iteration counts.
- `_read_json`: Reads a JSON file, returning `{}` if it does not exist.
- `load_config`: Reconstructs a `Config` from `config.json` in a run directory, taking the run and checkpoint names from the directory name so renamed folders still resolve cleanly.
