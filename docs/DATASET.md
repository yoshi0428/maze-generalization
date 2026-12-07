# Maze Dataset

This document describes the maze data format and the code that generates it. The data pipeline lives in three places:

| File | Contents |
| --- | --- |
| [src/generators/](../src/generators/) | Maze generation algorithms and wall removal. |
| [src/dataset.py](../src/dataset.py) | PyTorch dataset, target generation, and data splits. |
| [src/runner.py](../src/runner.py) | Training data, evaluation sets, and per-run caching. |

For visual examples of the generated mazes, see `notebooks/dataset_generation_ex.ipynb`.

## 1. Maze format

A maze has an odd size `N` (such as 15, 63, or 127) and is stored as a `uint8` NumPy array:

- The array has shape `(N + 2, N + 2)`, which includes a 1-pixel outer wall around the maze.
- `1` (`PASSAGE`) marks an open pixel; `0` (`WALL`) marks a wall.

Cells sit at odd `(row, col)` coordinates, giving `(N + 1) / 2` × `(N + 1) / 2` cells in total. Adjacent cells are separated by a single pixel—if that pixel is open, there is a passage between them.

For example, a size-15 maze is a 17 × 17 grid containing 8 × 8 cells.

## 2. Generators

### 2.1 Available generators

Every generator produces a *perfect* maze: there are no loops, and there is a unique path between any two cells.

| Code name | Algorithm | Default role |
| --- | --- | --- |
| `dfs` | Depth-first search (recursive backtracker) | Training |
| `prim` | Prim's algorithm | Training |
| `kruskal` | Kruskal's algorithm | Training |
| `eller` | Eller's algorithm | Test |
| `wilson` | Wilson's algorithm | Test |
| `hunt_and_kill` | Hunt-and-kill | Test |
| `recursive_division` | Recursive division | Test |
| `sidewinder` | Sidewinder | Test |
| `aldous_broder` | Aldous-Broder | Unused |

Each algorithm produces distinct structural patterns—some carve long, winding corridors, while others create many short dead ends. Holding out separate generators for testing checks whether a model has learned a general solving algorithm rather than memorizing the bias of a particular generator.

### 2.2 Using a generator

```python
from generators import get_generator

maze = get_generator("dfs")(15, rng)   # rng is a numpy.random.Generator
```

`get_generator` looks up a generator by name and raises a `ValueError` listing the available names if it is not found. Generators only accept odd sizes `>= 1` and raise a `ValueError` otherwise.

### 2.3 Adding a generator

1. Create a new module in `src/generators/`.
2. Subclass `MazeGenerator`.
3. Give the subclass a unique `name`.
4. Implement `_carve` to open passages in the grid (the `carve` helper opens two cells along with the pixel between them).
5. Register the class in `GENERATORS` in `src/generators/__init__.py`.

### 2.4 Wall removal (`remove_walls`)

`remove_walls` introduces loops into a perfect maze by opening a fraction of the walls between cells. It returns a new array without modifying the input.

Only walls directly between two adjacent cells are candidates for removal—wall intersections and the outer border are never opened. This creates loops rather than large open rooms. Because wall removal only opens pixels, any existing path from start to exit remains connected.

## 3. Sample format

Each sample is a `(input, target)` pair of float tensors, where `H = W = N + 2`:

| Tensor | Shape | Contents |
| --- | --- | --- |
| `input` | `(3, H, W)` | Channel 0: maze (`1` = passage, `0` = wall). Channel 1: start (one-hot). Channel 2: exit (one-hot). |
| `target` | `(1, H, W)` | `1` on every pixel belonging to a shortest path from start to exit (inclusive). |

Batches from a `DataLoader` prepend the batch dimension `B`.

### 3.1 Start and exit

`random_endpoints` samples two distinct cells uniformly at random (never the intermediate pixels between cells). Endpoints are chosen before wall removal, so the same maze keeps the same start and exit with or without loops.

### 3.2 Target (`shortest_path`)

`shortest_path` builds the target mask using two breadth-first searches—one from the start and one from the exit. A pixel lies on a shortest path if and only if:

```
distance(start, pixel) + distance(pixel, exit) = distance(start, exit)
```

In a perfect maze, there is only one shortest path. In a maze with loops, multiple shortest paths can tie in length; the target marks all of them so that the label depends solely on the maze geometry and not on BFS traversal order.

### 3.3 Checking a prediction (`is_shortest_path`)

`is_shortest_path` validates a predicted path mask. A prediction passes if either:

- It matches the full target mask, or
- It traces a single shortest path (every pixel is a passage, it connects start to exit, and it contains no extraneous pixels).

This is intended for solvers that output a single path, such as a BFS or A* baseline. The neural models in this repository are evaluated against the full target.

## 4. The dataset class (`MazeDataset`)

### 4.1 Parameters

| Parameter | Description |
| --- | --- |
| `generators` | List of unique generator names. |
| `size` | Odd maze size `N` (`>= 3`). |
| `num_samples` | Number of mazes in the dataset. |
| `seed` | Base random seed. |
| `wall_removal` | Fraction of walls to open. `0` produces perfect mazes; a `(min, max)` tuple draws a random fraction per maze so a single dataset can mix perfect and looped mazes. |
| `exclude_generators` | Generator names forbidden from appearing in `generators` (any overlap raises a `ValueError`). |

### 4.2 On-the-fly generation

`MazeDataset` does not store mazes in memory or on disk—it generates each sample on demand. Sample `i` is built with:

- Generator `generators[i % len(generators)]`, balancing generators evenly (within at most one sample).
- An RNG seeded with `(seed, i)`, making sample `i` deterministic.

This keeps datasets reproducible from their parameters alone and avoids shared state across `DataLoader` workers.

### 4.3 Methods and properties

| Name | Description |
| --- | --- |
| `len(ds)` | Number of mazes. |
| `ds[i]` | Sample `i` as `(input, target)`. |
| `ds.generate(i)` | Raw `(maze, start, exit)` NumPy data for sample `i`, useful for inspection and plotting. |
| `ds.generator_index(i)` | Index of the generator used for sample `i`. |
| `ds.labels` | Generator index for every sample, aligned with `ds.generator_names`. |

## 5. Helper functions in `dataset.py`

### 5.1 `make_train_dataset`

Builds a training `MazeDataset`. Defaults to `dfs`, `prim`, and `kruskal`, though you can also pass a single generator name (e.g. `"dfs"`).

### 5.2 `make_test_datasets`

Builds one test dataset per maze size and returns a `{size: dataset}` dictionary:

- Passes `train_generators` as `exclude_generators` so test and training generators cannot overlap.
- Seeds each size independently using `seed * 1_000_003 + size` so mazes across sizes are uncorrelated.
- Uses a separate dataset per size because every tensor in a batch must have the same spatial dimensions.

### 5.3 `stratified_split`

Splits a dataset into training and validation subsets independently for each generator, preserving the generator mix in both splits. `val_fraction` must satisfy `0 < val_fraction < 1`.

## 6. Per-run data management (`runner.py`)

### 6.1 `materialize`

`materialize` generates all samples of a dataset once and stores them in memory as a `TensorDataset`:

- Tensors are stored as `uint8` instead of float, cutting memory usage by 4× (the training loop casts each batch to float).
- Up to 8 `DataLoader` workers generate mazes in parallel.
- Workers are initialized before the progress bar is shown, avoiding a Jupyter issue where starting the progress bar first can hang worker spawning.

Without `materialize`, every epoch would regenerate every maze and rerun BFS from scratch, which is a major bottleneck.

### 6.2 Training data (`training_data`)

`training_data` prepares the training and validation sets for a `Config`:

1. Builds the dataset with `make_train_dataset`.
2. Splits it with `stratified_split`.
3. Materializes both splits with `materialize`.

The result of the most recent call is cached via `lru_cache`, so consecutive runs with the same data settings—such as Optuna trials—skip regeneration. The cache key depends on `train_generators`, `train_size`, `n_train`, `train_wr`, `val_fraction`, and `seed`.

### 6.3 Evaluation data

Evaluation uses two types of datasets:

| Type | Function | Generators | Seed |
| --- | --- | --- | --- |
| Extrapolation | `_extrap_dataset` | Training generators | `10,000 + seed` |
| Test | `_test_dataset` | Test generators | `seed + 1`, then the formula in 5.2 |

Extrapolation sets contain larger mazes from the training generators. Keeping them separate from the held-out test generators lets you tune hyperparameters on size generalization without leaking test performance.

### 6.4 Evaluation set registry (`eval_sets`)

`eval_sets` returns a dictionary describing all evaluation sets for a `Config`, where each entry has the form:

```
result key: (dataset_factory, num_mazes, batch_size)
```

Keys follow two conventions:

| Key | Contents | `Config` setting |
| --- | --- | --- |
| `extrap/<size>` | Extrapolation mazes of the given size. | `extrap_sizes` |
| `<wall_removal>/<size>` | Test mazes of the given size and wall-removal fraction. | `test_sizes`, `test_wr` |

Both `extrap_sizes` and `test_sizes` map `{size: (num_mazes, batch_size)}`.

Loop test sets are only created up to `loop_test_max_size` (default 127), since larger loop evaluations are slow and current models solve almost none of them.

Because `eval_sets` returns factory functions rather than prebuilt datasets, any set that already has saved results is skipped without generating its mazes.
