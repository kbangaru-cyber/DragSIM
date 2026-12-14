# Car surface pressure and friction surrogate

![Predicted pressure on six unseen test cars](viz/pressure_sweep_6cars_web.gif)

*Six DrivAerNet++ test cars the model never saw, one per car configuration. For each configuration the
picture shows the car with the median pressure error, so these are typical predictions, not the best
ones. Predicted Cp is painted from the front of the car to the rear, as the flow passes over it.*

A neural network that stands in for a CFD run on car bodies. Given a car's surface mesh, it predicts the
pressure coefficient Cp and the skin friction (wall shear stress) Cf at every vertex. The flow is
straight-ahead wind at 30 m/s, as in the DrivAerNet++ simulations.

The model has two parts:

- **Encoder:** the VAE encoder of TripoSG, a pretrained 3D shape generator. It is frozen. It turns the car
  surface into 2,048 tokens of 64 numbers each.
- **Decoder:** a 31.9M-parameter transformer trained from scratch. Each surface point reads the tokens and
  gets its Cp and Cf (x, y, z).

The encoder works in the same latent space that TripoSG generates shapes in. The longer goal is inverse
design: steering shape generation toward a target drag with this surrogate.

![Model architecture](figures/architecture_diagram.png)

## Results

Relative L2 error per car over all surface vertices, averaged over the 1,154 official DrivAerNet++ test
cars (lower is better). Other rows are the numbers printed in their papers, not reruns.

| Model | Pressure | WSS | WSS magnitude | Source |
|---|---|---|---|---|
| AB-UPT | 13.79% | 21.49% | 18.26% | AB-UPT paper |
| Transolver | 13.97% | 21.73% | | AB-UPT paper |
| **This model** | **14.92%** | **22.97%** | **19.45%** | `runs/triposg_decoder_v1/test_results.json` |
| GINO | 15.45% | 23.74% | | AB-UPT paper |
| GAOT (full resolution) | 15.7% | | | GAOT paper |

- The model is 1.1 to 1.5 points behind AB-UPT, the best published model on this dataset, and ahead of GINO
  and GAOT.
- AB-UPT also learned from volume flow data, and its test point sets may differ from the ones used here.
- Per-car scores are in `runs/triposg_decoder_v1/test_per_car.csv`.

By simulation type:

| Subset | Pressure | WSS |
|---|---|---|
| Full-car simulations (F_D) | 14.95% | 23.55% |
| Mirrored half-car simulations | 14.89% | 22.35% |

## Does training the encoder help?

A second run trained the TripoSG encoder together with the decoder (encoder at a 10x lower learning rate),
with everything else the same. Its training and validation curves sit on top of the baseline's. At epoch
25 the validation error was 15.37% pressure / 23.20% WSS, against 15.38% / 23.24% for the baseline at the
same epoch. The run was stopped at epoch 25 of 50. Its epoch-23 checkpoint scores 15.80% / 23.75% / 20.10%
on the test set.

![Training and validation curves of both runs](viz/training_curves.png)

**Training the encoder gives no gain.** The limit is more likely the design (2,048 tokens and a single
cross-attention read) than the pretrained encoder weights.

## Speed

Measured on 20 test cars, one car at a time, on an RTX 5080 Laptop GPU (medians, `speed.json`):

| Step | Time |
|---|---|
| Surface sampling of 204,800 points (CPU) | 390 ms |
| Encoder token selection (farthest point sampling in plain PyTorch) | 353 ms |
| Encoder network | 40 ms |
| Decoder tokens | 7 ms |
| Decoder on 10k points | 6 ms |
| Decoder on all vertices (about 436k) | 314 ms |

- The network alone (encoder and decoder, 10k points) takes about 49 ms.
- Token selection was slow because it ran as a Python loop at the time. With `torch_cluster`, which
  the current code uses, it takes about 25 ms for a batch of 8 cars.
- CarBench (arXiv 2512.07847, Table 1) gives 28 to 41 ms for AB-UPT, the Transolver family and TripNet, on an
  A100 at 10k points.

![Accuracy and speed against CarBench models](viz/accuracy_speed.png)

*CarBench scores pressure on 10k points per car, so its numbers are only close to the all-vertex scoring
used here.*

## A shape that is not a car

![Predicted pressure on a dragon mesh](viz/aztec_dragon_pressure_sweep.gif)

A dragon mesh was turned to face the wind and scaled to a car's height (1.4 m), then run through the same
model (`scripts/predict_mesh.py`). The model predicts an almost flat Cp of about -0.24, close to the
training mean of -0.21. Surfaces facing the wind get a mean Cp of -0.23, where the physics says about +1.
**The model does not generalize beyond cars.** The same code path on a test car gives a normal error
(15.1% pressure), so the flat result is not a pipeline bug.

## Data

The data is DrivAerNet++ (arXiv 2406.09624, Harvard Dataverse DOI 10.7910/DVN/K7PWNJ): car CFD
simulations with surface pressure and wall shear stress. 8,128 cars were converted and cleaned.

![One car: input mesh, pressure and skin friction](figures/dataset_sample.png)

**Conversion.** Each car's pressure and wall shear stress files were read straight from the zips and
merged into one file per car. The two files list the same points in a different order, so points were
matched one to one by position (within 1e-5 m), and the face sets were checked to be identical.
E_S_WWC_WM_485 is skipped: its friction file lacks the front wheels.

**Cleaning** (`scripts/clean_data.py`):

1. **Mirrored half-car simulations.** The E_S, F_S and N_S sets (4,164 cars) are a simulated y < 0 half
   mirrored to y > 0. The mirroring copied the sideways friction tau_y without flipping its sign. Fixed by
   negating tau_y where y > 0. These cars are marked `wss_y_flipped = 1` in the manifest. Relative L2
   scores are the same on original and cleaned labels, because the flip acts on prediction and target alike.
2. **Face winding.** All faces were rewound to point outward. One half of the mirrored cars had been wound
   the other way.
3. **Pressure** is left unchanged. Side-mirror tips carry real spikes, down to Cp = -61 on a few vertices.

**Conventions.** x runs along the car with the front at small x, y across, z up with the ground at z = 0.
Flow goes in +x. Cp = pressure / 450 and Cf = wss / 450 (kinematic pressure, q = 0.5 x 30²).

**Splits** are the official ones: 5,816 train, 1,148 validation, 1,154 test cars.

## Training

- **Encoder input:** 204,800 surface points with outward normals, sampled by area. All cars share one
  transform into the TripoSG box, so size differences between cars are kept.
- **Decoder:** token embedding, then 8 self-attention blocks over the tokens; each surface point gets a
  Fourier embedding of its position and reads the tokens through 2 cross-attention blocks. Points never
  see each other.
- **Loss:** MSE on pressure plus MSE on the 3 friction components, in normalized units.
- **Batch:** 8 cars per step, 16,384 random vertices per car.
- **Optimizer:** AdamW, learning rate 3e-4, weight decay 0.05, 5% warmup then cosine decay, 50 epochs.
- **Cost:** about 7 hours on an RTX 5080 Laptop GPU (16 GB). The best checkpoint is epoch 48.

![Training flow](figures/training_flowchart.png)

## What is in this repo

| Path | What it is |
|---|---|
| `scripts/convert_pressure.py`, `add_wss.py`, `clean_data.py` | build the cleaned per-car files from the DrivAerNet++ zips |
| `scripts/encode_triposg.py` | runs the frozen TripoSG encoder over every car |
| `scripts/train_triposg_decoder.py` | the decoder: training and test scoring |
| `scripts/train_triposg_finetune.py` | the run that also trains the encoder |
| `scripts/predict_mesh.py` | runs the trained model on any closed mesh (no ground truth) |
| `scripts/render_prediction_gif.py`, `plot_*.py`, `benchmark_speed.py` | pictures, charts and speed test |
| `data/splits/` | official train / validation / test car lists |
| `data/surface_fields/` | manifest, per-car checks and the normalization statistics (`prep_info.json`) |
| `data/triposg_box.json` | the shared transform into the TripoSG box |
| `runs/triposg_decoder_v1/` | the trained baseline: settings, logs, metrics, test results, speed |
| `runs/triposg_finetune_v1/` | the run that also trains the encoder: settings, logs, metrics, test results |
| `viz/`, `figures/` | the pictures in this README |

The trained weights and the car data are not included.

## How to run

You need:

- Python with CUDA PyTorch, `torch_cluster`, numpy, scipy, matplotlib, Pillow and trimesh.
- The TripoSG code (https://github.com/VAST-AI-Research/TripoSG) and its weights
  (https://huggingface.co/VAST-AI/TripoSG).
- The DrivAerNet++ pressure and wall shear stress zips.

Set the paths at the top of `scripts/encode_triposg.py` (`TRIPOSG_CODE`, `TRIPOSG_WEIGHTS`) and
`scripts/train_triposg_decoder.py` (`CARS`, `LATENTS`, `BOX`). Then:

```
python -I scripts/convert_pressure.py <car_dir> <pressure zip> [...]
python -I scripts/add_wss.py <car_dir> <wss zip> [...] --skip E_S_WWC_WM_485
python -I scripts/clean_data.py <car_dir> data/splits
python -I scripts/encode_triposg.py encode <car_dir> <latent_dir> --frame yup
python -I scripts/train_triposg_decoder.py train runs/<name> [--epochs 50]
python -I scripts/train_triposg_decoder.py test  runs/<name>
python -I scripts/predict_mesh.py runs/<name> <mesh.stl> <out.npz> --yaw DEG
python -I scripts/render_prediction_gif.py runs/<name> --grid 2x3 --turntable 6
```

## References

- DrivAerNet++: arXiv 2406.09624, https://github.com/Mohamedelrefaie/DrivAerNet
- TripoSG: arXiv 2502.06608, https://github.com/VAST-AI-Research/TripoSG
- AB-UPT: arXiv 2502.09692
- GAOT: arXiv 2505.18781
- CarBench: arXiv 2512.07847

## License

The code is MIT licensed (see `LICENSE`). DrivAerNet++ is released under CC BY-NC 4.0 (non-commercial use
only). The files in `data/`, the per-car results and the pictures of cars come from it. TripoSG's code and
weights are MIT licensed.
