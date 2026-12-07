# Adfonfin: VAE vs. GAN for 64×64 Dog Image Generation

Deep learning course project (COSC 50523) by **Alfonso Rodriguez, Griffin Kuchar and Adam Shirk**.

**Research question.** Does a GAN generate measurably more realistic dog images than a VAE baseline when both are trained on the same dataset, with the same training budget and the same evaluation protocol, as measured by FID (Fréchet Inception Distance)?

**Answer: yes, by a wide margin.** After 200 epochs, using the best-val-FID checkpoint and 10,000 generated samples (lower is better):

| Model | FID vs. train+val | FID vs. test |
|---|---|---|
| VAE (baseline) | 187.20 | 196.38 |
| GAN (DCGAN) | **72.24** | **83.29** |

The VAE plateaued early, around FID ≈ 200 near epoch 60, because its MSE reconstruction loss favours blurry, averaged images. The GAN kept improving for all 200 epochs. The hyperparameter sweeps did not close the gap: the type of model mattered more than its hyperparameters.

---

## Repository layout

```
data/
  setup_data.ipynb        Download, clean, crop, deduplicate and split the three datasets (Colab)
notebook/
  train_gan.ipynb         200-epoch DCGAN training + final FID evaluation (Colab), the run behind the final results
  VAE_training.ipynb      200-epoch VAE training + final FID evaluation (Colab), the run behind the final results
tools/
  train_gan.py            Script version of the GAN notebook with configurable hyperparameters
  train_vae.py            Script version of the VAE notebook with configurable hyperparameters
  sweep_gan.py            One-factor-at-a-time hyperparameter sweep for the GAN
  sweep_vae.py            One-factor-at-a-time hyperparameter sweep for the VAE
  compare_sweep.py        Builds the summary table and FID-per-epoch chart for a sweep
  requirements.txt        Python dependencies (besides PyTorch)
results/
  gan_summary.md, gan_fid_curves.png   GAN sweep results (50 epochs per run)
  vae_summary.md, vae_fid_curves.png   VAE sweep results (50 epochs per run)
docs/
  Adfonfin_Project_Proposal.pdf, Adfonfin_Midterm_Progress.pdf, midterm_report.tex, Adfonfin_Final_Slides.pdf
```

---

## Setup and dependencies

- Python 3.10 or newer
- A CUDA GPU is strongly recommended. The notebooks were run on a Google Colab T4. The scripts fall back to the CPU, but FID is computed every epoch, which is slow without a GPU.

1. Install **PyTorch and torchvision** for your CUDA version, following https://pytorch.org/get-started/locally/.
2. Install the remaining packages:

```bash
pip install -r tools/requirements.txt
```

This installs `pytorch-fid==0.3.0`, `scipy<1.16`, `pandas<3` and `matplotlib`. The first FID computation downloads the InceptionV3 weights automatically.

3. The data preparation notebook also uses `pillow` and `tqdm`. Both come preinstalled on Colab. To run it locally, install them with:

```bash
pip install pillow tqdm
```

---

## Dataset access

We combine three public datasets so the model learns "dog" rather than the quirks of a single dataset:

| Dataset | Approx. size | Notes |
|---|---|---|
| [Tsinghua Dogs (THU-Dogs)](https://cg.cs.tsinghua.edu.cn/ThuDogs/) | ~69,725 RGB photos, 130 breeds | Low-res images + body bounding-box annotations |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | ~4,990 dog photos, 25 dog breeds | Cat breeds are filtered out; trimaps give the pet's box |
| [Mendeley dog dataset](https://data.mendeley.com/datasets/v5j6m8dzhv) | ~1,657 photos, 192 dogs | Center square crop |

The raw data is **not** included in this repo. Each dataset has its own license and terms of use.

### Building the processed dataset

Open [`data/setup_data.ipynb`](data/setup_data.ipynb) in Google Colab (use the badge at the top of the notebook) and run every cell. The notebook:

1. Downloads the archives into `MyDrive/dog-project-data/`. The download URLs are in the notebook's second and third code cells.
2. Collects every image: 77,079 in total.
3. Drops grayscale images (76,779 left) and Tsinghua images that have no body box (76,775 left).
4. Crops a square around the dog:
   - Tsinghua and Oxford: around the bounding box, with 10% padding.
   - Mendeley: a center crop.
   - Crops smaller than 48 px are dropped (76,764 left).
5. Resizes every crop to **64×64** with Lanczos resampling.
6. Removes near-duplicates with an 8×8 average hash, leaving **76,287 images**.
7. Splits the images at random with `default_rng(42)`:

| Split | Images |
|---|---|
| train | 72,473 |
| val | 1,907 (2.5%) |
| test | 1,907 (2.5%) |

The notebook writes two files to `MyDrive/dog-project-data/processed/`:

- `dogs64.npy`: a uint8 array of shape (76287, 64, 64, 3)
- `metadata.csv`: columns `idx, source, path, split`

The training notebooks read these files from Google Drive. **To use the scripts in `tools/`**, copy both files into `data/processed/`, which is their default `--data-dir`:

```
data/processed/dogs64.npy
data/processed/metadata.csv
```

---

## Model configurations

Both models take 64×64 RGB images scaled to [-1, 1] and output images in the same range through a Tanh layer.

### GAN (DCGAN, "frontier" model)

| Component | Configuration |
|---|---|
| Generator | z (100-d) → ConvT 512 (4×4) → 256 → 128 → 64 → 3, with BatchNorm + ReLU, Tanh output |
| Discriminator | Conv 3 → 64 → 128 → 256 → 512 (stride 2), LeakyReLU(0.2), BatchNorm on all but the first layer, final 4×4 conv to 1 logit |
| Init | Conv weights ~ N(0, 0.02); BatchNorm γ ~ N(1, 0.02), β = 0 |
| Loss | D: BCE(D(real), 1) + BCE(D(fake), 0); G: BCE(D(fake), 1) (`BCEWithLogitsLoss`) |
| Optimizer | Adam, lr 2e-4, betas (0.5, 0.999), for both G and D |
| Batch size | 128 |

### VAE (baseline)

| Component | Configuration |
|---|---|
| Encoder | Conv 3 → 32 → 64 → 128 → 256 (4×4, stride 2), BatchNorm + LeakyReLU(0.2), then linear heads for μ and log σ² |
| Latent dim | 128 |
| Decoder | Linear → 256×4×4 → ConvT 128 → 64 → 32 → 3, BatchNorm + ReLU, Tanh output |
| Loss | Sum-MSE reconstruction + β · KL(q(z\|x) ‖ N(0, I)), per image |
| KL weight | β = 1.0, linearly warmed up over the first 5 epochs |
| Optimizer | Adam with a cosine LR schedule from 1e-3 down to 1e-5 |
| Augmentation | Random horizontal flip (p = 0.5) |
| Batch size | 128 |

### Evaluation protocol (shared)

- **Metric:** FID computed with `pytorch-fid` from the 2048-d InceptionV3 pool features. Lower is better. It measures both the realism and the diversity of a set of generated images compared with a set of real ones.
- **During training:** 5,000 generated samples per epoch, scored against the **validation** set. The checkpoint with the lowest val FID is kept.
- **Final evaluation:** load the best checkpoint, generate **10,000** samples, and compute FID against **train+val** and against **test**.
- The models are trained to minimize their own losses, not FID. FID is used only to select checkpoints and to report results.

---

## Reproducing the main results

### A. Final 200-epoch GAN vs. VAE comparison

The results in the table at the top came from the Colab notebooks:

1. Build the processed dataset (see [Dataset access](#dataset-access)).
2. Run [`notebook/train_gan.ipynb`](notebook/train_gan.ipynb) and [`notebook/VAE_training.ipynb`](notebook/VAE_training.ipynb) on a GPU runtime (Runtime → Change runtime type → T4 GPU).
   - Both train for 200 epochs with batch size 128, save checkpoints to `MyDrive/dog-project-data/checkpoints/`, and track val FID.
   - At the end, each reloads its best checkpoint and writes `final_fid.csv` with the train+val and test FID.
   - The VAE notebook computes val FID every 5 epochs. The GAN notebook computes it every epoch.

The same experiment can be run outside Colab with the scripts. They use the same architectures, losses and FID protocol:

```bash
python tools/train_gan.py --run-name gan_200 --epochs 200 --final-eval
```

```bash
python tools/train_vae.py --run-name vae_200 --epochs 200 --final-eval
```

The scripts seed every random number generator (`--seed`, default 0), so their runs are reproducible. Their FID values will be close to the notebook numbers, but not identical.

Useful options:

| Flag | train_gan.py default | train_vae.py default |
|---|---|---|
| `--epochs` | 50 | 50 (also the length of the cosine schedule) |
| `--lr` | 2e-4 | 1e-3 (peak; `--lr-min` 1e-5) |
| `--batch-size` | 128 | 128 |
| `--beta1` / `--beta2` | 0.5 / 0.999 | – |
| `--noise-dim` / `--latent-dim` | 100 | 128 |
| `--kl-beta` / `--kl-warmup` | – | 1.0 / 5 |
| `--no-flip` | – | disables horizontal flips |
| `--fid-samples` | 5000 | 5000 |
| `--final-samples` | 10000 | 10000 |
| `--data-dir` | `data/processed` | `data/processed` |
| `--out-dir` | `runs` | `runs_vae` |

Each run writes the following to `<out-dir>/<run-name>/`:

| File | Contents |
|---|---|
| `config.json` | Hyperparameters of the run |
| `log.csv` | Per-epoch losses, val FID and timings |
| `best.pt` | Weights with the lowest val FID |
| `last.pt` | Full resumable state |
| `samples_epoch_XXX.png` | 8×8 sample grids, every 10 epochs |
| `done.json` | Summary of the run |
| `final_fid.csv` | Final FID scores (only with `--final-eval`) |

Training **resumes automatically** from `last.pt` if you rerun the same command. The FID reference statistics are cached in `<out-dir>/_fid_cache/`.

### B. Hyperparameter sweeps

**Protocol:** change one hyperparameter at a time and train each run for 50 epochs. The baseline is repeated with 3 seeds (0, 1, 2) to measure seed-to-seed noise. A change only counts when it differs from the baseline mean by more than 2 standard deviations.

| Model | Grid (baseline value in bold) | Baseline best val FID | Significance threshold |
|---|---|---|---|
| GAN | lr {1e-4, **2e-4**, 4e-4}; batch {64, **128**, 256}; Adam β1 {0.0, **0.5**, 0.9}; noise dim {64, **100**, 128} | 110.84 ± 3.38 | 6.76 |
| VAE | peak lr {5e-4, **1e-3**, 2e-3}; batch {64, **128**, 256}; latent dim {64, **128**, 256}; KL β {0.5, **1.0**, 2.0}; flip {off, **on**} | 203.67 ± 1.68 | 3.37 |

Run the sweeps. Runs that are already finished are skipped, and unfinished ones resume:

```bash
python tools/sweep_gan.py --seed-repeats 2
```

```bash
python tools/sweep_vae.py --seed-repeats 2
```

Then build the summary tables and FID charts. Each command writes `summary.csv`, `summary.md` and `fid_curves.png` to `<out-dir>/_compare/`:

```bash
python tools/compare_sweep.py --model gan --out-dir runs
```

```bash
python tools/compare_sweep.py --model vae --out-dir runs_vae
```

Other sweep options:

- `--list` prints the plan and the status of each run without training anything.
- `--only <run names>` runs just a subset, for example `--only baseline lr_4e-4`.
- Arguments after `--` are passed through to the training script, for example `-- --data-dir /path/to/processed`.

The committed results are in [`results/gan_summary.md`](results/gan_summary.md), [`results/vae_summary.md`](results/vae_summary.md) and the matching `*_fid_curves.png` charts.

#### Sweep highlights (best val FID at 50 epochs)

| Model | Change | Best val FID | vs. baseline |
|---|---|---|---|
| GAN | lr 2e-4 → 4e-4 | 102.62 | Better |
| GAN | batch 128 → 64 | 103.86 | Slightly better |
| GAN | β1 0.5 → 0.9 | 198.97 | Much worse |
| VAE | latent dim 128 → 256 | 197.13 | Better |
| VAE | latent dim 128 → 64 | 224.28 | Much worse |

All other changes were either worse or within seed noise. See the full tables in `results/`.

---

## Discussion and future work

- The GAN beat the VAE by more than 100 FID points. The GAN's samples vary: some are convincing dogs and some are not. The VAE produced few recognizable dogs.
- Dogs are harder to generate than faces. Pose, framing, body position and breed all vary widely, and the 64×64 resolution limits detail.
- Our compute budget limited how much we could tune and train.
- **Future work:**
  - Retrain the best tuned settings for the full 200 epochs.
  - Train at a higher resolution.
  - Fine-tune a pretrained GAN.

## References

1. D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," ICLR 2014.
2. I. J. Goodfellow et al., "Generative adversarial nets," NeurIPS 2014.
3. M. Heusel et al., "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," NeurIPS 2017.
4. R. Patil, "Training GANs using Google Colaboratory," Towards Data Science, 2018.
5. A. Radford, L. Metz and S. Chintala, "Unsupervised representation learning with deep convolutional generative adversarial networks," ICLR 2016.
6. M. Seitzer, "pytorch-fid: FID score for PyTorch," https://github.com/mseitzer/pytorch-fid, 2020.
