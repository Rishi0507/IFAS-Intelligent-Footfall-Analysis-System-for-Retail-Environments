# Handover: finishing RQ2

Two steps are left:

1. Score all 12 RQ2 models on CUHK, PETA's unseen-camera subset.
2. Put the numbers in the paper and write RQ2's answer.

Everything else is done and committed:

- the 12 training runs and their held-out PETA results (`paper/results/rq2_runs/`, `paper/results/rq2_adaptation.json`);
- RQ1's degraded-image test (`paper/results/rq1_gap.json`).

Allow about 2 hours of GPU time and 1 hour of writing.

## 1. Get the files

**Code.** Clone the repo and work on `main` (or the latest results branch until its PR is merged).

```bash
git clone https://github.com/abhishek-pandey7/IFAS-Intelligent-Footfall-Analysis-System-for-Retail-Environments.git ifas
cd ifas
python -m venv .venv && source .venv/Scripts/activate      # Linux/Mac: .venv/bin/activate
pip install -r requirements.txt
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

Use `cu126` or `cu128` instead of `cu130` if your NVIDIA driver is older. `nvidia-smi` shows the highest CUDA version the driver supports.

**From Abhishek** (by Drive or a pen drive; none of it goes in git):

| Copy to | What | Size |
|---|---|---|
| `outputs/rq2_ckpts/` | 11 trained models, one folder each (`config.json`, `pytorch_model.bin`) | about 3.8 GB |
| `data/PETA/peta_split.csv` | the identity split every run used | small |
| `data/PETA/split_identity_all.csv` | the list of CUHK images with their gender | small |

**PETA images** go in `data/PETA/`, one folder per subset (`3DPeS/`, `CAVIAR4REID/`, `CUHK/`, ...). Get them from the team's Drive copy that the Colab notebooks use, or from the private Kaggle dataset `abhishekpandey77/ifas-peta-private` if Abhishek shares it with you. Only `CUHK/` is read in step 2, but step 1 retrains one model on the other nine subsets.

## 2. Run

```bash
bash scripts/research/finish_rq2.sh              # 6-8 GB GPU
GRAD_ACCUM=2 bash scripts/research/finish_rq2.sh  # 12-16 GB GPU
```

It does four things and logs to `outputs/finish_rq2.log`:

1. Retrains baseline seed 0. Its first run kept no weights, and the other seed-0 models are compared with it. This takes about 30 minutes.
2. Scores every model in `outputs/rq2_ckpts/` on the 4,563 CUHK images, clean and under 17 degradations. This takes about 8 minutes per model.
3. Writes `paper/results/rq2_cuhk.json`.
4. Runs `paper/figures/make_figures.py`, which fills `paper/figures/rq2_numbers.tex`.

If it stops, run it again: finished steps are skipped. If the GPU runs out of memory, double `GRAD_ACCUM`. Each step then uses smaller passes, and the recipe (64 images per step) stays the same.

### On Colab instead (free T4 GPU, about 1 to 1.5 hours)

Put the models, the two CSVs and PETA in one Drive folder, say `MyDrive/ifas_handover/`:

- `rq2_ckpts/`
- `peta_split.csv`
- `split_identity_all.csv`
- PETA, as a zip or a folder

If the folder was shared with you rather than made by you, open it in Drive and choose **Organize → Add shortcut → My Drive** first. Otherwise Colab cannot see it under `MyDrive`. Set `H` below to the shortcut's name. If PETA arrives as a `PETA/` folder that already holds the two CSVs, copy that folder to `data/PETA`.

Choose Runtime → Change runtime type → T4 GPU, then run these cells:

```python
from google.colab import drive; drive.mount('/content/drive')
H = '/content/drive/MyDrive/ifas_handover'
!git clone -q https://github.com/abhishek-pandey7/IFAS-Intelligent-Footfall-Analysis-System-for-Retail-Environments.git /content/ifas
%cd /content/ifas
!pip install -q -r requirements.txt          # keeps Colab's CUDA PyTorch
```

```python
# PETA on the local disk: reading 19,000 small images from Drive is slow.
# Unzip or copy it so that data/PETA/CUHK/, data/PETA/VIPeR/, ... exist.
!mkdir -p data/PETA && cp {H}/peta_split.csv {H}/split_identity_all.csv data/PETA/
!mkdir -p outputs && cp -r {H}/rq2_ckpts outputs/rq2_ckpts
# Results go straight to Drive, so a disconnect loses nothing, and a rerun skips what is done.
!mkdir -p {H}/rq2_cuhk {H}/rq2_retrain
!ln -sfn {H}/rq2_cuhk outputs/rq2_cuhk && ln -sfn {H}/rq2_retrain outputs/rq2_retrain
```

```python
!GRAD_ACCUM=2 bash scripts/research/finish_rq2.sh
!cp paper/results/rq2_cuhk.json paper/figures/rq2_numbers.tex paper/figures/rq2_adaptation.pdf {H}/
```

Keep the tab open: free Colab disconnects an idle session after about 90 minutes. If it disconnects, run all cells again; finished models are skipped. Afterwards, copy `rq2_cuhk.json` into `paper/results/` and `rq2_numbers.tex` into `paper/figures/` of a local clone, and continue with step 3 there. If the baseline retrain gets cut off midway, delete `rq2_retrain/` on Drive before rerunning.

## 3. Write the answers

Build the paper (`cd paper && latexmk -pdf ifas.tex`, or upload `paper/` to Overleaf). Check that Table II has no **??** left. Then write the text at these three places:

- `paper/sections/rq2.tex`, at `% ANSWER`: RQ2's answer, one paragraph.
- `paper/ifas.tex`, at `% FDA sentence`: one sentence in the abstract.
- `paper/sections/conclusion.tex`: one FDA sentence after the degradation sentence.

**How to read Table II.** H2 says each training method raises balanced accuracy on degraded images and on CUHK, significantly in every seed, without lowering it on clean images. In the lower half of the table:

- the number is the mean difference from the baseline;
- "(k of 3)" counts the seeds in which that difference is significant;
- the sign gives the direction.

**Already known, on held-out PETA people:**

| vs. baseline | Clean | Degraded |
|---|---|---|
| Degradation | +0.004, 0 of 3 | **+0.023, 3 of 3** |
| FDA | −0.026, 3 of 3 | −0.026, 3 of 3 |
| FDA + degradation | about −0.018, significant | about −0.004, not significant |

- **Degradation training supports H2 on PETA:** a gain on degraded images in every seed, at no cost on clean ones.
- **FDA rejects it on PETA:** it costs 2 to 3 points everywhere.

The CUHK columns decide the rest:

- Does degradation's gain carry over to unseen cameras?
- Does FDA also lose on CUHK? If so, it adapts to the shop camera at the expense of other cameras. If it gains there, adapting to a CCTV camera helps on CCTV-like cameras even though it costs on PETA's.

Write only what the table shows. Use the macros (`\rqtwo{cuhk/fda/deg-diff}` and so on) rather than typing numbers, so the text and the table always agree.

## 4. Commit

```bash
git checkout -b paper/rq2-answer
git add paper/results/rq2_cuhk.json paper/figures/ paper/sections/ paper/ifas.tex
git commit -m "Score the RQ2 models on CUHK and answer RQ2"
git push -u origin paper/rq2-answer
```

Then open a PR into `main`. Do not commit `outputs/`, `data/` or any footage.
