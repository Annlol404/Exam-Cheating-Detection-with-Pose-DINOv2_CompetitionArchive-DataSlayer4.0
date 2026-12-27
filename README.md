# Exam-Cheating-Detection-with-Pose-DINOv2_CompetitionArchive-DataSlayer4.0
My entry for Data Slayer 4.0: Exam Cheating Detection, Machine Learning competition on kaggle. the finale leaderboard result may be not too good, but i deserve to be my on my learning journey to-go! Nice try!


## The challenge

Each test sample is **30 frames (one second)** of an exam-taker filmed from either the front or the side. The model has to say whether that second looks **normal** (0) or like **cheating** (1). Scoring is **macro F1**.

| Normal | Cheating |
|---|---|
| Writing answers, thinking, looking around, checking a smartwatch | Looking under the desk, reading hidden notes, repeatedly peeking, using a smartwatch |

The training set has 26 people × 16 full videos (about 16 seconds each). The test set has 1,515 one-second clips from 6 people the model has never seen.

## The plot twist

**A "cheating" video isn't cheating the whole time.**

The organizers' FAQ said each clip is labeled by the *dominant behavior in its 30 frames*. So I watched the training videos and noticed the pattern: **work normally → cheat → go back to working**.

I then hand-annotated when the cheating starts and stops in all **208 cheating videos**, and found that:

- only **~31% of each "cheat" video** actually shows cheating;
- only **~14% of all one-second clips** really count as cheating.

My first baseline had labeled every second of a cheat video as cheating. In other words, I'd been teaching the model that *writing* means *cheating*. Oops.

## How it works

| Notebook | What it does |
|---|---|
| `01_baseline_dinov2` | Cuts training videos into 30-frame clips, processed the same way as the test frames (640×360 JPEG). Embeds every frame with a frozen **DINOv2-small**, summarizes each clip over time (mean, spread, frame-to-frame change), then trains a logistic regression. |
| `02_anotasi_manual` | A small annotation tool inside the notebook: a contact sheet every 0.5 s plus a motion graph. Front-camera labels are copied to the side camera by **lining up the two motion signals**, then I check and fix each one by hand. |
| `03_train_anotasi` | Turns the annotations into per-clip labels (a clip is "cheating" if more than half its frames are). Compares labeling schemes and per-clip vs per-frame models, all trained on the GPU with PyTorch. |
| `04_ekstraksi_pose_crop` | Runs **YOLO11-pose** (17 body keypoints) and DINOv2 on a **336×336 crop around the person**, so hands and wrists are big enough to matter. It picks up where it left off if the session dies, and runs on Kaggle, Colab, or a laptop. |
| `05_model_pose_temporal` | Builds 52 pose features (head direction and how often it turns, wrist positions and distances, keypoint visibility), adds the crop and full-frame embeddings, and trains **LightGBM per clip, LightGBM per frame, a small temporal 1D-CNN, and logistic regression**. The ensemble is picked from out-of-fold predictions. |

Validation is **GroupKFold by person**. Splitting clips randomly would leak almost identical neighboring clips into validation and produce scores that look great but mean nothing.

## The score journey

| Step | CV (macro F1) | Public LB |
|---|---|---|
| Baseline, whole video = one label | 0.563* | 0.528 |
| Labels from my annotations (10 people), full-frame DINOv2 | 0.695 | 0.581 |
| + pose and person-crop features, ensemble | 0.805 | 0.609 |
| + annotations for all 26 people | 0.791 | 0.614 |
| + threshold lowered from 0.34 to 0.20 | — | **0.702** |

\* Measured against whole-video labels, so not directly comparable with the other rows.

The last two rows were the real lesson. Cross-validation kept improving while the leaderboard barely moved. Even my *worst* held-out person in CV (F1 0.64) beat the leaderboard score. That pointed to something **systematic**, not just "new faces in the test set". One experiment that only changed the threshold jumped the score by 0.09. My model was being too shy about calling cheating, compared with how the organizers labeled it.

## What I learned

1. **Read the rules and the FAQ before writing code.** My first notebook broke two rules: it used only 15 of the 30 test frames, and it peeked at test files to estimate JPEG quality. The FAQ was also where the per-second labeling clue came from.
2. **Better labels beat a fancier model.** Hand-annotating 208 videos gave the biggest CV jump of the whole project.
3. **When CV and the leaderboard stop moving together, stop tuning the model.** Look for what's different about how the score is measured.
4. **Run experiments that answer one question.** A single submission designed to test a hypothesis taught me more than several random tries.
5. **The boring problems ate a lot of time:**
   - OpenCV plus a forked `DataLoader` can **silently deadlock**. The fix is `cv2.setNumThreads(0)`.
   - `input()` doesn't show up in Colab after `clear_output`.
   - Half-downloaded zip files.
   - Running out of Colab GPU time, and getting my Kaggle account phone-verified.

## Playing fair

- All 30 frames of every test clip are used, and each clip is predicted on its own.
- Test data is used for inference only. No test-set analysis, normalization, or pseudo-labeling.
- All annotation was done **by me, by hand**, with no AI or vision-language models, as the rules require.
- The dataset contains real people's faces and is confidential, so **this repo includes no data, frames, or features derived from it**.

## Running it

The competition data isn't included. The notebooks run in order, 01 → 05, on Kaggle (GPU + internet on) or Google Colab (T4). Each step saves artifacts (`train_emb.pkl`, `anotasi_cheat.csv`, `feat_v2/`) that the next one finds automatically.

**Stack:** Python · PyTorch · Hugging Face Transformers (DINOv2) · Ultralytics YOLO11-pose · OpenCV · LightGBM · scikit-learn · Kaggle & Google Colab

## If I did it again

- Read the FAQ on day one, not day eleven.
- Test the label convention and the threshold on the leaderboard **much** earlier, before spending hours on fancier features.
- Add compression and color augmentation from the start, so the image features hold up better if the test frames were produced differently from my training frames.

---
