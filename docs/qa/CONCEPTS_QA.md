# Conceptual Q&A

Plain-language questions and answers about the project. Format and rules are in
[../DOCUMENTATION_GUIDE.md](../DOCUMENTATION_GUIDE.md) §3. Results quoted here are validation results (models trained on clean images, and the scratch CNN
trained on all SNR levels) unless an entry says "test"; the two chosen models were evaluated once on
the test set on 2026-12-10 (see "What did the test set show?" in Part 6).

All entries below are **drafts** and need review by a teammate.

---

## Part 1 — The problem

### Q: What is this project about, in one breath?

**Short answer:** We teach a neural network to look at a picture of radio activity and say whether it
contains a signal from a known drone remote-control system or only Wi-Fi/Bluetooth background.

**Explanation:** Drones and their controllers talk to each other by radio. A radio receiver can record
that traffic, and the recording can be drawn as an image called a spectrogram. Different radio systems
leave different visual patterns. Our classifier looks at one such image and outputs "drone RF present"
or "background only".

**In our project:** Binary image classification on the Zenodo dataset *Drone RF Emissions in
Spectrograms*. See PROJECT_PLAN.md §1.

**Follow-up you might get:** *Can it find where the drone is?* No. It only says whether a drone-type
signal is in the image. It gives no direction, distance or location.

*Status: draft · Evidence: n/a*

### Q: Is this radar?

**Short answer:** No. Radar sends out its own signal and listens for the echo. We only listen to
signals the drone system itself transmits.

**Explanation:** Radar is active: transmit, wait, measure the reflection. Our data is passive: a
receiver recorded the radio link between controller and drone. The physics, the data and the
conclusions are different, so the two must not be mixed.

**In our project:** RF emissions only. An earlier radar-based idea was dropped.

**Follow-up you might get:** *Why does that matter for the results?* A radar system could see a drone
that is radio-silent. Our approach cannot; it depends on the drone system transmitting.

*Status: draft · Evidence: CLAIMED (dataset README)*

### Q: What is a spectrogram, and what does one pixel mean?

**Short answer:** A spectrogram is a picture of how much radio energy there is at each frequency at
each moment. A brighter pixel means more signal power at that time and frequency.

**Explanation:** Think of sheet music: one direction is time, the other is pitch, and marks show which
notes sound when. A spectrogram does the same for radio. The recording is cut into short slices, a
Fourier transform works out which frequencies are present in each slice, and the results are placed
side by side. Brightness is on a logarithmic (decibel) scale so that weak and strong signals are both
visible in one image.

**In our project:** Each image is a 640×640 grayscale PNG (CLAIMED by the README; we measure it after
extraction). The README does not say which image axis is time and which is frequency, so we do not
label axes until the paper confirms it.

**Follow-up you might get:** *So is this really a computer-vision problem?* The input is an image and
the model is a CNN, but the pixels come from signal processing, not a camera. We are asking the
professor to confirm this counts.

*Status: draft · Evidence: CLAIMED / UNKNOWN (axes)*

### Q: What are I/Q samples?

**Short answer:** They are the raw numbers a radio receiver records: two values per instant that
together capture both the strength and the phase of the radio wave.

**Explanation:** A single number per instant would tell you how strong the wave is but not where it is
in its cycle. Recording two components, "in-phase" (I) and "quadrature" (Q), keeps both. That complete
description is what allows the Fourier transform to compute a spectrogram.

**In our project:** We never touch I/Q data. The authors converted it to spectrogram images, and added
noise at the I/Q stage. We work only with the finished PNGs.

*Status: draft · Evidence: CLAIMED*

---

## Part 2 — The data

### Q: The dataset is 101 GB. Doesn't that mean we have a huge number of examples?

**Short answer:** No. Most of that size is the same recordings repeated 26 times with different
amounts of artificial noise.

**Explanation:** Imagine photographing 100 different dogs, then making 26 copies of each photo with
increasing amounts of fog. You have 2,600 files but still only 100 dogs. For judging whether a model
generalizes, the number of *different* originals is what counts.

**In our project:** 333,164 images come from 12,814 source samples, each at exactly 26 noise levels
(VERIFIED, DATASET_AUDIT.md). All our tables report "independent source samples" separately from
"images".

**Follow-up you might get:** *Are the noise copies useless, then?* No. They are valuable for training
a noise-robust model and for testing how performance falls as noise rises. They just do not count as
extra independent evidence.

*Status: draft · Evidence: VERIFIED*

### Q: Why can't we just shuffle all the images and split them 70/15/15?

**Short answer:** Because noise copies of the same recording would land in both training and test,
and the model would be tested on things it has effectively already seen.

**Explanation:** This is called data leakage. If the +20 dB version of a recording is in training and
the +18 dB version is in the test set, the test is close to an open-book exam with the answer key.
The score would look excellent and mean very little. The fix is to split by *group*: decide for each
source sample which split it belongs to, and send every version of it there.

**In our project:** `splits.py` assigns a split per group, an automated test fails if any group
appears in two splits, and the split file is frozen with a hash. See PROJECT_PLAN.md §4.8.

**Follow-up you might get:** *Is grouping by sample enough?* Possibly not. If several samples were cut
from one long recording, neighbouring samples are also related. We may not be able to recover that
from the filenames, so we keep neighbouring IDs together and state the remaining risk.

*Status: draft · Evidence: design decision*

### Q: What is SNR, and what does "noise was added at −30 dB to +20 dB" mean?

**Short answer:** SNR is signal-to-noise ratio: how strong the signal is compared with the noise.
High SNR means a clean signal; a negative SNR in decibels means the noise is stronger than the signal.

**Explanation:** Decibels are a logarithmic scale. Every +10 dB is ten times more signal power
relative to noise. At +20 dB the signal has 100 times the noise power; at 0 dB they are equal; at
−30 dB the noise is 1,000 times stronger. AWGN (additive white Gaussian noise) is the standard model
of random receiver noise: it is added on top of the signal, it is spread evenly over all frequencies,
and its values follow a bell curve.

**In our project:** The authors made 26 versions of each sample, from −30 to +20 dB in 2 dB steps, by
adding noise to the raw I/Q data before making the image (CLAIMED). We use these to plot accuracy
against SNR.

**Follow-up you might get:** *Is adding random noise to the pixels the same thing?* No. Their noise
went through the same signal processing as the signal. Noise added to a finished image behaves
differently, so if we try it we call it "pixel noise".

*Status: draft · Evidence: CLAIMED*

### Q: The dataset has bounding boxes. Why aren't we doing object detection?

**Short answer:** The assignment asks for an image classifier built from scratch and a pretrained
comparison. We use the boxes only to decide the yes/no label for each image.

**Explanation:** The authors trained a YOLO detector that draws a rectangle around each signal burst.
We ask a simpler question: is there any drone burst in this image at all? An image with at least one
box is "drone"; a background recording with no boxes is "background".

**In our project:** Labeling rules are in PROJECT_PLAN.md §4.6. Because our task differs, the paper's
detection score (mAP) cannot be compared with our accuracy or F1.

**Follow-up you might get:** *Are the boxes reliable?* They were produced automatically by an
energy-based procedure, not drawn by people. We already saw drone-tagged files with no boxes at all
(VERIFIED in a small probe), so we treat those as uncertain and set them aside.

*Status: draft · Evidence: VERIFIED (empty drone-tagged labels exist), CLAIMED (annotation method)*

### Q: What does "quarantine" mean and why not just delete bad files?

**Short answer:** Quarantine means we set an image aside with a written reason instead of using it or
quietly discarding it.

**Explanation:** If a drone-tagged image has no boxes, we do not know whether the drone signal is
absent, too weak to see, or missed by the automatic annotator. Calling it "drone" or "background"
would both be guesses. Keeping a list with reasons lets us report how many there are and check whether
they cluster in one class or at low SNR.

**In our project:** The manifest has `binary_label = quarantine` and a `quarantine_reason` column.

*Status: draft · Evidence: design decision*

---

## Part 3 — The hard questions

### Q: Isn't your model just learning which room the recording was made in?

**Short answer:** It might be, and we cannot fully rule it out with this dataset. We measure how
likely it is and report it.

**Explanation:** Drone signals were recorded in an anechoic chamber (a room built to have no echoes or
outside signals). Background was recorded in a university building. So every drone image comes from
one environment and every background image from another. A model could separate them using the
general look of the recording rather than the drone signal. This is called a confound.

**In our project:** We tested this, and at high SNR the answer is largely yes. A baseline using only
39 brightness numbers classified every clean validation image correctly, and when we painted over
every drone burst the CNN still said "drone" for 98.8% of drone images. Background images are simply
brighter than drone images at high SNR. Between about −10 and −4 dB the picture changes: there the
CNN finds more drone images than the brightness baseline, and hiding the bursts removes most of its
detections. When we trained the CNN on images at all noise levels instead, it reached 0.962 accuracy against
0.911 for the brightness baseline trained the same way, and hiding the bursts cut its drone detections
by more than half. So a model trained that way does respond to the drone signal, although most of the
separation is still available from brightness-type statistics. (Validation data; `docs/RESULTS.md`.)

**Follow-up you might get:** *Then what is your result worth?* It shows how well these methods
separate these recordings and how the two models compare under noise. It does not show that the system
would work on drone signals recorded in a real, busy radio environment.

*Status: draft · Evidence: CLAIMED (recording locations); VERIFIED on validation data for run A1*

### Q: Why build a simple baseline when we have neural networks?

**Short answer:** A baseline tells us whether the neural network is doing anything clever.

**Explanation:** If always guessing the majority class already gives 70% accuracy, a CNN at 72% is
not impressive. If a three-number brightness rule reaches 99%, a CNN at 99% has not proved it learned
signal patterns. Baselines put the headline number in context.

**In our project:** Run A0. On clean validation images (SNR 10–20 dB): always guessing "drone" gives
0.651 accuracy, one brightness number gives 0.825, 39 brightness numbers give 1.000, and our scratch
CNN gives 0.997. Without the baseline we would have presented 0.997 as a success; with it, we know
the clean-image task is trivial on this dataset (`docs/RESULTS.md`).

*Status: draft · Evidence: n/a*

### Q: Why two models, and what do "from scratch" and "pretrained" mean?

**Short answer:** "From scratch" starts with random weights and learns only from our data.
"Pretrained" starts with weights already learned on a large photo collection (ImageNet) and adapts
them. The assignment requires both, and comparing them is our research question.

**Explanation:** A pretrained network already knows how to find edges, textures and shapes in photos.
Reusing that is called transfer learning and usually helps when data is limited. Spectrograms are not
photos, though, so whether it helps here is something we have to measure rather than assume.

**In our project:** Model A is our own four-stage CNN. Model B is ResNet18 with ImageNet weights, with
the grayscale image copied into three channels. Both use the same split and evaluation.

**What we found so far (validation only):** on clean images both score essentially 100%, as does a
trivial brightness baseline, so that comparison is uninformative. On noisy images, after training on
clean images only, ResNet18 was not better than the scratch CNN (0.675 against 0.713 accuracy, with
overlapping uncertainty). So far we have no evidence that ImageNet pretraining helps here
(`docs/RESULTS.md`).

**Follow-up you might get:** *If ResNet18 wins, is that because of pretraining or because it is a
bigger network?* Fair point; the comparison changes two things at once. An optional run of ResNet18
with random weights would separate the two effects.

*Status: draft · Evidence: VERIFIED on validation data (runs A1, B1)*

### Q: How did you use AI tools, and do you understand the code?

**Short answer:** AI assistance is permitted for this assignment. We used it to help plan, write and
document code, and each of us is responsible for understanding and explaining what we submit.

**In our project:** Every pull request requires that the author can explain the change, and every Q&A
entry is reviewed by a teammate who did not write that part. See DOCUMENTATION_GUIDE.md §6–7.

*Status: draft*

---

## Part 4 — How the models work

### Q: What does a convolution layer actually do?

**Short answer:** It slides a small grid of numbers (a filter) over the image and, at each position,
measures how well the patch under it matches the filter's pattern.

**Explanation:** Think of a stencil shaped like a short vertical line. Slide it across the picture;
wherever a vertical line sits under it, the response is large. A layer has many such filters, and the
network learns their numbers during training instead of us designing them. Early layers end up with
simple detectors (edges, blobs); later layers combine those into larger patterns such as "several
thin bursts in a row".

**In our project:** `ScratchCNN` has four stages. Each uses 3×3 filters: 32 in the first stage, then
64, 128 and 256 (`src/drone_rf/models.py`).

**Follow-up you might get:** *Why 3×3?* Two stacked 3×3 layers see a 5×5 area with fewer weights than
one 5×5 layer, and it is the standard choice.

*Status: draft*

### Q: What is pooling and why do we halve the image four times?

**Short answer:** Max pooling keeps the strongest response in each 2×2 block, shrinking the image by
half per side. It makes the network cheaper and less sensitive to exactly where a pattern is.

**Explanation:** After detecting "there is a burst edge around here", the exact pixel rarely matters.
Pooling throws away that precision. Each halving also lets the next layer's 3×3 filters cover a
larger part of the original image.

**In our project:** 224 → 112 → 56 → 28 → 14 pixels per side. A final *global average pooling* turns
the 14×14 map of 256 features into 256 numbers, so a burst contributes wherever it appears.

**Follow-up you might get:** *Could pooling erase very thin bursts?* Max pooling keeps the strongest
value, so thin bright bursts survive. The larger risk is the earlier resize from 640 to 224 pixels,
which averages a burst only a few pixels wide with its surroundings. Testing a larger input size is a
planned ablation.

*Status: draft*

### Q: What are batch normalization and dropout for?

**Short answer:** Batch normalization keeps the numbers flowing through the network in a steady
range so training is stable. Dropout randomly switches off some features during training so the
network cannot rely on any single one.

**In our project:** Batch norm follows every convolution. Dropout (30%) sits just before the final
layer. Both behave differently in training and evaluation, which is why the code calls
`model.train()` and `model.eval()`. When the ResNet backbone is frozen we also keep its batch-norm
statistics fixed.

*Status: draft*

### Q: How does the network learn? What are the loss, gradients and AdamW?

**Short answer:** The loss is a number saying how wrong the predictions are. Gradients say how to
nudge each weight to reduce it. The optimizer (AdamW) applies those nudges, a small step at a time.

**Explanation:** *Cross-entropy loss* is small when the network gives high probability to the correct
class and grows quickly when it is confidently wrong. *Backpropagation* computes, for every weight,
whether increasing it would raise or lower the loss. *AdamW* adjusts each weight using a running
average of its recent gradients and also shrinks weights slightly each step (*weight decay*), which
discourages overly complicated solutions. The *learning rate* sets the step size.

**In our project:** Cross-entropy on two outputs, AdamW, learning rate 0.001 for the scratch CNN and
0.0001 when fine-tuning ResNet18 (`configs/`).

**Follow-up you might get:** *Why a smaller learning rate for ResNet18?* Its weights already encode
useful features; large steps would destroy them.

*Status: draft*

### Q: What is overfitting and how do we guard against it?

**Short answer:** Overfitting is memorising the training images instead of learning what generalises.
We watch performance on validation images the model never trains on, and keep the version that did
best there.

**In our project:** After every epoch we measure validation macro-F1. The best epoch's weights are
saved as `best.pt`; training stops early if there is no improvement for several epochs. The
training curves (train vs. validation loss) show the gap.

**Follow-up you might get:** *Then isn't the validation score also optimistic?* Slightly, yes, because
we chose the best epoch using it. That is exactly why a separate test set exists.

*Status: draft*

### Q: What is special about ResNet18?

**Short answer:** It has "skip connections": each block adds its input back to its output, which
makes deep networks much easier to train.

**Explanation:** In a plain deep network, the learning signal weakens as it travels back through many
layers. A skip connection gives it a shortcut. Each block then only has to learn a *correction* to
what it received (the "residual"), which is where the name comes from. ResNet18 has 18 layers with
weights and about 11 million parameters.

**In our project:** `ResNet18Classifier` wraps torchvision's ResNet18 (11,177,538 parameters; our
scratch CNN has 388,834).

*Status: draft*

### Q: What do "freezing" and "fine-tuning" mean?

**Short answer:** Freezing means holding the pretrained layers fixed and training only the new final
layer. Fine-tuning means then letting all layers adjust, gently.

**Explanation:** The new final layer starts with random numbers. If everything trained at once, its
large early errors would push big, damaging changes back into the pretrained layers. So we first
train only the head, then unfreeze and continue with a ten times smaller learning rate.

**In our project:** With the backbone frozen only 1,026 of 11,177,538 parameters train. Stage lengths
are in `configs/resnet18.yaml`; the epoch that performs best on validation data is kept.

**Follow-up you might get:** *ImageNet has photos of dogs and cars. Why would it help here?* The early
layers detect generic edges and textures, which also exist in spectrograms. Whether that is enough to
help is something we measure rather than assume.

*Status: draft*

---

## Part 5 — Measuring results

### Q: Why not just report accuracy?

**Short answer:** Accuracy hides which kind of mistake is being made, and it flatters a model when
one class is more common.

**Explanation:** About two thirds of our images are drone images. A model that always says "drone"
would be about 68% accurate and completely useless. So we also report *recall* (of the real drone
images, how many did we catch), *precision* (of the images we called drone, how many were),
the *false-positive rate* (how often background raises a false alarm), and *macro-F1*, which averages
the F1 score of both classes so neither dominates.

**In our project:** `src/drone_rf/evaluate.py`; formulas are checked against a hand-worked example in
`tests/test_evaluation.py`.

**Follow-up you might get:** *Which error is worse?* It depends on the use. Missing a drone (low
recall) and constant false alarms (high false-positive rate) cost different things, which is why we
report both and do not merge them into one number.

*Status: draft*

### Q: How do you read the confusion matrix?

**Short answer:** Rows are the truth, columns are the prediction. The diagonal is correct; the other
two cells are the two kinds of error.

**In our project:** Order is always `[background_rf, drone_rf]`, so the matrix is
`[[true negatives, false positives], [false negatives, true positives]]`.

*Status: draft*

### Q: Why do you report results "per group" as well as "per image"?

**Short answer:** Because many images come from the same recording, and counting each one separately
overstates how much evidence we have.

**Explanation:** If one recording is hard, all of its noise copies tend to be wrong together. Per
image that looks like many errors; really it is one difficult recording. Per-group results average
the model's score over a group's images and count the group once. For the same reason our confidence
intervals come from resampling whole groups (a *group bootstrap*), not individual images.

**In our project:** `aggregate_by_group` and `bootstrap_by_group` in `evaluate.py`.

*Status: draft*

### Q: Why keep blocks of 20 neighbouring samples together in the split?

**Short answer:** Neighbouring sample numbers appear to be consecutive slices of the same longer
recording, so they are not independent of each other.

**Explanation:** In the label data, the number of bursts in sample N and in sample N+1 is correlated
for several transmitters, while random pairs are not (VERIFIED, DATASET_AUDIT.md §4). That is the
signature of one continuous recording cut into pieces. Testing on the slice right after a training
slice would be easier than testing on a genuinely new recording.

**In our project:** `--block-size 20` in the split command. The dataset has no recording ID, so this
is a precaution, not a guarantee.

**Follow-up you might get:** *Why 20 and not 100?* Bigger blocks protect more but leave fewer groups.
With 20, the smallest transmitter classes still have about 40 groups to divide.

*Status: draft · Evidence: VERIFIED (correlation), judgement call (block size)*

### Q: A drone image at −30 dB looks like pure noise. Why is it still labelled "drone"?

**Short answer:** Because the label says what was transmitted, not what is visible. The drone signal
is in the recording; the added noise just buries it.

**Explanation:** The annotation boxes are identical across all 26 noise versions of a sample
(VERIFIED). So at very low SNR we are asking the model to find something that may be physically
undetectable in the image, and accuracy should fall toward a coin flip. If it does not, the model is
using something other than the bursts, which is one of our confound checks.

**In our project:** See the SNR curves and the hidden-burst test in
`docs/CONFOUNDS_AND_LIMITATIONS.md`.

*Status: draft · Evidence: VERIFIED (labels identical across SNR)*

### Q: Your first CNN scored 99.7%. Why did you say that was not a good result?

**Short answer:** Because a rule using 39 brightness numbers scored 100% on the same images, and the
same CNN scored only 71% once noisy images were included.

**Explanation:** A high score only means something if the test is hard. On clean images of this
dataset, drone and background recordings differ in overall brightness, so almost anything can separate
them. The 99.7% told us about the dataset, not about the network. When we evaluated the same network on
images with added noise, where the brightness difference fades, it missed 39% of the drone images.

**In our project:** Run A1 against run A0 in `docs/RESULTS.md`, Tables 1 and 2.

**Follow-up you might get:** *How did you fix it?* We trained the same network on images at all noise
levels (run C1). Validation accuracy across all noise levels rose from 0.713 to 0.962.

*Status: draft · Evidence: VERIFIED on validation data*

### Q: What mattered more, the choice of network or the training data?

**Short answer:** The training data mattered most. Changing the training images from clean-only to all
noise levels changed a lot (0.713 to 0.962 for the scratch CNN). Once both networks had the better
training data, the pretrained ResNet18 was somewhat better than the scratch CNN (0.982 against 0.966
accuracy on Colab), a smaller step.

**Explanation:** With clean-only training, the scratch CNN and the pretrained ResNet18 scored 0.713
and 0.675 on validation images at all noise levels, a difference smaller than the uncertainty. With
the scratch CNN unchanged but trained on all noise levels, the score became 0.962 on the laptop. A
model can only learn to handle conditions it has seen. When we then trained ResNet18 the same way (run
C1b, Colab GPU) it made 30 mistakes on 1,671 validation images against 57 for the scratch CNN.

**In our project:** `docs/RESULTS.md`, Tables 2, 3 and 4.

**Follow-up you might get:** *Is that conclusion final?* No. The ResNet18 advantage is from one
training run each, and on validation the uncertainty intervals of the two models overlap slightly. The
one test evaluation after choosing the models (2026-12-10) gave the same ranking: 15 mistakes for
ResNet18 against 58 for the scratch CNN on 1,541 test images.

*Status: draft · Evidence: VERIFIED on validation data (laptop CPU for the first comparison, Colab GPU for the second)*

---

## Part 6 — Tuning and error analysis

These entries describe the tuning tools and what they produced. The tuning sets (T0–T8), the pretrained
ResNet18 on all SNR levels (C1b) and the error galleries for C1 and C1b were run on a Colab GPU on
2026-12-03; the entries say what they showed. Validation data only, except the entry "What did the
test set show?", which reports the one test evaluation of 2026-12-10.

### Q: What is data augmentation, and why would it help?

**Short answer:** Showing the network slightly altered copies of the training images, so it learns
what does not matter (for example the exact position of a burst) instead of memorising details.

**Explanation:** A network can reach a low training loss by remembering particular images. If, every
epoch, each image is moved a little or has a strip blanked out, remembering exact pixels stops
working, and the network has to rely on features that survive those changes. It is like practising
reading with different handwriting so you learn the letters, not one person's style. The analogy
stops being accurate when the change alters the meaning: an altered image must still be a correct
example of its class, otherwise we are teaching the wrong thing.

**In our project:** `preprocessing.augment`, switched on per config in its `augment:` section, applied
to training images only. Tuning set `augment` (runs T1–T4 in `docs/EXPERIMENTS.md`) compares each
option with no augmentation (T0).

**Follow-up you might get:** *Do you augment validation images too?* No. Validation images must be
the same in every epoch and every run, otherwise a score change could come from a changed exam
instead of a changed model. A test (`test_validation_dataset_is_never_augmented`) checks this.

*Status: draft · Evidence: design decision; the tuning results are in `docs/RESULTS.md` Table 5*

### Q: Which augmentations make sense for a spectrogram, and which do not?

**Short answer:** Small shifts and blanking narrow bands of time or frequency make sense; flips,
rotations and colour changes do not, because they produce images no real radio recording could
produce.

**Explanation:** In a photo, a cat flipped left-to-right is still a cat. In a spectrogram one axis is
time and the other is frequency. Flipping the frequency axis swaps low and high frequencies; flipping
the time axis plays the recording backwards; rotating by 90° swaps time and frequency. The pixel value
is measured signal power, so "colour jitter" would change the measurement itself, and the images are
one-channel anyway. What does make sense:
- a **small random crop with padding** (up to 8 of 224 pixels): the same burst a moment earlier or later,
  or on a neighbouring channel;
- **time masking** and **frequency masking** (the idea of SpecAugment, from speech recognition):
  blank one or two narrow full-length bands, so the network cannot depend on a single strip.

We also left out brightness changes on purpose: overall brightness is exactly the "recording room"
cue a 39-number baseline uses, and changing it would mix augmentation with the confound question.

**In our project:** `configs/tuning/t1_aug_crop.yaml` to `t4_aug_combined.yaml`. The README does not
say which image axis is time, so masking is tried along each image axis separately (T2 and T3).
`AugmentConfig` rejects any option it does not know, so a flip cannot be turned on by mistake.

**Follow-up you might get:** *Can masking hurt?* Yes. A mask can cover the drone burst in a drone image,
which then still carries the label "drone" while showing no burst, and that teaches the network to
use other cues (such as the room). Our hidden-burst test showed C1 relies on the bursts, so we keep
masks narrow (at most 24 of 224 pixels, two per axis) and compare against T0 before keeping them.

**What happened:** Masking along either axis (T2, T3) lowered macro-F1 (0.907 and 0.927 against 0.940
for T0) and raised false alarms, and crop alone (T1, 0.932) was no better than no augmentation. See
the next entry for what that does and does not mean.

*Status: draft · Evidence: design decision; results VERIFIED on validation data (`docs/RESULTS.md` Table 5)*

### Q: Which hyperparameters did you tune, and how did you avoid cheating?

**Short answer:** Learning rate, weight decay and batch size of the scratch CNN, one change at a time
against a fixed baseline, judged only on validation data.

**Explanation:** Hyperparameters are settings chosen by us, not learned: how big each learning step
is (learning rate), how strongly weights are pulled towards zero (weight decay), and how many images
are averaged per step (batch size). Each tuning run changes one of them and keeps everything else
equal, including the number of epochs, so a difference in the result can be traced to that one
change. "Cheating" would be choosing settings by looking at the test set: the test score would then
be part of the tuning and no longer an honest estimate. Our tuning reads only validation metrics; the
test split is used once at the end.

**In our project:** `configs/tuning/t5_lr_low.yaml` (0.001 → 0.0003), `t6_lr_high.yaml` (→ 0.003),
`t7_weight_decay_high.yaml` (0.0001 → 0.01), `t8_batch_64.yaml` (32 → 64). Run with
`python -m drone_rf.cli tune --set hparams`; each run adds a row to `docs/EXPERIMENTS.md`, including
the exact config difference, validation loss, accuracy, macro-F1 and accuracy in three SNR bands.

**Follow-up you might get:** *Why only six epochs per run?* So a whole set fits into an evening on
the laptop CPU (about 50 minutes per run, an estimate from measured epoch times). It is a screening
budget: the best change is rerun at the full 10 epochs (run C2) before we claim it is better, and
differences of a point or two between rows can be noise, because each row is a single run.

**What happened:** None of these four changed settings beat the T0 baseline (macro-F1 0.940): weight
decay 0.01 gave 0.937, batch size 64 gave 0.904, and both learning-rate changes were lower (0.899 and
0.888). Each of them took about 1.7 minutes on the Colab GPU.

*Status: draft · Evidence: design decision; results VERIFIED on validation data (`docs/RESULTS.md` Table 5)*

### Q: Why tune on noisy images instead of the clean ones?

**Short answer:** Because on clean images everything already scores about 100%, so no setting could
look better or worse.

**Explanation:** Tuning compares scores. If the baseline is already perfect, every variant ties and
we learn nothing. On all noise levels the scratch CNN scored 0.962, so there is room to see changes,
and the noisy range is where our models actually differ.

**In our project:** `docs/RESULTS.md`, Table 1 (clean, saturated) and Table 3 (all SNR levels).
`t0_baseline.yaml` uses C1's all-SNR data. The result confirmed there was room: T0 scored 0.940, and
the tuning rows ranged from 0.888 to 0.940.

**Follow-up you might get:** *Then why does the old A2 config augment clean images?* It was written
before we knew clean images were saturated. The T1–T4 runs replace it.

*Status: draft · Evidence: VERIFIED (saturation, validation data)*

### Q: What does the error gallery show, and what can it not show?

**Short answer:** Every validation image a model got wrong, sorted by noise level, with false alarms
and missed drones separated and counted, so we can see where and how each model fails.

**Explanation:** A single accuracy number hides where the mistakes are. The gallery splits them by
SNR level, because noise is the main thing that changes difficulty in this dataset, and by kind: a
*false alarm* is a background image called "drone"; a *missed drone* is a drone image called
"background". For each level it draws the most confident mistakes, labelled with the source sample,
transmitter tag and the model's score, and a bar chart shows how many errors of each kind there are
at every level.

**In our project:** `python -m drone_rf.cli error-gallery --run runs/<run>`, output in
`artifacts/figures/errors/<run>_val/index.md`. Validation only: it refuses any predictions file with
test rows.

**Follow-up you might get:** *Does looking at the errors tell you why the model failed?* Not by
itself. It shows *which* images fail; the *why* is a hypothesis we then test (as the hidden-burst
test did for the bursts). The displayed images are shrunk, so thin bursts may not be visible in the
figure even if the model could see them.

**What it showed:** see the next entry. The galleries for C1 and C1b are real now
(`artifacts/figures/errors/c1_scratch_cnn_all_snr_val/` and `.../c1b_resnet18_all_snr_val/`).

*Status: draft · Evidence: VERIFIED on validation data (Colab predictions)*

### Q: Which model is better, the scratch CNN or the pretrained ResNet18, and how sure are you?

**Short answer:** On our validation images the pretrained ResNet18 is better (macro-F1 0.979 against
0.961; 30 mistakes against 57), but we ran each model once, so we say "consistently better here", not
"proven better".

**Explanation:** Both networks were trained on images at all noise levels, on the same Colab GPU, with
the same split, and scored on the same 1,671 validation images. Macro-F1 averages how well the model
does on each class, so it is not fooled by there being more drone than background images. The
"95% interval" is a range for the score that comes from resampling whole recordings (groups) rather
than single images, because the 26 noise copies of one recording are not 26 independent examples. The
intervals are 0.946–0.971 for the scratch CNN and 0.971–0.987 for ResNet18; they barely overlap, which
is suggestive, not conclusive. The ResNet18 also has 29 times as many parameters (11.2 million against
0.39 million), so "better" has a cost in size, though both trained in under three minutes on the GPU.

**In our project:** `docs/RESULTS.md` Table 4; `artifacts/results/compare_val_colab.csv`.

**Follow-up you might get:** *Is ResNet18 better because of pretraining?* We do not know. C1b differs
from C1 in architecture, initial weights and training schedule at once. A ResNet18 started from random
weights would separate pretraining from architecture; we have not run it. *Which one will you
present as final?* Both: the team chose C1 and C1b from validation results on 2026-12-08 and evaluated
them once on the test set on 2026-12-10, where ResNet18 again came out ahead (next entry).

*Status: draft · Evidence: VERIFIED on validation data, one seed each*

### Q: What did the test set show?

**Short answer:** The same as validation. On 1,541 test images the pretrained ResNet18 is right 99.0%
of the time (macro-F1 0.989) and the scratch CNN 96.2% (macro-F1 0.956); almost all of the difference is
at the noisiest levels, −30 to −26 dB.

**Explanation:** The test set is a third group of recordings that played no part in training, tuning or
choosing the models. We opened it once, on 2026-12-10, after writing down which models we had chosen;
each model's test log has exactly one entry, which is how we can show it was used only once. Because the
test score could not influence any decision, it is our fairest estimate of how each model does on new
recordings from this dataset. The scores are close to validation (ResNet18 0.979 there, scratch CNN
0.961), which says choosing on validation did not flatter either model. On the test set the 95% ranges
no longer overlap (0.939–0.968 against 0.980–0.994). At −30 to −26 dB the scratch CNN is right on 75%
of 159 images and ResNet18 on 93%; above that both are nearly perfect. Counting each recording once
(averaging its 26 noise copies), both models get all 98 recordings right.

**In our project:** `docs/RESULTS.md` "Test results"; `artifacts/results/<run>_test_overall.csv`,
`<run>_test_per_snr.csv`; `artifacts/figures/test_all_snr_colab/`.

**Follow-up you might get:** *Does 98 out of 98 mean the problem is solved?* No. Averaging 26 copies
hides the noisy ones, and the test recordings come from the same environments as the training data, so
the recording-environment confound still applies. *Would you now change the model because of the test
result?* No; that would turn the test set into a second validation set. We report it as it is.

*Status: draft · Evidence: VERIFIED on test data, evaluated once, one seed each*

### Q: Where does each model make its mistakes?

**Short answer:** Mostly at the very noisiest levels (−30 and −28 dB), mostly by missing drones. The
scratch CNN also makes errors in the middle range where the pretrained model rarely does, and the
pretrained model's mistakes are more confident.

**Explanation:** Of the scratch CNN's 57 mistakes, 30 are at −30 and −28 dB (127 of the 1,671
images), and 25 of those are missed drones. For ResNet18, 21 of 30 are at those two levels, 17 of them
missed drones. That is what we would expect: at those levels the bursts are buried in noise. At 0
dB and above the scratch CNN misses 6 drone images and ResNet18 misses 1; neither makes a false alarm there. The
ResNet18's mistakes are far more often "sure": 17 of its 30 mistakes have a drone score above 0.9 or
below 0.1, against 4 of 57 for the scratch CNN, so changing the decision threshold would probably help
the scratch CNN more. A simple 39-number brightness baseline makes 149 mistakes on the same
validation images, including 40 false alarms at −18 to −2 dB where the networks make 6 and 3.

**In our project:** `docs/RESULTS.md`, "Error galleries"; pictures and counts in
`artifacts/figures/errors/<run>_val/index.md`.

**Follow-up you might get:** *Why does the model miss them?* We do not know yet. The gallery shows which
images are missed, not why; we have not compared them with the automatic burst boxes. *Is it a problem
that a model is "sure" and wrong?* It matters if someone relies on the score as a probability; we have
not checked whether the scores are calibrated.

*Status: draft · Evidence: VERIFIED on validation data (Colab predictions)*

### Q: Why can't you compare a run on Colab's GPU with a run on the laptop?

**Short answer:** Because the same settings give slightly different numbers on different hardware,
so a small difference could come from the machine and not from the change we made.

**Explanation:** A GPU adds up numbers in a different order than a CPU, and rounding makes the
results differ in the last digits; over thousands of training steps the models drift apart a little,
and GPU training is not exactly repeatable even on the same GPU. The differences are small, but so
are some of the differences we want to measure. So every run we compare is made on the same machine,
and the experiments log records the device of every run.

**In our project:** `notebooks/train_on_colab.ipynb` re-runs the baselines and C1 on Colab next to
C1b and the tuning sets, so the Colab table is like for like. It did make a visible difference: the
same C1 settings scored 0.962 accuracy on the laptop and 0.966 on Colab. That is why the C1 against
C1b comparison uses the Colab C1, not the laptop C1. It also keeps data on Colab's local disk
(Google Drive is slow for thousands of small files), copies each finished run to Drive, never commits
checkpoints, and never reads the test split.

**Follow-up you might get:** *Why not use Colab for everything?* Free sessions can stop at any time
and the data must be downloaded again each session (about 3.5 GB); the laptop already has the data and
the earlier runs.

*Status: draft · Evidence: VERIFIED (C1 on both machines, `docs/RESULTS.md` Tables 3 and 4); the notebook was run on 2026-12-03*

### Q: Why is the test split used only once, and what stops us from using it twice?

**Short answer:** The test split is our one honest estimate of how the models do on recordings they
never influenced. Every time we look at it and change something, it stops being honest, so we look
once, after all choices are made.

**Explanation:** Validation images are for choosing: which model, which epoch, which settings. Because
we chose using them, validation scores are a little optimistic. The test images are a different set of
recordings that played no part in any choice. If we evaluated, saw a disappointing number, and then
retrained or picked a different model, we would be choosing with the test images too, and the number we
finally report would be as optimistic as a validation score while looking like a test score. So the
rules are: (1) decide which models go to the test split, from validation numbers only, and write that
down first; (2) evaluate each chosen model once; (3) report what comes out, whatever it is.

**In our project:** The Colab notebook's last section (6, "TEST SPLIT") enforces the order. It stops
unless `docs/EXPERIMENTS.md` section 2b says `Status: RECORDED` with exactly the runs the notebook
will evaluate, and unless you switch it on by hand (`CONFIRM_TEST_SPLIT_IS_USED_ONCE = True`). It
refuses to evaluate a run that already has a test evaluation, and the command (`evaluate --split
test`) writes a line to `test_evaluations.log` in the run folder so the count of evaluations can be
checked. Results are overall and per noise level, always with the number of images behind them, and
overall they carry 95% intervals from resampling source groups, not images.

**What this does not guarantee:** These are guards against accidents, not against a determined
person: someone could edit the notebook or run the command by hand. The real protection is that the
team agrees not to. And a test number is still one measurement on one split of one dataset: it does
not show that the models work on real-world drone detection. The test cell has so far only been run
on synthetic fixtures, so there are no test results yet.

**Follow-up you might get:** *What if the test result is worse than validation?* We report it as it
is and say what that suggests (some optimism in validation, or just a small split: 98 groups).
*Why report both models?* The assignment compares the scratch CNN and the pretrained ResNet18; the
choice from validation is "both required models", so both go to the test split.

*Status: draft · Evidence: the guards are verified by tests on SYNTHETIC fixtures; no test-split result exists*

### Q: Why are there two notebooks?

**Short answer:** One trains the models (it needs a GPU and hours of work); the other shows the results
and runs in seconds on any laptop.

**Explanation:** Training needs the 3.2 GB image sample and a GPU, so it ran once on Colab
(`notebooks/train_on_colab.ipynb`). Everything those runs produced, the training logs, the predictions
for every validation and test image, and the metrics, was saved into the repository. The results
notebook (`notebooks/results_walkthrough.ipynb`) reads those files and rebuilds every table and chart,
so anyone can check our results without retraining. It also re-checks things as it runs: that no
recording is in two splits, that the test split was used exactly once per model, and that the test
metrics recomputed from the saved predictions match the numbers we report.

**In our project:** `notebooks/results_walkthrough.ipynb`; a test executes it on every test run.

**Follow-up you might get:** *Doesn't showing the test results again count as using the test set
twice?* No. "Using" the test set means letting it influence a decision or re-evaluating a model on it.
The notebook only reads the predictions saved by the one evaluation; it does not run any model on
test images.

*Status: draft · Evidence: VERIFIED (notebook executed 2026-12-12, no errors)*

### Q: How was the slide deck made, and where do its numbers come from?

**Short answer:** A script builds the PowerPoint file from our presentation notes and the figures in
the repository, so every title, number and speaker note on a slide is copied from files we can point
to, and a test fails if a slide shows a number the notes file does not contain.

**Explanation:** Making slides by hand invites small copying mistakes: a 0.979 typed as 0.997, or an
old number left on a slide after the results changed. Instead, `python -m drone_rf.cli deck` reads
`docs/presentation/PRESENTATION_NOTES.md` (the slide titles, what to say, the evidence) and the figures
in `artifacts/figures/`, and writes `docs/presentation/drone_rf_deck.pptx`. Think of the notes file as
the recipe and the deck as the dish: if the recipe changes, we cook it again rather than editing the
plate. The analogy stops there: the deck is still an ordinary PowerPoint file, and anyone can edit it
by hand, but a hand edit is lost the next time someone rebuilds.

**In our project:** `src/drone_rf/deck.py`, explained in `docs/technical/presentation_deck.md`.
Validation numbers sit next to a blue VALIDATION mark and test numbers next to a vermillion "TEST ·
evaluated once 2026-12-10" mark, so no one mixes them up while presenting. Each slide's speaker notes
hold the spoken text from the notes file, the one thing to remember, the likely question and the
evidence. If a slide had no spoken text in the notes file, its speaker notes would say so instead of
inventing a script; since 2026-12-12 every slide has spoken text, and no slide uses a stand-in figure.

**Follow-up you might get:** *Does the test prove the numbers on the slides are right?* No. It proves
each number on a slide also appears in the notes file, so it catches typos and invented numbers. It
does not check that a number is in the right row, and the notes file itself is checked against
`docs/RESULTS.md` and `artifacts/` by people, not by this test.

*Status: draft · Evidence: VERIFIED (deck built and `tests/test_deck.py` passed, 2026-12-12)*

### Q: Where are the trained models, and why are they not in the repository?

**Short answer:** They are files attached to a GitHub Release called `models-v1`, and one command,
`python -m drone_rf.cli download-models`, downloads them and checks that they are exactly the files we
evaluated.

**Explanation:** A trained model is a file of learned numbers, the *checkpoint* (`.pt`). Ours are
45 MB (ResNet18) and 1.6 MB (scratch CNN). Git keeps every version of every file forever, so committing
large binary files makes every clone slower, and our rule is to keep data and checkpoints out of git
altogether. A GitHub Release is a fixed, public download page tied to a tag in the repository; files
attached to it are not part of the git history. To prove that the downloaded file is the one we
tested, the code holds each file's SHA-256 *fingerprint*, a 64-character code computed from every
byte. Change one byte and the fingerprint changes completely, so the command refuses any file whose
fingerprint does not match. It is like checking a parcel's seal rather than trusting the label; the
analogy stops at the fact that the fingerprint is computed, not attached, so it cannot be forged by
editing the label.

**In our project:** `src/drone_rf/release.py` and `docs/technical/release_and_demo.md`. The files land
in `runs/models-v1/` and `data/demo/`, which git ignores. Section 13 of
`notebooks/results_walkthrough.ipynb` can do the same download.

**Follow-up you might get:** *Does the fingerprint prove the model is good?* No. It proves the file is
the same one that produced the test results in RESULTS.md, nothing more.

*Status: draft · Evidence: VERIFIED (release published and downloaded with matching fingerprints, 2026-12-12)*

### Q: What does the live demo show, and what does it not show?

**Short answer:** It shows the final model running on a normal laptop CPU and classifying three
spectrogram images it never trained on, in about a second or less each. It does not show that the
model can detect a real drone.

**Explanation:** `python -m drone_rf.cli demo` loads the pretrained ResNet18 (C1b) and classifies three
images from the test split: a drone at +12 dB, a background at +8 dB and a drone at −30 dB, where the
drone is invisible to the eye. For each image it prints the model's answer, its drone score, and, for
comparison, the true class taken from the file name. The network never sees the file name, only the
pixels. Three images are a demonstration, not a measurement: one lucky or unlucky image says nothing
about accuracy, which is why the test table (1,541 images) is the evidence. The scores are
uncalibrated, so "1.000" means "far on the drone side of the line", not "100% certain". The images are
prepared spectrograms from the dataset; there is no radio receiver in the loop.

**In our project:** `src/drone_rf/demo.py`; setup and rehearsal in
`docs/presentation/LIVE_DEMO.md`; slide 18. Run with the scratch CNN instead
(`--checkpoint runs/models-v1/c1_scratch_cnn_all_snr.pt`), the −30 dB drone scores 0.542, barely over
the 0.5 line, which illustrates on one image what slide 15 shows on the whole test set.

**Follow-up you might get:** *Did you pick images the model gets right?* We picked one easy drone, one
easy background and one image at the hardest noise level from the test images we had downloaded, and
we looked at the saved test predictions when choosing. That is why we call it an illustration and
point to the full test results for the real answer. Picking demo images after the test evaluation
changes no model and no reported number.

*Status: draft · Evidence: VERIFIED (demo run 2026-12-12; scores equal the saved test predictions)*

### Q: How does the demo draw the spectrogram inside the terminal, and is that what the model sees?

**Short answer:** It draws a small grey copy of the image out of coloured text characters. It is for
the audience only; the model still gets the original image.

**Explanation:** `python -m drone_rf.cli demo --show` prints each image before the model's answer. A
terminal can only print characters, but each character can have a text colour and a background colour.
The character `▀` (upper half block) fills the top half of its cell with the text colour and leaves the
bottom half in the background colour, so one character shows two pixels, one above the other. The
image is shrunk to about 50–80 characters wide and each pixel gets one of the 24 shades of grey the
terminal's 256-colour palette offers. The contrast of that small copy is stretched so the faint drone
bursts are visible from the back of the room. None of this reaches the network: the model reads the
original PNG resized to 224 × 224 grayscale, exactly as in the plain demo and the test evaluation;
the caption under the picture says this with the real numbers. Terminals that can draw real images
(Ghostty, kitty, Rex, iTerm2, WezTerm) get the original 640 × 640 PNG unchanged instead of the `▀`
preview. The program guesses the terminal from environment variables; `--graphics kitty`, `--graphics
iterm` or `--graphics blocks` sets the choice by hand when the guess is wrong. `--open` opens the
original in the normal image viewer next to the terminal. `--step` makes the program wait for Enter,
so the presenter can show the picture, ask the audience, and then reveal the answer. With `--step`
each image gets its own cleared screen, sized so that everything fits without scrolling.

**In our project:** `src/drone_rf/demo_view.py`; how to run it in
`docs/presentation/LIVE_DEMO.md`. Without `--show` the demo prints exactly what it did before.

**Follow-up you might get:** *Why does the −30 dB image look like pure noise?* Because at −30 dB the
drone signal is far weaker than the noise; the stretched contrast mostly shows noise. That is the
point of that image: the model's answer is right where a person cannot see the drone. It is still one
image; the test table is the evidence.

*Status: draft · Evidence: VERIFIED (view run on the three release images on the development server, 2026-12-15; same answers and scores as the plain demo)*
