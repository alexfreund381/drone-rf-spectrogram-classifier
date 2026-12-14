# Presentation Notes

Slide-by-slide source material. Format and rules are in
[../DOCUMENTATION_GUIDE.md](../DOCUMENTATION_GUIDE.md) §4. Build the deck from this file.

**The deck:** [drone_rf_deck.pptx](drone_rf_deck.pptx) (21 slides, PowerPoint) is built from this file
by `python -m drone_rf.cli deck`: slide titles and speaker notes are read from the blocks below, and
every number on a slide must also appear here (`tests/test_deck.py`). After changing this file,
rebuild the deck and commit both. How it works: [../technical/presentation_deck.md](../technical/presentation_deck.md).

**State on 2026-12-10:** dataset counts, model sizes, and validation results for the baselines, the
scratch CNN and the pretrained ResNet18 (trained on clean images, and trained on all SNR levels, C1 and
C1b), the tuning sets T0–T8 and the error galleries for C1 and C1b are filled in (slides 12a, 13–17;
Colab runs of 2026-12-03, validation data only). The final models were chosen on 2026-12-08 (C1 and
C1b, from validation results) and evaluated once on the test split on 2026-12-10; the test numbers are
on slides 13, 14, 15 and 17, each marked TEST. The live demo on slide 18 runs the released C1b
checkpoint (setup: [LIVE_DEMO.md](LIVE_DEMO.md)). The presentation is on **2026-12-15** (the due date), in class or as a recorded video,
and each group member presents a part. Ownership is joint: anyone may take any section, and everyone
must be able to answer questions on every slide. The time limit has not been given to us.

| Section | Slides | Speaker |
|---|---|---|
| 1. Problem and data | 1–5 | TBD |
| 2. Making the experiment trustworthy | 6–8 | TBD |
| 3. Models, training and tuning | 9–12a | TBD |
| 4. Results, errors, limits, demo | 13–18 | TBD |

---

## Section 1 — Problem and data

## Slide 1: Can a CNN tell drone radio signals from Wi-Fi by looking at a spectrogram?

**The one thing the audience should remember:** We classify images of radio activity, not photos of
drones.

**On the slide:**
- Title and date
- Why it matters: a drone's radio link to its remote control can give it away
- One drone spectrogram next to one background spectrogram

**Visual:** `artifacts/figures/presentation/example_drone.png` (FutabaT14, +20 dB) and
`example_background.png` (Wi-Fi/Bluetooth, +20 dB), from `python -m drone_rf.cli presentation-figures`.

**Say:** Drones and their controllers communicate by radio, and that radio link is one way to notice a
drone that should not be there, for example near an airport or a crowded event, even when it is too
small or too far away to see. We asked whether a neural network can
recognize that radio traffic in an image and tell it apart from everyday Wi-Fi and Bluetooth. We built
one network from scratch and compared it with a pretrained ResNet18.

**Terms:** spectrogram = a picture of radio power over time and frequency; brighter means stronger. RF = radio frequency. drone_rf / background_rf = our two classes: drone radio signal present, or only Wi-Fi and Bluetooth. dB (decibel) = a log scale for power ratios; +20 dB means the signal is 100 times stronger than the added noise, so the image is clean. CNN = convolutional neural network, an image model that slides small filters over the picture. ResNet18 = a standard 18-layer CNN; pretrained means it already learned from ImageNet photos before we trained it.

**Likely question:** Is this radar? → No. Radar sends out its own signal and listens for the echo. We only listen to the radio signals the remote control and the drone send themselves, so a drone that sends nothing would be invisible to this approach.

**Evidence:** n/a

## Slide 2: A spectrogram turns a radio recording into a picture

**The one thing the audience should remember:** Brightness is signal power at a given time and
frequency.

**On the slide:**
- Recording → short slices → frequencies in each slice → image
- Bright = strong signal (log scale)

**Visual:** TO CREATE: annotated spectrogram. Do not label the axes until orientation is confirmed
from the paper.

**Say:** Like sheet music shows which notes sound when, a spectrogram shows which radio frequencies
are active when. Each drone system leaves its own pattern of short bursts.

**Terms:** SDR = software-defined radio, a small receiver plugged into a computer that records the radio band. I/Q samples = the raw recording: two numbers per instant (in-phase and quadrature) that capture the wave's strength and phase, millions of times a second. Fourier transform (FFT) = maths that splits a short slice of the recording into how much power each frequency has; doing it slice after slice is a short-time Fourier transform (STFT), and lining the slices up gives the spectrogram. Log scale = brightness is in decibels, so weak and strong signals both show up. Burst = one short transmission from the remote control or drone, often on a new frequency each time (frequency hopping); it shows as a small bright streak.

**Likely question:** What does one pixel mean? → How much radio power there was at one moment and one frequency; brighter means stronger, on a log scale. The dataset does not say which axis is time, so we leave the axes unlabelled.

**Evidence:** CLAIMED (dataset README); axes UNKNOWN

## Slide 3: The data comes from six drone radio systems and one background class

**The one thing the audience should remember:** Seven source tags become two classes: drone RF and
background RF.

**On the slide:**
- DJI, FutabaT14, FutabaT7, Graupner, Turnigy, Taranis → `drone_rf`
- Wi-Fi/Bluetooth → `background_rf`
- Source: Zenodo, CC BY 4.0, Glüge et al. 2026

**Visual:** `artifacts/figures/presentation/examples_by_tag.png` (one high-SNR example per tag).

**Say:** The dataset was published with a paper on object detection. We reuse its images and automatic
box annotations to define a yes/no label per image.

**Terms:** class tag = the label in the file name (target0 to target5 for the six drone systems, labnoise for background). Binary label = our yes/no class made from it: drone_rf or background_rf. Source sample = one recording segment; it exists 26 times at different noise levels. Usable = recordings we kept after setting uncertain ones aside. Zenodo = a public research-data archive; CC BY 4.0 = free to reuse with credit to the authors.

**Likely question:** Why not object detection? → The assignment asks for an image classifier built from scratch plus a pretrained comparison. We only use the dataset's burst boxes to decide each image's yes/no label.

**Numbers for the slide (VERIFIED, `docs/DATASET_AUDIT.md` §2):** usable source samples — DJI 1,065,
FutabaT14 3,434, FutabaT7 801, Graupner 770, Turnigy 855, Taranis 1,637 (8,562 drone in total);
background 3,942.

**Evidence:** tag meanings CLAIMED (README); counts VERIFIED (`artifacts/audit/samples_by_tag.csv`)

## Slide 4: 101 GB sounds huge, but it is the same recordings 26 times

**The one thing the audience should remember:** Count independent recordings, not files.

**On the slide:**
- Each source sample × 26 noise levels (−30 to +20 dB)
- 333,164 images = 12,814 source samples × 26 noise levels
- Usable: 8,562 drone and 3,942 background source samples

**Visual:** `artifacts/figures/presentation/snr_strip.png` (Taranis sample 6894 at +20, +6, 0, −16 and
−30 dB).

**Say:** Every recording appears at 26 noise levels. That is useful for studying robustness, but it is
not 26 times more evidence. All our counts separate images from independent samples.

**Terms:** SNR = signal-to-noise ratio, how strong the signal is compared with the noise, in dB. Every 10 dB is a factor of 10: +20 dB = signal 100 times stronger, 0 dB = equal, −30 dB = noise 1,000 times stronger. AWGN = additive white Gaussian noise, the random hiss every receiver has (added on top, equal at all frequencies, bell-curve values). The dataset authors added it to the raw recording at 26 strengths, −30 to +20 dB in 2 dB steps. Noise lifts the whole background, so images get lighter and bursts fade.

**Likely question:** Are the noise copies useless? → No. They let us train models that cope with noise and measure how accuracy falls as noise rises. They just do not count as extra independent recordings.

**Evidence:** VERIFIED, `docs/DATASET_AUDIT.md` §1–2

## Slide 5: Labels are automatic, so we set uncertain images aside

**The one thing the audience should remember:** We do not trust a filename alone; ambiguous images are
quarantined and counted.

**On the slide:**
- Drone tag + ≥1 box → drone
- Background tag + no boxes → background
- Anything else → quarantine with a reason

**Visual:** TO CREATE: labeling-rule table; quarantine counts by reason.

**Say:** The boxes were produced by an automatic procedure. Some drone-tagged files have no boxes. We
do not guess; we set them aside and report how many.

**Terms:** burst boxes = rectangles around each burst, drawn automatically by the dataset authors' program (it looks for patches much brighter than their surroundings), not by people. Format: one line per box with a class number and the box's centre, width and height (YOLO format, made for object detection). We use them only to decide each image's label and for the hidden-burst test. Quarantine = set aside with a recorded reason, never used for training or testing.

**Likely question:** How many did you exclude? → 310 of the 8,872 drone recordings (8,060 images), because they had no annotated burst; 215 of them are DJI.

**Evidence:** VERIFIED, `artifacts/audit/quarantine_by_reason_and_tag.csv`

*Handoff:* "With labels defined, the next risk is fooling ourselves in how we split the data."

---

## Section 2 — Making the experiment trustworthy

## Slide 6: Noise copies of one recording must stay in one split

**The one thing the audience should remember:** A random split would leak test recordings into
training.

**On the slide:**
- Wrong: shuffle images → same recording in train and test
- Right: all 26 noise versions, and blocks of 20 neighbouring samples, go to one split
- 646 groups: 450 train / 98 validation / 98 test
- Automated test fails on any overlap

**Visual:** TO CREATE: leakage diagram (wrong vs. right).

**Say:** If a recording's clean version is in training and its noisy version is in the test set, the
test is not a real test. We split by recording group, freeze the split, and never change it.

**Terms:** training set = images the model learns from (70%). Validation set = images used to make every choice: which epoch to keep, which settings, which final models (15%). Test set = images used once at the very end for the honest score (15%). Group = a recording's 26 noise copies plus its 20 neighbouring recordings, which always stay together. Leakage = the test set containing near-copies of training images, which makes scores look better than they are. Split hash (fingerprint) = a code that changes if the split ever changes, so we can prove it stayed frozen.

**Likely question:** Is grouping by sample enough? → Not quite, so we went further: neighbouring sample numbers look like slices of one longer recording, so blocks of 20 neighbours stay in the same split. The dataset has no recording ID, so a little risk remains, and we say so.

**Evidence:** VERIFIED, `docs/SPLIT_PROTOCOL.md` (split hash `ddfcbce03785a3af`)

## Slide 7: A simple baseline tells us whether the CNN is doing anything clever

**The one thing the audience should remember:** Every CNN number is shown next to a trivial baseline.

**On the slide:**
- Majority class
- Brightness/energy features + logistic regression

**Numbers (validation, SNR 10–20 dB, 395 images):** majority 0.651 accuracy; brightness (one number)
0.825; energy (39 numbers) 1.000; scratch CNN 0.997; pretrained ResNet18 1.000.

**Visual:** TO CREATE: bar chart from `artifacts/results/compare_val_snr10to20.csv`.

**Say:** Before trusting a neural network's score, we check what a rule based only on overall
brightness achieves. Here, 39 brightness numbers and a straight-line classifier got every clean
validation image right. Our CNN matched that but did not beat it.

**Terms:** baseline = a deliberately simple method to compare against. Majority class = always answer drone, the bigger class. Logistic regression = the simplest classifier: a weighted sum of a few numbers turned into a yes/no answer, a straight dividing line; it cannot see shapes. Brightness (one number) = the image's average pixel value. Energy (39 numbers) = simple brightness statistics: average, spread, brightest and darkest levels, and average brightness along rows and columns. Accuracy = share of images classified correctly. VALIDATION = these numbers come from the validation set. SNR 10–20 dB = only the clean images.

**Evidence:** VALIDATION ONLY, `docs/RESULTS.md` Table 1

## Slide 8: The two classes were recorded in different places, and that limits our claims

**The one thing the audience should remember:** Drone = anechoic chamber, background = university
building; the model may partly learn the room.

**On the slide:**
- Background images are brighter than drone images at high SNR (160.9 vs 128.5 at +20 dB)
- With every drone burst painted over, the CNN still says "drone" 98.8% of the time at high SNR
- Between −10 and −4 dB hiding the bursts does remove the detections

**Visual:** `artifacts/figures/presentation/brightness_by_snr.png` (from
`artifacts/results/intensity_by_class_and_snr_train.csv`) and `hidden_burst_by_snr.png` (from
`artifacts/results/masked_bursts_a1_scratch_cnn_val_all_snr.json`).

**Say:** This is the main limitation of the dataset and we want to state it ourselves. The drone systems
were recorded in an anechoic chamber, a room without echoes, and the background in a university
building, so drone versus background is also chamber versus building. The left chart shows that at high
SNR the background images are simply brighter, and the gap closes as noise is added. On the right we
painted over every annotated drone burst and asked a CNN trained on clean images again: at high SNR it
still said drone almost every time, so it was not looking at the bursts. Only between about −10 and
−4 dB did hiding the bursts remove its detections.

**Terms:** anechoic chamber = a room lined with material that absorbs radio waves: no echoes, no outside signals. Confound = a hidden difference between the classes that a model can use instead of the real signal; here the room. Mean pixel value = average brightness on a 0–255 scale. Hidden-burst test = we painted every annotated burst over with background pixels from the same image and asked the model again; if it still says drone, it is not looking at the bursts.

**Likely question:** Then what is the result worth? → It shows how well these methods separate these recordings and how the two models compare under noise. Trained on all noise levels, our CNN beats the brightness rule (0.966 against 0.911 validation accuracy) and does respond to the bursts: hiding them cut its drone detections by more than half. It does not show that this would work in a real, busy radio environment.

**Evidence:** VALIDATION ONLY, scratch CNN only, `docs/RESULTS.md` and `docs/CONFOUNDS_AND_LIMITATIONS.md` §8

*Handoff:* "With a split we trust, here are the two models."

---

## Section 3 — Models and training

## Slide 9: A CNN slides small filters over the image to find local patterns

**The one thing the audience should remember:** Early layers find edges and blobs; deeper layers
combine them into burst patterns.

**Visual:** a small worked example drawn with native shapes (an 8×8 pattern, a 3×3 vertical-line filter,
ReLU, 2×2 max pooling).

**Say:** A convolution layer slides small 3 by 3 filters over the image. At each position the filter
gives a score for how well the patch underneath matches its pattern, which produces a feature map; here
a vertical-line filter lights up exactly where the bright burst is. The network learns the filter values
itself during training. Pooling then keeps only the strongest response in each 2 by 2 block, which
halves the image and makes the network care less about exactly where a pattern is. Early layers find
edges and streaks; deeper layers combine them into patterns like a series of bursts.

**Terms:** convolution = sliding a small filter over the image and scoring each position. Filter (kernel) = a tiny grid of numbers, here 3×3, that responds to one pattern such as a vertical line. Weights = those numbers; training adjusts them. Feature map = the grid of scores, showing where the pattern is. ReLU = keeps positive scores and sets negative ones to zero. Pooling = keeps the strongest score in each 2×2 block, halving the size.

**Evidence:** n/a (concept)

## Slide 10: Our scratch CNN — four convolution stages, trained from random weights

**The one thing the audience should remember:** We designed and trained this network ourselves with no
pretrained weights.

**On the slide:**
- 224×224 → 112 → 56 → 28 → 14, channels 32 → 64 → 128 → 256, then average pooling and 2 outputs
- 388,834 parameters (ResNet18 has 11,177,538)

**Say:** Our own network has four stages. Each applies 3 by 3 filters, batch normalisation to keep
training stable, a ReLU, and max pooling that halves the image: 224 pixels wide becomes 112, 56, 28 and
finally 14, while the number of feature maps grows from 32 to 256. Average pooling turns those maps into
256 numbers and a final layer gives two scores, drone and background. It has about 389 thousand
parameters, all random at the start: no pretrained weights anywhere. We train it with cross-entropy loss
and the AdamW optimiser, and keep the epoch that scores best on validation data.

**Terms:** channel = one feature map; more channels means more patterns detected at once (32 up to 256). BatchNorm (batch normalisation) = rescales values between layers so training stays stable. ReLU = sets negative values to zero. MaxPool = keeps the largest value in each 2×2 block, halving the image. Average pooling = averages each feature map over the whole image into one number. Parameters = all the adjustable weights in the network. Random weights = the network starts knowing nothing.

**Evidence:** VERIFIED, output of `python -m drone_rf.cli model-summary`

## Slide 11: ResNet18 reuses ImageNet knowledge through transfer learning

**The one thing the audience should remember:** We start from weights learned on photos, replace the
last layer, train the head, then fine-tune.

**On the slide:**
- Skip connections in one picture
- Freeze → train head → unfreeze at lower learning rate
- Grayscale copied to three channels

**Terms:** ResNet = residual network. Skip connection = each block adds its input back to its output, so it only learns a correction (the residual) and deep networks train well. ImageNet = 1.2 million everyday photos in 1,000 categories; ImageNet weights = what ResNet18 learned from them. Transfer learning = reusing those weights for a new task. Head = the last layer, replaced by a 2-class one. Backbone = all the layers before it. Freeze = keep weights fixed. Fine-tune = let all weights adjust slightly. Learning rate = how big each adjustment step is. Epoch = one pass over all training images. Macro-F1 = a score from 0 to 1 that weights both classes equally (explained on the results slide).

**Likely question:** Why would photo features help on spectrograms? → The early layers of an ImageNet network detect edges, lines and textures, and drone bursts are bright lines on a textured background. Whether that helps had to be measured: with noisy training data ResNet18 made about a quarter of our CNN's test errors, but we cannot yet say whether that comes from pretraining or from its bigger architecture.

**Say:** ResNet18 is a standard 18-layer network. Its trick is the skip connection: each block adds its
input back to its output, so the block only has to learn a correction, which makes deep networks much
easier to train. It was pretrained on ImageNet photos, so its early layers already detect edges and
textures. We copy our grayscale image into three channels, replace the last layer with a new two-class
layer, and first train only that layer with everything else frozen. Then we unfreeze the whole network
and fine-tune it gently, at a ten times smaller learning rate, stopping when validation stops improving.
For the final model that meant 2 head-only epochs and then fine-tuning, keeping epoch 7 of 8.

**Evidence:** final model (C1b, all noise levels, Colab): validation macro-F1 0.911 after 2 head-only
epochs, 0.949 after the first fine-tuning epoch, best 0.979 at epoch 7 of 8
(`artifacts/runs_colab/c1b_resnet18_all_snr/epochs.jsonl`). Earlier clean-image run (B1): 3 head-only
epochs reached 0.989; the first fine-tuning epoch reached 1.000; training stopped after 6 fine-tuning
epochs and kept epoch 5 (VALIDATION ONLY, `docs/RESULTS.md`)

## Slide 12: How we trained and chose settings without touching the test set

**The one thing the audience should remember:** All choices were made on validation data; the test set
was used once, at the end (2026-12-10).

**Visual:** the final models' curves, `artifacts/figures/val_all_snr_colab/c1_scratch_cnn_all_snr_curves.png`
and `c1b_resnet18_all_snr_curves.png`.

**Say:** These are the training curves of our two final models, both trained on images at all noise
levels. Each epoch we measured loss and accuracy on the validation set and kept the best epoch: epoch 10
for the scratch CNN and epoch 7 for ResNet18. Each run took about three minutes on a Colab GPU. Nothing
here looked at the test set. One lesson came before these runs: trained on clean images only, the same
scratch CNN reached just 0.713 accuracy on noisy validation images, so training on all noise levels was
the biggest single improvement in the project.

**Terms:** epoch = one pass over all 7,195 training images. Training curve = loss and accuracy after each epoch. Loss (cross-entropy) = how wrong the model's answers are; training lowers it. Kept epoch = the epoch with the best validation macro-F1, saved as the final model. Colab GPU = Google's free online computer with a graphics card, much faster than a laptop processor. C1 and C1b = our names for the final scratch CNN and the final ResNet18, both trained on all noise levels.

**Evidence:** final runs on Colab (`artifacts/runs_colab/<run>/meta.json`): scratch CNN 10 epochs, kept
epoch 10, 2.9 minutes; ResNet18 2 head-only + 6 fine-tuning epochs, kept epoch 7, 2.8 minutes. Earlier
laptop runs on clean images: scratch CNN 18 epochs, best at epoch 13, 43 minutes on CPU; ResNet18 9
epochs, best at epoch 5, 24 minutes (`docs/RESULTS.md`)

## Slide 12a: We tuned one thing at a time, and logged every run

**The one thing the audience should remember:** Each tuning run changed exactly one setting against
the same baseline, and every run, including failed ones, is in the experiments log.

**On the slide:**
- Data preparation: random crop, time masking, frequency masking, all combined (no flips: a flipped
  spectrogram is not a real recording)
- Training: learning rate ×⅓ and ×3, weight decay ×100, batch size 64
- Same 6-epoch budget for every run, all SNR levels, validation data only
- Result: **no single change beat the baseline** (T0 macro-F1 0.940; best change T7 weight decay
  0.937; masking, learning rates and batch 64: 0.888–0.927)
- Masking and learning-rate changes mostly turned misses into false alarms (T2–T6: drone recall
  0.986–0.996 against 0.976, false-positive rate 0.163–0.273 against 0.110)

**Visual:** the table in `docs/RESULTS.md` Table 5 (from `artifacts/results/tuning_log.csv`;
TO CREATE if time allows: a bar chart of validation macro-F1 per tuning run from that file).

**Say (speaker notes):** The assignment asked us to try different transforms and hyperparameters and
to log how they changed loss and accuracy. We tuned on images at all noise levels, because on clean
images every model already scores about 100% and nothing could improve. Every run starts from the same
baseline and changes one setting, and the command that trains the runs also writes the log, so no
number was typed by hand. The honest result is that none of the eight changes beat the baseline: the
closest, a stronger weight decay, scored 0.937 against 0.940, which is within noise. Six epochs is a
screening budget, so this says these changes did not help at that budget on one run each, not that
augmentation never helps. A full 10-epoch run of the closest change was not made.

**Terms:** augmentation = slightly changing training images (here: random crop, blanking a narrow band along either image axis) so the model generalises. Hyperparameter = a training setting chosen by us, not learned: learning rate (step size), weight decay (a penalty that keeps weights small), batch size (images per update). T0 to T8 = the nine tuning runs; T0 is the unchanged baseline. Drone recall = share of real drone images the model found. False-positive rate = share of background images wrongly called drone. Screening budget = only 6 epochs per run, to compare many settings quickly.

**Likely question:** Why not flip the images like in normal image augmentation? → A flipped spectrogram reverses time or frequency, so it shows something no real radio recording could produce. We only tried small crops and narrow masked bands, and none of them beat the baseline.

**Evidence:** VALIDATION ONLY, Colab GPU 2026-12-03: `artifacts/results/tuning_log.csv`,
`docs/EXPERIMENTS.md` §3, `docs/RESULTS.md` Table 5 (configs in `configs/tuning/`)

*Handoff:* "Here is what happened on recordings the models had never seen."

---

## Section 4 — Results, limits, demo

## Slide 12b: None of the eight tuning changes beat the baseline

**The one thing the audience should remember:** We tried six tactics in eight runs, one change at a time
against the same baseline, and kept the baseline settings because nothing beat them.

**On the slide:** every tuning run (scratch CNN, all noise levels, 6 epochs each, validation data):

| Run | Tactic | What changed | Validation accuracy | Validation macro-F1 |
|---|---|---|---|---|
| T0 | baseline | nothing: learning rate 0.001, weight decay 0.0001, batch 32, no augmentation | 0.949 | 0.940 |
| T1 | random crop | each image shifted by up to 8 pixels in each direction | 0.941 | 0.932 |
| T2 | masking (time) | two bands up to 24 pixels wide blanked along the x-axis | 0.924 | 0.907 |
| T3 | masking (frequency) | the same along the y-axis | 0.939 | 0.927 |
| T4 | crop + both maskings | T1, T2 and T3 together | 0.914 | 0.893 |
| T5 | learning rate lower | 0.001 → 0.0003 | 0.919 | 0.899 |
| T6 | learning rate higher | 0.001 → 0.003 | 0.911 | 0.888 |
| T7 | weight decay | 0.0001 → 0.01 (×100) | 0.946 | 0.937 |
| T8 | batch size | 32 → 64 | 0.917 | 0.904 |

**Say:** Here is every tuning run. T0 is the baseline, and each other run changes exactly one thing.
Three are data augmentations: shifting the image slightly, and blanking out narrow bands along each image
axis, which hides a short stretch of time or a band of frequencies. T4 combines all three. The other runs
change training settings: a lower and a higher learning rate, a hundred times stronger weight decay, and a
bigger batch. None of them beat the baseline's macro-F1 of 0.940; the closest was weight decay at 0.937,
which is within noise. So the final models kept the baseline settings. Six epochs is a quick screening
budget with one run each, so this shows these changes did not help here, not that augmentation can never
help.

**Terms:** tactic = one kind of change we tested. Random crop = shifting the image by a few pixels so the
model does not rely on exact positions. Masking = blanking a narrow band of the image; along one axis it hides
a stretch of time, along the other a band of frequencies (the dataset does not say which axis is which, so the
code calls them x and y). Learning rate = how big each weight-update step is. Weight decay = a penalty that
keeps weights small, to reduce overfitting. Batch size = how many images go into each update. Validation
accuracy and macro-F1 = scores on the validation set; macro-F1 weighs both classes equally.

**Likely question:** Why did augmentation not help? → Masking can blank out the very burst that makes an
image a drone, while the label still says drone, and the 6-epoch budget is short. In practice it mostly
turned missed drones into false alarms: drone recall rose but the false-positive rate went from 0.110 to
0.163–0.273.

**Evidence:** VALIDATION ONLY, Colab GPU 2026-12-03, `artifacts/results/tuning_log.csv`, `docs/RESULTS.md`
Table 5

## Slide 13: With noisy training data, the pretrained ResNet18 beats the scratch CNN, and both beat a brightness rule

**The one thing the audience should remember:** Trained on all noise levels, ResNet18 makes far fewer
mistakes than our scratch CNN (half as many on validation, a quarter as many on the held-out test set),
and both clearly beat the brightness baseline.

**On the slide (validation, 1,671 images at all 26 noise levels, Colab GPU):**

| Model | Accuracy | Macro-F1 (95% interval) | Errors |
|---|---|---|---|
| Majority class | 0.684 | 0.406 (0.371–0.436) | — |
| 39 brightness numbers + logistic regression | 0.911 | 0.898 (0.874–0.918) | 149 |
| Scratch CNN (C1) | 0.966 | 0.961 (0.946–0.971) | 57 |
| Pretrained ResNet18 (C1b) | 0.982 | 0.979 (0.971–0.987) | 30 |

**Visual:** `artifacts/figures/val_all_snr_colab/snr_accuracy_val.png` (accuracy at each noise level
for all models; in this plot the brightness baseline is hidden behind the majority line, so leave it
out of the legend or say so) and the table above from `artifacts/results/compare_val_colab.csv`.
**Test set (evaluated once, 2026-12-10; 1,541 images, 98 groups, all 26 noise levels; 95% intervals by
group bootstrap):**

| Model | Accuracy | Macro-F1 (95% interval) | Drone recall | False-positive rate | Errors |
|---|---|---|---|---|---|
| Scratch CNN (C1) | 0.962 | 0.956 (0.939–0.968) | 0.963 | 0.040 | 58 |
| Pretrained ResNet18 (C1b) | 0.990 | 0.989 (0.980–0.994) | 0.992 | 0.015 | 15 |

The baselines were not evaluated on the test split (only the two chosen models were). Source:
`artifacts/results/<run>_test_overall.csv`; full account in `docs/RESULTS.md` "Test results".

**Say (speaker notes):** We trained both of our models on images at all noise levels and tested them on
validation images at all noise levels. The pretrained ResNet18 got 98.2% right and the scratch CNN
96.6%; a rule that only looks at overall brightness got 91.1%. ResNet18 made 30 mistakes on 1,671
images and the scratch CNN 57. We ran each model once, and the uncertainty ranges of their macro-F1
scores barely overlap, so we say ResNet18 is consistently better here, not that we have proven it.
Earlier, when both were trained only on clean images, neither was better: what we train on mattered
first, the choice of network second. After choosing these two models we ran them once on the test set,
recordings neither model had seen in any form. The scratch CNN got 96.2% and ResNet18 99.0%: 58 against
15 mistakes on 1,541 images, about the same as on validation, and here the uncertainty ranges no longer
overlap. It is still one training run per model.

**Terms:** C1 = final scratch CNN, C1b = final pretrained ResNet18, both trained on all 26 noise levels (A1 and B1 were the earlier clean-only versions; A0 the baselines). Accuracy = share correct. Precision = of the images called drone, how many really were. Recall = of the real drone images, how many were found. F1 = one score combining precision and recall. Macro-F1 = the average of the drone F1 and the background F1, so the bigger class cannot hide a weak smaller one: always saying drone gets 0.684 accuracy but only 0.406 macro-F1. 95% interval = the range the true score probably lies in, computed by resampling whole recording groups. False-positive rate = background images wrongly called drone. TEST = the held-out test set, used once.

**Likely question:** Is ResNet18 better because it is pretrained? → We do not know. It differs from our CNN in two ways at once: ImageNet weights, and a much bigger network with skip connections. Training a ResNet18 from random weights would separate the two; that is on our next-steps slide.

**Evidence:** VALIDATION, `docs/RESULTS.md` Table 4, `artifacts/results/compare_val_colab.csv`; TEST
(VERIFIED, evaluated once 2026-12-10), `docs/RESULTS.md` "Test results",
`artifacts/results/<run>_test_overall.csv`

## Slide 14: Where each model is wrong — confusion matrices

**The one thing the audience should remember:** ResNet18 has fewer false alarms and fewer missed drones
than the scratch CNN.

**On the slide:** two confusion matrices side by side (rows = true class, columns = predicted):
scratch CNN `[[510, 18], [39, 1104]]`, ResNet18 `[[520, 8], [22, 1121]]`, order [background, drone].

**Visual:** `artifacts/figures/val_all_snr_colab/c1_scratch_cnn_all_snr_confusion_val.png` and
`c1b_resnet18_all_snr_confusion_val.png` (made by `python -m drone_rf.cli figures` from the Colab
`metrics_val.json`). Test versions: `artifacts/figures/test_all_snr_colab/<run>_confusion_test.png`,
scratch CNN `[[456, 19], [39, 1027]]`, ResNet18 `[[468, 7], [8, 1058]]` (475 background, 1,066 drone).
The validation figures have an empty `hash=` stamp because that field was not in the metrics file; the
split hash is `ddfcbce03785a3af` and is in each run's `meta.json`.

**Say (speaker notes):** Each box counts validation images. Top right is false alarms: background
images called drone, 18 for the scratch CNN and 8 for ResNet18 out of 528. Bottom left is missed
drones: 39 and 22 out of 1,143. A missed drone and a false alarm are different mistakes, which is why
we count them separately. On the test set it was 19 and 7 false alarms out of 475, and 39 and 8 missed
drones out of 1,066.

**Terms:** confusion matrix = a 2×2 table: rows are the truth, columns are the model's answer. Diagonal = correct. Top right = false alarm (background called drone). Bottom left = missed drone (drone called background). VALIDATION and TEST = which set the counts come from.

**Likely question:** Which mistake is worse? → It depends on the use. Missing a drone matters most when protecting something like an airport; false alarms matter when every alarm sends someone to check. That is why we report both instead of only accuracy.

**Evidence:** VALIDATION, `artifacts/runs_colab/<run>/metrics_val.json`, `docs/RESULTS.md` Table 4;
TEST, `artifacts/runs_colab/<run>/metrics_test.json`, `docs/RESULTS.md` "Test results"

## Slide 15: Performance as noise increases

**The one thing the audience should remember:** Both networks are nearly perfect down to about −20 dB
and fail mainly at −30 and −28 dB; ResNet18 holds up better there.

**On the slide:** accuracy against noise level (SNR in dB) for the scratch CNN, ResNet18 and the
brightness baseline.

**Numbers (validation, accuracy by band; 127, 251, 570 and 723 images; `artifacts/runs_colab/*/predictions_val.csv`):**

| SNR band (dB) | Scratch CNN | ResNet18 | Brightness (39 numbers) |
|---|---|---|---|
| −30 and −28 | 0.764 | 0.835 | 0.528 |
| −26 to −20 | 0.948 | 0.988 | 0.857 |
| −18 to −2 | 0.986 | 0.991 | 0.930 |
| 0 to 20 | 0.992 | 0.999 | 0.982 |

**Numbers (test, evaluated once 2026-12-10, accuracy by band; 104, 223, 538 and 676 images;
`artifacts/results/<run>_test_per_snr.csv`; no baseline on test):**

| SNR band (dB) | Scratch CNN | ResNet18 |
|---|---|---|
| −30 and −28 | 0.692 | 0.913 |
| −26 to −20 | 0.924 | 0.982 |
| −18 to −2 | 0.987 | 0.996 |
| 0 to 20 | 0.997 | 1.000 |

- Test low-noise gap: at −30 to −26 dB (159 images) the scratch CNN is right on 0.748 and ResNet18 on
  0.931; those three levels hold 40 of the scratch CNN's 58 test errors and 11 of ResNet18's 15.
- Earlier result for contrast: the scratch CNN trained on clean images only scored 0.713 over all levels
  and found almost no drones below −16 dB (RESULTS.md Table 2).
- Suggested message: *what we train on mattered first, the network second.*

**Visual:** `artifacts/figures/val_all_snr_colab/snr_accuracy_val.png` and `snr_recall_drone_val.png`
(52–84 images per SNR level, so single points are noisy). Test version:
`artifacts/figures/test_all_snr_colab/snr_accuracy_test.png` (C1 and C1b only, 50–70 images per level);
show it next to the validation plot, labelled "test".

**Say (speaker notes):** Each dot is one noise level. From about −20 dB up, both networks get nearly
everything right and the gap between them is a few images. The difference is at the noisiest levels:
at −30 and −28 dB the scratch CNN is right on 76% of images and ResNet18 on 84%, and the brightness
rule on 53%. Each level has only 52–84 images, so we look at bands, not single points. The test set
shows the same shape with a wider gap: at −30 and −28 dB the scratch CNN is right on 69% and ResNet18
on 91%.

**Terms:** SNR (dB) on the x-axis = noise level; lower means more noise, −30 dB is the noisiest. Per level = 50 to 84 images at each noise level, so single points are rough; compare bands of levels. Legend names: c1_scratch_cnn_all_snr = scratch CNN (C1), c1b_resnet18_all_snr = ResNet18 (C1b), a0_energy = the 39-number brightness baseline.

**Likely question:** Why does it fail at −30 dB? → At −30 dB the added noise has 1,000 times the power of the signal, so the bursts are almost or completely buried. We have not shown whether they are truly invisible or just unlike what the model learned from.

**Evidence:** VALIDATION, `docs/RESULTS.md` Tables 2–4 and "Error galleries"; TEST, `docs/RESULTS.md`
"Test results", `artifacts/results/<run>_test_per_snr.csv`

## Slide 16: Failure cases

**The one thing the audience should remember:** Most mistakes are drones missed at −30 and −28 dB; the
scratch CNN also errs in the middle range, and ResNet18 is more often confidently wrong.

**On the slide:**
- Bar chart: errors per SNR level, false alarms against missed drones
- Counts: scratch CNN 57 errors (18 false alarms, 39 missed drones); ResNet18 30 (8, 22)
- At −30 and −28 dB: 30 of the scratch CNN's 57 errors and 21 of ResNet18's 30
- At 0 dB and above: 6 errors (scratch CNN, all missed drones) and 1 (ResNet18)
- 17 of ResNet18's 30 errors have a score above 0.9 or below 0.1, against 4 of 57 for the scratch CNN
- One or two example rows of misclassified spectrograms, with source sample and score

**Visual:** `artifacts/figures/errors/c1b_resnet18_all_snr_val/errors_by_snr.png` and
`artifacts/figures/errors/c1_scratch_cnn_all_snr_val/errors_by_snr.png`, and one SNR figure from each
folder, for example `snr_-30db.png` (all made by `python -m drone_rf.cli error-gallery`; validation
split only). The `index.md` in each folder lists the counts by SNR level.

**Say (speaker notes):** We looked at every validation image each model got wrong. Both networks fail
mostly where the noise is strongest: at −30 and −28 dB they miss drones whose signal is buried. The
scratch CNN also makes some false alarms across the middle noise levels, while ResNet18 makes few but,
when it is wrong, it is usually very sure. At 0 dB and above the scratch CNN misses six drone images and
ResNet18 one. This tells us where the models fail, not why: we have not yet compared the missed
images with the automatic burst boxes.

**Terms:** error gallery = every image a model got wrong, sorted by noise level. False alarm = background called drone; missed drone = drone called background. Score = the model's drone probability from 0 to 1 (not calibrated). Confidently wrong = a wrong answer with a score above 0.9 or below 0.1.

**Likely question:** Does the gallery tell you why the model failed? → No, only where: which images fail, at which noise level, and whether as a false alarm or a missed drone. The why is a hypothesis we then test, as the hidden-burst test did for the bursts.

**Evidence:** VALIDATION ONLY, `artifacts/figures/errors/<run>_val/` (`error_counts.csv`, `errors.csv`,
`index.md`) and `docs/RESULTS.md` "Error galleries"

## Slide 17: What this does and does not show

**On the slide:**
- Shows: separation of these recorded systems from this background, and the model comparison under
  added noise (validation: pretrained ResNet18 0.979 macro-F1, scratch CNN 0.961, brightness rule 0.898;
  test, evaluated once: ResNet18 0.989, scratch CNN 0.956)
- Does not show: real-world drone detection, unknown drone types, location of anything
- Labels are automatic; classes come from different environments

- Also does not show yet: why ResNet18 is better (pretraining or
  architecture), or what C1b uses (the hidden-burst test was run for the scratch CNN, not for C1b)

**Say:** What we can claim: on these recordings, these six drone systems can be told apart from this
background very accurately, even with a lot of added noise, and the pretrained ResNet18 did better than
our own network once both were trained on noisy images. What we cannot claim: anything about real-world
drone detection, unknown drone types, or where a transmitter is. Because the classes were recorded in
different rooms, part of what the models learn may be the room. We also do not know whether ResNet18 wins
because of pretraining or its architecture, and the labels were drawn automatically, not by people.

**Terms:** C1b = the final pretrained ResNet18. Pretraining versus architecture = ResNet18 differs from our CNN both in its ImageNet starting weights and in its bigger design with skip connections; we cannot yet tell which makes it better. Hidden-burst test = painting over the annotated bursts to see whether a model uses them. Automatic labels = the burst boxes were drawn by a program, not people.

**Evidence:** limitations are known now (`docs/CONFOUNDS_AND_LIMITATIONS.md`); findings from validation
data and the one test evaluation (2026-12-10) in `docs/RESULTS.md`

## Slide 17a: What we would do next

**The one thing the audience should remember:** The most important next step is testing on drone and
background signals recorded in the same real radio environment.

**On the slide:**
- Record drone and background signals in the same place, so the room can no longer give the answer away
- Train a ResNet18 from random weights, to tell whether pretraining or the architecture makes it better
- Repeat each model with several random seeds (one training run each so far)
- Run the hidden-burst test on ResNet18, with a control that paints over patches away from the bursts
- Use larger inputs: images are shrunk from 640 to 224 pixels, so thin bursts fade
- Use more of the data: 10,407 of the 333,164 images, so only 50–70 test images per noise level

**Say:** If we had more time, the first thing we would change is the data, not the model: we would test
on drone and background signals recorded in the same real radio environment, so that the recording room
could no longer give the answer away. Next, we would train a ResNet18 from random weights; that tells us
whether ResNet18 wins because of its ImageNet pretraining or simply because it is a bigger network with
skip connections. We would repeat every model with several random seeds, because each result so far comes
from one training run. We would run the hidden-burst test on ResNet18 too, with a control experiment.
And we would try larger input images, since shrinking from 640 to 224 pixels makes thin bursts fade, and
use more of the dataset, so each noise level has more than 50 to 70 test images.

**Terms:** random seed = the starting number for the randomness in training; different seeds give slightly different models, so repeats show how stable a result is. Control experiment = the same test with the key ingredient removed; here, painting over random patches away from the bursts. Input size = the images are shrunk from 640×640 to 224×224 pixels before the model sees them.

**Evidence:** `docs/RESULTS.md` ("Not yet run") and `docs/CONFOUNDS_AND_LIMITATIONS.md`; image counts
from `docs/DATASET_AUDIT.md`

## Slide 18: Live demo and questions

**The one thing the audience should remember:** The final model runs on an ordinary laptop CPU and
classifies a spectrogram it has never seen in about a second.

**On the slide:**
- One command: `python -m drone_rf.cli demo`
- Three test-split spectrograms, never used in training: a drone at +12 dB, a background at +8 dB, and
  a drone at −30 dB (the hard case)
- For each: the file name's true class, the model's answer and its drone score
- Models: GitHub Release `models-v1` (`python -m drone_rf.cli download-models`)

**Say:** Here is the final pretrained ResNet18 running live on this laptop. These three
spectrograms come from the test split, so the model never trained on them. The first is a drone at
plus 12 dB, the second is Wi-Fi and Bluetooth background, and the third is a drone at minus 30 dB,
where the drone is invisible to us. The file name tells you the true answer; the network only gets the
pixels. The scores are not calibrated probabilities, and three images are an illustration, not
evidence: the evidence is the test table you saw earlier. If the live demo is not possible, we open the
results notebook instead: it rebuilds every chart in this talk from the saved results in a few seconds.
Then we take questions.

**Terms:** CPU = the laptop's ordinary processor, no graphics card. Checkpoint = the saved file with a trained model's weights (c1b_resnet18_all_snr.pt). Test images = from the held-out test set, never used in training. Uncalibrated score = the model's 0-to-1 output; useful for ranking, but not a true probability.

**Likely question:** Can it detect a drone flying in this room? → No. It classifies prepared
spectrogram images from this dataset; there is no radio receiver in the loop.

**Evidence:** VERIFIED 2026-12-12 on the development server: `download-models` and `demo` run from the
release; drone scores of C1b on the three images 1.000, 0.000, 1.000 (C1: 1.000, 0.000, 0.542), equal
to the saved test predictions in `artifacts/runs_colab/<run>/predictions_test.csv`. Setup and rehearsal
steps: [LIVE_DEMO.md](LIVE_DEMO.md). Laptop timing is UNKNOWN until the rehearsal.

**Backup if the live demo is not possible:** open `notebooks/results_walkthrough.ipynb` and scroll
through it: it runs in seconds and every chart and table in this talk is in it.
