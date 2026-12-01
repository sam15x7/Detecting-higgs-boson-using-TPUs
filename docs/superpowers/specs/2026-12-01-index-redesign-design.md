# Landing page redesign (`index.html`): design

Date: 2026-12-01 · Branch: `claude/cool-davinci-52wnvd` · Status: awaiting approval

## Intent

Rebuild `index.html`, the GitHub Pages landing page, into a single page that explains this
repository to two readers at once:

- **A non-technical visitor.** They should leave knowing what the Higgs boson search is, why it is
  hard, and what this project does about it.
- **An engineer.** They should leave knowing exactly how the code works: data flow, tensor
  shapes, the three models, the TPU strategy, the metrics, and how to run it.

The visuals do the explaining. The text supports them.

## Goals

- One page with two depths of explanation and shared visuals.
- Every technical statement matches the code in this repo, with the file and function named.
- Interactive visuals that teach rather than decorate: a 3D event display, linked charts and
  animated pipelines.
- Works on phones, laptops and large screens, and respects reduced-motion settings.

## Non-goals

- Changing the Python code, `README.md` or `architecture.md`. Mismatches between them and the
  code are reported to the owner separately.
- Running real training or producing real results.
- Build tooling, frameworks, analytics or a backend.

## Anti-goals (a failure even if the page "works")

- Any claim on the page that the code contradicts. The current page has several: GELU, a
  residual 512→256→128→64 MLP, label smoothing, cosine decay and 2,048-per-core batches.
- Illustrative or simulated data presented as measured.
- Expected numbers presented as achieved.
- Effects that hide the meaning, or that make the page stutter on mid-range phones.

## Constraints

- One static file at the repo root. GitHub Pages serves it as-is, so there is no build step.
- External loads are limited to Google Fonts. No JS libraries: vanilla JS, Canvas 2D and inline
  SVG.
- The text must still make sense without JS: all prose is in the HTML, and visuals fall back to
  their captions.

## Approaches considered

1. **Two-depth explorable (chosen).** One scrolling story. Each chapter has one main visual, a
   plain-language explanation and an "Under the hood" panel for engineers.
   - A global switch (Simple ↔ Technical) expands or collapses every engineer panel and turns
     on technical annotations inside the visuals.
   - Each panel can also be opened on its own.
   - Trade-off: there's one shared story and nothing is duplicated, but the switch must be easy
     to find. A choice in the hero plus a sticky control handle that.
2. **Two separate tracks.** A story in the first half and an engineering reference in the second.
   Simpler to build, but it splits the audience:
   - Engineers skip the story.
   - Non-technical readers stop halfway.
   - The link between the physics and the code is lost.
3. **Dashboard with tabs** (Physics · Data · Model · TPU · Metrics). Dense and good for engineers,
   but it has no story, so it loses the non-technical reader.

Approach 1 is chosen because the request is one page for both audiences, and it's the only option
where both readers follow the same story at different depths. The owner described outcomes and
left the how to Claude, so this was Claude's call.

## Decided with the owner

The headline numbers are shown as **expected benchmarks (per `architecture.md`)**:

- 87% accuracy
- AMS ≈ 3.60
- 2–3× TPU training speed-up

They sit next to the published reference from the original HIGGS paper, where deep networks reach
AUC ≈ 0.88. Every visual that uses simulated values carries an **Illustration** label.

## Page structure

**Sticky top bar:** project mark, chapter progress, depth switch (Simple | Technical) and a GitHub
link. Wide screens also get a side rail of chapter dots.

0. **Hero: live 3D detector event display** (canvas).
   - What it shows: concentric detector layers, a collision flash, curved tracks, jets as cones
     with calorimeter towers, highlighted b-jets, and a dashed arrow for missing energy.
   - Interaction: it auto-rotates and can be dragged to orbit. A new event appears every few
     seconds, either signal-like or background-like, with an illustrative "network score" meter.
   - Choice buttons: "Explain it simply" / "Show me the engineering". These set the depth switch.
   - Key facts: 11M simulated collisions · 28 measurements each · 3 network designs · 1,024 events
     per training step.
1. **The challenge: same ingredients, different recipe.** Animated decay chains, side by side:
   - Signal: gg → H⁰ (425 GeV) → W∓H± (325 GeV) → W∓W±h⁰ (125 GeV) → W∓W±bb̄.
   - Background: gg → tt̄ → W∓W±bb̄.
   - Both flow into one identical "what the detector sees" box: 1 lepton, 1 invisible neutrino and
     4 jets, 2 of them from b-quarks.
   - Engineer panel: the processes, the final state ℓνjjbb̄, and the source (Baldi, Sadowski &
     Whiteson, *Nature Communications* 5, 4308, 2014). Notes that the data is Monte Carlo
     simulated and roughly balanced between the classes.
2. **What the detector writes down: 28 numbers.** Linked views of one example event.
   - Two detector views: end-on (transverse) and side-on (longitudinal).
   - A 28-cell "fingerprint": 3 lepton + 2 missing energy + 16 jet (4 jets × pT, η, φ, b-tag)
     + 7 reconstructed masses = 28.
   - Hovering or tapping a cell highlights its object and draws the quantity: the φ angle, the η
     angle or the pT length.
   - Below: seven small schematic histograms of the reconstructed masses, signal vs background,
     showing which ones separate the classes:
     - Signal peaks: m_bb ≈ 125, m_Wbb ≈ 325 and m_WWbb ≈ 425 GeV.
     - Background peaks: m_jjj and m_jℓν at the top-quark mass, ≈ 173 GeV.
     - Both classes: m_jj and m_ℓν at the W mass, ≈ 80 GeV.
   - Engineer panel: `HiggsDataset.FEATURE_COLUMNS`, the CSV layout (label + 28 values), and the
     21 low-level + 7 high-level split. Notes that in the paper, deep networks using only the 21
     raw features matched the full 28.
3. **From 11 million rows to training batches.** An animated pipeline, in order:
   1. Read `HIGGS.csv` in chunks of 100,000 rows.
   2. Stratified 80/10/10 split (≈ 8.8M / 1.1M / 1.1M).
   3. z-score normalization, fitted on the training data only.
   4. tf.data: shuffle, batches of 1,024 with `drop_remainder`, prefetch.
   5. Send to the TPU.

   Each stage card opens its details. A mini chart shows the data before and after
   normalization. Engineer panel: the functions and parameters in `data_loader.py`, and the
   8,593 steps per epoch. Notes that UCI's convention uses the last 500k rows as the test set,
   while this repo samples a random stratified 10%.
4. **The brain: three network designs.** An architecture explorer with three tabs:
   - **MLP (`HiggsClassifier`):** 28 → 512 → 256 → 128 → 1. Each hidden layer is Dense+ReLU →
     BatchNorm → Dropout 0.3. Animated activations; 182,785 parameters.
   - **ResNet (`ResNetHiggs`):** a shared layer turns each of the 28 inputs into a 128-wide vector.
     Then 3 residual blocks, then flatten (28 × 128 = 3,584) → 1. Shapes are shown and the skip
     connections are animated.
   - **DenseNet (`DenseNetHiggs`):** a channel-width "sawtooth" (64 → 192 → 96 → 224 → 112 → 240 →
     120) that shows growth of 32 per layer and the halving transitions.

   Parameter counts are verified by building the models in TensorFlow. If TensorFlow isn't
   available, they're computed from the layer definitions and labelled as such.
5. **Why TPUs.** Three visuals:
   - **Data parallelism:** a batch of 1,024 is split into 8 × 128 across 8 cores. Gradients are
     computed in parallel, combined in an all-reduce ring, and every core gets the same update.
   - **Systolic array:** shown at 8 × 8. The real matrix unit (MXU) is 128 × 128 = 16,384
     multiply-accumulates per cycle.
   - **Fallback flow from `setup_tpu()`:** TPU → GPU (MirroredStrategy) → CPU (OneDeviceStrategy).

   Plus a badge for the expected 2–3× training speed-up.
6. **The training loop and its safety nets.** Illustrative train and validation loss curves, with
   a scrubber to step through epochs.
   - Markers for ReduceLROnPlateau (×0.5, patience 2, minimum 1e-7), ModelCheckpoint (best
     val_loss) and EarlyStopping (patience 5, restores the best weights).
   - A step plot of the learning rate.
   - Engineer panel: the `Trainer` options (Adam / SGD / RMSprop, binary cross-entropy, metrics
     plus `AMSMetric`), the callbacks and TensorBoard.
7. **Keeping score: the AMS lab.** The interactive centrepiece.
   - Illustrative score histograms (signal vs background) with a draggable threshold.
   - These linked views update live:
     - A 100-dot icon array of TP / FP / TN / FN.
     - Bars for precision, recall and accuracy.
     - The AMS-vs-threshold curve, with the optimum marked. This is what
       `calculate_ams_optimized()` searches for.
     - The ROC curve, with the current operating point.
     - The AMS formula with live numbers (b_reg = b + 1/b_r², b_r = 0.1, as implemented).
   - A slider for "how well the network separates", to show why better models score higher.
8. **Expected results.** Two cards:
   - **"Expected for this repo (`architecture.md`)":** accuracy, AMS and minutes per epoch for MLP,
     ResNet and DenseNet, plus the TPU speed-up. Badged "Expected · not yet measured".
   - **"Published reference (Baldi et al. 2014)":** AUC bars:
     - Deep network: 0.88 (all 28 features).
     - Deep network: 0.88 (only the 21 raw features).
     - Shallow network / boosted trees: ≈ 0.81.

     Includes a plain-language explanation of AUC.
9. **Inside the codebase.** An interactive module map in SVG.
   - Files are nodes, sized by lines of code and coloured by role. Edges are imports.
   - Clicking a file shows its purpose, its key classes and functions, and its tests (14 unit
     tests in `test_model.py`).
10. **Run it yourself.** Steps with copy buttons that match the code as it is today:
    1. Clone the repo.
    2. `pip install -r requirements.txt`.
    3. Download `HIGGS.csv.gz` from the UCI page into `data/`.
    4. Put the modules into a `src/` package. The code imports `src.*` and uses relative
       imports. Copy the repo-root files: the zip's copy of `model.py` is older than the fixed one
       at the root.
    5. A Python API example using `HiggsDataset.get_loaders()` (which returns 3 loaders),
       `create_model()`, `Trainer` and `evaluate_model()`.

    Also a note on choosing the TPU runtime in Colab.
11. **Footer:** the citation (BibTeX from the README), the license, and links to the repo, the
    dataset, the paper and `architecture.md`.

### Cross-cutting

- The default depth is **Simple**. Each engineer panel shows a one-line teaser ("Under the hood →")
  that expands on its own. Technical mode expands them all.
- Glossary tooltips on jargon: lepton, jet, b-tag, neutrino, TPU, epoch, batch, AUC and so on.
- An "Illustration" badge on every visual that uses simulated values.
- The depth choice is remembered in localStorage (with guards) and can be set in the URL
  (`?depth=technical`).
- Animations run only while they're on screen. With reduced motion turned on they're paused and
  show play buttons. Canvases scale for high-density screens, capped at 2×.
- One colour legend across every visual:
  - Classes: signal amber, background azure.
  - Particles: lepton mint, neutrino violet (dashed), light jets ice-white, b-jets rose.
  - Reconstructed masses: gold.

## Visual direction

A dark "event display / control room" look, refined rather than neon:

- A near-black blue background with hairline rules.
- Monospace micro-labels with units.
- Data that glows against the dark.
- Editorial display type for headlines, which keeps the page warm and readable for
  non-technical readers.

This replaces the current Orbitron / cyberpunk styling.

## Verification

- Playwright checks:
  - Screenshots at desktop (1440 px) and phone (390 px) widths, in both depth modes.
  - No console errors and no horizontal overflow.
  - One run with reduced motion turned on.
- A fact-check list that traces every number on the page to a file and line, or to the paper.

## Calls made by Claude (open to correction)

- The default depth is Simple, and Technical mode is one click away or set by
  `?depth=technical`.
- The page is dark-only, to fit the event-display look.
- The "Run it yourself" section shows commands that work with today's layout. It doesn't show the
  README's `python train.py --tpu_name …`, because `train.py` has no command-line entry point.
- The "Run it yourself" section also says that on TensorFlow ≥ 2.16 (Keras 3),
  `create_model('resnet'|'densenet')` fails, and that `pip install tf-keras` plus
  `TF_USE_LEGACY_KERAS=1` fixes it. Both were verified with TF 2.22, and the parameter counts
  were verified the same way.
- The hero's "network score" is illustrative and labelled as such.
- The class balance is described as "roughly half and half (≈ 53 / 47)", per the public mirrors
  of the dataset.
- This design doc lives in `docs/superpowers/specs/`. It can be dropped before merging if the
  owner prefers.

## Left to the builder

Exact fonts and colours within the direction above, animation timing, copy wording, the shapes of
the illustrative distributions, and per-breakpoint layout details.
