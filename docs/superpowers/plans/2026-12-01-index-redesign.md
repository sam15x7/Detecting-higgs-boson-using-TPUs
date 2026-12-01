# Landing Page Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `index.html` with a single-file, two-depth explorable landing page. It explains
the HIGGS/TPU repo to non-technical readers and engineers, with interactive visuals tied
exactly to the code.

**Architecture:**
- One static `index.html` at the repo root, containing inline CSS, HTML for 10 chapters plus the
  hero and footer, and one `<script>` block per visual.
- A small core (`window.HiggsPage`) provides the depth switch, a seeded random-number generator,
  canvas setup, visibility-aware animation, glossary tooltips and the pure math (AMS, parameter
  counts).
- Each visual is a self-contained script that reads its own DOM root and exposes test hooks under
  `HiggsPage.hooks.<name>`.

**Tech Stack:** HTML5, CSS (custom properties, grid), vanilla ES2019 JS, Canvas 2D, inline SVG,
and Google Fonts (Fraunces, IBM Plex Sans, IBM Plex Mono). QA uses Node + Playwright
(pre-installed) and is not committed.

**Spec:** `docs/superpowers/specs/2026-12-01-index-redesign-design.md`

## Global Constraints

- There's one file, `index.html`, and no build step. External requests go only to
  `fonts.googleapis.com` / `fonts.gstatic.com`.
- Every technical claim matches the code: file and function named, values exactly as in the code.
- Expected numbers are always shown with an "Expected" badge: 87% / ~85% / ~86% accuracy, AMS
  3.60 / 3.40 / 3.50, 5 / 7 / 8 min per epoch, 2–3× training and 3–5× inference speed-up.
- Every visual that uses simulated values shows an "Illustration" badge.
- Published reference: Baldi, Sadowski & Whiteson, *Nature Communications* 5, 4308 (2014).
  Deep network AUC 0.88 with all 28 features, 0.88 with the 21 low-level ones, and ≈ 0.81 for the
  shallow network or boosted trees.
- Colour = meaning, with the same tokens everywhere:
  - Classes: `--sig #f5a524`, `--bkg #3fa7ff`.
  - Particles: `--lep #4ade80`, `--nu #b794f6` (dashed), `--jet #dbe7ff`, `--bjet #ff6b9a`.
  - Reconstructed masses: `--mass #e9c46a`.
  - Background: `--bg #070a12`.
- Depth state: `<html data-depth="simple|technical">`. The default is `simple`. It's set by
  `?depth=technical` and remembered in `localStorage['higgs-depth']`, with try/catch around it.
- Engineer panels are `<details class="tech">`. All of them open in technical mode and all close
  in simple mode, and the reader can still toggle any one.
- Animations run only while on screen. With `prefers-reduced-motion: reduce` they draw one static
  frame and show a play button. Canvas DPR is capped at 2.
- The layout works from 360 px to 1920 px wide with no horizontal page scroll.
- Copy is plain English first. Jargon in the simple layer gets a glossary tooltip
  (`[data-term]`).

## Review Focus

1. **Touch scrolling over the hero canvas.** Vertical swipes must scroll the page, and only
   horizontal drags rotate the detector (`touch-action: pan-y`). Owned by Task 2.
2. **Resize and orientation change.** Canvases re-layout crisply, so the backing store equals
   the CSS size × DPR after a resize. Owned by Task 1 (`setupCanvas`).
3. **`localStorage` throws** (private mode or blocked storage). The depth switch still works.
   Owned by Task 1.
4. **Keyboard-only use.** Feature cells, model tabs, pipeline stages, the threshold slider and the
   epoch scrubber are all reachable and operable from the keyboard. Owned by Tasks 4, 5, 6, 8
   and 9.
5. **Off-screen animation.** Scrolling a visual out of view stops its animation loop. Owned by
   Task 1 (`animate`), and checked in Task 2.

---

## QA harness (session-only, not committed)

**File:** `$SP/qa/check.mjs`, where
`SP=/tmp/claude-0/-home-user-Detecting-higgs-boson-using-TPUs/7258b8bd-7a82-5175-a8ff-d93383ae5ddc/scratchpad`.

- Run it with `node $SP/qa/check.mjs <task-number|all>`.
- It serves the repo directory from a tiny Node static server on `http://127.0.0.1:<random port>`,
  so the page gets a secure context (needed for clipboard checks). It loads `/index.html` in
  Chromium at 1440×900.
- Each task registers checks as `check(task, name, async ({open}) => { … })`.
- `open(query = '', {viewport, reducedMotion, javaScriptEnabled, initScript, permissions})`
  returns a fresh page in a fresh browser context.
- Assertion helpers: `eq(a, b, msg)` (deep equality), `ok(v, msg)` and `near(a, b, tol)`.
- It fails a check on any `pageerror`, or on any `console.error` other than a font network error.
- It prints `PASS <task> <name>` or `FAIL <task> <name>: <reason>`, and exits non-zero if anything
  failed.

---

### Task 1: Skeleton, design system, depth switch and core utilities

**Files:**
- Replace: `index.html`
- Test: `$SP/qa/check.mjs` (create the harness and add the Task 1 checks)

**Interfaces:**
- **Produces:**
  - `HiggsPage.depth.get(): 'simple'|'technical'`, `HiggsPage.depth.set(mode)` and
    `HiggsPage.depth.onChange(cb)`.
  - `HiggsPage.rng(seed:number): () => number`, using mulberry32.
  - `HiggsPage.setupCanvas(canvas): {ctx, w, h, dpr, resize()}`. It redraws through the
    caller's `onResize` and has a ResizeObserver.
  - `HiggsPage.animate(rootEl, frame:(t,dt)=>void, {onStatic?}): {play(), pause(), running():boolean}`.
  - `HiggsPage.reducedMotion(): boolean`.
  - `HiggsPage.hooks = {}`.
  - CSS components: `.chapter`, `.plain`, `details.tech`, `.badge-illus`, `.badge-expected`,
    `.viz`, `.viz-caption` and `[data-term]` tooltips.
- **Content:** the sticky top bar with a progress line, the depth switch
  (`[data-depth-set="simple|technical"]`) and a GitHub link. Wide screens get a chapter dot rail.
  Hero copy and the fork buttons go in too. The 10 `section.chapter` shells use these ids, in
  order, each with a heading, plain prose and a `details.tech` panel holding the engineer prose
  from the spec: `challenge`, `features`, `pipeline`, `models`, `tpu`, `training`, `ams`,
  `results`, `code`, `run`. Then the footer (citation, license, links) and a `<noscript>` note.

- [ ] **Step 1: Write the failing checks (Task 1)**

```js
check(1,'chapters',      async({open})=>{const p=await open(); eq(await p.$$eval('section.chapter',e=>e.map(x=>x.id)),
  ['challenge','features','pipeline','models','tpu','training','ams','results','code','run']);});
check(1,'default simple',async({open})=>{const p=await open(); eq(await p.evaluate(()=>document.documentElement.dataset.depth),'simple');
  eq(await p.$$eval('details.tech[open]',e=>e.length),0);});
check(1,'switch',        async({open})=>{const p=await open(); await p.click('[data-depth-set="technical"]');
  eq(await p.$$eval('details.tech',e=>e.every(d=>d.open)),true);});
check(1,'url param',     async({open})=>{const p=await open('?depth=technical'); eq(await p.evaluate(()=>HiggsPage.depth.get()),'technical');});
check(1,'persist',       async({open})=>{const p=await open(); await p.click('[data-depth-set="technical"]'); await p.reload();
  eq(await p.evaluate(()=>HiggsPage.depth.get()),'technical');});
check(1,'storage throws',async({open})=>{const p=await open('',{initScript:()=>{Object.defineProperty(window,'localStorage',{get(){throw new Error('blocked')}})}});
  await p.click('[data-depth-set="technical"]'); eq(await p.evaluate(()=>HiggsPage.depth.get()),'technical');});
check(1,'no overflow 390',async({open})=>{const p=await open('',{viewport:{width:390,height:844}});
  ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));});
check(1,'glossary',      async({open})=>{const p=await open(); await p.focus('[data-term]'); ok(await p.isVisible('[role=tooltip]'));});
check(1,'rng seeded',    async({open})=>{const p=await open(); eq(await p.evaluate(()=>{const a=HiggsPage.rng(7),b=HiggsPage.rng(7);return a()===b()&&a()===b();}),true);});
check(1,'canvas resize', async({open})=>{const p=await open(); await p.setViewportSize({width:800,height:900}); await p.waitForTimeout(300);
  ok(await p.evaluate(()=>[...document.querySelectorAll('canvas')].every(c=>!c.clientWidth||Math.abs(c.width-Math.round(c.clientWidth*Math.min(devicePixelRatio,2)))<=1)));});
check(1,'no-js readable',async({open})=>{const p=await open('',{javaScriptEnabled:false}); ok((await p.textContent('#challenge')).length>200);});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 1`.
  Expected: FAIL on `chapters`, since the old page has no `section.chapter`.
- [ ] **Step 3: Implement the skeleton, tokens, typography, core JS and all chapter prose in
  `index.html`.**
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 1`.
  Expected: every Task 1 check prints PASS.
- [ ] **Step 5: Commit.** `git add index.html && git commit -m "Rebuild landing page skeleton with two-depth explanations"`

### Task 2: Hero 3D detector event display

**Files:**
- Modify: `index.html` (the `#hero-viz` block and a `<script id="js-hero">`)
- Test: add the Task 2 checks to `$SP/qa/check.mjs`

**Interfaces:**
- **Consumes:** `setupCanvas`, `animate` and `rng` from Task 1.
- **Produces:** `HiggsPage.physics.makeEvent(kind:'signal'|'background', rand): Event`, where:
  - `Event = {kind, lepton:{pt,eta,phi}, met:{pt,phi}, jets:[{pt,eta,phi,btag:boolean}×4], soft:[{pt,eta,phi,q}]}`.
  - `pt` is in GeV, `phi` in [−π, π] and `eta` in [−2.5, 2.5].
  - Exactly 2 jets have `btag: true`.

  Also produces `HiggsPage.hooks.hero = {yaw():number, eventKind():string, score():number, running():boolean}`.
- **Rendering:**
  - Perspective projection of a detector with its beam axis along z: tracker, EM calorimeter,
    hadronic calorimeter and muon layers, drawn as faint ring and line wireframes.
  - Helical tracks with radius ∝ pT.
  - Jets as cones of tracks plus calorimeter towers. b-jets in `--bjet`.
  - The lepton in `--lep`.
  - Missing energy (MET) as a dashed `--nu` arrow in the transverse plane.
  - Glow comes from `globalCompositeOperation='lighter'`.
  - It auto-rotates. Pointer drag orbits, with `touch-action: pan-y`. A new event appears every
    5 s.
- **HUD:** an illustrative "network score" meter that blends from azure to amber. It carries the
  Illustration badge.

- [ ] **Step 1: Write the failing checks (Task 2)**

```js
check(2,'event shape',async({open})=>{const p=await open(); const e=await p.evaluate(()=>HiggsPage.physics.makeEvent('signal',HiggsPage.rng(1)));
  eq(e.jets.length,4); eq(e.jets.filter(j=>j.btag).length,2); ok(e.met.pt>0);});
check(2,'draws',      async({open})=>{const p=await open(); await p.waitForTimeout(800);
  ok(await p.evaluate(()=>{const c=document.querySelector('#hero-canvas'),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;for(let i=3;i<d.length;i+=16)if(d[i]>0)n++;return n>500;}));});
check(2,'drag orbits',async({open})=>{const p=await open(); const y0=await p.evaluate(()=>HiggsPage.hooks.hero.yaw()); const b=await p.locator('#hero-canvas').boundingBox();
  await p.mouse.move(b.x+b.width/2,b.y+b.height/2); await p.mouse.down(); await p.mouse.move(b.x+b.width/2+150,b.y+b.height/2,{steps:5}); await p.mouse.up();
  ok(Math.abs((await p.evaluate(()=>HiggsPage.hooks.hero.yaw()))-y0)>0.3);});
check(2,'touch pan-y',async({open})=>{const p=await open(); eq(await p.$eval('#hero-canvas',c=>getComputedStyle(c).touchAction),'pan-y');});
check(2,'reduced',    async({open})=>{const p=await open('',{reducedMotion:'reduce'}); await p.waitForTimeout(400); eq(await p.evaluate(()=>HiggsPage.hooks.hero.running()),false);});
check(2,'offscreen',  async({open})=>{const p=await open(); await p.evaluate(()=>document.querySelector('#models').scrollIntoView()); await p.waitForTimeout(400);
  eq(await p.evaluate(()=>HiggsPage.hooks.hero.running()),false);});
check(2,'labelled',   async({open})=>{const p=await open(); ok(await p.isVisible('#hero-viz .badge-illus'));});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 2`.
  Expected: FAIL (`HiggsPage.physics` is undefined).
- [ ] **Step 3: Implement `makeEvent` and the hero renderer.** Signal events are generated with
  higher-pT b-jets and wider MET, background events with top-like jet groupings. Both are
  illustrative.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 2`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add interactive 3D detector event display to hero"`

### Task 3: Chapter "challenge": two decay chains, one final state

**Files:**
- Modify: `index.html` (`#challenge .viz`, `<script id="js-chains">`)

**Interfaces:**
- **Consumes:** `animate` from Task 1.
- **Produces:** an SVG with nodes marked `data-p` (`H0`, `Hpm`, `h0`, `W`, `t`, `tbar`, `b`,
  `bbar`, `g`). Each chain ends in a `[data-final]` group whose children carry
  `data-obj ∈ {lepton, neutrino, jet, bjet}`. Particles travel along the edges.

- [ ] **Step 1: Write the failing checks (Task 3)**

```js
check(3,'same final state',async({open})=>{const p=await open(); const s=await p.$$eval('#challenge [data-final]',g=>g.map(x=>[...x.querySelectorAll('[data-obj]')].map(o=>o.dataset.obj).sort().join()));
  eq(s.length,2); eq(s[0],s[1]); eq(s[0],'bjet,bjet,jet,jet,lepton,neutrino');});
check(3,'masses',          async({open})=>{const p=await open(); const t=await p.textContent('#challenge'); for(const m of ['425 GeV','325 GeV','125 GeV'])ok(t.includes(m),m);});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 3`.
  Expected: FAIL.
- [ ] **Step 3: Implement the chains.** Signal: gg → H⁰ → W∓H± → W∓W±h⁰ → W∓W±bb̄.
  Background: gg → tt̄ → W∓b W±b̄. Use a vertical layout under 720 px.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 3`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add decay-chain comparison visual"`

### Task 4: Chapter "features": 28-number fingerprint, linked detector views, mass peaks

**Files:**
- Modify: `index.html` (`#features .viz`, `<script id="js-features">`)

**Interfaces:**
- **Consumes:** `makeEvent` (Task 2) with seed 42 for the example event, plus `setupCanvas`.
- **Produces:**
  - 28 `button.feat-cell`, with `data-feature` set to the exact `HiggsDataset.FEATURE_COLUMNS`
    names and `data-group ∈ {lepton, met, jet, mass}`.
  - `#feat-views[data-highlight]`, set on hover or focus to the object id (`lepton`, `met`,
    `jet1`…`jet4`) or to `masses`.
  - 7 `.mass-hist`, each with `data-feature`, `data-peak-sig` and `data-peak-bkg`.

- [ ] **Step 1: Write the failing checks (Task 4)**

```js
check(4,'28 cells',  async({open})=>{const p=await open(); const g=await p.$$eval('.feat-cell',c=>c.reduce((a,x)=>(a[x.dataset.group]=(a[x.dataset.group]||0)+1,a),{}));
  eq(g,{lepton:3,met:2,jet:16,mass:7});});
check(4,'names',     async({open})=>{const p=await open(); const n=await p.$$eval('.feat-cell',c=>c.map(x=>x.dataset.feature));
  eq(n,['lepton_pT','lepton_eta','lepton_phi','missing_energy_magnitude','missing_energy_phi',
  ...[1,2,3,4].flatMap(i=>[`jet_${i}_pt`,`jet_${i}_eta`,`jet_${i}_phi`,`jet_${i}_btag`]),'m_jj','m_jjj','m_lv','m_jlv','m_bb','m_wbb','m_wwbb']);});
check(4,'link',      async({open})=>{const p=await open(); await p.focus('.feat-cell[data-feature="jet_2_eta"]');
  eq(await p.getAttribute('#feat-views','data-highlight'),'jet2');});
check(4,'peaks',     async({open})=>{const p=await open(); const h=await p.$$eval('.mass-hist',e=>Object.fromEntries(e.map(x=>[x.dataset.feature,[x.dataset.peakSig,x.dataset.peakBkg]])));
  eq(h,{m_jj:['80','80'],m_jjj:['','173'],m_lv:['80','80'],m_jlv:['','173'],m_bb:['125',''],m_wbb:['325',''],m_wwbb:['425','']});});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 4`.
  Expected: FAIL.
- [ ] **Step 3: Implement the cells, the transverse and longitudinal canvases and the schematic
  histograms.**
  - The canvases draw the φ arc, the η angle and the pT length for the highlighted object.
  - The histograms are schematic Gaussian/Landau-like shapes in GeV, with an Illustration badge.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 4`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add feature fingerprint, linked detector views and mass peaks"`

### Task 5: Chapter "pipeline": from CSV to TPU batches

**Files:**
- Modify: `index.html` (`#pipeline .viz`, `<script id="js-pipeline">`)

**Interfaces:**
- **Produces:** 6 `button.pipe-stage[aria-expanded]` (`csv`, `chunks`, `split`, `normalize`,
  `tfdata`, `tpu`), plus a canvas of flowing packets and a split bar. The bar is labelled
  8,800,000 / 1,100,000 / 1,100,000.

- [ ] **Step 1: Write the failing checks (Task 5)**

```js
check(5,'stages',async({open})=>{const p=await open(); eq(await p.$$eval('.pipe-stage',e=>e.map(x=>x.dataset.stage)),['csv','chunks','split','normalize','tfdata','tpu']);
  await p.focus('.pipe-stage[data-stage="normalize"]'); await p.keyboard.press('Enter'); eq(await p.getAttribute('.pipe-stage[data-stage="normalize"]','aria-expanded'),'true');});
check(5,'numbers',async({open})=>{const p=await open(); const t=await p.textContent('#pipeline'); for(const n of ['100,000','8,800,000','1,100,000','1,024','8,593'])ok(t.includes(n),n);});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 5`.
  Expected: FAIL.
- [ ] **Step 3: Implement the stage cards and the packet animation.** Also a before/after
  normalization mini chart showing (x − μ)/(σ + 1e-8).
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 5`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add animated data pipeline"`

### Task 6: Chapter "models": architecture explorer

**Files:**
- Modify: `index.html` (`#models .viz`, `<script id="js-models">`)
- Verify: build each model in `$SP/tfenv` and record `count_params()`

**Interfaces:**
- **Produces:**
  - `HiggsPage.models.PARAMS = {mlp: 182785, resnet: 106497, densenet: 131785}`. These were
    verified on 2026-12-01 by building the repo's own `model.py` with TensorFlow 2.22, both
    eagerly and through `create_model()` on tf-keras 2.21. The hand count from the layer
    definitions matches. MLP trainable parameters: 180,993.
  - `HiggsPage.models.densenetWidths(): number[]`.
  - `[role=tablist]` with 3 `[role=tab]` (`mlp`, `resnet`, `densenet`) that respond to the
    arrow keys.

- [ ] **Step 1: Write the failing checks (Task 6)**

```js
check(6,'widths',async({open})=>{const p=await open(); eq(await p.evaluate(()=>HiggsPage.models.densenetWidths()),
  [64,96,128,160,192,96,128,160,192,224,112,144,176,208,240,120]);});
check(6,'params',async({open})=>{const p=await open(); const P=await p.evaluate(()=>HiggsPage.models.PARAMS);
  for(const k of ['mlp','resnet','densenet']){await p.click(`[role=tab][data-model="${k}"]`); ok((await p.textContent('#models [role=tabpanel]:not([hidden])')).includes(P[k].toLocaleString('en-US')),k);}});
check(6,'keyboard tabs',async({open})=>{const p=await open(); await p.focus('[role=tab][data-model="mlp"]'); await p.keyboard.press('ArrowRight');
  eq(await p.getAttribute('[role=tab][data-model="resnet"]','aria-selected'),'true');});
check(6,'resnet shapes',async({open})=>{const p=await open(); await p.click('[role=tab][data-model="resnet"]'); ok((await p.textContent('#models')).includes('3,584'));});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 6`.
  Expected: FAIL.
- [ ] **Step 3: Implement the three panels.**
  - MLP: an SVG neuron graph. Input dots are coloured by feature group, the layer sizes are
    28 / 512 / 256 / 128 / 1, and activation pulses travel along it.
  - ResNet: a 28-column token grid with skip arcs, and the shapes (B, 28) → (B, 28, 1) →
    (B, 28, 128) → (B, 3,584) → (B, 1).
  - DenseNet: a sawtooth chart of `densenetWidths()`.

  Each panel lists the exact layer recipe from `model.py`.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 6`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add architecture explorer with verified parameter counts"`

### Task 7: Chapter "tpu": data parallelism, systolic array, fallback

**Files:**
- Modify: `index.html` (`#tpu .viz`, `<script id="js-tpu">`)

**Interfaces:**
- **Produces:** 8 `.tpu-core`, each labelled `128 events`; a `#systolic-canvas` showing an 8×8
  grid with a diagonal wavefront; and a fallback flow listing `TPUStrategy`,
  `MirroredStrategy` and `OneDeviceStrategy`. Also `HiggsPage.hooks.tpu = {phase():string}`,
  which cycles through `split → compute → allreduce → update`.

- [ ] **Step 1: Write the failing checks (Task 7)**

```js
check(7,'cores',   async({open})=>{const p=await open(); eq(await p.$$eval('.tpu-core',e=>e.length),8); ok((await p.textContent('#tpu')).includes('16,384'));});
check(7,'phases',  async({open})=>{const p=await open(); await p.evaluate(()=>document.querySelector('#tpu').scrollIntoView()); const seen=new Set();
  for(let i=0;i<40;i++){seen.add(await p.evaluate(()=>HiggsPage.hooks.tpu.phase())); await p.waitForTimeout(150);} ok(['split','compute','allreduce','update'].every(x=>seen.has(x)));});
check(7,'fallback',async({open})=>{const p=await open(); const t=await p.textContent('#tpu'); for(const s of ['TPUStrategy','MirroredStrategy','OneDeviceStrategy'])ok(t.includes(s),s);});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 7`.
  Expected: FAIL.
- [ ] **Step 3: Implement the core grid and ring all-reduce animation, the systolic canvas and
  the fallback SVG.** Add the "Expected 2–3× training speed-up" badge.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 7`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add TPU data-parallel and systolic-array visuals"`

### Task 8: Chapter "training": loss curves and callbacks

**Files:**
- Modify: `index.html` (`#training .viz`, `<script id="js-training">`)

**Interfaces:**
- **Produces:**
  - `HiggsPage.training.schedule(): {epoch, train, val, lr, event?}[]`. It's a deterministic
    illustrative run with a maximum of 30 epochs, and it ends by early stopping.
    - `lr` is the rate used during that epoch. It starts at 1e-3, halves after every 2 epochs
      without a val-loss improvement, and never drops below 1e-7.
    - It stops when 5 epochs pass without an improvement.
    - Every val value either beats the best so far by more than 1e-3 or doesn't beat it at all.
      This means Keras's `min_delta` (1e-4 for ReduceLROnPlateau, 0 for EarlyStopping) can't
      change the outcome.
    - `event` is one of `'checkpoint'`, `'lr-drop'` or `'early-stop'`.
  - The `#train-epoch` range input, and `#train-lr` showing the current LR.

- [ ] **Step 1: Write the failing checks (Task 8)**

```js
check(8,'rules',async({open})=>{const p=await open(); const s=await p.evaluate(()=>HiggsPage.training.schedule());
  let best=Infinity,wait=0,lw=0,lr=1e-3; for(const r of s){ eq(r.lr,lr,'lr@'+r.epoch); if(r.val<best-1e-9){best=r.val;wait=0;lw=0;}else{wait++;lw++; if(lw===2){lr=Math.max(lr*0.5,1e-7);lw=0;}} }
  eq(wait,5,'stops after 5 bad epochs'); ok(s.some(r=>r.event==='lr-drop')&&s.some(r=>r.event==='checkpoint'));});
check(8,'scrub',async({open})=>{const p=await open(); const s=await p.evaluate(()=>HiggsPage.training.schedule()); const last=s[s.length-1];
  await p.fill('#train-epoch',String(last.epoch)); await p.dispatchEvent('#train-epoch','input'); ok((await p.textContent('#train-lr')).length>0);});
check(8,'keys', async({open})=>{const p=await open(); await p.focus('#train-epoch'); const v0=+(await p.inputValue('#train-epoch')); await p.keyboard.press('ArrowLeft');
  ok(+(await p.inputValue('#train-epoch'))<v0);});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 8`.
  Expected: FAIL.
- [ ] **Step 3: Implement the schedule generator and the SVG chart.** The generator applies
  the callback rules to a seeded noisy decay curve. The chart shows loss plus an LR step plot,
  with markers for LR drops, checkpoints and early stopping, and an Illustration badge.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 8`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add training-loop visual with callback markers"`

### Task 9: Chapter "ams": the AMS lab

**Files:**
- Modify: `index.html` (`#ams .viz`, `<script id="js-ams">`)

**Interfaces:**
- **Produces:**
  - `HiggsPage.ams.compute(s, b, br = 0.1): number`. It mirrors `evaluate.calculate_ams`:
    returns 0 when b < 1e-6, and otherwise uses b_reg = b + 1/br².
  - `HiggsPage.ams.population(separation:number): {sig:Float64Array, bkg:Float64Array}`.
    - It holds 200 signal and 50,000 background scores in [0, 1], sorted ascending, drawn from
      Beta-like distributions.
    - It's deterministic for a given `separation`: a fixed seed, and the result is memoised.
  - `HiggsPage.ams.at(pop, t): {s, b, tp, fp, tn, fn, ams, precision, recall, accuracy}`.
    - "Above threshold" means score ≥ t, as in `evaluate.py`.
    - Counts come from binary search over the sorted arrays.
  - `HiggsPage.ams.scan(pop): {threshold, ams}`, an argmax over the grid t = i/200, i = 0…200.
  - The inputs `#ams-threshold` (step 0.01) and `#ams-separation`.
  - The output `#ams-value`, whose text is `at(pop, t).ams.toFixed(2)`.
  - An icon array of 100 `.icon-dot`, standing for "every 100 events that pass the cut". Amber
    dots are real signal and azure dots are background. It visualises precision, and when
    nothing passes it shows empty dots with a note.
  - A 2×2 confusion matrix showing the TP / FP / FN / TN counts.

- [ ] **Step 1: Write the failing checks (Task 9)**

```js
check(9,'formula',async({open})=>{const p=await open(); const [a,b,c]=await p.evaluate(()=>[HiggsPage.ams.compute(69,80),HiggsPage.ams.compute(178,5500),HiggsPage.ams.compute(10,0)]);
  near(a,4.8579,1e-3); near(b,2.3662,1e-3); eq(c,0);});
check(9,'scan',   async({open})=>{const p=await open(); ok(await p.evaluate(()=>{const P=HiggsPage.ams.population(0.6),r=HiggsPage.ams.scan(P);
  for(let i=0;i<=200;i++){if(HiggsPage.ams.at(P,i/200).ams>r.ams+1e-9)return false;} return r.threshold>0.5;}));});
check(9,'ui',     async({open})=>{const p=await open(); await p.fill('#ams-threshold','0.8'); await p.dispatchEvent('#ams-threshold','input');
  const [shown,calc]=await p.evaluate(()=>[document.querySelector('#ams-value').textContent,HiggsPage.ams.at(HiggsPage.ams.population(+document.querySelector('#ams-separation').value),0.8).ams.toFixed(2)]);
  eq(shown.trim(),calc); eq(await p.$$eval('.icon-dot',e=>e.length),100);});
check(9,'keys',   async({open})=>{const p=await open(); await p.focus('#ams-threshold'); const v0=await p.inputValue('#ams-threshold'); await p.keyboard.press('ArrowRight');
  ok(+(await p.inputValue('#ams-threshold'))>+v0);});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 9`.
  Expected: FAIL.
- [ ] **Step 3: Implement the math and the linked views.** The views are the score histograms
  with a draggable threshold, the icon array, the metric bars, the AMS curve with its optimum,
  the ROC curve with the operating point, and the live formula. All carry Illustration badges.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 9`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add interactive AMS lab"`

### Task 10: Chapters "results", "code" and "run", and the footer

**Files:**
- Modify: `index.html` (`#results`, `#code`, `#run`, the footer, `<script id="js-code">`)

**Interfaces:**
- **Produces:**
  - `.badge-expected` on every expected number.
  - `.auc-bar[data-auc]` with the values 0.88, 0.88 and 0.81.
  - A module map with `.code-node[data-file][data-loc]`:
    - `__init__.py` 30, `data_loader.py` 338, `model.py` 446, `train.py` 391,
      `evaluate.py` 425, `tpu_utils.py` 264 and `test_model.py` 184.
    - `higgs_exploration.ipynb`, labelled as 17 cells.
  - Edges `.code-edge[data-from][data-to]` for the imports:
    - `__init__` → data_loader, model, tpu_utils, train and evaluate.
    - `train` → tpu_utils and evaluate.
    - `test_model` → model, data_loader and evaluate.
    - The notebook → data_loader, model, evaluate and train.
  - `button.copy` on every code block.

- [ ] **Step 1: Write the failing checks (Task 10)**

```js
check(10,'expected badges',async({open})=>{const p=await open(); const t=await p.$$eval('#results .badge-expected',e=>e.length); ok(t>=4);
  eq(await p.$$eval('.auc-bar',e=>e.map(x=>x.dataset.auc)),['0.88','0.88','0.81']);});
check(10,'code map',async({open})=>{const p=await open(); eq(await p.$$eval('.code-node',e=>e.length),8); eq(await p.$$eval('.code-edge',e=>e.length),14);});
check(10,'copy',    async({open})=>{const p=await open('',{permissions:['clipboard-read','clipboard-write']}); await p.click('#run button.copy >> nth=0');
  ok((await p.evaluate(()=>navigator.clipboard.readText())).includes('git clone'));});
check(10,'run truthful',async({open})=>{const p=await open(); const t=await p.textContent('#run'); ok(!t.includes('--tpu_name')); ok(t.includes('get_loaders')); ok(t.includes('src/'));
  ok(t.includes('TF_USE_LEGACY_KERAS=1')); ok(t.includes('tf-keras'));});
```

- [ ] **Step 2: Run the checks and confirm they fail.** Run `node $SP/qa/check.mjs 10`.
  Expected: FAIL.
- [ ] **Step 3: Implement the results cards, the SVG module map and the run steps.**
  - Results: the expected table plus the published AUC bars, with an AUC explainer.
  - Module map: click or focus a node to see its details.
  - Run steps: copy buttons, using
    `mkdir -p src && cp __init__.py data_loader.py model.py train.py evaluate.py tpu_utils.py src/`,
    and the API example.
  - Add a tested note to the run steps. On TensorFlow ≥ 2.16 (Keras 3),
    `create_model('resnet'|'densenet')` raises a `ValueError`, because `build_model()` calls
    `tf.expand_dims` on a symbolic tensor. Running `pip install tf-keras` and then
    `export TF_USE_LEGACY_KERAS=1` makes all three build. This was verified with TF 2.22 and
    tf-keras 2.21.
  - Copy buttons fall back to a hidden textarea and `execCommand('copy')` when
    `navigator.clipboard` is unavailable.
  - Footer: the BibTeX from the README.
- [ ] **Step 4: Run the checks and confirm they pass.** Run `node $SP/qa/check.mjs 10`.
  Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "Add results, code map, run guide and footer"`

### Task 11: Whole-page QA and shipping

**Files:**
- Modify: `index.html` (fixes only)
- Output: screenshots in `$SP/shots/`

- [ ] **Step 1: Add the whole-page checks, then run every check.**

```js
check(11,'illustration badges',async({open})=>{const p=await open(); ok(await p.$$eval('.viz[data-illustrative]',v=>v.length>=6&&v.every(x=>x.querySelector('.badge-illus'))));});
check(11,'no stale claims',    async({open})=>{const p=await open(); const t=(await p.textContent('body')).toLowerCase();
  for(const s of ['gelu','label smoothing','cosine','2048 per','16384'])ok(!t.includes(s),s);});
check(11,'phone overflow',     async({open})=>{const p=await open('?depth=technical',{viewport:{width:360,height:780}}); await p.waitForTimeout(500);
  ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));});
```

  Run `node $SP/qa/check.mjs all`. Expected: all PASS, exit 0.
- [ ] **Step 2: Take screenshots.** Desktop 1440 and phone 390, in simple and technical mode,
  one per chapter. Review them visually and fix any overlap, clipping or contrast problems.
- [ ] **Step 3: Fact-check.** Grep the page for every number and confirm each against the code,
  `architecture.md` or the paper. The stale-claims check above covers the old page's wrong
  statements.
- [ ] **Step 4: Commit and push.** Commit, then `git push -u origin claude/cool-davinci-52wnvd`.
- [ ] **Step 5: Update PR #1.** Edit its title and body to describe the new page, plus the
  spec and the plan.
