<!--
deblend.md
Anna Preto
AstroDeep Project
Design, data rules, run order and known limits of the probabilistic deblending campaign (Runs A, B, C).
-->

# Probabilistic deblending of real Rubin blends — three architectures (Jean Zay)

Started 2026-11-24. It replaces the Stage 1 / Stage 2 architecture (Euclid encoder into the frozen DebVAder
latent, then a blend student). That architecture is archived: its code stays runnable for traceability
(`train-stage1`, `eval-stage1`, `train-stage2`, `eval-stage2`, `phase0`), and its runs are moved to `$STORE` (see
below). It is no longer the active research pipeline. The dataset pipeline (stamps, D1, D2) is unchanged. The one
addition is an optional D1 array, described below.

**Goal.** Reconstruct the central Rubin galaxy of a real blend. The output is deblended and denoised, in the six
bands ugrizy, still convolved by the Rubin PSF, and comes as a predictive distribution. At inference only Rubin
is available. Euclid is privileged information, used in training and in some evaluations. Models are compared
for weak lensing first: shapes, sizes, selection, and the shear response where it can be measured.

**Hard rules.**
- No synthetic blends, for training or for this evaluation campaign.
- No BTK/GalSim supervision.
- No reconstruction of the neighbours.
- No PSF matching or deconvolution in the networks.
- No transformer, attention, PoE or MoE.
- No InfoNCE.
- No explicit ellipticity loss.
- VIS only until the NIR flux scale is established.
- The holdout split is never used for any choice.

## The three runs

| | teacher (training only) | student (inference: Rubin blend X only) | decoder |
|---|---|---|---|
| A | K1: Euclid VIS VAE, q_E(z \| E_c, M_E), frozen | CNN + MC dropout 0.1, energy score of 8 draws against one sampled z_E, D1 replay | K2 (Rubin from z_E), frozen |
| B | K1, same checkpoint | CNN context h(X) 128-D + CFM field (5 x 128, time embedding), D1 replay | K2, same checkpoint |
| C | C2: r(z \| X, E_c), full covariance, on the C1 joint latent | CNN context + the same CFM field (C3), D1 replay | C1 Rubin decoder, frozen |

**Stages.**
- `rubin_vae` is the classical Rubin VAE: Rubin in, Rubin out. It is the reference for the D1 comparisons.
- `k1` and `k2` are shared by Runs A and B: one checkpoint each, frozen after training.
- `c1` is the joint VAE: Rubin and Euclid embedders, a fusion MLP, a diagonal Gaussian latent, and two decoders.
  Its loss is a proper ELBO at β = 1.
- `c2` is the conditional teacher r(z | X, E_c) together with a Gaussian student s(z | X). The two share one Rubin
  backbone, initialised from a copy of C1's.
  - Loss on D2: E_r[−log p_E(E_c | z)] + KL(r ‖ s).
  - Plus λ_D1 [½ KL(q_A ‖ s(R)) + ½ KL(q_A ‖ r(R, E))] on D1. Here q_A comes from the frozen C1, and D1 and D2
    batches are balanced.
  - λ_D1 = `auto` is the median ratio of the two gradient norms on the shared backbone, measured at
    initialisation (JAX) and then kept fixed.
- `c3` is a CFM student on samples of the frozen r, with a D1 replay on samples of q_A. Its context is
  initialised from C2's Rubin backbone.

**Likelihoods.**
- Every image likelihood is an observational Gaussian in physical units: Rubin in nJy, VIS as delivered by MER
  (µJy per pixel).
- It is summed over the pixels that are observations of the target, with the stored inverse variance.
- The reconstruction terms of the two instruments and the KL terms are therefore on the same footing; no
  arbitrary pixel weight is used (`weight_r`, `weight_e` = 1).
- Decoders output the expected signal (no noise) in units of a per-band scale s_b, multiplied back before the
  likelihood.
- The coadd noise is spatially correlated; the per-pixel inverse variance ignores this, and a χ² near 1 is not
  taken as proof of correct denoising.

**CFM.**
- Linear path z_t = (1 − t) z0 + t z1, with target velocity u = z1 − z0 and loss mean ‖v − u‖².
- No ODE is solved during training.
- Sampling uses fixed-step Euler or Heun (NFE = 2 × steps for Heun). The context is computed once per blend and
  shared by all steps and samples.
- Latents are standardised with statistics from the train split (teacher samples) and mapped back before
  decoding.

## Training recipe (2026-11-28)

Decided after an external review of the campaign; no dataset or compact copy was rebuilt for it.

- **Inputs:** arcsinh(2.5 f / s_b), without DebVAder's tanh (applied in the encoders, `normalise_on: gpu`).
- **Rubin PSF conditioning** (`deblend.psf_condition`):
  - The catalogue PSF moments σ, e1, e2 in the six bands (18 scalars, already in the D1 and D2 metadata) are
    appended to every Rubin embedding, before the latent heads and the fusion, and to the latent at the input of
    every Rubin decoder (K2 included).
  - They are standardised on D1 train (`deblend/psf_stats.json`; e1, e2 around 0, by their rms). e1 and e2 are
    turned with the image by the augmentation.
  - Nothing Euclid is conditioned: only a constant VIS FWHM is known.
- **Optimisation:**
  - Adam with the global gradient norm clipped at 1 (its mean, maximum and the fraction of clipped updates go to
    `history.csv`).
  - Linear warm-up from 1 % of the peak over the first 2 % of the updates, then cosine decay to 1 % of the peak.
  - Peak 1e-4, × √(B / 128) on the four-GPU stages (K1, C1, C2).
  - 20 epochs on D1, 60 on D2. An epoch of a mixed stage is one pass over D2 plus as many D1 examples, new ones at
    every epoch.
  - Early stopping after 10 epochs without improvement (a safety net); the best validation checkpoint is kept.
- **VAEs:** β = 1, reached by a linear KL warm-up over the first 10 % of the updates. Validation is always at β = 1,
  with one fixed reparametrisation draw per object.
- **Validation on fixed draws:** every random quantity of a validation (reparametrisation, teacher draws, dropout
  masks, flow triplets) is drawn per object from its dataset row (`data.fixed_draws`), the same for every
  checkpoint.
- **Students A and B:** D1 replay, 50 / 50 with D2. Checkpoints are chosen on the D2 validation term (A:
  `val_es_d2`, B and C3: `val_cfm_d2`). A and B share one K1 latent standardisation (`deblend/latent_stats/`).
- **Run A:** the energy score of 8 dropout draws against one draw of the K1 posterior, per object and per step,
  in the standardised K1 space; 32 draws in validation.
- **B and C3:** CFM field of five layers of 128 with a 32-D sinusoidal time embedding; EMA of the weights (0.999,
  from the end of the warm-up), used for validation and saved as the best weights. Heun with 20 steps (40 NFE),
  128 samples per galaxy in the evaluations.
- **C2:** λ_D1 = 1 for 500 updates. The gradient norms of its two objectives on the shared backbone are measured
  over the next 200, then λ_D1 ramps to their median ratio over 200 updates and stays there
  (`<run>/lambda_d1.json`). Checkpoints are counted from then on.
- **Run names:** `dbl2_*`. The `dbl_*` runs and pilots of the former recipe are left untouched.
- **Latent residual block (2026-11-28, Rubin VAE first, then K1 and C1):**
  - The β = 1 VAEs shrank the shapes (m ≈ −0.4 at S/N_i ≥ 100).
  - Per-galaxy optimised posteriors with frozen networks recovered most of it (`scripts/inspect/latent_refine_test.py`). That is an amortisation gap; the decoder is not the cause.
  - Training the same encoder a little further recovered none of it (`encoder_finetune_test.py`, stable at lr 10⁻⁵).
  - The fix is a `LatentResBlock` before the variational head, after the PSF concatenation (C1: after the fusion): Dense 256 → PReLU → Dense back to the input width, the last Dense at zero, no activation after the sum.
  - The run starts from every weight of the `dbl2_*` run (`init_from`), so its posteriors are exactly the source's before the first update. The decoders stay frozen (`freeze_decoders`); the whole encoder trains.
  - Settings unchanged: β = 1 from the start, 32-D latent, Gaussian prior and likelihood.
  - First a short run (gain per GPU minute): 1 000 updates, warm-up + cosine, validated every 250 updates on 128 val galaxies at S/N_i ≥ 80 (fixed draws; `start_val.json` before the first update), 10 min budget, best checkpoint on the β = 1 validation loss. Run `dbl2_rubin_vae_res1k`.
  - Result: no gain. The validation loss ended 93 nats above its start; the peak learning rate first degraded the encoder, then the cosine brought it back.
- **Encoder probes (2026-11-29, `scripts/inspect/encoder_probes.py`):**
  - Frozen original Rubin VAE; 2 000 train and 500 val galaxies at S/N_i ≥ 80; ridge and one-hidden-layer MLP probes on PCA 256 / 32 of every layer, plus the PSF.
  - The first three levels make ellipticity and centroid more readable than the pixels (e1 R² 0.66 → 0.73).
  - Both become less accessible at the 4 × 4 level, in the 1×1 convolution and in the 256-D embedding (e1 0.73 → 0.47, cy 0.70 → 0.14). Size and flux are kept throughout.
  - The variational head transmits about what the embedding holds.
- **Encoder flat8 (2026-11-29, Rubin VAE only, `deblend.rubin_vae.encoder: flat8`, `layers.FlatEmbedder`):**
  - Architecture: the three first levels (32, 64, 128 filters, down to 8 × 8 × 128), then a 3×3 convolution with 128 filters, stride 1, dilation 2, PReLU. No 1×1 convolution, no dense embedding: flatten (8 192), the 18 PSF scalars, then the μ / log σ² head.
  - Cost: 961 536 parameters against 1 470 848; 75.2 M multiply-accumulates per galaxy against 94.1 M (`scripts/inspect/compare_rubin_vaes.py --cost`).
  - Trained from scratch with its decoder, with the recipe of `dbl2_rubin_vae` unchanged (β = 1, KL warm-up, 20 epochs, same clipping, same data). Run `dbl2_rubin_vae_flat8`; `dbl2_rubin_vae` stays the reference.
  - Compared with the reference by `compare_rubin_vaes.py`: same val galaxies per S/N_i bin and same draws; ELBO, NLL, KL, m / c of e1 and e2, sizes, fluxes, inference speed.
  - Result (job 947823, 1 800 val galaxies):
    - better ELBO in every S/N_i bin (+474 nats at S/N_i ≥ 100);
    - at S/N_i ≥ 100, m e1 goes from −0.49 to −0.21 and m e2 from −0.25 to −0.23;
    - c changes sign (about +0.05 → −0.06).
- **D4 equivariance (2026-11-29, `scripts/inspect/d4_equivariance.py`):**
  - Both Rubin VAEs, without training; the same 128 val galaxies at S/N_i ≥ 100; reconstructions at μ.
  - Each of the eight elements of D4 (the training augmentation) is applied to the input and to the PSF scalars, and its inverse to the output.
  - Checks before the networks:
    - the PSF e1 / e2 rule, on the conditioning code and on a drawn Gaussian PSF re-measured by HSM;
    - the frame of the catalogue moments against the stamp;
    - REGAUSS equivariance on the observations.
  - Then, per model and per g: image gap in noise units, χ², REGAUSS spread, and m / c per g, of the D4-averaged image and of the mean of the eight shapes.
  - Output: a figure, original against flat8, e1 and e2 kept apart.
  - D4 never maps e1 onto e2: a perfectly equivariant network can still treat the two differently, because the pixel grid separates axis-aligned ellipticities from diagonal ones.
- **True PSF models in REGAUSS (2026-11-29, `scripts/inspect/true_psf_regauss.py`, `scripts/rsp/fetch_psf_models.py`):**
  - The `deep_coadd.psf` models of the i band, fetched on the RSP, match the catalogue moments exactly and sit on the stamps.
  - They carry 10 % of their flux beyond 3σ, against 1.2 % for the Gaussian.
  - With them, m rises by +0.06 to +0.08 for both models, and c2 by ~+0.01 only.
- **Residual limits of flat8 (2026-11-29, `scripts/inspect/flat8_limits.py`; 128 galaxies at S/N_i ≥ 100 with full PSF models; probes on the 2 000 + 500 galaxies of `encoder_probes.py`):**
  - Optimised latents through the frozen decoder reach |m| ≤ 0.04 at the same KL: neither the decoder nor β = 1 is limiting.
  - The amortisation gap is +233 nats for flat8 and +388 for the original.
  - Rounding comes from underestimated anisotropic moments (Q slopes 0.96 / 0.87), not from size. It is worst at low R2, and REGAUSS amplifies it by ~1/R2.
  - For flat8, e2 is more biased than e1.
  - c2 is ~−0.01 on raw moments and ~−0.04 after REGAUSS, for both models.
  - The probes keep e and the centroids up to the dilated convolution, then lose them between that convolution and μ.
- **Non-linear head of flat8 (2026-11-29, run `dbl2_rubin_vae_flat8_mlphead`):**
  - The head 8210 → 64 becomes 8210 → Dense 128 → PReLU → Dense 64 (`layers.MLPDiagGaussianHead`, `deblend.rubin_vae.head_hidden`).
  - It starts as the same function through ReLU(a) − ReLU(−a) = a (`init_from_linear`); `train.warm_start` checks the posteriors and reconstructions and writes `warm_start_check` into `run.json`.
  - Training: from the best flat8 checkpoint, decoder frozen, no KL warm-up, peak lr 1e-5 cosine to 1e-6, at most 5 epochs, early stopping 2.
  - The starting point competes for the best checkpoint (`keep_start_if_best`).
  - Evaluated by `flat8_limits.py head_eval`: fraction of the gap recovered against the optimised latents, m / c / centroids with the full PSF models, inference time.

- **Result of the non-linear head (jobs 960267, 960269):**
  - Best epoch 5: validation loss 11 537 → 11 510.
  - Only 4.6 % of the amortisation gap recovered (+12 nats, against +233 for the optimised latents).
  - Gains: m2 +0.036 and c2 −0.036 → −0.020 (both significant); ρ² of e2 0.765 → 0.794.
- **Inverse-variance input and extra encoder updates (2026-11-29, run `dbl2_rubin_vae_ivar_lag`, one training from scratch):**
  - Architecture: flat8 + MLP head 128.
  - Input: the six Rubin inverse variances as extra channels, log1p(w / s_b) after the normalised flux (`deblend.rubin_vae.ivar_input`, `ImageEncoder.ivar_scale`).
    - w are the likelihood weights: ivar on the observed target pixels, 0 elsewhere, augmented with the image and the PSF.
    - s_b is the median positive train w of band b (`data.load_ivar_stats`, `deblend/ivar_stats.json`, recorded in `run.json`).
    - The likelihood is unchanged.
  - Extra updates (`encoder_extra_every: 4`, `ImageVAE.train_step` / `_encoder_only_update`, JAX), after He et al. 2019:
    - before every 4th joint update, one update of the encoder alone, on the same batch and the same ELBO;
    - in it, the decoder's gradients are zero (still back-propagated through), and its weights and Adam moments are restored;
    - the update counter, hence the learning rate and the KL warm-up, counts the joint updates only;
    - their own counters are logged (`extra_updates`, `extra_clipped_frac`, `extra_grad_norm_mean`).
  - Cost: +1 728 parameters (first convolution 12 channels) and +6.0 M multiply-accumulates.
- **Factorised amplitude / morphology VAE (2026-11-29, run `dbl2_rubin_vae_factorized`, `models.FactorizedRubinVAE`, `deblend.rubin_vae.factorized`):**
  - Motivation: the stiff latent subspace couples ellipticity and amplitude (encoder_access `stiff_split` / `amp_refit`).
  - Posterior: q(z_m) 32-D (the flat8 + MLP 128 head) and q(a) 6 log-amplitudes (`AmpHead`, Dense 12 on the same features).
  - Decoder: the same CNN gives T_b in physical units; S_b = T_b / sqrt(‖T_b‖² + (1e-6 A_ref,b)²) after the crop; D_b = A_ref,b exp(a_b) S_b.
    - A_ref,b = exp(median log ‖D_b‖) of the source run's reconstructions on 16 train batches; fixed, stored in `run.json` (`amp_ref`).
  - Priors: p(z_m) = N(0, I); p(a | z_m, PSF) diagonal Gaussian from concat(z_m, PSF) → Dense 64 + PReLU → Dense 12 (`AmpPrior`).
  - Loss: the hierarchical ELBO, NLL + KL(q(z_m) ‖ N(0, I)) + E_{z_m ~ q} KL(q(a) ‖ p(a | z_m)) on one draw, β = 1, no warm-up, no auxiliary loss.
  - Initialisation (`train.factorized_amp_init`) from `dbl2_rubin_vae_flat8_mlphead`:
    - encoder and decoder copied;
    - amplitude head: ridge of log ‖D_b‖ − log A_ref,b on the encoder features (held-out R² in `run.json`, `amp_init`), log variance −6;
    - prior: zero kernel, bias at the mean and log variance of those log-amplitudes.
  - Training: everything jointly, new Adam, lr 3e-5 cosine to 3e-6, 4 epochs (the 75 GPU-minute budget), `keep_start_if_best`.
  - Logged: `kl_m`, `kl_a`, `amp_mu_mean`, `amp_mu_std`, `amp_logsig_mean`, `prior_logsig_mean`, `log_profile_norm`, gradient norms.
  - Evaluation: `rubin_model.RubinModel` gives one interface (38-D posterior, KL to the conditional prior) to `compare_rubin_vaes.py` and `flat8_limits.py latent`.
  - The dbl3 reference (`deblend.runs.rubin_vae`) is not changed; the run is selected with `--set`.

### dbl3: the definitive deblending campaign (2026-11-29)

Decided by Anna:
- **Rubin VAE:** `dbl2_rubin_vae_flat8_mlphead` is the reference and is not trained again.
- **Dropped:** ivar input, extra encoder updates, amplitude / morphology factorisation (their runs are kept).
- **Kept:** β = 1, latent 32, the decoders, the losses, the data and the recipes.
- **Not used:** shape supervision, attention, PSF convolution, synthetic blends.

Approaches:
- **A:** MC dropout + energy score.
- **B:** CFM.
- **C:** C1 → C2 → C3.

**Backbones** (`layers.FLAT8`, `layers.make_embedder`, `deblend.<stage>.encoder: flat8` for both instruments):
- **Rubin "flat8"** (59 × 59 × 6):
  - ConvBlocks 32, 64, 128 (59 → 30 → 15 → 8);
  - a dilated 3×3 convolution (128 filters, dilation 2);
  - flatten 8 192.
- **Euclid VIS "flat15"** (119 × 119 × 2, flux + validity):
  - ConvBlocks 32, 64, 128 (119 → 60 → 30 → 15);
  - the same dilated convolution;
  - flatten 28 800.
  - The aim is to keep the VIS resolution; the benefit is still to be shown. The first dbl3 Euclid definition (4 levels to 8 × 8) never trained.
- **Both:**
  - no 1×1 convolution, no other downsampling;
  - Dense 128 + PReLU after the flatten;
  - the 18 standardised Rubin PSF parameters after the Rubin embedding (146);
  - no Euclid PSF conditioning.

**Per model:**

| Model | dbl3 architecture |
|---|---|
| K1 | Euclid flat15 → Dense 128 + PReLU (`embed_proj: 128`) → diagonal head (Dense 64); VIS decoder unchanged; D1, from scratch |
| K2 | K1 frozen, posterior draws; Rubin decoder (PSF-conditioned) trained alone; no Rubin encoder |
| A | Rubin flat8 → Dense 128 + PReLU → dropout masks (0.1; 8 draws in training, 32 in validation) → PSF → Dense 32; energy score against one K1 draw; standardisation on train |
| B | Rubin flat8 → Dense 128 + PReLU → PSF (context 146, computed once per blend) → velocity field (5 × Dense 128 SiLU, time 32, EMA 0.999, Heun 20 steps) |
| C1 | Rubin flat8 + PSF (146) and Euclid flat15 (128) → fusion Dense 256 SiLU × 2 → diagonal head → both decoders, one draw; NLL_R + NLL_VIS + β KL |
| C2 | C1's architecture (`train.inherit_encoder`); embedders copied from C1; full-covariance teacher and student (Dense 560, Cholesky); C1 frozen; the shared Rubin backbone runs once per pass for both heads |
| C3 | C2's architecture; context started from C2's Rubin backbone, trained; CFM as B |

**The eight models** (`python scripts/inspect/arch_cost.py config/ml_jeanzay.yaml --campaign`, exact `count_params`):

| Stage | Trainable | Frozen | MMACs / training example | GPUs | Epochs | Estimated wall h | GPU h |
|---|---|---|---|---|---|---|---|
| rubin_vae | 0 | 4 329 414 | (done) | – | – | – | 0 |
| K1 | 10 128 033 | 0 | 1 154 | 4 | 20 | 3.8 | 15.1 |
| K2 | 2 833 990 | 4 129 792 | 502 | 1 | 20 | 4.2 | 4.2 |
| A | 1 489 568 | 4 129 792 | 353 | 1 | 60 | 1.1 | 1.1 |
| B | 1 582 048 | 4 129 792 | 353 | 1 | 60 | 1.1 | 1.1 |
| C1 | 14 591 271 | 0 | 1 455 | 4 | 20 | 4.8 | 19.1 |
| C2 | 5 968 832 | 11 757 281 | 968 | 1 | 60 | 4.4 | 4.4 |
| C3 | 1 582 048 | 11 727 872 | 429 | 1 | 60 | 1.2 | 1.2 |

How the cost is estimated:
- **Formula:** time per example = (3 T + F + 2 P) / 1.2e12 MAC/s per V100, at autotuning level 0.
  - T: trained parts. F: frozen parts. P: frozen parts the gradient crosses.
- **Calibration:** dbl2_rubin_vae_flat8 and dbl2_c1.
- **Checks:** C2, K2 and C3 agree with the 2026-11-27 bench within 10–20 %.
- **K1:** dbl2 K1 ran about 2× faster than this model predicts, probably with autotuning level 3.
- **Epoch sizes:** D1 train 936 704; D2 train ~70 000 plus as many D1 replay examples.

Totals:
- teachers (K1, K2, C1, C2): ~43 GPU h;
- deblenders (A, B, C3): ~3.4 GPU h.

Inference per galaxy:
- **A:** 76 M MACs + 225 M per sample (K2 decoder).
- **B and C3:** 76 M + 229 M per sample (40 field evaluations + the decoder).

**Clipping thresholds:**
- The values in the config are the dbl2 Q95s, measured on the conv architectures.
- For each new architecture, an unclipped 300-update pilot comes first, on the GPUs of the real run (`--set deblend.run_suffix=_pilot --set deblend.<stage>.train.global_clipnorm=null`). `scripts/inspect/clip_thresholds.py` then gives the steady Q95.
- K1 and C1 go first; K2, A, B, C2 and C3 get theirs once their dependencies are approved.

**Order:**
1. K1 and C1 only (pilots, then the runs).
2. Their scientific evaluation.
3. A decision on refining the teachers' posteriors.
4. The rest.

**Refinement study** (`scripts/inspect/posterior_refine.py`, one GPU job, nothing cached):
- **Setup:**
  - K1 with its VIS likelihood, C1 with Rubin + VIS jointly;
  - decoders frozen, β = 1;
  - Adam from the amortised posterior, one trajectory per galaxy, 2 fresh draws per step.
- **Variants:** μ alone, or μ + log var.
- **Tuning:** the learning rate (0.01–0.3) is chosen on 256 train galaxies, by the median ELBO gain at 5 steps.
- **Validation:** 512 val galaxies, among them the 128 with full Rubin PSF models. Compared: the amortised posterior, then each variant after 1, 3, 5 and 10 steps.
- **Measures:**
  - ELBO, NLL and KL;
  - R²_id, ρ², m and c (REGAUSS, Gaussian PSF; full PSF models for Rubin where available), and Δm against the amortised posterior (paired bootstrap);
  - flux, size and centroid;
  - ms per galaxy and step;
  - the cache size and GPU hours for 1 or 8 (D4) transformations.
- **Outputs:** printed in the log; `diagnostics/posterior_refine/<stage>.json` and `.npz`.
- **The cache itself:** computed only after Anna's decision.

**Decision of 2026-11-30 (Anna):**
- K1 is validated with its amortised posteriors: no refinement, no cache. The refinement gained +2.5 nats in 10 steps and left m unchanged.
- K2, A and B go next, each with its own pilot, Q95 and run. They are trained in parallel: A and B train against K1 only; K2 is needed for their evaluation.
- D4 augmentations are kept.
- C1: no refined cache for now. The refinement gained +0.07 / +0.13 on m_VIS at S/N_i ≥ 80, but size and centroid did not change.
- C2 and C3 are not launched yet.

**C1 probe** (`scripts/inspect/c1_vis_probe.py`, one GPU job of a few minutes; no training, no sweep). Its question: is C1's multimodal representation good enough to teach C2?
- **A. Refinement by S/N:** the refinement measurements by S/N_i and by the D1 VIS aperture S/N (`snr_vis_aper`).
- **B. Centroid conventions:**
  - Rubin centroids are in 0.2" pixels, VIS ones in 0.1" pixels, both from the stamp centre (n − 1) / 2 with the same moments code.
  - The probe compares the errors in arcsec. It checks whether C1's VIS centroid error follows the difference between the observed Rubin and VIS positions, on each axis and across axes. It also fits that difference against the D1 alignment columns.
- **C. Optimisation of C1's posterior:**
  - **Sample:** 64 val galaxies, a third each at S/N_i 5–20, 20–80 and ≥ 80.
  - **Compared:** the amortised posterior; the joint ELBO optimised; NLL_VIS + KL optimised.
  - **Settings:** decoders frozen; Adam on (μ, log var), 400 steps, lr 0.03 cosine to 0.003.
  - **Reported:** the NLL of both modalities, KL, ρ², m and c, size, flux and centroid. K1's amortised VIS on the same galaxies is the reference.

**Rubin / VIS frame offset (2026-11-30):**
- **The half pixel:**
  - MMU cuts every VIS stamp at 160 px, an even size, with the target between the four central pixels.
  - The 119 px crop is therefore centred half a VIS pixel away: `euclid_subpixel_dx = dy = −0.5` on every D1 and D2 row (checked on the metadata).
  - This is a cutting convention, not a WCS error. The Rubin side is consistent: astropy pixel centres at integers, centre `floor(x + 0.5)` at index (59 − 1)/2.
  - The sub-pixel position of the target inside the MMU cutout is unknown, since MMU cutouts carry no WCS: about ±0.5 VIS px.
- **The offset** (`data.frame_offset_raw`) is the VIS stamp centre minus the Rubin stamp centre, in VIS pixels, x along the columns (west), y along the rows (north). It comes from the catalogues and cutting conventions only, never from a measured centroid:
  - **D1:** (`astrometric_west` + 0.2 `rubin_subpixel_dx` − 0.1 `euclid_subpixel_dx`) / 0.1, and the same in y with north;
  - **D2:** (0.2 (`rubin_subpixel_dx` − `rc_offset_x_px`) − 0.1 `euclid_subpixel_dx`) / 0.1. There is no astrometric term, because the D2 sub-pixel position is measured from the Euclid target.
  - Values are clipped to ±5 px.
  - **D4:** the offset is a displacement and is turned with the images (`offset_features` = `aug_shift`). Both stamps have odd sizes, and the test checks the 8 elements on point sources.
- **C1 option** (`deblend.c1.frame_offset`):
  - the offset is appended to the fusion input and conditions the VIS decoder;
  - everything else is unchanged (Rubin decoder, latent, backbones, losses, β);
  - it is never given to a Rubin-only student. C2 and C3 refuse such a C1 until the D2 offset is wired into their teacher branch only.
- **Resume** (`init_from: dbl3_c1`):
  - every weight is copied; the new kernel rows of the fusion and of the VIS decoder start at zero (`train.expand_dense_inputs`);
  - `warm_start_check` stops the run if the posteriors or either reconstruction differ from `dbl3_c1`'s;
  - `start_val.json` is the source's validation, and `keep_start_if_best` keeps it as the best checkpoint unless an epoch beats it;
  - 2 epochs at most, launched by hand.
- **Comparison:** `scripts/inspect/c1_offset_compare.py` compares both C1 runs and K1 on the same val galaxies, by S/N_i bin: VIS and Rubin R², ρ², m, centroid in arcsec, size, flux and NLL, with a paired bootstrap of ΔR² and Δcentroid.

**K1 figures** (`scripts/inspect/plot_k1_ellipticity.py`, CPU):
- **Data:** predicted vs observed VIS e1 and e2 from the `objects.parquet` of `check_vaes_val`, the same moments as its summary.
- **Panels:** S/N_i bins 20–50, 50–80, 80–100 and ≥ 100; hexbin; identity line; N, R², RMSE and bias.

**Runs:** `dbl3_*` (the `dbl2_*` runs stay).

**Without a campaign:** `DEBLEND_RESUBMIT=1` + `DEBLEND_SBATCH_OPTS` in `deblend.slurm` resubmit a training only when it stopped on its time budget without DONE. The run folder checked includes the `--set` overrides of `DEBLEND_SET`.

**After a chain of resubmissions (hooks):**
- A Slurm `afterok` would fire after the first 2 h job of a chain, so `deblend.slurm` reads hook files instead.
- A hook is a file `<ml_root>/deblend/hooks/<name>.hook` (bash) that sets `HOOK_RUNS="run1 run2"` and `HOOK_SUBMIT="sbatch ..."`.
- Every resubmitted `deblend-train` job that ends with its run DONE reads the hooks. Once every run of `HOOK_RUNS` is DONE, `HOOK_SUBMIT` runs once.
  - The marker `<name>.fired/` is created atomically and holds the sbatch output.
- Nothing waits in a queue: the last job of the last chain fires it. A hook whose runs never finish never fires.

## Data rules

**Inputs.**
- Every input is arcsinh(2.5 f / s_b) (no tanh since 2026-11-28), with s_b computed on the D1 train split (`deblend-stats`).
- The Euclid input has a second channel, the validity of each pixel. The K1 / C1 / C2 encoders are therefore
  mask-aware, and a masked neighbour is never taken for sky.

**Pixels that are not observations of the target.** They are replaced in the input by a noise draw at their own
inverse variance, and excluded from the likelihoods:
- Rubin: pixels with an MMU mask plane set (NO_DATA, SATURATED, CR, INTERPOLATED, DETECTION_EDGE) or with
  ivar ≤ 0.
- Euclid: pixels with an MMU mask set, with ivar ≤ 0, or belonging to another source (`euclid_fill`).

**Rubin pixels filled with sky by the stamp pipeline.** They are real sky pixels from the same region, so they
count as observations (decision of 2026-11-24).

**D1 Euclid neighbours.**
- `dataset1.euclid_neighbour_mask: segmentation` flags the other sources on each D1 Euclid cutout, with the D2
  rules: MER segments, or ellipses where no tile covers the cutout. The result is stored in the array
  `euclid_fill`; the pixels themselves are not changed.
- This puts the D1 Euclid inputs on the same footing as the masked central E_c of D2.
- D1 must be built with this option. The reader refuses a D1 without it unless
  `deblend.require_d1_euclid_fill: false`.

**D2 centring.**
- The Rubin input is the blend stamp centred on the Rubin object of the group (`rubin_*_rc`), which is what a
  Rubin-only user has.
- The target is the Euclid member of the group nearest to that centre: one target per group, so that one input
  never has two targets.
- The stamps centred on the Euclid target (`d2_centering: euclid`) carry Euclid information that is not
  available at inference; they are kept for diagnostics only.

**D2 selection** (`deblend.d2_selection`, decided 2026-11-26). It is applied when D2 is read, for training and
evaluation; D2 itself is unchanged.
- The target is measured on VIS before and after its neighbours are masked, and masking must leave it unchanged:
  |Δe| < 0.02, centroid shift < 0.05", size and flux changes < 5 %. This keeps about 28 % of D2.
  - The D2 build records these numbers but does not apply them (`separation_test: mask_quality`).
  - Laying real D2 masks on isolated D1 galaxies of the same size (`scripts/inspect/mask_damage.py`) showed
    that the targets failing the test are about 4 times more often damaged by their masks. Typical damage:
    shape changed by more than 0.02, part of the target's light lost.
  - The cost is a bias towards easier blends, where the target dominates or its neighbour is far.
    `scripts/inspect/dataset_bias.py` measures the selected population (`d2_used`).
- The VIS magnitude must be at most the 95 % quantile of D1 train. D1 is selected on Rubin S/N, so this keeps D2
  targets that Rubin detects.
- D1's cut 1 (`euclid_cut1`, added 2026-11-26): the Euclid target is neither point-like nor spurious.
  - copaings drops Rubin point sources only. Two stars, or a star on a galaxy, make an extended Rubin blend that
    Euclid splits into D2 targets, while D1 drops point-like counterparts.
  - The flags come from `d2/euclid_flags.parquet`, written by `dp2-ml <config> d2-flags` (Euclid catalogues of the
    patches, a few minutes). Without that file, reading D2 stops with an error.
- The target of each group is chosen first. A group whose target fails is dropped, never given another member.

**Splits.**
- The patch hash is shared by D1 and D2 (70 / 10 / 10 / 10): no patch feeds two splits.
- Checkpoints are selected on the validation loss only.
- The holdout split is read only by `submit_deblend.sh final`.

## Order on Jean Zay

1. Stamp pipeline assembled.
2. Build D1 (with `euclid_neighbour_mask`) and D2: `submit_ml.sh datasets`. The controlled blends it also
   builds are not used.
3. `submit_deblend.sh pilot`: every stage for 300 steps (run suffix `_pilot`), then every evaluation on
   500 val objects. Check from it:
   - finite losses and the training speed;
   - the logs of `logs/deblend_*`;
   - `frozen_check.json` of each run;
   - `run.json` (λ_D1 calibration, parameter counts).

   Then set `deblend.train.train_steps` from the measured speed.
4. `submit_deblend.sh all`: the eight trainings, then the evaluations on the test split. The stages that depend
   on a VAE wait for its approval:
   - K2 waits for K1, A and B for K1 and K2, C2 for C1.
   - The campaign runs `check_vaes` (Rubin VAE, K1, C1) and then `check_k2` on the val split.
   - After reading them, `dp2-ml <cfg> deblend-approve <stage> --note "..."` releases the next stages.
5. `SEEDS="1 2" submit_deblend.sh seeds`: replicates of the students (A, B, C2, C3).
6. `submit_deblend.sh final`: holdout, once.

`submit_deblend.sh status` prints the state of every node of every campaign.

**How the campaign moves forward** (`deblend/campaign.py`).
- The dev QoS refuses more than about ten queued jobs per user. Submitting each training as a fixed chain of
  2-hour jobs (80 jobs for the campaign) is therefore impossible. Each step writes a campaign spec under
  `deblend/campaign/` and submits only the nodes whose dependencies are met.
- Every campaign job runs `dp2-ml <cfg> deblend-advance` when it ends, or 5 minutes before its walltime. That
  call submits what has become ready: the next stages, or the same training again.
- A training stops on its own after `DEBLEND_TIME_BUDGET_MIN` minutes (100 by default in `deblend.slurm`). It
  writes its backup with the epoch in progress, does not write `DONE`, and the next job resumes from the backup.
- At most `deblend.campaign.max_queued` jobs of the user (8 by default) sit in the dev QoS, the user's other jobs
  included. A refused submission is retried at the next advance.
- A node whose command raised an exception leaves a marker in `deblend/campaign/failed/<job name>` and is not
  resubmitted. After fixing the cause, `dp2-ml <cfg> deblend-advance retry <job name>` resubmits it.
- A node is also given up after `max_jobs_train` (30) or `max_jobs_eval` (2) jobs.
- An evaluation whose `summary.json` already exists counts as done. To redo it, delete its folder.

**Outputs** go under `$DP2_ML_ROOT/deblend/`:
- `norm_stats.json`;
- `runs/<name>/`: `run.json`, the config snapshot, `history.csv`, the weights, `backup/`,
  `frozen_check.json`, `latent_stats.json`, `DONE`;
- `evaluations/<what>_<split>/`: `objects.parquet`, `summary.json`, figures.

**Archiving the old architecture:**

```bash
mkdir -p $STORE/dp2-archive && tar -C $DP2_ML_ROOT -cf $STORE/dp2-archive/legacy_stage12_runs.tar runs evaluations
```

Run it only if those folders exist; the git tag `legacy-stage12` marks the code.

## Evaluations (`deblend-eval`)

| what | content |
|---|---|
| `d1` | Isolated galaxies. What each latent restores in Rubin: R→R (Rubin VAE), E→R (K1 + K2), (R, E)→R (C1). Then the three final models applied to isolated Rubin stamps. Measured on the i band: shapes (adaptive moments, and REGAUSS with a Gaussian PSF from the catalogue PSF moments), size, aperture fluxes in six bands, colours, HSM failures. Observational predictive calibration of the samples (a noise draw at the observed ivar, then measured): coverage at 50 / 68 / 90 / 95 %, PIT, CRPS, energy score. |
| `masking` | The K1 latent on D1 Euclid stamps, with and without real D2 neighbour masks: latent shift in posterior σ, and the change in decoded flux, size and shape, by mask fraction. |
| `d2` | Real blends, the same objects for all runs. Shapes are measured both as the mean of the per-sample shapes and as the shape of the mean image. Euclid VIS REGAUSS shapes are read through the Rubin-vs-VIS relation fitted on D1 val. Also reported: \|e\| distribution, position angle, alignment with the neighbour, size, over-subtraction of the blend, HSM failures. Results are binned by blendedness, S/N, magnitude, separation, contrast, resolution, mask severity and field. Paired run-to-run differences come with a patch block bootstrap. |
| `cost` | Parameters; time per galaxy for 10 / 50 / 100 samples; context time; CFM latent convergence against a 200-step Heun reference for Euler and Heun at NFE 5 to 100; peak GPU memory. |
| `latent` | K1 and C1 latents: variance per dimension, PCA spectrum, participation ratio. C1 decoder Jacobians, noise-weighted: the directions that move the Rubin image but hardly the Euclid one, and their effect on Rubin fluxes, size and shape. |

## Known limits, stated rather than hidden

- **No isolated Rubin truth on D2.** D2 numbers are comparisons with references that are themselves
  measurements, never a calibration of the Rubin posterior.
- **The D2 reference is Euclid VIS read through a D1 relation.** That relation may not transfer without bias to
  blended targets.
- **REGAUSS uses a Gaussian PSF built from catalogue moments.** The datasets do not store the PSF images; a
  shear-response test of the metacalibration type would need them, or the same Gaussian approximation. The
  shear response is therefore not measured yet: see the open items.
- **MC dropout diversity is not a calibrated uncertainty by construction.** The latent MSE penalises the
  student's variance: E‖Z_B − Z_E‖² = ‖E Z_B − E Z_E‖² + tr Cov Z_B + tr Cov Z_E.
- **The CFM of Run B learns the mixture of K1 posteriors over the E_c compatible with X.** It is bounded by the
  Euclid-only teacher.
- **Run C's teacher bounds Run C's student.** The C2 objective is a variational bound of p(E_c | X): it does not
  constrain the Rubin information to which Euclid is insensitive. The `latent` Jacobian analysis looks for that
  information.
- **The comparison is between complete pipelines, not a single-variable ablation.** Run C uses D1 during its
  D2 stages; Runs A and B do not.
- **The Grishin et al. manuscript could not be retrieved.** It is not on arXiv, the web or GitHub as of
  2026-11-24. K1 / K2 / A follow the campaign specification: latent MSE (squared L2 norm averaged over
  dimensions and batch), whereas the manuscript is reported to write an L2 norm without the square.
