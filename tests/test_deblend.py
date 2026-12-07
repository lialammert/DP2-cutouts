# test_deblend.py
# Anna Preto
# AstroDeep Project
# The deblending campaign (Runs A, B, C) on tiny synthetic D1 / D2 stores: numerics of the likelihoods, KL
# divergences and Cholesky heads, flow matching on a toy conditional problem, MC dropout at inference, every stage
# trained for two steps in dependency order with frozen parts checked, and Rubin-only inference.

import json

import numpy as np
import pandas as pd
import pytest

keras = pytest.importorskip("keras")
from keras import ops  # noqa: E402

N_R, N_E, B_R = 17, 33, 6


def _blob(n, rng, amp, sig, dx=0.0, dy=0.0):
    yy, xx = np.indices((n, n))
    c = (n - 1) / 2
    return amp * np.exp(-((xx - c - dx) ** 2 + (yy - c - dy) ** 2) / (2 * sig ** 2))


def _write_store(path, meta, arrays):
    from dp2_cutouts.pairs import store
    sh = path / "shards" / "p0"
    store.write_shard(sh, meta, arrays, pd.DataFrame(), info=dict(patch="p0"))
    store.merge_shards([sh], path, dict(name=path.name))


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    from dp2_cutouts.mlconfig import MLConfig
    root = tmp_path_factory.mktemp("ml")
    rng = np.random.default_rng(0)
    n = 24
    split = np.array(["train"] * 16 + ["val"] * 8)
    rf = np.stack([np.stack([_blob(N_R, rng, 50 * (b + 1), 2.0) for b in range(B_R)], -1) for _ in range(n)])
    rf = (rf + rng.normal(0, 1, rf.shape)).astype(np.float32)
    ef = np.stack([np.stack([_blob(N_E, rng, 5.0, 3.0)] * 4, -1) for _ in range(n)])
    ef = (ef + rng.normal(0, 0.05, ef.shape)).astype(np.float32)
    fill = np.zeros((n, N_E, N_E), bool)
    fill[:, :5, :5] = True
    d1 = dict(rubin_flux=rf, rubin_ivar=np.ones_like(rf), rubin_mask=np.zeros(rf.shape, bool), euclid_flux=ef,
              euclid_ivar=np.full_like(ef, 400.0), euclid_mask=np.zeros(ef.shape, bool),
              euclid_present=np.ones((n, 4), bool), euclid_fill=fill)
    common = dict(split=split, tract=np.full(n, 5063), patch=np.arange(n) % 4, snr_i=np.linspace(5, 80, n))
    for b in "ugrizy":
        # The 18 Rubin PSF scalars of the catalogue (deblend.psf_condition).
        common.update({f"psf_sigma_{b}": rng.uniform(0.25, 0.45, n), f"psf_e1_{b}": rng.normal(0.01, 0.03, n),
                       f"psf_e2_{b}": rng.normal(-0.01, 0.03, n)})
    # Alignment columns of D1 / D2 (frame offset, 2026-11-30); their own generator, so that the draws above are as
    # before.
    ra = np.random.default_rng(7)
    rs = np.random.default_rng(11)
    common.update(e1_vis=rs.normal(0, 0.25, n), e2_vis=rs.normal(0, 0.25, n), hsm_vis_ok=rs.random(n) > 0.1)
    common.update(astrometric_west_arcsec=ra.normal(0, 0.1, n), astrometric_north_arcsec=ra.normal(0, 0.1, n),
                  rubin_subpixel_dx=ra.uniform(-0.5, 0.5, n), rubin_subpixel_dy=ra.uniform(-0.5, 0.5, n),
                  euclid_subpixel_dx=np.full(n, -0.5), euclid_subpixel_dy=np.full(n, -0.5))
    _write_store(root / "datasets" / "d1", pd.DataFrame(dict(common, object_id=np.arange(n))), d1)
    # D2: groups of two Euclid targets sharing a Rubin owner; the second one is further from the Rubin centre.
    blend = rf + np.roll(rf, 3, axis=2)
    meta2 = pd.DataFrame(dict(common, group_id=[f"g{i // 2}" for i in range(n)], sb_rubin=np.linspace(0.05, 1, n),
                              euclid_dec=np.where(np.arange(n) % 2, -28.0, -48.0), euclid_vis_mag=np.full(n, 24.0),
                              partner_vis_mag=np.full(n, 23.5), partner_sep_arcsec=np.full(n, 0.8),
                              partner_dx_px=np.full(n, 3), partner_dy_px=np.zeros(n, int),
                              partner_kept=np.ones(n, bool),
                              euclid_object_id=np.arange(100, 100 + n),
                              rc_offset_x_px=[0 if i % 2 == 0 else 3 for i in range(n)],
                              rc_offset_y_px=np.zeros(n, int)))
    d2 = dict(rubin_flux=blend, rubin_ivar=np.ones_like(blend), rubin_mask=np.zeros(blend.shape, bool),
              rubin_flux_rc=blend, rubin_ivar_rc=np.ones_like(blend), rubin_mask_rc=np.zeros(blend.shape, bool),
              euclid_flux=ef, euclid_ivar=np.full_like(ef, 400.0), euclid_mask=np.zeros(ef.shape, bool),
              euclid_present=np.ones((n, 4), bool), euclid_fill=fill)
    _write_store(root / "datasets" / "d2", meta2, d2)
    tr = dict(batch_size=4, learning_rate=1e-3, global_clipnorm=1.0, train_steps=None, epochs=1,
              early_stopping_patience=5, backup_every_steps=None, val_max_examples=None, warmup_frac=0.02,
              final_lr_frac=0.01)
    raw = dict(ml_root=str(root), seed=1, rubin=dict(bands=list("ugrizy"), stamp_px=N_R),
               euclid=dict(bands=["VIS", "Y", "J", "H"], stamp_px=N_E, pixel_scale=0.1, vis_psf_fwhm=0.16),
               deblend=dict(euclid_band="VIS", latent_dim=4, d2_centering="rubin", seed=3, train=tr,
                            psf_condition=True,
                            rubin_vae=dict(beta=1.0, kl_warmup_frac=0.1), k1=dict(beta=1.0, kl_warmup_frac=0.1),
                            c1=dict(kl_warmup_frac=0.1),
                            A=dict(embed=16, draws=4, val_draws=6, replay=True, stats_batches=2),
                            B=dict(hidden=[16, 16, 16], time_dim=8, replay=True, ema=0.9, val_triplets=3,
                                   stats_batches=2),
                            c2=dict(lambda_d1="auto"),
                            c3=dict(hidden=[16, 16], time_dim=8, ema=0.9, val_triplets=3, stats_batches=2),
                            eval=dict(k_samples=3, max_examples=8, batch_size=4, bootstrap=5, jacobian_n=2,
                                      relation_max_examples=8, latent_max_examples=8, mask_pool=4, nfe=4,
                                      cost_batch=4, cost_k=2),
                            runs={k: f"t_{k}" for k in ("rubin_vae", "k1", "k2", "A", "B", "c1", "c2", "c3")}))
    c = MLConfig(raw=raw, path=root / "cfg.yaml")
    from dp2_cutouts.deblend import data
    data.deblend_dir(c).mkdir(parents=True, exist_ok=True)
    (data.deblend_dir(c) / "norm_stats.json").write_text(json.dumps(data.compute_norm_stats(c)))
    return c


# ----------------------------------------------------------------------------- numerics
def test_kl_divergences_match_numpy():
    from dp2_cutouts.deblend.layers import tril_from_params
    from dp2_cutouts.deblend.likelihood import kl_tril_std, kl_tril_tril, kl_tril_tril_numpy
    rng = np.random.default_rng(1)
    d = 5
    p = rng.normal(size=(2, d * (d + 1) // 2)).astype(np.float32)
    L = np.asarray(ops.convert_to_numpy(tril_from_params(ops.convert_to_tensor(p), d)))
    assert np.all(np.diagonal(L, axis1=1, axis2=2) > 0) and np.allclose(L, np.tril(L))
    mu = rng.normal(size=(2, d)).astype(np.float32)
    got = np.asarray(ops.convert_to_numpy(kl_tril_tril(mu[:1], L[:1], mu[1:], L[1:])))[0]
    ref = kl_tril_tril_numpy(mu[0], L[0] @ L[0].T, mu[1], L[1] @ L[1].T)
    assert got == pytest.approx(ref, rel=1e-3)
    got0 = float(ops.convert_to_numpy(kl_tril_std(mu[:1], L[:1]))[0])
    assert got0 == pytest.approx(kl_tril_tril_numpy(mu[0], L[0] @ L[0].T, np.zeros(d), np.eye(d)), rel=1e-3)


def test_observational_likelihood_ignores_unobserved_pixels():
    from dp2_cutouts.deblend.likelihood import chi2_per_pixel, gaussian_nll
    x = np.zeros((1, 3, 3, 1), np.float32)
    mu = np.ones_like(x)
    w = np.full_like(x, 4.0)
    w[0, 0, 0, 0] = 0.0
    assert float(gaussian_nll(x, mu, w)[0]) == pytest.approx(0.5 * 4.0 * 8)
    assert float(chi2_per_pixel(x, mu, w)[0]) == pytest.approx(4.0)


def test_noise_fill_replaces_only_flagged_pixels():
    from dp2_cutouts.deblend.data import noise_fill
    rng = np.random.default_rng(0)
    f = np.full((2, 8, 8, 1), 100.0, np.float32)
    iv = np.full_like(f, 1 / 4.0)
    bad = np.zeros(f.shape, bool)
    bad[0, :2] = True
    out = noise_fill(f, iv, bad, rng)
    assert np.all(out[~bad] == 100.0) and np.all(np.abs(out[bad]) < 20)


def test_d2_rubin_centring_keeps_one_target_per_group(cfg):
    from dp2_cutouts.deblend.data import d2_rows
    from dp2_cutouts.pairs.store import Store
    meta = Store(cfg.dataset_dir("d2")).meta
    rows = d2_rows(meta, "train", "rubin")
    assert len(rows) == 8 and np.all(meta.loc[rows, "rc_offset_x_px"] == 0)
    assert len(d2_rows(meta, "train", "euclid")) == 16


# ----------------------------------------------------------------------------- flow matching
def test_d2_selection_drops_groups_whose_nearest_target_fails(cfg):
    from dp2_cutouts.deblend.data import d2_keep, d2_rows
    from dp2_cutouts.mlconfig import MLConfig
    meta = pd.DataFrame(dict(split="train", group_id=["g0", "g0", "g1", "g1", "g2", "g2"],
                             rc_offset_x_px=[0, 3, 0, 3, 0, 3], rc_offset_y_px=0, euclid_object_id=range(6),
                             sep_delta_e=[0.0, 0.0, 0.5, 0.0, 0.0, 0.0], sep_centroid_shift_arcsec=0.0,
                             sep_rel_size_change=0.0, sep_rel_flux_change=0.0,
                             euclid_vis_mag=[22.0, 22.0, 22.0, 22.0, 99.0, 22.0]))
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["d2_selection"] = dict(
        before_after=dict(max_delta_e=0.02, max_centroid_shift_arcsec=0.05, max_rel_size_change=0.05,
                          max_rel_flux_change=0.05), vis_mag_max="auto", vis_mag_quantile=1.0)
    c = MLConfig(raw=raw, path=cfg.path)
    import dp2_cutouts.deblend.data as D
    old = D.d1_vis_mag_limit
    D.d1_vis_mag_limit = lambda cfg_, q: 25.0
    try:
        keep, info = d2_keep(c, meta)
    finally:
        D.d1_vis_mag_limit = old
    assert keep.tolist() == [True, True, False, True, False, True] and info["vis_mag_max"] == 25.0
    # g1's nearest member fails the test and g2's is too faint: those groups are dropped, not given the farther one.
    assert d2_rows(meta, "train", "rubin", keep).tolist() == [0]
    assert d2_keep(cfg, meta)[0].all()          # no deblend.d2_selection: everything
    # D1's cut 1 on the targets (point-like / spurious Euclid objects), from d2/euclid_flags.parquet.
    raw["deblend"]["d2_selection"] = dict(euclid_cut1=True)
    c = MLConfig(raw=raw, path=cfg.path)
    flags = c.dataset_dir("d2") / "euclid_flags.parquet"
    pd.DataFrame(dict(euclid_object_id=np.arange(6, dtype=np.int64),
                      euclid_cut1_pass=[True, False, True, True, True, True])).to_parquet(flags)
    try:
        keep, info = d2_keep(c, meta)
    finally:
        flags.unlink()
    assert keep.tolist() == [True, False, True, True, True, True] and info["pass_euclid_cut1"] == 5 / 6
    with pytest.raises(FileNotFoundError):
        d2_keep(c, meta)


def test_cfm_integrators_are_exact_on_a_constant_field():
    from dp2_cutouts.deblend.cfm import integrate, steps_for_nfe

    class Const:
        def __call__(self, z, t, h):
            return ops.ones_like(z) * 2.0

    z0 = np.zeros((3, 2), np.float32)
    for m in ("euler", "heun"):
        z = np.asarray(ops.convert_to_numpy(integrate(Const(), z0, np.zeros((3, 1), np.float32),
                                                      steps_for_nfe(10, m), m)))
        assert np.allclose(z, 2.0, atol=1e-5)
    with pytest.raises(ValueError):
        steps_for_nfe(5, "heun")


def test_cfm_learns_a_bimodal_conditional_target():
    # Context +1: z1 = +-2 (two modes); context -1: z1 = -5. The trained flow puts samples near the right modes.
    from dp2_cutouts.deblend import cfm
    keras.utils.set_random_seed(0)
    field = cfm.VelocityField(1, (64, 64))
    gen = keras.random.SeedGenerator(0)
    opt = keras.optimizers.Adam(3e-3)
    rng = np.random.default_rng(0)

    class Wrap(keras.Model):
        def __init__(self):
            super().__init__()
            self.f = field

        def call(self, x):
            return x

        def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
            return cfm.cfm_loss(self.f, x["z1"], x["h"], gen)

    n = 4096
    h = np.where(rng.random(n) < 0.5, 1.0, -1.0)[:, None].astype(np.float32)
    z1 = np.where(h > 0, rng.choice([-2.0, 2.0], (n, 1)), -5.0).astype(np.float32) + \
        rng.normal(0, 0.1, (n, 1)).astype(np.float32)
    w = Wrap()
    field(ops.zeros((1, 1)), ops.zeros((1, 1)), ops.zeros((1, 1)))
    w.compile(optimizer=opt)
    w.fit(dict(z1=z1, h=h), epochs=40, batch_size=256, verbose=0)
    s_pos = np.asarray(ops.convert_to_numpy(cfm.sample(field, np.ones((1, 1), np.float32), 400, 40, "heun", gen)))
    s_neg = np.asarray(ops.convert_to_numpy(cfm.sample(field, -np.ones((1, 1), np.float32), 200, 40, "heun", gen)))
    assert abs(np.median(s_neg) + 5.0) < 0.6
    frac_pos = float(np.mean(s_pos > 0))
    assert 0.25 < frac_pos < 0.75                       # both modes populated
    assert np.mean(np.abs(np.abs(s_pos) - 2.0) < 0.8) > 0.7


# ----------------------------------------------------------------------------- MC dropout
def test_dropout_draws_of_run_a_follow_their_masks():
    # The same masks give the same draws, other masks other draws; all units kept = the plain prediction; the PSF
    # is appended to every draw.
    from dp2_cutouts.deblend.models import RubinBlendRegressor
    keras.utils.set_random_seed(0)
    m = RubinBlendRegressor(4, 16, 0.5)
    x = np.random.default_rng(0).normal(size=(2, N_R, N_R, B_R)).astype(np.float32)
    c = np.random.default_rng(1).normal(size=(2, 18)).astype(np.float32)
    plain = np.asarray(ops.convert_to_numpy(m(x, cond=c)))
    u = np.random.default_rng(2).random((2, 5, 16)).astype(np.float32)
    a, b = (np.asarray(ops.convert_to_numpy(m.draws(x, c, u))) for _ in range(2))
    assert a.shape == (2, 5, 4) and np.allclose(a, b) and np.std(a, axis=1).mean() > 0
    m0 = RubinBlendRegressor(4, 16, 0.0)
    p0 = np.asarray(ops.convert_to_numpy(m0(x, cond=c)))
    d0 = np.asarray(ops.convert_to_numpy(m0.draws(x, c, u)))
    np.testing.assert_allclose(d0, np.repeat(p0[:, None], 5, axis=1), rtol=1e-5, atol=1e-5)
    assert plain.shape == (2, 4)


# ----------------------------------------------------------------------------- every stage, in order
def test_every_stage_trains_with_frozen_parts_and_samples_from_rubin_only(cfg):
    import inspect

    from dp2_cutouts.deblend import infer, train
    from dp2_cutouts.deblend.data import D2Batches, load_norm_stats
    for stage in ("rubin_vae", "k1", "k2", "A", "B", "c1", "c2", "c3"):
        rd = train.train(cfg, stage, max_steps=2)
        assert (rd / "DONE").exists(), stage
        run = json.loads((rd / "run.json").read_text())
        if train.DEPENDS[stage]:
            assert json.loads((rd / "frozen_check.json").read_text())["unchanged"]
        sched = run["settings"]["schedule"]
        assert sched["total_updates"] >= 2 and sched["warmup_updates"] == round(0.02 * sched["total_updates"])
        head = (rd / "history.csv").read_text().splitlines()[0]
        assert "grad_norm_mean" in head and "grad_norm_q95" in head and "grad_norm_nonfinite" in head
        gn = json.loads((rd / "grad_norms.json").read_text())
        assert gn["all"]["n"] == sched["total_updates"] and gn["stats_from"] == sched["grad_stats_from"]
        if stage == "c2":
            lam = json.loads((rd / "lambda_d1.json").read_text())
            assert lam["n_measurements"] >= 1 and lam["target"] > 0 and np.isfinite(lam["target"])
        if stage in ("A", "B", "c3"):
            assert json.loads((rd / "best.json").read_text())["monitor"] == train.MONITOR[stage]
    # CFM velocity field of the planned size (d = 32, context 128): a few tens of thousands of parameters.
    from dp2_cutouts.deblend.cfm import VelocityField
    f = VelocityField(32)
    f(ops.zeros((1, 32)), ops.zeros((1, 1)), ops.zeros((1, 128)))
    assert f.count_params() == 41376

    # Rubin-only inference: the samplers take the blend input only.
    d = cfg["deblend"]["latent_dim"]
    sr = load_norm_stats(cfg)["rubin"]["scale"]
    x, _ = D2Batches(cfg, "val", 4, False, fields=("blend",))[0]
    assert set(x) == {"x_in", "x_flux", "x_w", "x_psf"} and x["x_psf"].shape == (4, 18)
    s = {st: train.settings(cfg, st) for st in ("A", "B", "c3")}
    dec_k2 = train.load_decoder(train.run_dir(cfg, "k2") / "decoder_best.weights.h5", N_R, B_R, d, cfg)
    dec_c1 = train.load_decoder(train.run_dir(cfg, "c1") / "dec_r_best.weights.h5", N_R, B_R, d, cfg)
    # A and B share one K1 latent standardisation (written once, read by the second).
    assert len(list((train.data.deblend_dir(cfg) / "latent_stats").glob("k1_*.json"))) == 1
    assert json.loads((train.run_dir(cfg, "A") / "latent_stats.json").read_text()) == \
        json.loads((train.run_dir(cfg, "B") / "latent_stats.json").read_text())
    samplers = dict(
        A=infer.RunASampler(train.load_student(cfg, "A", train.run_dir(cfg, "A"), d, s["A"]), dec_k2, sr),
        B=infer.CFMSampler(train.load_student(cfg, "B", train.run_dir(cfg, "B"), d, s["B"]), dec_k2, sr, 4, "euler"),
        C=infer.CFMSampler(train.load_student(cfg, "c3", train.run_dir(cfg, "c3"), d, s["c3"]), dec_c1, sr, 4,
                           "heun"))
    for name, smp in samplers.items():
        params = set(inspect.signature(smp.__call__).parameters)
        assert not any("e_" in p or "euclid" in p for p in params), name
        z, img = smp(x["x_in"], 3, cond=x["x_psf"])
        assert z.shape == (4, 3, d) and img.shape == (4, 3, N_R, N_R, B_R) and np.all(np.isfinite(img)), name
    za = samplers["A"].latents(x["x_in"], 5, cond=x["x_psf"])
    assert np.std(za, axis=1).mean() > 0          # MC dropout gives diverse samples


def test_latent_residual_block_warm_starts_with_the_same_posteriors_and_frozen_decoders(cfg):
    # deblend.<stage>.latent_res_hidden + init_from + freeze_decoders (2026-11-28): the warm-started VAE gives
    # exactly the source run's posteriors before any update; after training its decoders are unchanged (frozen
    # check), its encoder moved and it reloads with its block (width read from its run.json).
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    from dp2_cutouts.ml.debvader_bridge import weights_fingerprint
    raw = json.loads(json.dumps(cfg.raw))
    for st in ("rubin_vae", "c1"):
        raw["deblend"][st] = dict(raw["deblend"].get(st) or {}, latent_res_hidden=8, init_from=f"t_{st}",
                                  freeze_decoders=True, kl_warmup_frac=0.0)
        raw["deblend"]["runs"][st] = f"t_{st}_res"
    # The Rubin VAE as on Jean Zay: a short run of train_steps updates, validated every updates_per_epoch on a few
    # val galaxies above an S/N (the fixture's 8 val rows: S/N 5-80).
    raw["deblend"]["rubin_vae"]["train"] = dict(train_steps=4, updates_per_epoch=2, val_max_examples=3,
                                                val_min_snr=40.0)
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    d = int(cfg["deblend"]["latent_dim"])
    src_r = train.run_dir(cfg, "rubin_vae")
    for st in ("rubin_vae", "c1"):
        s = train.settings(cfg2, st)
        model, loaders, frozen, _ = train.build(cfg2, st, s, 3, {})
        x, _ = loaders[1][0]
        if st == "rubin_vae":
            assert model.encoder.res is not None and set(frozen) == {"decoder"}
            got = model.encoder(x["r_in"], cond=x["r_psf"])
            ref = train.load_rubin_encoder(cfg, src_r, d)(x["r_in"], cond=x["r_psf"])
        else:
            assert model.encoder.res is not None and set(frozen) == {"dec_r", "dec_e"}
            s_c1 = json.loads((train.run_dir(cfg, "c1") / "run.json").read_text())["settings"]
            got = model.encoder(x["r_in"], x["e_in"], cond=x["r_psf"])
            ref = train.load_joint_encoder(cfg, train.run_dir(cfg, "c1"), d, s_c1)(x["r_in"], x["e_in"],
                                                                                  cond=x["r_psf"])
        for a, b in zip(got, ref):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)
        assert not any(v.trainable for k in frozen for v in getattr(model, k).weights)
        rd = train.train(cfg2, st, max_steps=None if st == "rubin_vae" else 3)
        assert (rd / "DONE").exists() and json.loads((rd / "frozen_check.json").read_text())["unchanged"]
        run = json.loads((rd / "run.json").read_text())
        assert run["settings"]["init_from_run"].endswith(f"t_{st}")
        start = json.loads((rd / "start_val.json").read_text())
        assert np.isfinite(start["total_loss"])
        if st == "rubin_vae":
            sch = run["settings"]["schedule"]
            assert (sch["epochs"], sch["updates_per_epoch"], sch["total_updates"]) == (2, 2, 4)
            assert len((rd / "history.csv").read_text().splitlines()) == 1 + 2
            assert 1 <= len(loaders[1].rows_all) <= 3
    enc = train.load_rubin_encoder(cfg2, train.run_dir(cfg2, "rubin_vae"), d)
    assert enc.res is not None and train.res_hidden_of(src_r) == 0
    assert weights_fingerprint(enc.embed) != weights_fingerprint(train.load_rubin_encoder(cfg, src_r, d).embed)
    dec0 = train.load_decoder(src_r / "decoder_best.weights.h5", N_R, B_R, d, cfg)
    dec1 = train.load_decoder(train.run_dir(cfg2, "rubin_vae") / "decoder_best.weights.h5", N_R, B_R, d, cfg)
    assert weights_fingerprint(dec0) == weights_fingerprint(dec1)


def test_a_training_stopped_on_its_time_budget_resumes_the_cut_epoch(cfg):
    from dp2_cutouts.deblend import train
    rd = train.train(cfg, "k1", seed=7, time_budget_s=1e-6)
    assert not (rd / "DONE").exists()
    meta = json.loads((rd / "backup" / "training_metadata.json").read_text())
    assert meta["epoch"] == 0                      # the cut epoch is redone, not skipped
    rd = train.train(cfg, "k1", seed=7)
    assert (rd / "DONE").exists()


def test_evaluations_run_on_the_trained_campaign(cfg):
    # After the stage test (same module fixture): every evaluation produces its summary.
    from dp2_cutouts.deblend import evaluate
    from dp2_cutouts.mlconfig import MLConfig
    # The synthetic galaxies have no reliable high-S/N shapes: on them the D1 relation guard stops the evaluation
    # (checked below); the end-to-end run relaxes it.
    with pytest.raises(RuntimeError, match="D1 relation"):
        evaluate.run(cfg, "d2", split="val")
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"].setdefault("eval", {}).update(relation_min_snr=0, relation_min_pairs=0, relation_max_slope_dev=100,
                                                  relation_max_offset=100)
    loose = MLConfig(raw=raw, path=cfg.path)
    for what in ("d1", "masking", "d2", "cost", "latent", "check_vaes", "check_k2"):
        summ = evaluate.run(loose, what, split="val")
        assert summ, what
    chk = json.loads((evaluate.out_dir(cfg, "check_vaes", "val", None) / "summary.json").read_text())
    assert {"rvae", "c1", "k1k2"} <= set(chk["paths"]) and set(chk["vis_paths"]) == {"k1_vis", "c1_vis"}
    assert set(chk["latent"]) == {"rvae", "k1", "c1"} and not chk["probabilistic"]
    assert len(chk["latent"]["k1"]["kl_per_dim"]) == 4
    d2 = json.loads((evaluate.out_dir(cfg, "d2", "val", None) / "summary.json").read_text())
    assert d2["d1_relation"]["reference"] == "vis" and set(d2["shape_by_snr"]) == {"A", "B", "C"}
    assert set(d2["runs"]) == {"A", "B", "C"} and "A_minus_B" in d2["paired"]
    d1 = json.loads((evaluate.out_dir(cfg, "d1", "val", None) / "summary.json").read_text())
    assert {"rvae", "k1k2", "c1"} <= set(d1["paths"]) and set(d1["probabilistic"]) == {"A", "B", "C"}


def test_side_reads_runs_of_positions_with_pread(tmp_path):
    # compact.Side: any set of positions, dense runs, gaps read through or skipped, long runs cut: same rows as numpy.
    from dp2_cutouts.deblend import compact
    a = np.arange(500 * 3 * 3 * 2, dtype=np.float32).reshape(500, 3, 3, 2)
    np.save(tmp_path / "x.npy", a)
    pos_of = np.arange(500)[::-1].copy()                  # row r is at position 499 - r
    side = compact.Side(tmp_path / "x.npy", pos_of, [], False, "t")
    side.MAX_READ = 7 * side.row_bytes                    # force cut runs
    for rows in ([3], [0, 1, 2, 3], [5, 400, 6, 499, 7], list(range(0, 500, 3)), list(range(100, 160))):
        np.testing.assert_array_equal(side.take(rows), a[pos_of[rows]])
    mem = compact.Side(tmp_path / "x.npy", pos_of, list(range(50, 90)), True, "t")
    np.testing.assert_array_equal(mem.take([60, 50, 89]), a[pos_of[[60, 50, 89]]])


def test_block_order_reads_consecutive_rows():
    # deblend.train.read_block: a training epoch visits every row once, in shuffled blocks of consecutive rows.
    from dp2_cutouts.deblend.data import Batches
    rows = np.arange(5, 101)                            # 96 rows: 12 full blocks of 8
    b = Batches(rows, 16, True, 3, block=8)
    assert sorted(b.order.tolist()) == rows.tolist()
    assert all((np.diff(b.order[k:k + 8]) == 1).all() for k in range(0, 96, 8))
    assert not (b.order == rows).all()                  # shuffled
    one = Batches(rows, 16, True, 3).order              # read_block 1: rows one by one
    assert sorted(one.tolist()) == rows.tolist() and (np.diff(one) != 1).sum() > 48


def test_d1_vis_mag_limit_reads_the_d1_metadata(tmp_path):
    # The D2 selection's VIS limit read on the D1 metadata itself (a missing import once failed only on Jean Zay,
    # where vis_mag_max: auto reaches this function; the selection test above replaces it).
    from dp2_cutouts.deblend.data import d1_vis_mag_limit
    from dp2_cutouts.mlconfig import MLConfig
    d = tmp_path / "datasets" / "d1"
    d.mkdir(parents=True)
    pd.DataFrame(dict(split=["train", "train", "val", "train"], euclid_vis_mag=[22.0, 24.0, 30.0, np.nan],
                      other=1)).to_parquet(d / "meta.parquet")
    c = MLConfig(raw=dict(ml_root=str(tmp_path)), path=tmp_path / "cfg.yaml")
    assert c.dataset_dir("d1") == d
    assert d1_vis_mag_limit(c, 1.0) == 24.0 and d1_vis_mag_limit(c, 0.0) == 22.0


def test_full_covariance_head_starts_well_conditioned():
    # TriLGaussianHead starts near L = identity even on large embeddings, so that the KL divergences between two
    # freshly initialised heads (C2 teacher / student) are finite and moderate (C2 started at KL ~1e35 on real data).
    from dp2_cutouts.deblend.layers import TriLGaussianHead
    from dp2_cutouts.deblend.likelihood import kl_tril_tril
    rng = np.random.default_rng(0)
    h = rng.normal(0, 10, (16, 256)).astype(np.float32)
    a, b = TriLGaussianHead(32), TriLGaussianHead(32)
    (mu_a, La), (mu_b, Lb) = a(h), b(h)
    La, Lb = np.asarray(La), np.asarray(Lb)
    diag = np.diagonal(La, axis1=1, axis2=2)
    off = La - np.einsum("bi,ij->bij", diag, np.eye(32))
    assert np.allclose(diag, 1.0, atol=0.1) and np.abs(off).max() < 0.1
    kl = np.asarray(kl_tril_tril(mu_a, La, mu_b, Lb))
    assert np.isfinite(kl).all() and kl.max() < 10.0


def test_full_covariance_head_passes_gradients_at_start():
    # A tiny but non-zero kernel: the output depends on the embedding from the first step on (the lambda_D1
    # calibration of C2 found zero gradients with an exactly zero kernel).
    import jax
    from dp2_cutouts.deblend.layers import TriLGaussianHead
    h = np.random.default_rng(1).normal(0, 1, (4, 64)).astype(np.float32)
    head = TriLGaussianHead(8)
    head(h)
    g = jax.grad(lambda x: float(0) + jax.numpy.sum(head(x)[1] ** 2) + jax.numpy.sum(head(x)[0] ** 2))(h)
    assert np.abs(np.asarray(g)).max() > 0


def test_lost_flux_selection_of_d1_and_d2(cfg):
    # deblend.d1_selection / d2_selection.max_lost_flux_frac: a pair whose masks hide more than 3 % of the target's
    # light, by more than 3 uncertainties, is left out of every read (D1 rows aligned, D2 by Euclid id).
    from dp2_cutouts.deblend.data import D1Batches, d1_keep, d2_keep
    from dp2_cutouts.mlconfig import MLConfig
    from dp2_cutouts.pairs.store import Store
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["d1_selection"] = dict(max_lost_flux_frac=0.03, lost_sigma=3.0)
    raw["deblend"]["d2_selection"] = dict(max_lost_flux_frac=0.03, lost_sigma=3.0)
    c = MLConfig(raw=raw, path=cfg.path)
    m1 = Store(cfg.dataset_dir("d1")).meta
    m2 = Store(cfg.dataset_dir("d2")).meta
    f1, f2 = cfg.dataset_dir("d1") / "mask_loss.parquet", cfg.dataset_dir("d2") / "mask_loss.parquet"
    frac = np.zeros(len(m1))
    frac[0], frac[1] = 0.5, 0.05                       # row 0 cut; row 1 above 3 % but within 3 sigma: kept
    pd.DataFrame(dict(object_id=m1["object_id"].astype("int64"), lost_flux_frac=frac,
                      lost_flux_sigma=[0.01, 0.05] + [0.001] * (len(m1) - 2), lost_unknown=0.0)).to_parquet(f1)
    pd.DataFrame(dict(euclid_object_id=m2["euclid_object_id"].astype("int64")[:3], lost_flux_frac=[0.2, 0.0, 0.0],
                      lost_flux_sigma=0.01, lost_unknown=0.0)).to_parquet(f2)
    try:
        keep1, info1 = d1_keep(c, m1)
        assert not keep1[0] and keep1[1:].all() and info1["kept"] == pytest.approx(1 - 1 / len(m1))
        assert 0 not in D1Batches(c, m1["split"].iloc[0], 4, False).rows_all
        keep2, info2 = d2_keep(c, m2)
        assert not keep2[0] and keep2[1:].all()          # rows not measured are kept
        assert d1_keep(cfg, m1)[0].all()                  # no d1_selection: everything
    finally:
        f1.unlink()
        f2.unlink()


def test_compact_copies_give_the_same_batches_up_to_the_fixed_noise_draw(cfg, tmp_path):
    # deblend-compact d1 / d2 (flux and weight, VIS only, masked pixels filled once with sky noise), read memory-mapped
    # or in memory: same weights, same flux and network input wherever the weight is > 0 (masked, NaN and ivar <= 0
    # pixels and the neighbour fill included), finite noise elsewhere; the copy is reproducible.
    import shutil

    from dp2_cutouts.deblend import compact, data
    from dp2_cutouts.mlconfig import MLConfig
    root = tmp_path / "ml"
    shutil.copytree(cfg.root / "datasets", root / "datasets")
    shutil.copytree(data.deblend_dir(cfg), root / "deblend")
    rng = np.random.default_rng(5)
    for which in ("d1", "d2"):
        d = root / "datasets" / which
        for name in [k for k in ("rubin_flux", "rubin_flux_rc", "euclid_flux") if (d / f"{k}.npy").exists()]:
            a = np.load(d / f"{name}.npy", mmap_mode="r+")
            a[rng.random(a.shape) < 0.01] = np.nan
            a.flush()
            m = np.load(d / f"{name.replace('flux', 'mask')}.npy", mmap_mode="r+")
            m[rng.random(m.shape) < 0.02] = True
            m.flush()
            iv = np.load(d / f"{name.replace('flux', 'ivar')}.npy", mmap_mode="r+")
            iv[rng.random(iv.shape) < 0.02] = 0.0
            iv.flush()
    raw = json.loads(json.dumps(cfg.raw))
    raw["ml_root"] = str(root)
    off = MLConfig(raw=json.loads(json.dumps(raw)), path=root / "cfg.yaml")
    raw["deblend"]["data"] = dict(compact=True, in_memory=["d1", "d2"], compact_d1=["euclid", "rubin"])
    on = MLConfig(raw=raw, path=root / "cfg.yaml")
    with pytest.raises(RuntimeError, match="deblend-compact"):
        data.D2Batches(on, "train", 4, True, seed=2)
    info1 = compact.build(on, "d1", workers=1)
    info2 = compact.build(on, "d2", workers=2)                # through the process pool
    assert info1["rows"] == 24 and set(info1["sides"]) == {"euclid", "rubin"}
    # Layout: grouped by split (train first), shuffled within each.
    lay = np.load(root / "datasets" / "d1" / "compact" / "rows.npy")
    assert info1["split_ranges"] == {"train": [0, 16], "val": [16, 24]}
    assert sorted(lay[:16]) == list(range(16)) and sorted(lay[16:]) == list(range(16, 24))
    assert not (lay[:16] == np.arange(16)).all()
    assert info2["rows"] == len(np.unique(np.concatenate([data.D2Batches(off, s, 4, False).rows_all
                                                          for s in ("train", "val")])))
    for train in (True, False):
        for cls, split in ((data.D1Batches, "train"), (data.D2Batches, "train"), (data.D2Batches, "val")):
            a, b = cls(off, split, 4, train, seed=2), cls(on, split, 4, train, seed=2)
            assert not a.sides and set(b.sides) == {"euclid", "rubin"}
            assert (b.sides["euclid"].local is not None) == train
            assert sorted(a.rows_all) == sorted(b.rows_all)
            if train:
                # Training order follows the positions in the (shuffled) copy; same rows, same draws per batch.
                key = compact.position_key(on, "d1" if cls is data.D1Batches else "d2")
                assert (np.diff(key[b.rows_all]) > 0).all()
                a.order = b.order.copy()
            for i in range(len(a)):
                xa, xb = a[i][0], b[i][0]
                assert set(xa) == set(xb)
                for pre in ("r", "x", "e"):
                    if f"{pre}_w" not in xa:
                        continue
                    w = xa[f"{pre}_w"]
                    np.testing.assert_array_equal(w, xb[f"{pre}_w"])
                    ok = w > 0
                    np.testing.assert_array_equal(xa[f"{pre}_flux"][ok], xb[f"{pre}_flux"][ok])
                    nb = xa[f"{pre}_in"].shape[-1] - (1 if pre == "e" else 0)
                    np.testing.assert_array_equal(xa[f"{pre}_in"][..., :nb][ok], xb[f"{pre}_in"][..., :nb][ok])
                    if pre == "e":
                        np.testing.assert_array_equal(xa["e_in"][..., 1], xb["e_in"][..., 1])
                    assert np.isfinite(xb[f"{pre}_flux"]).all() and np.isfinite(xb[f"{pre}_in"]).all()
                    assert (~ok).any()
    # The copy is reproducible (fixed noise draw).
    first = np.load(root / "datasets" / "d2" / "compact" / "rubin.npy")
    compact.build(on, "d2", workers=1)
    np.testing.assert_array_equal(first, np.load(root / "datasets" / "d2" / "compact" / "rubin.npy"))
    # A copy of an older dataset is not used.
    (root / "datasets" / "d2" / "meta.parquet").touch()
    import os
    st = os.stat(root / "datasets" / "d2" / "meta.parquet")
    os.utime(root / "datasets" / "d2" / "meta.parquet", ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    assert compact.read_info(on, "d2") is None


def test_bench_times_every_trained_stage_and_the_loaders(cfg):
    # After the stage test (same module fixture): deblend-bench on two tiny batch sizes.
    from dp2_cutouts.deblend import bench
    res = bench.run(cfg, sizes=[2, 4], loader_batches=2, steps=1)
    assert set(res["stages"]) == {"rubin_vae", "k1", "k2", "A", "B", "c1", "c2", "c3"}
    for st, r in res["stages"].items():
        assert set(r["sizes"]) == {2, 4} and r["sizes"][4]["examples_per_s"] > 0, st
        assert r["saturation_batch"] in (2, 4)
    assert res["loaders"]["d1 original batch 4"]["examples_per_s"] > 0
    assert "skipped" in res["loaders"]["d2 compact, memory-mapped"]
    from dp2_cutouts.deblend import layers
    assert not layers.INPUT_NORM                                  # the GPU part ran with the configured (CPU) path


def test_larger_batches_scale_the_learning_rate_and_keep_the_examples_budget():
    from dp2_cutouts.deblend.train import scale_for_batch
    base = dict(batch_size=128, learning_rate=1e-4, lr_scaling="sqrt", lr_reference_batch=128,
                train_examples=5_120_000, train_steps=1)
    assert scale_for_batch(base)["learning_rate"] == pytest.approx(1e-4)
    assert scale_for_batch(base)["train_steps"] == 40000
    big = scale_for_batch(dict(base, batch_size=1024))
    assert big["learning_rate"] == pytest.approx(1e-4 * 8 ** 0.5) and big["train_steps"] == 5000
    assert scale_for_batch(dict(base, batch_size=1024, lr_scaling="none"))["learning_rate"] == 1e-4


def test_input_normalisation_on_the_gpu_gives_the_same_encodings(cfg):
    # deblend.data.normalise_on: gpu hands the encoders the filled flux and normalises inside them: same latent
    # means as the CPU path, up to float rounding, for a Rubin and a Euclid encoder.
    from dp2_cutouts.deblend import data, layers
    from dp2_cutouts.deblend.models import ImageEncoder
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["data"] = dict(normalise_on="gpu")
    gpu = MLConfig(raw=raw, path=cfg.path)
    try:
        xc = data.D2Batches(cfg, "val", 4, False)[0][0]          # Prepare of cfg: normalised on the CPU
        assert not layers.INPUT_NORM
        enc_r, enc_e = ImageEncoder(4, name="r"), ImageEncoder(4, name="e")
        mr, me = (np.asarray(ops.convert_to_numpy(e(ops.convert_to_tensor(xc[k]))[0]))
                  for e, k in ((enc_r, "x_in"), (enc_e, "e_in")))
        xg = data.D2Batches(gpu, "val", 4, False)[0][0]          # flux in, normalisation in the encoders
        assert layers.INPUT_NORM and np.abs(xg["x_in"]).max() > 2  # raw flux, not tanh outputs
        np.testing.assert_array_equal(xg["e_in"][..., 1], xc["e_in"][..., 1])
        gr, ge = (np.asarray(ops.convert_to_numpy(e(ops.convert_to_tensor(xg[k]))[0]))
                  for e, k in ((enc_r, "x_in"), (enc_e, "e_in")))
        np.testing.assert_allclose(gr, mr, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ge, me, rtol=1e-4, atol=1e-5)
    finally:
        layers.INPUT_NORM.clear()


def test_a_stage_trains_data_parallel_on_two_devices(cfg, tmp_path):
    # deblend.k1.train.gpus = 2 on two simulated CPU devices (fresh process: the device count is fixed when JAX
    # starts): trained to DONE, global batch = 2 x the per-device batch, learning rate scaled, warm-up accepted.
    import os
    import subprocess
    import sys

    import yaml
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["k1"] = dict(raw["deblend"].get("k1") or {}, train=dict(gpus=2))
    raw["deblend"]["train"].update(lr_scaling="sqrt", lr_reference_batch=4)
    raw["deblend"]["runs"]["k1"] = "t_k1_dp"
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(raw))
    code = ("from dp2_cutouts.mlconfig import MLConfig\nfrom dp2_cutouts.deblend import train\n"
            f"rd = train.train(MLConfig.load({str(p)!r}), 'k1')\nprint('RUN', rd)\n")
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2", JAX_PLATFORMS="cpu",
               KERAS_BACKEND="jax")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, env=env)
    assert "data parallel on 2 devices" in out.stdout, out.stdout[-2000:] + out.stderr[-3000:]
    rd = next(line.split(" ", 1)[1] for line in out.stdout.splitlines() if line.startswith("RUN "))
    from pathlib import Path
    assert (Path(rd) / "DONE").exists()
    tr = json.loads((Path(rd) / "run.json").read_text())["settings"]["train"]
    assert tr["batch_size"] == 8 and tr["batch_size_per_device"] == 4
    assert tr["learning_rate"] == pytest.approx(tr["learning_rate_reference"] * 2 ** 0.5)


def test_cudnn_failure_under_autotuning_restarts_at_level_zero():
    from dp2_cutouts.mlcli import autotune_fallback_env
    err = "XlaRuntimeError: UNKNOWN: CUDNN_STATUS_EXECUTION_FAILED in cuda_dnn.cc"
    env = dict(XLA_FLAGS="--foo --xla_gpu_autotune_level=3", PATH="p")
    new = autotune_fallback_env(err, env)
    assert new["XLA_FLAGS"] == "--foo --xla_gpu_autotune_level=2" and new["DP2_AUTOTUNE_FALLBACK"] == "1"
    assert new["PATH"] == "p"
    last = autotune_fallback_env(err, new)                             # 3 -> 2 -> 0, then nothing
    assert last["XLA_FLAGS"] == "--foo --xla_gpu_autotune_level=0" and last["DP2_AUTOTUNE_FALLBACK"] == "2"
    assert autotune_fallback_env(err, last) is None
    assert autotune_fallback_env("ValueError: other", env) is None
    assert autotune_fallback_env(err, dict(XLA_FLAGS="--xla_gpu_autotune_level=0")) is None
    assert autotune_fallback_env(err, {})["XLA_FLAGS"] == "--xla_gpu_autotune_level=2"


# ----------------------------------------------------------------------------- recipe of 2026-11-28
def test_energy_score_matches_its_definition_and_stays_finite_on_identical_draws():
    import jax
    from dp2_cutouts.deblend.likelihood import energy_score
    rng = np.random.default_rng(0)
    z = rng.normal(size=(3, 5, 4)).astype(np.float32)
    y = rng.normal(size=(3, 4)).astype(np.float32)
    es, err, spread = (np.asarray(ops.convert_to_numpy(a)) for a in energy_score(z, y))
    for b in range(3):
        e1 = np.mean([np.linalg.norm(z[b, i] - y[b]) for i in range(5)])
        e2 = np.mean([np.linalg.norm(z[b, i] - z[b, j]) for i in range(5) for j in range(5) if i != j])
        assert es[b] == pytest.approx(e1 - 0.5 * e2, rel=1e-5) and spread[b] == pytest.approx(e2, rel=1e-5)
        assert err[b] == pytest.approx(e1, rel=1e-5)
    # Identical draws (dropout masks that coincide): finite gradients, the pair term contributing zero.
    same = np.repeat(z[:, :1], 5, axis=1)
    g = jax.grad(lambda a: jax.numpy.sum(energy_score(a, y)[0]))(jax.numpy.asarray(same))
    assert np.all(np.isfinite(np.asarray(g)))


def test_learning_rate_warms_up_then_decays_to_one_percent():
    from dp2_cutouts.deblend.optim import lr_schedule
    sched, warm = lr_schedule(2e-4, 1000, 0.02, 0.01)
    lr = lambda s: float(ops.convert_to_numpy(sched(s)))  # noqa: E731
    assert warm == 20
    assert lr(0) == pytest.approx(2e-6, rel=1e-3) and lr(20) == pytest.approx(2e-4, rel=1e-3)
    assert lr(10) == pytest.approx(0.5 * (2e-6 + 2e-4), rel=1e-2)
    assert lr(1000) == pytest.approx(2e-6, rel=1e-2) and lr(510) == pytest.approx(0.5 * (2e-4 + 2e-6), rel=1e-2)
    v = [lr(s) for s in range(20, 1001, 10)]
    assert all(a >= b for a, b in zip(v, v[1:]))


def test_global_clipping_statistics_and_ema_start():
    # The global norm is measured before clipping; the EMA copies the weights until ema_start, then averages.
    from dp2_cutouts.deblend.optim import DeblendAdam
    w = keras.Variable(np.zeros(3, np.float32))
    opt = DeblendAdam(0.1, global_clipnorm=1.0, ema=0.5, ema_start=2)
    opt.build([w])
    for _ in range(4):
        opt.apply([ops.convert_to_tensor(np.array([3.0, 4.0, 0.0], np.float32))], [w])
    st = opt.stats()
    assert st["grad_norm_mean"] == pytest.approx(5.0) and st["clipped_frac"] == 1.0 and st["updates"] == 4
    ema = np.asarray(ops.convert_to_numpy(opt._model_variables_moving_average[0]))
    assert not np.allclose(ema, ops.convert_to_numpy(w))      # averaged after ema_start, lagging the weights
    # without warm-up (B2 / B3: ema_start 0, resumed weights): the average starts exactly from the weights at build
    # time, not from zero, then averages
    w0 = keras.Variable(np.full(3, 5.0, np.float32))
    o0 = DeblendAdam(1e-3, None, ema=0.999, ema_start=0)
    o0.build([w0])
    assert np.array_equal(ops.convert_to_numpy(o0._model_variables_moving_average[0]), np.full(3, 5.0, np.float32))
    for _ in range(2):
        o0.apply([ops.convert_to_tensor(np.array([1.0, 1.0, 1.0], np.float32))], [w0])
    avg = np.asarray(ops.convert_to_numpy(o0._model_variables_moving_average[0]))
    assert np.allclose(avg, 5.0, atol=1e-5) and not np.allclose(avg, ops.convert_to_numpy(w0), atol=1e-4)
    assert st["grad_norm_q50"] == pytest.approx(5.0, rel=0.07) and st["grad_norm_q99"] == pytest.approx(5.0, rel=0.07)
    h = opt.run_histograms()
    assert h["all"]["n"] == 4 and h["steady"]["n"] == 4 and h["threshold"] == 1.0
    opt.reset_stats()
    assert opt.stats()["updates"] == 0 and opt.run_histograms()["all"]["n"] == 4    # the run's histogram stays
    # Without a threshold (the pilot): nothing clipped, every norm recorded; a non-finite norm is counted apart;
    # the steady histogram starts at stats_from.
    v = keras.Variable(np.zeros(2, np.float32))
    free = DeblendAdam(0.1, None, stats_from=2)
    free.build([v])
    for g in ([1.0, 0.0], [10.0, 0.0], [100.0, 0.0], [np.nan, 0.0]):
        free.apply([ops.convert_to_tensor(np.array(g, np.float32))], [v])
    st = free.stats()
    assert st["clipped_frac"] == 0.0 and st["updates"] == 3 and st["grad_norm_nonfinite"] == 1
    h = free.run_histograms()
    assert h["all"]["n"] == 3 and h["steady"]["n"] == 1 and h["steady"]["q50"] == pytest.approx(100.0, rel=0.07)


def test_lambda_d1_ramps_from_one_to_its_target_after_the_measurements():
    from dp2_cutouts.deblend.models import C2Model
    from dp2_cutouts.deblend.train import scaled_protocol
    m = C2Model(keras.layers.Dense(1), keras.layers.Dense(1), [1.0], d=4, lambda_auto=True,
                protocol=dict(warm=10, measure=5, ramp=10))
    m.lambda_target.assign(3.0)
    got = []
    for step in (0, 15, 20, 25, 40):
        m.n_updates.assign(float(step))
        got.append(float(ops.convert_to_numpy(m.current_lambda())))
    assert got == pytest.approx([1.0, 1.0, 2.0, 3.0, 3.0])
    fixed = C2Model(keras.layers.Dense(1), keras.layers.Dense(1), [1.0], d=4, lambda_d1=0.3)
    assert float(ops.convert_to_numpy(fixed.current_lambda())) == pytest.approx(0.3)
    p = scaled_protocol(dict(warm=500, measure=200, ramp=200, every=10, batches=2), 300)
    assert p["warm"] + p["measure"] + p["ramp"] <= 180 and p["every"] >= 1 and p["measure"] >= 1


def test_psf_ellipticity_turns_with_the_image():
    # An elliptical Gaussian rotated / flipped like the stamps (ml/data.aug_images): its measured distortion changes
    # exactly as data.psf_features transforms the catalogue e1, e2.
    from dp2_cutouts.deblend.data import psf_features
    from dp2_cutouts.ml.data import aug_images
    n = 41
    yy, xx = np.indices((n, n)) - (n - 1) / 2

    def e12(img):
        ixx, iyy, ixy = ((img * xx * xx).sum(), (img * yy * yy).sum(), (img * xx * yy).sum())
        return (ixx - iyy) / (ixx + iyy), 2 * ixy / (ixx + iyy)

    img = np.exp(-(xx ** 2 / (2 * 4.0 ** 2) + yy ** 2 / (2 * 2.5 ** 2) - 0.3 * xx * yy / 6.0))
    e1, e2 = e12(img)
    stats = dict(mean=[0.0] * 3, std=[1.0] * 3)
    for k in range(4):
        for fl in (False, True):
            r = aug_images(img[None, :, :, None], k, fl)[0, :, :, 0]
            want = psf_features(np.array([[[0.3, e1, e2]]], np.float32), [k], [fl], stats)[0]
            assert e12(r) == pytest.approx((want[1], want[2]), abs=1e-6), (k, fl)
            assert want[0] == pytest.approx(0.3)


def test_fixed_validation_draws_depend_on_the_row_only():
    from dp2_cutouts.deblend.data import fixed_draws
    spec = dict(a=("normal", (3,)), b=("uniform", (2, 4)))
    one = fixed_draws(np.array([5, 9, 2]), spec, salt=1)
    two = fixed_draws(np.array([2, 5]), spec, salt=1)
    np.testing.assert_array_equal(one["a"][0], two["a"][1])
    np.testing.assert_array_equal(one["b"][2], two["b"][0])
    assert np.all((one["b"] >= 0) & (one["b"] < 1))
    other = fixed_draws(np.array([5]), spec, salt=2)
    assert not np.allclose(other["a"][0], one["a"][0])


def test_gradient_norm_is_that_of_the_whole_batch_on_two_devices():
    # Data parallel (keras.distribution.DataParallel, two simulated CPU devices): the norm measured before clipping
    # is the norm of the gradient of the batch-mean loss, the same as on one device (no per-device clipping).
    import os
    import subprocess
    import sys
    code = """
import os, numpy as np, keras
from dp2_cutouts.deblend.optim import DeblendAdam
if os.environ["NDEV"] == "2":
    keras.distribution.set_distribution(keras.distribution.DataParallel(devices=keras.distribution.list_devices()[:2]))
keras.utils.set_random_seed(0)
m = keras.Sequential([keras.Input((5,)), keras.layers.Dense(3), keras.layers.Dense(1)])
opt = DeblendAdam(1e-3, None)
m.compile(optimizer=opt, loss="mse")
x = np.random.default_rng(0).normal(size=(8, 5)).astype("float32")
y = np.random.default_rng(1).normal(size=(8, 1)).astype("float32")
m.train_on_batch(x, y)
print("NORM", repr(opt.stats()["grad_norm_mean"]), len(keras.distribution.list_devices()))
"""
    got = {}
    for n in ("1", "2"):
        env = dict(os.environ, XLA_FLAGS=f"--xla_force_host_platform_device_count={n}", JAX_PLATFORMS="cpu",
                   KERAS_BACKEND="jax", NDEV=n)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, env=env)
        line = next((ln for ln in out.stdout.splitlines() if ln.startswith("NORM ")), None)
        assert line is not None, out.stdout[-2000:] + out.stderr[-3000:]
        _, norm, ndev = line.split()
        assert ndev == n
        got[n] = float(norm)
    assert got["2"] == pytest.approx(got["1"], rel=1e-5) and got["1"] > 0


def test_shape_measurements_over_several_processes_match_one_by_one(monkeypatch):
    # deblend/shapes.shapes_many: the same results, in the same order, with a pool of two worker processes.
    from dp2_cutouts.deblend import shapes as S
    rng = np.random.default_rng(0)
    n = 19
    yy, xx = np.indices((n, n)) - (n - 1) / 2
    imgs = np.stack([np.exp(-(xx ** 2 / (2 * (2 + 0.1 * k) ** 2) + yy ** 2 / 8.0)) * 100 + rng.normal(0, 0.5, (n, n))
                     for k in range(12)]).astype(np.float32)
    valid = np.ones(imgs.shape, bool)
    sig = np.full(12, 1.5)
    one = S.shapes_many(imgs, valid, sig, min_parallel=10 ** 9)
    monkeypatch.setenv("DP2_SHAPE_WORKERS", "2")
    monkeypatch.setattr(S, "_POOL", None)
    try:
        many = S.shapes_many(imgs, valid, sig, min_parallel=2)
    finally:
        if S._POOL is not None:
            S._POOL.shutdown()
        S._POOL = None
    assert len(many) == 12
    for a, b in zip(one, many):
        assert a.keys() == b.keys()
        for k in a:
            assert (a[k] == b[k]) or (np.isnan(a[k]) and np.isnan(b[k])), k


def test_decoding_in_chunks_gives_the_same_images():
    # infer.decode_flat: latents decoded in chunks (cuDNN refuses tensors of more than 2^31 elements) give the same
    # images as in one call; the conditioning follows its rows.
    from dp2_cutouts.deblend import infer
    from dp2_cutouts.deblend.layers import ConvDecoder
    keras.utils.set_random_seed(0)
    dec = ConvDecoder(N_R, B_R)
    rng = np.random.default_rng(0)
    z = rng.normal(size=(10, 4)).astype(np.float32)
    c = rng.normal(size=(10, 18)).astype(np.float32)
    whole = np.asarray(ops.convert_to_numpy(dec(ops.convert_to_tensor(z), cond=ops.convert_to_tensor(c)))) * 2.0
    np.testing.assert_allclose(infer.decode_flat(dec, z, 2.0, c, chunk=3), whole, rtol=1e-5, atol=1e-5)
    zk = z.reshape(5, 2, 4)
    out = infer._decode(dec, 2.0, zk, c[::2])
    assert out.shape == (5, 2, N_R, N_R, B_R)


def test_yaml_snr_bins_are_numbers():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).parents[1] / "config" / "ml_jeanzay.yaml").read_text())
    assert all(isinstance(v, (int, float)) for v in cfg["deblend"]["eval"]["snr_bins"])
    # Every stage has its own clipping threshold, a number (the pilot's Q95).
    for st in ("rubin_vae", "k1", "k2", "A", "B", "c1", "c2", "c3"):
        v = cfg["deblend"][st]["train"]["global_clipnorm"]
        assert isinstance(v, float) and v > 0, st


def test_wandb_logger_is_off_without_dp2_wandb_and_logs_scalars_when_on(tmp_path, monkeypatch):
    # Off: nothing imported, nothing logged. On (with a stand-in wandb module): one run per run folder, its id kept
    # for the resumed jobs, scalars only, the step axis in updates.
    import sys
    import types
    from dp2_cutouts.deblend import tracking
    monkeypatch.delenv("DP2_WANDB", raising=False)
    assert tracking.WandbLogger(tmp_path, "r", "g", {}).run is None
    calls = []

    class Run:
        def log(self, d, step):
            calls.append((step, d))

        def finish(self):
            calls.append(("finish", None))

    # No wandb.util in the stand-in, as in wandb 0.31 (the first campaign jobs stopped on wandb.util.generate_id).
    fake = types.SimpleNamespace(init=lambda **kw: calls.append(("init", kw)) or Run())
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("DP2_WANDB", "1")
    monkeypatch.delenv("WANDB_MODE", raising=False)
    cb = tracking.WandbLogger(tmp_path, "dbl2_k1", "campaign", dict(stage="k1"), every=2)
    rid = (tmp_path / "wandb_id").read_text().strip()
    assert len(rid) == 8 and calls[0][1]["id"] == rid and calls[0][1]["resume"] == "allow"
    assert tracking.os.environ["WANDB_MODE"] == "offline"
    for b in range(4):
        cb.on_train_batch_end(b, dict(total_loss=float(b), note="text"))
    cb.on_epoch_end(0, dict(val_total_loss=1.5, grad_norm_q95=float("nan")))
    cb.on_train_end()
    logged = [c for c in calls if isinstance(c[0], int)]
    assert [s for s, _ in logged] == [2, 4, 4]
    assert logged[0][1] == {"train/total_loss": 1.0} and logged[2][1] == {"epoch/val_total_loss": 1.5, "epoch": 1}
    assert calls[-1][0] == "finish"
    again = tracking.WandbLogger(tmp_path, "dbl2_k1", "campaign", {})       # a resumed job: the same id
    assert calls[-1][0] == "init" and calls[-1][1]["id"] == rid and again.run is not None
    # A wandb whose init fails: tracking off, no exception (the training must go on).

    def boom(**kw):
        raise RuntimeError("boom")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=boom))
    other = tmp_path / "other"
    other.mkdir()
    assert tracking.WandbLogger(other, "n", "g", {}).run is None


def test_wandb_image_panels_show_observed_model_and_residual():
    from dp2_cutouts.deblend.tracking import panels
    rng = np.random.default_rng(0)
    x = dict(r_in=np.zeros((2, 9, 9, 6), np.float32), r_flux=rng.normal(size=(2, 9, 9, 6)).astype(np.float32),
             e_in=np.zeros((2, 11, 11, 2), np.float32), e_flux=rng.normal(size=(2, 11, 11, 1)).astype(np.float32))
    out = dict(mean_r=x["r_flux"] * 0.9, mean_e=x["e_flux"])
    got = panels(x, out)
    assert [t for t, _ in got] == ["Rubin i #0", "Rubin i #1", "VIS #0", "VIS #1"]
    assert got[0][1].shape == (9, 27) and got[0][1].dtype == np.uint8
    assert np.all(got[2][1][:, 22:] == 127)          # a perfect VIS model: grey residual
    assert panels(dict(x_in=x["r_in"]), dict(z_d2=np.zeros((2, 4)))) == []      # students: no image
    # K2 (2026-11-30): the Rubin triplet and the VIS stamp it was decoded from
    k2 = panels(x, dict(mean=x["r_flux"]), vis_input=True)
    assert [t for t, _ in k2] == ["Rubin i #0", "Rubin i #1", "VIS input #0", "VIS input #1"]
    assert k2[2][1].shape == (11, 11) and k2[2][1].dtype == np.uint8
    assert [t for t, _ in panels(x, dict(mean=x["r_flux"]))] == ["Rubin i #0", "Rubin i #1"]


def test_a_training_logs_scalars_and_images_to_wandb_when_asked(cfg, monkeypatch):
    # A real (two-step) C1 training with a stand-in wandb module, DP2_WANDB and DP2_WANDB_IMAGES on: scalars every
    # update, the epoch logs and the Rubin / VIS panels reach the run.
    import sys
    import types
    from dp2_cutouts.deblend import train
    logged = []

    class Run:
        def log(self, d, step):
            logged.append((step, d))

        def finish(self):
            pass

    fake = types.SimpleNamespace(init=lambda **kw: Run(), Image=lambda arr, caption=None: ("image", arr.shape, caption))
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("DP2_WANDB", "1")
    monkeypatch.setenv("DP2_WANDB_IMAGES", "1")
    monkeypatch.setenv("WANDB_MODE", "offline")
    rd = train.train(cfg, "c1", seed=11, max_steps=2)
    assert (rd / "DONE").exists() and len((rd / "wandb_id").read_text().strip()) == 8
    epoch = [d for _, d in logged if "epoch" in d]
    assert epoch and "epoch/val_total_loss" in epoch[-1] and "epoch/grad_norm_q95" in epoch[-1]
    assert {"images/Rubin i", "images/VIS"} <= set(epoch[-1])
    assert epoch[-1]["images/Rubin i"][0][0] == "image" and len(epoch[-1]["images/VIS"]) == 4


def test_wandb_is_closed_before_an_autotuning_restart(monkeypatch):
    # mlcli.close_wandb: finish then teardown (a wandb service left running across os.execve kept the run "in use";
    # checked with wandb 0.31.2 offline); without wandb imported, nothing happens; a failure does not stop it.
    import sys
    import types
    from dp2_cutouts.mlcli import close_wandb
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    close_wandb()
    calls = []

    def teardown():
        calls.append("teardown")
        raise RuntimeError("no service")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(finish=lambda: calls.append("finish"),
                                                                     teardown=teardown))
    close_wandb()
    assert calls == ["finish", "teardown"]


def test_the_restarted_process_does_not_inherit_wandbs_service_address(monkeypatch):
    # mlcli.without_wandb_service: the run closed and WANDB_SERVICE dropped from the copied environment (otherwise
    # the restarted process tried to reach the dead service; reproduced with wandb 0.31.2 offline).
    import sys
    from dp2_cutouts.mlcli import without_wandb_service
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    env = dict(PATH="p", WANDB_MODE="offline", WANDB_SERVICE="3-1-unix-/tmp/wandb-1/socket", XLA_FLAGS="x")
    assert without_wandb_service(env) == dict(PATH="p", WANDB_MODE="offline", XLA_FLAGS="x")


def test_images_of_the_finished_vaes_from_their_best_weights(cfg):
    # After the stage test (same module fixture): scripts/inspect/wandb_vae_images.py's panels for every VAE stage.
    from dp2_cutouts.deblend.tracking import finished_vae_panels
    want = dict(rubin_vae={"Rubin i"}, k1={"VIS"}, k2={"Rubin i", "VIS input"}, c1={"Rubin i", "VIS"})
    for stage, titles in want.items():
        got = finished_vae_panels(cfg, stage, n=2)
        assert {t.split(" #")[0] for t, _ in got} == titles, stage
        assert all(img.dtype == np.uint8 and (img.shape[1] == 3 * img.shape[0] or t.startswith("VIS input"))
                   for t, img in got), stage


def test_latent_refinement_diagnostic_runs_on_the_trained_rubin_vae(cfg):
    # scripts/inspect/latent_refine_test.py on the tiny Rubin VAE of the stage test: per-galaxy posteriors optimised
    # with frozen networks; the ELBO loss of the last step is not worse than the first, every number is finite.
    import importlib.util
    from pathlib import Path
    p = Path(__file__).parents[1] / "scripts" / "inspect" / "latent_refine_test.py"
    spec = importlib.util.spec_from_file_location("latent_refine_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.run(cfg, groups=((0, 40), (40, 1e9)), n=3, steps=5, eval_draws=2, max_seconds=600)
    assert res["n"] >= 2 and set(res["groups"]) <= {"0-40", ">=40"}
    assert res["steps"] == 5 and res["converged"] is False and 5 in res["curve"]
    # Stopping rule: not before min_steps; then a flat loss is converged, a falling one is not.
    assert not mod.converged([10.0] * 30, min_steps=50)
    assert mod.converged([10.0] * 60, min_steps=50)
    assert not mod.converged(list(np.linspace(100, 50, 60)), min_steps=50)
    assert res["loss_first_last"][1] <= res["loss_first_last"][0] * 1.05
    for g in res["groups"].values():
        for k in ("nll_before", "nll_after", "kl_before", "kl_after"):
            assert np.isfinite(g[k]), k


def test_encoder_finetuning_diagnostic_runs_on_the_trained_rubin_vae(cfg):
    # scripts/inspect/encoder_finetune_test.py on the tiny Rubin VAE of the stage test: only the encoder is trained
    # (the decoder frozen), the validation galaxies are those of latent_refine_test.py, every number is finite and
    # the gap fraction is reported.
    import importlib.util
    import sys
    from pathlib import Path
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("encoder_finetune_test", d / "encoder_finetune_test.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.run(cfg, groups=((0, 40), (40, 1e9)), n=3, train_snr=0.0, steps=4, batch=4, opt_steps=60,
                      eval_draws=2, max_seconds=900)
    finally:
        sys.path.remove(str(d))
    assert res["updates"] == 4 and 0 in res["val_elbo_median"] and 4 in res["selection_elbo_mean"]
    from dp2_cutouts.deblend import train
    assert res["clipnorm"] == train.settings(cfg, "rubin_vae")["train"].get("global_clipnorm")
    assert 0 <= res["best_update"] <= 4 and res["selection_galaxies"] > 0
    for g in res["groups"].values():
        for tag in ("encoder", "ft_last", "ft_best", "optimised"):
            assert np.isfinite(g[f"elbo_{tag}"]), tag
        assert "gap_recovered_ft_best" in g


def test_encoder_probes_extract_and_probe_on_the_trained_rubin_vae(cfg, tmp_path):
    # scripts/inspect/encoder_probes.py on the tiny Rubin VAE: the layer-by-layer forward matches the encoder (checked
    # inside extract), activations of every layer and the ELBO gradients written, probes of every layer and both PCA
    # sizes give R^2 on val, and the plot is drawn.
    import importlib.util
    import sys
    from pathlib import Path
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("encoder_probes", d / "encoder_probes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.extract(cfg, tmp_path, run="t_rubin_vae", n_train=16, n_val=8, min_snr=0.0, draws=2, chunk=5)
        z = dict(np.load(tmp_path / "features_val.npz"))
        assert z["g_mu"].shape == (8, 4) and z["g_lv"].shape == (8, 4) and np.all(np.isfinite(z["g_mu"]))
        assert z["act_down1"].shape[1] == 32 * ((N_R + 1) // 2) ** 2 and z["act_embed"].shape[1] == 256
        res = mod.probe(cfg, tmp_path, ks=(8, 4), mlp_kw=dict(epochs=3, batch=8))
    finally:
        sys.path.remove(str(d))
    assert set(res["summary"]) == {f"{la}|k{k}" for la in mod.LAYERS for k in (8, 4)}
    for row in res["summary"].values():
        for p in ("linear", "mlp"):
            assert np.isfinite(row[p]["grad_mu_dir"]) and np.isfinite(row[p]["log_flux_i"])
    assert (tmp_path / "probes_r2.png").stat().st_size > 0 and (tmp_path / "probes.json").exists()
    mod.print_table(res)


def test_flat8_rubin_vae_trains_reloads_and_compares_with_the_original(cfg):
    # deblend.rubin_vae.encoder: flat8 (2026-11-29): three levels, a dilated 3x3 convolution, flatten, PSF, the head;
    # trained from scratch, reloaded from its run.json, compared with the conv Rubin VAE by
    # scripts/inspect/compare_rubin_vaes.py (same galaxies, same draws), and its cost against the conv encoder's.
    import importlib.util
    import math
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(raw["deblend"].get("rubin_vae") or {}, encoder="flat8")
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_flat8"
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(cfg2, "rubin_vae", max_steps=2)
    assert (rd / "DONE").exists() and train.encoder_of(rd) == "flat8"
    assert train.encoder_of(train.run_dir(cfg, "rubin_vae")) == "conv"
    d = int(cfg["deblend"]["latent_dim"])
    enc = train.load_rubin_encoder(cfg2, rd, d)
    side = math.ceil(math.ceil(math.ceil(N_R / 2) / 2) / 2)
    assert enc.arch == "flat8" and enc.head.dense.kernel.shape[0] == side * side * 128 + 18
    mod_dir = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(mod_dir))
    try:
        spec = importlib.util.spec_from_file_location("compare_rubin_vaes", mod_dir / "compare_rubin_vaes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cost = mod.cost_both(cfg2)
        assert cost["flat8"]["head_input"] == side * side * 128 + 18
        assert set(cost["conv"]["macs"]) >= {"level4", "1x1 conv", "dense embedding", "head"}
        assert "dilated conv" in cost["flat8"]["macs"] and "level4" not in cost["flat8"]["macs"]
        res = mod.run(cfg2, ref="t_rubin_vae", n_per_bin=3, draws=2, chunk=4, speed_batch=4, speed_reps=2)
        mod.print_table(res)
    finally:
        sys.path.remove(str(mod_dir))
    assert res["new"] == "t_rubin_vae_flat8" and res["n"] > 0
    for tag in ("original", "new"):
        assert np.isfinite(res["overall"][tag]["elbo_median"]) and res["speed"][tag]["encoder_gal_per_s"] > 0
        assert res["cost"][tag]["params"]["total"] == cost["conv" if tag == "original" else "flat8"]["params"]["total"]


def test_d4_equivariance_diagnostic_of_two_rubin_vaes(cfg, tmp_path):
    # scripts/inspect/d4_equivariance.py (2026-11-29) on the tiny conv Rubin VAE and a flat8 one: the inverse of each
    # D4 element undoes it, the PSF conditioning follows aug_ellipticity and a drawn PSF re-measured after g does too
    # (and the identity rule would not), REGAUSS on the observations is equivariant, the eight realigned
    # reconstructions, their shapes, m / c per g and of the D4 average are written, with the figure.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(raw["deblend"].get("rubin_vae") or {}, encoder="flat8")
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_flat8"
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    for c in (cfg, cfg2):                           # trained by the earlier tests when the whole file runs
        if not (train.run_dir(c, "rubin_vae") / "DONE").exists():
            train.train(c, "rubin_vae", max_steps=2)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("d4_equivariance", d / "d4_equivariance.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        a = np.random.default_rng(0).normal(size=(2, 7, 7, 3))
        for k, f in mod.d4():
            assert np.array_equal(mod.inv(mod.fwd(a, k, f), k, f), a)
        res = mod.run(cfg2, ref="t_rubin_vae", new="t_rubin_vae_flat8", n=6, min_snr=0.0, out=tmp_path)
        mod.print_tables(res)
    finally:
        sys.path.remove(str(d))
    assert len(res["group"]) == 8 and res["n"] > 0
    for g, r in res["psf_check"].items():
        assert r["code_max_abs"] < 1e-5 and r["drawn_max_abs_rule"] < 1e-3
        assert r["drawn_max_abs_rule"] <= r["drawn_max_abs_if_not_transformed"] + 1e-6
    assert res["regauss_obs"]["r0"]["psf_turned"]["max_abs_e1"] == 0.0
    for tag in ("original", "new"):
        m = res["models"][tag]
        assert set(m["per_g"]) == set(res["group"]) and m["per_g"]["r0"]["gap_noise_units_median"] == 0.0
        assert np.isfinite(m["avg_image"]["chi2_median"])
    assert (tmp_path / "d4_equivariance.png").stat().st_size > 0 and (tmp_path / "d4_equivariance.json").exists()


def test_psf_leakage_fit_recovers_known_coefficients_and_runs_on_two_rubin_vaes(cfg, tmp_path):
    # scripts/inspect/psf_leakage.py (2026-11-29): the joint fit e_rec - e_obs = c + m e_obs + alpha e_PSF recovers
    # known coefficients (HC3 intervals cover them), and the whole diagnostic runs on the tiny conv and flat8 Rubin
    # VAEs, writes the per-galaxy measurements, then reuses them without recomputing.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(raw["deblend"].get("rubin_vae") or {}, encoder="flat8")
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_flat8"
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    for c in (cfg, cfg2):
        if not (train.run_dir(c, "rubin_vae") / "DONE").exists():
            train.train(c, "rubin_vae", max_steps=2)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("psf_leakage", d / "psf_leakage.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rng = np.random.default_rng(1)
        eo, ep = rng.normal(0, 0.3, 4000), rng.normal(0.01, 0.03, 4000)
        y = -0.03 - 0.3 * eo + 0.5 * ep + rng.normal(0, 0.02, 4000)
        b, se, _ = mod.ols(mod.design(eo, ep), y)
        assert np.all(np.abs(b - [-0.03, -0.3, 0.5]) < 4 * se)
        res = mod.run(cfg2, ref="t_rubin_vae", new="t_rubin_vae_flat8", n=12, min_snr=0.0, boot=50, out=tmp_path)
        mod.print_table(res)
        res2 = mod.run(cfg2, ref="t_rubin_vae", new="t_rubin_vae_flat8", n=12, min_snr=0.0, boot=50, out=tmp_path)
    finally:
        sys.path.remove(str(d))
    assert 0 < res["n"] <= 12 and set(res["components"]) == {"e1", "e2"}
    for q in ("e1", "e2"):
        c = res["components"][q]
        for t in ("original", "new"):
            assert {"c", "m", "alpha", "c_no_psf"} <= set(c["models"][t])
        assert c["models"]["new"]["alpha"]["value"] == res2["components"][q]["models"]["new"]["alpha"]["value"]
    for f in ("psf_leakage.npz", "psf_leakage.json", "psf_leakage.png"):
        assert (tmp_path / f).stat().st_size > 0


def test_true_psf_regauss_export_fetch_helpers_and_compare_with_gaussian_models(cfg, tmp_path):
    # scripts/inspect/true_psf_regauss.py and scripts/rsp/fetch_psf_models.py (2026-11-29): export writes the
    # reconstructions and targets.csv; the platform helpers evaluate a PSF of the cell interface (kernel, stellar image
    # and its origin); compare, given "true" PSF models that ARE the catalogue Gaussians, finds the same shapes as the
    # Gaussian path (differences 0), slopes +1 against the catalogue and the stellar images where the objects are.
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import train
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(raw["deblend"].get("rubin_vae") or {}, encoder="flat8")
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_flat8"
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    for c in (cfg, cfg2):
        if not (train.run_dir(c, "rubin_vae") / "DONE").exists():
            train.train(c, "rubin_vae", max_steps=2)
    mp = cfg.dataset_dir("d1") / "meta.parquet"
    m = pd.read_parquet(mp)
    if "x_tract" not in m:
        m["x_tract"] = 1000.0 + 3.3 * np.arange(len(m))
        m["y_tract"] = 2000.0 + 1.7 * np.arange(len(m))
        m.to_parquet(mp)
    d = Path(__file__).parents[1] / "scripts"
    sys.path.insert(0, str(d / "inspect"))
    try:
        mods = {}
        for name, f in (("true_psf_regauss", d / "inspect" / "true_psf_regauss.py"),
                        ("fetch_psf_models", d / "rsp" / "fetch_psf_models.py")):
            spec = importlib.util.spec_from_file_location(name, f)
            mods[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mods[name])
        tp, fp = mods["true_psf_regauss"], mods["fetch_psf_models"]
        tp.export(cfg2, ref="t_rubin_vae", new="t_rubin_vae_flat8", n=12, min_snr=0.0, out=tmp_path)
        t = pd.read_csv(tmp_path / "targets.csv")
        inp = dict(np.load(tmp_path / "inputs.npz"))
        assert len(t) == len(inp["object_id"]) > 0 and {"tract", "patch", "x_tract", "stamp_x0"} <= set(t.columns)

        class Interval:
            def __init__(self, start):
                self.start = start

        class Box:
            def __init__(self, x0, y0):
                self.x, self.y = Interval(x0), Interval(y0)

        class Img:
            def __init__(self, a):
                self.array = a

        class CellPsf:   # the cell interface, Gaussian of the catalogue moments of galaxy i
            def __init__(self, i):
                self.i = i

            def compute_kernel_image(self, x, y):
                return Img(gaussian_psf_image(inp["sig_px"][self.i], inp["psf_e1"][self.i], inp["psf_e2"][self.i]))

            def compute_stellar_bbox(self, x, y):
                return Box(int(np.floor(x + 0.5)) - 12, int(np.floor(y + 0.5)) - 12)

            def compute_stellar_image(self, x, y):
                import galsim
                i = self.i
                g = galsim.Gaussian(sigma=max(float(inp["sig_px"][i]), 0.3)).shear(e1=float(inp["psf_e1"][i]),
                                                                                    e2=float(inp["psf_e2"][i]))
                dx, dy = x - np.floor(x + 0.5), y - np.floor(y + 0.5)
                return Img(g.drawImage(nx=25, ny=25, scale=1.0, offset=(dx, dy)).array)

        K, S, X0, Y0 = [], [], [], []
        for i, r in enumerate(t.itertuples()):
            k, s, x0, y0, api = fp.evaluate(CellPsf(i), r.x_tract, r.y_tract)
            K.append(fp.pad_to(k, 35))
            S.append(s)
            X0.append(x0)
            Y0.append(y0)
        assert api.startswith("cell")
        np.savez_compressed(tmp_path / "psf_models_i.npz", object_id=inp["object_id"], x_tract=inp["x_tract"],
                            y_tract=inp["y_tract"], kernel=np.stack(K), kernel_shape=np.array([[25, 25]] * len(K)),
                            stellar=np.stack(S), stellar_shape=np.array([s.shape for s in S]),
                            stellar_x0=np.array(X0, float), stellar_y0=np.array(Y0, float), ok=np.ones(len(K), bool),
                            error=np.array([""] * len(K)), ref_id=np.array(["x"] * len(K)),
                            meta=json.dumps(dict(api=api, test=True)))
        res = tp.compare(cfg2, out=tmp_path, boot=50)
        tp.print_tables(res)
    finally:
        sys.path.remove(str(d / "inspect"))
    pc = res["psf_checks"]
    assert abs(pc["stellar_position_offset_px"]["max_abs"]) < 0.05
    assert abs(pc["e1_true_vs_catalogue"]["slope"] - 1) < 0.1 and abs(pc["e2_true_vs_catalogue"]["slope"] - 1) < 0.1
    for k, v in res["diffs"].items():
        if k.endswith("true-gauss"):
            assert abs(v["m"]["value"]) < 1e-6 and abs(v["c"]["value"]) < 1e-6
    assert (tmp_path / "true_psf_regauss.png").stat().st_size > 0


def test_flat8_limits_latent_probes_and_moments_on_the_tiny_vaes(cfg, tmp_path):
    # scripts/inspect/flat8_limits.py (2026-11-29): on the tiny conv and flat8 Rubin VAEs, with "full" PSF models
    # that are the catalogue Gaussians: the latent optimisation of both models (a few steps), the probes of flat8 from
    # the original's extraction (and z of both), the moments / response-matrix analysis; outputs written.
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import train
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(raw["deblend"].get("rubin_vae") or {}, encoder="flat8")
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_flat8"
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    for c in (cfg, cfg2):
        if not (train.run_dir(c, "rubin_vae") / "DONE").exists():
            train.train(c, "rubin_vae", max_steps=2)
    mp = cfg.dataset_dir("d1") / "meta.parquet"
    m = pd.read_parquet(mp)
    if "x_tract" not in m:
        m["x_tract"] = 1000.0 + 3.3 * np.arange(len(m))
        m["y_tract"] = 2000.0 + 1.7 * np.arange(len(m))
        m.to_parquet(mp)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        mods = {}
        for name in ("true_psf_regauss", "encoder_probes", "flat8_limits"):
            spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        tp, ep, fl = mods["true_psf_regauss"], mods["encoder_probes"], mods["flat8_limits"]
        psf_dir, pr_dir, out = tmp_path / "true_psf", tmp_path / "probes", tmp_path / "limits"
        tp.export(cfg2, ref="t_rubin_vae", new="t_rubin_vae_flat8", n=12, min_snr=0.0, out=psf_dir)
        inp = dict(np.load(psf_dir / "inputs.npz"))
        K = np.stack([gaussian_psf_image(s, a, b, n=35) for s, a, b in zip(inp["sig_px"], inp["psf_e1"],
                                                                            inp["psf_e2"])])
        n = len(K)
        np.savez_compressed(psf_dir / "psf_models_i.npz", object_id=inp["object_id"], x_tract=inp["x_tract"],
                            y_tract=inp["y_tract"], kernel=K, kernel_shape=np.array([[35, 35]] * n), stellar=K,
                            stellar_shape=np.array([[35, 35]] * n), stellar_x0=np.full(n, np.nan),
                            stellar_y0=np.full(n, np.nan), ok=np.ones(n, bool), error=np.array([""] * n),
                            ref_id=np.array(["x"] * n), meta=json.dumps(dict(test=True)))
        tp.compare(cfg2, out=psf_dir, boot=20)
        fl.latent(cfg2, ref="t_rubin_vae", new="t_rubin_vae_flat8", psf_dir=psf_dir, out=out, steps=3,
                  eval_draws=3, min_steps=2)
        lat, mom = fl.analyse(cfg2, psf_dir=psf_dir, out=out, boot=20)
        ares = fl.approx_ivar(cfg2, out=out, psf_dir=psf_dir, boot=20)
        assert ares['steps'] >= 1 and set(ares['groups']) >= {'all'}
        assert (out / 'approx_ivar.json').exists() and (out / 'approx_ivar.png').stat().st_size > 0
        w = np.ones((2, 31, 31, 2), np.float32)
        w[0, :3] = 0
        f = np.random.default_rng(0).normal(0, 2.0, w.shape).astype(np.float32)
        wa, sig = fl.sky_ivar(f, w)
        assert np.all(wa[0, :3] == 0) and np.allclose(sig, 2.0, rtol=0.25)
        ep.extract(cfg, pr_dir, run="t_rubin_vae", n_train=16, n_val=8, min_snr=0.0, draws=2, chunk=5)
        ep.probe(cfg, pr_dir, ks=(8, 4), mlp_kw=dict(epochs=2, batch=8))
        pres = fl.probes(cfg2, probes_dir=pr_dir, ref="t_rubin_vae", new="t_rubin_vae_flat8", out=out, ks=(8, 4),
                         mlp_kw=dict(epochs=2, batch=8))
        # The non-linear head (2026-11-29): exact warm start from flat8, frozen decoder, the starting point kept as
        # the best checkpoint unless beaten; then head_eval against the latents optimised above.
        dl = int(cfg["deblend"]["latent_dim"])
        raw3 = json.loads(json.dumps(cfg2.raw))
        raw3["deblend"]["rubin_vae"] = dict(raw3["deblend"]["rubin_vae"], head_hidden=4 * dl,
                                            init_from="t_rubin_vae_flat8", freeze_decoders=True,
                                            keep_start_if_best=True, kl_warmup_frac=0.0)
        raw3["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_mlphead"
        cfg3 = MLConfig(raw=raw3, path=cfg.path)
        rd3 = train.train(cfg3, "rubin_vae", max_steps=2)
        rj = json.loads((rd3 / "run.json").read_text())["settings"]
        assert rj["warm_start_check"]["max_abs_mu"] < 1e-5 and rj["warm_start_check"]["max_abs_log_var"] < 1e-5
        assert rj["warm_start_check"]["max_abs_recon_rel"] < 1e-5
        assert (rd3 / "start_val.json").exists() and json.loads((rd3 / "best.json").read_text())["epoch"] in (0, 1, 2)
        assert train.head_hidden_of(rd3) == 4 * dl and train.head_hidden_of(train.run_dir(cfg2, "rubin_vae")) == 0
        hres = fl.head_eval(cfg3, "t_rubin_vae_mlphead", psf_dir=psf_dir, out=out, boot=20, speed_reps=2)
    finally:
        sys.path.remove(str(d))
        for name in ("true_psf_regauss", "encoder_probes", "flat8_limits"):
            sys.modules.pop(name, None)
    L = np.load(out / "latent_opt.npz")
    assert L["original_before_samples"].shape[1] == 3 and L["new_after_dmu"].shape == inp["img_obs"].shape
    assert set(lat["groups"]) >= {"all"} and np.isfinite(lat["groups"]["all"]["new/gap_median"]["value"])
    assert set(mom["overall"]["new"]["raw"]) >= {"m11", "m22", "m12", "m21", "c1", "c2", "m11-m22"}
    assert len(mom["bins"]["R2"]) == 3 and np.isfinite(mom["overall"]["original"]["size_bias_T"]["value"])
    assert {"z|k8", "dilated|k8", "down3|k8", "mu|k8"} <= set(pres["r2"]["new"]) and "z|k8" in pres["r2"]["original"]
    assert hres["decoder_max_abs_diff"] == 0 and np.isfinite(hres["groups"]["all"]["gain_new_median"]["value"])
    assert (out / "head_eval.png").stat().st_size > 0 and (out / "head_eval.json").exists()
    for f in ("latent_gap.png", "moments_bias.png", "probes_flat8.png", "flat8_limits.json", "probes_flat8.json",
              "flat8_limits_measurements.npz"):
        assert (out / f).stat().st_size > 0


def test_mlp_head_initialised_from_a_linear_head_is_the_same_function():
    # layers.MLPDiagGaussianHead.init_from_linear: [W, -W], PReLU at 0, [I; -I] -> W h + b exactly (2026-11-29).
    from dp2_cutouts.deblend.layers import DiagGaussianHead, MLPDiagGaussianHead
    rng = np.random.default_rng(0)
    h = rng.normal(size=(64, 50)).astype(np.float32)
    lin, mlp = DiagGaussianHead(4), MLPDiagGaussianHead(4, 16)
    lin(h)
    mlp(h)
    lin.dense.set_weights([rng.normal(size=(50, 8)).astype(np.float32) * 3, rng.normal(size=8).astype(np.float32)])
    mlp.init_from_linear(*lin.dense.get_weights())
    (a, b), (c, d) = lin(h), mlp(h)
    assert np.max(np.abs(np.asarray(a) - np.asarray(c))) < 1e-5 and np.max(np.abs(np.asarray(b) - np.asarray(d))) < 1e-5
    assert all(np.all(np.asarray(w) == 0) for w in mlp.act.get_weights())
    with pytest.raises(ValueError):
        MLPDiagGaussianHead(4, 12).init_from_linear(*lin.dense.get_weights())


def test_dbl3_flat8_backbones_train_every_stage_and_reload(cfg):
    # dbl3 (2026-11-29): flat backbones for K1 (Euclid flat15: 3 levels + dilated, Dense 128 before the head), A, B (Rubin flat8,
    # Dense 128), C1 (both branches, Dense 128); C2 and C3 inherit C1's / C2's architecture (recorded in their
    # run.json). Every stage trains with its frozen parts, reloads, and the Rubin-only samplers run.
    from dp2_cutouts.deblend import infer, train
    from dp2_cutouts.deblend.data import D2Batches, load_norm_stats
    from dp2_cutouts.deblend.layers import FlatEmbedder
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    dm = raw["deblend"]
    dm["k1"] = dict(dm.get("k1") or {}, encoder="flat8", embed_proj=128)
    for st in ("A", "B", "c1"):
        dm[st] = dict(dm.get(st) or {}, encoder="flat8")
    dm["runs"] = dict(dm["runs"], **{k: f"t3_{k}" for k in ("k1", "k2", "A", "B", "c1", "c2", "c3")})
    c3 = MLConfig(raw=raw, path=cfg.path)
    d = int(c3["deblend"]["latent_dim"])
    for stage in ("k1", "k2", "A", "B", "c1", "c2", "c3"):
        rd = train.train(c3, stage, max_steps=2)
        assert (rd / "DONE").exists(), stage
        if train.DEPENDS[stage]:
            assert json.loads((rd / "frozen_check.json").read_text())["unchanged"], stage
    # architectures, read back from run.json
    k1 = train.load_k1_encoder(c3, train.run_dir(c3, "k1"), d)
    e_side = -(-(-(-(-(-N_E // 2)) // 2)) // 2)                    # 3 stride-2 levels (ceil)
    assert isinstance(k1.embed, FlatEmbedder) and len(k1.embed.blocks) == 3 and k1.embed.dil is not None
    assert k1.embed.dense.kernel.shape[0] == e_side * e_side * 128
    assert k1.embed.dense.units == 128 and k1.head.dense.kernel.shape[0] == 128
    for st in ("c2", "c3"):
        assert train.encoder_of(train.run_dir(c3, st)) == "flat8", st
    s_c1 = json.loads((train.run_dir(c3, "c1") / "run.json").read_text())["settings"]
    je = train.load_joint_encoder(c3, train.run_dir(c3, "c1"), d, s_c1)
    assert len(je.r_embed.blocks) == 3 and je.r_embed.dil is not None and len(je.e_embed.blocks) == 3
    assert je.e_embed.dil is not None and je.e_embed.dense.kernel.shape[0] == e_side * e_side * 128
    s_c2 = json.loads((train.run_dir(c3, "c2") / "run.json").read_text())["settings"]
    br = train.load_c2_branches(c3, train.run_dir(c3, "c2"), d, s_c2)
    assert isinstance(br.r_embed, FlatEmbedder) and br.r_embed.dense.units == 128
    # Rubin-only samplers
    sr = load_norm_stats(c3)["rubin"]["scale"]
    x, _ = D2Batches(c3, "val", 4, False, fields=("blend",))[0]
    s = {st: train.settings(c3, st) for st in ("A", "B", "c3")}
    dec_k2 = train.load_decoder(train.run_dir(c3, "k2") / "decoder_best.weights.h5", N_R, B_R, d, c3)
    dec_c1 = train.load_decoder(train.run_dir(c3, "c1") / "dec_r_best.weights.h5", N_R, B_R, d, c3)
    sts = {st: train.load_student(c3, st, train.run_dir(c3, st), d,
                                  json.loads((train.run_dir(c3, st) / "run.json").read_text())["settings"])
           for st in ("A", "B", "c3")}
    assert isinstance(sts["A"].embed, FlatEmbedder) and isinstance(sts["B"].context, FlatEmbedder)
    assert isinstance(sts["c3"].context, FlatEmbedder)
    samplers = dict(A=infer.RunASampler(sts["A"], dec_k2, sr), B=infer.CFMSampler(sts["B"], dec_k2, sr, 4, "euler"),
                    C=infer.CFMSampler(sts["c3"], dec_c1, sr, 4, "heun"))
    for name, smp in samplers.items():
        z, img = smp(x["x_in"], 3, cond=x["x_psf"])
        assert z.shape == (4, 3, d) and np.all(np.isfinite(img)), name
    # C2 refuses an architecture different from C1's
    with pytest.raises(RuntimeError):
        train.inherit_encoder("c2", dict(encoder="conv"), s_c1, "c1")


def test_encoder_only_update_moves_the_encoder_and_its_moments_only(cfg):
    # models.ImageVAE._encoder_only_update (2026-11-29, after He et al. 2019): Adam on the encoder alone, the same
    # ELBO; the decoder, its Adam moments, the update counter, the KL warm-up counter and the joint updates'
    # gradient statistics are left as they were; the extra-update counter moves.
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.models import ImageVAE
    from dp2_cutouts.deblend.optim import DeblendAdam
    n_r, b_r, _ = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    sr = data.load_norm_stats(cfg)["rubin"]["scale"]
    scale = [1.0] * b_r
    m = ImageVAE("rubin", n_r, b_r, sr, d, 1.0, 0, 0, "flat8", head_hidden=4 * d, ivar_scale=scale,
                 encoder_extra_every=4)
    x, _ = data.D1Batches(cfg, "train", 4, False, fields=("rubin",))[0]
    m({k: v[:2] for k, v in x.items()})
    opt = DeblendAdam(1e-3, global_clipnorm=10.0)
    m.compile(optimizer=opt)
    opt.build(m.trainable_variables)
    tv = [jnp.asarray(v.value) for v in m.trainable_variables]
    ntv = [jnp.asarray(v.value) for v in m.non_trainable_variables]
    ov = [jnp.asarray(v.value) for v in opt.variables]
    mv = [jnp.asarray(v.value) for v in m.metrics_variables]
    tv2, ov2 = m._encoder_only_update(tv, ntv, ov, mv, {k: jnp.asarray(v) for k, v in x.items()})
    enc_ids = {id(v) for v in m.encoder.trainable_variables}
    moved = [bool(np.any(np.asarray(a) != np.asarray(b))) for a, b in zip(tv, tv2)]
    for v, mv_ in zip(opt._trainable_variables, moved):
        assert mv_ == (id(v) in enc_ids) or (id(v) in enc_ids and not mv_), v.path   # decoder never moves
    assert any(mv_ for v, mv_ in zip(opt._trainable_variables, moved) if id(v) in enc_ids)
    pos = {id(v): i for i, v in enumerate(opt.variables)}
    same = lambda var: np.array_equal(np.asarray(ov[pos[id(var)]]), np.asarray(ov2[pos[id(var)]]))  # noqa: E731
    assert same(opt.iterations) and same(opt.gn_count) and same(opt.gn_hist_all)
    for i, v in enumerate(opt._trainable_variables):
        if id(v) not in enc_ids:
            assert same(opt._momentums[i]) and same(opt._velocities[i]), v.path
    assert float(ov2[pos[id(opt.extra_count)]]) == float(ov[pos[id(opt.extra_count)]]) + 1
    # KL warm-up counter (non-trainable) untouched: the method returns no non-trainable state


def test_rubin_vae_with_ivar_input_and_extra_encoder_updates_trains_and_reloads(cfg):
    # deblend.rubin_vae.ivar_input + encoder_extra_every (2026-11-29): the scales come from D1 train (written once),
    # are recorded in run.json, the encoder takes 12 channels (6 normalised fluxes + 6 log1p(ivar / scale)); a
    # training of 4 updates makes one extra encoder update (logged), the reloaded encoder needs w and gives the
    # same posteriors as the evaluation path (Campaign.post with w).
    from dp2_cutouts.deblend import data, evaluate, train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.1, encoder="flat8", head_hidden=4 * int(
        cfg["deblend"]["latent_dim"]), ivar_input=True, encoder_extra_every=4)
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_ivar_lag"
    c2 = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(c2, "rubin_vae", max_steps=4)
    assert (rd / "DONE").exists()
    st = json.loads((data.deblend_dir(c2) / "ivar_stats.json").read_text())
    assert len(st["scale"]) == B_R and all(v > 0 for v in st["scale"])
    assert train.ivar_scale_of(rd) == st["scale"]
    hist = (rd / "history.csv").read_text().splitlines()
    head, last = hist[0].split(","), hist[-1].split(",")
    assert "extra_updates" in head and float(last[head.index("extra_updates")]) == 1.0
    assert "extra_clipped_frac" in head
    d = int(c2["deblend"]["latent_dim"])
    enc = train.load_rubin_encoder(c2, rd, d)
    assert enc.embed.blocks[0].c1.kernel.shape[2] == 2 * B_R
    x, _ = data.D1Batches(c2, "val", 3, False, fields=("rubin",))[0]
    with pytest.raises(ValueError):
        enc(x["r_in"], cond=x["r_psf"])
    mu, _ = enc(x["r_in"], cond=x["r_psf"], w=x["r_w"])
    camp = evaluate.Campaign.__new__(evaluate.Campaign)
    assert np.allclose(camp.post(enc, x["r_in"], cond=x["r_psf"], w=x["r_w"])[0], np.asarray(mu))


def test_ivar_channels_warm_start_from_a_flat8_mlp_run_with_the_same_function(cfg):
    # 2026-11-29: from a flat8 + MLP run (no inverse-variance input) to the same encoder with the six ivar channels:
    # every weight copied, the new input channels of the first convolution at zero -> the same posteriors and
    # reconstructions at the start (warm_start_check), the decoder trained (not frozen), extra encoder updates.
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    dl = int(cfg["deblend"]["latent_dim"])
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.1, encoder="flat8", head_hidden=4 * dl)
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_mlp_src"
    src_cfg = MLConfig(raw=raw, path=cfg.path)
    src = train.run_dir(src_cfg, "rubin_vae")
    if not (src / "DONE").exists():
        train.train(src_cfg, "rubin_vae", max_steps=2)
    raw2 = json.loads(json.dumps(raw))
    raw2["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.0, encoder="flat8", head_hidden=4 * dl,
                                        ivar_input=True, encoder_extra_every=4, init_from="t_rubin_vae_mlp_src",
                                        freeze_decoders=False, keep_start_if_best=True)
    raw2["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_mlp_ivar_lag"
    c2 = MLConfig(raw=raw2, path=cfg.path)
    rd = train.train(c2, "rubin_vae", max_steps=4)
    s = json.loads((rd / "run.json").read_text())["settings"]
    chk = s["warm_start_check"]
    assert chk["max_abs_mu"] < 1e-5 and chk["max_abs_log_var"] < 1e-5 and chk["max_abs_recon_rel"] < 1e-5
    assert json.loads((rd / "best.json").read_text())["epoch"] in (0, 1)
    assert not (rd / "frozen_check.json").exists() or json.loads((rd / "frozen_check.json").read_text())
    head = (rd / "history.csv").read_text().splitlines()[0].split(",")
    assert "extra_updates" in head
    with pytest.raises(ValueError):
        train.expand_input_channels([np.zeros((3, 3, 6, 4))], [np.zeros((3, 3, 12, 5))])


def test_encoder_access_extract_and_probe_on_the_tiny_vaes(cfg, tmp_path):
    # scripts/inspect/encoder_access.py (2026-11-29) on a tiny flat8 + MLP Rubin VAE: the layer-by-layer forward
    # reproduces the encoder, the Gram matrices and projections of every layer, the train latent optimisation,
    # dual ridge probes with unpenalised covariates (checked against an explicit primal fit), the corrections
    # decoded on the evaluation galaxies with the stored ELBO of the encoder and of the optimum reproduced.
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    from dp2_cutouts.mlconfig import MLConfig
    dl = int(cfg["deblend"]["latent_dim"])
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.1, encoder="flat8", head_hidden=4 * dl)
    raw["deblend"]["runs"]["rubin_vae"] = "t_ea_mlp"
    c2 = MLConfig(raw=raw, path=cfg.path)
    if not (train.run_dir(c2, "rubin_vae") / "DONE").exists():
        train.train(c2, "rubin_vae", max_steps=2)
    if not (train.run_dir(cfg, "rubin_vae") / "DONE").exists():
        train.train(cfg, "rubin_vae", max_steps=2)
    mp = cfg.dataset_dir("d1") / "meta.parquet"
    m = pd.read_parquet(mp)
    if "x_tract" not in m:
        m["x_tract"] = 1000.0 + 3.3 * np.arange(len(m))
        m["y_tract"] = 2000.0 + 1.7 * np.arange(len(m))
        m.to_parquet(mp)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        mods = {}
        for name in ("true_psf_regauss", "encoder_probes", "flat8_limits", "encoder_access"):
            spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        tp, ep, fl, ea = (mods[k] for k in ("true_psf_regauss", "encoder_probes", "flat8_limits", "encoder_access"))
        # dual ridge with unpenalised covariates = the primal solution
        rng = np.random.default_rng(0)
        X, Cv = rng.normal(size=(40, 7)), rng.normal(size=(40, 2))
        Y = X @ rng.normal(size=(7, 2)) + Cv @ rng.normal(size=(2, 2)) + 0.1 * rng.normal(size=(40, 2))
        C = ea.with_intercept(Cv)
        Xt, Ct = rng.normal(size=(5, 7)), ea.with_intercept(rng.normal(size=(5, 2)))
        lam = 0.3
        pd_ = ea.ridge_fit_predict(X @ X.T, C, Y, Xt @ X.T, Ct, np.full(2, lam / (np.trace(
            (np.eye(40) - C @ np.linalg.pinv(C.T @ C) @ C.T) @ X @ X.T @ (np.eye(40) - C @ np.linalg.pinv(C.T @ C) @ C.T))
            / 40)))
        A = np.concatenate([X, C], 1)
        pen = np.diag([lam] * 7 + [0.0] * 3)
        coef = np.linalg.solve(A.T @ A + pen, A.T @ Y)
        assert np.allclose(pd_, np.concatenate([Xt, Ct], 1) @ coef, atol=1e-6)
        psf_dir = data.deblend_dir(c2) / "diagnostics" / "true_psf"
        pr_dir = tmp_path / "probes"
        tp.export(c2, ref="t_ea_mlp", new="t_rubin_vae", n=12, min_snr=0.0, out=psf_dir)
        inp = dict(np.load(psf_dir / "inputs.npz"))
        K = np.stack([gaussian_psf_image(s, a, b, n=35) for s, a, b in zip(inp["sig_px"], inp["psf_e1"],
                                                                            inp["psf_e2"])])
        n = len(K)
        np.savez_compressed(psf_dir / "psf_models_i.npz", object_id=inp["object_id"], x_tract=inp["x_tract"],
                            y_tract=inp["y_tract"], kernel=K, kernel_shape=np.array([[35, 35]] * n), stellar=K,
                            stellar_shape=np.array([[35, 35]] * n), stellar_x0=np.full(n, np.nan),
                            stellar_y0=np.full(n, np.nan), ok=np.ones(n, bool), error=np.array([""] * n),
                            ref_id=np.array(["x"] * n), meta=json.dumps(dict(test=True)))
        fl.latent(c2, ref="t_ea_mlp", new="t_rubin_vae", psf_dir=psf_dir,
                  out=data.deblend_dir(c2) / "diagnostics" / "flat8_limits_ivar", steps=3, eval_draws=3, min_steps=2)
        ep.extract(cfg, pr_dir, run="t_rubin_vae", n_train=16, n_val=8, min_snr=0.0, draws=2, chunk=5)
        out = tmp_path / "access"
        ea.extract(c2, probes_dir=pr_dir, run="t_ea_mlp", n_per_group=6, groups=((0.0, 40.0), (40.0, 1e9)),
                   out=out)
        res = ea.probe(c2, out=out, boot=20, mlp_kw=dict(epochs=2, batch=8))
        scan = ea.alpha_scan(c2, out=out, boot=20)
        geo = ea.geometry(c2, out=out, n_per_group=3)
        sub = ea.subspace(c2, out=out, k=2)
        spl = ea.stiff_split(c2, out=out, k=2, boot=20)
        amp = ea.amp_refit(c2, out=out, k=2, boot=20)
    finally:
        sys.path.remove(str(d))
        for name in ("true_psf_regauss", "encoder_probes", "flat8_limits", "encoder_access"):
            sys.modules.pop(name, None)
    assert set(res["A"]) == set(ea.LAYERS) and res["dims"]["mu_logvar"] == 2 * dl
    chk = res["B"]["check_stored_elbo"]
    tol = 1e-6 * abs(res["B"]["methods"]["none"]["all"]["elbo"]) + 1e-3      # float32 rounding of the ELBO
    assert chk["none"] < tol and chk["optimised"] < tol
    assert {"none", "mean", "posterior+PSF", "ridge:dil_post", "mlp:head_post", "optimised"} <= set(res["B"]["methods"])
    assert res["B"]["methods"]["none"]["all"]["gap_recovered"]["value"] == 0.0
    assert abs(res["B"]["methods"]["optimised"]["all"]["gap_recovered"]["value"] - 1.0) < 1e-6
    assert geo["n"] >= 1 and len(geo["per_galaxy"][0]["enc"]["eig"]) == dl
    assert all(e >= 1 - 1e-6 for e in geo["per_galaxy"][0]["enc"]["eig"])            # G = J^T W J + I
    assert (out / "latent_geometry.png").stat().st_size > 0 and (out / "latent_geometry.npz").exists()
    cf = spl["groups"]["all"]["configs"]
    assert cf["mu_enc"]["gap_recovered"]["value"] == 0 and abs(cf["mu_opt"]["gap_recovered"]["value"] - 1) < 1e-6
    assert (out / "stiff_split.png").exists() and (out / "amp_refit_images.npz").exists()
    assert amp["shape_invariance_max_abs"] < 1e-3
    ca = amp["groups"]["all"]["configs"]
    assert ca["mu_enc"]["raw"]["likelihood_gap_recovered"]["value"] == 0
    assert ca["mu_enc"]["refit"]["chi2_median"] <= ca["mu_enc"]["raw"]["chi2_median"] + 1e-9
    O = np.asarray(sub["tags"]["enc"]["overlap"])
    assert np.allclose(np.diag(O), 1.0) and np.allclose(O, O.T) and (out / "latent_subspace.png").exists()
    assert abs(sum(sub["tags"]["enc"]["mean_projector_spectrum"]) - 2) < 1e-6     # trace of a mean of rank-2 projectors
    sc = scan["scan"]["all"]
    assert abs(sc["optimised|both|1"]["gap_recovered"]["value"] - 1.0) < 1e-6 and sc["none|both|0"]["gap_recovered"]["value"] == 0
    assert set(scan["gradient"]["all"]["ridge:dil_post"]) == {"mu", "logvar", "both"}
    for f in ("encoder_access.json", "encoder_access_A.png", "encoder_access_B.png", "alpha_scan.png", "alpha_scan.json",
              "encoder_access_corrections.npz"):
        assert (out / f).stat().st_size > 0


def test_factorized_amplitude_morphology_vae_trains_reloads_and_compares(cfg):
    # models.FactorizedRubinVAE (2026-11-29): warm start from a flat8 + MLP run, A_ref and the amplitude head from a
    # ridge on train batches, the prior at the marginal amplitudes; profiles normalised per band; hierarchical ELBO;
    # reloaded by rubin_model.load_rubin_model (38-D posterior, conditional KL) and compared by compare_rubin_vaes.
    import importlib.util
    import sys
    from pathlib import Path

    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.likelihood import kl_diag_diag
    from dp2_cutouts.deblend.rubin_model import load_rubin_model
    from dp2_cutouts.mlconfig import MLConfig
    dl = int(cfg["deblend"]["latent_dim"])
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.1, encoder="flat8", head_hidden=4 * dl)
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_mlp_src"
    src_cfg = MLConfig(raw=raw, path=cfg.path)
    if not (train.run_dir(src_cfg, "rubin_vae") / "DONE").exists():
        train.train(src_cfg, "rubin_vae", max_steps=2)
    raw2 = json.loads(json.dumps(raw))
    raw2["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.0, encoder="flat8", head_hidden=4 * dl,
                                        factorized=True, amp_bands=B_R, amp_init_batches=2,
                                        init_from="t_rubin_vae_mlp_src", keep_start_if_best=True)
    raw2["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_fact"
    c2 = MLConfig(raw=raw2, path=cfg.path)
    rd = train.train(c2, "rubin_vae", max_steps=3)
    assert (rd / "DONE").exists()
    s = json.loads((rd / "run.json").read_text())["settings"]
    assert len(s["model"]["amp_ref"]) == B_R and all(v > 0 for v in s["model"]["amp_ref"])
    assert s["warm_start_check"]["max_abs_mu"] < 1e-5 and len(s["amp_init"]["holdout_R2"]) == B_R
    head = (rd / "history.csv").read_text().splitlines()[0].split(",")
    assert {"kl_m", "kl_a", "amp_mu_mean", "log_profile_norm"} <= set(head)
    for k in ("encoder", "decoder", "amp_head", "amp_prior"):
        assert (rd / f"{k}_best.weights.h5").exists()
    rm = load_rubin_model(c2, "t_rubin_vae_fact")
    assert rm.factorized and rm.d == dl + B_R
    x, _ = data.D1Batches(c2, "val", 3, False, fields=("rubin",))[0]
    c = jnp.asarray(x["r_psf"])
    mu, lv = rm.posterior(jnp.asarray(x["r_in"]), c)
    img = np.asarray(rm.decode(mu, c))
    assert img.shape == (3, N_R, N_R, B_R) and np.all(np.isfinite(img))
    # the per-band L2 norm of the decoded image is A_ref exp(a) (up to the numerical protection)
    nrm = np.sqrt((img.astype(np.float64) ** 2).sum((1, 2)))
    assert np.allclose(nrm, np.asarray(s["model"]["amp_ref"]) * np.exp(np.asarray(mu)[:, dl:]), rtol=1e-3)
    z = np.asarray(mu)[:, None] + 0.0 * jax.random.normal(jax.random.PRNGKey(0), (3, 2, rm.d))
    km, ka = rm.kl_terms(mu, lv, jnp.asarray(z), c)
    assert np.all(np.asarray(ka) >= -1e-5) and np.all(np.isfinite(np.asarray(km)))
    mp, lp = rm.fact.amp_prior(jnp.asarray(z[:, 0, :dl]), cond=c)
    assert np.allclose(np.asarray(ka), np.asarray(kl_diag_diag(mu[:, dl:], lv[:, dl:], mp, lp)), rtol=1e-4, atol=1e-4)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        spec = importlib.util.spec_from_file_location("compare_rubin_vaes", d / "compare_rubin_vaes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.run(c2, ref="t_rubin_vae_mlp_src", new="t_rubin_vae_fact", n_per_bin=3, draws=2, chunk=4,
                      speed_batch=4, speed_reps=2)
        mod.print_table(res)
    finally:
        sys.path.remove(str(d))
    assert np.isfinite(res["overall"]["new"]["kl_amp_median"]) and res["overall"]["original"]["kl_amp_median"] == 0
    assert set(res["params"]["new"]) == {"encoder", "amp_head", "amp_prior", "decoder"}


def test_latent_optimisation_of_the_factorized_vae(cfg, tmp_path):
    # flat8_limits.latent through rubin_model.RubinModel: the 38-D posterior of the factorised VAE (morphology and
    # log-amplitudes) optimised on the hierarchical ELBO next to a standard VAE; the amplitude KL is stored.
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    dl = int(cfg["deblend"]["latent_dim"])
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.1, encoder="flat8", head_hidden=4 * dl)
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_mlp_src"
    src_cfg = MLConfig(raw=raw, path=cfg.path)
    if not (train.run_dir(src_cfg, "rubin_vae") / "DONE").exists():
        train.train(src_cfg, "rubin_vae", max_steps=2)
    raw2 = json.loads(json.dumps(raw))
    raw2["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.0, encoder="flat8", head_hidden=4 * dl,
                                        factorized=True, amp_bands=B_R, amp_init_batches=2,
                                        init_from="t_rubin_vae_mlp_src", keep_start_if_best=True)
    raw2["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_fact"
    c2 = MLConfig(raw=raw2, path=cfg.path)
    if not (train.run_dir(c2, "rubin_vae") / "DONE").exists():
        train.train(c2, "rubin_vae", max_steps=3)
    mp = cfg.dataset_dir("d1") / "meta.parquet"
    m = pd.read_parquet(mp)
    if "x_tract" not in m:
        m["x_tract"] = 1000.0 + 3.3 * np.arange(len(m))
        m["y_tract"] = 2000.0 + 1.7 * np.arange(len(m))
        m.to_parquet(mp)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    try:
        mods = {}
        for name in ("true_psf_regauss", "flat8_limits"):
            spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        psf_dir = tmp_path / "true_psf"
        mods["true_psf_regauss"].export(c2, ref="t_rubin_vae_mlp_src", new="t_rubin_vae_mlp_src", n=8, min_snr=0.0,
                                        out=psf_dir)
        mods["flat8_limits"].latent(c2, ref="t_rubin_vae_mlp_src", new="t_rubin_vae_fact", psf_dir=psf_dir,
                                    out=tmp_path / "lat", steps=3, eval_draws=3, min_steps=2)
    finally:
        sys.path.remove(str(d))
        for name in ("true_psf_regauss", "flat8_limits"):
            sys.modules.pop(name, None)
    L = np.load(tmp_path / "lat" / "latent_opt.npz")
    assert L["new_mu0"].shape[1] == dl + B_R and L["original_mu0"].shape[1] == dl
    assert np.all(L["original_kla_before"] == 0) and np.all(np.isfinite(L["new_kla_after"]))


def test_fact_amortised_compares_the_amortised_reconstructions(cfg, tmp_path):
    # fact_amortised.py: D(mu) of a factorised and a standard VAE on the true-PSF galaxies, shapes / flux / size.
    import importlib.util

    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    import sys
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    dl = int(cfg["deblend"]["latent_dim"])
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.1, encoder="flat8", head_hidden=4 * dl)
    raw["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_mlp_src"
    src_cfg = MLConfig(raw=raw, path=cfg.path)
    if not (train.run_dir(src_cfg, "rubin_vae") / "DONE").exists():
        train.train(src_cfg, "rubin_vae", max_steps=2)
    raw2 = json.loads(json.dumps(raw))
    raw2["deblend"]["rubin_vae"] = dict(beta=1.0, kl_warmup_frac=0.0, encoder="flat8", head_hidden=4 * dl,
                                        factorized=True, amp_bands=B_R, amp_init_batches=2,
                                        init_from="t_rubin_vae_mlp_src", keep_start_if_best=True)
    raw2["deblend"]["runs"]["rubin_vae"] = "t_rubin_vae_fact"
    c2 = MLConfig(raw=raw2, path=cfg.path)
    if not (train.run_dir(c2, "rubin_vae") / "DONE").exists():
        train.train(c2, "rubin_vae", max_steps=3)
    mp = cfg.dataset_dir("d1") / "meta.parquet"
    m = pd.read_parquet(mp)
    if "x_tract" not in m:
        m["x_tract"] = 1000.0 + 3.3 * np.arange(len(m))
        m["y_tract"] = 2000.0 + 1.7 * np.arange(len(m))
        m.to_parquet(mp)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    names = ("true_psf_regauss", "flat8_limits", "fact_amortised")
    try:
        mods = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        psf_dir = tmp_path / "true_psf"
        mods["true_psf_regauss"].export(c2, ref="t_rubin_vae_mlp_src", new="t_rubin_vae_mlp_src", n=8, min_snr=0.0,
                                        out=psf_dir)
        inp = dict(np.load(psf_dir / "inputs.npz"))
        K = np.stack([gaussian_psf_image(s, a, b, n=35) for s, a, b in zip(inp["sig_px"], inp["psf_e1"],
                                                                            inp["psf_e2"])])
        n = len(K)
        np.savez_compressed(psf_dir / "psf_models_i.npz", object_id=inp["object_id"], x_tract=inp["x_tract"],
                            y_tract=inp["y_tract"], kernel=K, kernel_shape=np.array([[35, 35]] * n), stellar=K,
                            stellar_shape=np.array([[35, 35]] * n), stellar_x0=np.full(n, np.nan),
                            stellar_y0=np.full(n, np.nan), ok=np.ones(n, bool), error=np.array([""] * n),
                            ref_id=np.array(["x"] * n), meta=json.dumps(dict(test=True)))
        res = mods["fact_amortised"].run(c2, ref="t_rubin_vae_mlp_src", new="t_rubin_vae_fact", psf_dir=psf_dir,
                                         out=tmp_path / "fa", boot=50)
    finally:
        sys.path.remove(str(d))
        for name in names:
            sys.modules.pop(name, None)
    assert res["new"]["factorized"] and not res["ref"]["factorized"] and res["new"]["posterior_dim"] == dl + B_R
    assert (tmp_path / "fa" / "fact_amortised.json").exists()
    assert "ref/flux_bias_i" in res["groups"]["all"]


def test_dbl3_cost_table_and_the_shared_c2_backbone(cfg):
    # arch_cost.campaign (2026-11-29, definitive dbl3): the trainable / frozen parameters of the eight stages from
    # count_params of their parts; C2Branches runs its shared Rubin backbone once and returns what the student and
    # the teacher give separately.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend.models import C2Branches
    d = int(cfg["deblend"]["latent_dim"])
    path = Path(__file__).parents[1] / "scripts" / "inspect" / "arch_cost.py"
    spec = importlib.util.spec_from_file_location("arch_cost", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["arch_cost"] = mod
    try:
        spec.loader.exec_module(mod)
        res = mod.campaign(cfg, d1_train=1000, d2_train=100)
    finally:
        sys.modules.pop("arch_cost", None)
    st, comp = res["stages"], res["components"]
    assert set(st) == set(mod.DBL3_STAGES)
    assert st["k2"]["frozen"] == comp["K1 encoder"]["params"] == st["A"]["frozen"] == st["B"]["frozen"]
    assert st["k1"]["trainable"] == comp["K1 encoder"]["params"] + comp["VIS decoder"]["params"]
    assert st["c2"]["frozen"] == comp["C1 encoder"]["params"] + comp["VIS decoder"]["params"]
    assert st["rubin_vae"]["trainable"] == 0 and st["rubin_vae"]["gpu_hours"] == 0
    assert all(st[k]["gpu_hours"] > 0 for k in ("k1", "k2", "A", "B", "c1", "c2", "c3"))
    br = C2Branches(d, 16, (32,), "flat8")
    rng = np.random.default_rng(0)
    x = ops.convert_to_tensor(rng.normal(size=(3, N_R, N_R, B_R)).astype(np.float32))
    e = ops.convert_to_tensor(rng.normal(size=(3, N_E, N_E, 2)).astype(np.float32))
    c = ops.convert_to_tensor(rng.normal(size=(3, 18)).astype(np.float32))
    (ms, ls), (mr, lr) = br(x, e, cond=c)
    ms2, ls2 = br.student(x, cond=c)
    mr2, lr2 = br.teacher(x, e, cond=c)
    for a, b in ((ms, ms2), (ls, ls2), (mr, mr2), (lr, lr2)):
        np.testing.assert_allclose(ops.convert_to_numpy(a), ops.convert_to_numpy(b), rtol=1e-6, atol=1e-6)


def test_posterior_refine_study_on_the_tiny_k1_and_c1(cfg, tmp_path):
    # scripts/inspect/posterior_refine.py (2026-11-29): tuning on train, validation of the amortised posterior and
    # of the two variants after 1-10 Adam steps (decoders frozen), cost and cache estimate, for K1 and C1 (flat
    # backbones, a few training steps). Nothing is cached; the refined ELBO is not worse than the amortised one on
    # the best variant at 10 steps (the tuned learning rate includes a small one).
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    dm = raw["deblend"]
    dm["k1"] = dict(dm.get("k1") or {}, encoder="flat8", embed_proj=128)
    dm["c1"] = dict(dm.get("c1") or {}, encoder="flat8")
    dm["runs"] = dict(dm["runs"], k1="t3_k1", c1="t3_c1")
    c3 = MLConfig(raw=raw, path=cfg.path)
    for st in ("k1", "c1"):
        if not (train.run_dir(c3, st) / "DONE").exists():
            train.train(c3, st, max_steps=2)
    d = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d))
    names = ("flat8_limits", "posterior_refine", "c1_vis_probe")
    try:
        mods = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        res = mods["posterior_refine"].run(c3, stages=("k1", "c1"), n_val=12, n_train=8, lrs=(0.001, 0.03), draws=2,
                                           eval_draws=3, chunk=4, psf_dir=tmp_path / "none", out=tmp_path / "pr",
                                           n_boot=20)
        # c1_vis_probe.py (2026-11-30): the refinement results by S/N, the centroid conventions, and C1's amortised
        # posterior against the joint and the VIS-only optimisations
        pb = mods["c1_vis_probe"].run(c3, n=9, steps=6, lr=0.03, draws=2, eval_draws=3, refine_dir=tmp_path / "pr",
                                      out=tmp_path / "probe", n_boot=20)
    finally:
        sys.path.remove(str(d))
        for name in names:
            sys.modules.pop(name, None)
    for st in ("k1", "c1"):
        r = res[st]
        assert (tmp_path / "pr" / f"{st}.json").exists()
        assert set(r["val"]) == {"amortised"} | {f"{v}@{s}" for v in ("mu", "mu_lv") for s in (1, 3, 5, 10)}
        assert ("rubin" in r["val"]["amortised"]) == (st == "c1") and "vis" in r["val"]["amortised"]
        assert r["cost"]["ms_per_galaxy_step"] > 0 and r["cache"]["transforms"][8]["size_GB"] > 0
        assert max(r["val"][f"{v}@10"]["elbo_gain_median"] for v in ("mu", "mu_lv")) > -1.0
    assert "d2" in res["k1"]["cache"]["rows"] and "d2" not in res["c1"]["cache"]["rows"]
    assert (tmp_path / "probe" / "probe.json").exists() and set(pb["by_snr"]) == {"k1", "c1"}
    assert "c1_amortised" in pb["centroids"] and "observations" in pb["centroids"]
    p = pb["probe"]
    assert 0 < p["n"] <= 9 and set(p["states"]) == {"amortised", "joint", "vis_only", "k1"}
    assert set(p["convergence"]) == {"joint", "vis_only"}
    a = p["states"]["amortised"]["all"]
    assert {"rubin_median", "vis_median", "kl_median", "vis_centroid_arcsec"} <= set(a)
    assert "rubin_median" not in p["states"]["k1"]["all"] and "d_rubin_median" in p["states"]["vis_only"]["all"]


def test_frame_offset_follows_the_d4_transforms_of_both_stamps():
    # data.offset_features (2026-11-30): a source at (a, b) Rubin pixels and (c, e) VIS pixels from the stamp
    # centres has the frame offset (VIS centre - Rubin centre, VIS pixels) (2a - c, 2b - e); after the same rotation /
    # flip of both stamps (ml/data.py aug_images, odd sizes 59 and 119) the offset measured on the images equals the
    # transformed one, for the 8 elements of D4.
    from dp2_cutouts.deblend.data import offset_features
    from dp2_cutouts.ml.data import aug_images, aug_shift

    def where(img):
        r, c = np.unravel_index(np.argmax(img[..., 0]), img.shape[:2])
        n = img.shape[0]
        return c - (n - 1) / 2, r - (n - 1) / 2          # (x column, y row) from the centre

    a, b, c, e = 3, -2, 5, -7
    r_img, v_img = np.zeros((59, 59, 1)), np.zeros((119, 119, 1))
    r_img[29 + b, 29 + a, 0] = 1.0
    v_img[59 + e, 59 + c, 0] = 1.0
    off = np.array([[2 * a - c, 2 * b - e]], np.float32)
    for k in range(4):
        for fl in (False, True):
            ra, rb = where(aug_images(r_img, k, fl))
            va, vb = where(aug_images(v_img, k, fl))
            got = offset_features(off, [k], [fl])[0]
            np.testing.assert_allclose(got, [2 * ra - va, 2 * rb - vb])
            np.testing.assert_allclose(got, aug_shift(*off[0], k, fl))


def test_frame_offset_formulas_of_d1_and_d2():
    # data.frame_offset_raw: D1 from the astrometric offset and both sub-pixel positions, D2 from the sub-pixel
    # position of the Euclid target in the Rubin frame minus the integer move to the Rubin object (rc_offset), the same
    # geometry (a D2 example without rc_offset and without astrometric offset is a D1 one); VIS pixels; clipped.
    from dp2_cutouts.deblend.data import OFFSET_CLIP_PX, frame_offset_raw
    cfg = dict(euclid=dict(pixel_scale=0.1))
    d1 = pd.DataFrame(dict(astrometric_west_arcsec=[0.03, 0.0, 4.0], astrometric_north_arcsec=[-0.02, 0.0, 0.0],
                           rubin_subpixel_dx=[0.2, 0.3, 0.0], rubin_subpixel_dy=[-0.4, 0.1, 0.0],
                           euclid_subpixel_dx=[-0.5] * 3, euclid_subpixel_dy=[-0.5] * 3))
    o1 = frame_offset_raw(d1, cfg, "d1")
    np.testing.assert_allclose(o1[0], [(0.03 + 0.04 + 0.05) / 0.1, (-0.02 - 0.08 + 0.05) / 0.1], atol=1e-5)
    assert o1[2, 0] == OFFSET_CLIP_PX
    d2 = pd.DataFrame(dict(rubin_subpixel_dx=[0.3, 0.3], rubin_subpixel_dy=[0.1, 0.1], rc_offset_x_px=[0, 2],
                           rc_offset_y_px=[0, -1], euclid_subpixel_dx=[-0.5] * 2, euclid_subpixel_dy=[-0.5] * 2))
    o2 = frame_offset_raw(d2, cfg, "d2")
    np.testing.assert_allclose(o2[0], o1[1], atol=1e-5)
    np.testing.assert_allclose(o2[1], [(0.2 * (0.3 - 2) + 0.05) / 0.1, (0.2 * (0.1 + 1) + 0.05) / 0.1], atol=1e-5)
    np.testing.assert_allclose(frame_offset_raw(d2, cfg, "d2", centering="euclid")[1], o2[0], atol=1e-5)


def test_c1_frame_offset_warm_start_keeps_the_predictions_and_reloads(cfg, tmp_path):
    # deblend.c1.frame_offset + init_from (2026-11-30): from a finished C1 without offsets, the new kernel rows of the
    # fusion and of the VIS decoder start at zero: posteriors and both reconstructions exactly the source's
    # (warm_start_check, start_val.json = the source's validation); the run trains, reloads (load_c1) and feeds the
    # evaluations (Campaign, posterior_refine.Teacher); C2 refuses such a C1; the students never read e_off.
    import inspect

    from dp2_cutouts.deblend import evaluate, models, train
    from dp2_cutouts.mlconfig import MLConfig
    src = train.run_dir(cfg, "c1")
    for st in ("c1", "k1"):                      # (trained by the stage test when the whole module runs)
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["c1"] = dict(raw["deblend"].get("c1") or {}, frame_offset=True, init_from=src.name,
                                keep_start_if_best=True, kl_warmup_frac=0.0)
    raw["deblend"]["runs"]["c1"] = src.name + "_off"
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    s = train.settings(cfg2, "c1")
    s["warm_start_check"] = {}
    model, loaders, _, _ = train.build(cfg2, "c1", s, 3, {})
    x, _ = loaders[1][0]
    assert "e_off" in x and x["e_off"].shape == (len(x["e_in"]), 2) and np.abs(x["e_off"]).max() > 0
    d = int(cfg["deblend"]["latent_dim"])
    s_src = json.loads((src / "run.json").read_text())["settings"]
    ref = train.load_joint_encoder(cfg, src, d, s_src)(x["r_in"], x["e_in"], cond=x["r_psf"])
    got = model.encoder(x["r_in"], x["e_in"], cond=x["r_psf"], off=x["e_off"])
    for a, b in zip(got, ref):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)
    dec_src = train.load_decoder(src / "dec_e_best.weights.h5", int(cfg["euclid"]["stamp_px"]), 1, d)
    np.testing.assert_allclose(np.asarray(model.dec_e(ref[0], cond=x["e_off"])), np.asarray(dec_src(ref[0])),
                               rtol=1e-5, atol=1e-6)
    rd = train.train(cfg2, "c1", max_steps=3)
    run = json.loads((rd / "run.json").read_text())
    chk = run["settings"]["warm_start_check"]
    assert chk["frame_offset_widened"] and chk["max_abs_mu"] < 1e-5 and chk["max_abs_recon_rel"] < 1e-5
    assert np.isfinite(json.loads((rd / "start_val.json").read_text())["total_loss"])
    enc, dec_r, dec_e, fo = train.load_c1(cfg2, rd, d)
    assert fo and enc(x["r_in"], x["e_in"], cond=x["r_psf"], off=x["e_off"])[0].shape == (len(x["e_in"]), d)
    camp = evaluate.Campaign(cfg2, students=False)
    assert camp.c1_off and camp.off(x) is x["e_off"]
    with pytest.raises(RuntimeError, match="frame_offset"):
        train.no_offset_yet("c2", run["settings"])
    for cls in (models.RunAModel, models.RunBModel, models.C2Model, models.C3Model):
        assert "e_off" not in inspect.getsource(cls)
    # scripts/inspect/c1_offset_compare.py: both C1 runs and K1 on the same val galaxies
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    names = ("flat8_limits", "posterior_refine", "c1_offset_compare")
    try:
        mods = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        res = mods["c1_offset_compare"].run(cfg2, base=src.name, new=rd.name, n=8, chunk=4, out=tmp_path / "cmp",
                                             n_boot=10)
    finally:
        sys.path.remove(str(d_))
        for name in names:
            sys.modules.pop(name, None)
    assert res["n"] == 8 and (tmp_path / "cmp" / "compare.json").exists()
    b0 = next(v for v in res["bins"].values() if v["n"])
    assert {src.name, rd.name, "k1"} <= set(b0) and "vis_centroid_arcsec" in b0[rd.name]
    assert f"{rd.name}|vis" in res["offset_corr"] and (tmp_path / "cmp" / "compare_measurements.npz").exists()
    z = np.load(tmp_path / "cmp" / "compare_measurements.npz")
    assert {"snr_i", "off_x", "astro_w", f"{rd.name}__v_e1_rg", "obs__r_e1_rg"} <= set(z.files)
    # plot_ellipticity_compare.py on that file
    import subprocess
    r = subprocess.run([sys.executable, str(d_ / "plot_ellipticity_compare.py"), "--npz",
                        str(tmp_path / "cmp" / "compare_measurements.npz"), "--out", str(tmp_path / "fig")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "fig" / "compare_vis_e1.png").exists() and (tmp_path / "fig" / "compare_rubin_e2.pdf").exists()


def test_previews_from_the_best_checkpoint_of_a_run_still_training(cfg, tmp_path):
    # evaluate.Campaign(allow_unfinished=...) and deblend_gallery.py --allow-unfinished (2026-11-30): a K2 without DONE
    # (copy of a finished one) is left out by default and taken from its best checkpoint when allowed.
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import evaluate, train
    from dp2_cutouts.mlconfig import MLConfig
    for st in ("k1", "k2"):
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    src = train.run_dir(cfg, "k2")
    dst = src.parent / (src.name + "_running")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    (dst / "DONE").unlink()
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["k2"] = dst.name
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    camp = evaluate.Campaign(cfg2, students=False)
    assert "k2" in camp.missing and "k2" not in camp.parts
    camp = evaluate.Campaign(cfg2, students=False, allow_unfinished=("k2",))
    assert camp.unfinished == ["k2"] and "k2" in camp.parts
    cfg2.path.parent.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "cfg.yaml"
    import yaml
    p.write_text(yaml.safe_dump(raw))
    script = Path(__file__).parents[1] / "scripts" / "inspect" / "deblend_gallery.py"
    env = dict(os.environ, KERAS_BACKEND="jax", PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    r = subprocess.run([sys.executable, str(script), str(p), str(tmp_path / "g.pdf"), "--n", "2", "--k", "2",
                        "--allow-unfinished", "k2"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "still training: ['k2']" in r.stdout and (tmp_path / "g.pdf").exists()


def test_ab_evaluation_plan_runs_on_the_tiny_campaign(cfg, tmp_path):
    # ab_predict.py (one pass of the models, cached), ab_eval.py (central galaxy, VIS decoding of the student latents)
    # and unrecognized_blends.py (blind detection in the residuals, matching radius fixed on val, partner morphology,
    # stacking, D1 controls) on the tiny datasets (2026-11-30): they run end to end and write their outputs.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    for st in ("k1", "k2", "A", "B"):
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    names = ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "ab_eval", "unrecognized_blends")
    try:
        mods = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        cnt = mods["ab_predict"].run(cfg, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", out=tmp_path,
                                     count=True)
        assert cnt["d2_val"] > 0 and cnt["d1_val"] > 0
        r = mods["ab_predict"].run(cfg, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4,
                                   out=tmp_path)
        assert set(r) == {"d2_val", "d1_val"}
        c = np.load(tmp_path / "cache_d2_val.npz")
        assert {"rubin_A_mean", "vis_B_std", "z_A", "pos_p_r", "cal_vis_A_e1_rg", "vis_fill"} <= set(c.files)
        assert c["z_A"].shape[1] == 4 and c["cal_vis_A_e1_rg"].shape[1] == 3
        ev = mods["ab_eval"].run(cfg, sets=("d2_val", "d1_val"), n_gallery=2, out=tmp_path)
        assert "vis" in ev["d2_val"] and "by_snr" in ev["d1_val"]["rubin"]["A"]
        spec = importlib.util.spec_from_file_location("central_shapes", d_ / "central_shapes.py")
        cs_mod = importlib.util.module_from_spec(spec)
        sys.modules["central_shapes"] = cs_mod
        spec.loader.exec_module(cs_mod)
        cs = cs_mod.run(cfg, d2="val", d1="val", out=tmp_path, n_boot=5)
        assert {"blend", "teacher", "A", "B"} <= set(cs["methods"]) and "blending_entropy" in cs
        assert (tmp_path / "figures" / "central_e1_vs_euclid.png").exists()
        spec = importlib.util.spec_from_file_location("student_diagnostics", d_ / "student_diagnostics.py")
        sd_mod = importlib.util.module_from_spec(spec)
        sys.modules["student_diagnostics"] = sd_mod
        sys.modules["central_shapes"] = cs_mod
        spec.loader.exec_module(sd_mod)
        from dp2_cutouts.mlconfig import MLConfig
        rawf = json.loads(json.dumps(cfg.raw))           # flat8 students, as in dbl3
        for st in ("A", "B"):
            rawf["deblend"][st] = dict(rawf["deblend"][st], encoder="flat8")
            rawf["deblend"]["runs"][st] = f"t_{st}_flat8"
        cfgf = MLConfig(raw=rawf, path=cfg.path)
        for st in ("A", "B"):
            if not (train.run_dir(cfgf, st) / "DONE").exists():
                train.train(cfgf, st, max_steps=2)
        sd = sd_mod.run(cfgf, gpu_minutes=60, n_probe_train=10, n_val=4, n2=4, k=3, chunk=4, out=tmp_path / "sd",
                        big=tmp_path, poc=tmp_path, cache_split="val")
        assert {"test1", "test2", "test3", "test4", "hypotheses", "recommendation"} <= set(sd)
        assert set(sd["test3"]["A"]) >= {"input", "b2_post", "dilated", "dense_post", "student", "psf_only"}
        assert (tmp_path / "sd" / "figures" / "diag_t3_probes.png").exists()
        sd3 = sd_mod.run(cfgf, gpu_minutes=60, n_probe_train=10, n_val=4, n2=4, k=3, chunk=4, out=tmp_path / "sd3",
                         big=tmp_path, poc=tmp_path, cache_split="val", skip=("1", "2", "4"))
        assert "test2" not in sd3 and "test1" not in sd3 and sd3["test3_counts"]["val"] > 0
        assert "n_e1" in sd3["test3"]["A"]["b2_pre"] and "e1_hi_ci68" in sd3["test3"]["A"]["dense_post"]
        ms = sd3["test3"]["A"]["multiscale"]
        assert set(ms) == {"e1", "e2", "teacher_mu"} and "multi_minus_dilated" in ms["e1"]["snr50"]
        sdg = sd_mod.run_from_grams(tmp_path / "sd3" / "probe_grams.npz", n_boot=5)
        assert sdg["test3"]["A"]["multiscale"]["teacher_mu"]["all"]["multi"]["R2"] == \
            pytest.approx(ms["teacher_mu"]["all"]["multi"]["R2"], nan_ok=True)
        spec = importlib.util.spec_from_file_location("audit_frugal", d_ / "audit_frugal.py")
        af_mod = importlib.util.module_from_spec(spec)
        sys.modules["audit_frugal"] = af_mod
        spec.loader.exec_module(af_mod)
        af = af_mod.run(cfg, cache=tmp_path, split="val", val_split="val", out=tmp_path / "af", n_boot=5)
        assert {"conditioning", "confusion", "supervision", "implementation"} <= set(af)
        assert "A" in af["conditioning"]["d2"]["runs"] and "spin2" in af["confusion"]
        assert af["implementation"]["conventions"]["ok"]
        for k in ("sync_d2", "sync_d1", "ids_d2"):
            assert "error" not in af["implementation"][k], af["implementation"][k]
        assert af["implementation"]["sync_d2"]["ok"] and af["implementation"]["sync_d1"]["ok"]
        sys.modules.pop("audit_frugal", None)
        spec = importlib.util.spec_from_file_location("mask_bias", d_ / "mask_bias.py")
        mb_mod = importlib.util.module_from_spec(spec)
        sys.modules["mask_bias"] = mb_mod
        spec.loader.exec_module(mb_mod)
        mb = mb_mod.run(cfg, n=4, n_pool=8, split="val", out=tmp_path / "mb", n_boot=5)
        assert mb["n_control"] == 4 and {"separation", "snr_i", "lost_flux_frac"} <= set(mb["control"])
        dec = mb["control"]["all"]["all"]["decomposition"]["e_par"]
        assert {"intrinsic_all", "selection", "masking", "k1", "total_selected_KM"} <= set(dec)
        assert "kept" in mb["d2_real"]["all"] and (tmp_path / "mb" / "mask_bias.json").exists()
        sys.modules.pop("mask_bias", None)
        spec = importlib.util.spec_from_file_location("alignment_origin", d_ / "alignment_origin.py")
        ao_mod = importlib.util.module_from_spec(spec)
        sys.modules["alignment_origin"] = ao_mod
        spec.loader.exec_module(ao_mod)
        sys.modules["audit_frugal"] = af_mod
        ao = ao_mod.run(cfg, cache=tmp_path, split="val", out=tmp_path / "ao", n_boot=5)
        assert {"test1", "test2", "test3", "test4"} <= set(ao)
        assert "A draws (VIS)" in ao["test2"]["table"] and "A" in ao["test2"]["k2_difference_in_differences"]
        assert "centroids_two_draws" in ao["test3"]["A"] and "A" in ao["test4"]["d1"]
        sys.modules.pop("alignment_origin", None)
        spec = importlib.util.spec_from_file_location("posthoc_mlp", d_ / "posthoc_mlp.py")
        pm_mod = importlib.util.module_from_spec(spec)
        sys.modules["posthoc_mlp"] = pm_mod
        sys.modules["student_diagnostics"] = sd_mod
        spec.loader.exec_module(pm_mod)
        pm = pm_mod.run(cfg, grams=tmp_path / "sd3" / "probe_grams.npz", cache=tmp_path, out=tmp_path / "pm",
                        c_train="val", c_eval="val", n_boot=5)
        for sname, mk in (("set_G", "A MLP1 (embedding)"), ("set_C", "A MLP2 (draw moments)")):
            assert mk in pm[sname]["latent_R2"], pm[sname]
            assert "vis" in pm[sname]["shapes"]["metrics"][mk]
        assert "A student (mean of draw shapes)" in pm["set_C"]["shapes"]["metrics"]
        spec = importlib.util.spec_from_file_location("noreco_ablation", d_ / "noreco_ablation.py")
        nr_mod = importlib.util.module_from_spec(spec)
        sys.modules["noreco_ablation"] = nr_mod
        spec.loader.exec_module(nr_mod)
        nr = nr_mod.run(cfg, cache=tmp_path, grams=tmp_path / "sd3" / "probe_grams.npz", out=tmp_path / "nr",
                        n_boot=5, c_train="val", c_eval="val", d1_split="val")
        for k in ("d2_unrecognized", "d2_embedding", "d1"):
            assert "methods" in nr[k], nr[k]
        assert "MLP1 transferred to B (mean over draws)" in nr["d2_unrecognized"]["methods"]
        assert "MLP3 B embedding" in nr["d2_embedding"]["methods"] and "alignment" in nr["d2_unrecognized"]["methods"]["MLP2 B draw moments"]
        sys.modules.pop("noreco_ablation", None)
        sys.modules.pop("posthoc_mlp", None)
        sys.modules.pop("student_diagnostics", None)
        sys.modules.pop("central_shapes", None)
        fit = mods["unrecognized_blends"].run(cfg, fit=True, out=tmp_path, val="val")
        assert 0.1 <= fit["radius_arcsec"] <= 2.0
        ub = mods["unrecognized_blends"].run(cfg, thresholds=(3.0, 5.0), n_gallery=2, out=tmp_path, test="val",
                                             d1_split="val")
        assert set(ub["detection"]) == {"obs", "teacher", "A", "B"} and "stacking" in ub
        assert (tmp_path / "figures" / "ub_recovery.png").exists() and (tmp_path / "figures" / "d2_val_gallery.png").exists()
        names2 = ("slide_examples",)
        spec = importlib.util.spec_from_file_location("slide_examples", d_ / "slide_examples.py")
        mods["slide_examples"] = importlib.util.module_from_spec(spec)
        sys.modules["slide_examples"] = mods["slide_examples"]
        spec.loader.exec_module(mods["slide_examples"])
        sl = mods["slide_examples"].run(cfg, datasets=("d1", "d2"), split="val", n=2, min_snr=0.0, k=3, out=tmp_path)
        assert any(k.startswith("slide_d1") for k in sl) and any(k.startswith("slide_d2") for k in sl)
        sl2 = mods["slide_examples"].run(cfg, k=3, out=tmp_path, ids=[3, 101])     # D1 object_id 3, D2 euclid id 101
        assert "slide_d1_3" in sl2 and "slide_d2_101" in sl2
        assert (tmp_path.parent / "slides" / "slides.json").exists() or (tmp_path / ".." / "slides" / "slides.json").exists()
        _ = names2
    finally:
        sys.path.remove(str(d_))
        for name in names:
            sys.modules.pop(name, None)


def test_decoded_rubin_images_are_moved_into_the_d2_input_frame():
    # ab_common.to_rc_frame (2026-11-30): K2 draws the target at the centre of a Euclid-centred stamp; the D2 input is
    # centred on the Rubin object rc_offset pixels away: a point at the centre moves to centre - rc_offset.
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    try:
        spec = importlib.util.spec_from_file_location("ab_common", d_ / "ab_common.py")
        ac = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ac)
    finally:
        sys.path.remove(str(d_))
    img = np.zeros((2, 9, 9, 6), np.float32)
    img[:, 4, 4, :] = 1.0
    out = ac.to_rc_frame(img, np.array([2, -1]), np.array([0, 3]))
    assert out[0, 4, 2, 3] == 1.0 and out[1, 1, 5, 0] == 1.0 and out.sum() == img.sum()
    cal = np.zeros((1, 3, 9, 9), np.float32)
    cal[:, :, 4, 4] = 1.0
    assert ac.to_rc_frame(cal, np.array([1]), np.array([1]), axes=(-2, -1))[0, 0, 3, 3] == 1.0


def test_b2_resumes_b_with_an_auxiliary_reconstruction_head(cfg, tmp_path):
    # B2 (2026-11-30): B's student from its best checkpoint (the start validates exactly as B's best), an auxiliary
    # head decoded by the frozen K1 / K2 decoders, the loss weights from the backbone gradient norms (both auxiliary
    # gradients reach the backbone), the norms and cosines monitored; K1, K2 and B untouched; B2 reloads as a B.
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    for st in ("k1", "k2", "B"):
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    rb = train.run_dir(cfg, "B")
    before = {p: p.read_bytes() for p in (rb / "student_best.weights.h5", train.run_dir(cfg, "k1") /
                                          "decoder_best.weights.h5", train.run_dir(cfg, "k2") / "decoder_best.weights.h5")}
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["b2"] = "t_b2"
    raw["deblend"]["b2"] = dict(lambda_target_ratio=0.5, calib_batches=2, ridge_batches=2, grad_monitor_every=1,
                                min_ridge_r2=None,
                                train=dict(learning_rate=1e-5, warmup_frac=0.0, final_lr_frac=0.1, epochs=1))
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(cfg2, "b2", max_steps=3)
    assert (rd / "DONE").exists() and json.loads((rd / "frozen_check.json").read_text())["unchanged"]
    assert all(p.read_bytes() == b for p, b in before.items())
    assert json.loads((rd / "ema_start_check.json").read_text())["exact"]          # EMA start = B's checkpoint
    c = json.loads((rd / "aux_calibration.json").read_text())
    lam = c["lambdas"]
    assert lam["vis"] > 0 and lam["rubin"] > 0 and np.isfinite([lam["vis"], lam["rubin"]]).all()
    assert c["median_norms"]["g_vis"] > 0 and c["median_norms"]["g_rubin"] > 0 and c["median_norms"]["g_cfm"] > 0
    recs = json.loads((rd / "grad_terms.json").read_text())["records"]
    assert len(recs) >= 1 and {"cos_cfm_vis", "cos_cfm_rubin", "ratio_vis"} <= set(recs[0])
    hist = (rd / "history.csv").read_text().splitlines()[0]
    assert {"nll_e_d2", "nll_e_d1", "nll_r_d1", "grad_norm_backbone_mean", "grad_norm_aux_mean"} <= set(hist.split(","))
    start = json.loads((rd / "start_val.json").read_text())
    best_b = json.loads((rb / "best.json").read_text())
    assert start["cfm_d2"] == pytest.approx(best_b["value"], rel=1e-4)      # the start is B's best checkpoint
    run = json.loads((rd / "run.json").read_text())
    s = run["settings"]
    assert s["model"].get("val_triplets") == json.loads((rb / "run.json").read_text())["settings"]["model"].get("val_triplets")
    stu = train.load_student(cfg2, "B", rd, int(cfg["deblend"]["latent_dim"]), s)     # evaluated as a B
    assert stu.stats is not None and (rd / "aux_best.weights.h5").exists()
    # evaluation: ab_predict on B and on B2 (runs.B overridden, B alone), then b2_compare on the same rows
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    for name in ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "central_shapes", "audit_frugal",
                 "b2_compare"):
        spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
        mods[name] = importlib.util.module_from_spec(spec)
        sys.modules[name] = mods[name]
        spec.loader.exec_module(mods[name])
    try:
        kw = dict(n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4, students=("B",))
        mods["ab_predict"].run(cfg, out=tmp_path / "b", **kw)
        cfg_b2 = MLConfig(raw=json.loads(json.dumps(raw)), path=cfg.path)
        cfg_b2.raw["deblend"]["runs"]["B"] = "t_b2"
        mods["ab_predict"].run(cfg_b2, out=tmp_path / "b2", **kw)
        r = mods["b2_compare"].run(cfg, b=tmp_path / "b", b2=tmp_path / "b2", out=tmp_path / "cmp", n_boot=5,
                                   d2_split="val", d1_split="val")
        assert "shapes" in r["d2_val"] and "energy_score_latent" in r["d2_val"]["distributions"]
        assert "alignment" in r["d2_val"] and "photometry" in r["d1_val"]
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_bgeo_pullback_metrics_match_finite_differences(cfg, tmp_path):
    # bgeo_diag.py (2026-12-01): G = J_P^T J_P of the normalised K1 VIS decoding in B's standardised latent space by
    # JVPs, against central finite differences; the run writes its matrices and its analyses.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import evaluate, train
    for st in ("k1", "k2", "B"):
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "bgeo_diag"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        bg = mods["bgeo_diag"]
        camp = evaluate.Campaign(cfg, students=False)
        _, dec = camp.parts["k1"]
        st = json.loads((train.run_dir(cfg, "B") / "latent_stats.json").read_text())
        mean, std = np.asarray(st["mean"]), np.asarray(st["std"])
        d = len(mean)
        zt = np.random.default_rng(0).normal(size=(2, d)).astype(np.float32)
        G = bg.metrics_for(bg.make_metric_fn(dec, mean, std, 1e-12), zt, 2)

        def P(z1):
            img = np.asarray(dec(np.asarray((mean + std * z1)[None], np.float32)), np.float64).ravel()
            return img / np.linalg.norm(img)
        errs = {}
        for h in (3e-2, 1e-2, 3e-3, 1e-3):
            J = np.stack([(P(zt[0] + h * e) - P(zt[0] - h * e)) / (2 * h) for e in np.eye(d)], 1)
            Gfd = J.T @ J
            Gfd /= np.trace(Gfd)
            errs[h] = float(np.abs(G[0] - Gfd).max() / np.abs(Gfd).max())
        print("bgeo finite-difference relative errors by step:", errs)
        assert np.trace(G[0]) == pytest.approx(1.0, rel=1e-4)
        assert min(errs.values()) < 0.02
        r = bg.run(cfg, n_d1=16, n_d2=8, budget_min=15, batch=4, out=tmp_path / "bgeo")
        z = np.load(tmp_path / "bgeo" / "bgeo_matrices.npz")
        assert z["d1_G"].shape[1:] == (d, d) and len(z["d2_G"]) > 0
        assert {"d1", "d2", "d1_to_d2", "conclusion"} <= set(r)
        r2 = bg.run(cfg, from_matrices=tmp_path / "bgeo" / "bgeo_matrices.npz", out=tmp_path / "bgeo2")
        assert r2["d1"]["n"] == r["d1"]["n"]
        # bgeo_relevance.py: perturbations along the eigenvectors, latent error metrics vs B's ellipticity errors
        for name in ("central_shapes", "audit_frugal", "alignment_origin", "bgeo_relevance"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        mods["ab_predict"].run(cfg, n_d2=6, n_d1=0, d2_splits=("val",), k=4, k_cal=3, chunk=4, students=("B",),
                               out=tmp_path / "abB")
        rel = mods["bgeo_relevance"].run(cfg, matrices=tmp_path / "bgeo" / "bgeo_matrices.npz", cache=tmp_path / "abB",
                                         out=tmp_path / "rel", n_pert=4, eps=0.3, split="val")
        t1 = rel["test1_sensitivity"]
        assert t1["n_galaxies"] == 4 and {"de", "dsize", "dcentroid", "dflux"} <= set(t1)
        assert "correlations" in rel["test2_relevance"] or "missing" not in rel["test2_relevance"]
        # orientation_bias.py runs on what exists (here: no audit shapes, no Test 1 pickles: reported missing)
        spec = importlib.util.spec_from_file_location("orientation_bias", d_ / "orientation_bias.py")
        mods["orientation_bias"] = importlib.util.module_from_spec(spec)
        sys.modules["orientation_bias"] = mods["orientation_bias"]
        spec.loader.exec_module(mods["orientation_bias"])
        ob = mods["orientation_bias"].run(cfg, cache=tmp_path / "abB", out=tmp_path / "ob", split="val", t1=tmp_path)
        assert {"selection_retention_d2_catalogue", "b_errors"} <= set(ob)
        # latent_compare.py on the same cache (D2 only here)
        spec = importlib.util.spec_from_file_location("latent_compare", d_ / "latent_compare.py")
        mods["latent_compare"] = importlib.util.module_from_spec(spec)
        sys.modules["latent_compare"] = mods["latent_compare"]
        spec.loader.exec_module(mods["latent_compare"])
        lc_mod = mods["latent_compare"]
        lc_mod.SETS = (("d2", "val", "D2 (blends)"),)
        lc = lc_mod.run(cfg, cache=tmp_path / "abB", out=tmp_path / "lc")
        assert len(lc["d2"]["dims"]["slope"]) == d and (tmp_path / "lc" / "figures" / "latent_dz_violins.png").exists()
        # latent_traversal.py: K1 / K2 decodings of one-dimension moves, statistical associations (D1 + D2 val)
        mods["ab_predict"].run(cfg, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4,
                               students=("B",), out=tmp_path / "abB1")
        spec = importlib.util.spec_from_file_location("latent_traversal", d_ / "latent_traversal.py")
        mods["latent_traversal"] = importlib.util.module_from_spec(spec)
        sys.modules["latent_traversal"] = mods["latent_traversal"]
        spec.loader.exec_module(mods["latent_traversal"])
        lt = mods["latent_traversal"].run(cfg, cache=tmp_path / "abB1", out=tmp_path / "lt", n_gal=2, snr_min=-1e9,
                                          focus=(1, 2), controls=(3,), split="val")
        assert lt["n_galaxies"] == 2 and len(lt["sensitivity"]) == d and {"d1", "d2"} <= set(lt["statistical"])
        assert (tmp_path / "lt" / "figures" / "latent_traversal_dim1.png").exists()
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_b3_resumes_b_with_an_auxiliary_ellipticity_head(cfg, tmp_path):
    # B3 (2026-12-01): as B2 with a frozen MLP1 (K1 latent + PSF -> VIS shape) reading the auxiliary head; the VIS
    # shape targets follow the D4 augmentation; one loss weight from the backbone gradients; MLP1 untouched (frozen
    # check); the start validates as B's best; B3 reloads as a B.
    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.mlconfig import MLConfig
    for st in ("k1", "k2", "B"):                  # k2: the evaluation decodes B3's draws as a B
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    rb = train.run_dir(cfg, "B")
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["b3"] = "t_b3"
    raw["deblend"]["b3"] = dict(lambda_target_ratio=1.0, calib_batches=2, ridge_batches=2, grad_monitor_every=1,
                                min_ridge_r2=None, shape_mlp_batches=2, shape_mlp_draws=4, shape_mlp_epochs=20,
                                train=dict(learning_rate=1e-5, warmup_frac=0.0, final_lr_frac=0.1, epochs=1))
    cfg3 = MLConfig(raw=raw, path=cfg.path)
    # the shape targets are D4-transformed with the images
    s = train.settings(cfg3, "b3")
    s["model"]["aux"] = "shape"
    tr, va = train._loaders(cfg3, s, "mixed", 0)
    ds = tr.a
    x, _ = ds[0]
    rows = ds.rows(0)
    ks, fl = ds.augment(ds.rng(0), len(rows))
    ref = data.aug_shape(ds.shapes[rows], ks, fl)
    assert np.allclose(np.nan_to_num(x["e_shape"], nan=9), np.nan_to_num(ref, nan=9))
    rd = train.train(cfg3, "b3", max_steps=3)
    assert (rd / "DONE").exists() and json.loads((rd / "frozen_check.json").read_text())["unchanged"]
    c = json.loads((rd / "aux_calibration.json").read_text())
    assert c["lambdas"]["shape"] > 0 and c["median_norms"]["g_shape"] > 0
    assert json.loads((rd / "ema_start_check.json").read_text())["exact"]          # EMA start = B's checkpoint
    recs = json.loads((rd / "grad_terms.json").read_text())["records"]
    assert "cos_cfm_shape" in recs[0] and "ratio_shape" in recs[0]
    hist = (rd / "history.csv").read_text().splitlines()[0].split(",")
    assert {"mse_e_d2", "mse_e_d1", "val_mse_e_d2"} <= set(hist)
    run = json.loads((rd / "run.json").read_text())
    assert run["settings"]["shape_head"]["galaxies"] > 0
    start = json.loads((rd / "start_val.json").read_text())
    assert start["cfm_d2"] == pytest.approx(json.loads((rb / "best.json").read_text())["value"], rel=1e-4)
    stu = train.load_student(cfg3, "B", rd, int(cfg["deblend"]["latent_dim"]), run["settings"])
    assert stu.stats is not None and (rd / "shape_head_best.weights.h5").exists()
    # evaluation: ab_predict as a B (runs.B -> the B3 run), then aux_eval on its cache
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "central_shapes", "audit_frugal",
                     "aux_eval"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        cfg_b = MLConfig(raw=json.loads(json.dumps(raw)), path=cfg.path)
        cfg_b.raw["deblend"]["runs"]["B"] = "t_b3"
        # (the toy D1 has no test split: val here)
        mods["ab_predict"].run(cfg, n_d2=6, n_d1=6, d2_splits=("val", "test"), d1_split="val", k=4, k_cal=3, chunk=4,
                               students=("B",), out=tmp_path / "b")
        mods["ab_predict"].run(cfg_b, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4,
                               students=("B",), out=tmp_path / "b3", rows_from=tmp_path / "b")
        for ds_, sp_ in (("d2", "val"), ("d1", "val")):               # the very galaxies of B's cache
            assert np.array_equal(np.load(tmp_path / "b" / f"cache_{ds_}_{sp_}.npz")["rows"],
                                  np.load(tmp_path / "b3" / f"cache_{ds_}_{sp_}.npz")["rows"])
        ae = mods["aux_eval"].run(cfg3, "b3", tmp_path / "b3", out=tmp_path / "b3")
        assert "aux MLP1 ellipticity" in ae["d2_val"]["shapes_vs_euclid"] and "aux" in ae["d2_val"]["latent"]
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_pixel_energy_score_matches_its_definition():
    # likelihood.pixel_energy_score (A2): the Gram-matrix pair distances equal the explicit ones; the analytic noise
    # expectation matches the average of sampled-noise scores; masked pixels change nothing; the gradient is finite
    # with two identical draws and with an example without valid pixels.
    import jax
    import keras
    from dp2_cutouts.deblend.likelihood import pixel_energy_score
    rng = np.random.default_rng(3)
    B, M, H, W, C = 3, 5, 9, 9, 2
    D = rng.normal(size=(B, M, H, W, C)).astype(np.float32) * 2
    x = rng.normal(size=(B, H, W, C)).astype(np.float32)
    w = rng.uniform(0.5, 2.0, size=(B, H, W, C)).astype(np.float32)
    w[:, :2] = 0.0                                                    # masked rows
    es, chi2, spread, n = (np.asarray(v) for v in pixel_energy_score(D, x, w))
    s_ = np.sqrt(w)
    U = (D * s_[:, None]).reshape(B, M, -1)
    X = (x * s_).reshape(B, 1, -1)
    N = (w > 0).reshape(B, -1).sum(1)
    fid = np.sqrt(((U - X) ** 2).sum(-1) + N[:, None] - 0.5).mean(1)
    i, j = np.triu_indices(M, 1)
    pr = np.sqrt(((U[:, i] - U[:, j]) ** 2).sum(-1) + 2 * N[:, None] - 1).sum(1) / (M * (M - 1))
    assert np.allclose(es, fid - pr, rtol=1e-4) and np.allclose(n, N)
    # analytic vs sampled noise (mean of many sampled scores)
    gen = keras.random.SeedGenerator(0)
    sam = np.mean([np.asarray(pixel_energy_score(D, x, w, "sampled", gen)[0]) for _ in range(400)], 0)
    assert np.allclose(sam, es, atol=0.05), (sam, es)
    # masked pixels: their values do not matter
    D2 = D.copy()
    D2[:, :, :2] += 100.0
    x2 = x.copy()
    x2[:, :2] = np.nan
    assert np.allclose(np.asarray(pixel_energy_score(D2, x2, w)[0]), es, rtol=1e-5)
    # finite gradients: identical draws, an example without valid pixels
    D3 = D.copy()
    D3[0, 1] = D3[0, 0]
    w3 = w.copy()
    w3[2] = 0.0
    g = jax.grad(lambda d: pixel_energy_score(d, x, w3)[0].sum())(jax.numpy.asarray(D3))
    assert np.all(np.isfinite(np.asarray(g))) and np.abs(np.asarray(g)[2]).max() == 0.0


def test_a2_resumes_a_with_pixel_energy_scores(cfg, tmp_path):
    # A2 (2026-12-01): Run A resumed from its best checkpoint, latent energy score + pixel energy scores of its own
    # dropout draws decoded by the frozen K1 / K2 decoders; weights from the backbone gradient norms; the start
    # validates as A's best on the latent term; A2 reloads as an A; decoders and K1 untouched (frozen check);
    # remat gives the same loss and gradients as without.
    import jax
    import keras
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    for st in ("k1", "k2", "A"):
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    ra = train.run_dir(cfg, "A")
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["a2"] = "t_a2"
    raw["deblend"]["a2"] = dict(lambda_target_ratio=0.5, calib_batches=2, grad_monitor_every=1, pixel_draws=4,
                                pixel_noise="analytic", remat=True,
                                train=dict(learning_rate=1e-5, warmup_frac=0.0, final_lr_frac=0.1, epochs=1))
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(cfg2, "a2", max_steps=3)
    assert (rd / "DONE").exists() and json.loads((rd / "frozen_check.json").read_text())["unchanged"]
    c = json.loads((rd / "aux_calibration.json").read_text())
    assert c["lambdas"]["vis"] > 0 and c["lambdas"]["rubin"] > 0 and c["median_norms"]["g_es"] > 0
    recs = json.loads((rd / "grad_terms.json").read_text())["records"]
    assert "cos_es_vis" in recs[0] and "ratio_rubin" in recs[0]
    hist = (rd / "history.csv").read_text().splitlines()[0].split(",")
    assert {"es_vis_d2", "es_vis_d1", "es_rubin_d1", "val_es_d2", "val_es_vis_d2", "chi2_vis_d1"} <= set(hist)
    start = json.loads((rd / "start_val.json").read_text())
    assert start["es_d2"] == pytest.approx(json.loads((ra / "best.json").read_text())["value"], rel=1e-4)
    run = json.loads((rd / "run.json").read_text())
    stu = train.load_student(cfg2, "A", rd, int(cfg["deblend"]["latent_dim"]), run["settings"])
    assert stu.stats is not None
    # remat changes neither the loss nor its gradient
    s = train.settings(cfg2, "a2")
    deps = {k: train.dep_dir(cfg2, k, None) for k in train.DEPENDS["a2"]}
    model, (tr, va), _, _ = train.build(cfg2, "a2", s, 0, deps)
    x, _ = va[0]
    xj = {k: jax.numpy.asarray(v) for k, v in x.items()}
    tv = [v.value for v in model.trainable_variables]
    ntv = [v.value for v in model.non_trainable_variables]

    def loss(p, remat):
        model.remat = remat
        mapping = list(zip(model.trainable_variables, p)) + list(zip(model.non_trainable_variables, ntv))
        with keras.StatelessScope(state_mapping=mapping):
            out = model(xj, training=False)
            return model.loss_terms(xj, out)["total_loss"]
    l0, g0 = jax.value_and_grad(lambda p: loss(p, False))(tv)
    l1, g1 = jax.value_and_grad(lambda p: loss(p, True))(tv)
    assert float(l0) == pytest.approx(float(l1), rel=1e-5)
    assert all(np.allclose(np.asarray(a), np.asarray(b), rtol=1e-3, atol=1e-6) for a, b in zip(g0, g1))
    # evaluation as an A (runs.A -> the A2 run) on A's rows, then b2_compare --student A
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "central_shapes", "audit_frugal",
                     "b2_compare"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        cfg_a = MLConfig(raw=json.loads(json.dumps(raw)), path=cfg.path)
        cfg_a.raw["deblend"]["runs"]["A"] = "t_a2"
        mods["ab_predict"].run(cfg, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4,
                               students=("A",), out=tmp_path / "a")
        mods["ab_predict"].run(cfg_a, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4,
                               students=("A",), out=tmp_path / "a2", rows_from=tmp_path / "a")
        r = mods["b2_compare"].run(cfg, b=tmp_path / "a", b2=tmp_path / "a2", out=tmp_path / "cmp", n_boot=5,
                                   d2_split="val", d1_split="val", student="A")
        assert r["student"] == "A" and "shapes" in r["d2_val"] and "photometry" in r["d1_val"]
        # unrecognized_blends on caches holding one student (2026-12-01: KeyError rubin_A_mean on the B2 / B3 caches)
        for name in ("ab_eval", "unrecognized_blends"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        for stu, c_, o_ in (("A", cfg_a, tmp_path / "a2"), ("B", cfg, tmp_path / "bonly")):
            if stu == "B":
                if not (train.run_dir(cfg, "B") / "DONE").exists():
                    train.train(cfg, "B", max_steps=2)
                mods["ab_predict"].run(cfg, n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3,
                                       chunk=4, students=("B",), out=o_)
            mods["unrecognized_blends"].run(c_, fit=True, out=o_, val="val")
            ub = mods["unrecognized_blends"].run(c_, thresholds=(3.0, 5.0), n_gallery=2, out=o_, test="val",
                                                 d1_split="val")
            assert set(ub["detection"]) == {"obs", "teacher", stu} and "d1_rubin_vs_vis_baseline" in ub
            assert (o_ / "figures" / "ub_gallery.png").exists()
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_k12_joint_fine_tuning_of_the_teacher(cfg, tmp_path):
    # K12 (2026-11-30): K1's encoder and K2's Rubin decoder fine-tuned together from their best checkpoints, K1's VIS
    # decoder frozen, NLL_R + NLL_VIS + KL; the source runs untouched (fingerprints), the start validated
    # (start_val.json), the gradient norms of the two groups logged apart; k12_compare.py runs on its output.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    from dp2_cutouts.ml.debvader_bridge import weights_fingerprint
    for st in ("k1", "k2"):
        if not (train.run_dir(cfg, st) / "DONE").exists():
            train.train(cfg, st, max_steps=2)
    rk1, rk2 = train.run_dir(cfg, "k1"), train.run_dir(cfg, "k2")
    before = {p: p.read_bytes() for p in (rk1 / "encoder_best.weights.h5", rk1 / "decoder_best.weights.h5",
                                          rk2 / "decoder_best.weights.h5")}
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["k12"] = "t_k12"
    raw["deblend"]["k12"] = dict(beta=1.0, kl_warmup_frac=0.0, keep_start_if_best=True,
                                 train=dict(learning_rate=1e-6, warmup_frac=0.0, final_lr_frac=0.1, epochs=1))
    from dp2_cutouts.mlconfig import MLConfig
    cfg2 = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(cfg2, "k12", max_steps=3)
    assert (rd / "DONE").exists() and json.loads((rd / "frozen_check.json").read_text())["unchanged"]
    assert np.isfinite(json.loads((rd / "start_val.json").read_text())["total_loss"])
    hist = (rd / "history.csv").read_text().splitlines()[0]
    assert "grad_norm_k1_encoder_mean" in hist and "grad_norm_k2_decoder_mean" in hist
    assert all(p.read_bytes() == b for p, b in before.items())          # nothing of K1 / K2 overwritten
    d = int(cfg["deblend"]["latent_dim"])
    enc, dec_e, dec_r = train.load_k12(cfg2, rd, d)
    assert weights_fingerprint(dec_e) == weights_fingerprint(train.load_decoder(rk1 / "decoder_best.weights.h5",
                                                                                int(cfg["euclid"]["stamp_px"]), 1, d))
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    names = ("plot_k1_ellipticity", "flat8_limits", "ab_common", "posterior_refine", "k12_compare")
    try:
        mods = {}
        for name in names:
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        raw["deblend"]["runs"]["k12"] = "t_k12_ro"
        raw["deblend"]["k12"]["weight_e"] = 0.0           # K12_RubinOnly: L = NLL_Rubin + KL
        cfg3 = MLConfig(raw=raw, path=cfg.path)
        rd3 = train.train(cfg3, "k12", max_steps=2)
        assert (rd3 / "DONE").exists() and "nll_e" not in (rd3 / "history.csv").read_text().splitlines()[0].split(",")[:3]
        res = mods["k12_compare"].run(cfg2, k12=("t_k12", "t_k12_ro"), n=8, chunk=4, draws=2, out=tmp_path, n_boot=10)
    finally:
        sys.path.remove(str(d_))
        for name in names:
            sys.modules.pop(name, None)
    assert res["n"] == 8 and set(res["nll"]) == {"before", "t_k12", "t_k12_ro"} and "rubin >=80" in res["shapes"]
    assert set(res["nll_change"]) == {"t_k12", "t_k12_ro"}


def test_geometry_frames_and_d4():
    # geometry.py (B-Oracle, 2026-12-01): a source at a known position of the Rubin stamp, turned by the image
    # augmentation, lands where geometry.augment puts it (all 8 D4 elements); feature centres of the flat8 levels;
    # the shape targets turn as spin 2 (data.aug_shape = ml.data.aug_ellipticity).
    from dp2_cutouts.deblend import geometry
    from dp2_cutouts.deblend.data import aug_shape
    from dp2_cutouts.ml.data import aug_ellipticity, aug_images
    n = 59
    c = (n - 1) // 2
    raw = np.array([[3.0, -5.0, -7.0, 2.0, 0.3, 0.5, 1.0]], np.float32)
    for k in range(4):
        for fl in (False, True):
            out = geometry.augment(raw, np.array([k]), np.array([fl]))
            for (x, y), (ox, oy) in (((3, -5), out[0, 0:2]), ((-7, 2), out[0, 2:4])):
                img = np.zeros((n, n, 1))
                img[c + y, c + x, 0] = 1.0
                r, cc = np.unravel_index(np.argmax(aug_images(img, k, fl)[..., 0]), (n, n))
                assert (cc - c, r - c) == (round(float(ox)), round(float(oy))), (k, fl)
            assert np.allclose(out[0, 4:], raw[0, 4:])
            e = np.array([[0.2, -0.1]], np.float32)
            assert np.allclose(aug_shape(e, np.array([k]), np.array([fl]))[0],
                               aug_ellipticity(0.2, -0.1, k, fl))
    cen, m = geometry.feature_centres(59, 2)
    assert m == 15 and np.allclose(cen, 2 + 4 * np.arange(15) - 29)
    cen, m = geometry.feature_centres(17, 2)
    assert m == 5 and np.allclose(cen, 4 * np.arange(5) - 8)


def _partner_table(cfg):
    # synthetic companions of the toy D2 (no copaings catalogue): every other target, 1" west and 0.4" north
    from dp2_cutouts.deblend import data, geometry
    st = data.Store(cfg.dataset_dir("d2"), ("group_id", "euclid_object_id", "euclid_dec"))
    m = st.meta
    keep = np.arange(len(m)) % 3 != 2
    dec = m["euclid_dec"].to_numpy(float)
    t = pd.DataFrame(dict(group_id=m["group_id"].astype(str), euclid_object_id=m["euclid_object_id"].astype(np.int64),
                          partner_ra=1.0 / 3600 / np.cos(np.radians(dec)), partner_dec=dec + 0.4 / 3600,
                          partner_a_e=np.linspace(2, 6, len(m)), partner_vis_mag_cat=23.5))[keep]
    t.to_parquet(geometry.partner_path(cfg), index=False)


def test_boracle_starts_as_b_and_norecon_learns_shapes(cfg, tmp_path):
    # B-Oracle and NoRecon-CFM (2026-12-01): on the toy data with a flat8 B: (1) B-Oracle reproduces B exactly at the
    # start (EMA start check: weights and outputs; start validation = B's best), its geometry reaches the loader and
    # the student, it reloads as a B (deblend.runs.B overridden) and ab_predict samples it with the true geometry;
    # (2) NoRecon-CFM trains on the valid VIS shapes only (2-D flow, B's backbone copied), logs its non-physical
    # draws, reloads in 2-D; (3) shape_compare runs on the three on the same galaxies.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import geometry, train
    from dp2_cutouts.mlconfig import MLConfig
    _partner_table(cfg)
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["B"] = dict(raw["deblend"]["B"], encoder="flat8")
    raw["deblend"]["runs"].update(B="t_bf8", boracle="t_boracle", norecon="t_norecon")
    raw["deblend"]["boracle"] = dict(train=dict(learning_rate=1e-3, warmup_frac=0.0))
    raw["deblend"]["norecon"] = dict(unphysical_batches=1, unphysical_k=4, unphysical_nfe=4)
    c2 = MLConfig(raw=raw, path=cfg.path)
    for st_ in ("rubin_vae", "k1", "k2", "B"):
        if not (train.run_dir(c2, st_) / "DONE").exists():
            train.train(c2, st_, max_steps=2)
    rb = train.run_dir(c2, "B")
    rd = train.train(c2, "boracle", max_steps=3)
    assert (rd / "DONE").exists()
    chk = json.loads((rd / "ema_start_check.json").read_text())
    assert chk["exact"] and chk["max_abs_diff_weights"] == 0.0
    start = json.loads((rd / "start_val.json").read_text())
    assert start["cfm_d2"] == pytest.approx(json.loads((rb / "best.json").read_text())["value"], rel=1e-5)
    gs = json.loads((rd / "geo_stats.json").read_text())
    assert gs["n_d2_present"] > 0 and gs["pos_scale"] > 0
    s = json.loads((rd / "run.json").read_text())["settings"]
    assert s["model"]["geometry"] and s["model"]["encoder"] == "flat8"
    hist = json.loads((rd / "history.json").read_text()) if (rd / "history.json").exists() else None
    st = train.load_student(c2, "B", rd, 4, s)
    assert hasattr(st, "geo_inputs")
    std, maps = st.geo_inputs(np.array([[1.0, 0.0, -4.0, 3.0, 0.2, 0.5, 1.0], [1.0, 0.0, -4.0, 3.0, 0.2, 0.5, 0.0]],
                                       np.float32))
    std, maps = np.asarray(std), np.asarray(maps)
    assert maps.shape == (2, 5, 5, 2) and np.all(maps[1, ..., 1] == 0) and np.all(std[1, 2:6] == 0)
    # the companion's map peaks at the feature cell nearest to (-4, 3)
    r_, c_ = np.unravel_index(np.argmax(maps[0, ..., 1]), (5, 5))
    cen, _ = geometry.feature_centres(17, 2)
    assert (abs(cen[c_] + 4) <= 2) and (abs(cen[r_] - 3) <= 2)
    _ = hist
    # NoRecon-CFM
    rn = train.train(c2, "norecon", max_steps=3)
    assert (rn / "DONE").exists()
    assert json.loads((rn / "ema_start_check.json").read_text())["exact"]
    ls = json.loads((rn / "latent_stats.json").read_text())
    assert ls["mean"] == [0.0, 0.0] and all(v > 0 for v in ls["std"]) and ls["n"] > 0
    sn = json.loads((rn / "run.json").read_text())["settings"]
    assert sn["model"]["shape_targets"] and "k1" not in json.loads((rn / "run.json").read_text())["dependencies"]
    stn = train.load_student(c2, "norecon", rn, 2, sn)
    assert stn.field.d == 2
    # evaluation: ab_predict B, ab_predict with runs.B -> the oracle (same rows), NoRecon's draws, shape_compare
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "central_shapes",
                     "audit_frugal", "shape_compare"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        kw = dict(n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=4, k_cal=3, chunk=4, students=("B",))
        mods["ab_predict"].run(c2, out=tmp_path / "b", **kw)
        c_o = MLConfig(raw=json.loads(json.dumps(raw)), path=cfg.path)
        c_o.raw["deblend"]["runs"]["B"] = "t_boracle"
        mods["ab_predict"].run(c_o, out=tmp_path / "o", rows_from=tmp_path / "b", **kw)
        co = np.load(tmp_path / "o" / "cache_d2_val.npz")
        assert "geo" in co and co["geo"].shape[1] == 7 and "cal_vis_B_e1" in co
        mods["shape_compare"].predict_norecon(c2, tmp_path / "b", tmp_path / "n", k=6, nfe=4,
                                              sets=(("d2", "val"), ("d1", "val")))
        r = mods["shape_compare"].run(c2, tmp_path / "b", tmp_path / "o", tmp_path / "n", out=tmp_path, k=3, n_boot=5,
                                      sets=(("d2", "val"), ("d1", "val")))
        assert set(r["d2_val"]["models"]) == {"B", "Oracle", "NoRecon"}
        assert "contamination" in r["d2_val"]["models"]["NoRecon"] and "cov90" in \
            r["d1_val"]["models"]["Oracle"]["coverage"]["e1"]
        assert set(r["d2_val"]["paired"]) == {"Oracle-B", "NoRecon-B"}
        # psf_eval (2026-12-02, step 2): the cached latents decoded again, every image measured with given PSFs
        # (Gaussians here), the comparisons and the two calibrations, on the toy caches
        spec = importlib.util.spec_from_file_location("psf_eval", d_ / "psf_eval.py")
        mods["psf_eval"] = importlib.util.module_from_spec(spec)
        sys.modules["psf_eval"] = mods["psf_eval"]
        for name in ("psf_benchmark",):
            sp_ = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(sp_)
            sys.modules[name] = mods[name]
            sp_.loader.exec_module(mods[name])
        spec.loader.exec_module(mods["psf_eval"])
        from dp2_cutouts.deblend import shapes as shp_
        ev = tmp_path / "psf_bench" / "eval"
        ev.mkdir(parents=True)
        keys = [(f"{a}_{b}", int(r_)) for a, b in (("d2", "val"), ("d1", "val"))
                for r_ in np.load(tmp_path / "b" / f"cache_{a}_{b}.npz")["rows"]]
        nk = len(keys)
        np.savez(ev / "psf_bands_eval.npz", dataset=np.array([k[0] for k in keys]), row=np.array([k[1] for k in keys]),
                 bands=np.array(list("ugrizy")), ok=np.ones((nk, 6), bool),
                 kernel=np.stack([np.stack([np.pad(shp_.gaussian_psf_image(1.6, 0, 0), 5)] * 6)] * nk),
                 wcs_jacobian_arcsec=np.tile(np.array([[-0.2, 0.0], [0.0, 0.2]]), (nk, 6, 1, 1)))
        np.savez(ev / "vis_psf_eval.npz", dataset=np.array([k[0] for k in keys]), row=np.array([k[1] for k in keys]),
                 ok=np.ones(nk, bool), psf=np.stack([shp_.gaussian_psf_image(0.9, 0, 0, n=21)] * nk))
        res = mods["psf_eval"].run(c2, tmp_path / "b", k_draws=2, estimators=("REGAUSS", "ngmix"), workers=1,
                                   out=tmp_path / "psf_bench", sets=(("d2", "val"), ("d1", "val")))
        assert (ev / "shapes_eval.npz").exists() and (ev / "psf_eval.json").exists()
        R = res["ngmix"]
        assert {"D1 Rubin obs vs VIS obs", "D2 teacher Rubin vs B", "D2 B vs VIS obs", "D1 K1 VIS vs VIS obs"} <= set(R)
        assert {"calibration common (teacher D1)", "calibration model (B on D1)"} <= set(R)
        z_ = np.load(ev / "shapes_eval.npz")
        assert z_["d2_val__rubin_B_ngmix"].shape[1:] == (2, 2)
        # --rubin-vae --no-students (2026-12-04): the observed Rubin image through the frozen Rubin VAE only
        mods["psf_eval"].run(c2, tmp_path / "b", k_draws=2, estimators=("ngmix",), workers=1,
                             out=tmp_path / "psf_bench", sets=(("d2", "val"), ("d1", "val")), tag="RVAE",
                             rubin_vae=True, students=False)
        zr_ = np.load(ev / "shapes_eval_RVAE.npz")
        assert zr_["d2_val__rubin_RV_ngmix"].shape[1:] == (2, 2) and "d2_val__rubin_B_ngmix" not in zr_.files
        # teacher_bands (2026-12-06): every Rubin band of the cached teachers against D1 (fluxes, colours, chi2, ngmix
        # shapes with each band's PSF); the same cache standing for two teachers
        sp_ = importlib.util.spec_from_file_location("teacher_bands", d_ / "teacher_bands.py")
        mods["teacher_bands"] = importlib.util.module_from_spec(sp_)
        sys.modules["teacher_bands"] = mods["teacher_bands"]
        sp_.loader.exec_module(mods["teacher_bands"])
        tb_ = mods["teacher_bands"].run(c2, {"K1K2": tmp_path / "b", "K1pK2p": tmp_path / "b"}, "d1", "val",
                                        psf_dir=ev, workers=1, out=tmp_path / "tb")
        assert tb_["teachers"] == ["K1K2", "K1pK2p"] and set(tb_["K1K2"]["flux"]) == set("ugrizy")
        assert set(tb_["K1K2"]["colours"]) == {"u-g", "g-r", "r-i", "i-z", "z-y"}
        assert "band_to_i" in tb_["K1K2"]["shapes"]["u"]
        ztb = np.load(tmp_path / "tb" / "teacher_bands.npz")
        assert ztb["e_K1K2"].shape[1:] == (6, 2) and np.isfinite(ztb["flux_obs"]).any()
        assert np.array_equal(ztb["flux_K1K2"], ztb["flux_K1pK2p"], equal_nan=True)
        assert (tmp_path / "tb" / "teacher_bands.png").exists() and (tmp_path / "tb" / "teacher_bands.md").exists()
        mods["teacher_bands"].run(c2, {}, out=tmp_path / "tb", analyse_only=True)
        # k2_draws (2026-12-06): K1 -> K2 draws (clean in two shards, masked with real D2 masks), the Rubin VAE
        # compatibility, the analysis and the image panels (kept apart from the measurements)
        sp_ = importlib.util.spec_from_file_location("k2_draws", d_ / "k2_draws.py")
        mods["k2_draws"] = importlib.util.module_from_spec(sp_)
        sys.modules["k2_draws"] = mods["k2_draws"]
        sp_.loader.exec_module(mods["k2_draws"])
        kd = dict(out=tmp_path / "kd", workers=1, K=6, Ks=4, Kv=2, rvae_steps=3, psf_dir=ev, chunk=4, n_panels=2)
        for sh_ in ((0, 2), (1, 2)):
            mods["k2_draws"].run(c2, tmp_path / "b", "clean", sh_, **kd)
        mods["k2_draws"].run(c2, tmp_path / "b", "masked", (0, 1), **dict(kd, rvae_steps=-1))
        zc_ = mods["k2_draws"].load_all(tmp_path / "kd", "clean")
        assert bool(zc_["_complete"]) and zc_["ng_draw"].shape[1:] == (4, 6, mods["k2_draws"].NF)
        assert zc_["F_draw"].shape[1:] == (6, 6) and zc_["chi2_rv"].shape[1:] == (6, 6)
        zm_ = mods["k2_draws"].load_all(tmp_path / "kd", "masked")
        assert np.array_equal(np.sort(zm_["rows"]), np.sort(zc_["rows"])) and "frac_flux" in zm_
        n_px = int(c2["rubin"]["stamp_px"])
        assert not any(np.ndim(v_) >= 3 and v_.shape[-2:] == (n_px, n_px) for v_ in zc_.values())   # no pixels
        kr = mods["k2_draws"].run(c2, out=tmp_path / "kd", analyse_only=True)
        assert set(kr["colours"]) == {"u-g", "g-r", "r-i", "i-z", "z-y"} and "masks" in kr and kr["rubin_vae"]
        assert (tmp_path / "kd" / "k2_draws.md").exists() and (tmp_path / "kd" / "k2_draws_summary.png").exists()
        assert list((tmp_path / "kd" / "panels").glob("panel_*.png"))
        # subpixel_check (2026-12-06): K2 before / after the two shift models, the Rubin VAE (amortised, MAP with and
        # without the prior, MAP of the corrected K2), the best shift; D1 in two shards, D2 val, then the analysis
        sp_ = importlib.util.spec_from_file_location("subpixel_check", d_ / "subpixel_check.py")
        mods["subpixel_check"] = importlib.util.module_from_spec(sp_)
        sys.modules["subpixel_check"] = mods["subpixel_check"]
        sp_.loader.exec_module(mods["subpixel_check"])
        sc_ = mods["subpixel_check"]
        for sh_ in ((0, 2), (1, 2)):
            sc_.run_part(c2, "d1", sh_, tmp_path / "sp", tmp_path / "b", K=2, workers=1, chunk=4, map_steps=3,
                         psf_dir=ev, n_panels=2)
        sc_.run_part(c2, "d2", (0, 1), tmp_path / "sp", n_d2=6, min_sep=0.0, chunk=4, n_panels=1)
        zs_ = sc_.load(tmp_path / "sp", "d1")
        assert zs_["ng_draw_euclid"].shape[1:] == (2, 6, sc_.NF) and np.isfinite(zs_["best_shift"]).all()
        assert not any(np.ndim(v_) >= 3 and v_.shape[-2:] == (n_px, n_px) for v_ in zs_.values())   # no pixels
        rs_ = sc_.run_analyse(c2, tmp_path / "sp")
        assert rs_["d1"]["n"] == len(zc_["rows"]) and "before_after" in rs_["d1"] and rs_["d2"]["n"] > 0
        assert (tmp_path / "sp" / "subpixel.md").exists() and (tmp_path / "sp" / "subpixel_regressions.png").exists()
        assert list((tmp_path / "sp" / "panels").glob("subpixel_d1_*.png"))
        # central_snr + arcelin_compare (2026-12-04, Arcelin+21 Fig. 6a): the central's S/N from the cached teacher,
        # then every series on the toy shape files (the same file standing for B, B' and DebVaderReal's draws)
        for name in ("central_snr", "arcelin_fig6", "arcelin_compare"):
            sp_ = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(sp_)
            sys.modules[name] = mods[name]
            sp_.loader.exec_module(mods[name])
        summ = mods["central_snr"].run(tmp_path / "b", out=ev, tag="T", sets=("d2_val", "d1_val"))
        cz = np.load(ev / "central_snr_T.npz")
        assert set(summ) == {"d2_val", "d1_val"} and np.isfinite(cz["d1_val__snr_teacher"]).all()
        t_, o_, w_ = np.ones((1, 4, 4)), 2 * np.ones((1, 4, 4)), np.full((1, 4, 4), 4.0)
        r_ = mods["central_snr"].snr_of(t_, o_, w_)
        assert np.isclose(r_["snr_teacher"][0], 8.0) and np.isclose(r_["flux_ratio"][0], 2.0)
        assert np.isclose(r_["snr_obs"][0], np.sqrt(16 * 16 - 16))
        import shutil
        for t_ in ("B16F", "Bp"):
            shutil.copy(ev / "shapes_eval.npz", ev / f"shapes_eval_{t_}.npz")
        za = dict(np.load(ev / "shapes_eval.npz"))
        np.savez(ev / "shapes_eval_DVR.npz", **{k.replace("rubin_B_", "rubin_A_"): v for k, v in za.items()})
        ac_ = mods["arcelin_compare"].run(ev, out=ev / "cmp", csnr=ev / "central_snr_T.npz", rubin_ref=True)
        assert {"VIS reference, S/N axis: blend", "VIS reference, S/N axis: teacher",
                "D1, Rubin obs reference, S/N axis: blend"} <= set(ac_)
        assert {"DebVaderReal (D2)", "Rubin VAE alone (D2)"} <= set(ac_["VIS reference, S/N axis: blend"])
        assert "Rubin VAE alone (D1)" in ac_["D1, Rubin obs reference, S/N axis: blend"]
        assert (ev / "cmp" / "arcelin_compare_teacher.png").exists() and (ev / "cmp" / "arcelin_compare.md").exists()
        w8 = mods["arcelin_compare"].wpct(np.array([0.0, 1.0]), np.array([1.0, 3.0]), [50])
        assert 0.5 < w8[0] <= 1.0
        # shape_proxy_check (2026-12-03): the JAX ellipticity against ngmix under latent perturbations (the toy K2
        # is untrained: only the mechanics are checked, not the verdict)
        spec = importlib.util.spec_from_file_location("shape_proxy_check", d_ / "shape_proxy_check.py")
        mods["shape_proxy_check"] = importlib.util.module_from_spec(spec)
        sys.modules["shape_proxy_check"] = mods["shape_proxy_check"]
        spec.loader.exec_module(mods["shape_proxy_check"])
        chk = mods["shape_proxy_check"].run(c2, tmp_path / "b", tmp_path / "chk.json", n=4, n_dirs=2, psf_dir=ev)
        assert {"passed", "checks", "bins", "resolution_quantiles", "trace_floor_hits"} <= set(chk)
        assert {"sign_agreement", "ratio_median", "corr", "ngmix_stability_median", "jax_jvp_vs_fd_median",
                "deriv_norm_p99", "jax_nonfinite"} <= set(chk["bins"]["all"])
        assert (tmp_path / "chk.json").exists() and chk["n_galaxies"] > 0
        # vis_psf_proxy_check (2026-12-03, K1'-Shape-PSF): the PSF-corrected VIS ellipticity with the mean PSF
        # against ngmix with the own PSF, values and derivatives through the K1 decoder (mechanics only, toy K1)
        spec = importlib.util.spec_from_file_location("vis_psf_proxy_check", d_ / "vis_psf_proxy_check.py")
        mods["vis_psf_proxy_check"] = importlib.util.module_from_spec(spec)
        sys.modules["vis_psf_proxy_check"] = mods["vis_psf_proxy_check"]
        spec.loader.exec_module(mods["vis_psf_proxy_check"])
        vchk = mods["vis_psf_proxy_check"].run(c2, tmp_path / "b", tmp_path / "vchk.json", n_values=6, n=3, n_dirs=2,
                                               min_res=-9.0, min_snr=-1e30, psf_dir=ev, workers=1,
                                               sets=(("d2", "val"), ("d1", "val")), dec_stage="k1")
        assert {"passed", "checks", "sets", "mean_psf"} <= set(vchk) and vchk["mean_psf"]["n"] > 0
        assert {"values_d2", "values_d1", "deriv_d2", "deriv_d1"} <= set(vchk["checks"])
        v2 = vchk["sets"]["d2_val"]
        assert "JAX mean PSF vs ngmix own PSF" in v2["values"]["all"] and "sign_agreement" in v2["derivatives"]["all"]
        assert {"corr_ngmix_stable", "n_ngmix_stable"} <= set(v2["derivatives"]["supervised"])
        assert (tmp_path / "vchk_pairs.npz").exists()
        # vis_raw_eval (2026-12-03, B-ES): raw VIS moments of the K1 decodings of the cached draws, paired noise
        spec = importlib.util.spec_from_file_location("vis_raw_eval", d_ / "vis_raw_eval.py")
        mods["vis_raw_eval"] = importlib.util.module_from_spec(spec)
        sys.modules["vis_raw_eval"] = mods["vis_raw_eval"]
        spec.loader.exec_module(mods["vis_raw_eval"])
        fv = mods["vis_raw_eval"].run(c2, tmp_path / "b", "T", k=2, out=tmp_path / "vr",
                                      sets=(("d2", "val"), ("d1", "val")))
        zv = np.load(fv)
        assert zv["d2_val__e_draws"].shape[1:] == (2, 2) and zv["d2_val__e_obs"].shape[1:] == (2,)
        assert zv["d1_val__e_draws_noisy"].shape == zv["d1_val__e_draws"].shape
        # fisher_info (2026-12-04): stratified selection, Sérsic fits and Fisher matrices with the given PSFs, the
        # K1-K2 latent Fisher with the partner's Sérsic marginalised, the analysis against B and NoRecon (mechanics
        # only on the toy caches: random images, two LM iterations)
        spec = importlib.util.spec_from_file_location("fisher_info", d_ / "fisher_info.py")
        mods["fisher_info"] = importlib.util.module_from_spec(spec)
        sys.modules["fisher_info"] = mods["fisher_info"]
        spec.loader.exec_module(mods["fisher_info"])
        fi = mods["fisher_info"]
        st_f = (("d2", "val"), ("d1", "val"))
        fo = tmp_path / "fisher"
        fo.mkdir()
        sel = fi.select(c2, tmp_path / "b", ev, fo, n_d2=4, n_d1=4, shapes_tag="", sets=st_f)
        assert sel["d2_val"]["selected"] > 0 and sel["d1_val"]["selected"] > 0
        fi.sersic(c2, tmp_path / "b", ev, fo, batch=4, n_iter_vis=2, n_iter=2, n_profile=2, n_iter_prof=2, sets=st_f)
        zf = np.load(fo / "sersic_d2_val.npz")
        assert zf["F6"].shape[-1] == 24 and zf["Fi"].shape[-1] == 14 and zf["F6_iso"].shape[-1] == 12
        assert zf["F_vis"].shape[-1] == 7 and zf["theta_starts"].shape[1] == 4 and zf["F6"].dtype == np.float64
        assert zf["profile_dchi2"].shape[1:] == (2, 4) and zf["poisson_slope"].shape[1] == 6
        assert np.load(fo / "sersic_d1_val.npz")["F6"].shape[-1] == 12
        # resumed after a time limit: a finished set is skipped, a partial one continues after its saved scenes
        assert not (fo / "sersic_d2_val_partial.npz").exists()
        zd1 = dict(np.load(fo / "sersic_d1_val.npz"))
        (fo / "sersic_d1_val.npz").unlink()
        np.savez(fo / "sersic_d1_val_partial.npz", **{k: v[:2] for k, v in zd1.items() if not k.startswith("profile")})
        rr = fi.sersic(c2, tmp_path / "b", ev, fo, batch=2, n_iter_vis=2, n_iter=2, n_profile=2, n_iter_prof=2,
                       sets=st_f)
        assert rr["d2_val"]["skipped"] and np.array_equal(np.load(fo / "sersic_d1_val.npz")["idx"], zd1["idx"])
        fi.latent(c2, tmp_path / "b", ev, fo, batch=4, sets=st_f)
        zl = np.load(fo / "latent_d2_val.npz")
        dl = int(raw["deblend"]["latent_dim"])
        assert zl["F_R"].shape[1:] == (dl, dl) and zl["F_Rp"].shape[1:] == (dl, 12) and zl["G_K2"].shape[1:] == (2, dl)
        assert np.all(np.isfinite(zl["F_V"])) and np.allclose(zl["F_R"], np.swapaxes(zl["F_R"], 1, 2), rtol=1e-6)
        rep = fi.analyse(c2, tmp_path / "b", ev, fo, shapes_tag="", norecon=tmp_path / "n", sets=st_f, min_n=2)
        R2 = rep["sets"]["d2_val"]
        assert "sigma_unknown6" in R2["strata"]["all"] and "D_blend_6" in R2["strata"]["all"] and "latent" in R2
        assert "B_error_over_expected" in R2["latent"] and (fo / "fisher_report.md").exists()
        # fisher_info vispt + fisher_vispt (2026-12-04): no new fit, the VIS point's chi2 and isolated Fisher, the
        # latent with the partner at its VIS point, the analysis (bounds, Laplace, Van Trees, generalised eigen-analysis)
        rv = fi.vispt(c2, tmp_path / "b", ev, fo, batch=4, sets=st_f)
        zv_ = np.load(fo / "vispt_d2_val.npz")
        assert zv_["F6_iso_vispt"].shape[1:] == (12, 12) and zv_["Fi_iso_vispt"].shape[1:] == (7, 7)
        assert zv_["chi2_band_vispt"].shape[1] == 6 and np.all(zv_["npix_src"] <= zv_["npix_band"])
        assert np.all(zv_["chi2_band_mle"].sum(1) <= zv_["chi2_band_vispt"].sum(1) * (1 + 1e-6))
        assert np.array_equal(zv_["rows"], zf["rows"]) and rv["d1_val"]["n"] > 0
        fi.latent(c2, tmp_path / "b", ev, fo, batch=4, sets=(("d2", "val"),), partner="theta_vispt", tag="_vispt")
        assert np.load(fo / "latent_vispt_d2_val.npz")["F_Rp"].shape[1:] == (dl, 12)
        spec = importlib.util.spec_from_file_location("fisher_vispt", d_ / "fisher_vispt.py")
        mods["fisher_vispt"] = importlib.util.module_from_spec(spec)
        sys.modules["fisher_vispt"] = mods["fisher_vispt"]
        spec.loader.exec_module(mods["fisher_vispt"])
        rvp = mods["fisher_vispt"].run(fo, shapes=ev / "shapes_eval.npz", out=tmp_path / "fv",
                                       sets=("d2_val", "d1_val"), min_n=2)
        V2 = rvp["sets"]["d2_val"]
        assert V2["has_vispt"] and "dchi2_vispt_minus_mle" in V2["model"]["all"]
        assert {"unknown", "known", "isolated"} <= set(V2["bounds"]["all"]) and "van_trees" in V2["bounds"]["all"]["known"]
        assert V2["latent"]["partner_at"] == "VIS point" and "rms_expected_shift_optimal" in V2["latent"]["strata"][
            "all"]["G_K2"] and (tmp_path / "fv" / "fisher_vispt.md").exists()
        # hf_targets analyse (2026-12-04, Anna: Hugging Face targets vs our stamps): a fake Hugging Face plane made of
        # a stored D1 stamp padded beyond our stamp (identical pixels expected) and an absent object (our cutout)
        spec = importlib.util.spec_from_file_location("hf_targets", d_ / "hf_targets.py")
        mods["hf_targets"] = importlib.util.module_from_spec(spec)
        sys.modules["hf_targets"] = mods["hf_targets"]
        spec.loader.exec_module(mods["hf_targets"])
        import pandas as pd
        from dp2_cutouts.pairs.store import Store
        st1 = Store(c2.dataset_dir("d1"), ("object_id",))
        j1 = 0                                 # the toy D1 has no Euclid id: found by its Rubin object id
        e0, l0 = 999, int(st1.meta["object_id"].iloc[j1])
        ids_ = pd.DataFrame(dict(index=[1, 2], euclid_id=[e0, 12345], euclid_ra_deg=[0.0, 0.0], euclid_dec_deg=[0.0, 0.0],
                                 lsst_id=[l0, 678], lsst_ra_deg=[0.0, 0.0], lsst_dec_deg=[0.0, 0.0],
                                 euclid_vis_r50_arcsec=[1.0, 1.5]))
        ho = tmp_path / "hf"
        ho.mkdir()
        fl_ = np.pad(st1.take("euclid_flux", [j1])[0, ..., 0], 20)
        iv_ = np.pad(st1.take("euclid_ivar", [j1])[0, ..., 0], 20)
        ok_ = np.pad(~st1.take("euclid_mask", [j1])[0, ..., 0], 20)
        np.savez(ho / "hf_raw.npz", euclid_id=ids_["euclid_id"].to_numpy(), found=np.array([True, True]),
                 t0_flux=fl_, t0_ivar=iv_, t0_mmu_mask=ok_, t0_scale=np.float64(0.1),
                 t1_flux=fl_[::-1].copy(), t1_ivar=iv_, t1_mmu_mask=ok_, t1_scale=np.float64(0.1))
        rh = mods["hf_targets"].analyse(c2, ids_, ho, k1d="none")
        t0_, t1_ = rh["targets"]
        assert t0_["location"]["d1"] and t0_["checks"]["hf_vs_stored"]["identical_fraction"] == 1.0
        assert t0_["checks"]["truncation"]["native_px"] > fl_.shape[0] - 41 and "percentile_in" in t0_
        assert t1_["our_source"].startswith("not in D1") and (ho / "hf_targets.png").exists()
        assert (ho / "hf_targets_dist.png").exists() and (ho / "hf_targets.md").exists()
        # psf_eval --redecode-teacher and k2_recon_eval (2026-12-03, K2'-Shape / -Moments): the teacher decoded again
        res_r = mods["psf_eval"].run(c2, tmp_path / "b", k_draws=2, estimators=("ngmix",), workers=1,
                                     out=tmp_path / "psf_bench", sets=(("d2", "val"), ("d1", "val")), tag="R",
                                     redecode=True)
        assert "D1 teacher Rubin vs Rubin obs" in res_r["ngmix"] and (ev / "psf_eval_R.json").exists()
        spec = importlib.util.spec_from_file_location("k2_recon_eval", d_ / "k2_recon_eval.py")
        mods["k2_recon_eval"] = importlib.util.module_from_spec(spec)
        sys.modules["k2_recon_eval"] = mods["k2_recon_eval"]
        spec.loader.exec_module(mods["k2_recon_eval"])
        rr = mods["k2_recon_eval"].run(c2, tmp_path / "b", "R", k=2, out=tmp_path / "rec",
                                       sets=(("d1", "val"), ("d2", "val")))
        assert {"chi2_all", "flux_ratio", "size_ratio"} <= set(rr["d1_val"]) and "b_flux_ratio" in rr["d2_val"]
        # shape_thresholds (2026-12-02): cumulative S/N_i cuts on the same caches; at threshold 0 it is shape_compare
        spec = importlib.util.spec_from_file_location("shape_thresholds", d_ / "shape_thresholds.py")
        mods["shape_thresholds"] = importlib.util.module_from_spec(spec)
        sys.modules["shape_thresholds"] = mods["shape_thresholds"]
        spec.loader.exec_module(mods["shape_thresholds"])
        rt = mods["shape_thresholds"].run(c2, tmp_path / "b", tmp_path / "o", tmp_path / "n",
                                          extra=[("B2", tmp_path / "b", "B")], snr=(0, 70), k=3, out=tmp_path,
                                          sets=(("d2", "val"), ("d1", "val")))
        t0 = rt["d2_val"][">=0"]
        assert t0["share"] == 1.0 and set(t0["models"]) == {"B", "Oracle", "B2", "NoRecon"}
        assert t0["models"]["NoRecon"]["e1"] == r["d2_val"]["models"]["NoRecon"]["all"]["e1"]
        assert rt["d1_val"][">=70"]["n"] <= rt["d1_val"][">=0"]["n"]
        assert (tmp_path / "shape_compare" / "shape_thresholds.json").exists()
        # shape_calibration (2026-12-02): S/N-binned calibration, cross-validated and D1 -> D2, figures
        spec = importlib.util.spec_from_file_location("shape_calibration", d_ / "shape_calibration.py")
        mods["shape_calibration"] = importlib.util.module_from_spec(spec)
        sys.modules["shape_calibration"] = mods["shape_calibration"]
        spec.loader.exec_module(mods["shape_calibration"])
        sca = mods["shape_calibration"]
        y_ = np.random.default_rng(1).uniform(-0.5, 0.5, (400, 2))
        s_ = np.random.default_rng(2).uniform(0, 100, 400)
        e_ = 0.6 * y_ + 0.02 + np.where(s_[:, None] > 50, 0.3 * y_, 0.0)        # m -0.4 / -0.1 by S/N, c 0.02
        ec = sca.cross_calibrate(e_, y_, s_, (0, 50, 1e9), 4, np.random.default_rng(0))
        assert all(abs(sca.fit_mc(ec[:, j], y_[:, j])[0]) < 1e-6 for j in (0, 1))
        rc_ = sca.run(c2, tmp_path / "b", tmp_path / "o", tmp_path / "n", k=3, out=tmp_path, folds=2, n_boot=5,
                      cal_edges=(0, 1e9), sets=(("d2", "val"), ("d1", "val")))
        assert set(rc_["sets"]["d2_val"]["models"]) == {"B", "Oracle", "NoRecon"} and "transfer_d1_to_d2" in rc_
        assert (tmp_path / "shape_compare" / "figures" / "shape_pred_vs_ref_d2_val_calibrated.png").exists()
        # shape_gallery (2026-12-02): rows picked from the cache, no cut on the toy data
        spec = importlib.util.spec_from_file_location("shape_gallery", d_ / "shape_gallery.py")
        mods["shape_gallery"] = importlib.util.module_from_spec(spec)
        sys.modules["shape_gallery"] = mods["shape_gallery"]
        spec.loader.exec_module(mods["shape_gallery"])
        sg = mods["shape_gallery"]
        pg = sg.run(tmp_path / "b", "val", n=3, min_snr=0, max_q=1.0, max_err=1.0, out=tmp_path / "gallery.pdf")
        assert pg is not None and pg.exists() and pg.with_suffix(".png").exists()
        assert abs(sg.axis_ratio(0.6, 0.0) - 0.5) < 1e-9
        res = np.array([[10.0, 10.0, 9.0], [30.0, 30.0, 8.0], [5.0, 40.0, 30.0], [40.0, 5.0, 6.0]])
        cl = sg.classify(res, np.array([[10.5, 10.0, 20.0]]), lambda xy: abs(xy[0] - 30.5) < 3, 0.5, 3.0, 5.0)
        assert [q for _, _, q in cl] == ["euclid", "unconf_high", "unconf_low"]     # (10, 10) matches the blend: not new
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_dvreal_pseudo_targets_frames_and_training(cfg, tmp_path):
    # DebVAder-Real (2026-12-01): (1) frames: moving the D2 weights into K2's frame commutes with D4 (shift by the
    # turned rc_offset) and inverts ab_common.to_rc_frame; (2) the pseudo-targets are the mean of the decoded images of
    # M posterior draws (not the decoding of the mean), cached per split with their rows; (3) training: A's student,
    # deterministic, its latent de-standardised before K2 (start check), K2 frozen, 25 / 75 batches, the two NLL
    # tracked apart; (4) it reloads as a deterministic A and ab_predict / ab_eval / b2_compare run on it.
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import pseudo, train
    from dp2_cutouts.deblend.data import _apply_aug, offset_features
    from dp2_cutouts.mlconfig import MLConfig
    rng = np.random.default_rng(0)
    a = rng.random((3, 17, 17, 2)).astype(np.float32)
    rc = np.array([[3.0, -2.0], [0.0, 4.0], [-1.0, 0.0]])
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "inspect"))
    import ab_common as ac
    for k in range(4):
        for fl in (False, True):
            ks, fs = np.full(3, k), np.full(3, fl)
            left = _apply_aug(pseudo.to_k2_frame(a, rc), ks, fs)
            right = pseudo.to_k2_frame(_apply_aug(a, ks, fs), offset_features(rc, ks, fs))
            assert np.array_equal(left, right), (k, fl)
    back = ac.to_rc_frame(pseudo.to_k2_frame(a, rc), rc[:, 0], rc[:, 1])
    inner = (slice(4, -4), slice(4, -4))
    assert np.array_equal(back[:, inner[0], inner[1]], a[:, inner[0], inner[1]])
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"].update(dvreal="t_dvreal")
    raw["deblend"]["dvreal"] = dict(pseudo_draws=4, d1_batch_size=2, train=dict(batch_size=4))
    c2 = MLConfig(raw=raw, path=cfg.path)
    for st_ in ("k1", "k2", "A"):
        if not (train.run_dir(c2, st_) / "DONE").exists():
            train.train(c2, st_, max_steps=2)
    info = pseudo.build(c2, train.run_dir(c2, "k1"), train.run_dir(c2, "k2"), M=4, chunk=4)
    assert info["train"]["n"] > 0 and info["val"]["n"] > 0
    # the cached target is the mean of the decoded draws: different from the decoding of the posterior mean
    pc = pseudo.PseudoCache(c2, "val", 4)
    rows = np.load(pseudo.paths(c2, "val", 4)[1])
    t = pc.take(rows[:2])
    assert t.shape[1:] == (17, 17, 6) and np.all(np.isfinite(t))
    enc = train.load_k1_encoder(c2, train.run_dir(c2, "k1"), 4)
    dec = train.load_decoder(train.run_dir(c2, "k2") / "decoder_best.weights.h5", 17, 6, 4, c2)
    pc.check(enc, dec)
    rd = train.train(c2, "dvreal", max_steps=3)
    assert (rd / "DONE").exists()
    assert json.loads((rd / "destandardisation_check.json").read_text())["ok"]
    assert json.loads((rd / "frozen_check.json").read_text())["unchanged"]
    s = json.loads((rd / "run.json").read_text())["settings"]
    assert s["model"]["dropout"] == 0.0 and s["pseudo_targets"]["train"]["M"] == 4
    st = train.load_student(c2, "A", rd, 4, s)
    x = np.asarray(rng.random((2, 17, 17, 6)), np.float32)
    c0 = np.zeros((2, 18), np.float32)
    import keras
    dr = np.asarray(st.sample(x, c0, 3, keras.random.SeedGenerator(0)))
    assert np.allclose(dr[:, 0], dr[:, 1]) and np.allclose(dr[:, 0], np.asarray(st(x, cond=c0)), atol=1e-6)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    mods = {}
    try:
        for name in ("plot_k1_ellipticity", "flat8_limits", "ab_common", "ab_predict", "central_shapes",
                     "audit_frugal", "b2_compare", "ab_eval"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        kw = dict(n_d2=6, n_d1=6, d2_splits=("val",), d1_split="val", k=2, k_cal=2, chunk=4, students=("A",))
        mods["ab_predict"].run(c2, out=tmp_path / "a", **kw)
        c_d = MLConfig(raw=json.loads(json.dumps(raw)), path=cfg.path)
        c_d.raw["deblend"]["runs"]["A"] = "t_dvreal"
        mods["ab_predict"].run(c_d, out=tmp_path / "dv", rows_from=tmp_path / "a", **kw)
        r = mods["b2_compare"].run(c2, b=tmp_path / "a", b2=tmp_path / "dv", out=tmp_path / "cmp", n_boot=5,
                                   d2_split="val", d1_split="val", student="A")
        assert r["student"] == "A"
        ev = mods["ab_eval"].run(c_d, sets=("d2_val", "d1_val"), n_gallery=2, out=tmp_path / "dv")
        assert set(ev["d1_val"]["rubin"]) == {"teacher", "A"} and len(ev["d1_val"]["rubin"]["A"]["flux_bias_per_band"]) == 6
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_fourier_shift_and_subpixel_models(cfg):
    # pseudo_gt.fourier_shift (2026-12-06): light moves by +dx columns / +dy rows, the flux is kept, the inverse shift
    # gives the image back; subpixel_shift: "rubin" = the sub-pixel position (+ the astrometric offset on D1),
    # "frame" = data.frame_offset_raw in Rubin pixels
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend import pseudo_gt as pg
    from dp2_cutouts.pairs.common import RUBIN_SCALE
    n = 31
    yy, xx = np.indices((n, n))
    g = lambda x0, y0: np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.8 ** 2))  # noqa: E731
    a = np.stack([g(15, 15), g(14.5, 15.2)], -1)[None].astype(np.float32)
    b = pg.fourier_shift(np.repeat(a, 2, 0), [0.3, -0.45], [-0.2, 0.0])
    for k_, (dx, dy) in enumerate(((0.3, -0.2), (-0.45, 0.0))):
        ref = np.stack([g(15 + dx, 15 + dy), g(14.5 + dx, 15.2 + dy)], -1)
        assert np.abs(b[k_] - ref).max() < 2e-3 * ref.max()
        assert np.allclose(b[k_].sum((0, 1)), a[0].sum((0, 1)), rtol=1e-4)
    back = pg.fourier_shift(b[:1], -0.3, 0.2)
    assert np.abs(back - a).max() < 1e-4
    assert np.array_equal(pg.fourier_shift(a, 0.0, 0.0), a) or np.abs(pg.fourier_shift(a, 0.0, 0.0) - a).max() < 1e-6
    meta = pd.DataFrame(dict(rubin_subpixel_dx=[0.3, -0.1], rubin_subpixel_dy=[-0.2, 0.4],
                             euclid_subpixel_dx=[0.1, 0.2], euclid_subpixel_dy=[-0.3, 0.0],
                             astrometric_west_arcsec=[0.02, -0.01], astrometric_north_arcsec=[0.0, 0.03],
                             rc_offset_x_px=[1.0, 0.0], rc_offset_y_px=[0.0, -2.0]))
    rows = np.array([0, 1])
    rs, vs = float(RUBIN_SCALE), float(cfg["euclid"]["pixel_scale"])
    assert np.allclose(pg.subpixel_shift(cfg, meta, rows, "none", "d2"), 0)
    assert np.allclose(pg.subpixel_shift(cfg, meta, rows, "rubin", "d2"), [[0.3, -0.2], [-0.1, 0.4]], atol=1e-6)
    r1 = pg.subpixel_shift(cfg, meta, rows, "rubin", "d1")
    assert np.allclose(r1[:, 0], [0.3 + 0.02 / rs, -0.1 - 0.01 / rs], atol=1e-5)
    f2 = pg.subpixel_shift(cfg, meta, rows, "frame", "d2")
    assert np.allclose(f2, data.frame_offset_raw(meta, cfg, "d2", centering="euclid") * vs / rs, atol=1e-6)
    assert np.allclose(f2[:, 0], [0.3 - 0.1 * vs / rs, -0.1 - 0.2 * vs / rs], atol=1e-5)    # rc_offset not used


def test_pseudo_gt_generation_and_gaussian_debvader(cfg, monkeypatch, tmp_path):
    # Gaussian DebVAder (2026-12-06): (1) pseudo-GT Option K: N draws kept apart, the eps rule and the re-decoding
    # checked, resumable (a second call does nothing), other settings on the same tag refused; the reader gives one
    # draw per row; (2) Option R in two shards, MAP fit, images of val only; (3) the dvg stage trains with each loss
    # (latent analytic and image on K, both with D1 replay and latent on R), the decoder frozen, the monitor written,
    # the encoder starting as the Rubin VAE's (Option R).
    from pathlib import Path

    from dp2_cutouts.deblend import pseudo_gt as pg
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    c2 = MLConfig(raw=raw, path=cfg.path)
    for st_ in ("k1", "k2", "rubin_vae"):
        if not (train.run_dir(c2, st_) / "DONE").exists():
            train.train(c2, st_, max_steps=2)
    k1, k2, rv = (train.run_dir(c2, k) for k in ("k1", "k2", "rubin_vae"))
    info = pg.generate(c2, k1, k2, option="K", N=3, chunk=4, block=8, tag="tK")
    for i in info.values():
        assert i["complete"] and i["checks"]["redecode_ok"] and i["checks"]["eps_rule_ok"], i
        assert i["checks"]["rows_in_other_splits"] == 0
    pg.generate(c2, k1, k2, option="K", N=3, chunk=4, block=8, tag="tK")
    # the baseline's pseudo-GT (2026-12-06 evening): K2 images moved by the "rubin" sub-pixel shift, every split
    monkeypatch.setenv("DP2_WANDB", "1")
    monkeypatch.setenv("DP2_WANDB_IMAGES", "1")
    monkeypatch.setenv("DP2_WANDB_LIB", str(Path.home() / "wbtest" / "lib"))
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wb"))
    (tmp_path / "wb").mkdir()
    for i in pg.generate(c2, k1, k2, option="K", N=4, chunk=4, block=8, tag="tKs", subpixel="rubin").values():
        ch = i["checks"]
        assert i["complete"] and ch["redecode_ok"] and i["subpixel"] == "rubin", i
        assert ch["shift_matches_mode"] and ch.get("rc_offset_integer", True) and ch["shift_abs_max_px"] <= 0.5 + 1e-6
    rs_ = pg.PseudoGT(c2, "tKs", "val")
    assert np.abs(rs_.take(rs_.rows[:2], [0, 1])["img"]).sum() > 0 and np.isfinite(rs_.frac_ap).all()
    assert len(rs_.eligible(0.15)) <= len(rs_.rows) and len(rs_.eligible(None)) == len(rs_.rows)
    pdir_ = next((pg.root(c2) / "tKs" / "val").glob("part_*"))
    man_ = pd.read_parquet(pdir_ / "manifest.parquet")
    assert {"masked_vis_pix_frac_ap", "shift_x_px", "draw_seeds", "euclid_original_key"} <= set(man_.columns)
    assert list((pdir_ / "panels").glob("panel_*.png"))
    with pytest.raises(RuntimeError):
        pg.generate(c2, k1, k2, option="K", N=4, chunk=4, block=8, tag="tK")
    r = pg.PseudoGT(c2, "tK", "val")
    rows = r.rows[:3]
    a, b = r.take(rows, [0, 1, 2]), r.take(rows, [1, 1, 1])
    assert a["img"].shape[1:] == (17, 17, 6) and not np.allclose(a["img"][0], b["img"][0])
    assert np.allclose(a["img"][1], b["img"][1]) and np.allclose(a["post"], b["post"])
    man = pd.read_parquet(next((pg.root(c2) / "tK" / "val").glob("part_*")) / "manifest.parquet")
    assert len(man) == r.info["n"] and man["masked_vis_flux_frac"].between(0, 1).all()
    for k in range(2):
        pg.generate(c2, k1, k2, rv, option="R", N=2, chunk=4, block=4, map_steps=5, shard=(k, 2), tag="tR",
                    images="val")
    rr, rt = pg.PseudoGT(c2, "tR", "val"), pg.PseudoGT(c2, "tR", "train")
    assert rr.info["parts"] == 2 and rr.has_images and not rt.has_images
    assert "map_chi2_quantiles" in rr.info["checks"]
    runs = (("tK", "latent", dict(analytic=True)), ("tK", "image", {}),
            ("tR", "both", dict(weight_d1=0.25, d1_batch_size=2)), ("tR", "latent", {}))
    for tag, loss, extra in runs:
        raw3 = json.loads(json.dumps(cfg.raw))
        raw3["deblend"]["runs"]["dvg"] = f"t_dvg_{tag}_{loss}"
        raw3["deblend"]["dvg"] = dict(pseudo_gt_tag=tag, loss=loss, monitor_batches=2, train=dict(batch_size=4),
                                      **extra)
        c3 = MLConfig(raw=raw3, path=cfg.path)
        rd = train.train(c3, "dvg", max_steps=3)
        assert (rd / "DONE").exists(), (tag, loss)
        assert json.loads((rd / "frozen_check.json").read_text())["unchanged"]
        mon = [json.loads(s_) for s_ in (rd / "dvg_monitor.jsonl").read_text().splitlines()]
        assert mon and np.isfinite(mon[-1]["sigma_median"])
        s = json.loads((rd / "run.json").read_text())["settings"]
        assert s["model"]["option"] == tag[1] and s["model"]["augment_d2"] == (loss == "image")
        h = pd.read_csv(rd / "history.csv")
        assert np.isfinite(h["val_total_loss"]).all()
        if tag == "tR":
            assert (rd / "start_val.json").exists() and s["model"]["init"] == "rubin_vae"
        else:
            assert "kl_teacher_d2" in h and s["model"]["init"] == "trunk"
    # the baseline (2026-12-06 evening, Anna): K2 image targets, the frozen Rubin VAE decoder, the encoder from the
    # Rubin VAE's, image loss, eligibility cut; panels (six bands + RGB) written and logged to W&B (offline) from
    # the start
    raw3 = json.loads(json.dumps(cfg.raw))
    raw3["deblend"]["runs"]["dvg"] = "t_dvg_base"
    raw3["deblend"]["dvg"] = dict(pseudo_gt_tag="tKs", loss="image", decoder="rubin_vae", init="rubin_vae",
                                  max_masked_ap_frac=0.15, monitor_batches=2, panel_every=1, panel_fixed=2,
                                  panel_random=1, train=dict(batch_size=4, epochs=2))
    c3 = MLConfig(raw=raw3, path=cfg.path)
    with pytest.raises(RuntimeError):            # the stored latents are not the Rubin VAE's: no latent loss
        c4 = MLConfig(raw=json.loads(json.dumps(raw3)), path=cfg.path)
        c4.raw["deblend"]["dvg"]["loss"] = "latent"
        c4.raw["deblend"]["runs"]["dvg"] = "t_dvg_base_latent"
        train.train(c4, "dvg", max_steps=2)
    rd = train.train(c3, "dvg", max_steps=6)
    assert (rd / "DONE").exists() and json.loads((rd / "frozen_check.json").read_text())["unchanged"]
    s = json.loads((rd / "run.json").read_text())["settings"]
    assert s["model"]["decoder"] == "rubin_vae" and not s["model"]["latent_targets_valid"]
    assert s["model"]["init"] == "rubin_vae" and s["eligibility"]["val"]["eligible"] > 0
    h = pd.read_csv(rd / "history.csv")
    assert "znll_d2" not in h and "kl_teacher_d2" not in h and np.isfinite(h["val_nll_d2"]).all()
    assert any(c.startswith("grad_norm") for c in h.columns)
    assert len(list((rd / "panels").glob("val_fixed_*.png"))) == 2 and list((rd / "panels").glob("train_random_*.png"))
    media = list((tmp_path / "wb").rglob("media/images/**/*.png"))
    assert any("dvg_panels" in str(p_) for p_ in media) and any("panels" in str(p_) for p_ in media), media[:5]
    # post-training evaluation (2026-12-06): ab_predict cache (no student), psf_eval --dvg --pseudo-gt with a PSF
    # suffix, dvg_eval measure + analyse (references apart), on the toy val split standing for the holdout
    import importlib.util
    import sys
    _partner_table(c3)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "teacher_bands", "psf_benchmark", "psf_eval", "k2_draws", "ab_predict",
                     "dvg_eval", "dvg_debug"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        cache = tmp_path / "ev_cache"
        mods["ab_predict"].run(c3, n_d2=6, n_d1=5, d2_splits=("val",), d1_split="val", k=2, k_cal=1, chunk=4,
                               students=(), out=cache)
        from dp2_cutouts.deblend import shapes as shp_
        pbd = tmp_path / "psf_bench"
        ev = pbd / "eval"
        ev.mkdir(parents=True)
        # (psf_benchmark export-eval --sets / --suffix needs the tract positions, absent from the toy metadata)
        keys = [(f"{a}_{b}", int(r_)) for a, b in (("d2", "val"), ("d1", "val"))
                for r_ in np.load(cache / f"cache_{a}_{b}.npz")["rows"]]
        nk = len(keys)
        np.savez(ev / "psf_bands_eval_ho.npz", dataset=np.array([k[0] for k in keys]),
                 row=np.array([k[1] for k in keys]), bands=np.array(list("ugrizy")), ok=np.ones((nk, 6), bool),
                 kernel=np.stack([np.stack([np.pad(shp_.gaussian_psf_image(1.6, 0, 0), 5)] * 6)] * nk),
                 wcs_jacobian_arcsec=np.tile(np.array([[-0.2, 0.0], [0.0, 0.2]]), (nk, 6, 1, 1)))
        np.savez(ev / "vis_psf_eval_ho.npz", dataset=np.array([k[0] for k in keys]),
                 row=np.array([k[1] for k in keys]), ok=np.ones(nk, bool),
                 psf=np.stack([shp_.gaussian_psf_image(0.9, 0, 0, n=21)] * nk))
        res = mods["psf_eval"].run(c3, cache, k_draws=3, estimators=("ngmix",), workers=1, out=pbd,
                                   sets=(("d2", "val"), ("d1", "val")), tag="DVG", students=False, dvg=True,
                                   pgt="tKs", psf_suffix="ho")
        z_ = np.load(ev / "shapes_eval_DVG.npz")
        assert z_["d2_val__rubin_DVG_ngmix"].shape[1:] == (3, 2) and z_["d2_val__rubin_DVGmu_ngmix"].shape[1:] == (2,)
        assert z_["d2_val__rubin_PG_ngmix"].shape[1:] == (3, 2) and np.isfinite(z_["d2_val__rubin_PG_ngmix"]).any()
        assert "d1_val__rubin_PG_ngmix" not in z_.files and np.isfinite(z_["d1_val__dvg_lv"]).all()
        # the evaluation's posterior is the training model's: the encoder of best weights read by the validation
        # loader of the stage (pseudo-GT, K2-frame weights) on the same rows gives the same mu
        from dp2_cutouts.deblend import data as data_
        from dp2_cutouts.deblend import evaluate as ev_
        rows_ = np.load(cache / "cache_d2_val.npz")["rows"]
        enc_ = mods["psf_eval"].load_dvg(c3)[0]
        vl = data_.D2Batches(c3, "val", 64, False, 0, indices=rows_, fields=("blend", "euclid"),
                             pseudo_gt=pg.PseudoGT(c3, "tKs", "val"))
        xb, _ = vl[0]
        mu_tr = ev_.Campaign(c3, students=False).post(enc_, xb["x_in"], cond=xb.get("x_psf"), w=xb.get("x_w"))[0]
        mu_ev = z_["d2_val__dvg_mu"]
        pos_ = {int(r_): i for i, r_ in enumerate(np.asarray(vl.rows(0), int))}
        mu_tr = mu_tr[[pos_[int(r_)] for r_ in rows_]]
        assert np.corrcoef(mu_tr.ravel(), mu_ev.ravel())[0, 1] > 0.99, (mu_tr[:2], mu_ev[:2])
        # bug hunt (2026-12-07): evaluation vs stage loaders, augmented training loader, K2 frame, adaptive moments
        dd_ = mods["dvg_debug"].run(c3, "tKs", n_val=8, n_train=8, out=tmp_path / "dbg", bs=4)
        assert dd_["val"]["mu_eval_vs_stage_loader_max_abs"]["max"] < 1e-4
        assert np.isfinite(dd_["val"]["chi2_per_pixel_vs_fixed_draw"]["median"])
        assert dd_["train"]["n"] > 0 and dd_["train"]["by_d4_element"] is not None
        assert (tmp_path / "dbg" / "dvg_debug.json").exists()
        R = res["ngmix"]
        assert {"D2 DVG vs VIS obs", "D1 DVG vs Rubin obs", "D2 [generated] PG mean vs DVG",
                "calibration model (DVG on D1)"} <= set(R)
        out = tmp_path / "dvg_eval"
        for dset in ("d2", "d1"):
            for k in range(2):
                mods["dvg_eval"].measure(c3, cache, dset, "val", out, psf_suffix="ho", pgt="tKs", K=4, Ks=2, Kp=2,
                                         workers=1, chunk=4, shard=(k, 2), psf_bench=pbd)
        r = mods["dvg_eval"].analyse(out, shapes=ev / "shapes_eval_DVG.npz", norecon=None)
        m2, m1 = r["measures"]["d2_val"], r["measures"]["d1_val"]
        assert "generated: pseudo-GT mean" in m2 and "independent: observed isolated Rubin" in m1
        assert "independent: observed isolated Rubin" not in m2 and "generated: pseudo-GT mean" not in m1
        assert np.isfinite(m1["independent: observed isolated Rubin"]["flux"]["i"]["mean image"]["all"]["median"])
        assert "difficulty" in m2 and "sep_over_fwhm" in m2["difficulty"]
        assert {"B (DVG) mean of draws", "pseudo-GT mean [generated]"} <= set(r["shapes"]["D2"]["models"])
        assert "calibrated" in r["shapes"]["D2"]["models"]["B (DVG) mean of draws"]
        assert (out / "dvg_eval.md").exists() and list(out.glob("shapes_vs_snr_D2_*.png"))
        assert (out / "photometry_d2_val.png").exists() and (out / "difficulty.png").exists()
    finally:
        for name in mods:
            sys.modules.pop(name, None)
        if str(d_) in sys.path:
            sys.path.remove(str(d_))


def test_hrvae_masks_check_runs(cfg, tmp_path):
    # HR-VAE step 0 (2026-12-01): central / residual Euclid targets from the existing D2 arrays, statistics and figures
    import importlib.util
    import sys
    from pathlib import Path
    _partner_table(cfg)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "hrvae_masks_check"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        s = mods["hrvae_masks_check"].run(cfg, "val", n_fig=3, out=tmp_path)
        assert s["n"] > 0 and "all" in s and "d1" in s and (tmp_path / "figures" / "hrvae_targets_val.png").exists()
        assert 0 <= s["all"]["frac_Mr"]["median"] <= 1
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_hrvae_contamination_profiles(cfg, tmp_path):
    # HR-VAE step 0b (2026-12-01): elliptical profiles recover the central flux falling in the companion's mask and the
    # companion's wings left outside it, on two noiseless Gaussian galaxies (exact sums known), and run on the toy D2
    import importlib.util
    import sys
    from pathlib import Path
    _partner_table(cfg)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "hrvae_masks_check", "hrvae_contamination"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        hc = mods["hrvae_contamination"]
        n = 119
        yy, xx = np.indices((n, n))
        c0, p0 = (59.0, 59.0), (71.0, 59.0)
        C = 100 * np.exp(-(((xx - c0[0]) / 4.0) ** 2 + ((yy - c0[1]) / 2.5) ** 2) / 2)
        P = 60 * np.exp(-np.hypot(xx - p0[0], yy - p0[1]) / 1.5)          # exponential disc (galaxy-like wings)
        fill = np.hypot(xx - p0[0], yy - p0[1]) <= 5.0
        o = hc.analyse_one(C + P, fill, np.zeros((n, n), bool), c0, p0)
        assert o["frac_central_in_Mr"] == pytest.approx(C[fill].sum() / C.sum(), abs=0.01)
        # the companion's wings beyond its segment come from an exponential extrapolation: conservative (higher)
        exp_left = P[~fill].sum() / P.sum()
        assert exp_left <= o["companion_left_in_Mc"] <= 1.4 * exp_left
        assert o["central_rel_segment"] == pytest.approx(C[fill].sum() / (C + P)[fill].sum(), abs=0.02)
        # exclusion bands: wider bands keep fewer pixels and less central light in M_r
        assert o["r0_central_rel_segment"] >= o["r1_central_rel_segment"] >= o["r2_central_rel_segment"]
        assert o["c0_valid_kept"] >= o["c2_valid_kept"] >= o["c4_valid_kept"]
        assert o["c0_companion_rel_central"] >= o["c2_companion_rel_central"] >= o["c4_companion_rel_central"]
        # a 5-px segment eroded by 4 (3x3 steps) is emptied: reported, not hidden
        assert o["r4_segment_empty"] == 1.0 and o["r4_companion_unsupervised"] == 1.0
        s = hc.run(cfg, "val", out=tmp_path)
        assert s["n"] > 0 and "separation" in s["by"] and "companion_size" in s["bands"]["by"]
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_hrvae_stage1a_targets_gradients_overfit(cfg, tmp_path):
    # HR-VAE Stage 1A (2026-12-01): (1) targets: M_c / M_r exclusion bands, weights 0 outside the masks, sky blocks in
    # the excluded target pixels (never weighted), D1 residual target 0; (2) gradient audit: the scene NLL reaches the
    # four groups, the central NLL only the central encoder / decoder, the residual NLL the residual branch and the
    # central encoder (through z_c and Delta E, not detached); (3) a short training runs end to end; (4) small-batch
    # overfit: the scene NLL falls on a fixed batch; the background floor stays small.
    import keras
    from dp2_cutouts.deblend import hrdata, train
    from dp2_cutouts.deblend.models import hr_grad_audit
    _partner_table(cfg)                       # the foreign-source masking reads the companions (2026-12-01)
    rng = np.random.default_rng(0)
    fill = np.zeros((1, 33, 33), bool)
    fill[0, 10:20, 20:30] = True
    valid = np.ones((1, 33, 33), bool)
    mc, mr = hrdata.masks(fill, valid)
    assert not mc[0, 8:22, 18:32].any() and mc[0, 5, 5] and mr[0, 11:19, 21:29].all() and not mr[0, 10, 25]
    img = rng.normal(size=(1, 33, 33)).astype(np.float32)
    pool = np.zeros((1, 33, 33), bool)
    pool[0, 25:, :10] = True
    out = hrdata.sky_block_fill(img, ~mr, pool, rng)
    assert np.array_equal(out[mr], img[mr]) and np.isin(out[~mr], img[pool]).all()
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["hr1a"] = "t_hr1a"
    raw["deblend"]["hr1a"] = dict(d_r=4, kl_warmup_frac=0.1, embed_proj=16)
    from dp2_cutouts.mlconfig import MLConfig
    c2 = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(c2, "hr1a", max_steps=3)
    assert (rd / "DONE").exists()
    # Jean Zay normalises the inputs on the GPU (deblend.data.normalise_on: gpu): the residual encoder's extra
    # channel must enter after that normalisation (2026-12-01: the first launch stopped on 3 input channels)
    raw_g = json.loads(json.dumps(raw))
    raw_g["deblend"]["data"] = dict(normalise_on="gpu")
    raw_g["deblend"]["runs"]["hr1a"] = "t_hr1a_gpu"
    try:
        assert (train.train(MLConfig(raw=raw_g, path=cfg.path), "hr1a", max_steps=2) / "DONE").exists()
    finally:
        from dp2_cutouts.deblend import layers as _layers
        _layers.INPUT_NORM.clear()
    s = train.settings(c2, "hr1a")
    s["_run_dir"] = str(tmp_path)
    model, (tr, va), _, _ = train.build(c2, "hr1a", s, 0, {})
    x, _ = tr[0]
    assert {"d2_e_c_w", "d2_e_r_w", "d1_e_r", "d2_e_in"} <= set(x)
    assert np.all(x["d1_e_r"] == 0) and np.all((x["d2_e_c_w"] > 0) <= (x["d2_e_scene_w"] > 0))
    model({k: v[:2] for k, v in x.items()})
    g = hr_grad_audit(model, {k: v[:2] for k, v in x.items()})
    assert all(g["scene"][k] > 0 for k in ("enc_c", "enc_r", "dec_c", "dec_r"))
    assert g["central"]["enc_r"] == 0 and g["central"]["dec_r"] == 0 and g["central"]["enc_c"] > 0
    assert g["residual"]["enc_r"] > 0 and g["residual"]["dec_r"] > 0 and g["residual"]["enc_c"] > 0
    assert g["residual"]["dec_c"] > 0                    # through Delta E (not detached)
    # small-batch overfit
    xb = {k: v[:4] for k, v in x.items()}
    model.compile(optimizer=keras.optimizers.Adam(1e-3))
    first = None
    for i in range(300):
        logs = model.train_on_batch(xb, np.zeros(4), return_dict=True)
        first = first if first is not None else logs["scene_d2"]
        if i % 50 == 0:
            print("overfit", i, {k: round(float(v), 2) for k, v in logs.items() if k.endswith("_d2")})
    assert logs["scene_d2"] < 0.5 * first, (first, logs["scene_d2"])
    assert np.isfinite(logs["cancel_d2"]) and logs["neg_c_d2"] >= 0


def test_hrvae_two_phases(cfg, tmp_path):
    # HR-VAE (2026-12-02, Anna): two-phase hierarchical training. Phase 1: central frozen from a checkpoint, a fresh
    # residual branch reading R_raw = E - E_c^ only, the scene NLL detached from it; phase 2: from phase 1, both
    # branches trainable, gradients that do not cross (scene -> central only, residual NLL / KL -> residual only);
    # control: the central fine-tuned alone (no_residual); R_raw with the GPU input normalisation
    from keras import ops

    from dp2_cutouts.deblend import train
    from dp2_cutouts.deblend.models import hr_grad_audit
    from dp2_cutouts.mlconfig import MLConfig
    _partner_table(cfg)
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["hr1a"] = "t_hr1a_p0"
    raw["deblend"]["hr1a"] = dict(d_r=4, embed_proj=16, train=dict(batch_size=4))
    assert (train.train(MLConfig(raw=raw, path=cfg.path), "hr1a", max_steps=1) / "DONE").exists()
    p1 = dict(init_from="t_hr1a_p0", init_parts="central", freeze_central=True, residual_input="raw",
              residual_scene_grad=False, central_residual_grad=False, beta_r=0.0)
    raw1 = json.loads(json.dumps(raw))
    raw1["deblend"]["runs"]["hr1a"] = "t_hr1a_p1"
    raw1["deblend"]["hr1a"].update(p1)
    rd1 = train.train(MLConfig(raw=raw1, path=cfg.path), "hr1a", max_steps=2)
    assert (rd1 / "DONE").exists() and json.loads((rd1 / "frozen_check.json").read_text())["unchanged"]
    raw2 = json.loads(json.dumps(raw1))
    raw2["deblend"]["runs"]["hr1a"] = "t_hr1a_p2"
    raw2["deblend"]["hr1a"].update(init_from="t_hr1a_p1", init_parts=None, freeze_central=False)
    c2 = MLConfig(raw=raw2, path=cfg.path)
    assert (train.train(c2, "hr1a", max_steps=2) / "DONE").exists()
    st = train.settings(c2, "hr1a")
    st["_run_dir"] = str(tmp_path)
    model, (tr, va), _, _ = train.build(c2, "hr1a", st, 0, {})
    x, _ = tr[0]
    xb = {k: v[:2] for k, v in x.items()}
    assert model.residual_raw and not model.central_grad_r and not model.scene_grad_r and not model.enc_r.use_zc
    model(xb)
    g = hr_grad_audit(model, xb)
    assert g["scene"]["enc_r"] == 0 and g["scene"]["dec_r"] == 0 and g["scene"]["enc_c"] > 0 and g["scene"]["dec_c"] > 0
    assert g["residual"]["enc_c"] == 0 and g["residual"]["dec_c"] == 0
    assert g["residual"]["enc_r"] > 0 and g["residual"]["dec_r"] > 0
    assert g["kl_r"]["enc_c"] == 0 and g["kl_r"]["dec_c"] == 0
    assert np.isfinite(float(ops.convert_to_numpy(model.loss_terms(xb, model(xb))["total_loss"])))
    # control: the central fine-tuned alone (E_r^ = 0, residual terms out of the loss)
    rawc = json.loads(json.dumps(raw))
    rawc["deblend"]["runs"]["hr1a"] = "t_hr1a_cen"
    rawc["deblend"]["hr1a"].update(init_from="t_hr1a_p0", init_parts="central", no_residual=True)
    cc = MLConfig(raw=rawc, path=cfg.path)
    assert (train.train(cc, "hr1a", max_steps=2) / "DONE").exists()
    stc = train.settings(cc, "hr1a")
    stc["_run_dir"] = str(tmp_path)
    mc, (trc, _), _, _ = train.build(cc, "hr1a", stc, 0, {})
    xc = {k: v[:2] for k, v in trc[0][0].items()}
    assert np.all(np.asarray(ops.convert_to_numpy(mc(xc)["er_d2"])) == 0)
    gc = hr_grad_audit(mc, xc)
    assert gc["scene"]["dec_c"] > 0 and gc["scene"]["dec_r"] == 0
    # common evaluation of the checkpoints (hrvae_phase_eval.py)
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "hrvae_residual_check", "hrvae_residual_compare", "hrvae_phase_eval"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        runs = ("t_hr1a_p0", "t_hr1a_p1", "t_hr1a_p2", "t_hr1a_cen")
        r = mods["hrvae_phase_eval"].run(MLConfig(raw=raw, path=cfg.path), runs, n=6, n_d1=2, tag="test")
        assert set(runs) <= set(r) and "r2" in r["t_hr1a_p2"]["central_shape"]["e1"] or \
            r["t_hr1a_p2"]["central_shape"]["e1"]["n"] < 3
        assert r["t_hr1a_cen"]["d1_control"]["max_er_sigma"]["median"] == 0
        assert r["t_hr1a_p1"]["options"]["residual_input"] == "raw"
        # evaluation by chunks (cuDNN failure on a 320-example eager call, 2026-12-02): same numbers
        mods["hrvae_residual_check"].Chunked.__init__.__defaults__ = (4,)
        r4 = mods["hrvae_phase_eval"].run(MLConfig(raw=raw, path=cfg.path), runs[2:3], n=6, n_d1=2, tag="test4")
        assert np.isclose(r4["t_hr1a_p2"]["nll"]["scene"]["mean"], r["t_hr1a_p2"]["nll"]["scene"]["mean"], rtol=1e-4)
    finally:
        for name in mods:
            sys.modules.pop(name, None)
    # R_raw on Jean Zay's GPU input normalisation
    raw_g = json.loads(json.dumps(raw1))
    raw_g["deblend"]["data"] = dict(normalise_on="gpu")
    raw_g["deblend"]["runs"]["hr1a"] = "t_hr1a_p1_gpu"
    try:
        assert (train.train(MLConfig(raw=raw_g, path=cfg.path), "hr1a", max_steps=1) / "DONE").exists()
    finally:
        from dp2_cutouts.deblend import layers as _layers
        _layers.INPUT_NORM.clear()


def test_hrvae_outliers_runs(cfg, tmp_path):
    # HR-VAE (2026-12-01): zero-model chi2 of the D2 / D1 scenes, the share of the extreme scenes, units, figures
    import importlib.util
    import sys
    from pathlib import Path
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "hrvae_outliers"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        _partner_table(cfg)
        r = mods["hrvae_outliers"].run(cfg, "val", n_d1=6, out=tmp_path, n_fig=2)
        assert r["n_d2"] > 0 and "top 5 %" in r["nll_share_of_extreme_d2"] and (tmp_path / "outliers.json").exists()
        rm = mods["hrvae_outliers"].run(cfg, "val", n_d1=6, out=tmp_path, n_fig=2, mask_foreign=True)
        assert rm["mask_foreign"] and "companion_component" in rm
        # foreign_mask: the companion's component kept, the other one masked
        from dp2_cutouts.deblend import hrdata
        f = np.zeros((1, 20, 20), bool)
        f[0, 2:5, 2:5] = True
        f[0, 12:16, 12:16] = True
        fm = hrdata.foreign_mask(f, np.array([[13.0, 13.0]]))
        assert fm[0, 3, 3] and not fm[0, 13, 13] and not hrdata.foreign_mask(f, np.array([[np.nan, np.nan]])).any()
        # a long segment (star + spikes) reaching the companion: only the companion's radius is kept
        g = np.zeros((1, 40, 40), bool)
        g[0, 18:22, 0:40] = True
        fm2 = hrdata.foreign_mask(g, np.array([[20.0, 20.0, 5.0]]))
        assert not fm2[0, 20, 20] and fm2[0, 20, 2] and fm2[0, 20, 37]
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_hrvae_outlier_sources_runs(cfg, tmp_path):
    # HR-VAE (2026-12-01): sources of the extreme D2 scenes (the toy has no copaings catalogue: rows reported, run ends)
    import importlib.util
    import sys
    from pathlib import Path
    _partner_table(cfg)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "hrvae_outlier_sources"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        r = mods["hrvae_outlier_sources"].run(cfg, "val", n_top=2, n_class=3, out=tmp_path)
        assert r["n"] > 0 and len(r["top"]) == 2 and (tmp_path / "outlier_sources.json").exists()
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_hrvae_residual_check_runs(cfg, tmp_path):
    # HR-VAE (2026-12-01): residual-branch diagnostics from a run's best checkpoint (toy run of 2 updates)
    import importlib.util
    import sys
    from pathlib import Path

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    _partner_table(cfg)
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["hr1a"] = "t_hr1a_rc"
    raw["deblend"]["hr1a"] = dict(d_r=4, embed_proj=16, train=dict(batch_size=4))
    c2 = MLConfig(raw=raw, path=cfg.path)
    train.train(c2, "hr1a", max_steps=2)
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    sys.path.insert(0, str(d_))
    mods = {}
    try:
        for name in ("ab_common", "hrvae_residual_check"):
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            mods[name] = importlib.util.module_from_spec(spec)
            sys.modules[name] = mods[name]
            spec.loader.exec_module(mods[name])
        r = mods["hrvae_residual_check"].run(c2, n=4)
        assert {"d2", "d1"} <= set(r) and "residual_nll_zero_model" in r["d2"] and len(r["d2"]["kl_r_per_dim"]) == 4
        assert "residual_nll_quantiles" in r["d2"]
        # residual-only diagnostic: central branch frozen from that run, D2 only, no residual KL
        raw3 = json.loads(json.dumps(raw))
        raw3["deblend"]["runs"]["hr1a"] = "t_hr1a_ro"
        raw3["deblend"]["hr1a"].update(init_from="t_hr1a_rc", freeze_central=True, replay=False, beta_r=0.0)
        rd3 = train.train(MLConfig(raw=raw3, path=cfg.path), "hr1a", max_steps=2)
        assert (rd3 / "DONE").exists() and json.loads((rd3 / "frozen_check.json").read_text())["unchanged"]
        spec = importlib.util.spec_from_file_location("hrvae_residual_compare", d_ / "hrvae_residual_compare.py")
        mods["hrvae_residual_compare"] = importlib.util.module_from_spec(spec)
        sys.modules["hrvae_residual_compare"] = mods["hrvae_residual_compare"]
        spec.loader.exec_module(mods["hrvae_residual_compare"])
        rr = mods["hrvae_residual_compare"].run(c2, ("t_hr1a_rc", "t_hr1a_ro"), n=4)
        assert "paired" in rr and "gain" in rr["t_hr1a_ro"]["all"]
        # overfitting tests A / B / C (2026-12-01): central from t_hr1a_rc, fresh residual branch
        spec = importlib.util.spec_from_file_location("hrvae_overfit", d_ / "hrvae_overfit.py")
        mods["hrvae_overfit"] = importlib.util.module_from_spec(spec)
        sys.modules["hrvae_overfit"] = mods["hrvae_overfit"]
        spec.loader.exec_module(mods["hrvae_overfit"])
        ro = mods["hrvae_overfit"].run(c2, n=4, steps=3, every=2, check_runs=("t_hr1a_ro",), src="t_hr1a_rc",
                                       min_snr=None)
        assert {"A", "B", "C"} <= set(ro) and len(ro["A"]) == 3 and len(ro["mean_vs_draws"]) == 1
        assert np.isfinite(ro["B"][-1]["residual_nll"]) and "A_mean_vs_draws" in ro
    finally:
        for name in mods:
            sys.modules.pop(name, None)


def test_bprime_k1d_k2d_bd(cfg, tmp_path):
    # B' (2026-12-02, Anna): K1' = K1's VAE on mixed batches (D2 whole VIS blend -> masked central, D1 isolated ->
    # isolated), loss 0.5 / 0.5 per half; K2' = the k2 stage on the frozen K1'; B' = the B stage on K1' with the D2
    # teacher reading the whole VIS blend (teacher_input scene); the D1 replay unchanged
    from keras import ops

    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    _partner_table(cfg)
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"].update(k1d="t_k1d", k1="t_k1d", k2="t_k2d", B="t_bd")
    raw["deblend"]["k1d"] = dict(embed_proj=16, weight_d2=0.5, d1_batch_size=4, kl_warmup_frac=0.1,
                                 train=dict(batch_size=4, epochs=1))
    c = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(c, "k1d", max_steps=2)
    assert (rd / "DONE").exists() and (rd / "encoder_best.weights.h5").exists()
    # instrumentation (2026-12-02): step times outside compilation / validation, encoder gradients per half
    assert (rd / "step_time.json").exists() and "validation_s" in json.loads((rd / "step_time.json").read_text())[0]
    for when in ("start", "end"):
        gs = json.loads((rd / f"grad_split_{when}.json").read_text())["mean"]
        assert gs["g_d2"] > 0 and gs["g_d1"] > 0 and 0 < gs["share_d2_weighted"] < 1 and -1 <= gs["cos_d2_d1"] <= 1
    st = train.settings(c, "k1d")
    st["_run_dir"] = str(tmp_path)
    model, (tr, va), _, _ = train.build(c, "k1d", st, 0, {})
    x, _ = tr[0]
    # D2 input = the whole scene (hrdata), target = the masked central; D1 unchanged
    assert {"d2_e_in", "d2_e_flux", "d2_e_w", "d2_e_scene", "d1_e_in", "d1_e_flux"} <= set(x)
    # (the toy D2 has no euclid_flux_unmasked: there the scene equals the masked central; d2_e_scene marks the hr path)
    t = model.loss_terms(x, model(x, training=False))
    tot = float(ops.convert_to_numpy(t["total_loss"]))
    parts = [float(ops.convert_to_numpy(t[k])) for k in ("nll_d2", "kl_d2", "nll_d1", "kl_d1")]
    assert {"npix_d2", "npix_d1", "active_dims_d2", "active_dims_d1", "chi2_d2", "chi2_d1"} <= set(t)
    assert abs(tot - 0.5 * (parts[0] + parts[1] + parts[2] + parts[3])) < 1e-3 * abs(tot) + 1e-3
    # K2' on the frozen K1' (runs.k1 = the K1' run)
    raw["deblend"]["k2"] = dict(train=dict(batch_size=4))
    assert (train.train(MLConfig(raw=raw, path=cfg.path), "k2", max_steps=2) / "DONE").exists()
    # robustness of K1' / K2' (2026-12-02): the same D2 targets encoded from the whole blend and from the masked central
    from pathlib import Path
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "k1d_robustness", Path(__file__).parents[1] / "scripts" / "inspect" / "k1d_robustness.py")
    kr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kr)
    rob = kr.run(MLConfig(raw=raw, path=cfg.path), None, n=6, k1d="t_k1d", k2d="t_k2d", out=tmp_path / "rob")
    r_ = rob["encoders"]["K1'"]
    assert len(r_["latent"]["r2_mu_scene_vs_masked_per_dim"]) == raw["deblend"]["latent_dim"]
    assert "chi2_scene_median" in r_["vis"] and "flux_ratio_scene_over_masked_median" in r_["rubin"]
    assert (tmp_path / "rob" / "robustness.json").exists()
    # gallery of K1' on whole blends
    spec = importlib.util.spec_from_file_location(
        "k1d_gallery", Path(__file__).parents[1] / "scripts" / "inspect" / "k1d_gallery.py")
    kg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kg)
    gal = kg.run(MLConfig(raw=raw, path=cfg.path), k1d="t_k1d", n=4, pool=6, out=tmp_path / "gal",
                 min_snr=-1e30)
    assert len(gal["rows"]) == 4 and len(gal["K1' scene"]["chi2"]) == 4
    assert (tmp_path / "gal" / "k1d_gallery_p1.png").exists()
    # B': teacher on the whole blend
    raw["deblend"]["B"] = dict(json.loads(json.dumps(cfg.raw["deblend"].get("B") or {})), teacher_input="scene",
                               stats_batches=2, train=dict(batch_size=4, epochs=1))
    cb = MLConfig(raw=raw, path=cfg.path)
    rb = train.train(cb, "B", max_steps=2)
    assert (rb / "DONE").exists()
    sb = train.settings(cb, "B")
    sb["_run_dir"] = str(tmp_path / "b")
    mb, (trb, _), _, _ = train.build(cb, "B", sb, 0, {"k1": train.dep_dir(cb, "k1")})
    xb, _ = trb[0]
    assert "d2_e_scene" in xb and "d1_e_in" in xb
    np.testing.assert_allclose(np.asarray(xb["d2_e_in"]).shape, np.asarray(xb["d2_e_flux"]).shape[:-1] + (2,))
    # evaluation cache of B' (2026-12-03): ab_predict with teacher_input scene, B alone, the teacher from the scene
    import sys
    d_ = Path(__file__).parents[1] / "scripts" / "inspect"
    names = ("ab_common", "ab_predict")
    try:
        for name in names:
            spec = importlib.util.spec_from_file_location(name, d_ / f"{name}.py")
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        r = sys.modules["ab_predict"].run(cb, n_d2=4, n_d1=0, d2_splits=("val",), k=2, k_cal=2, chunk=4,
                                          students=("B",), out=tmp_path / "bp_eval")
        cz = np.load(r["d2_val"]["path"])
        assert cz["z_B"].shape[:2] == (len(cz["rows"]), 2) and cz["z_teacher_mu"].shape[0] == len(cz["rows"])
    finally:
        for name in names:
            sys.modules.pop(name, None)
    # B-CLIP (2026-12-03): B (here the toy B') fine-tuned with the contrastive head; lambda calibrated, then B-FT
    raw["deblend"]["runs"].update(B="t_bd", bclip="t_bclip")
    raw["deblend"]["bclip"] = dict(lambda_clip=None, lambda_target_ratio=0.5, calib_batches=2, grad_monitor_every=1,
                                   grad_monitor_batches=1, proj_dim=16, mask_foreign=False, raw_val_batches=1,
                                   raw_val_steps=[1],
                                   train=dict(batch_size=4, epochs=1, learning_rate=3e-5, warmup_frac=0.0))
    cc = MLConfig(raw=raw, path=cfg.path)
    rc = train.train(cc, "bclip", max_steps=2)
    assert (rc / "DONE").exists() and (rc / "clip_heads_best.weights.h5").exists()
    cal = json.loads((rc / "aux_calibration.json").read_text())
    assert cal["lambdas"]["clip"] > 0 and "g_clip" in cal["median_norms"]
    assert (rc / "ema_start_check.json").exists()
    hist = (rc / "history.csv").read_text().splitlines()[0].split(",")
    assert {"clip", "clip_acc", "val_clip_acc", "val_clip_acc_central", "val_clip_acc_companion", "val_cfm_d2"} <= set(hist)
    # the current (non-EMA) weights validated on a subsample and saved at every epoch (2026-12-03)
    assert {"raw_val_cfm_d2", "raw_val_clip_acc", "raw_val_clip_acc_companion"} <= set(hist)
    assert (rc / "student_raw_last.weights.h5").exists() and (rc / "clip_heads_raw_last.weights.h5").exists()
    # and at the given updates (raw_val_steps, 2026-12-03: the 300-update check inside the 5-epoch runs)
    rs = json.loads((rc / "raw_val_steps.json").read_text())
    assert rs[0]["step"] == 1 and "cfm_d2" in rs[0] and "clip_acc_companion" in rs[0]
    assert (rc / "student_raw_step1.weights.h5").exists()
    sc = train.settings(cc, "bclip")
    sc["_run_dir"] = str(tmp_path / "c")
    (tmp_path / "c").mkdir()
    mc, (trc, vac), _, _ = train.build(cc, "bclip", sc, 0, {k: train.dep_dir(cc, k) for k in ("k1", "B", "k1d")})
    xc, _ = trc[0]
    assert {"d2_e_in", "d2_e_in_c", "d1_e_in"} <= set(xc)
    xv, _ = vac[0]
    assert {"d2_e_in_conly", "d2_e_in_ronly"} <= set(xv)
    # B-FT: the same stage with lambda_clip 0, no calibration
    raw["deblend"]["runs"]["bclip"] = "t_bft"
    raw["deblend"]["bclip"]["lambda_clip"] = 0.0
    rf = train.train(MLConfig(raw=raw, path=cfg.path), "bclip", max_steps=2)
    assert (rf / "DONE").exists() and not (rf / "aux_calibration.json").exists()
    # B-Attention-CLIP / B-Attention (2026-12-03): B with a residual central attention (the start exactly B: the EMA
    # start check), the intra-scene contrastive term on individual recentred VIS views; lambda calibrated, then 0
    raw["deblend"]["runs"]["battn"] = "t_battnc"
    raw["deblend"]["battn"] = dict(lambda_cclip=None, lambda_target_ratio=0.5, calib_batches=2, grad_monitor_every=1,
                                   grad_monitor_batches=1, key_dim=16, proj_dim=16, view_half=15, raw_val_batches=1,
                                   raw_val_steps=[1], new_lr_mult=30.0,
                                   train=dict(batch_size=4, epochs=1, learning_rate=3e-5, warmup_frac=0.0))
    ca = MLConfig(raw=raw, path=cfg.path)
    ra = train.train(ca, "battn", max_steps=2)
    assert (ra / "DONE").exists() and (ra / "cclip_heads_best.weights.h5").exists()
    assert json.loads((ra / "ema_start_check.json").read_text())["exact"]
    assert json.loads((ra / "aux_calibration.json").read_text())["lambdas"]["cclip"] > 0
    hist = (ra / "history.csv").read_text().splitlines()[0].split(",")
    assert {"cclip", "cclip_pair_acc", "attn_entropy", "attn_res_ratio", "val_cclip_acc", "val_cclip_pair_acc",
            "val_attn_center", "raw_val_cclip_pair_acc"} <= set(hist)
    assert json.loads((ra / "raw_val_steps.json").read_text())[0]["step"] == 1
    sa = train.settings(ca, "battn")
    sa["_run_dir"] = str(tmp_path / "a")
    (tmp_path / "a").mkdir()
    ma, (tra, vaa), _, _ = train.build(ca, "battn", sa, 0, {k: train.dep_dir(ca, k) for k in ("k1", "B", "k1d")})
    xa, _ = tra[0]
    vc, vr = np.asarray(xa["d2_e_view_c"]), np.asarray(xa["d2_e_view_r"])
    assert vc.shape[1:] == (31, 31, 2) and vr.shape == vc.shape and np.all(vc[..., 1] == 1) and np.all(vr[..., 1] == 1)
    assert "d2_view_ok" in xa and "d2_e_in_c" in xa
    # the attention starts at zero: the student's embedding equals B's on the same input
    sb = json.loads((train.dep_dir(ca, "B") / "run.json").read_text())["settings"]
    ref = train.load_student(ca, "B", train.dep_dir(ca, "B"), raw["deblend"]["latent_dim"], sb)
    hx = np.asarray(ma.student(xa["d2_x_in"], cond=xa.get("d2_x_psf")))
    np.testing.assert_allclose(hx, np.asarray(ref(xa["d2_x_in"], cond=xa.get("d2_x_psf"))), rtol=0, atol=0)
    # reloaded for inference as Run B (the attention student), the last-epoch checkpoint on request
    s_a = json.loads((ra / "run.json").read_text())["settings"]
    assert s_a["model"]["attention"]
    raw2 = json.loads(json.dumps(raw))
    raw2["deblend"]["student_checkpoint"] = "last"
    st_a = train.load_student(MLConfig(raw=raw2, path=cfg.path), "B", ra, raw["deblend"]["latent_dim"], s_a)
    aw = np.asarray(st_a.embed(xa["d2_x_in"], xa.get("d2_x_psf"))[2])
    assert hasattr(st_a, "embed") and np.allclose(aw.sum(-1), 1.0, atol=1e-5)
    # B-Attention: lambda 0, no calibration
    raw["deblend"]["runs"]["battn"] = "t_battn"
    raw["deblend"]["battn"]["lambda_cclip"] = 0.0
    rb = train.train(MLConfig(raw=raw, path=cfg.path), "battn", max_steps=2)
    assert (rb / "DONE").exists() and not (rb / "aux_calibration.json").exists()
    # attention maps on the B' evaluation cache of this test
    spec = importlib.util.spec_from_file_location("attention_maps", d_ / "attention_maps.py")
    am = importlib.util.module_from_spec(spec)
    sys.modules["attention_maps"] = am
    try:
        spec.loader.exec_module(am)
        r_am = am.run(MLConfig(raw=raw, path=cfg.path), {"BAttC": "t_battnc", "BAtt": "t_battn"}, tmp_path / "bp_eval",
                      n_random=2, n_hard=2, out=tmp_path / "am")
    finally:
        sys.modules.pop("attention_maps", None)
    assert set(r_am["models"]) == {"BAttC", "BAtt"} and "companion_over_target_share" in r_am["models"]["BAtt"]["all"]
    assert (tmp_path / "am" / "attention_maps_p1.png").exists()


def test_flat_embedder_features_equal_call_and_clip_pairs():
    # B-CLIP (2026-12-03): FlatEmbedder.features gives the call's embedding and the map before the flatten; the
    # contrastive negatives exclude the overlapping cutouts of the same (tract, patch), never the positive
    from keras import ops

    from dp2_cutouts.deblend import layers as L
    from dp2_cutouts.deblend.models import clip_loss, clip_valid_pairs
    emb = L.FlatEmbedder(proj=16, name="e")
    x = np.random.default_rng(0).normal(size=(3, 59, 59, 6)).astype(np.float32)
    c = np.ones((3, 4), np.float32)
    f, h = emb.features(x, cond=c)
    assert tuple(f.shape) == (3, 8, 8, 128)
    np.testing.assert_allclose(np.asarray(h), np.asarray(emb(x, cond=c)), rtol=1e-6, atol=1e-6)
    grp = np.array([0, 0, 1, 0], np.int32)
    xy = np.array([[0, 0], [10, 0], [0, 0], [100, 0]], np.float32)
    v = np.asarray(clip_valid_pairs(grp, xy, 30.0))
    assert v[0, 0] and not v[0, 1] and not v[1, 0] and v[0, 2] and v[0, 3] and v[1, 1]
    z = np.eye(4, dtype=np.float32)
    loss, acc = clip_loss(z, z, 10.0, v)
    assert float(acc) == 1.0 and float(loss) < 0.1
    loss2, _ = clip_loss(z, z[::-1], 10.0, None)
    assert float(loss2) > float(loss) + 1.0


def test_compact_scene_gives_the_same_hr_items(cfg, tmp_path):
    # deblend-compact d2-scene (2026-12-02, K1' pilot ~4x slower than K1 on the full Euclid reads): the whole-blend
    # items (hrdata.d2_items) read from the compact scene side equal those read from the original arrays (the
    # deterministic ones: scene, weights, target masks), in memory (train) and through preads (val)
    import shutil

    from dp2_cutouts.deblend import compact, data
    from dp2_cutouts.mlconfig import MLConfig
    _partner_table(cfg)
    root = tmp_path / "ml"
    shutil.copytree(cfg.root / "datasets", root / "datasets")
    shutil.copytree(data.deblend_dir(cfg), root / "deblend")
    raw = json.loads(json.dumps(cfg.raw))
    raw["ml_root"] = str(root)
    off = MLConfig(raw=json.loads(json.dumps(raw)), path=root / "cfg.yaml")
    raw["deblend"]["data"] = dict(compact=True, in_memory=["d2"])
    on = MLConfig(raw=raw, path=root / "cfg.yaml")
    compact.build(on, "d2", workers=1)
    assert compact.open_scene(on, data.D2Batches(on, "train", 4, True).rows_all, True) is None   # not built yet
    info = compact.build_scene(on, workers=2)
    assert info["sides"] == ["scene"] and compact.read_info(on, "d2") is not None            # main copy untouched
    for split, train in (("train", True), ("val", False)):
        a = data.D2Batches(off, split, 4, train, seed=3, hr=True, fields=("euclid",))
        b = data.D2Batches(on, split, 4, train, seed=3, hr=True, fields=("euclid",))
        assert a.scene is None and b.scene is not None and (b.scene.local is not None) == train
        if train:
            a.order = b.order.copy()
        for i in range(len(a)):
            xa, xb = a[i][0], b[i][0]
            for k in ("e_scene", "e_scene_w", "e_c_w", "e_r_w"):
                np.testing.assert_array_equal(xa[k], xb[k])


def test_psf_benchmark_bench_on_toy_d1(cfg, tmp_path):
    # PSF benchmark, bench step (2026-12-02): five estimators on the D1 stamps with given PSF images (Gaussians here),
    # the Gaussian-PSF REGAUSS control, the frame check and the summaries, from the targets / PSF files of the step
    import importlib.util
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import shapes
    spec = importlib.util.spec_from_file_location("psf_benchmark", Path(__file__).parents[1] / "scripts" / "inspect" /
                                                  "psf_benchmark.py")
    pb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb)
    n = 10
    rows = np.arange(n)
    pd.DataFrame(dict(object_id=1000 + rows, d1_row=rows, snr_i=np.linspace(6, 120, n), resolution_i=np.linspace(0.1, 0.9, n),
                      cell="x")).to_csv(tmp_path / "targets_psf.csv", index=False)
    kern = np.stack([np.stack([np.pad(shapes.gaussian_psf_image(1.6, 0.0, 0.0), 5)] * 6)] * n)
    np.savez(tmp_path / "psf_bands.npz", d1_row=rows, bands=np.array(list("ugrizy")), ok=np.ones((n, 6), bool),
             kernel=kern, wcs_jacobian_arcsec=np.tile(np.array([[-0.2, 0.0], [0.0, 0.2]]), (n, 6, 1, 1)))
    vp = np.stack([shapes.gaussian_psf_image(0.9, 0.0, 0.0, n=21)] * n)
    np.savez(tmp_path / "vis_psf.npz", d1_row=rows, ok=np.ones(n, bool), psf=vp, fwhm=np.full(n, 0.2))
    res = pb.bench(cfg, tmp_path, estimators=("REGAUSS", "KSB", "ngmix"), workers=1)
    df = pd.read_csv(tmp_path / "bench_galaxies.csv")
    assert len(df) == n and {"rubin_REGAUSS_e1", "vis_ngmix_e2", "rubin_REGAUSS_gauss_e1", "vis_raw_sigma_px"} <= set(df)
    assert set(res["estimators"]) == {"REGAUSS", "KSB", "ngmix"} and "vis_true_vs_gauss" in res["regauss_gaussian_psf_control"]
    assert res["psf"]["rubin_sigma_px_true_median"] > 0
    # conversions: a shear g -> distortion
    e1, e2 = pb.g_to_e(0.2, 0.0)
    assert abs(e1 - 0.4 / 1.04) < 1e-12 and e2 == 0


def test_in_memory_guard_counts_what_is_already_loaded(monkeypatch):
    # 2026-12-03, B' OOM-killed on 1 V100 / 10 cores: D2 euclid + rubin loaded (25 GB), then the 20 GB scene side
    # passed its own guard alone. The guard now counts the bytes already in memory.
    from dp2_cutouts.deblend import compact
    monkeypatch.setattr(compact, "memory_limit_bytes", lambda: 40 * 10 ** 9)
    monkeypatch.setitem(compact.RESIDENT, "bytes", 0)
    assert compact.fits_in_memory(20 * 10 ** 9, 0.6, "t")
    monkeypatch.setitem(compact.RESIDENT, "bytes", 25 * 10 ** 9)
    assert not compact.fits_in_memory(20 * 10 ** 9, 0.6, "t")
    assert compact.fits_in_memory(10 ** 6, 0.9, "t")


def test_shape_proxy_gaussian_and_hermite():
    # shape_proxy (2026-12-03): exact PSF-corrected distortion for Gaussian galaxy and PSF; jvp = finite differences;
    # the Hermite energy of a straight path with consistent slopes is |f1 - f0|^2
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import shape_proxy as sp

    def gauss(n, cov):
        yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
        r = np.stack([xx, yy], -1)
        ic = np.linalg.inv(cov)
        return np.exp(-0.5 * np.einsum("...i,ij,...j->...", r, ic, r))
    G = np.array([[6.0, 1.5], [1.5, 3.0]])
    P = np.array([[2.2, 0.2], [0.2, 2.0]])
    img = gauss(59, G + P)[None].astype(np.float32)
    e = np.asarray(sp.ellipticity(jnp.asarray(img), jnp.asarray(P[None], jnp.float32)))[0]
    np.testing.assert_allclose(e, [(G[0, 0] - G[1, 1]) / np.trace(G), 2 * G[0, 1] / np.trace(G)], atol=2e-3)
    Pk = np.asarray(sp.psf_cov_from_image(jnp.asarray(gauss(35, P)[None].astype(np.float32))))[0]
    np.testing.assert_allclose(Pk, P, atol=2e-3)
    # jvp of a smooth image-valued map against finite differences
    def f(a):
        return sp.ellipticity(jnp.exp(-0.5 * ((jnp.mgrid[:31, :31][1] - 15.0) ** 2 / (4.0 + a[:, :1, None])
                                             + (jnp.mgrid[:31, :31][0] - 15.0) ** 2 / (3.0 + a[:, 1:, None]))),
                              jnp.asarray(P[None], jnp.float32))
    a0 = jnp.asarray([[0.5, 0.2]], jnp.float32)
    da = jnp.asarray([[0.3, -0.1]], jnp.float32)
    _, t = jax.jvp(f, (a0,), (da,))
    fd = (f(a0 + 1e-3 * da) - f(a0 - 1e-3 * da)) / 2e-3
    np.testing.assert_allclose(np.asarray(t), np.asarray(fd), rtol=2e-2, atol=1e-4)
    f0, f1 = jnp.asarray([[0.1, -0.2]]), jnp.asarray([[0.4, 0.1]])
    d = f1 - f0
    np.testing.assert_allclose(np.asarray(sp.hermite_energy(f0, f1, d, d)), np.sum(np.asarray(d) ** 2, -1), rtol=1e-5)
    assert float(sp.hermite_energy(f0, f1, 3 * d, -d)[0]) > float(np.sum(np.asarray(d) ** 2))


def test_bjac_bherm_pilots(cfg, tmp_path):
    # B-Jacobienne / B-Hermite (2026-12-03): B's student fine-tuned with the shape term, lambda calibrated, 2 updates
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    for stage in ("bjac", "bherm"):
        raw["deblend"]["runs"][stage] = f"t_{stage}"
        raw["deblend"][stage] = dict(lambda_shape=None, lambda_target_ratio=0.5, calib_batches=2, grad_monitor_every=1,
                                     grad_monitor_batches=1, ema=None, min_resolution=0.1 if stage == "bherm" else 0.0,
                                     train=dict(batch_size=4, epochs=1, learning_rate=3e-5, warmup_frac=0.0))
        c = MLConfig(raw=raw, path=cfg.path)
        for dep in ("k1", "k2", "B"):
            if not (train.run_dir(c, dep) / "DONE").exists():
                train.train(c, dep, max_steps=2)
        rd = train.train(c, stage, max_steps=2)
        assert (rd / "DONE").exists() and (rd / "student_best.weights.h5").exists()
        cal = json.loads((rd / "aux_calibration.json").read_text())
        assert cal["lambdas"]["shape"] > 0 and np.isfinite(cal["median_norms"]["g_shape"])
        hist = (rd / "history.csv").read_text().splitlines()[0].split(",")
        assert {"cfm_d2", "shape_d2", "shape_d1", "val_cfm_d2", "val_shape_d2"} <= set(hist)
        assert (rd / "start_val.json").exists()


def test_energy_score_and_raw_moments():
    # B-ES (2026-12-03): unbiased energy score (0 spread for identical draws: |x - y|; a perfectly calibrated spread
    # beats an overconfident one in expectation), raw masked moments of a Gaussian
    import jax.numpy as jnp

    from dp2_cutouts.deblend import shape_proxy as sp
    y = jnp.zeros((1, 2))
    x = jnp.ones((1, 4, 2)) * jnp.asarray([0.3, 0.4])
    np.testing.assert_allclose(np.asarray(sp.energy_score(x, y)), [0.5], atol=1e-5)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(4000, 2)).astype(np.float32)
    good = rng.normal(size=(4000, 8, 2)).astype(np.float32)
    narrow = 0.2 * rng.normal(size=(4000, 8, 2)).astype(np.float32)
    assert float(np.mean(sp.energy_score(jnp.asarray(good), jnp.asarray(obs)))) < \
        float(np.mean(sp.energy_score(jnp.asarray(narrow), jnp.asarray(obs))))
    n, sw = 119, 6.0
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    C = np.array([[9.0, 2.0], [2.0, 5.0]])
    r = np.stack([xx, yy], -1)
    g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", r, np.linalg.inv(C), r)).astype(np.float32)
    Cw = np.linalg.inv(np.linalg.inv(C) + np.eye(2) / sw ** 2)
    e, tr = sp.raw_ellipticity(jnp.asarray(g[None]), jnp.ones((1, n, n)), sw)
    np.testing.assert_allclose(np.asarray(e)[0], [(Cw[0, 0] - Cw[1, 1]) / np.trace(Cw), 2 * Cw[0, 1] / np.trace(Cw)],
                               atol=1e-3)
    m = np.ones((1, n, n), np.float32)
    m[:, :, :40] = 0
    assert 0 < float(sp.masked_weight_fraction(jnp.asarray(m), sw)[0]) < 0.01
    # aperture S/N of a unit-ivar image: sum(g f) / sqrt(sum(g^2)); the unit disk keeps |e| <= 1
    snr = float(sp.aperture_snr(jnp.asarray(g[None] * 10), jnp.ones((1, n, n)), sw)[0])
    gg = np.exp(-0.5 * (xx ** 2 + yy ** 2) / sw ** 2)
    np.testing.assert_allclose(snr, np.sum(gg * g * 10) / np.sqrt(np.sum(gg ** 2)), rtol=1e-4)
    u = np.asarray(sp.unit_disk(jnp.asarray([[3.0, 4.0], [0.3, 0.1]])))
    np.testing.assert_allclose(u, [[0.6, 0.8], [0.3, 0.1]], atol=1e-5)


def test_bes_pilot(cfg, tmp_path):
    # B-ES (2026-12-03): start checks, lambda calibrated, 2 updates with the energy score through the flow and K1
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"]["bes"] = "t_bes"
    raw["deblend"]["bes"] = dict(lambda_es=None, lambda_target_ratio=0.5, calib_batches=2, grad_monitor_every=1,
                                 grad_monitor_batches=1, ema=None, n_draws=3, es_steps=2, es_method="heun", es_blends=4,
                                 es_add_noise=True, es_max_masked=0.9, sigma_w=6.0, es_check_strict=False,
                                 es_min_snr=-1e9,
                                 train=dict(batch_size=4, epochs=1, learning_rate=3e-5, warmup_frac=0.0))
    c = MLConfig(raw=raw, path=cfg.path)
    for dep in ("k1", "B"):
        if not (train.run_dir(c, dep) / "DONE").exists():
            train.train(c, dep, max_steps=2)
    # the toy networks are untrained: the checks are recorded, not enforced (es_check_strict false)
    rd = train.train(c, "bes", max_steps=2)
    chk = json.loads((rd / "es_check.json").read_text())
    assert {"gaussian_abs_err", "solver_latent_rel_rms", "jvp_vs_fd_median", "grad_norm_p99", "references",
            "train_path"} <= set(chk)
    assert {"g_es", "g_cfm", "g_es_max_over_median", "draw_out_of_disk"} <= set(chk["train_path"])
    assert (rd / "DONE").exists()
    cal = json.loads((rd / "aux_calibration.json").read_text())
    assert cal["lambdas"]["es"] > 0
    hist = (rd / "history.csv").read_text().splitlines()[0].split(",")
    assert {"cfm_d2", "es", "es_kept", "val_es", "val_cfm_d2"} <= set(hist)



def test_k2f_pilots(cfg, tmp_path):
    # K2'-Shape / K2'-Moments (2026-12-03): the K2 decoder fine-tuned with the raw i-band morphological term, start
    # checks recorded, lambda calibrated, a validation every 2 updates (updates_per_epoch)
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    raw = json.loads(json.dumps(cfg.raw))
    for kind in ("shape", "moments"):
        raw["deblend"]["runs"]["k2f"] = f"t_k2{kind}"
        raw["deblend"]["k2f"] = dict(kind=kind, lambda_morph=None, lambda_target_ratio=0.5, calib_batches=2,
                                     grad_monitor_every=1, grad_monitor_batches=1, ema=None, morph_min_snr=-10.0,
                                     sigma_w=3.0, morph_check_strict=False,
                                     train=dict(batch_size=4, learning_rate=3e-5, warmup_frac=0.0, train_steps=4,
                                                updates_per_epoch=2))
        c = MLConfig(raw=raw, path=cfg.path)
        for dep in ("k1", "k2"):
            if not (train.run_dir(c, dep) / "DONE").exists():
                train.train(c, dep, max_steps=2)
        rd = train.train(c, "k2f")
        assert (rd / "DONE").exists() and (rd / "decoder_best.weights.h5").exists()
        chk = json.loads((rd / "morph_check.json").read_text())
        assert {"gaussian_abs_err", "jvp_vs_fd_median", "grad_norm_p99", "share_supervised"} <= set(chk)
        assert chk["checks"]["gaussian"]
        cal = json.loads((rd / "aux_calibration.json").read_text())
        assert cal["lambdas"]["morph"] > 0
        lines = (rd / "history.csv").read_text().splitlines()
        assert len(lines) == 3 and {"nll", "morph", "val_morph", "val_nll", "val_de_rms"} <= set(lines[0].split(","))


def test_raw_morph_excludes_masked_pixels():
    # K1'-Shape (2026-12-03): the observation's raw moments ignore the excluded pixels (w = 0: neighbours), a
    # discarded reference contributes neither a value nor a gradient
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend.models import raw_morph
    n = 41
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    gal = np.exp(-0.5 * (xx ** 2 / 9.0 + yy ** 2 / 4.0)).astype(np.float32) * 100.0
    w = np.ones((2, n, n), np.float32) * 50.0
    w[:, :, 30:] = 0.0                                   # a "neighbour" on the right, out of the measurement
    obs = np.stack([gal, gal]).copy()
    obs2 = obs.copy()
    obs2[:, :, 30:] = 1e4                                # anything there
    pred = jnp.asarray(np.stack([gal, np.roll(gal, 1, 0)]))
    a = raw_morph(pred, jnp.asarray(obs), jnp.asarray(w), 6.0)
    b = raw_morph(pred, jnp.asarray(obs2), jnp.asarray(w), 6.0)
    np.testing.assert_allclose(np.asarray(a[3]), np.asarray(b[3]), atol=1e-6)
    assert np.all(np.asarray(a[1]) == 1.0) and float(np.asarray(a[0])[0]) < 1e-10
    # a faint reference (aperture S/N below the cut) is dropped and gives a zero gradient
    lo = raw_morph(pred, jnp.asarray(obs * 1e-4), jnp.asarray(w), 6.0, min_snr=20.0)
    assert np.all(np.asarray(lo[1]) == 0.0)
    g = jax.grad(lambda p: jnp.sum(raw_morph(p, jnp.asarray(obs * 1e-4), jnp.asarray(w), 6.0)[0]))(pred)
    assert np.all(np.isfinite(np.asarray(g))) and float(np.abs(np.asarray(g)).max()) == 0.0


def test_fisher_sersic_mixture_render_and_bounds():
    # fisher.py (2026-12-04): the Gaussian mixture reproduces the Sérsic enclosed light; the rendering keeps flux and
    # centroid; the generalised Schur complement handles a singular nuisance block exactly and an unidentifiable e
    # gives an infinite bound; the Cramér-Rao bound matches the scatter of the LM fits over noise realisations
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import fisher as fz
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    T = fz.sersic_table()
    r = np.concatenate([[0.0], np.logspace(-4, np.log10(fz.R_TRUNC), 1500)])
    for n in (0.5, 1.0, 4.0, 6.0):
        L = fz._enclosed(fz.sersic_profile(n, r), r)
        assert np.max(np.abs(fz.mog_enclosed(n, r, T) - L / L[-1])) < 0.005
    # Schur complement: a nuisance that never touches the data (zero row) and an e that is not identifiable
    F = np.diag([4.0, 9.0, 0.0])
    F[0, 1] = F[1, 0] = 1.0
    I = fz.marginal_info(F, [0])
    assert I[0, 0] == pytest.approx(4.0 - 1.0 / 9.0)
    s_, _ = fz.crb(fz.marginal_info(np.array([[1.0, 1.0], [1.0, 1.0]]), [0, 1]))
    assert np.all(np.isinf(s_))
    with jax.experimental.enable_x64(True):
        Tj = jnp.asarray(T)
        n_pix = 25
        ker = gaussian_psf_image(1.5, 0.0, 0.0, n=15)
        N = fz.pad_size(n_pix, 15)
        ph = jnp.asarray(fz.psf_hat(ker, N)[None])
        th = jnp.asarray([[12.3, 11.8, np.log(2.0), 1.2, 0.3, -0.15, 900.0]])
        img = np.asarray(fz.render(th, ph, n_pix, Tj))
        yy, xx = np.mgrid[:n_pix, :n_pix]
        assert img.sum() == pytest.approx(900.0, rel=0.01)
        assert (img[0] * xx).sum() / img.sum() == pytest.approx(12.3, abs=0.02)
        sig = 4.0
        w = np.full((1, n_pix, n_pix), 1.0 / sig ** 2)
        Fm = np.asarray(fz.fisher(th, jnp.asarray(w), ph, n_pix, Tj))
        s_e, _ = fz.crb(fz.marginal_info(Fm, [4, 5]))
        lo, hi = fz.boxes(np.asarray(th), 3.0, np.log(0.15), np.log(25.0))
        fit = jax.jit(jax.vmap(lambda t0, d: fz.lm_fit(t0, d, jnp.asarray(w), ph, jnp.ones(th.shape, bool),
                                                       jnp.asarray(lo), jnp.asarray(hi), n_pix, Tj, n_iter=25)))
        rng = np.random.default_rng(0)
        R = 48
        D = img[None] + rng.normal(size=(R,) + img.shape) * sig
        t0 = np.repeat(np.asarray(th)[None], R, 0)
        t0[:, :, 4:6] *= 0.5
        out, c2, _ = fit(jnp.asarray(t0), jnp.asarray(D))
        out = np.asarray(out)
        assert np.median(np.asarray(c2)) / (n_pix * n_pix) == pytest.approx(1.0, abs=0.15)
        ratio = out[:, 0, 4:6].std(0) / s_e
        assert np.all((ratio > 0.65) & (ratio < 1.5)), ratio


def test_psf_corrected_masked():
    # K1'-Shape-PSF (2026-12-03): a Gaussian galaxy through a Gaussian PSF gives back the galaxy's distortions with
    # the PSF covariance (masked weighted moments, unweighting, subtraction); invalid moments (a negative image) are
    # flagged and give finite values and gradients; the mean of unit-sum PSFs
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import shape_proxy as sp
    n = 59
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    r_ = np.stack([xx, yy], -1)
    C = np.array([[4.0, 1.0], [1.0, 2.5]])
    P = np.array([[0.7, 0.05], [0.05, 0.6]])
    g = lambda M: np.exp(-0.5 * np.einsum("...i,ij,...j->...", r_, np.linalg.inv(M), r_)).astype(np.float32)  # noqa
    img = np.stack([g(C + P), -g(C + P)])
    e, t, R, ok = sp.psf_corrected_masked(jnp.asarray(img), jnp.ones((2, n, n)), jnp.asarray(P), 6.0)
    e, ok = np.asarray(e), np.asarray(ok)
    np.testing.assert_allclose(e[0], [(C[0, 0] - C[1, 1]) / np.trace(C), 2 * C[0, 1] / np.trace(C)], atol=1e-3)
    assert ok[0] and not ok[1] and np.isfinite(e).all()
    assert abs(float(np.asarray(R)[0]) - (1 - np.trace(P) / np.trace(C + P))) < 1e-3
    gr = jax.grad(lambda x: jnp.sum(sp.psf_corrected_masked(x, jnp.ones((2, n, n)), jnp.asarray(P), 6.0)[0]))(
        jnp.asarray(img))
    assert np.isfinite(np.asarray(gr)).all()
    m, k = sp.mean_psf(np.stack([g(P)[20:39, 20:39] * 3.0, g(P)[20:39, 20:39]]), np.array([True, True]))
    assert k == 2 and abs(float(m.sum()) - 1.0) < 1e-5


def test_k1s_pilot(cfg, tmp_path):
    # K1'-Shape (2026-12-03): K1' fine-tuned (encoder and decoder) on its two tasks plus the raw VIS morphological
    # term against the observed VIS of each half; start checks, lambda calibrated on the encoder, the K1'-FT control
    # (lambda 0), gradients per half; then the evaluation (decoded shapes, latent probes, robustness)
    from dp2_cutouts.deblend import train
    from dp2_cutouts.mlconfig import MLConfig
    _partner_table(cfg)
    raw = json.loads(json.dumps(cfg.raw))
    raw["deblend"]["runs"].update(k1d="t_k1d_s", k1="t_k1d_s")
    raw["deblend"]["k1d"] = dict(embed_proj=16, weight_d2=0.5, d1_batch_size=4, kl_warmup_frac=0.1,
                                 train=dict(batch_size=4, epochs=1))
    c = MLConfig(raw=raw, path=cfg.path)
    if not (train.run_dir(c, "k1d") / "DONE").exists():
        train.train(c, "k1d", max_steps=2)
    for run, lam in (("t_k1shape", None), ("t_k1ft", 0.0)):
        raw["deblend"]["runs"]["k1s"] = run
        raw["deblend"]["k1s"] = dict(kind="shape", lambda_morph=lam, lambda_target_ratio=0.5, calib_batches=2,
                                     grad_monitor_every=1, grad_monitor_batches=1, ema=None, morph_min_snr=-1e30,
                                     morph_max_masked=1.0, sigma_w=6.0, kl_warmup_frac=0.0, d1_batch_size=4,
                                     morph_check_strict=False,
                                     train=dict(batch_size=4, learning_rate=3e-5, warmup_frac=0.0, train_steps=4,
                                                updates_per_epoch=2))
        c = MLConfig(raw=raw, path=cfg.path)
        rd = train.train(c, "k1s")
        assert (rd / "DONE").exists() and (rd / "encoder_best.weights.h5").exists()
        assert (rd / "decoder_best.weights.h5").exists() and (rd / "start_val.json").exists()
        chk = json.loads((rd / "morph_check.json").read_text())
        assert {"gaussian_abs_err", "jvp_vs_fd_median_d2", "jvp_vs_fd_median_d1", "exclusion_max_abs_de_d2",
                "share_supervised_d2", "share_supervised_d1", "grad_norm_p99_d1"} <= set(chk)
        assert chk["checks"]["gaussian"] and chk["checks"]["exclusion_d2"] and chk["checks"]["exclusion_d1"]
        if lam is None:
            cal = json.loads((rd / "aux_calibration.json").read_text())
            assert cal["lambdas"]["morph"] > 0
        else:
            assert not (rd / "aux_calibration.json").exists()
        hdr = (rd / "history.csv").read_text().splitlines()
        assert len(hdr) == 3
        cols = set(hdr[0].split(","))
        assert {"elbo", "morph", "val_elbo", "val_morph_d2", "val_morph_d1", "val_de_rms_d2", "val_dlogsize_rms_d1",
                "val_nll_d2", "val_kl_d1", "val_active_dims_d2"} <= cols
        for when in ("start", "end"):
            gs = json.loads((rd / f"grad_split_{when}.json").read_text())["mean"]
            assert gs["encoder_g_elbo_d2"] > 0 and gs["decoder_g_morph_d1"] >= 0
            assert -1 <= gs["encoder_cos_elbo_morph_d2"] <= 1
        # the encoder of the run reloads as a K1 encoder (K2' / B' read it that way)
        st = json.loads((rd / "run.json").read_text())["settings"]["model"]
        assert st["weight_d2"] == 0.5 and st["d1_batch_size"] == 4
    # K1'-Shape-PSF (2026-12-03): PSF-corrected term with the mean real VIS PSF of a psf_bench file, one weight per
    # half (D2 / D1 targets), resolution cut
    from dp2_cutouts.deblend import shapes as shp_
    pf = tmp_path / "vis_psf_eval.npz"
    np.savez(pf, dataset=np.array(["d2_val"] * 3), row=np.arange(3), ok=np.ones(3, bool),
             psf=np.stack([shp_.gaussian_psf_image(0.9, 0, 0, n=21)] * 3))
    raw["deblend"]["runs"]["k1s"] = "t_k1psf"
    raw["deblend"]["k1s"].update(lambda_morph=None, estimator="psf", vis_psf_file=str(pf), per_half=True,
                                 lambda_target_morph_d2=0.5, lambda_target_morph_d1=0.25, morph_min_res=-9.0)
    c = MLConfig(raw=raw, path=cfg.path)
    rd = train.train(c, "k1s")
    assert (rd / "DONE").exists() and (rd / "vis_mean_psf.npz").exists()
    chk = json.loads((rd / "morph_check.json").read_text())
    assert chk["checks"]["psf_gaussian"] and "psf_cov" in chk
    cal = json.loads((rd / "aux_calibration.json").read_text())
    assert set(cal["lambdas"]) == {"morph_d2", "morph_d1"} and cal["targets"] == {"morph_d2": 0.5, "morph_d1": 0.25}
    gs = json.loads((rd / "grad_split_end.json").read_text())["mean"]
    assert gs["encoder_ratio_d2"] >= 0 and gs["encoder_ratio_d1"] >= 0
    gt = json.loads((rd / "grad_terms.json").read_text())
    assert {"ratio_morph_d2", "ratio_morph_d1"} <= set(gt["records"][0])
    # evaluation: K1' (reference), the control, K1'-Shape on the same galaxies
    from pathlib import Path
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "k1s_eval", Path(__file__).parents[1] / "scripts" / "inspect" / "k1s_eval.py")
    ke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ke)
    cr = MLConfig(raw=raw, path=cfg.path)
    if not (train.run_dir(cr, "rubin_vae") / "DONE").exists():
        train.train(cr, "rubin_vae", max_steps=2)        # the frozen Rubin features of the Rubin-access probe
    res = ke.run(MLConfig(raw=raw, path=cfg.path), {"K1'": "t_k1d_s", "K1'-FT": "t_k1ft", "K1'-Shape": "t_k1shape",
                                                    "K1'-Shape-PSF": "t_k1psf"},
                 None, n=12, min_snr=-1e30, out=tmp_path / "ev", ngmix=False)
    assert set(res["encoders"]) == {"K1'", "K1'-FT", "K1'-Shape", "K1'-Shape-PSF"}
    assert "rubin_access" in res
    if "rubin_access" in res:
        ra = res["rubin_access"]["K1'-Shape-PSF"]
        assert {"d1", "d2_scene"} <= set(ra) and len(ra["d2_scene"]["latent_R2_per_dim"]) ==             raw["deblend"]["latent_dim"]
    r = res["encoders"]["K1'-Shape"]
    assert {"d1", "d2_scene", "d2_masked", "probes", "robustness"} <= set(r)
    assert set(r["probes"]) == {"ridge", "mlp"} and "e1" in r["probes"]["ridge"]["d2_scene"]
    assert "K1'-Shape" in res["paired_vs_K1'"]
    assert (tmp_path / "ev" / "k1s_eval.json").exists() and (tmp_path / "ev" / "k1s_eval.npz").exists()


def test_deblend_adam_lr_mult():
    # B-Attention (2026-12-03): DeblendAdam's per-variable learning-rate multiplier (the parts trained from scratch)
    import keras

    from dp2_cutouts.deblend.optim import DeblendAdam
    a = keras.Variable(np.zeros(3, np.float32), name="a")
    b = keras.Variable(np.zeros(3, np.float32), name="b")
    opt = DeblendAdam(1e-3, lr_mult=dict(new=([a], 10.0)))
    opt.build([a, b])
    g = np.ones(3, np.float32)
    opt.apply_gradients([(keras.ops.convert_to_tensor(g), a), (keras.ops.convert_to_tensor(g), b)])
    da, db = np.abs(np.asarray(a.value)), np.abs(np.asarray(b.value))
    np.testing.assert_allclose(da, 10 * db, rtol=1e-4)


def test_deblend_adam_lr_mult_in_fit():
    # the multiplier also applies inside model.fit (the stateless JAX path of the trainings)
    import keras

    from dp2_cutouts.deblend.optim import DeblendAdam
    keras.utils.set_random_seed(0)
    inp = keras.Input((4,))
    l1, l2 = keras.layers.Dense(1, use_bias=False, name="l1"), keras.layers.Dense(1, use_bias=False, name="l2")
    m = keras.Model(inp, l1(inp) + l2(inp))
    w1, w2 = np.asarray(l1.kernel.value).copy(), np.asarray(l2.kernel.value).copy()
    m.compile(optimizer=DeblendAdam(1e-3, lr_mult=dict(new=([l1.kernel], 10.0))), loss="mse")
    x = np.ones((8, 4), np.float32)
    m.fit(x, np.full((8, 1), 100.0, np.float32), epochs=1, batch_size=8, verbose=0)
    d1 = np.abs(np.asarray(l1.kernel.value) - w1)
    d2 = np.abs(np.asarray(l2.kernel.value) - w2)
    np.testing.assert_allclose(d1, 10 * d2, rtol=1e-3)
