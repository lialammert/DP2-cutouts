# layers.py
# Anna Preto
# AstroDeep Project
# Building blocks, keras.ops only (backend agnostic). The convolutional blocks follow DebVAder's
# (debvader-keras core/encoder.py: a stride-1 convolution and a stride-2 convolution per level, PReLU), written
# here rather than imported because importing debvader loads its .env file and its two checkouts share a namespace;
# the CFM velocity field reproduces debvader-keras-mm mmcfm.network.VelocityField (untracked there).
# Sizes are kept small on purpose: a 119 x 119 Euclid stamp is reduced to 8 x 8 x 64 before the dense head.

import math

import keras
import numpy as np
from keras import layers, ops


# Input normalisation on the accelerator (deblend.data.normalise_on: gpu). The loaders then hand the encoders the
# flux (masked pixels already filled with sky noise) and every ConvEmbedder applies arcsinh(2.5 f / s_b) itself,
# inside the compiled graph: the same function as the CPU path (data.asinh_norm), moved off the CPU threads that
# prepare the batches. arcsinh alone since 2026-11-28 (DebVAder's tanh on top bounded the input at 1 and flattened
# the cores of bright galaxies; arcsinh is logarithmic there, linear near zero, and never clipped). Set by data.Prepare from the configuration, so that the loaders and the models of
# a process always agree; empty = the inputs arrive normalised. The side is recognised by its channels: the Rubin
# bands, or 2 for Euclid (flux, validity; validity left as is).
INPUT_NORM = {}


def normalise_input(x):
    if not INPUT_NORM:
        return x
    c = x.shape[-1]
    r = INPUT_NORM["rubin"]
    if c == len(r):
        return ops.arcsinh(2.5 * x / ops.convert_to_tensor(r, dtype=x.dtype))
    if c == 2:
        f = ops.arcsinh(2.5 * x[..., :1] / ops.convert_to_tensor(INPUT_NORM["euclid"], dtype=x.dtype))
        return ops.concatenate([f, x[..., 1:]], axis=-1)
    raise ValueError(f"input with {c} channels: neither Rubin ({len(r)} bands) nor Euclid (2)")


def tril_size(d):
    return d * (d + 1) // 2


def tril_from_params(p, d, min_diag=1e-4):
    # (B, d(d+1)/2) -> lower-triangular (B, d, d) with a positive diagonal (softplus + min_diag). Row-major order of
    # the lower triangle, as numpy.tril_indices.
    rows, cols = np.tril_indices(d)
    idx = rows * d + cols
    B = ops.shape(p)[0]
    onehot = np.zeros((len(idx), d * d), np.float32)
    onehot[np.arange(len(idx)), idx] = 1.0
    flat = ops.matmul(p, ops.convert_to_tensor(onehot, dtype=p.dtype))
    L = ops.reshape(flat, (B, d, d))
    diag_mask = ops.convert_to_tensor(np.eye(d, dtype=np.float32), dtype=p.dtype)
    diag = ops.softplus(L) + min_diag
    return L * (1.0 - diag_mask) + diag * diag_mask


class ConvBlock(layers.Layer):
    # DebVAder level: conv 3x3 stride 1 + PReLU, conv 3x3 stride 2 + PReLU.
    def __init__(self, filters, **kw):
        super().__init__(**kw)
        self.c1 = layers.Conv2D(filters, 3, padding="same")
        self.a1 = layers.PReLU(shared_axes=[1, 2])
        self.c2 = layers.Conv2D(filters, 3, strides=2, padding="same")
        self.a2 = layers.PReLU(shared_axes=[1, 2])

    def call(self, x):
        return self.a2(self.c2(self.a1(self.c1(x))))


class UpBlock(layers.Layer):
    # Transposed level: conv-transpose 3x3 stride 2 + PReLU, conv 3x3 + PReLU.
    def __init__(self, filters, **kw):
        super().__init__(**kw)
        self.t = layers.Conv2DTranspose(filters, 3, strides=2, padding="same")
        self.a1 = layers.PReLU(shared_axes=[1, 2])
        self.c = layers.Conv2D(filters, 3, padding="same")
        self.a2 = layers.PReLU(shared_axes=[1, 2])

    def call(self, x):
        return self.a2(self.c(self.a1(self.t(x))))


class ConvEmbedder(keras.Model):
    # Image (B, n, n, C) -> embedding (B, out_dim). Four levels (n -> ceil(n / 16)), a 1x1 convolution to
    # `squeeze` channels, then one dense layer. dropout: rate applied to the embedding; mc_dropout=True keeps it
    # active at inference (BatchNormalization is not used anywhere, so no statistics can move).
    # cond (B, c): conditioning scalars (the standardised Rubin PSF moments, deblend.psf_condition) appended to the
    # embedding, after its dropout: output (B, out_dim + c). No weight depends on it, so the embedders of two
    # stages stay interchangeable (C2 and C3 start from copies of C1's / C2's).
    def __init__(self, out_dim=128, filters=(32, 64, 128, 256), squeeze=64, dropout=0.0, mc_dropout=False, **kw):
        super().__init__(**kw)
        self.blocks = [ConvBlock(f) for f in filters]
        self.squeeze = layers.Conv2D(squeeze, 1)
        self.sq_act = layers.PReLU(shared_axes=[1, 2])
        self.flat = layers.Flatten()
        self.dense = layers.Dense(out_dim)
        self.act = layers.PReLU()
        self.rate = float(dropout)
        self.mc_dropout = bool(mc_dropout)
        self.drop = layers.Dropout(self.rate) if self.rate > 0 else None

    def trunk(self, x):
        # the feature map of the last level (B-CLIP's interface, as FlatEmbedder.trunk)
        x = normalise_input(x)
        for b in self.blocks:
            x = b(x)
        return x

    def head_of(self, x, cond=None, training=False):
        h = self.act(self.dense(self.flat(self.sq_act(self.squeeze(x)))))
        if self.drop is not None:
            h = self.drop(h, training=bool(training) or self.mc_dropout)
        return with_cond(h, cond)

    def features(self, x, cond=None, training=False):
        f = self.trunk(x)
        return f, self.head_of(f, cond, training)

    def call(self, x, cond=None, training=False):
        return self.head_of(self.trunk(x), cond, training)


class FlatEmbedder(keras.Model):
    # Rubin VAE encoder "flat8" (2026-11-29, after scripts/inspect/encoder_probes.py: ellipticity and centroid became
    # less accessible at the 4 x 4 level, the 1x1 convolution and the 256-D embedding of ConvEmbedder). The first
    # three levels of ConvEmbedder (32, 64, 128 filters: 59 -> 30 -> 15 -> 8), then, instead of the fourth level, a
    # 3x3 convolution with 128 filters, stride 1, dilation 2, padding same, PReLU; no 1x1 convolution, no dense
    # embedding: flatten (8 x 8 x 128 = 8 192 for the Rubin stamps), then the PSF scalars appended (cond).
    # Generalised to every deblending model (2026-11-29, campaign dbl3): dilated = 0 leaves the dilated convolution
    # out; Euclid VIS (FLAT8["euclid"], "flat15"): 119 -> 60 -> 30 -> 15 + dilated, flatten 28 800; proj > 0 adds a compact
    # embedding Dense(proj) + PReLU after the flatten (students, C1 / C2 branches, K1), before the PSF; dropout as in
    # ConvEmbedder (applied to the embedding, before the PSF; mc_dropout keeps it at inference). The layers that are
    # not used are not created, so the flat8 Rubin VAE checkpoints (proj = 0) load unchanged.
    def __init__(self, filters=(32, 64, 128), dilated=128, dilation=2, proj=0, dropout=0.0, mc_dropout=False, **kw):
        super().__init__(**kw)
        self.blocks = [ConvBlock(f) for f in filters]
        if dilated:
            self.dil = layers.Conv2D(int(dilated), 3, padding="same", dilation_rate=int(dilation))
            self.dil_act = layers.PReLU(shared_axes=[1, 2])
        else:
            self.dil = None
        self.flat = layers.Flatten()
        self.proj = int(proj)
        if self.proj:
            self.dense = layers.Dense(self.proj)
            self.act = layers.PReLU()
        else:
            self.dense = None
        self.rate = float(dropout)
        self.mc_dropout = bool(mc_dropout)
        self.drop = layers.Dropout(self.rate) if self.rate > 0 else None

    def trunk(self, x, aux=None, extra=None):
        # The convolutional part: the feature map before the flatten (Rubin 8 x 8 x 128, VIS 15 x 15 x 128).
        # aux (B, n, n, k): extra input channels appended after the flux normalisation (the Rubin VAE's normalised
        # inverse variances, 2026-11-29).
        # extra (B, m, m, filters[-1]) (B-Oracle, 2026-12-01): added to the output of the first convolution of the
        # last ConvBlock (the input of the last downsampling, m x m = 15 x 15 for the Rubin stamps), before its
        # PReLU; extra = Conv2D_3x3(maps) is exactly the concatenation of the maps to that convolution's input.
        x = normalise_input(x)
        if aux is not None:
            x = ops.concatenate([x, ops.cast(aux, x.dtype)], axis=-1)
        for i, b in enumerate(self.blocks):
            if extra is not None and i == len(self.blocks) - 1:
                x = b.a2(b.c2(b.a1(b.c1(x) + ops.cast(extra, x.dtype))))
            else:
                x = b(x)
        if self.dil is not None:
            x = self.dil_act(self.dil(x))
        return x

    def features(self, x, cond=None, training=False, aux=None, extra=None):
        # (feature map, embedding) in one pass (B-CLIP, 2026-12-03: the contrastive head reads the map, the CFM the
        # embedding); the embedding is exactly call()'s
        f = self.trunk(x, aux, extra)
        return f, self.head_of(f, cond, training)

    def call(self, x, cond=None, training=False, aux=None, extra=None):
        return self.head_of(self.trunk(x, aux, extra), cond, training)

    def head_of(self, x, cond=None, training=False):
        # feature map -> flatten -> compact embedding -> dropout -> PSF appended
        h = self.flat(x)
        if self.dense is not None:
            h = self.act(self.dense(h))
        if self.drop is not None:
            h = self.drop(h, training=bool(training) or self.mc_dropout)
        return with_cond(h, cond)


# Backbones of the dbl3 campaign (architecture key "flat8"; definitive version 2026-11-29, Anna):
#   Rubin "flat8": 59 -> 30 -> 15 -> 8 (ConvBlocks 32, 64, 128), dilated 3x3 convolution (128, dilation 2),
#   flatten 8 x 8 x 128 = 8 192;
#   Euclid VIS "flat15": 119 -> 60 -> 30 -> 15 (ConvBlocks 32, 64, 128), the same dilated convolution, flatten
#   15 x 15 x 128 = 28 800 (one level less than Rubin, to keep the spatial resolution of VIS; its benefit is to be
#   shown). The first dbl3 Euclid definition (four levels to 8 x 8, no dilated convolution) never trained.
# No 1x1 convolution, no other downsampling; the compact embedding Dense(proj) + PReLU follows the flatten.
FLAT8 = dict(rubin=dict(filters=(32, 64, 128), dilated=128), euclid=dict(filters=(32, 64, 128), dilated=128))


def make_embedder(arch, side, out_dim, proj=None, dropout=0.0, mc_dropout=False, name=None, conv_filters=None):
    # arch "conv": ConvEmbedder(out_dim) (every model before dbl3); "flat8": FlatEmbedder of the side ("rubin" or
    # "euclid") with a compact embedding of proj (default out_dim; 0: none, the 8 192 values themselves).
    if arch == "conv":
        kw = dict(filters=tuple(conv_filters)) if conv_filters else {}
        return ConvEmbedder(out_dim, dropout=dropout, mc_dropout=mc_dropout, name=name, **kw)
    if arch != "flat8":
        raise ValueError(f"embedder architecture {arch!r}: conv or flat8")
    return FlatEmbedder(**FLAT8[side], proj=int(out_dim if proj is None else proj), dropout=dropout,
                        mc_dropout=mc_dropout, name=name)


def with_cond(h, cond):
    # [h, cond] on the last axis; h unchanged without conditioning.
    return h if cond is None else ops.concatenate([h, ops.cast(cond, h.dtype)], axis=-1)


class ConvDecoder(keras.Model):
    # Latent (B, d) -> mean image (B, n, n, C) in units of the per-band output scale (the caller multiplies by it).
    # cond (B, c): the PSF of the instrument this decoder reconstructs (Rubin decoders only), appended to z.
    # Dense to an s x s x filters[0] canvas, four transposed levels (s * 16 >= n), a linear 3x3 convolution to C
    # channels (no positivity constraint in this first campaign), then a centred crop to n x n.
    def __init__(self, n, channels, filters=(256, 128, 64, 32), hidden=256, **kw):
        super().__init__(**kw)
        self.n, self.channels = int(n), int(channels)
        self.s = int(math.ceil(self.n / 2 ** len(filters)))
        self.d1 = layers.Dense(hidden)
        self.a1 = layers.PReLU()
        self.d2 = layers.Dense(self.s * self.s * filters[0])
        self.a2 = layers.PReLU()
        self.reshape = layers.Reshape((self.s, self.s, filters[0]))
        self.ups = [UpBlock(f) for f in filters]
        self.out = layers.Conv2D(self.channels, 3, padding="same")
        canvas = self.s * 2 ** len(filters)
        lo = (canvas - self.n) // 2
        self.crop = layers.Cropping2D(((lo, canvas - self.n - lo), (lo, canvas - self.n - lo)))

    def call(self, z, cond=None):
        x = self.reshape(self.a2(self.d2(self.a1(self.d1(with_cond(z, cond))))))
        for u in self.ups:
            x = u(x)
        return self.crop(self.out(x))


class MLP(keras.Model):
    def __init__(self, widths, out_dim, activation="silu", **kw):
        super().__init__(**kw)
        self.hidden = [layers.Dense(w, activation=activation) for w in widths]
        self.out = layers.Dense(out_dim)

    def call(self, x):
        for h in self.hidden:
            x = h(x)
        return self.out(x)


class LatentResBlock(layers.Layer):
    # h + Dense(dim)(PReLU(Dense(hidden)(h))), dim = the input's, no activation after the sum (2026-11-28, GPT's
    # decision after the amortisation-gap diagnostics). The last Dense starts at zero (kernel and bias): a block
    # added to a trained encoder leaves its posteriors exactly unchanged until training moves it.
    def __init__(self, hidden=256, **kw):
        super().__init__(**kw)
        self.hidden = int(hidden)
        self.d1 = layers.Dense(self.hidden, name="d1")
        self.act = layers.PReLU(name="act")
        self.d2 = None

    def build(self, shape):
        self.d2 = layers.Dense(int(shape[-1]), kernel_initializer="zeros", bias_initializer="zeros", name="d2")

    def call(self, h):
        return h + self.d2(self.act(self.d1(h)))


class DiagGaussianHead(layers.Layer):
    # embedding -> (mu, log_var), diagonal Gaussian. log_var clipped to [-12, 8] for numerical safety.
    def __init__(self, d, **kw):
        super().__init__(**kw)
        self.d = int(d)
        self.dense = layers.Dense(2 * self.d)

    def call(self, h):
        p = self.dense(h)
        return p[:, :self.d], ops.clip(p[:, self.d:], -12.0, 8.0)


class MLPDiagGaussianHead(layers.Layer):
    # embedding -> Dense(hidden) -> PReLU -> Dense(2 d) -> (mu, log_var), log_var clipped to [-12, 8] after the last
    # projection, as DiagGaussianHead (2026-11-29, flat8 inference network: the probes lost e1, e2 and the centroids
    # between the dilated convolution and mu, and the latents optimised through the frozen decoder reach m ~ 0).
    # init_from_linear(W, b): the function of a linear head W x + b exactly, through ReLU(a) - ReLU(-a) = a: first
    # Dense [W, -W] / [b, -b], PReLU slopes 0 (trainable), last Dense [I; -I] with a zero bias (hidden = 2 x 2 d).
    def __init__(self, d, hidden, **kw):
        super().__init__(**kw)
        self.d = int(d)
        self.hidden = int(hidden)
        self.d1 = layers.Dense(self.hidden)
        self.act = layers.PReLU(alpha_initializer="zeros")
        self.d2 = layers.Dense(2 * self.d)

    def call(self, h):
        p = self.d2(self.act(self.d1(h)))
        return p[:, :self.d], ops.clip(p[:, self.d:], -12.0, 8.0)

    def init_from_linear(self, W, b):
        W, b = np.asarray(W, np.float32), np.asarray(b, np.float32)
        k = 2 * self.d
        if W.shape[1] != k or self.hidden != 2 * k:
            raise ValueError(f"exact initialisation needs hidden = 2 x {k} (got {self.hidden}) and a {k}-output "
                             f"linear head (got {W.shape[1]})")
        eye = np.eye(k, dtype=np.float32)
        self.d1.set_weights([np.concatenate([W, -W], 1), np.concatenate([b, -b])])
        self.act.set_weights([np.zeros_like(w) for w in self.act.get_weights()])
        self.d2.set_weights([np.concatenate([eye, -eye], 0), np.zeros(k, np.float32)])


class TriLGaussianHead(layers.Layer):
    # embedding -> (mu, L), full covariance Sigma = L L^T, L lower triangular with softplus diagonal.
    def __init__(self, d, **kw):
        super().__init__(**kw)
        self.d = int(d)
        # Starts near L = identity, mu = 0: a tiny kernel (1e-3 of the usual scale; exactly zero would make the
        # gradients towards the backbone vanish at the first step, and the lambda_D1 calibration with them) and a
        # bias putting every diagonal at softplus(0.5413) = 1. With a default initialisation, real-data embeddings
        # gave off-diagonal entries of +-7 over diagonals down to 1e-4; the triangular solves of the KL divergences
        # then amplified by ~(7 / 1e-4)^k and C2 started at KL ~1e35 / inf (pilot of 2026-11-27).
        rows, cols = np.tril_indices(self.d)
        bias = np.zeros(self.d + tril_size(self.d), np.float32)
        bias[self.d + np.flatnonzero(rows == cols)] = np.log(np.e - 1.0)
        self.dense = layers.Dense(self.d + tril_size(self.d),
                                  kernel_initializer=keras.initializers.VarianceScaling(scale=1e-6),
                                  bias_initializer=keras.initializers.Constant(bias))

    def call(self, h):
        p = self.dense(h)
        return p[:, :self.d], tril_from_params(p[:, self.d:], self.d)


def sample_diag(mu, log_var, seed, k=None):
    # z = mu + exp(log_var / 2) eps; k samples -> (B, k, d) else (B, d).
    if k is None:
        eps = keras.random.normal(ops.shape(mu), seed=seed)
        return mu + ops.exp(0.5 * log_var) * eps
    B, d = ops.shape(mu)[0], ops.shape(mu)[1]
    eps = keras.random.normal((B, k, d), seed=seed)
    return mu[:, None, :] + ops.exp(0.5 * log_var)[:, None, :] * eps


def sample_tril(mu, L, seed, k=None):
    if k is None:
        eps = keras.random.normal(ops.shape(mu), seed=seed)
        return mu + ops.squeeze(ops.matmul(L, eps[..., None]), -1)
    B, d = ops.shape(mu)[0], ops.shape(mu)[1]
    eps = keras.random.normal((B, k, d), seed=seed)
    return mu[:, None, :] + ops.einsum("bij,bkj->bki", L, eps)


class CentralAttention(keras.layers.Layer):
    # B-Attention (2026-12-03, Anna): single-query attention over the spatial tokens of the Rubin backbone's feature
    # map (8 x 8 x 128 = 64 tokens), a learnt positional embedding added to every token and one learnt query dedicated
    # to the central (the stamp is centred on it; nothing about the neighbours is given):
    #   t = tokens + pos;  a = softmax(q . (t W_k) / sqrt(key_dim)) over the 64 tokens;  c = sum a (t W_v)
    #   delta = c W_o + b_o, W_o and b_o initialised at zero: the residual it adds to the embedding starts at 0, so the
    #   model starts exactly as B; c is the central's representation (the contrastive anchor of B-Attention-CLIP).
    # call(f (B, h, w, C)) -> (delta (B, dim), c (B, dim), a (B, h w)).
    def __init__(self, dim=128, key_dim=64, **kw):
        super().__init__(**kw)
        self.dim, self.key_dim = int(dim), int(key_dim)

    def build(self, input_shape):
        n_tok, ch = int(input_shape[1]) * int(input_shape[2]), int(input_shape[3])
        init = keras.initializers
        self.pos = self.add_weight(shape=(n_tok, ch), initializer=init.RandomNormal(stddev=0.02), name="pos")
        self.query = self.add_weight(shape=(self.key_dim,), initializer=init.RandomNormal(stddev=1.0), name="query")
        self.wk = self.add_weight(shape=(ch, self.key_dim), initializer=init.GlorotUniform(), name="wk")
        self.wv = self.add_weight(shape=(ch, self.dim), initializer=init.GlorotUniform(), name="wv")
        self.wo = self.add_weight(shape=(self.dim, self.dim), initializer="zeros", name="wo")
        self.bo = self.add_weight(shape=(self.dim,), initializer="zeros", name="bo")
        super().build(input_shape)

    def call(self, f):
        sh = ops.shape(f)
        t = ops.reshape(f, (sh[0], -1, sh[-1])) + self.pos[None]
        k = ops.matmul(t, self.wk)
        v = ops.matmul(t, self.wv)
        a = ops.softmax(ops.matmul(k, self.query) / float(np.sqrt(self.key_dim)), axis=-1)
        c = ops.sum(a[..., None] * v, axis=1)
        return ops.matmul(c, self.wo) + self.bo, c, a
