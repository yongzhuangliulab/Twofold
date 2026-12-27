"""Residual network: a correction of the linear filter, trained on all sections of a tissue with held-out molecules."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

N_VALUES, N_COORDINATE, N_SPOT = 5, 5, 11     # inputs: values and descriptors of the coordinate, descriptors of the spot
TRAIN_DECODER, TRAIN_NETWORK, HELD_OUT, CORRECT = 902, 906, 901, 903      # separate random streams for the molecule splits


@dataclass
class Training:
    """Settings of the network and of the decoder scales; the defaults are those of the paper."""
    hidden: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_steps: int = 3000
    evaluate_every: int = 50
    patience: int = 12                        # evaluations without improvement before the training stops
    decoder_learning_rate: float = 1e-2
    decoder_max_steps: int = 1500
    decoder_evaluate_every: int = 25
    decoder_patience: int = 8
    decoder_scale: float = 0.5                # initial scale of the coordinates
    final_rate: float = 0.01                  # the learning rates decay to this fraction (cosine)
    held_out: float = 0.1                     # share of the spots of a section on which the loss is evaluated
    n_splits: int = 8                         # molecule splits over which the correction is averaged


class ResidualNetwork(nn.Module):
    """One linear map per coordinate plus a perceptron shared by all coordinates, spots and sections.
    The output is zero at the start, so the training starts from the linear filter."""

    def __init__(self, n_coordinates, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_coordinates, N_VALUES))
        self.bias = nn.Parameter(torch.zeros(n_coordinates))
        self.layer1 = nn.Linear(N_VALUES + N_COORDINATE + N_SPOT, hidden)
        self.layer2 = nn.Linear(hidden, hidden)
        self.layer3 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.layer3.weight)
        nn.init.zeros_(self.layer3.bias)

    def forward(self, values, coordinate, spot):
        """values: spots x K x 5; coordinate: K x 5; spot: spots x 11. Returns spots x K."""
        n, K, _ = values.shape
        linear = (values * self.weight[None]).sum(2) + self.bias[None]
        h = torch.cat([values, coordinate[None].expand(n, K, N_COORDINATE), spot[:, None].expand(n, K, N_SPOT)], 2)
        return linear + self.layer3(torch.tanh(self.layer2(torch.tanh(self.layer1(h)))))[:, :, 0]


def _zscore(u):
    mean = u.mean(0, keepdim=True)
    sd = (u - mean).pow(2).mean(0, keepdim=True).sqrt()
    ok = sd >= 1e-6
    return (u - mean) / torch.where(ok, sd, torch.ones_like(sd)) * ok


def _sd(v):
    return (v - v.mean(0, keepdim=True)).pow(2).mean(0).sqrt()


class CountModel:
    """Predicts the counts of one half of the molecules from the other half.

    The fixed parts are the directions, the linear filter of every section and a decoder whose loadings are the
    cross-fitted directions, so the decoder of a spot has not seen the spot. The network adds the correction.

    counts : one matrix per section (spots x genes, the same genes in all sections)
    genes  : indices of the highly variable genes
    rings  : per section, the binary adjacency matrices of the first, second and third ring
    folds  : per section, the fold of every spot
    directions, filters : results of crossfit_directions and linear_filter
    """

    def __init__(self, counts, genes, rings, folds, directions, filters, training=None, device="auto"):
        self.p = training or Training()
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        V = [directions[f] for f in sorted(directions)]
        self.n_folds, (self.n_genes, self.K) = len(V), V[0].shape
        self.V = self._tensor(np.concatenate(V, 1))                                       # genes x (folds * K)
        n = np.array([C.shape[0] for C in counts], float)
        self.weight = n / n.sum()                                                         # probability of a section in a step
        self.scale = float((self.weight * np.array([f.scale for f in filters])).sum()) or 1.0
        self.rank = torch.arange(self.K, device=self.device, dtype=torch.float32) / float(self.K)
        self.sections = [self._section(i, C[:, genes].toarray(), np.asarray(C.sum(1)).ravel(), *rest)
                         for i, (C, *rest) in enumerate(zip(counts, rings, folds, filters))]
        self.decoder = self._fit_decoder()

    # ---------------------------------------------------------------------------------------------- data
    def _tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.device)

    def _sparse(self, A):
        A = sp.coo_matrix(A)
        return torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), A.shape, device=self.device).coalesce()

    def _section(self, i, H, library, rings, folds, fitted):
        n = len(H)
        held_out = np.zeros(n, bool)
        held_out[np.random.default_rng([0, 1811, i]).permutation(n)[:max(int(round(self.p.held_out * n)), 1)]] = True
        fold = np.searchsorted(fitted.folds, folds)
        order = np.argsort(fold, kind="stable")
        return SimpleNamespace(
            n=n, counts=self._tensor(H), rest=self._tensor(library - H.sum(1)),           # variable genes; sum of all others
            base=self._tensor(np.log((H.sum(0) + 0.5) / (library.sum() + 0.5 * H.shape[1]))),
            held_out=self._tensor(held_out, torch.bool), train=self._tensor(~held_out, torch.bool),
            fold=self._tensor(fold, torch.long),
            spots_of_fold=[self._tensor(order[fold[order] == f], torch.long) for f in range(self.n_folds)],
            back=self._tensor(np.argsort(order, kind="stable"), torch.long),
            rings=[self._sparse(A) for A in rings],
            degrees=[self._tensor(np.maximum(np.asarray(sp.csr_matrix(A).sum(1)).ravel(), 1.0)) for A in rings],
            kappa=self._tensor(fitted.kappa), beta=self._tensor(fitted.beta), library_mean=fitted.library_mean,
            library_sd=fitted.library_sd, sd=self._tensor(fitted.sd), agreement=self._tensor(fitted.agreement))

    def _generator(self, seed, stream, section=0, k=0):
        value = np.random.default_rng([int(seed), stream, section, k]).integers(2 ** 31 - 1)
        return torch.Generator(device=self.device).manual_seed(int(value))

    def _split(self, s, generator):
        half = torch.full((1,), 0.5, device=self.device)
        A = torch.binomial(s.counts, half.expand_as(s.counts), generator=generator)
        rest = torch.binomial(s.rest, half.expand_as(s.rest), generator=generator)
        return (A, rest), (s.counts - A, s.rest - rest)

    # ---------------------------------------------------------------------------------------------- model
    def _inputs(self, s, H, rest):
        """For one half of the molecules: the prediction of the linear filter and the inputs of the network."""
        library = H.sum(1) + rest
        libraries = [library] + [torch.sparse.mm(A, library[:, None])[:, 0] for A in s.rings]
        X = _zscore(torch.log1p(1e4 * H / library.clamp(min=1.0)[:, None]))
        a = (X @ self.V).view(s.n, self.n_folds, self.K)[torch.arange(s.n, device=self.device), s.fold]
        m1, m2, m3 = (torch.sparse.mm(A, a) / d[:, None] for A, d in zip(s.rings, s.degrees))
        l = (torch.log(library.clamp(min=1.0)) - s.library_mean) / s.library_sd
        shared = torch.cat([m1, m2, l[:, None], torch.ones_like(l)[:, None]], 1)
        z = torch.zeros_like(a)
        for f in range(self.n_folds):
            z = z + (s.fold == f)[:, None] * (a * s.kappa[f][None, :] + shared @ s.beta[f])

        sd = s.sd[None, :]
        values = torch.stack([a / sd, m1 / sd, m2 / sd, m3 / sd, z / sd], 2)
        coordinate = torch.stack([s.agreement, _sd(m1) / s.sd, _sd(m2) / s.sd, _sd(z) / s.sd, self.rank], 1)
        log_libraries = torch.log(torch.stack(libraries, 1).clamp(min=1.0))
        w = (s.agreement / s.agreement.sum().clamp(min=1e-6))[None, :]
        difference = torch.stack([(w * (d / sd) ** 2).sum(1) for d in (a - m1, m1 - m2, a)], 1)
        spot = torch.cat([_zscore(log_libraries), (log_libraries - 7.0) / 3.0, torch.log1p(difference)], 1)
        return z, (values, coordinate, spot)

    def _correction(self, network, s, inputs):
        """Output of the network in units of the decoder."""
        return network(*inputs) * (s.sd / self.scale)[None, :]

    def _loss(self, s, given, target, rows, decoder, network):
        """Poisson negative log-likelihood of the target half in the given rows, and its number of molecules."""
        z, inputs = self._inputs(s, *given)
        zeta = z / self.scale
        if network is not None:
            zeta = zeta + self._correction(network, s, inputs)
        change = torch.cat([zeta[rows_f] @ decoder[:, f, :] for f, rows_f in enumerate(s.spots_of_fold)], 0)[s.back]
        H, rest = target
        log_rate = torch.log((H.sum(1) + rest).clamp(min=1.0))[:, None] + (s.base[None, :] + change)
        return (torch.exp(log_rate) - H * log_rate)[rows].sum(), H[rows].sum()

    def _held_out_loss(self, decoder, network):
        total = molecules = 0.0
        with torch.no_grad():
            for i, s in enumerate(self.sections):
                for k in range(2):
                    a, b = self._split(s, self._generator(0, HELD_OUT, i, k))
                    for given, target in ((a, b), (b, a)):
                        value, count = self._loss(s, given, target, s.held_out, decoder, network)
                        total += float(value)
                        molecules += float(count)
        return total / max(molecules, 1.0)

    # ---------------------------------------------------------------------------------------------- training
    def _optimize(self, parameters, model, rng, generator, learning_rate, weight_decay, max_steps, evaluate_every, patience):
        """Adam with cosine decay. Every step draws one section and splits its counts anew; the parameters with the lowest
        loss on the held-out spots are kept. `model` returns (decoder, network). Returns the number of steps kept."""
        optimizer = torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
        best = self._held_out_loss(*model())
        state, best_step, waited = [p.detach().clone() for p in parameters], 0, 0
        for step in range(max_steps):
            decay = self.p.final_rate + (1.0 - self.p.final_rate) * 0.5 * (1.0 + np.cos(np.pi * step / max_steps))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * decay
            s = self.sections[int(rng.choice(len(self.sections), p=self.weight))]
            a, b = self._split(s, generator)
            current = model()
            loss_ab, n_b = self._loss(s, a, b, s.train, *current)
            loss_ba, n_a = self._loss(s, b, a, s.train, *current)
            loss = (loss_ab + loss_ba) / (n_a + n_b).clamp(min=1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % evaluate_every == 0:
                value = self._held_out_loss(*model())
                if value < best - 1e-7:
                    best, state, best_step, waited = value, [p.detach().clone() for p in parameters], step + 1, 0
                else:
                    waited += 1
                    if waited >= patience:
                        break
        with torch.no_grad():
            for p, kept in zip(parameters, state):
                p.copy_(kept)
        return best_step

    def _fit_decoder(self):
        """One scale per coordinate and one per gene, fitted without the correction and then frozen.
        Returns K x folds x genes."""
        p = self.p
        V = self.V.view(self.n_genes, self.n_folds, self.K).permute(2, 1, 0).contiguous()
        coordinate = nn.Parameter(torch.full((self.K,), float(np.log(p.decoder_scale)), device=self.device))
        gene = nn.Parameter(torch.zeros(self.n_genes, device=self.device))

        def decoder():
            return torch.exp(coordinate)[:, None, None] * V * torch.exp(gene)[None, None, :]

        self._optimize([coordinate, gene], lambda: (decoder(), None), np.random.default_rng([0, 1911]),
                       self._generator(0, TRAIN_DECODER), p.decoder_learning_rate, 0.0, p.decoder_max_steps,
                       p.decoder_evaluate_every, p.decoder_patience)
        return decoder().detach()

    def fit_network(self, seed=0):
        """Trains the correction. Returns the network, or None if no step lowered the held-out loss."""
        p = self.p
        torch.manual_seed(1000 * int(seed) + 192)
        network = ResidualNetwork(self.K, p.hidden).to(self.device)
        steps = self._optimize(list(network.parameters()), lambda: (self.decoder, network),
                               np.random.default_rng([int(seed), 1912, 1]), self._generator(seed, TRAIN_NETWORK),
                               p.learning_rate, p.weight_decay, p.max_steps, p.evaluate_every, p.patience)
        return network if steps > 0 else None

    def correct(self, network, section, seed=0):
        """Correction of the denoised scores of a section (spots x K), averaged over splits and both halves."""
        s = self.sections[section]
        total = torch.zeros((s.n, self.K), device=self.device)
        with torch.no_grad():
            for k in range(self.p.n_splits):
                for half in self._split(s, self._generator(seed, CORRECT, section, k)):
                    total += self._correction(network, s, self._inputs(s, *half)[1])
        return self.scale * (total / (2 * self.p.n_splits)).double().cpu().numpy()
