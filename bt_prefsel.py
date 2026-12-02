#!/usr/bin/env python3
"""Core CPU library for low-rank Bradley-Terry user embeddings and LLM judge fusion.

Implements the non-LLM preference modeling framework from:
    "Which Comparisons Should a Frozen Judge See? Posterior-Matched Selection vs. Low-Rank BT"
    Xiangyu Dong, Yicheng Zhang — Stanford CS329H (Fall 2026)

Modules included in this single-file CPU library:
    1. Strictly odd bounded style features (`style9`):
       `extract_style9`, `fit_style9_rms`, `transform_style9_pairs`
    2. Low-rank Bradley-Terry factor model (nuclear-norm equivalent regularization):
       `LowRankBTSurrogate`, `fit_low_rank_bt`, `svd_style_decomposition`
    3. Float64 damped-Newton Laplace posterior inference (~0.13 ms/user):
       `laplace_posterior`, `fit_user_laplace`, `dynamic_subset_weights`
    4. K-shot demonstration selectors (Bayesian & baseline):
       `select_coreset`, `select_qproj`, `select_fisher`, `select_dopt`,
       `select_eopt`, `select_semantic`, `select_w0_surprise`, `select_random`
    5. Clipped log-odds A/B debiasing, non-negative fusion, and uncertainty routing:
       `logit_clip`, `clipped_logit_average`, `fit_nonnegative_fusion`,
       `probit_margin`, `route_by_uncertainty`
    6. User-cluster statistical inference:
       `fair_user_macro`, `paired_signflip_permutation`, `user_cluster_bootstrap`,
       `holm_bonferroni`
    7. Mathematical invariant self-test suite (`run_self_tests`) and synthetic CPU
       quickstart covering Roles 1-3 (`run_quickstart`).

Usage:
    python3 bt_prefsel.py
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

# ---------------------------------------------------------------------------
# 1. Strictly Odd Bounded Style Features (style9)
# ---------------------------------------------------------------------------

STYLE9_NAMES: tuple[str, ...] = (
    "log_chars",
    "log_words",
    "log_lines",
    "log_bullets",
    "log_bold",
    "log_hedges",
    "log_qmark",
    "log_exclam",
    "mean_word_len",
)

_WORD_RE = re.compile(r"\b\w+\b")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")
_BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")
_HEDGE_RE = re.compile(
    r"\b(?:"
    r"might|may|could|perhaps|possibly|probably|likely|unlikely|"
    r"seem|seems|seemed|appear|appears|appeared|generally|typically|"
    r"often|sometimes|usually|occasionally|however|although|though|"
    r"depends|depending|arguably|roughly|approximately|suggest|suggests|"
    r"tend|tends|somewhat|relatively|partially|potentially|uncertain"
    r")\b",
    flags=re.IGNORECASE,
)


def extract_style9(text: str) -> np.ndarray:
    """Extract the 9 deterministic response-level style statistics.

    Features (in exact order matching ``STYLE9_NAMES``):
        0. ``log(1 + chars)``
        1. ``log(1 + words)``
        2. ``log(1 + lines)``
        3. ``log(1 + bullets)``
        4. ``log(1 + bold)``
        5. ``log(1 + hedges)``
        6. ``log(1 + "?")``
        7. ``log(1 + "!")``
        8. mean word length (0.0 for empty text)

    Args:
        text: Response text (``None`` is coerced to empty string).

    Returns:
        1-D ``float64`` NumPy array of shape ``(9,)``.
    """
    s = "" if text is None else str(text)
    n_chars = len(s)
    words = _WORD_RE.findall(s)
    n_words = len(words)
    n_lines = len(s.splitlines()) if s else 0
    n_bullets = len(_BULLET_RE.findall(s))
    n_bold = len(_BOLD_RE.findall(s))
    n_hedges = len(_HEDGE_RE.findall(s))
    n_qmark = s.count("?")
    n_exclam = s.count("!")
    mean_wlen = float(sum(len(w) for w in words) / n_words) if n_words > 0 else 0.0

    return np.array(
        [
            math.log1p(n_chars),
            math.log1p(n_words),
            math.log1p(n_lines),
            math.log1p(n_bullets),
            math.log1p(n_bold),
            math.log1p(n_hedges),
            math.log1p(n_qmark),
            math.log1p(n_exclam),
            mean_wlen,
        ],
        dtype=np.float64,
    )


def _raw_style9_diffs(chosen: Sequence[str], rejected: Sequence[str]) -> np.ndarray:
    """Compute raw pairwise style feature differences ``s(chosen) - s(rejected)``."""
    if len(chosen) != len(rejected):
        raise ValueError(
            f"chosen and rejected must have equal length, got {len(chosen)} and {len(rejected)}."
        )
    if len(chosen) == 0:
        return np.zeros((0, 9), dtype=np.float64)
    diffs = np.empty((len(chosen), 9), dtype=np.float64)
    for i, (c_txt, r_txt) in enumerate(zip(chosen, rejected)):
        diffs[i] = extract_style9(c_txt) - extract_style9(r_txt)
    return diffs


def fit_style9_rms(
    chosen: Sequence[str],
    rejected: Sequence[str],
    eps: float = 1e-8,
) -> np.ndarray:
    """Fit per-feature root-mean-square (RMS) scales strictly on training pairs.

    No mean subtraction is applied so that the downstream ``tanh`` transform
    remains strictly odd under candidate swap ``(chosen, rejected) -> (rejected, chosen)``.

    Args:
        chosen: Training preferred response texts.
        rejected: Training rejected response texts.
        eps: Positive lower floor preventing division by zero on constant features.

    Returns:
        1-D ``float64`` array of shape ``(9,)`` containing strictly positive RMS scales.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}.")
    diffs = _raw_style9_diffs(chosen, rejected)
    if diffs.shape[0] == 0:
        raise ValueError("Cannot fit style9 RMS on an empty list of pairs.")
    rms = np.sqrt(np.mean(diffs * diffs, axis=0))
    return np.maximum(rms, float(eps))


def transform_style9_pairs(
    chosen: Sequence[str],
    rejected: Sequence[str],
    rms: np.ndarray,
    scale: float = 0.25,
    c: float = 1.5,
) -> np.ndarray:
    """Map response pairs to strictly odd bounded ``style9`` difference vectors.

    Computes ``scale * tanh((s(chosen) - s(rejected)) / (c * rms))``, which lies
    strictly in ``[-scale, +scale]^9`` (default ``[-0.25, +0.25]^9``) and satisfies
    ``f(b, a) == -f(a, b)`` identically.

    Args:
        chosen: Preferred response texts (or Slot-A texts).
        rejected: Rejected response texts (or Slot-B texts).
        rms: Training-split RMS vector of shape ``(9,)`` from :func:`fit_style9_rms`.
        scale: Output bound magnitude (default ``0.25``).
        c: Denominator scale multiplier inside ``tanh`` (default ``1.5``).

    Returns:
        2-D ``float64`` array of shape ``(N, 9)``.
    """
    rms_arr = np.asarray(rms, dtype=np.float64)
    if rms_arr.shape != (9,):
        raise ValueError(f"rms must have shape (9,), got {rms_arr.shape}.")
    if np.any(rms_arr <= 0.0) or not np.all(np.isfinite(rms_arr)):
        raise ValueError("rms entries must be finite and strictly positive.")
    if scale <= 0.0 or c <= 0.0:
        raise ValueError(f"scale and c must be positive, got scale={scale}, c={c}.")

    diffs = _raw_style9_diffs(chosen, rejected)
    return float(scale) * np.tanh(diffs / (float(c) * rms_arr[None, :]))


# Alias for convenience
compute_style9 = transform_style9_pairs


# ---------------------------------------------------------------------------
# 2. Low-Rank Bradley-Terry Factor Model
# ---------------------------------------------------------------------------


@dataclass
class LowRankBTSurrogate:
    """Frozen low-rank Bradley-Terry preference surrogate ``(w0, P)``.

    Models the log-odds that user ``u`` prefers candidate 1 over candidate 2 as:
        ``eta_{u, i} = w0^T delta_phi_i + z_u^T (P delta_phi_i)``
    with prior ``z_u ~ N(0, I_r)``.

    Attributes:
        w0: Global population weights of shape ``(d,)``.
        P: Shared user subspace projection matrix of shape ``(r, d)``.
        n_style: Number of trailing style features in ``delta_phi`` (default 9).
        lw_sem: L2 penalty applied to semantic entries of ``w0``.
        lw_sty: L2 penalty applied to style entries of ``w0``.
        lambda_p: Frobenius penalty applied to ``P``.
        train_user_z: Optional fitted training user embeddings of shape ``(U, r)``.
        fit_time_sec: Wall-clock CPU fitting time in seconds.
    """

    w0: np.ndarray
    P: np.ndarray
    n_style: int = 9
    lw_sem: float = 1.0
    lw_sty: float = 1.0
    lambda_p: float = 50.0
    train_user_z: np.ndarray | None = None
    fit_time_sec: float = 0.0

    def __post_init__(self) -> None:
        self.w0 = np.asarray(self.w0, dtype=np.float64)
        self.P = np.asarray(self.P, dtype=np.float64)
        if self.w0.ndim != 1:
            raise ValueError(f"w0 must be 1-D, got shape {self.w0.shape}.")
        if self.P.ndim != 2 or self.P.shape[1] != self.w0.shape[0]:
            raise ValueError(
                f"P must have shape (r, {self.w0.shape[0]}), got {self.P.shape}."
            )
        if self.n_style < 0 or self.n_style > self.w0.shape[0]:
            raise ValueError(
                f"n_style={self.n_style} is out of bounds for d={self.w0.shape[0]}."
            )

    @property
    def rank(self) -> int:
        """Nominal latent rank ``r``."""
        return int(self.P.shape[0])

    @property
    def dim(self) -> int:
        """Input feature dimension ``d``."""
        return int(self.w0.shape[0])

    def project(self, X: np.ndarray) -> np.ndarray:
        """Project pairwise difference features ``X`` into the ``r``-D user subspace.

        Args:
            X: Feature matrix of shape ``(N, d)`` or single vector of shape ``(d,)``.

        Returns:
            Projected array of shape ``(N, r)`` (or ``(r,)`` for 1-D input).
        """
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"Expected feature dim {self.dim}, got {arr.shape[0]}.")
            return self.P @ arr
        if arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ValueError(f"Expected feature dim {self.dim}, got {arr.shape[1]}.")
            return arr @ self.P.T
        raise ValueError(f"X must be 1-D or 2-D, got ndim={arr.ndim}.")

    def pop_logits(self, X: np.ndarray) -> np.ndarray:
        """Compute population baseline logits ``w0^T delta_phi``.

        Args:
            X: Feature matrix of shape ``(N, d)`` or single vector of shape ``(d,)``.

        Returns:
            Population logits of shape ``(N,)`` (or scalar ``float`` for 1-D input).
        """
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"Expected feature dim {self.dim}, got {arr.shape[0]}.")
            return float(arr @ self.w0)
        if arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ValueError(f"Expected feature dim {self.dim}, got {arr.shape[1]}.")
            return arr @ self.w0
        raise ValueError(f"X must be 1-D or 2-D, got ndim={arr.ndim}.")

    def decompose_logits(
        self, X: np.ndarray, z_u: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Decompose BT logits into total, semantic, style, and personalized components.

        Args:
            X: Feature matrix of shape ``(N, d)``.
            z_u: Optional user embedding of shape ``(r,)``. Defaults to zeros.

        Returns:
            Dictionary with keys ``eta_full``, ``eta_sem``, ``eta_sty``,
            and ``eta_pers``, each of shape ``(N,)``.
        """
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"X must have shape (N, {self.dim}), got {arr.shape}.")
        split = self.dim - self.n_style
        eta_sem = arr[:, :split] @ self.w0[:split] if split > 0 else np.zeros(len(arr))
        eta_sty = (
            arr[:, split:] @ self.w0[split:] if self.n_style > 0 else np.zeros(len(arr))
        )
        if z_u is None or self.rank == 0:
            eta_pers = np.zeros(len(arr), dtype=np.float64)
        else:
            zu = np.asarray(z_u, dtype=np.float64)
            if zu.shape != (self.rank,):
                raise ValueError(f"z_u must have shape ({self.rank},), got {zu.shape}.")
            eta_pers = self.project(arr) @ zu
        return {
            "eta_full": eta_sem + eta_sty + eta_pers,
            "eta_sem": eta_sem,
            "eta_sty": eta_sty,
            "eta_pers": eta_pers,
        }

    # Backward-compatible alias
    decomposed_logits = decompose_logits

    def svd_summary(self) -> dict[str, Any]:
        """Compute exact SVD spectrum, effective ranks, and trailing ``style9`` energy share."""
        return svd_style_decomposition(self.P, n_style_dims=self.n_style)


def svd_style_decomposition(
    P: np.ndarray,
    n_style_dims: int = 9,
) -> dict[str, Any]:
    """Compute exact SVD spectrum, effective ranks, and trailing style-energy share of ``P``.

    Args:
        P: Shared user subspace projection matrix of shape ``(r, d)``.
        n_style_dims: Number of trailing style feature dimensions (default ``9``).

    Returns:
        Dictionary with keys ``singular_values``, ``r_eff_abs``, ``r_eff_rel``,
        ``style_energy_share``, ``style_energy_pct``, ``sv1_style_share``, and
        ``per_mode_style_share``.
    """
    P_arr = np.asarray(P, dtype=np.float64)
    if P_arr.ndim != 2:
        raise ValueError(f"P must be 2-D (r, d), got shape {P_arr.shape}.")
    r, d = P_arr.shape
    if n_style_dims < 0 or n_style_dims > d:
        raise ValueError(f"n_style_dims={n_style_dims} is out of bounds for d={d}.")
    if r == 0:
        return {
            "singular_values": np.zeros(0, dtype=np.float64),
            "r_eff_abs": 0,
            "r_eff_rel": 0,
            "style_energy_share": 0.0,
            "style_energy_pct": 0.0,
            "sv1_style_share": 0.0,
            "per_mode_style_share": np.zeros(0, dtype=np.float64),
        }
    _, s, vt = np.linalg.svd(P_arr, full_matrices=False)
    V = vt.T
    total_energy = float(np.sum(s * s))
    if total_energy <= 1e-18 or n_style_dims == 0:
        sty_sq = np.zeros(len(s), dtype=np.float64)
        style_share = 0.0
        sv1_style = 0.0
    else:
        sty_sq = np.sum(V[-n_style_dims:, :] ** 2, axis=0)
        style_share = float(np.sum((s * s) * sty_sq) / total_energy)
        sv1_style = float(
            np.sum(V[-n_style_dims:, 0] ** 2) / np.sum(V[:, 0] ** 2)
        )
    r_eff_abs = int(np.sum(s > 0.10))
    r_eff_rel = int(np.sum(s > 0.10 * s[0])) if len(s) > 0 and s[0] > 0 else 0
    return {
        "singular_values": s,
        "r_eff_abs": r_eff_abs,
        "r_eff_rel": r_eff_rel,
        "style_energy_share": style_share,
        "style_energy_pct": style_share * 100.0,
        "sv1_style_share": sv1_style,
        "per_mode_style_share": sty_sq,
    }


def fit_low_rank_bt(
    X: np.ndarray,
    user_ids: Sequence[Any] | np.ndarray,
    rank: int = 8,
    lw_sem: float | None = None,
    lw_sty: float | None = None,
    lambda_p: float = 50.0,
    n_style: int = 9,
    y: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
    adam_steps: int = 120,
    adam_lr: float = 0.05,
    max_lbfgs_iter: int = 200,
    seed: int = 0,
    n_users: int | None = None,
    lambda_w_sem: float | None = None,
    lambda_w_style: float | None = None,
    weights: np.ndarray | None = None,
) -> tuple[LowRankBTSurrogate, dict[str, Any]]:
    """Fit the shared low-rank Bradley-Terry surrogate ``(w0, P, {z_u})`` on CPU.

    Minimizes the weighted logistic loss with nuclear-norm-equivalent regularization:
        ``sum_i w_i log(1 + exp(-s_i * eta_i)) + lw_sem ||w0_sem||^2 + lw_sty ||w0_sty||^2
          + lambda_p ||P||_F^2 + 0.5 * sum_u ||z_u||^2``
    where ``eta_i = w0^T x_i + z_{u(i)}^T (P x_i)`` and ``s_i = 2 y_i - 1`` (default
    ``s_i = +1`` for winner-first pairs). When ``rank == 0``, fits pure population BT.

    Optimization uses cosine-scheduled Adam warm-up followed by exact-gradient L-BFGS-B.

    Args:
        X: Pairwise difference matrix of shape ``(N, d)``.
        user_ids: User identifiers of length ``N``.
        rank: Latent rank ``r >= 0`` (0 fits population-only BT).
        lw_sem: L2 penalty weight on semantic entries of ``w0`` (default ``1.0``;
            alias ``lambda_w_sem``).
        lw_sty: L2 penalty weight on trailing ``n_style`` entries of ``w0`` (default ``1.0``;
            alias ``lambda_w_style``).
        lambda_p: Frobenius penalty on ``P`` (inducing nuclear norm ``sqrt(2*lambda_p)||P^T Z||_*``).
        n_style: Number of trailing style features in ``X`` (clamped to ``min(n_style, d)``).
        y: Optional binary labels in ``{0, 1}`` of shape ``(N,)``. If ``None``, pairs are
            assumed winner-first (``y = 1`` for all rows).
        sample_weights: Optional non-negative per-pair weights of shape ``(N,)`` (e.g.,
            inverse turn multiplicity ``1 / n_pairs(turn)``; alias ``weights``). Defaults to ones.
        adam_steps: Cosine-scheduled Adam warm-up steps for ``rank > 0``.
        adam_lr: Peak Adam learning rate.
        max_lbfgs_iter: Maximum L-BFGS-B iterations.
        seed: Deterministic random seed for subspace initialization.
        n_users: Optional explicit number of training users (used when ``user_ids`` are
            already contiguous integer indices ``0..n_users-1``).
        lambda_w_sem: Alias for ``lw_sem``.
        lambda_w_style: Alias for ``lw_sty``.
        weights: Alias for ``sample_weights``.

    Returns:
        Tuple ``(surrogate, info)`` containing the fitted :class:`LowRankBTSurrogate`
        and a diagnostic dictionary (``fit_time_sec``, ``final_loss``, ``n_lbfgs_iter``,
        ``converged``, ``n_users``, ``n_pairs``, ``rank``).
    """
    t0 = time.perf_counter()
    if lw_sem is not None and lambda_w_sem is not None and float(lw_sem) != float(lambda_w_sem):
        raise ValueError(f"Conflicting lw_sem={lw_sem} and lambda_w_sem={lambda_w_sem}.")
    if lw_sty is not None and lambda_w_style is not None and float(lw_sty) != float(lambda_w_style):
        raise ValueError(f"Conflicting lw_sty={lw_sty} and lambda_w_style={lambda_w_style}.")
    if sample_weights is not None and weights is not None:
        raise ValueError("Pass only one of sample_weights or weights, not both.")

    eff_lw_sem = 1.0 if (lw_sem is None and lambda_w_sem is None) else float(
        lambda_w_sem if lw_sem is None else lw_sem
    )
    eff_lw_sty = 1.0 if (lw_sty is None and lambda_w_style is None) else float(
        lambda_w_style if lw_sty is None else lw_sty
    )
    eff_weights = weights if sample_weights is None else sample_weights

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError(f"X must be a non-empty 2-D array, got shape {X_arr.shape}.")
    n_pairs, d = X_arr.shape
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}.")
    if eff_lw_sem < 0.0 or eff_lw_sty < 0.0 or lambda_p < 0.0:
        raise ValueError("Regularization weights lw_sem, lw_sty, lambda_p must be >= 0.")

    if y is not None:
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.shape != (n_pairs,):
            raise ValueError(f"y must have shape ({n_pairs},), got {y_arr.shape}.")
        signs = np.where(y_arr > 0.5, 1.0, -1.0)
        X_signed = X_arr * signs[:, None]
    else:
        X_signed = X_arr

    if eff_weights is None:
        w_pair = np.ones(n_pairs, dtype=np.float64)
    else:
        w_pair = np.asarray(eff_weights, dtype=np.float64)
        if w_pair.shape != (n_pairs,) or np.any(w_pair < 0.0):
            raise ValueError(
                f"sample_weights must be non-negative with shape ({n_pairs},)."
            )

    n_sty = min(int(n_style), d)
    lw_vec = np.full(d, eff_lw_sem, dtype=np.float64)
    if n_sty > 0:
        lw_vec[d - n_sty :] = eff_lw_sty

    uid_arr = np.asarray(user_ids)
    if uid_arr.shape != (n_pairs,):
        raise ValueError(
            f"user_ids must have length {n_pairs}, got shape {uid_arr.shape}."
        )

    # Pure population model (rank == 0): strictly convex L2-regularized logistic regression
    if rank == 0:
        def pop_loss_and_grad(w0: np.ndarray) -> tuple[float, np.ndarray]:
            eta = X_signed @ w0
            loss = float(np.sum(w_pair * np.logaddexp(0.0, -eta)) + np.sum(lw_vec * w0 * w0))
            resid = w_pair * expit(-eta)
            grad = -(X_signed.T @ resid) + 2.0 * lw_vec * w0
            return loss, grad

        res = minimize(
            pop_loss_and_grad,
            x0=np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_lbfgs_iter, "ftol": 1e-12, "gtol": 1e-8},
        )
        fit_sec = time.perf_counter() - t0
        n_u_eff = int(n_users) if n_users is not None else int(len(np.unique(uid_arr)))
        surrogate = LowRankBTSurrogate(
            w0=res.x.copy(),
            P=np.zeros((0, d), dtype=np.float64),
            n_style=n_sty,
            lw_sem=eff_lw_sem,
            lw_sty=eff_lw_sty,
            lambda_p=lambda_p,
            train_user_z=None,
            fit_time_sec=fit_sec,
        )
        info = {
            "fit_time_sec": fit_sec,
            "final_loss": float(res.fun),
            "n_lbfgs_iter": int(getattr(res, "nit", 0)),
            "converged": bool(res.success),
            "n_users": n_u_eff,
            "n_pairs": int(n_pairs),
            "rank": 0,
        }
        return surrogate, info

    # Encode user_ids to contiguous integer indices 0..U-1
    if n_users is not None:
        if int(n_users) < 1:
            raise ValueError(f"n_users must be >= 1, got {n_users}.")
        if (
            np.issubdtype(uid_arr.dtype, np.integer)
            and int(uid_arr.min()) >= 0
            and int(uid_arr.max()) < int(n_users)
        ):
            u_idx = uid_arr.astype(np.int64)
            n_u = int(n_users)
        else:
            _, u_idx = np.unique(uid_arr, return_inverse=True)
            n_u = max(int(n_users), int(u_idx.max()) + 1)
    else:
        _, u_idx = np.unique(uid_arr, return_inverse=True)
        n_u = int(u_idx.max()) + 1

    # Parameter packing: [w0 (d), P (r*d), Z (U*r)]
    r = int(rank)
    sz_w0 = d
    sz_P = r * d
    sz_Z = n_u * r
    n_params = sz_w0 + sz_P + sz_Z

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w0 = theta[:sz_w0]
        P = theta[sz_w0 : sz_w0 + sz_P].reshape(r, d)
        Z = theta[sz_w0 + sz_P :].reshape(n_u, r)
        return w0, P, Z

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w0, P, Z = unpack(theta)
        XP = X_signed @ P.T  # (N, r)
        Z_pair = Z[u_idx]  # (N, r)
        eta = X_signed @ w0 + np.sum(XP * Z_pair, axis=1)

        data_loss = float(np.sum(w_pair * np.logaddexp(0.0, -eta)))
        reg_loss = (
            float(np.sum(lw_vec * w0 * w0))
            + float(lambda_p) * float(np.sum(P * P))
            + 0.5 * float(np.sum(Z * Z))
        )
        loss = data_loss + reg_loss

        # dL/d(eta_i) = -w_i * (1 - sigma(eta_i)) = -w_i * expit(-eta_i)
        r_vec = -w_pair * expit(-eta)  # (N,)

        g_w0 = X_signed.T @ r_vec + 2.0 * lw_vec * w0
        # dL/dP = (r_vec[:, None] * Z_pair)^T @ X_signed + 2 * lambda_p * P
        rZ = Z_pair * r_vec[:, None]  # (N, r)
        g_P = rZ.T @ X_signed + 2.0 * float(lambda_p) * P
        # dL/dZ_u = sum_{i in u} r_i * XP_i + Z_u
        g_Z = Z.copy()
        np.add.at(g_Z, u_idx, XP * r_vec[:, None])

        grad = np.empty(n_params, dtype=np.float64)
        grad[:sz_w0] = g_w0
        grad[sz_w0 : sz_w0 + sz_P] = g_P.ravel()
        grad[sz_w0 + sz_P :] = g_Z.ravel()
        return loss, grad

    # Initialize w0 near population solution, P and Z with small deterministic Gaussian noise
    rng = np.random.default_rng(seed)
    pop_init_model, _ = fit_low_rank_bt(
        X_signed,
        user_ids,
        rank=0,
        lw_sem=eff_lw_sem,
        lw_sty=eff_lw_sty,
        lambda_p=lambda_p,
        n_style=n_sty,
        sample_weights=w_pair,
        max_lbfgs_iter=80,
        seed=seed,
        n_users=n_u,
    )
    pop_init = pop_init_model.w0

    theta = np.empty(n_params, dtype=np.float64)
    theta[:sz_w0] = pop_init
    theta[sz_w0 : sz_w0 + sz_P] = rng.normal(0.0, 0.05 / math.sqrt(max(d, 1)), size=sz_P)
    theta[sz_w0 + sz_P :] = rng.normal(0.0, 0.05, size=sz_Z)

    # Stage 1: Cosine-scheduled Adam warm-up (breaks bilinear saddle at P=0, Z=0)
    if adam_steps > 0:
        m = np.zeros(n_params, dtype=np.float64)
        v = np.zeros(n_params, dtype=np.float64)
        b1, b2, eps_adam = 0.9, 0.999, 1e-8
        for step in range(1, adam_steps + 1):
            _, g = loss_and_grad(theta)
            lr_t = adam_lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / adam_steps))
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m / (1.0 - b1**step)
            v_hat = v / (1.0 - b2**step)
            theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps_adam)

    # Stage 2: Exact-gradient L-BFGS-B polish to high precision
    res = minimize(
        loss_and_grad,
        x0=theta,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_lbfgs_iter, "ftol": 1e-12, "gtol": 1e-7},
    )
    w0_hat, P_hat, Z_hat = unpack(res.x)
    fit_sec = time.perf_counter() - t0

    surrogate = LowRankBTSurrogate(
        w0=w0_hat.copy(),
        P=P_hat.copy(),
        n_style=n_sty,
        lw_sem=eff_lw_sem,
        lw_sty=eff_lw_sty,
        lambda_p=lambda_p,
        train_user_z=Z_hat.copy(),
        fit_time_sec=fit_sec,
    )
    info = {
        "fit_time_sec": fit_sec,
        "final_loss": float(res.fun),
        "n_lbfgs_iter": int(getattr(res, "nit", 0)),
        "converged": bool(res.success),
        "n_users": int(n_u),
        "n_pairs": int(n_pairs),
        "rank": int(r),
    }
    return surrogate, info


# ---------------------------------------------------------------------------
# 3. Float64 Damped-Newton Laplace Posterior Update
# ---------------------------------------------------------------------------


def _laplace_newton_core(
    Z: np.ndarray,
    d: np.ndarray,
    w: np.ndarray | None,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Internal float64 damped-Newton solver returning ``(z_hat, precision_H)``."""
    m, r = Z.shape
    I_r = np.eye(r, dtype=np.float64)
    if r == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    if m == 0:
        return np.zeros(r, dtype=np.float64), I_r

    z = np.zeros(r, dtype=np.float64)
    if w is None:
        f_curr = float(np.sum(np.logaddexp(0.0, -d)))
        for _ in range(max_iter):
            eta = d + Z @ z
            p = expit(eta)
            g = z - Z.T @ (1.0 - p)
            if float(np.max(np.abs(g))) < tol:
                break
            H = I_r + (Z.T * (p * (1.0 - p))) @ Z
            step = np.linalg.solve(H, g)
            slope = float(g @ step)
            alpha = 1.0
            while alpha > 1e-8:
                z_cand = z - alpha * step
                f_cand = float(
                    0.5 * (z_cand @ z_cand)
                    + np.sum(np.logaddexp(0.0, -(d + Z @ z_cand)))
                )
                if f_cand <= f_curr - 1e-4 * alpha * slope:
                    z = z_cand
                    f_curr = f_cand
                    break
                alpha *= 0.5
            else:
                z = z - alpha * step
                f_curr = float(
                    0.5 * (z @ z) + np.sum(np.logaddexp(0.0, -(d + Z @ z)))
                )
            if alpha * float(np.max(np.abs(step))) < tol:
                break
        p = expit(d + Z @ z)
        H = I_r + (Z.T * (p * (1.0 - p))) @ Z
    else:
        f_curr = float(np.sum(w * np.logaddexp(0.0, -d)))
        for _ in range(max_iter):
            eta = d + Z @ z
            p = expit(eta)
            g = z - Z.T @ (w * (1.0 - p))
            if float(np.max(np.abs(g))) < tol:
                break
            H = I_r + (Z.T * (w * p * (1.0 - p))) @ Z
            step = np.linalg.solve(H, g)
            slope = float(g @ step)
            alpha = 1.0
            while alpha > 1e-8:
                z_cand = z - alpha * step
                f_cand = float(
                    0.5 * (z_cand @ z_cand)
                    + np.sum(w * np.logaddexp(0.0, -(d + Z @ z_cand)))
                )
                if f_cand <= f_curr - 1e-4 * alpha * slope:
                    z = z_cand
                    f_curr = f_cand
                    break
                alpha *= 0.5
            else:
                z = z - alpha * step
                f_curr = float(
                    0.5 * (z @ z) + np.sum(w * np.logaddexp(0.0, -(d + Z @ z)))
                )
            if alpha * float(np.max(np.abs(step))) < tol:
                break
        p = expit(d + Z @ z)
        H = I_r + (Z.T * (w * p * (1.0 - p))) @ Z

    H = 0.5 * (H + H.T)
    return z, H


def laplace_posterior(
    Z_hist: np.ndarray,
    d_hist: np.ndarray,
    weights: np.ndarray | None = None,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact float64 MAP and Laplace posterior ``q(z) = N(z_hat, cov)``.

    Minimizes the strictly convex negative log-posterior:
        ``f(z) = 0.5 * ||z||^2 + sum_i w_i * log(1 + exp(-(d_i + z_i^T z)))``
    via damped Newton with Armijo backtracking line search.

    Args:
        Z_hist: Projected history features ``P delta_phi_i`` of shape ``(m, r)``.
        d_hist: Population baseline logits ``w0^T delta_phi_i`` of shape ``(m,)``.
        weights: Optional non-negative pair weights of shape ``(m,)`` (default ones).
        max_iter: Maximum Newton iterations (typically converges in 4-6 steps).
        tol: Infinity-norm tolerance on both gradient and Newton step.

    Returns:
        Tuple ``(z_hat, precision, cov)`` where:
            - ``z_hat`` has shape ``(r,)`` (MAP user embedding),
            - ``precision`` has shape ``(r, r)`` (Hessian ``Sigma^{-1}`` at ``z_hat``),
            - ``cov`` has shape ``(r, r)`` (posterior covariance ``Sigma``).
    """
    Z = np.asarray(Z_hist, dtype=np.float64)
    d = np.asarray(d_hist, dtype=np.float64)
    if Z.ndim != 2:
        raise ValueError(f"Z_hist must be 2-D (m, r), got shape {Z.shape}.")
    m, r = Z.shape
    if d.shape != (m,):
        raise ValueError(f"d_hist must have shape ({m},), got {d.shape}.")

    w: np.ndarray | None = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (m,) or np.any(w < 0.0):
            raise ValueError(f"weights must be non-negative of shape ({m},).")

    z, H = _laplace_newton_core(Z, d, w, max_iter=max_iter, tol=tol)
    if r == 0:
        return z, H, np.zeros((0, 0), dtype=np.float64)
    cov = np.linalg.inv(H)
    cov = 0.5 * (cov + cov.T)
    return z, H, cov


# Aliases for flexible usage
fit_user_laplace = laplace_posterior
laplace_map_update = laplace_posterior


# ---------------------------------------------------------------------------
# 4. K-Shot Demonstration Selectors
# ---------------------------------------------------------------------------


def dynamic_subset_weights(turn_ids: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Compute inverse-turn-multiplicity weights ``w_i = 1 / n_pairs(turn_i)``.

    Assigns each pair a weight equal to the reciprocal of how many pairs in
    ``turn_ids`` share its turn identifier, ensuring each unique turn contributes
    unit total weight in Multi-Turn PRISM Laplace updates and subset selection.

    Args:
        turn_ids: Sequence or 1-D array of hashable turn identifiers of length ``m``.

    Returns:
        1-D ``float64`` array of shape ``(m,)`` with positive weights in ``(0, 1]``.
    """
    t_list = list(turn_ids)
    if len(t_list) == 0:
        return np.zeros(0, dtype=np.float64)
    counts = Counter(t_list)
    return np.asarray([1.0 / float(counts[t]) for t in t_list], dtype=np.float64)


def _dynamic_subset_weights(
    idx: list[int],
    base_weights: np.ndarray | None,
    turn_ids: list[Any] | None,
) -> np.ndarray | None:
    """Compute dynamic Multi-Turn subset weights ``w_i(S) = 1 / n_pairs(turn_i in S)``."""
    if turn_ids is None:
        return None if base_weights is None else base_weights[idx]
    return dynamic_subset_weights([turn_ids[i] for i in idx])


def _resolve_group_ids(
    group_ids: Sequence[Any] | None,
    conv_ids: Sequence[Any] | None,
    n_hist: int,
) -> list[Any] | None:
    """Resolve mutually compatible ``group_ids`` / ``conv_ids`` into a validated list."""
    if group_ids is not None and conv_ids is not None:
        raise ValueError("Pass only one of group_ids or conv_ids, not both.")
    raw = conv_ids if group_ids is None else group_ids
    if raw is None:
        return None
    g_list = list(raw)
    if len(g_list) != n_hist:
        raise ValueError(
            f"conv_ids/group_ids must have length {n_hist}, got {len(g_list)}."
        )
    return g_list


def _candidate_pool(
    n_hist: int,
    chosen: list[int],
    group_ids: list[Any] | None,
    exclude_group: Any | None = None,
) -> list[int]:
    """Return remaining candidate indices, enforcing optional exclusion and group diversity."""
    chosen_set = set(chosen)
    remaining = [i for i in range(n_hist) if i not in chosen_set]
    if group_ids is None:
        return remaining
    if exclude_group is not None:
        non_excl = [i for i in remaining if group_ids[i] != exclude_group]
        if non_excl:
            remaining = non_excl
    if len(chosen) == 0:
        return remaining
    used_groups = {group_ids[i] for i in chosen}
    fresh = [i for i in remaining if group_ids[i] not in used_groups]
    return fresh if fresh else remaining


def _gaussian_kl(
    mu_p: np.ndarray,
    H_p: np.ndarray,
    cov_p: np.ndarray,
    mu_q: np.ndarray,
    H_q: np.ndarray,
    logdet_Hp: float | None = None,
) -> float:
    """Exact ``KL(N(mu_p, H_p^{-1}) || N(mu_q, H_q^{-1}))`` in float64."""
    r = mu_p.shape[0]
    diff = mu_q - mu_p
    ld_p = float(np.linalg.slogdet(H_p)[1]) if logdet_Hp is None else logdet_Hp
    ld_q = float(np.linalg.slogdet(H_q)[1])
    val = 0.5 * (
        float(np.trace(H_q @ cov_p))
        + float(diff @ H_q @ diff)
        - float(r)
        + ld_p
        - ld_q
    )
    return max(0.0, val)


def select_coreset(
    Z_hist: np.ndarray,
    d_hist: np.ndarray,
    k: int = 4,
    weights: np.ndarray | None = None,
    group_ids: Sequence[Any] | None = None,
    turn_ids: Sequence[Any] | None = None,
    conv_ids: Sequence[Any] | None = None,
) -> list[int]:
    """Bayesian Coreset selector: greedily minimizes ``KL(q_H || q_S)``.

    Supports optional cross-conversation diversity (``group_ids`` / ``conv_ids``,
    corresponding to ``coreset_convdiv`` on PRISM Turn-0) and dynamic Multi-Turn
    subset weights (``turn_ids``, corresponding to ``coreset_dynw`` on PRISM Multi-Turn).

    Args:
        Z_hist: Projected history features of shape ``(m, r)``.
        d_hist: Population baseline logits of shape ``(m,)``.
        k: Number of demonstrations to select.
        weights: Optional static history weights of shape ``(m,)`` for ``q_H``.
        group_ids: Optional conversation IDs of length ``m`` for diversity.
        turn_ids: Optional turn IDs of length ``m`` for dynamic subset weighting ``w_i(S)``.
        conv_ids: Alias for ``group_ids``.

    Returns:
        Ordered list of up to ``k`` selected history indices.
    """
    Z = np.asarray(Z_hist, dtype=np.float64)
    d = np.asarray(d_hist, dtype=np.float64)
    n_hist = Z.shape[0]
    k_eff = min(int(k), n_hist)
    if k_eff <= 0:
        return []

    w_base = None if weights is None else np.asarray(weights, dtype=np.float64)
    g_list = _resolve_group_ids(group_ids, conv_ids, n_hist)
    t_list = None if turn_ids is None else list(turn_ids)

    # Full-history posterior q_H (use inverse-turn weights if turn_ids provided and weights omitted)
    w_full = w_base
    if w_full is None and t_list is not None:
        w_full = _dynamic_subset_weights(list(range(n_hist)), None, t_list)
    z_H, H_H, cov_H = laplace_posterior(Z, d, weights=w_full)
    ld_H = float(np.linalg.slogdet(H_H)[1])

    chosen: list[int] = []
    for _ in range(k_eff):
        pool = _candidate_pool(n_hist, chosen, g_list)
        best_i = pool[0]
        best_kl = float("inf")
        for i in pool:
            idx = chosen + [i]
            w_sub = _dynamic_subset_weights(idx, w_base, t_list)
            z_S, H_S = _laplace_newton_core(Z[idx], d[idx], w_sub)
            kl = _gaussian_kl(z_H, H_H, cov_H, z_S, H_S, logdet_Hp=ld_H)
            if kl < best_kl - 1e-14:
                best_kl = kl
                best_i = i
        chosen.append(best_i)
    return chosen


def select_qproj(
    Z_hist: np.ndarray,
    d_hist: np.ndarray,
    z_query: np.ndarray,
    k: int = 4,
    weights: np.ndarray | None = None,
    group_ids: Sequence[Any] | None = None,
    turn_ids: Sequence[Any] | None = None,
    conv_ids: Sequence[Any] | None = None,
) -> list[int]:
    """Query-Projected KL selector: greedily minimizes 1-D predictive KL along ``z_query``.

    Minimizes ``KL(N(mu_H, sigma_H^2) || N(mu_S, sigma_S^2))`` where
    ``mu_. = z_query^T z_hat_.`` and ``sigma_.^2 = z_query^T Sigma_. z_query``.
    Uses only query features (never the query label) and is strictly invariant
    under candidate swap ``z_query -> -z_query``.

    Args:
        Z_hist: Projected history features of shape ``(m, r)``.
        d_hist: Population baseline logits of shape ``(m,)``.
        z_query: Projected query feature ``P delta_phi_q`` of shape ``(r,)``.
        k: Number of demonstrations to select.
        weights: Optional history weights of shape ``(m,)``.
        group_ids: Optional conversation IDs for cross-conversation diversity.
        turn_ids: Optional turn IDs for dynamic subset weights ``w_i(S)``.
        conv_ids: Alias for ``group_ids``.

    Returns:
        Ordered list of up to ``k`` selected history indices.
    """
    Z = np.asarray(Z_hist, dtype=np.float64)
    d = np.asarray(d_hist, dtype=np.float64)
    zq = np.asarray(z_query, dtype=np.float64)
    n_hist, r = Z.shape
    if zq.shape != (r,):
        raise ValueError(f"z_query must have shape ({r},), got {zq.shape}.")
    k_eff = min(int(k), n_hist)
    if k_eff <= 0:
        return []

    w_base = None if weights is None else np.asarray(weights, dtype=np.float64)
    g_list = _resolve_group_ids(group_ids, conv_ids, n_hist)
    t_list = None if turn_ids is None else list(turn_ids)

    w_full = w_base
    if w_full is None and t_list is not None:
        w_full = _dynamic_subset_weights(list(range(n_hist)), None, t_list)
    z_H, H_H = _laplace_newton_core(Z, d, w_full)

    mu_H = float(zq @ z_H)
    var_H = float(zq @ np.linalg.solve(H_H, zq))
    if var_H <= 1e-18:
        # Degenerate zero-norm query direction: deterministic fallback preserving sign invariance
        return list(range(k_eff))

    chosen: list[int] = []
    for _ in range(k_eff):
        pool = _candidate_pool(n_hist, chosen, g_list)
        best_i = pool[0]
        best_kl = float("inf")
        for i in pool:
            idx = chosen + [i]
            w_sub = _dynamic_subset_weights(idx, w_base, t_list)
            z_S, H_S = _laplace_newton_core(Z[idx], d[idx], w_sub)
            mu_S = float(zq @ z_S)
            var_S = max(float(zq @ np.linalg.solve(H_S, zq)), 1e-18)
            diff_sq = (mu_H - mu_S) ** 2
            kl = 0.5 * ((var_H + diff_sq) / var_S - 1.0 + math.log(var_S / var_H))
            if kl < best_kl - 1e-14:
                best_kl = kl
                best_i = i
        chosen.append(best_i)
    return chosen


def select_fisher(
    Z_hist: np.ndarray,
    d_hist: np.ndarray,
    k: int = 4,
    weights: np.ndarray | None = None,
    group_ids: Sequence[Any] | None = None,
    turn_ids: Sequence[Any] | None = None,
    conv_ids: Sequence[Any] | None = None,
) -> list[int]:
    """D-optimal Fisher selector: greedily maximizes ``log det(Sigma_S^{-1})``.

    Args:
        Z_hist: Projected history features of shape ``(m, r)``.
        d_hist: Population baseline logits of shape ``(m,)``.
        k: Number of demonstrations to select.
        weights: Optional history weights of shape ``(m,)``.
        group_ids: Optional conversation IDs for cross-conversation diversity.
        turn_ids: Optional turn IDs for dynamic subset weighting.
        conv_ids: Alias for ``group_ids``.

    Returns:
        Ordered list of up to ``k`` selected history indices.
    """
    Z = np.asarray(Z_hist, dtype=np.float64)
    d = np.asarray(d_hist, dtype=np.float64)
    n_hist = Z.shape[0]
    k_eff = min(int(k), n_hist)
    if k_eff <= 0:
        return []

    w_base = None if weights is None else np.asarray(weights, dtype=np.float64)
    g_list = _resolve_group_ids(group_ids, conv_ids, n_hist)
    t_list = None if turn_ids is None else list(turn_ids)

    chosen: list[int] = []
    for _ in range(k_eff):
        pool = _candidate_pool(n_hist, chosen, g_list)
        best_i = pool[0]
        best_ld = -float("inf")
        for i in pool:
            idx = chosen + [i]
            w_sub = _dynamic_subset_weights(idx, w_base, t_list)
            _, H_S = _laplace_newton_core(Z[idx], d[idx], w_sub)
            ld = float(np.linalg.slogdet(H_S)[1])
            if ld > best_ld + 1e-14:
                best_ld = ld
                best_i = i
        chosen.append(best_i)
    return chosen


# Alias matching experimental-design naming
select_dopt = select_fisher


def select_eopt(
    Z_hist: np.ndarray,
    d_hist: np.ndarray,
    k: int = 4,
    weights: np.ndarray | None = None,
    group_ids: Sequence[Any] | None = None,
    turn_ids: Sequence[Any] | None = None,
    conv_ids: Sequence[Any] | None = None,
) -> list[int]:
    """E-optimal selector: greedily maximizes ``lambda_min(Sigma_S^{-1})``."""
    Z = np.asarray(Z_hist, dtype=np.float64)
    d = np.asarray(d_hist, dtype=np.float64)
    n_hist = Z.shape[0]
    k_eff = min(int(k), n_hist)
    if k_eff <= 0:
        return []

    w_base = None if weights is None else np.asarray(weights, dtype=np.float64)
    g_list = _resolve_group_ids(group_ids, conv_ids, n_hist)
    t_list = None if turn_ids is None else list(turn_ids)

    chosen: list[int] = []
    for _ in range(k_eff):
        pool = _candidate_pool(n_hist, chosen, g_list)
        best_i = pool[0]
        best_eig = -float("inf")
        for i in pool:
            idx = chosen + [i]
            w_sub = _dynamic_subset_weights(idx, w_base, t_list)
            _, H_S = _laplace_newton_core(Z[idx], d[idx], w_sub)
            eig_min = float(np.linalg.eigvalsh(H_S)[0])
            if eig_min > best_eig + 1e-14:
                best_eig = eig_min
                best_i = i
        chosen.append(best_i)
    return chosen


def select_semantic(
    hist_prompt_embs: np.ndarray,
    query_prompt_emb: np.ndarray,
    k: int = 4,
    group_ids: Sequence[Any] | None = None,
    conv_ids: Sequence[Any] | None = None,
    exclude_conv_id: Any | None = None,
) -> list[int]:
    """Cosine-similarity retrieval selector over prompt embeddings.

    Args:
        hist_prompt_embs: History prompt embeddings of shape ``(m, d_emb)``.
        query_prompt_emb: Target query prompt embedding of shape ``(d_emb,)``.
        k: Number of demonstrations to select.
        group_ids: Optional conversation IDs for cross-conversation diversity.
        conv_ids: Alias for ``group_ids``.
        exclude_conv_id: Optional conversation ID to exclude (when non-excluded
            history items are available) to prevent same-conversation leakage.

    Returns:
        Ordered list of up to ``k`` selected history indices.
    """
    H = np.asarray(hist_prompt_embs, dtype=np.float64)
    q = np.asarray(query_prompt_emb, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f"hist_prompt_embs must be 2-D, got shape {H.shape}.")
    if q.ndim != 1 or q.shape[0] != H.shape[1]:
        raise ValueError(
            f"query_prompt_emb must have shape ({H.shape[1]},), got {q.shape}."
        )
    n_hist = H.shape[0]
    k_eff = min(int(k), n_hist)
    if k_eff <= 0:
        return []

    h_norms = np.linalg.norm(H, axis=1)
    q_norm = float(np.linalg.norm(q))
    denom = np.maximum(h_norms * max(q_norm, 1e-12), 1e-12)
    sims = (H @ q) / denom

    g_list = _resolve_group_ids(group_ids, conv_ids, n_hist)
    chosen: list[int] = []
    for _ in range(k_eff):
        pool = _candidate_pool(n_hist, chosen, g_list, exclude_group=exclude_conv_id)
        best_i = max(pool, key=lambda idx: float(sims[idx]))
        chosen.append(best_i)
    return chosen


def select_w0_surprise(
    d_hist_r0: np.ndarray,
    k: int = 4,
    group_ids: Sequence[Any] | None = None,
    conv_ids: Sequence[Any] | None = None,
) -> list[int]:
    """Frozen rank-0 population surprise selector (PAP amendment P6).

    Selects the top-``k`` history pairs with highest population logistic loss
    ``-log sigma(d_0) = logaddexp(0, -d_0)``.

    Args:
        d_hist_r0: Frozen rank-0 population logits of shape ``(m,)``.
        k: Number of demonstrations to select.
        group_ids: Optional conversation IDs for cross-conversation diversity.
        conv_ids: Alias for ``group_ids``.

    Returns:
        Ordered list of up to ``k`` selected history indices.
    """
    d0 = np.asarray(d_hist_r0, dtype=np.float64)
    if d0.ndim != 1:
        raise ValueError(f"d_hist_r0 must be 1-D, got shape {d0.shape}.")
    n_hist = d0.shape[0]
    k_eff = min(int(k), n_hist)
    if k_eff <= 0:
        return []

    losses = np.logaddexp(0.0, -d0)
    g_list = _resolve_group_ids(group_ids, conv_ids, n_hist)
    chosen: list[int] = []
    for _ in range(k_eff):
        pool = _candidate_pool(n_hist, chosen, g_list)
        best_i = max(pool, key=lambda idx: float(losses[idx]))
        chosen.append(best_i)
    return chosen


def select_random(n_hist: int, k: int = 4, seed: int = 0) -> list[int]:
    """Deterministic uniform random subset selection without replacement.

    Args:
        n_hist: Total number of available history pairs.
        k: Number of demonstrations to select.
        seed: Random seed for ``np.random.default_rng``.

    Returns:
        List of up to ``k`` distinct integer indices in ``[0, n_hist)``.
    """
    if n_hist < 0:
        raise ValueError(f"n_hist must be non-negative, got {n_hist}.")
    k_eff = min(int(k), int(n_hist))
    if k_eff <= 0:
        return []
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.choice(n_hist, size=k_eff, replace=False)]


# ---------------------------------------------------------------------------
# 5. Clipped Log-Odds Debiasing, Calibrated Fusion, and Uncertainty Routing
# ---------------------------------------------------------------------------


def logit_clip(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    """Clip probabilities to ``[eps, 1 - eps]`` and map to log-odds ``log(p / (1 - p))``."""
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}.")
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def clipped_logit_average(
    p1: np.ndarray | float,
    p2: np.ndarray | float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact additive position-bias cancellation via clipped log-odds averaging.

    Given ``p1`` (candidate 1 in Slot A) and ``p2`` (same candidate 1 in Slot B)
    under an additive log-odds positional bias ``b`` (``logit(p1) = s + b``,
    ``logit(p2) = s - b``), returns ``0.5 * (logit(p1) + logit(p2)) = s``.

    Args:
        p1: Orientation-1 win probabilities for candidate 1.
        p2: Orientation-2 win probabilities for candidate 1.
        eps: Probability clipping margin (default ``1e-6``, ``|logit| <= 13.8155``).

    Returns:
        Debiased log-odds array in ``float64``.
    """
    return 0.5 * (logit_clip(p1, eps=eps) + logit_clip(p2, eps=eps))


def fit_nonnegative_fusion(
    X_val: np.ndarray,
    y_val: np.ndarray | None = None,
    x0: Sequence[float] | None = None,
    upper: float = 10.0,
) -> np.ndarray:
    """Fit intercept-free non-negative logistic stacking weights on validation pairs.

    Exact match to the validation-locked 2-parameter (``[l_bar, eta_bt]``) and
    4-parameter decomposed (``[l_bar, eta_sem, eta_sty, eta_pers]``) fusion models.

    Args:
        X_val: Validation feature matrix of shape ``(N_val, K)`` (winner-first
            unless ``y_val`` is supplied).
        y_val: Optional binary labels in ``{0, 1}`` of shape ``(N_val,)``.
        x0: Optional initial weight vector of length ``K`` (defaults to ``0.3``).
        upper: Upper box bound per weight (default ``10.0``).

    Returns:
        Non-negative weight vector ``w`` of shape ``(K,)`` in ``float64``.
    """
    X = np.asarray(X_val, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"X_val must be a non-empty 2-D array, got shape {X.shape}.")
    n, k = X.shape
    if y_val is not None:
        yv = np.asarray(y_val, dtype=np.float64)
        if yv.shape != (n,):
            raise ValueError(f"y_val must have shape ({n},), got {yv.shape}.")
        X_signed = X * np.where(yv > 0.5, 1.0, -1.0)[:, None]
    else:
        X_signed = X

    init = np.full(k, 0.3, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64)
    if init.shape != (k,):
        raise ValueError(f"x0 must have shape ({k},), got {init.shape}.")

    def loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        z = X_signed @ th
        loss = float(np.mean(np.logaddexp(0.0, -z)))
        grad = -(X_signed.T @ expit(-z)) / float(n)
        return loss, grad

    res = minimize(
        loss_and_grad,
        x0=init,
        jac=True,
        bounds=[(0.0, float(upper))] * k,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    return res.x.astype(np.float64)


def probit_margin(eta: np.ndarray | float, var_q: np.ndarray | float) -> np.ndarray:
    """Compute Laplace probit confidence margin ``|eta| / sqrt(1 + (pi / 8) * var_q)``.

    Strictly increasing in ``|eta|`` and strictly decreasing in posterior predictive
    variance ``var_q = z_q^T Sigma_H z_q >= 0`` whenever ``|eta| > 0``.
    """
    e = np.asarray(eta, dtype=np.float64)
    v = np.asarray(var_q, dtype=np.float64)
    if np.any(v < -1e-12):
        raise ValueError("Posterior variance var_q must be non-negative.")
    v_clipped = np.maximum(v, 0.0)
    return np.abs(e) / np.sqrt(1.0 + (math.pi / 8.0) * v_clipped)


def route_by_uncertainty(
    eta_val: np.ndarray,
    var_val: np.ndarray,
    eta_test: np.ndarray,
    var_test: np.ndarray,
    fused_test: np.ndarray,
    target_frac: float = 0.50,
    router: str = "probit",
) -> tuple[np.ndarray, np.ndarray]:
    """Validation-locked uncertainty routing between free CPU BT and fused 32B judge.

    Locks a margin threshold ``tau`` at the ``target_frac`` quantile of validation
    margins. Test pairs with margin ``<= tau`` call the LLM judge (using ``fused_test``);
    confident pairs with margin ``> tau`` skip the judge and fall back to ``eta_test``.

    Args:
        eta_val: Validation standalone BT logits ``eta_bt_full``.
        var_val: Validation posterior predictive variances ``z_q^T Sigma_H z_q``.
        eta_test: Test standalone BT logits ``eta_bt_full``.
        var_test: Test posterior predictive variances ``z_q^T Sigma_H z_q``.
        fused_test: Test fused BT+judge logits used when the judge is called.
        target_frac: Target fraction of pairs routed to the judge in ``[0, 1]``.
        router: Either ``"probit"`` (Laplace probit margin) or ``"scalar"`` (``|eta|``).

    Returns:
        Tuple ``(routed_logits, called_mask)`` where ``routed_logits`` is ``float64``
        and ``called_mask`` is a ``bool`` array of shape ``(N_test,)``.
    """
    if not (0.0 <= target_frac <= 1.0):
        raise ValueError(f"target_frac must lie in [0, 1], got {target_frac}.")
    if router not in ("probit", "scalar"):
        raise ValueError(f"router must be 'probit' or 'scalar', got {router!r}.")

    ev = np.asarray(eta_val, dtype=np.float64)
    vv = np.asarray(var_val, dtype=np.float64)
    et = np.asarray(eta_test, dtype=np.float64)
    vt = np.asarray(var_test, dtype=np.float64)
    ft = np.asarray(fused_test, dtype=np.float64)

    if ev.shape != vv.shape or et.shape != vt.shape or et.shape != ft.shape:
        raise ValueError("Mismatched array shapes passed to route_by_uncertainty.")

    if target_frac == 0.0:
        called = np.zeros_like(et, dtype=bool)
        return et.copy(), called
    if target_frac == 1.0:
        called = np.ones_like(et, dtype=bool)
        return ft.copy(), called

    if router == "probit":
        m_val = probit_margin(ev, vv)
        m_test = probit_margin(et, vt)
    else:
        m_val = np.abs(ev)
        m_test = np.abs(et)

    tau = float(np.quantile(m_val, target_frac))
    called = m_test <= tau
    routed = np.where(called, ft, et)
    return routed, called


# ---------------------------------------------------------------------------
# 6. User-Cluster Statistical Inference
# ---------------------------------------------------------------------------


def fair_user_macro(df: pd.DataFrame, col: str, sel_name: str) -> pd.Series:
    """Compute fair 1x user-macro scores (averaging multi-seed instances within user).

    When ``selector_instance`` has multiple seeds (e.g., 5 seeds for PRISM Turn-0
    ``random``), computes each user's mean per seed first and averages across seeds,
    matching the 1x variance protocol in ``reproduce_paper.py``.

    Args:
        df: Pair-level DataFrame containing ``user_id``, ``selector_family``, and ``col``.
        col: Metric column name (e.g., ``"judge_acc"``).
        sel_name: Value of ``selector_family`` to aggregate.

    Returns:
        ``pd.Series`` indexed by ``user_id``.
    """
    required = {"user_id", "selector_family", col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {sorted(missing)}")
    sub = df[df["selector_family"] == sel_name]
    if "selector_instance" in sub.columns and sub["selector_instance"].nunique() > 1:
        per_ui = sub.groupby(["user_id", "selector_instance"])[col].mean().reset_index()
        return per_ui.groupby("user_id")[col].mean()
    return sub.groupby("user_id")[col].mean()


def paired_signflip_permutation(
    u_a: Sequence[float] | np.ndarray | pd.Series,
    u_b: Sequence[float] | np.ndarray | pd.Series,
    n_perm: int = 10000,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Two-sided paired user-level sign-flip permutation test + user-cluster bootstrap CI.

    Exact match to ``paired_perm_and_boot`` in ``reproduce_paper.py``.

    Args:
        u_a: Per-user scores for method A (aligned by user with ``u_b``).
        u_b: Per-user scores for method B.
        n_perm: Number of Rademacher sign-flip permutations (default 10,000).
        n_boot: Number of user-cluster bootstrap resamples for 95% CI (default 10,000).
        seed: Deterministic RNG seed.

    Returns:
        Dictionary with keys ``delta``, ``lo``, ``hi``, ``p``, and ``n_users``.
    """
    a = np.asarray(u_a, dtype=np.float64)
    b = np.asarray(u_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.shape[0] == 0:
        raise ValueError(
            f"u_a and u_b must be non-empty 1-D arrays of equal length, got {a.shape} vs {b.shape}."
        )
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)

    signs = rng.choice([-1.0, 1.0], size=(int(n_perm), len(diff)))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))

    idx = rng.integers(0, len(diff), size=(int(n_boot), len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {
        "delta": obs,
        "lo": float(lo),
        "hi": float(hi),
        "p": p_val,
        "n_users": int(len(diff)),
    }


# Alias for flexible naming
paired_sign_flip_perm = paired_signflip_permutation


def user_cluster_bootstrap(
    u_vals: Sequence[float] | np.ndarray | pd.Series,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Compute user-cluster bootstrap mean and percentile 95% confidence interval."""
    a = np.asarray(u_vals, dtype=np.float64)
    if a.ndim != 1 or a.shape[0] == 0:
        raise ValueError(f"u_vals must be a non-empty 1-D array, got shape {a.shape}.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(int(n_boot), len(a)))
    lo, hi = np.percentile(a[idx].mean(axis=1), [2.5, 97.5])
    return {
        "mean": float(a.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_users": int(len(a)),
    }


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni multiple-testing adjusted p-values.

    Args:
        p_values: 1-D sequence of raw p-values in ``[0, 1]``.

    Returns:
        1-D ``float64`` array of Holm-adjusted p-values in the original order.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1-D, got shape {p.shape}.")
    if np.any((p < 0.0) | (p > 1.0)) or not np.all(np.isfinite(p)):
        raise ValueError("All p_values must be finite and in [0, 1].")
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=np.float64)

    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank_idx in range(m):
        scaled = sorted_p[rank_idx] * float(m - rank_idx)
        running_max = max(running_max, scaled)
        adj_sorted[rank_idx] = min(1.0, running_max)

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


# ---------------------------------------------------------------------------
# 7. Six Mathematical Invariant Self-Tests (<1 s)
# ---------------------------------------------------------------------------


def run_self_tests(verbose: bool = True) -> dict[str, bool]:
    """Verify all six mathematical invariants of the CS329H framework (<1 s).

    Checks:
        1. ``style9`` strict antisymmetry ``f(b, a) == -f(a, b)`` and bounds ``[-0.25, 0.25]``.
        2. Float64 damped-Newton Laplace stationarity ``||grad||_inf < 1e-10`` and SPD Hessian.
        3. Label-free ``qproj`` exact invariance under query swap ``z_q -> -z_q``.
        4. Exact additive position-bias cancellation via clipped log-odds averaging.
        5. Laplace probit margin monotonicity in ``|eta|`` and posterior variance ``var_q``.
        6. Fair 1x user-macro multi-seed aggregation and Holm-Bonferroni properties.

    Returns:
        Dictionary mapping each invariant name to ``True`` on pass (raises
        ``AssertionError`` if any check fails).
    """
    t0 = time.perf_counter()
    results: dict[str, bool] = {}

    # Invariant 1: style9 strict antisymmetry & boundedness
    texts_a = [
        "Short direct answer.",
        "**Overview:** Here are key points:\n- First item\n- Second item\nDoes this help?",
        "It might possibly depend; however, it generally seems useful!",
    ]
    texts_b = [
        "This is a much longer, detailed explanation with multiple sentences.\n\n1. Step one\n2. Step two\n**Summary:** Done!",
        "Maybe.",
        "Yes, definitely! Use option A.",
    ]
    rms = fit_style9_rms(texts_a, texts_b)
    s_ab = transform_style9_pairs(texts_a, texts_b, rms)
    s_ba = transform_style9_pairs(texts_b, texts_a, rms)
    max_antisym_err = float(np.max(np.abs(s_ab + s_ba)))
    max_abs_val = float(np.max(np.abs(s_ab)))
    assert s_ab.shape == (3, 9), f"Unexpected style9 shape: {s_ab.shape}"
    assert max_antisym_err < 1e-15, f"style9 antisymmetry violated: {max_antisym_err}"
    assert max_abs_val <= 0.25 + 1e-15, f"style9 bound violated: {max_abs_val}"
    results["style9_antisymmetry_and_bounds"] = True

    # Invariant 2: float64 damped-Newton Laplace stationarity & Hessian SPD
    rng = np.random.default_rng(0)
    Z_h = rng.normal(0.0, 0.6, size=(24, 8))
    d_h = rng.normal(0.0, 0.5, size=24)
    w_h = rng.uniform(0.25, 1.0, size=24)
    z_hat, H_hat, cov_hat = laplace_posterior(Z_h, d_h, weights=w_h)
    p_hat = expit(d_h + Z_h @ z_hat)
    grad = z_hat - Z_h.T @ (w_h * (1.0 - p_hat))
    grad_inf = float(np.max(np.abs(grad)))
    inv_err = float(np.max(np.abs(H_hat @ cov_hat - np.eye(8))))
    min_eig = float(np.linalg.eigvalsh(H_hat)[0])
    assert grad_inf < 1e-10, f"Laplace stationarity failed: ||g||_inf={grad_inf}"
    assert min_eig >= 1.0 - 1e-12, f"Laplace Hessian not >= I: min_eig={min_eig}"
    assert inv_err < 1e-12, f"Laplace covariance inverse inaccurate: {inv_err}"
    results["laplace_stationarity_and_spd"] = True

    # Invariant 3: label-free qproj invariance under query swap z_q -> -z_q
    zq = rng.normal(0.0, 0.8, size=8)
    sel_pos = select_qproj(Z_h, d_h, zq, k=4)
    sel_neg = select_qproj(Z_h, d_h, -zq, k=4)
    assert sel_pos == sel_neg and len(sel_pos) == 4, (
        f"qproj sign invariance failed: {sel_pos} vs {sel_neg}"
    )
    results["qproj_query_swap_invariance"] = True

    # Invariant 4: exact cancellation of additive log-odds positional bias
    s_true = np.array([-2.2, -0.7, 0.0, 0.85, 2.5], dtype=np.float64)
    b_pos = 1.35
    p1 = expit(s_true + b_pos)
    p2 = expit(s_true - b_pos)
    l_deb = clipped_logit_average(p1, p2)
    debias_err = float(np.max(np.abs(l_deb - s_true)))
    prob_avg_err = float(np.max(np.abs(0.5 * (p1 + p2) - expit(s_true))))
    assert debias_err < 1e-12, f"Log-odds debiasing error too large: {debias_err}"
    assert prob_avg_err > 0.01, "Expected probability averaging to retain bias."
    results["clipped_logit_position_debiasing"] = True

    # Invariant 5: probit margin monotonicity in |eta| and posterior variance var_q
    v_grid = np.array([0.0, 0.25, 1.0, 4.0, 9.0], dtype=np.float64)
    m_fixed_eta = probit_margin(np.full_like(v_grid, 1.5), v_grid)
    assert np.all(np.diff(m_fixed_eta) < 0.0), (
        f"Probit margin must strictly decrease with var_q: {m_fixed_eta}"
    )
    e_grid = np.array([0.1, 0.5, 1.2, 2.5], dtype=np.float64)
    m_fixed_v = probit_margin(e_grid, np.full_like(e_grid, 0.8))
    assert np.all(np.diff(m_fixed_v) > 0.0), (
        f"Probit margin must strictly increase with |eta|: {m_fixed_v}"
    )
    # Higher variance pair should be routed to the judge before equal-|eta| lower variance pair
    routed, called = route_by_uncertainty(
        eta_val=np.array([1.0, 1.0, 1.0, 1.0]),
        var_val=np.array([0.0, 1.0, 3.0, 6.0]),
        eta_test=np.array([1.0, 1.0]),
        var_test=np.array([0.1, 5.0]),
        fused_test=np.array([2.0, -2.0]),
        target_frac=0.50,
        router="probit",
    )
    assert (not called[0]) and called[1] and routed[0] == 1.0 and routed[1] == -2.0
    results["probit_routing_monotonicity"] = True

    # Invariant 6: fair 1x user-macro aggregation & Holm-Bonferroni step-down properties
    df_fair = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u1", "u2", "u2", "u2", "u2"],
            "selector_family": ["random"] * 8,
            "selector_instance": [0, 0, 1, 1, 0, 0, 1, 1],
            "judge_acc": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        }
    )
    # u1: seed0 mean=0.5, seed1 mean=1.0 -> fair 1x mean=0.75
    # u2: seed0 mean=0.0, seed1 mean=0.5 -> fair 1x mean=0.25
    u_macro = fair_user_macro(df_fair, "judge_acc", "random")
    assert abs(float(u_macro["u1"]) - 0.75) < 1e-12
    assert abs(float(u_macro["u2"]) - 0.25) < 1e-12

    raw_p = np.array([0.0001, 0.015, 0.04, 0.01, 0.50], dtype=np.float64)
    adj_p = holm_bonferroni(raw_p)
    expected_adj = np.array([0.0005, 0.045, 0.08, 0.04, 0.50], dtype=np.float64)
    assert np.allclose(adj_p, expected_adj, atol=1e-12), f"Holm mismatch: {adj_p}"
    assert np.all(adj_p >= raw_p - 1e-15) and np.all(adj_p <= 1.0)
    # Verify 12-contrast permutation floor at n_perm=10000: 12 / 10001 ~= 0.0012
    floor_12 = holm_bonferroni(np.full(12, 1.0 / 10001.0))[0]
    assert abs(floor_12 - 12.0 / 10001.0) < 1e-12
    results["fair_macro_and_holm_bonferroni"] = True

    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"=== bt_prefsel Self-Tests: 6/6 PASSED in {elapsed:.3f}s ===")
        print(f"  [1] style9 antisymmetry & [-0.25, 0.25] bounds : OK (max err = {max_antisym_err:.1e})")
        print(f"  [2] float64 Laplace stationarity & SPD Hessian : OK (||g||_inf = {grad_inf:.1e})")
        print(f"  [3] label-free qproj swap invariance (zq->-zq) : OK (selected = {sel_pos})")
        print(f"  [4] clipped log-odds exact bias cancellation   : OK (max err = {debias_err:.1e}, prob-avg err = {prob_avg_err:.3f})")
        print(f"  [5] Laplace probit margin & routing monotonic  : OK")
        print(f"  [6] fair 1x user-macro & Holm-Bonferroni       : OK (12-contrast floor = {floor_12:.4f})")
    return results


# ---------------------------------------------------------------------------
# 8. Small-Scale Synthetic CPU Quickstart (~3.5 s, Roles 1-3)
# ---------------------------------------------------------------------------


def run_quickstart(seed: int = 0, verbose: bool = True) -> dict[str, Any]:
    """Run the small-scale synthetic CPU quickstart demonstrating Roles 1, 2, and 3.

    Simulates a multi-user preference benchmark (``r_true = 4``, 32 features including
    9 bounded style features) paired with a complementary position-biased LLM judge,
    then evaluates:
      - **Role 1 (Standalone CPU BT):** Population BT vs. Personalized BT (0 LLM calls).
      - **Role 2 (K = 4 Demonstration Selection):** ``random``, ``w0_surprise``, ``fisher``,
        ``coreset``, and ``qproj``.
      - **Role 3 (Calibrated Fusion & 50% Probit Routing):** clipped log-odds debiasing,
        validation-locked 2-param fusion, and 50%-call Laplace probit routing.

    Args:
        seed: Deterministic random seed (default ``0``).
        verbose: Whether to print formatted Role 1-3 summary tables.

    Returns:
        Dictionary containing fitted model metadata, Role 1/2/3 metrics, and runtime.
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Synthetic benchmark dimensions: 23 semantic + 9 bounded style = 32 features
    d_sem, d_sty = 23, 9
    d = d_sem + d_sty
    r_true = 4
    n_train_u, n_val_u, n_test_u = 100, 25, 45
    n_train_pairs_u = 28
    n_hist_u = 20
    n_eval_u = 6
    k_demos = 4

    # Ground-truth population vector w0 and low-rank user subspace P_true
    w0_true = np.zeros(d, dtype=np.float64)
    w0_true[:d_sem] = rng.normal(0.0, 0.45, size=d_sem)
    w0_true[d_sem:] = rng.normal(0.0, 2.00, size=d_sty)

    # Orthonormalize latent directions with strong energy on style9 (matching paper Table 1)
    raw_P = rng.normal(0.0, 1.0, size=(r_true, d))
    raw_P[:, :d_sem] *= 0.25
    raw_P[:, d_sem:] *= 2.20
    _, _, vt = np.linalg.svd(raw_P, full_matrices=False)
    sv_true = np.array([10.5, 8.2, 6.2, 4.5], dtype=np.float64)
    P_true = sv_true[:, None] * vt[:r_true]

    # Orthogonal semantic quality direction visible to the LLM judge but absent from frozen 0.6B features
    def sample_pairs(n_users: int, n_pairs_per_u: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_list, u_list, z_list, q_list = [], [], [], []
        for u in range(n_users):
            z_u = rng.normal(0.0, 1.0, size=r_true)
            X_sem = rng.normal(0.0, 0.35, size=(n_pairs_per_u, d_sem))
            X_sty = 0.25 * np.tanh(rng.normal(0.0, 1.3, size=(n_pairs_per_u, d_sty)))
            X_u = np.hstack([X_sem, X_sty])
            # Complementary quality signal visible to the LLM judge
            q_orth = rng.normal(0.0, 1.10, size=n_pairs_per_u)
            eta_true = X_u @ w0_true + (X_u @ P_true.T) @ z_u + q_orth
            y = (rng.uniform(size=n_pairs_per_u) < expit(eta_true)).astype(np.float64)
            # Flip into winner-first orientation
            flip = np.where(y > 0.5, 1.0, -1.0)
            X_list.append(X_u * flip[:, None])
            q_list.append(q_orth * flip)
            u_list.append(np.full(n_pairs_per_u, u, dtype=np.int64))
            z_list.append(z_u)
        return (
            np.vstack(X_list),
            np.concatenate(u_list),
            np.vstack(z_list),
            np.concatenate(q_list),
        )

    X_tr, u_tr, _, _ = sample_pairs(n_train_u, n_train_pairs_u)

    # Fit Role 1 surrogates: Population BT (rank=0) and Personalized BT (rank=6)
    pop_model, _ = fit_low_rank_bt(
        X_tr, u_tr, rank=0, lw_sem=1.0, lw_sty=1.0, n_style=d_sty, seed=seed
    )
    bt_model, _ = fit_low_rank_bt(
        X_tr,
        u_tr,
        rank=6,
        lw_sem=1.0,
        lw_sty=1.0,
        lambda_p=3.5,
        n_style=d_sty,
        adam_steps=60,
        max_lbfgs_iter=100,
        seed=seed,
    )

    # Helper to evaluate a split (validation or test) across Roles 1, 2, 3
    def eval_split(
        n_users: int, split_seed: int, run_selectors: bool
    ) -> dict[str, Any]:
        rng_s = np.random.default_rng(split_seed)
        X_all, u_all, z_true_all, q_orth_all = sample_pairs(n_users, n_hist_u + n_eval_u)
        rows_r1 = []
        rows_sel = {name: [] for name in ("random", "w0_surprise", "fisher", "coreset", "qproj")}
        lap_times_ms = []

        pos_bias = 0.85  # Additive log-odds positional bias of the synthetic LLM judge

        for u in range(n_users):
            mask = u_all == u
            X_u = X_all[mask]
            q_u = q_orth_all[mask]
            z_true_u = z_true_all[u]
            X_h, X_q = X_u[:n_hist_u], X_u[n_hist_u:]
            q_q = q_u[n_hist_u:]

            Zh = bt_model.project(X_h)
            dh = bt_model.pop_logits(X_h)
            dh_r0 = pop_model.pop_logits(X_h)
            Zq = bt_model.project(X_q)
            dq = bt_model.pop_logits(X_q)
            dq_r0 = pop_model.pop_logits(X_q)

            t_l0 = time.perf_counter()
            z_hat, _, cov_h = laplace_posterior(Zh, dh)
            lap_times_ms.append((time.perf_counter() - t_l0) * 1000.0)

            eta_full = dq + Zq @ z_hat
            var_q = np.einsum("ij,jk,ik->i", Zq, cov_h, Zq)

            # Query-independent selectors computed once per user
            if run_selectors:
                idx_static = {
                    "random": select_random(n_hist_u, k=k_demos, seed=split_seed + u),
                    "w0_surprise": select_w0_surprise(dh_r0, k=k_demos),
                    "fisher": select_fisher(Zh, dh, k=k_demos),
                    "coreset": select_coreset(Zh, dh, k=k_demos),
                }

            for j in range(n_eval_u):
                # True latent judge score combines complementary quality + noisy taste signal
                base_judge_s = 0.65 * float(dq_r0[j]) + 1.15 * float(q_q[j]) + float(
                    rng_s.normal(0.0, 0.55)
                )
                # Zero-shot judge probabilities in (A,B) and (B,A) orientations
                p1_k0 = float(expit(base_judge_s + pos_bias))
                p2_k0 = float(expit(base_judge_s - pos_bias))
                l_k0 = float(clipped_logit_average(p1_k0, p2_k0))

                rows_r1.append(
                    {
                        "user_id": u,
                        "eta_pop": float(dq_r0[j]),
                        "eta_bt_full": float(eta_full[j]),
                        "var_q": float(var_q[j]),
                        "logit_k0": l_k0,
                        "p1_k0": p1_k0,
                        "p2_k0": p2_k0,
                        "pos_flip_k0": float((p1_k0 > 0.5) != (p2_k0 > 0.5)),
                    }
                )

                if run_selectors:
                    # Query-specific selector
                    idx_qproj = select_qproj(Zh, dh, Zq[j], k=k_demos)
                    sel_map = dict(idx_static)
                    sel_map["qproj"] = idx_qproj

                    # True personalized query logit for simulating K-shot in-context inference
                    true_pers_q = float((P_true @ X_q[j]) @ z_true_u)
                    for sname, s_idx in sel_map.items():
                        # Judge extracts taste signal proportional to the subset Laplace estimate
                        z_S, _, _ = laplace_posterior(Zh[s_idx], dh[s_idx])
                        est_pers_q = float(Zq[j] @ z_S)
                        # In-context judge combines base quality with subset-inferred taste
                        s_demo = (
                            base_judge_s
                            + 0.70 * est_pers_q
                            + 0.10 * true_pers_q
                            + float(rng_s.normal(0.0, 0.20))
                        )
                        p1_s = float(expit(s_demo + 1.25 * pos_bias))
                        p2_s = float(expit(s_demo - 1.25 * pos_bias))
                        l_s = float(clipped_logit_average(p1_s, p2_s))
                        rows_sel[sname].append(
                            {
                                "user_id": u,
                                "acc": float(l_s > 0.0),
                                "nll": float(np.logaddexp(0.0, -l_s)),
                            }
                        )

        return {
            "df_r1": pd.DataFrame(rows_r1),
            "sel_dfs": {k: pd.DataFrame(v) for k, v in rows_sel.items()} if run_selectors else {},
            "median_lap_ms": float(np.median(lap_times_ms)),
        }

    val_out = eval_split(n_val_u, split_seed=seed + 100, run_selectors=False)
    te_out = eval_split(n_test_u, split_seed=seed + 200, run_selectors=True)

    df_val = val_out["df_r1"]
    df_te = te_out["df_r1"]

    # Role 1 metrics (user-macro)
    u_pop_acc = df_te.groupby("user_id")["eta_pop"].apply(lambda s: float((s > 0).mean()))
    u_bt_acc = df_te.groupby("user_id")["eta_bt_full"].apply(lambda s: float((s > 0).mean()))
    u_pop_nll = df_te.groupby("user_id")["eta_pop"].apply(lambda s: float(np.logaddexp(0.0, -s).mean()))
    u_bt_nll = df_te.groupby("user_id")["eta_bt_full"].apply(lambda s: float(np.logaddexp(0.0, -s).mean()))
    r1_acc_test = paired_signflip_permutation(u_bt_acc, u_pop_acc, n_perm=2000, n_boot=2000, seed=seed)
    r1_nll_test = paired_signflip_permutation(u_bt_nll, u_pop_nll, n_perm=2000, n_boot=2000, seed=seed)

    # Role 2 metrics (K=4 selectors vs random + Holm-Bonferroni)
    sel_user_acc = {
        name: sdf.groupby("user_id")["acc"].mean() for name, sdf in te_out["sel_dfs"].items()
    }
    sel_user_nll = {
        name: sdf.groupby("user_id")["nll"].mean() for name, sdf in te_out["sel_dfs"].items()
    }
    u_rand = sel_user_acc["random"]
    non_rand = ["w0_surprise", "fisher", "coreset", "qproj"]
    raw_ps = []
    sel_contrasts = {}
    for name in non_rand:
        st = paired_signflip_permutation(sel_user_acc[name], u_rand, n_perm=2000, n_boot=2000, seed=seed)
        sel_contrasts[name] = st
        raw_ps.append(st["p"])
    holm_ps = holm_bonferroni(raw_ps)
    for name, hp in zip(non_rand, holm_ps):
        sel_contrasts[name]["p_holm"] = float(hp)

    # Role 3: Validation-locked 2-param BT + zero-shot judge fusion & 50% probit routing
    X_val_fus = df_val[["logit_k0", "eta_bt_full"]].to_numpy(dtype=np.float64)
    X_te_fus = df_te[["logit_k0", "eta_bt_full"]].to_numpy(dtype=np.float64)
    w_fus = fit_nonnegative_fusion(X_val_fus)
    fused_te = X_te_fus @ w_fus
    routed_te, called_te = route_by_uncertainty(
        df_val["eta_bt_full"].to_numpy(),
        df_val["var_q"].to_numpy(),
        df_te["eta_bt_full"].to_numpy(),
        df_te["var_q"].to_numpy(),
        fused_te,
        target_frac=0.50,
        router="probit",
    )

    tmp = df_te[["user_id"]].copy()
    tmp["acc_judge"] = (df_te["logit_k0"] > 0.0).astype(float)
    tmp["acc_fused"] = (fused_te > 0.0).astype(float)
    tmp["acc_routed"] = (routed_te > 0.0).astype(float)
    tmp["nll_fused"] = np.logaddexp(0.0, -fused_te)
    u_r3 = tmp.groupby("user_id").mean()

    r3_vs_bt = paired_signflip_permutation(u_r3["acc_fused"], u_bt_acc, n_perm=2000, n_boot=2000, seed=seed)
    r3_vs_judge = paired_signflip_permutation(u_r3["acc_fused"], u_r3["acc_judge"], n_perm=2000, n_boot=2000, seed=seed)

    total_sec = time.perf_counter() - t_start
    svd_info = bt_model.svd_summary()

    summary: dict[str, Any] = {
        "seed": seed,
        "runtime_sec": total_sec,
        "bt_fit_sec": bt_model.fit_time_sec,
        "median_laplace_ms": te_out["median_lap_ms"],
        "r_eff": svd_info["r_eff_abs"],
        "style_energy_pct": svd_info["style_energy_share"] * 100.0,
        "role1": {
            "pop_bt_acc": float(u_pop_acc.mean()),
            "pop_bt_nll": float(u_pop_nll.mean()),
            "full_bt_acc": float(u_bt_acc.mean()),
            "full_bt_nll": float(u_bt_nll.mean()),
            "full_vs_pop_acc": r1_acc_test,
            "full_vs_pop_nll": r1_nll_test,
        },
        "role2": {
            name: {
                "acc": float(sel_user_acc[name].mean()),
                "nll": float(sel_user_nll[name].mean()),
                **(sel_contrasts[name] if name in sel_contrasts else {}),
            }
            for name in ("random", "w0_surprise", "fisher", "coreset", "qproj")
        },
        "role3": {
            "fusion_weights": w_fus.tolist(),
            "judge_k0_acc": float(u_r3["acc_judge"].mean()),
            "judge_k0_flip_rate": float(df_te["pos_flip_k0"].mean()),
            "fused_acc": float(u_r3["acc_fused"].mean()),
            "fused_nll": float(u_r3["nll_fused"].mean()),
            "routed_50_acc": float(u_r3["acc_routed"].mean()),
            "routed_call_rate": float(called_te.mean()),
            "fused_vs_bt": r3_vs_bt,
            "fused_vs_judge": r3_vs_judge,
        },
    }

    if verbose:
        print(f"\n=== Synthetic CPU Quickstart (seed={seed}, {total_sec:.2f}s total) ===")
        print(
            f"Surrogate fit: {bt_model.fit_time_sec:.2f}s | "
            f"Laplace update: {te_out['median_lap_ms']:.2f} ms/user | "
            f"r_eff={svd_info['r_eff_abs']} | style9 energy={svd_info['style_energy_share']*100:.1f}%"
        )
        print("\n[Role 1] Standalone Non-LLM BT (0 judge calls):")
        print(f"  Population BT (r=0)   : Acc = {u_pop_acc.mean()*100:5.2f}%, NLL = {u_pop_nll.mean():.3f}")
        print(
            f"  Personalized BT (r=6) : Acc = {u_bt_acc.mean()*100:5.2f}%, NLL = {u_bt_nll.mean():.3f} "
            f"(delta = {r1_acc_test['delta']*100:+.2f} pp, p = {r1_acc_test['p']:.4f})"
        )
        print("\n[Role 2] K=4 Demonstration Selectors (synthetic judge, user-macro):")
        for name in ("random", "w0_surprise", "fisher", "coreset", "qproj"):
            acc_pct = sel_user_acc[name].mean() * 100.0
            nll_v = sel_user_nll[name].mean()
            if name == "random":
                print(f"  {name:12s} : Acc = {acc_pct:5.2f}%, NLL = {nll_v:.3f} (baseline)")
            else:
                st = sel_contrasts[name]
                print(
                    f"  {name:12s} : Acc = {acc_pct:5.2f}%, NLL = {nll_v:.3f} "
                    f"(vs rand = {st['delta']*100:+.2f} pp, p_Holm = {st['p_holm']:.4f})"
                )
        print("\n[Role 3] Debiased BT + Judge Fusion & 50% Probit Routing (val-locked):")
        print(
            f"  Zero-shot judge alone : Acc = {u_r3['acc_judge'].mean()*100:5.2f}% "
            f"(raw A/B flip rate = {df_te['pos_flip_k0'].mean()*100:.1f}%)"
        )
        print(
            f"  2-param BT+Judge      : Acc = {u_r3['acc_fused'].mean()*100:5.2f}%, "
            f"NLL = {u_r3['nll_fused'].mean():.3f}, weights = [{w_fus[0]:.3f}, {w_fus[1]:.3f}] "
            f"(vs BT {r3_vs_bt['delta']*100:+.2f} pp, p = {r3_vs_bt['p']:.4f})"
        )
        print(
            f"  50% Probit Router     : Acc = {u_r3['acc_routed'].mean()*100:5.2f}% "
            f"at {called_te.mean()*100:.1f}% judge calls"
        )
    return summary


# Alias matching documentation references
run_synthetic_quickstart = run_quickstart


__all__ = [
    "STYLE9_NAMES",
    "extract_style9",
    "fit_style9_rms",
    "transform_style9_pairs",
    "compute_style9",
    "LowRankBTSurrogate",
    "svd_style_decomposition",
    "fit_low_rank_bt",
    "laplace_posterior",
    "fit_user_laplace",
    "laplace_map_update",
    "dynamic_subset_weights",
    "select_coreset",
    "select_qproj",
    "select_fisher",
    "select_dopt",
    "select_eopt",
    "select_semantic",
    "select_w0_surprise",
    "select_random",
    "logit_clip",
    "clipped_logit_average",
    "fit_nonnegative_fusion",
    "probit_margin",
    "route_by_uncertainty",
    "fair_user_macro",
    "paired_signflip_permutation",
    "paired_sign_flip_perm",
    "user_cluster_bootstrap",
    "holm_bonferroni",
    "run_self_tests",
    "run_quickstart",
    "run_synthetic_quickstart",
]


if __name__ == "__main__":
    run_self_tests(verbose=True)
    run_quickstart(seed=0, verbose=True)
