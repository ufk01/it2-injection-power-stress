# src/engine.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from enums.config import ConfigEnum
from .membership_fou import IT2FuzzySet
from .rule_base import FiringInterval, RuleBase


def _val(item: object) -> str:
    return str(item.value) if hasattr(item, "value") else str(item)


@dataclass(frozen=True)
class InferenceResult:
    """
    Type-reduced and defuzzified IT2FLS output for a single sample,
    including classical baseline and hybrid FOU-aware comparison metrics.
    """

    stress_score: float         # ağırlıklı tip-azaltma merkezi [0, 1]
    score_low: float            # ağırlıklı alt sınır
    score_high: float           # ağırlıklı üst sınır
    uncertainty: float          # score_high - score_low
    label: str                  # baskın çıkış etiketi
    active_rule_count: int      # tetiklenen kural sayısı
    fallback_reason: str        # "none" | "no_rule" | "low_firing"

    # Akademik/hibrit kıyas alanları
    classical_score: float      # ağırlıksız KM referans skoru
    classical_label: str        # klasik skor için aynı eşik kuralıyla etiket
    weighted_label: str         # ağırlıklı skor için aynı eşik kuralıyla etiket
    hybrid_score: float         # FOU-duyarlı hibrit indirgeme skoru
    hybrid_uncertainty: float   # ortalama FOU genişliği (avg_fou)
    hybrid_label: str           # hibrit skor için aynı eşik kuralıyla etiket
    confidence: float           # FOU belirsizliğine bağlı güven [0, 1]
    method_disagreement: float  # |hybrid_score - classical_score|


class IT2FuzzyEngine:
    """
    Inference engine performing interval firing, classical vs. weighted vs.
    hybrid FOU-aware type-reduction, and defuzzification.
    """

    def __init__(
        self,
        rule_base: Optional[RuleBase] = None,
        min_firing: float = 0.0,
        fallback_label: Optional[str] = None,
        fallback_score: float = 0.35,
        fou_penalty: float = 1.5,
        label_thresholds: Tuple[float, float, float] = (0.40, 0.65, 0.80),
    ) -> None:
        self.rule_base = rule_base or RuleBase()
        self.min_firing = float(min_firing)
        self.fallback_label = fallback_label or _val(ConfigEnum.ELEVATED)
        self.fallback_score = float(fallback_score)
        self.fou_penalty = float(fou_penalty)
        self.label_thresholds = label_thresholds

    @staticmethod
    def _km_bounds(
        scores: np.ndarray,
        low_weights: np.ndarray,
        high_weights: np.ndarray,
    ) -> Tuple[float, float]:
        order = np.argsort(scores)
        scores = scores[order]
        f_lows = low_weights[order]
        f_highs = high_weights[order]

        eps = 1e-12
        low_vals: List[float] = []
        for k in range(len(scores)):
            w = np.concatenate([f_highs[: k + 1], f_lows[k + 1 :]])
            denom = float(np.sum(w))
            if denom > eps:
                low_vals.append(float(np.sum(w * scores) / denom))
        y_l = min(low_vals) if low_vals else float(np.mean(scores))

        high_vals: List[float] = []
        for k in range(len(scores)):
            w = np.concatenate([f_lows[: k + 1], f_highs[k + 1 :]])
            denom = float(np.sum(w))
            if denom > eps:
                high_vals.append(float(np.sum(w * scores) / denom))
        y_r = max(high_vals) if high_vals else float(np.mean(scores))

        if y_r < y_l:
            y_l = y_r = 0.5 * (y_l + y_r)
        return float(np.clip(y_l, 0.0, 1.0)), float(np.clip(y_r, 0.0, 1.0))

    def _classical_km_interval(self, firings: List[FiringInterval]) -> Tuple[float, float]:
        scores = np.array([f.output_score for f in firings], dtype=float)
        f_lows = np.array([max(0.0, f.f_low) for f in firings], dtype=float)
        f_highs = np.array([max(0.0, f.f_high) for f in firings], dtype=float)
        return self._km_bounds(scores, f_lows, f_highs)

    def _weighted_interval(self, firings: List[FiringInterval]) -> Tuple[float, float]:
        scores = np.array([f.output_score for f in firings], dtype=float)
        f_lows = np.array([max(0.0, f.f_low) * f.weight for f in firings], dtype=float)
        f_highs = np.array([max(0.0, f.f_high) * f.weight for f in firings], dtype=float)
        return self._km_bounds(scores, f_lows, f_highs)

    def _hybrid_fou_interval(
        self,
        firings: List[FiringInterval],
        weighted_center: float,
        classical_center: float,
    ) -> Tuple[float, float, float]:
        # Kural bazlı FOU genişliği ve ağırlıklı belirsizliği birlikte kullan
        fou_widths = [max(0.0, f.f_high - f.f_low) for f in firings]
        avg_fou = float(np.mean(fou_widths)) if fou_widths else 0.0
        confidence = float(1.0 / (1.0 + self.fou_penalty * avg_fou))

        # Yüksek FOU'da kural ağırlığı etkisini düşürüp klasik KM merkezine çek
        hybrid_score = confidence * weighted_center + (1.0 - confidence) * classical_center
        return float(np.clip(hybrid_score, 0.0, 1.0)), confidence, avg_fou

    def _dominant_label(self, firings: List[FiringInterval]) -> str:
        label_strength: Dict[str, float] = {}
        for f in firings:
            strength = f.center * f.weight
            label_strength[f.output_label] = label_strength.get(f.output_label, 0.0) + strength
        return max(label_strength.items(), key=lambda kv: kv[1])[0]

    def _score_to_label(self, score: float) -> str:
        low_mid, mid_high, high_anom = self.label_thresholds
        if score >= high_anom:
            return _val(ConfigEnum.HARMONIC_ANOMALY)
        if score >= mid_high:
            return _val(ConfigEnum.HIGH_STRESS)
        if score >= low_mid:
            return _val(ConfigEnum.ELEVATED)
        if score > 0.0:
            return _val(ConfigEnum.NORMAL)
        return self.fallback_label

    def infer_sample(
        self,
        sets_by_var: Dict[str, Dict[str, IT2FuzzySet]],
        sample: Dict[str, float],
    ) -> InferenceResult:
        evaluated = self.rule_base.evaluate_memberships(sets_by_var, sample)
        all_firings = self.rule_base.fire_rules(evaluated, min_firing=-1.0)
        if not all_firings:
            reason = "no_rule"
        else:
            firings = [f for f in all_firings if f.f_high > self.min_firing]
            total_strength = sum(f.f_high * f.weight for f in firings)
            reason = "low_firing" if (not firings or total_strength <= 1e-12) else "none"

        if reason != "none":
            return InferenceResult(
                stress_score=self.fallback_score,
                score_low=self.fallback_score,
                score_high=self.fallback_score,
                uncertainty=0.0,
                label=self.fallback_label,
                active_rule_count=0,
                fallback_reason=reason,
                classical_score=self.fallback_score,
                classical_label=self.fallback_label,
                weighted_label=self.fallback_label,
                hybrid_score=self.fallback_score,
                hybrid_uncertainty=0.0,
                hybrid_label=self.fallback_label,
                confidence=0.0,
                method_disagreement=0.0,
            )

        c_low, c_high = self._classical_km_interval(firings)
        classical_center = 0.5 * (c_low + c_high)

        w_low, w_high = self._weighted_interval(firings)
        weighted_center = 0.5 * (w_low + w_high)

        hybrid_score, confidence, avg_fou = self._hybrid_fou_interval(
            firings=firings,
            weighted_center=weighted_center,
            classical_center=classical_center,
        )

        dominant_label = self._dominant_label(firings)
        uncertainty = float(max(0.0, w_high - w_low))

        return InferenceResult(
            stress_score=float(weighted_center),
            score_low=float(w_low),
            score_high=float(w_high),
            uncertainty=uncertainty,
            label=dominant_label,
            active_rule_count=len(firings),
            fallback_reason="none",
            classical_score=float(classical_center),
            classical_label=self._score_to_label(classical_center),
            weighted_label=self._score_to_label(weighted_center),
            hybrid_score=hybrid_score,
            hybrid_uncertainty=avg_fou,
            hybrid_label=self._score_to_label(hybrid_score),
            confidence=confidence,
            method_disagreement=float(abs(hybrid_score - classical_center)),
        )

    def infer_dataframe(
        self,
        sets_by_var: Dict[str, Dict[str, IT2FuzzySet]],
        df: pd.DataFrame,
        feature_cols: Iterable[str],
    ) -> pd.DataFrame:
        cols = list(feature_cols)
        rows: List[Dict[str, object]] = []

        records = df[cols].to_dict(orient="records")
        for rec in records:
            sample = {col: float(rec[col]) for col in cols}
            res = self.infer_sample(sets_by_var, sample)
            rows.append(
                {
                    "it2_stress_score": res.stress_score,
                    "it2_score_low": res.score_low,
                    "it2_score_high": res.score_high,
                    "it2_uncertainty": res.uncertainty,
                    "it2_label": res.label,
                    "it2_active_rules": res.active_rule_count,
                    "it2_fallback_reason": res.fallback_reason,
                    "it2_classical_score": res.classical_score,
                    "it2_classical_label": res.classical_label,
                    "it2_weighted_label": res.weighted_label,
                    "it2_hybrid_score": res.hybrid_score,
                    "it2_hybrid_uncertainty": res.hybrid_uncertainty,
                    "it2_hybrid_label": res.hybrid_label,
                    "it2_confidence": res.confidence,
                    "it2_method_disagreement": res.method_disagreement,
                }
            )

        out = pd.DataFrame(rows, index=df.index)
        return pd.concat([df, out], axis=1)

    @staticmethod
    def summarize_fallback(df: pd.DataFrame) -> pd.Series:
        """
        Return counts of fallback reasons ('none', 'no_rule', 'low_firing').
        """
        if "it2_fallback_reason" not in df.columns:
            return pd.Series(dtype=int)
        return df["it2_fallback_reason"].value_counts(dropna=False)

    @staticmethod
    def summarize_methods(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Build a clean per-method score table and separate dataset-level
        comparison metrics (no duplicated flip-rate columns per row).
        """
        metrics: Dict[str, Dict[str, float]] = {}
        mapping = {
            "Classical KM": "it2_classical_score",
            "Weighted IT2": "it2_stress_score",
            "Hybrid FOU-Aware": "it2_hybrid_score",
        }
        for name, col in mapping.items():
            if col in df.columns:
                s = df[col]
                metrics[name] = {
                    "mean": float(s.mean()),
                    "std": float(s.std()),
                    "min": float(s.min()),
                    "max": float(s.max()),
                }

        summary_df = pd.DataFrame(metrics).T
        diagnostics: Dict[str, float] = {}

        if {"it2_classical_label", "it2_hybrid_label"}.issubset(df.columns):
            diagnostics["flip_rate_hybrid_vs_classical"] = float(
                (df["it2_hybrid_label"] != df["it2_classical_label"]).mean()
            )
        if {"it2_weighted_label", "it2_hybrid_label"}.issubset(df.columns):
            diagnostics["flip_rate_hybrid_vs_weighted"] = float(
                (df["it2_hybrid_label"] != df["it2_weighted_label"]).mean()
            )
        if "it2_method_disagreement" in df.columns:
            diagnostics["mean_disagreement_vs_classical"] = float(
                df["it2_method_disagreement"].mean()
            )
            high_fou_mask = (
                df["it2_hybrid_uncertainty"] >= df["it2_hybrid_uncertainty"].quantile(0.90)
                if "it2_hybrid_uncertainty" in df.columns
                else None
            )
            if high_fou_mask is not None and bool(high_fou_mask.any()):
                diagnostics["top10_fou_disagreement"] = float(
                    df.loc[high_fou_mask, "it2_method_disagreement"].mean()
                )

        return summary_df, diagnostics