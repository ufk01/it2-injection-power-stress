from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
from enums.config import ConfigEnum
from .membership_fou import IT2FuzzySet


def _val(item: object) -> str:
    return str(item.value) if hasattr(item, "value") else str(item)


LOW = _val(ConfigEnum.LOW)
MEDIUM = _val(ConfigEnum.MEDIUM)
HIGH = _val(ConfigEnum.HIGH)

POWER_COL = _val(ConfigEnum.POWER_COL)
CURRENT_COL = _val(ConfigEnum.CURRENT_COL)
THD_COL = _val(ConfigEnum.THD_COL)


@dataclass(frozen=True)
class FuzzyRule:
    """
    Single IT2 Mamdani-style rule mapping input linguistic terms to a stress output.
    """
    rule_id: str
    conditions: Dict[str, str]
    output_label: str
    output_score: float  
    weight: float = 1.0
    description: str = ""

    def matches(self, terms: Dict[str, str]) -> bool:
        return all(terms.get(col) == expected for col, expected in self.conditions.items())


@dataclass(frozen=True)
class FiringInterval:
    """
    Firing strength interval [f_low, f_high] for a triggered rule.
    """

    rule_id: str
    output_label: str
    output_score: float
    weight: float
    f_low: float
    f_high: float

    @property
    def center(self) -> float:
        return 0.5 * (self.f_low + self.f_high)


class RuleBase:
    """
    Manages IT2 fuzzy rules and computes firing intervals from evaluated memberships.
    """

    def __init__(self, rules: Optional[Iterable[FuzzyRule]] = None) -> None:
        self.rules: List[FuzzyRule] = list(rules) if rules is not None else self.default_rules()

    @staticmethod
    def default_rules() -> List[FuzzyRule]:
        """
        Domain-grounded rules for plastic injection molding electrical stress.
        """
        return [
            # --- 1. Harmonic Anomaly (scenarios dominated by THD) ---
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_01),
                conditions={CURRENT_COL: HIGH, THD_COL: HIGH},
                output_label=_val(ConfigEnum.HARMONIC_ANOMALY),
                output_score=1.00,
                weight=1.30,
                description=_val(ConfigEnum.RULE_01_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_02),
                conditions={POWER_COL: HIGH, THD_COL: HIGH},
                output_label=_val(ConfigEnum.HARMONIC_ANOMALY),
                output_score=0.95,
                weight=1.25,
                description=_val(ConfigEnum.RULE_02_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_03),
                conditions={CURRENT_COL: MEDIUM, THD_COL: HIGH},
                output_label=_val(ConfigEnum.HARMONIC_ANOMALY),
                output_score=0.82,
                weight=1.15,
                description=_val(ConfigEnum.RULE_03_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_04),
                conditions={CURRENT_COL: LOW, THD_COL: HIGH},
                output_label=_val(ConfigEnum.HARMONIC_ANOMALY),
                output_score=0.68,
                weight=1.05,
                description=_val(ConfigEnum.RULE_04_DESCRIPTION),
            ),
            # --- 2. High Load Stress ---
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_05),
                conditions={POWER_COL: HIGH, CURRENT_COL: HIGH, THD_COL: MEDIUM},
                output_label=_val(ConfigEnum.HIGH_STRESS),
                output_score=0.90,
                weight=1.20,
                description=_val(ConfigEnum.RULE_05_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_06),
                conditions={POWER_COL: HIGH, CURRENT_COL: HIGH, THD_COL: LOW},
                output_label=_val(ConfigEnum.HIGH_STRESS),
                output_score=0.78,
                weight=1.10,
                description=_val(ConfigEnum.RULE_06_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_07),
                conditions={CURRENT_COL: HIGH, THD_COL: MEDIUM},
                output_label=_val(ConfigEnum.HIGH_STRESS),
                output_score=0.80,
                weight=1.05,
                description=_val(ConfigEnum.RULE_07_DESCRIPTION),
            ),
            # --- 3. Elevated Regime ---
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_08),
                conditions={POWER_COL: MEDIUM, CURRENT_COL: MEDIUM, THD_COL: MEDIUM},
                output_label=_val(ConfigEnum.ELEVATED),
                output_score=0.55,
                weight=1.00,
                description=_val(ConfigEnum.RULE_08_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_09),
                conditions={POWER_COL: MEDIUM, CURRENT_COL: HIGH, THD_COL: LOW},
                output_label=_val(ConfigEnum.ELEVATED),
                output_score=0.62,
                weight=1.00,
                description=_val(ConfigEnum.RULE_09_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_10),
                conditions={POWER_COL: LOW, CURRENT_COL: LOW, THD_COL: MEDIUM},
                output_label=_val(ConfigEnum.ELEVATED),
                output_score=0.45,
                weight=0.95,
                description=_val(ConfigEnum.RULE_10_DESCRIPTION),
            ),
            # --- 4. Normal Operation ---
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_11),
                conditions={POWER_COL: LOW, CURRENT_COL: LOW, THD_COL: LOW},
                output_label=_val(ConfigEnum.NORMAL),
                output_score=0.15,
                weight=1.00,
                description=_val(ConfigEnum.RULE_11_DESCRIPTION),
            ),
            FuzzyRule(
                rule_id=_val(ConfigEnum.RULE_ID_12),
                conditions={POWER_COL: MEDIUM, CURRENT_COL: MEDIUM, THD_COL: LOW},
                output_label=_val(ConfigEnum.NORMAL),
                output_score=0.32,
                weight=1.00,
                description=_val(ConfigEnum.RULE_12_DESCRIPTION),
            ),
        ]

    @staticmethod
    def evaluate_memberships(
        sets_by_var: Dict[str, Dict[str, IT2FuzzySet]],
        sample: Dict[str, float],
    ) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """
        Evaluate (umf, lmf) for a single timestamp sample across all variables.
        """
        evaluated: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for var_name, term_sets in sets_by_var.items():
            x_val = float(sample[var_name])
            evaluated[var_name] = {}
            for term, fset in term_sets.items():
                umf_arr, lmf_arr = fset.evaluate([x_val])
                evaluated[var_name][term] = (float(umf_arr[0]), float(lmf_arr[0]))
        return evaluated

    def fire_rules(
        self,
        evaluated: Dict[str, Dict[str, Tuple[float, float]]],
        min_firing: float = 0.0,
    ) -> List[FiringInterval]:
        """
        Compute interval firing strengths [f_low, f_high] using minimum t-norm.
        """
        firings: List[FiringInterval] = []
        for rule in self.rules:
            lows: List[float] = []
            highs: List[float] = []
            missing = False

            for col, term in rule.conditions.items():
                var_eval = evaluated.get(col)
                if not var_eval or term not in var_eval:
                    missing = True
                    break
                umf_val, lmf_val = var_eval[term]
                lows.append(lmf_val)
                highs.append(umf_val)

            if missing or not lows:
                continue

            f_low = min(lows)
            f_high = min(highs)
            if f_high < f_low:
                f_low = f_high

            if f_high > min_firing:
                firings.append(
                    FiringInterval(
                        rule_id=rule.rule_id,
                        output_label=rule.output_label,
                        output_score=rule.output_score,
                        weight=rule.weight,
                        f_low=f_low,
                        f_high=f_high,
                    )
                )

        return firings