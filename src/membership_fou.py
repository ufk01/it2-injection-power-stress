from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, Tuple
from enums.config import ConfigEnum
import numpy as np

class TrapezoidGeometry:
    """
    Handle ordering and boundary clamping for trapezoidal vertices.
    Yamuk köşeleri için sıralama ve sınır kısıtlama işlemlerini gerçekleştirin.
    """
    @staticmethod
    def normalize(params: ConfigEnum.TRAP_PARAMS.value, lower_bound: float | None = None, upper_bound: float | None = None) -> ConfigEnum.TRAP_PARAMS.value:
        """
        Return sorted (a <= b <= c <= d) vertices optionally clamped to bounds.
        Yamuğun sınırlarını düzgün bir şekilde sıralar ve isteğe bağlı olarak alt ve üst sınırlarla sınırlar.
        """
        values = [float(v) for v in params]
        if lower_bound is not None:
            values = [max(v, lower_bound) for v in values]
        if upper_bound is not None:
            values = [min(v, upper_bound) for v in values]
        a, b, c, d = sorted(values)
        return (a, b, c, d)
    
class MembershipFunctions:
    """
    Evaluates standard triangular and trapezoidal membership cruves.
    Standart üçgen ve yamuk üyelik eğrilerini değerlendirir ve doğrular.
    """
    @staticmethod
    def triangular(x: np.ndarray| Iterable[float], params: ConfigEnum.TRI_PARAMS.value) -> np.ndarray:
        """
        Evaluate a triangular membership function over array x.
        x dizisi üzerinde üçgen bir üyelik fonksiyonunu değerlendirir.
        """
        a, b, c = (float(v) for v in params)
        if not (a <= b <= c):
            raise ValueError(f"Triangular parameters must satisfy a <= b <= c, got {params}")
        x_arr = np.asarray(x, dtype=float)
        y = np.zeros_like(x_arr, dtype=float)
        if b > a:
            left_mask = (x_arr > a) & (x_arr < b)
            y[left_mask] = (x_arr[left_mask] - a) / (b - a)
        if c > b:
            right_mask = (x_arr > b) & (x_arr < c)
            y[right_mask] = (c - x_arr[right_mask]) / (c - b)
        y[x_arr == b] = 1.0
        return np.clip(y, 0.0, 1.0)
    
    @staticmethod
    def trapezoidal(x: np.ndarray | Iterable[float], params: ConfigEnum.TRAP_PARAMS.value) -> np.ndarray:
        """
        Evaluate a trapezodial membership function over array x.
        x dizisi üzerinde yamuk biçimli bir üyelik fonksiyonunu değerlendirin.
        """
        a, b, c, d = TrapezoidGeometry.normalize(params)
        x_arr = np.asarray(x, dtype=float)
        y = np.zeros_like(x_arr, dtype=float)
        if b > a:
            left_mask = (x_arr > a) & (x_arr < b)
            y[left_mask] = (x_arr[left_mask] - a) / (b - a)
        plateau_mask = (x_arr >= b) & (x_arr <= c)
        y[plateau_mask] = 1.0
        if d > c:
            right_mask = (x_arr > c) & (x_arr < d)
            y[right_mask] = (d - x_arr[right_mask]) / (d - c)
        return np.clip(y, 0.0, 1.0)
       
@dataclass(frozen=True)
class IT2FuzzySet:
    """
    Interval Type-2 fuzzy set defined by UMF and LMF trapezoidal parameters.
    UMF ve LMF yamuk parametreleri ile tanımlanan aralık tip-2 bulanık küme.
    """
    name: str
    umf_params: ConfigEnum.TRAP_PARAMS.value
    lmf_params: ConfigEnum.TRAP_PARAMS.value
    lmf_peak: float = 0.85
    
    def __post_init__(self) -> None:
        if not (0.0 < self.lmf_peak <= 1.0):
            raise ValueError("lmf_peak must be within (0.0, 1.0].")
        object.__setattr__(self, "umf_params", TrapezoidGeometry.normalize(self.umf_params))
        object.__setattr__(self, "lmf_params", TrapezoidGeometry.normalize(self.lmf_params))
    
    def evaluate(self, x: np.ndarray | Iterable[float]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute (umf_values, lmf_values) while guaranteeing LMF(x) <= UMF(x).
        LMF(x) <= UMF(x) olmasını garanti altına alarak (umf_values, lmf_values) değerlerini hesaplayın.
        """
        x_arr = np.asarray(x, dtype=float)
        umf = MembershipFunctions.trapezoidal(x_arr, self.umf_params)
        lmf_raw = MembershipFunctions.trapezoidal(x_arr, self.lmf_params)
        lmf = np.minimum(np.clip(lmf_raw, 0.0, self.lmf_peak), umf)
        return umf, lmf
    
    def fou_width(self, x: np.ndarray | Iterable[float]) -> np.ndarray:
        """
        Compute UMF(x) - LMF(x) across input points x.
        Girdi noktaları x genelinde UMF(x) - LMF(x) değerini hesaplayın.
        """
        umf, lmf = self.evaluate(x)
        return umf - lmf
        
class FOUBandStrategy:
    """
    Derives UMF and LMF trapezoids from a base trapezoid and FOU ratio.
    Bir temel yamuktan ve FOU oranından UMF ve LMF yamukları türetir.
    """
    
    def __init__(self, fou_ratio: float = 0.15, lmf_peak: float = 0.85) -> None:
        if not (0.0 <= fou_ratio < 0.5):
            raise ValueError("fou_ratio must be in [0.0, 0.5).")
        if not (0.0 < lmf_peak <= 1.0):
            raise ValueError("lmf_peak must be in (0.0, 1.0].")
        self.fou_ratio = float(fou_ratio)
        self.lmf_peak = float(lmf_peak)
        
    def build_bounds(
        self,
        base_params: Tuple[float, float, float, float],
        span: float,
        lower_bound: float,
        upper_bound: float,
        shoulder: str | None = None,
    ) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]]:
        a, b, c, d = TrapezoidGeometry.normalize(base_params, lower_bound, upper_bound)
        delta = max(self.fou_ratio * max(float(span), 1e-6) * 0.25, 0.0)

        umf_a, umf_b, umf_c, umf_d = a - delta, b - 0.5 * delta, c + 0.5 * delta, d + delta
        lmf_a, lmf_b, lmf_c, lmf_d = (
            a + delta,
            min(b + 0.5 * delta, c),
            max(c - 0.5 * delta, b),
            d - delta,
        )

        if shoulder == "low":
            umf_a = umf_b = lmf_a = lower_bound
            lmf_b = min(b, lmf_c)
        elif shoulder == "high":
            umf_c = umf_d = lmf_d = upper_bound
            lmf_c = max(c, lmf_b)

        umf_params = TrapezoidGeometry.normalize(
            (umf_a, umf_b, umf_c, umf_d), lower_bound, upper_bound
        )
        lmf_params = TrapezoidGeometry.normalize(
            (lmf_a, lmf_b, lmf_c, lmf_d), lower_bound, upper_bound
        )
        return umf_params, lmf_params
    
class QuantileAnchorCalculator:
  """
  Computes base trapezoidal anchors for Low, Medium, and High regimes.
  Düşük, Orta ve Yüksek rejimler için temel yamuk ankrajları hesaplar.
  """

  @staticmethod
  def compute_bases(
      var_stats: Dict[str, float],
      min_val: float,
      max_val: float,
  ) -> Dict[str, ConfigEnum.TRAP_PARAMS.value]:
    """
    Map min, quartiles (25%, 50%, 75%), and max to base trapezoids.
    Minimum değeri, çeyrek değerleri (%25, %50, %75) ve maksimum değeri temel yamuklara eşleyin.
    """
    q25 = float(var_stats["25%"])
    q50 = float(var_stats["50%"])
    q75 = float(var_stats["75%"])
    low_plateau_end = max(min_val, min(q25, q50))
    low_fall_end = max(low_plateau_end + 1e-6, q25 + 0.15 * (q50 - q25))
    med_rise_start = max(min_val, q25 - 0.10 * (q50 - min_val))
    med_plateau_start = max(med_rise_start, q50 - 0.20 * (q50 - q25))
    med_plateau_end = min(max_val, q50 + 0.20 * (q75 - q50))
    med_fall_end = min(
        max_val, max(med_plateau_end + 1e-6, q75 + 0.15 * (max_val - q75))
    )
    high_rise_start = max(min_val, q75 - 0.15 * (q75 - q50))
    high_plateau_start = max(high_rise_start + 1e-6, q75)
    return {
        ConfigEnum.LOW.value: (min_val, min_val, low_plateau_end, low_fall_end),
        ConfigEnum.MEDIUM.value: (
            med_rise_start,
            med_plateau_start,
            med_plateau_end,
            med_fall_end,
        ),
        ConfigEnum.HIGH.value: (high_rise_start, high_plateau_start, max_val, max_val),
    }

class MembershipFOUBuilder:
  """
  Coordinates anchor calculation and FOU band generation across variables.
  Değişkenler genelinde çapa hesaplamasını ve FOU bandı oluşturma sürecini koordine eder.
  """
  LINGUISTIC_TERMS: Tuple[str, ...] = (ConfigEnum.LOW.value, ConfigEnum.MEDIUM.value, ConfigEnum.HIGH.value)
  def __init__(
      self,
      fou_ratio: float = 0.15,
      lmf_peak: float = 0.85,
      anchor_calculator: QuantileAnchorCalculator | None = None,
      band_strategy: FOUBandStrategy | None = None,
  ) -> None:
    self.anchor_calculator = anchor_calculator or QuantileAnchorCalculator()
    self.band_strategy = band_strategy or FOUBandStrategy(
        fou_ratio=fou_ratio, lmf_peak=lmf_peak
    )

  def build_variable_sets(
      self,
      var_stats: Dict[str, float],
      universe_min: float | None = None,
      universe_max: float | None = None,
  ) -> Dict[str, IT2FuzzySet]:
    """
    Create Low, Medium, and High IT2 fuzzy sets for a single variable.
    Tek bir değişken için Düşük, Orta ve Yüksek IT2 bulanık kümeleri oluşturun.
    """
    min_val = (
        float(var_stats["min"]) if universe_min is None else float(universe_min)
    )
    max_val = (
        float(var_stats["max"]) if universe_max is None else float(universe_max)
    )
    if max_val <= min_val:
      max_val = min_val + 1e-6
    span = max_val - min_val
    bases = self.anchor_calculator.compute_bases(var_stats, min_val, max_val)
    fuzzy_sets: Dict[str, IT2FuzzySet] = {}
    for term in self.LINGUISTIC_TERMS:
      umf_p, lmf_p = self.band_strategy.build_bounds(
          base_params=bases[term],
          span=span,
          lower_bound=min_val,
          upper_bound=max_val,
      )
      fuzzy_sets[term] = IT2FuzzySet(
          name=term,
          umf_params=umf_p,
          lmf_params=lmf_p,
          lmf_peak=self.band_strategy.lmf_peak,
      )
    return fuzzy_sets

  def build_all_inputs(
      self,
      summary_stats: Dict[str, Dict[str, float]],
      universes: Dict[str, Tuple[float, float]] | None = None,
  ) -> Dict[str, Dict[str, IT2FuzzySet]]:
    """
    Build IT2 fuzzy sets for each variable in summary_stats.
    summary_stats içindeki her bir değişken için IT2 bulanık kümeleri oluşturun.
    """
    universes = universes or {}
    sets_by_var: Dict[str, Dict[str, IT2FuzzySet]] = {}
    for var_name, stats in summary_stats.items():
      u_min, u_max = universes.get(var_name, (None, None))
      sets_by_var[var_name] = self.build_variable_sets(
          stats,
          universe_min=u_min,
          universe_max=u_max,
      )
    return sets_by_var
    
    
        
        
    

    