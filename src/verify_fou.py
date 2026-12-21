# verify_fou.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enums.config import ConfigEnum
from .membership_fou import MembershipFOUBuilder

OUTPUT_PLOT = (Path(ConfigEnum.FINAL_DATASET_PATH.value) / Path(ConfigEnum.FOU_VERIFY_PREVIEW_PNG.value).name)
FEATURE_COLS = ConfigEnum.REQUIRED_COLUMNS.value


def _enum_value(val: object) -> str:
    return str(val.value) if hasattr(val, "value") else str(val)


class VerifyFOU:
    def load_working_stats(
        self,
        xlsx_path: Path,
        sheet_name: str | int | None = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
        path = Path(xlsx_path)
        if path.is_dir():
            excel_files = sorted(path.glob("*.xlsx"))
            if not excel_files:
                raise FileNotFoundError(f"'{path}' klasöründe .xlsx dosyası bulunamadı.")
            path = excel_files[0]

        xls = pd.ExcelFile(path)
        target_sheet = (
            sheet_name
            if (sheet_name is not None and sheet_name in xls.sheet_names)
            else xls.sheet_names[0]
        )
        df = pd.read_excel(xls, sheet_name=target_sheet)

        working_state = _enum_value(ConfigEnum.WORKING)
        working = df[df["operating_state"] == working_state].copy()
        if working.empty:
            raise ValueError(f"operating_state == '{working_state}' için kayıt bulunamadı.")

        summary_stats: Dict[str, Dict[str, float]] = {}
        for col in FEATURE_COLS:
            series = working[col].dropna().to_numpy(dtype=float)
            q25, q50, q75 = np.percentile(series, [25, 50, 75])
            summary_stats[col] = {
                "min": float(np.min(series)),
                "25%": float(q25),
                "50%": float(q50),
                "75%": float(q75),
                "max": float(np.max(series)),
            }
        return working, summary_stats

    def verify_sets(
        self,
        working: pd.DataFrame,
        summary_stats: Dict[str, Dict[str, float]],
        fou_ratio: float = 0.15,
        lmf_peak: float = 0.85,
    ) -> None:
        universes: Dict[str, Tuple[float, float]] = {}
        for col in FEATURE_COLS:
            if col == "fld_InsTHDCurrentTotal":
                universes[col] = (0.0, 15.0)
            else:
                universes[col] = (0.0, float(np.percentile(working[col].dropna(), 99.5)))

        builder = MembershipFOUBuilder(fou_ratio=fou_ratio, lmf_peak=lmf_peak)
        sets_by_var = builder.build_all_inputs(summary_stats, universes=universes)

        low_key = _enum_value(ConfigEnum.LOW)
        med_key = _enum_value(ConfigEnum.MEDIUM)
        high_key = _enum_value(ConfigEnum.HIGH)

        colors = {
            low_key: "#2b8cbe",
            med_key: "#4daf4a",
            high_key: "#e41a1c",
        }

        fig, axes = plt.subplots(1, len(FEATURE_COLS), figsize=(16, 4.5))
        if len(FEATURE_COLS) == 1:
            axes = [axes]

        for ax, col in zip(axes, FEATURE_COLS):
            u_min, u_max = universes[col]
            x = np.linspace(u_min, u_max, 400)

            print(f"\n=== {col} (evren: [{u_min:.2f}, {u_max:.2f}]) ===", flush=True)
            for term, fset in sets_by_var[col].items():
                term_label = _enum_value(term)
                umf, lmf = fset.evaluate(x)
                fou = fset.fou_width(x)

                assert not np.isnan(umf).any() and not np.isnan(lmf).any(), f"NaN çıktı: {col} - {term_label}"
                assert np.all(lmf <= umf + 1e-12), f"LMF > UMF ihlali: {col} - {term_label}"
                assert np.all((umf >= 0.0) & (umf <= 1.0)), f"UMF [0,1] dışında: {col} - {term_label}"

                umf_rounded = [round(float(v), 2) for v in fset.umf_params]
                lmf_rounded = [round(float(v), 2) for v in fset.lmf_params]

                print(
                    f"  {term_label:10s} | UMF={umf_rounded} "
                    f"| LMF={lmf_rounded} "
                    f"| max_FOU={fou.max():.3f}",
                    flush=True,
                )

                color = colors.get(term_label, "#333333")
                ax.plot(x, umf, color=color, lw=1.8, label=f"{term_label} (UMF)")
                ax.plot(x, lmf, color=color, lw=1.2, ls="--", label=f"{term_label} (LMF)")
                ax.fill_between(x, lmf, umf, color=color, alpha=0.18)

            ax.set_title(col)
            ax.set_ylim(-0.05, 1.08)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=7.5, loc="upper right")

        OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(OUTPUT_PLOT, dpi=150)
        plt.close(fig)
        print(f"\nGraph is saved: {OUTPUT_PLOT.resolve()}", flush=True)