from enums.config import ConfigEnum
from pathlib import Path
from src import DataLoader, VerifyFOU, IT2FuzzyEngine, MembershipFOUBuilder, RuleBase
import numpy as np
import pandas as pd

def main() -> None:
    loader = DataLoader(ConfigEnum)
    working_df = loader.run_data_loader(
        methods=ConfigEnum.DATA_LOADER_VISUALIZE_METHOD.value,
        sheet_name=ConfigEnum.FINAL_SHEET_NAME.value,
        state_value=ConfigEnum.WORKING.value,
    )
    verify_fou = VerifyFOU()
    dataset_path = (
        Path(ConfigEnum.FINAL_DATASET_PATH.value)
        / ConfigEnum.FINAL_DATASET_SHEET_NAME.value
    )
    working_df, stats = verify_fou.load_working_stats(
        dataset_path,
        sheet_name=ConfigEnum.FINAL_SHEET_NAME.value,
    )
    print(f"Working line number: {len(working_df)}", flush=True)
    fou_ratio = 0.15
    lmf_peak = 0.85
    verify_fou.verify_sets(working_df, stats, fou_ratio=fou_ratio, lmf_peak=lmf_peak)
    feature_cols = list(ConfigEnum.REQUIRED_COLUMNS.value)
    universes = {
        col: (0.0, 15.0)
        if col == ConfigEnum.THD_COL.value
        else (0.0, float(np.percentile(working_df[col].dropna(), 99.5)))
        for col in feature_cols
    }
    builder = MembershipFOUBuilder(fou_ratio=fou_ratio, lmf_peak=lmf_peak)
    sets_by_var = builder.build_all_inputs(stats, universes=universes)
    engine = IT2FuzzyEngine(rule_base=RuleBase())
    result_df = engine.infer_dataframe(sets_by_var, working_df, feature_cols)
    zero_rule_count = int((result_df["it2_active_rules"] == 0).sum())
    zero_rule_pct = 100.0 * zero_rule_count / max(len(result_df), 1)
    print("\n=== IT2FLS Inference Summary (Working) ===", flush=True)
    print(result_df["it2_label"].value_counts(dropna=False).to_string(), flush=True)
    print(
        f"Zero-rule (fallback) rows: {zero_rule_count} / {len(result_df)} ({zero_rule_pct:.2f}%)",
        flush=True,
    )
    print(
        f"Mean stress score: {result_df['it2_stress_score'].mean():.4f} | "
        f"Mean uncertainty: {result_df['it2_uncertainty'].mean():.4f}",
        flush=True,
    )
    output_xlsx = Path(ConfigEnum.FINAL_DATASET_PATH.value) / ConfigEnum.OUTPUT_XLSX.value
    result_df.to_excel(output_xlsx, index=False)
    print(f"Inference saved to: {output_xlsx.resolve()}", flush=True)

    fallback_summary = engine.summarize_fallback(result_df)
    print("\n=== Fallback Breakdown ===", flush=True)
    print(fallback_summary.to_string(), flush=True)

    summary_df, diagnostics = engine.summarize_methods(result_df)
    print("\n=== Defuzzification Comparison ===", flush=True)
    print(summary_df.to_string(), flush=True)

    if diagnostics:
        print("\n=== Comparison Diagnostics ===", flush=True)
        for key, value in diagnostics.items():
            print(f"  {key}: {value:.4f}", flush=True)

    metrics_dir = Path(ConfigEnum.METRICS_DIR.value)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(metrics_dir / ConfigEnum.SUMMARY_OUTPUT_CSV.value)


if __name__ == "__main__":
    main()