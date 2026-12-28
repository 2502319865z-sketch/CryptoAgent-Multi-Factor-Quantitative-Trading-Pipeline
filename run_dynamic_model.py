# run_dynamic_model.py

from dynamic_model import run_dynamic_factor_weighting
from pathlib import Path

MODEL_CONFIG = {
    "rolling_window": 12,
    "temperature": 1.0,
    "cap_w_max": 0.25,
    "change_limit_dw_max": 0.10,
    "costs_bps": 5,
    "weighting_scheme": "EW",
}

BASE_RESULTS_DIR = Path("./week5_crypto/stage3_output/clean_data")  
BTC_RETURNS_PATH = Path("./week5_crypto/stage3_output/btc_returns_full.csv")  

OUTPUT_DIR = Path("./week5_crypto/stage3_output/dynamic_model_output")

def main():
    run_dynamic_factor_weighting(
        base_results_dir=BASE_RESULTS_DIR,
        output_dir=OUTPUT_DIR,
        btc_returns_path=BTC_RETURNS_PATH,
        config=MODEL_CONFIG,
    )
    print("\nDynamic model execution finished successfully!")
    print(f"Check results in: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
