# FoodBridge simulation | Run every experiment and rebuild the figures
import time

from . import exp1_risk_model, exp2_listing_designs, exp3_supply_sensitivity
from . import exp4_behaviour_robustness, exp5_scoring_ablation, figures

STAGES = [("Experiment 1: risk model", exp1_risk_model),
          ("Experiment 2: listing designs", exp2_listing_designs),
          ("Experiment 3: collector supply", exp3_supply_sensitivity),
          ("Experiment 4: behaviour robustness", exp4_behaviour_robustness),
          ("Experiment 5: scoring ablation", exp5_scoring_ablation),
          ("Figures", figures)]

if __name__ == "__main__":
    start = time.time()
    for title, module in STAGES:
        print(f"\n{title}")
        module.main()
    print(f"\nfinished in {time.time() - start:.0f} seconds")
