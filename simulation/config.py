# FoodBridge simulation | Platform constants and behaviour settings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
CACHE = Path(__file__).resolve().parent / ".cache"

AREAS = ["Badda", "Banani", "Baridhara", "Bashundhara", "Dhanmondi", "Farmgate", "Gulshan", "Jatrabari",
         "Khilgaon", "Kuril", "Lalbagh", "Malibagh", "Mirpur", "Mohakhali", "Mohammadpur", "Motijheel",
         "Old Dhaka", "Rampura", "Shyamoli", "Tejgaon", "Uttara", "Wari"]
COORD = np.array([[23.7806, 90.4258], [23.7937, 90.4066], [23.8010, 90.4210], [23.8135, 90.4310], [23.7461, 90.3742],
                  [23.7561, 90.3872], [23.7925, 90.4140], [23.7104, 90.4344], [23.7497, 90.4290], [23.8200, 90.4210],
                  [23.7189, 90.3880], [23.7510, 90.4130], [23.8069, 90.3687], [23.7780, 90.4050], [23.7662, 90.3586],
                  [23.7330, 90.4172], [23.7100, 90.4074], [23.7625, 90.4254], [23.7745, 90.3650], [23.7640, 90.3930],
                  [23.8759, 90.3795], [23.7184, 90.4170]])
NA = len(AREAS)
DIST = np.sqrt(((COORD[:, None, 0] - COORD[None, :, 0]) * 111.0) ** 2
               + ((COORD[:, None, 1] - COORD[None, :, 1]) * 102.0) ** 2)

TYPES = ["Cooked Meal", "Bakery", "Fruits & Vegetables", "Dry Food", "Drinks & Dairy"]
T_SHARE = np.array([.42, .2, .14, .12, .12])
T_QTY = [(3.4, .6), (3.0, .6), (3.1, .6), (3.3, .7), (2.9, .6)]
T_EXP = [(2, 8), (6, 24), (12, 48), (24, 48), (6, 36)]

DONOR_W = np.array([2, 5, 2, 2, 5, 3, 6, 1, 1, 1, 1, 2, 2, 3, 2, 5, 2, 2, 2, 4, 2, 3], float)
COLL_W = np.array([3, 2, 1, 2, 3, 2, 1, 4, 3, 1, 3, 2, 5, 1, 5, 2, 4, 3, 3, 2, 3, 3], float)
DONOR_W /= DONOR_W.sum()
COLL_W /= COLL_W.sum()

DIURNAL = np.array([.2, .1, .1, .1, .2, .6, 1.2, 1.8, 2.2, 2.0, 1.6, 1.8, 2.4, 2.2, 1.4, 1.2, 1.4, 1.8, 2.4, 2.6, 2.2, 1.4, .8, .4])
DIURNAL /= DIURNAL.sum()
POST_HOURS = np.array([0, 0, 0, 0, 0, .3, .8, 1.5, 1.5, 1, .8, 1.5, 3, 2.5, 1.2, .8, 1, 2, 3, 3, 2, 1, .5, .1])
POST_HOURS /= POST_HOURS.sum()

STEP_HOURS = 0.25

BEHAVIOUR = dict(
    attention_continue=0.78,
    base_logit=0.9,
    taste_weight=0.9,
    distance_weight=0.22,
    small_leftover_share=0.35,
    small_leftover_penalty=0.8,
    release_probability=0.07,
    speed_kmh=14.0,
)

FEATURES = ["type_cooked", "type_bakery", "type_fruit_veg", "type_dry", "type_drinks_dairy", "servings_left",
            "share_left", "hours_left", "hours_since_post", "hour_of_day", "weekend", "collector_density_area",
            "competing_servings_area", "open_servings_total", "open_posts_total", "log_quantity", "life_fraction_left"]

TRAIN_SEEDS = range(100, 124)
TEST_SEEDS = range(200, 208)
EVAL_SEEDS = range(300, 324)
NEAR_VALIDATION_SEEDS = range(400, 408)
NEAR_CANDIDATES = [0.0, 0.05, 0.1, 0.2, 0.3]
NEAR_K = 0.05
SUPPLY_SEEDS = range(500, 512)
SUPPLY_LEVELS = [30, 45, 60, 80, 110]
ROBUSTNESS_SEEDS = range(600, 612)
ABLATION_SEEDS = range(300, 324)
