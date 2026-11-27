"""
Use case 1: wheat plants growing in their soil and their light, hour by hour, from their sowing.

    python run.py [days] [folder]      by default 25 days, outputs/from_sowing

The stand is the settings' (SOWING_DENSITY over SCENE_SIZE): by default two plants in one row.

Each plant is Adel's shoot on its crown, ArchiSimple's roots, GRANAP's anatomy of every section, MECHA's water flow
from the soil to the leaves, CNW-Grass's gas exchange and Caribu's light (models.WheatPlant); the soil is Richards'
equation on an adaptive grid (component.RichardsSoilModel). Caribu's light is the direct light and its scattering in
the infinite canopy (its nested radiosity, models.LIGHT_SCENARIO), the sun's and the sky's, every hour.

What the run writes in its folder, after every hour (all tables can be read while it runs):
    summaries/Plant/WheatPlant/summaries.csv, summaries/Soil/RichardsSoilModel/summaries.csv
                        every component's variables, per plant and for the soil
    summaries/hand_declared/: leaves.csv, roots.csv, plant_water.csv, leaf_water.csv, soil_water.csv
                        the leaves' gas exchange, the roots' water, the water diagnostics (models.TABLES)
    summaries/conservation.csv
                        the plant's and the soil's water balances (inflow, outflow, change, residual)
    run.json            the run's progress, then its end: the time each model and component took
    frames/             an encoding3d frame every 12 hours (open frames/scene.fspm.json in ParaView), while it runs
    frames.fspm.zip     at the end, the frames packed into one file, checked, then the folder removed (ParaView
                        opens the archive as the folder)
    checkpoints/        the last day's (Scene.load_checkpoint resumes the run from it, the frames unpacked again)
"""
import os
import sys

from openalea.caribu.component import CaribuLightModel
from openalea.metafspm import Compute, planting, Scene, SceneRecorder, stand

from component import RichardsSoilModel
from models import (FRAME_VARIABLES, LIGHT_SCENARIO, SCENE_TRANSLATOR, SOIL_SCENARIO, TABLES, WHEAT_SCENARIO,
                    WheatPlant, weather)

DAYS = float(sys.argv[1]) if len(sys.argv) > 1 else 25
HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "outputs", "from_sowing")
TIME_STEP = "1 h"
START = "2026-05-10 00:00"     # the sowing, a May day: the first blade emerges after about a week (100 °Cd)

# The stand: rows ROW_SPACING apart (m), sown at SOWING_DENSITY (plants m-2; 400/3: 5 cm apart in 15 cm rows) over
# a scene of SCENE_SIZE (m: along the rows, x, and across them, y; the scene periodic): as many rows as fit across
# it and as many plants per row as the density puts along it, at least one of each (the stand's extent the nearest
# whole rows and plants). The plants sown 3 cm deep, each turned a third of a turn from the one before. By default
# 0.10 x 0.15 m: one row of two plants; e.g. (0.40, 0.75): five rows of eight
ROW_SPACING = 0.15
SOWING_DENSITY = 400 / 3
SCENE_SIZE = (0.10, 0.15)
rows = max(1, round(SCENE_SIZE[1] / ROW_SPACING))
plants_per_row = max(1, round(SCENE_SIZE[0] * SOWING_DENSITY * ROW_SPACING))
plants = stand(rows * plants_per_row, rows=rows, row_spacing=ROW_SPACING, sowing_density=SOWING_DENSITY, depth=0.03,
               rotation=120.)
print(f"{rows * plants_per_row} plants: {rows} rows of {plants_per_row}, "
      f"a scene of {plants.x_range:.3g} x {plants.y_range:.3g} m")

scene = Scene(
    planting(plants, WheatPlant, WHEAT_SCENARIO),
    environment=[RichardsSoilModel, CaribuLightModel],
    environment_scenarios=[SOIL_SCENARIO, LIGHT_SCENARIO],
    translator=SCENE_TRANSLATOR,              # the roots take up the soil's water at the soil's water potential
    forcings=weather(START),                  # a clear May day's light and air, a rain on the second day
    time_step=TIME_STEP,
    start=START,
    # threads: the kernels', the plant solve's blocks' and the sections' reduced archetypes' ("auto": the processors,
    # each part taking those that pay; BLAS stays at one)
    compute=Compute(threads="auto"),
    recorder=SceneRecorder(
        FOLDER,
        tables=TABLES,
        frame_period="12 h",
        frame_views="default",                # the shoot, the roots and the soil, coloured, for ParaView
        frame_options={"variables": FRAME_VARIABLES},
        display_period="1 d",                 # the sections drawn once a day, those of the first plant only
        display_plants=["p0"],
        checkpoint_period="1 d",
        keep_checkpoints=1),                  # the last one only: each removed once the next is written
)

scene.simulate(round(DAYS * 24))
scene.recorder.pack()      # the frames in one file, frames.fspm.zip, checked, then the folder removed
