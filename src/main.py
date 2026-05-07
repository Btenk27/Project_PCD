from pathlib import Path

from preprocessing import *
from segmentation import *
from watershed import *
from visualization import *
from evaluation import *

# ====================================
# BASE DIRECTORY
# ====================================

BASE_DIR = Path(__file__).resolve().parent.parent

# ====================================
# IMAGE PATH
# ====================================

image_path = BASE_DIR / "dataset" / "NORMAL" / "normal1.jpeg"

# ====================================
# LOAD IMAGE
# ====================================

image = load_image(str(image_path))