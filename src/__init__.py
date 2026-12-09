"""WaferDefectDetection core package (SPEC v2.2)."""

LABEL_ORDER = ("C", "D", "EL", "ER", "L", "NF", "S", "R")
NUM_CLASSES = len(LABEL_ORDER)
WAFER_SHAPE = (52, 52)
INPUT_SHAPE = (3, 52, 52)
