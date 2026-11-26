"""One colour palette for the paper figures, and what each colour stands for.

Every figure draws from PALETTE. Within one figure a colour has one meaning. In Figs 8, S4 and S5 the hue marks the
sampling strategy: ORIG blues, SMOTE pinks/reds, UNDER yellow/orange, and the balanced random forests
(ORIG BRF / BRF-W) grays.
"""

PALETTE = {
    'sky': '#4FC3F7', 'blue': '#2F6FD0', 'royal': '#1A32C4', 'ink': '#14213D',
    'teal': '#009688', 'purple': '#7B4FD0', 'lavender': '#B7A6EC',
    'pink': '#FF70C0', 'raspberry': '#D6336C', 'red': '#D50032',
    'gold': '#FFC400', 'amber': '#ED9B40', 'tangerine': '#F4620A',
    'light_gray': '#B4B4B4', 'gray': '#6B6B6B', 'dark_gray': '#3C3C3C',
}
P = PALETTE

# Fig 4: colour = sampling strategy (balanced random forests apart, in gray), shape = model family. The second variant
# of a family (RF-W, GP-RBF, BRF-W) is drawn as an open marker.
KFOLD_COLORS = {'ORIG': P['blue'], 'SMOTE': P['raspberry'], 'UNDER': P['amber'], 'ORIG BRF': P['gray']}
KFOLD_MARKERS = {'RF': 's', 'GP': 'o', 'BRF': '^'}
KFOLD_OPEN = ['RF-W', 'GP-RBF', 'BRF-W']

# Fig 8, S4, S5: a clearly different shade for each of the nine final models.
MODEL_COLORS = {
    'ORIG RF': P['sky'], 'ORIG RF-W': P['teal'], 'ORIG GP-M': P['royal'],
    'SMOTE RF': P['pink'], 'SMOTE GP-M': P['red'],
    'UNDER RF': P['gold'], 'UNDER GP-M': P['tangerine'],
    'ORIG BRF': P['light_gray'], 'ORIG BRF-W': P['dark_gray'],
}

# Legend order of the nine final models: UNDER sits above ORIG BRF / BRF-W.
MODEL_ORDER = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M',
               'UNDER RF', 'UNDER GP-M', 'ORIG BRF', 'ORIG BRF-W']

# Fig 3 and S1: train-train, holdout-train, external-train.
SET_COLORS = [P['purple'], P['teal'], P['raspberry']]

# Fig 5: recall, specificity, balanced accuracy, ROC-AUC, precision.
METRIC_COLORS = [P['blue'], P['teal'], P['raspberry'], P['amber'], P['purple']]

# Fig 6: prediction outcome. FP is the consistent-false-positive colour of Fig 7.
OUTCOME_COLORS = {'TP': P['ink'], 'TN': P['lavender'], 'FP': P['amber'], 'FN': P['red']}
