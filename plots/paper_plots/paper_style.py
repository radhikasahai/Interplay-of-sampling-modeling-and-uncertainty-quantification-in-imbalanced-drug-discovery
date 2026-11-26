"""Colours and legend order shared by the paper figures (Fig 4, Fig 8, Fig S4, Fig S5).

Hue marks the sampling strategy: ORIG blues, SMOTE pinks/reds, UNDER yellow/orange, and the balanced random forests
(ORIG BRF / BRF-W) grays.
"""

# Fig 4: one colour per sampling strategy; the marker shape gives the model family (RF, GP, BRF).
FAMILY_COLORS = {'ORIG': '#1F6FE5', 'SMOTE': '#E6246E', 'UNDER': '#FF9500', 'ORIG BRF': '#6B6B6B'}

# Line and forest plots: a clearly different shade for each of the nine final models.
MODEL_COLORS = {
    'ORIG RF': '#4FC3F7', 'ORIG RF-W': '#009688', 'ORIG GP-M': '#1A32C4',
    'SMOTE RF': '#FF70C0', 'SMOTE GP-M': '#D50032',
    'UNDER RF': '#FFC400', 'UNDER GP-M': '#F4620A',
    'ORIG BRF': '#B4B4B4', 'ORIG BRF-W': '#3C3C3C',
}

# Legend order of the nine final models: UNDER sits above ORIG BRF / BRF-W.
MODEL_ORDER = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M',
               'UNDER RF', 'UNDER GP-M', 'ORIG BRF', 'ORIG BRF-W']
