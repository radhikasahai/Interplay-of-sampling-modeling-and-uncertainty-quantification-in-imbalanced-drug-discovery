"""Model colours and legend order shared by the paper figures (Fig 4, Fig 8, Fig S4, Fig S5)."""

# ORIG models in blues, SMOTE in reds, UNDER in oranges, balanced random forests (ORIG BRF / BRF-W) in grays.
# GP-RBF (Fig 4 only) takes the GP-M colour and is told apart by its marker.
MODEL_COLORS = {
    'ORIG RF': 'steelblue', 'ORIG RF-W': 'darkcyan', 'ORIG GP-M': '#1F3A6E', 'ORIG GP-RBF': '#1F3A6E',
    'SMOTE RF': '#F07C8C', 'SMOTE GP-M': '#A50F2D', 'SMOTE GP-RBF': '#A50F2D',
    'UNDER RF': '#FDB045', 'UNDER GP-M': '#D45F00', 'UNDER GP-RBF': '#D45F00',
    'ORIG BRF': '#BDBDBD', 'ORIG BRF-W': '#555555',
}

# Legend order of the nine final models: UNDER sits above ORIG BRF / BRF-W.
MODEL_ORDER = ['ORIG RF', 'ORIG RF-W', 'ORIG GP-M', 'SMOTE RF', 'SMOTE GP-M',
               'UNDER RF', 'UNDER GP-M', 'ORIG BRF', 'ORIG BRF-W']
