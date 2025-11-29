import pandas as pd
import numpy as np

data = pd.DataFrame(
    np.arange(12).reshape(3,4),
    index=['A', 'B', 'C'],
    columns=['one', 'two', 'three', 'four']
)
print(data)

# .iloc (zero-based integer)
print("\n.iloc row index(row 0)")
print(data.iloc[0])

print("\n.iloc column index (column 1):")
print(data.iloc[:, 1])  # Second column (position 1), all rows

print("\n.iloc both row and column (row 1, column 2):")
print(data.iloc[1, 2])

print("\n.iloc slicing rows (rows 0:2):")
print(data.iloc[0:2])

print("\n.iloc slicing columns (columns 1:3):")
print(data.iloc[0, 1:3])

print("\n.iloc slicing both (rows 0:2, columns 1:3):")
print(data.iloc[0:2, 1:3])

# .loc examples (uses labels, inclusive slicing)
print("\n.loc with label (row 'B'):")
print(data.loc['B'])

print("\n.loc with column label (column 'two'):")
print(data.loc[:, 'two'])

print("\n.loc both (row 'A', column 'three'):")
print(data.loc['A', 'three'])

print("\n.loc slicing rows ('A':'C'):")
print(data.loc['A':'C'])