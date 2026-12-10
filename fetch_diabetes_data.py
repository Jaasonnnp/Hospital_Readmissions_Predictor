"""
Fetch and load diabetes dataset from UCI ML Repository
Source: https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999-2008
Dataset ID: 296
"""

from ucimlrepo import fetch_ucirepo

# Fetch dataset 
diabetes_130_us_hospitals_for_years_1999_2008 = fetch_ucirepo(id=296)

# Data (as pandas dataframes)
X = diabetes_130_us_hospitals_for_years_1999_2008.data.features
y = diabetes_130_us_hospitals_for_years_1999_2008.data.targets

# Metadata information
print(diabetes_130_us_hospitals_for_years_1999_2008.metadata)

# Variable information
print(diabetes_130_us_hospitals_for_years_1999_2008.variables)
