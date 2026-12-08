"""Dataset provenance check for IJASEIT-22296.

Verifies (1) the SHA-256 checksum of the CSV file, (2) that the Stress_Level label is
reproduced by a two-variable rule on study and sleep hours, and (3) that the five daily-hour
variables sum to 24 h in every record.

Usage: python check_dataset.py data/student_lifestyle_dataset.csv
"""
import hashlib
import sys

import numpy as np
import pandas as pd

EXPECTED_SHA256 = "bcd254faeb556358d85b29f086e2ed7428aee368e80c89bc579db4f8015185d9"
HOURLY = ["Study_Hours_Per_Day", "Extracurricular_Hours_Per_Day", "Sleep_Hours_Per_Day",
          "Social_Hours_Per_Day", "Physical_Activity_Hours_Per_Day"]

path = sys.argv[1]
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(f"SHA-256: {sha}")
print("Checksum matches the file used in the paper." if sha == EXPECTED_SHA256 else
      "Checksum differs (line endings or a different Kaggle version); run the checks below.")

d = pd.read_csv(path)
print(f"Records: {len(d)}; class counts: {d['Stress_Level'].value_counts().to_dict()}")

study, sleep = d["Study_Hours_Per_Day"], d["Sleep_Hours_Per_Day"]
rule = np.where((study > 8) | (sleep < 6), "High", np.where(study < 6, "Low", "Moderate"))
print(f"Label reproduced by rule: {(rule == d['Stress_Level']).mean():.2%}")

total = d[HOURLY].sum(axis=1)
print(f"Records whose daily hours sum to 24 h: {np.isclose(total, 24).mean():.2%}")
print(f"corr(GPA, study hours) = {d['GPA'].corr(study):.3f}")
print(f"corr(physical activity, study) = {d['Physical_Activity_Hours_Per_Day'].corr(study):.3f}; "
      f"corr(physical activity, sleep) = {d['Physical_Activity_Hours_Per_Day'].corr(sleep):.3f}")
