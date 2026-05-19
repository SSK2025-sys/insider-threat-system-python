import pandas as pd

# =========================
# 1. LOAD DATA
# =========================
data = pd.read_csv("insider_threat_clean_dataset.csv")

# =========================
# 2. INITIAL REPORT
# =========================
report = {}

report["initial_shape"] = data.shape
report["initial_missing_values"] = data.isnull().sum().to_dict()
report["initial_duplicates"] = data.duplicated().sum()

print("\n=== INITIAL DATA REPORT ===")
print(report)


# =========================
# 3. CLEANING STEPS
# =========================

# 3.1 Remove duplicates
before_dup = len(data)
data = data.drop_duplicates()
after_dup = len(data)

report["duplicates_removed"] = before_dup - after_dup

# 3.2 Strip column names
data.columns = data.columns.str.strip()

# 3.3 Missing values before drop
missing_before = data.isnull().sum().sum()

# Drop missing values
data = data.dropna()

missing_after = data.isnull().sum().sum()

report["missing_values_before"] = int(missing_before)
report["missing_values_after"] = int(missing_after)

# 3.4 Reset index
data = data.reset_index(drop=True)

# 3.5 Clean string columns
string_cleaning_changes = {}

for col in data.select_dtypes(include=['object']).columns:
    before_unique = data[col].nunique()

    data[col] = data[col].astype(str).str.strip()

    after_unique = data[col].nunique()
    string_cleaning_changes[col] = {
        "before_unique_values": int(before_unique),
        "after_unique_values": int(after_unique)
    }

report["string_column_changes"] = string_cleaning_changes


# =========================
# 4. FINAL REPORT
# =========================
report["final_shape"] = data.shape

print("\n=== FINAL CLEANING REPORT ===")
for key, value in report.items():
    print(f"\n{key}:")
    print(value)


# =========================
# 5. EXPORT CLEAN DATA
# =========================
output_file = "insider_threat_clean_dataset_cleaned.csv"
data.to_csv(output_file, index=False)

print(f"\nCleaned dataset saved as: {output_file}")
