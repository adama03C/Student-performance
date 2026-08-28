import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. Load dataset
# =========================
df = pd.read_csv("student_performance_dataset.csv")

# =========================
# 2. Exploration
# =========================
print("Preview:\n", df.head())
print("Columns:\n", df.columns)
print("Info:\n", df.info())
print("Description:\n", df.describe())

# =========================
# 3. Data cleaning
# =========================
print("Missing values per column:\n", df.isnull().sum())
df = df.drop_duplicates()
df = df.fillna("unknown")
df["sleep_hours"] = df["sleep_hours"].fillna(df["sleep_hours"].mean())

# =========================
# 4. Basic Analysis
# =========================

# --- Gender distribution
gender_percentage = df["gender"].value_counts(normalize=True) * 100
print("Gender percentage:\n", gender_percentage)

# --- Sleep analysis
df_sleepless = df["sleep_hours"] < 7
print("Number of sleepless students:", df_sleepless.sum())
print("Percentage of sleepless students:", (df_sleepless.sum() / len(df)) * 100)

# --- Study time categories
students_average = df[(df["study_time_hours"] >= 1.5) & (df["study_time_hours"] < 5)]
students_excellent = df[df["study_time_hours"] >= 5]
students_lazy = df[df["study_time_hours"] < 1.5]

print("Average score (lazy):", students_lazy["final_exam_score"].mean())
print("Average score (average):", students_average["final_exam_score"].mean())
print("Average score (excellent):", students_excellent["final_exam_score"].mean())

# --- Internet access
use_internet = df[df["internet_access"] == "Yes"]
dont_use_internet = df[df["internet_access"] == "No"]

print("Average score (internet users):", use_internet["final_exam_score"].mean())
print("Average score (non-internet users):", dont_use_internet["final_exam_score"].mean())

# --- Part-time job analysis
students_with_job = df[df["part_time_job"] == "Yes"]
students_without_job = df[df["part_time_job"] == "No"]

print("Average score (with job):", students_with_job["final_exam_score"].mean())
print("Average score (without job):", students_without_job["final_exam_score"].mean())

# --- Extracurricular activities analysis
students_with_activities = df[df["extracurricular_activities"] == "Yes"]
students_without_activities = df[df["extracurricular_activities"] == "No"]

print("Average score (with activities):", students_with_activities["final_exam_score"].mean())
print("Average score (without activities):", students_without_activities["final_exam_score"].mean())

# --- Attendance
print("Average attendance:", df["attendance_percent"].mean())
print("Attendance by final grade:\n", df.groupby("final_grade")["attendance_percent"].mean())

# =========================
# 5. Extended Analysis
# =========================

# --- Correlation matrix
print("Correlation matrix:\n", df.corr(numeric_only=True))

# --- Cross analysis (job + activities)
cross_analysis = df.groupby(["part_time_job", "extracurricular_activities"])["final_exam_score"].mean()
print("Cross analysis (job + activities):\n", cross_analysis)

# --- Passing rate
passing_rate = (df["final_exam_score"] >= 50).mean() * 100
print(f"Passing rate: {passing_rate:.2f}%")

# --- Top/Bottom performers
print("Top 5 students:\n", df.nlargest(5, "final_exam_score"))
print("Bottom 5 students:\n", df.nsmallest(5, "final_exam_score"))

# --- Average score by gender
print("Average score by gender:\n", df.groupby("gender")["final_exam_score"].mean())

# --- Average attendance by gender
print("Average attendance by gender:\n", df.groupby("gender")["attendance_percent"].mean())

# =========================
# 6. Visualization
# =========================

# --- Distribution of exam scores
df["final_exam_score"].hist(bins=10)
plt.title("Distribution of Final Exam Scores")
plt.xlabel("Score")
plt.ylabel("Number of Students")
plt.show()

# --- Average score by study time category
summary = pd.DataFrame({
    "Average Exam Score": [
        students_lazy["final_exam_score"].mean(),
        students_average["final_exam_score"].mean(),
        students_excellent["final_exam_score"].mean()
    ]
}, index=["Lazy", "Average", "Excellent"])

print("Summary table:\n", summary)
summary.plot(kind="bar", legend=False, title="Average Exam Score by Study Time Category")
plt.ylabel("Average Exam Score")
plt.show()
