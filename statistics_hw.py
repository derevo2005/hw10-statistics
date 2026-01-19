import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(42)

dates = pd.date_range(start="2024-01-01", periods=30)
users = np.random.randint(100, 500, size=30)
sessions = users * np.random.uniform(1.2, 2.0, size=30)
revenue = sessions * np.random.uniform(2, 5, size=30)

df1 = pd.DataFrame({
    "date": dates,
    "users": users,
    "sessions": sessions,
    "revenue": revenue
})

corr_matrix = df1[["users", "sessions", "revenue"]].corr()
print("Кореляційна матриця:")
print(corr_matrix)

plt.figure()
plt.scatter(df1["users"], df1["sessions"])
plt.xlabel("Users")
plt.ylabel("Sessions")
plt.title("Users vs Sessions")
plt.show()

plt.figure()
plt.scatter(df1["users"], df1["revenue"])
plt.xlabel("Users")
plt.ylabel("Revenue")
plt.title("Users vs Revenue")
plt.show()

plt.figure()
plt.scatter(df1["sessions"], df1["revenue"])
plt.xlabel("Sessions")
plt.ylabel("Revenue")
plt.title("Sessions vs Revenue")
plt.show()

plt.figure()
plt.plot(df1["date"], df1["revenue"])
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.title("Revenue over Time")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


n = 100

group_A = np.random.binomial(1, 0.10, n)
group_B = np.random.binomial(1, 0.14, n)

df2 = pd.DataFrame({
    "group": ["A"] * n + ["B"] * n,
    "converted": np.concatenate([group_A, group_B])
})

conv_A = df2[df2["group"] == "A"]["converted"].mean()
conv_B = df2[df2["group"] == "B"]["converted"].mean()

abs_diff = conv_B - conv_A
rel_diff = abs_diff / conv_A

print("\nКонверсія A:", conv_A)
print("Конверсія B:", conv_B)
print("Абсолютна різниця:", abs_diff)
print("Відносна зміна:", rel_diff)

def ci(p, n):
    se = np.sqrt(p * (1 - p) / n)
    return 1.96 * se

ci_A = ci(conv_A, n)
ci_B = ci(conv_B, n)

plt.figure()
plt.bar(["A", "B"], [conv_A, conv_B], yerr=[ci_A, ci_B], capsize=10)
plt.ylabel("Conversion rate")
plt.title("A/B Conversion with 95% CI")
plt.show()


population = np.random.exponential(scale=2, size=50000)

def sample_means(pop, n, k=1000):
    return [np.mean(np.random.choice(pop, n)) for _ in range(k)]

means_10 = sample_means(population, 10)
means_50 = sample_means(population, 50)

plt.figure()
plt.hist(means_10, bins=30)
plt.title("Sampling Means (n=10)")
plt.show()

plt.figure()
plt.hist(means_50, bins=30)
plt.title("Sampling Means (n=50)")
plt.show()

print("\nCLT results:")
print("n=10 mean:", np.mean(means_10), "std:", np.std(means_10))
print("n=50 mean:", np.mean(means_50), "std:", np.std(means_50))


dates_90 = pd.date_range(start="2024-01-01", periods=90)
sales = np.random.randint(50, 200, size=90)

df4 = pd.DataFrame({
    "date": dates_90,
    "sales": sales
})

df4["rolling_mean"] = df4["sales"].rolling(window=7).mean()
df4["rolling_std"] = df4["sales"].rolling(window=7).std()

print("\nПерші рядки таблиці:")
print(df4.head(10))

plt.figure()
plt.plot(df4["date"], df4["sales"], label="Sales")
plt.plot(df4["date"], df4["rolling_mean"], label="Rolling Mean")
plt.legend()
plt.title("Sales and Rolling Mean")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure()
plt.plot(df4["date"], df4["rolling_std"])
plt.title("Rolling Standard Deviation")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
