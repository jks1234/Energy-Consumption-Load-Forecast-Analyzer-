import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv(r"C:\Users\jayen\Downloads\archive (1)\powerconsumption.csv")
df["Datetime"] = pd.to_datetime(df["Datetime"])
df.set_index("Datetime", inplace=True)
df["Total_Load"] = (
    df["PowerConsumption_Zone1"] +
    df["PowerConsumption_Zone2"] +
    df["PowerConsumption_Zone3"]
)
hourly_data = df.resample("h").mean()
hourly_data["Hour"] = hourly_data.index.hour

peak_load = hourly_data[
    (hourly_data["Hour"] >= 18) & (hourly_data["Hour"] <= 22)
]["Total_Load"].mean()

offpeak_load = hourly_data[
    (hourly_data["Hour"] < 18) | (hourly_data["Hour"] > 22)
]["Total_Load"].mean()

plt.bar(["Peak Load", "Off-Peak Load"], [peak_load, offpeak_load])
plt.title("Peak vs Off-Peak Load Analysis")
plt.ylabel("Average Load (kW)")
plt.show()
hourly_data["Rolling_Avg"] = hourly_data["Total_Load"].rolling(24).mean()

plt.plot(hourly_data.index, hourly_data["Total_Load"], alpha=0.4, label="Hourly Load")
plt.plot(hourly_data.index, hourly_data["Rolling_Avg"], linewidth=2, label="24-Hr Rolling Avg")
plt.title("Rolling Average Load Trend")
plt.ylabel("Load (kW)")
plt.legend()
plt.show()
hourly_data["Day_Type"] = np.where(
    hourly_data.index.dayofweek < 5, "Weekday", "Weekend"
)

weekday_avg = hourly_data[hourly_data["Day_Type"] == "Weekday"]["Total_Load"].mean()
weekend_avg = hourly_data[hourly_data["Day_Type"] == "Weekend"]["Total_Load"].mean()

plt.bar(["Weekday", "Weekend"], [weekday_avg, weekend_avg])
plt.title("Weekday vs Weekend Energy Consumption")
plt.ylabel("Average Load (kW)")
plt.show()
mean_load = hourly_data["Total_Load"].mean()
std_load = hourly_data["Total_Load"].std()

threshold = mean_load + 2 * std_load

hourly_data["Anomaly"] = hourly_data["Total_Load"] > threshold

plt.plot(hourly_data.index, hourly_data["Total_Load"], label="Load")
plt.scatter(
    hourly_data[hourly_data["Anomaly"]].index,
    hourly_data[hourly_data["Anomaly"]]["Total_Load"],
    label="Anomaly"
)
plt.axhline(threshold, linestyle="--", label="Threshold")
plt.title("Anomaly Detection in Energy Consumption")
plt.legend()
plt.show()
heatmap_data = hourly_data.pivot_table(
    values="Total_Load",
    index=hourly_data.index.day,
    columns=hourly_data.index.hour,
    aggfunc="mean"
)

plt.imshow(heatmap_data, aspect="auto")
plt.colorbar(label="Load (kW)")
plt.xlabel("Hour of Day")
plt.ylabel("Day of Month")
plt.title("Hourly Energy Consumption Heatmap")
plt.show()
max_load = hourly_data["Total_Load"].max()
avg_load = hourly_data["Total_Load"].mean()

efficiency_score = (avg_load / max_load) * 100
print("Energy Efficiency Score:", round(efficiency_score, 2), "%")