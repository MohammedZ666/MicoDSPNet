import pandas as pd

df = pd.read_csv("mcu_log_quantized.csv")
cols = ["inference", "stack_peak", "heap_dram_peak"]

print(df[cols].agg(["mean", "std", "max"]).round(3))

print("Sanity check if 'arena_used' changed throughout the run:", df['arena_used'].unique())

with open('time_quantized.log', 'r') as f:
    elapsed_time = str(f.read())
    elapsed_time = float(elapsed_time.replace("Time taken: ", ""))
print(f"Time taken: {elapsed_time:.3f} seconds or {elapsed_time/3600:.3f} hours")