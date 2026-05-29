# import json
# import pandas as pd
# from tabulate import tabulate

# file_paths = "/home/ubuntu/debt-collections-v1/log_metrics"
# # 🔹 Load JSON files
# def load_metrics(file_paths):
#     all_metrics = []
#     for path in file_paths:
#         with open(path, "r") as f:
#             data = json.load(f)
#             all_metrics.extend(data)
#     return all_metrics


# # 🔹 Build turns (same logic you used)
# def build_turn_metrics(metrics):
#     turns = []
#     current = {}

#     for m in metrics:
#         t = m["type"]
#         proc = m.get("processor", "")

#         if t == "ASRLatency":
#             if current:
#                 turns.append(current)
#                 current = {}
#             current["asr"] = m["value"]

#         elif t == "ProcessingMetricsData" and "LLM" in proc:
#             current["llm"] = m["value"]

#         elif t == "TTFBMetricsData" and "LLM" in proc:
#             current["llm_ttfb"] = m["value"]

#         elif t == "ProcessingMetricsData" and "TTS" in proc:
#             current["tts"] = m["value"]

#         elif t == "TTFBMetricsData" and "TTS" in proc:
#             current["tts_ttfb"] = m["value"]

#         elif t == "LLMUsageMetricsData":
#             val = m["value"]
#             current["prompt_tokens"] = val.get("prompt_tokens", 0)
#             current["completion_tokens"] = val.get("completion_tokens", 0)
#             current["total_tokens"] = val.get("total_tokens", 0)

#         elif t == "TTSUsageMetricsData":
#             current["tts_characters"] = m["value"]

#     if current:
#         turns.append(current)

#     return turns


# # 🔹 Enrich metrics
# def enrich_turns(turns):
#     for i, t in enumerate(turns):
#         t["turn_id"] = i + 1

#         t["e2e"] = (
#             t.get("asr", 0)
#             + t.get("llm", 0)
#             + t.get("tts", 0)
#         )

#         t["total_ttfb"] = (
#             t.get("llm_ttfb", 0)
#             + t.get("tts_ttfb", 0)
#         )

#         prompt = t.get("prompt_tokens", 0)
#         completion = t.get("completion_tokens", 0)

#         t["token_efficiency"] = (
#             completion / prompt if prompt else 0
#         )

#         t["estimated_cost"] = t.get("total_tokens", 0) * 0.000002

#     return turns


# # 🔹 Convert to DataFrame
# def build_dataframe(turns):
#     df = pd.DataFrame(turns)

#     # Optional: reorder columns
#     cols = [
#         "turn_id",
#         "asr",
#         "llm",
#         "tts",
#         "e2e",
#         "llm_ttfb",
#         "tts_ttfb",
#         "total_ttfb",
#         "prompt_tokens",
#         "completion_tokens",
#         "total_tokens",
#         "tts_characters",
#         "token_efficiency",
#         # "estimated_cost",
#     ]

#     df = df[[c for c in cols if c in df.columns]]

#     return df


# # 🔹 MAIN
# if __name__ == "__main__":
#     files = [
#         "metrics.json"
#         # "metrics2.json"
#     ]

#     raw_metrics = load_metrics(files)

#     turns = build_turn_metrics(raw_metrics)
#     turns = enrich_turns(turns)

#     df = build_dataframe(turns)
#     latency_cols = [
#         "asr",
#         "llm",
#         "tts",
#         "e2e",
#         "llm_ttfb",
#         "tts_ttfb",
#         "total_ttfb",
#     ]

#     for col in latency_cols:
#         if col in df.columns:
#             df[col] = (df[col] * 1000).round(2)


#     # 🔥 Print table
#     print("\n=== METRICS TABLE ===\n")
#     print(tabulate(df, headers="keys", tablefmt="pretty"))

#     # 💾 Save CSV
#     df.to_csv("metrics_table.csv", index=False)

#     print("\n✅ Saved to metrics_table.csv")