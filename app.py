import statistics

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data.instances import instance_20, instance_50, instance_100
from utils.experiments import (SWEEPS, equal_time_generations, mean_history,
                               run_algo, run_many, summarize, sweep)

PRESETS = {"Instance 20": instance_20, "Instance 50": instance_50, "Instance 100": instance_100}

st.set_page_config(page_title="Knapsack: GA vs MA", layout="wide")
st.title("Knapsack Problem: Genetic Algorithm vs Memetic Algorithm")

st.sidebar.header("Problem type")
ptype_label = st.sidebar.radio("Variant", ["0-1 Knapsack", "Unbounded Knapsack"])
ptype = "01" if ptype_label == "0-1 Knapsack" else "unbounded"

st.sidebar.header("Parameters")
pop_size = st.sidebar.slider("Population size", 10, 200, 50, 5)
generations = st.sidebar.slider("Generations", 10, 500, 100, 10)
mutation_rate = st.sidebar.slider("Mutation rate", 0.0, 0.5, 0.1, 0.01)
elite_size = st.sidebar.slider("Elite size", 0, 5, 1)
seed = st.sidebar.number_input("Seed", 0, 10_000, 42)
st.sidebar.subheader("Memetic (local search)")
ls_rate = st.sidebar.slider("LS rate (prob. per individual)", 0.0, 1.0, 1.0, 0.05)
ls_iterations = st.sidebar.slider("LS iterations (Unbounded only)", 1, 200, 20)

P = dict(pop_size=pop_size, generations=generations, mutation_rate=mutation_rate,
         elite_size=elite_size, ls_rate=ls_rate, ls_iterations=ls_iterations)


def show_result(res, items, capacity):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total value", res["value"])
    c2.metric("Total weight", f'{res["weight"]} / {capacity}')
    c3.metric("Feasible", "Yes" if res["feasible"] else "No")
    c4.metric("Time (s)", f'{res["time"]:.3f}')
    chosen = [{"Item": i + 1, "Copies": g, "Weight": items[i]["weight"], "Value": items[i]["value"]}
              for i, g in enumerate(res["solution"]) if g > 0]
    st.dataframe(pd.DataFrame(chosen), use_container_width=True, hide_index=True)


def plot_history(histories):
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, h in histories.items():
        ax.plot(h, label=label)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness")
    ax.set_title("Convergence")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def plot_mean_history(named_runs):
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, runs in named_runs.items():
        m, s = mean_history(runs)
        x = list(range(len(m)))
        ax.plot(x, m, label=label)
        ax.fill_between(x, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)], alpha=0.2)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness (mean ± std)")
    ax.set_title("Average convergence over seeds")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def plot_box(named_runs):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([[r["value"] for r in runs] for runs in named_runs.values()])
    ax.set_xticklabels(list(named_runs.keys()))
    ax.set_ylabel("Final value")
    ax.set_title("Distribution of final values")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


def csv_button(df, name, key):
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name=name, mime="text/csv", key=key)


tab_input, tab_ga, tab_ma, tab_cmp, tab_exp, tab_rep = st.tabs(
    ["Input", "Genetic Algorithm", "Memetic Algorithm", "Comparison", "Experiments", "Report"])

items, capacity, valid = [], 0, False

with tab_input:
    source = st.selectbox("Data source", ["Manual input"] + list(PRESETS))
    if source == "Manual input":
        if "manual_df" not in st.session_state:
            st.session_state.manual_df = pd.DataFrame(instance_20["items"][:8])
        capacity = st.number_input("Capacity", min_value=1, value=200, step=10)
        st.caption("Edit the table, or add/remove rows. Weights must be positive integers.")
        df = st.data_editor(st.session_state.manual_df, num_rows="dynamic",
                            use_container_width=True, key="editor")
        df = df.dropna()
        try:
            items = [{"weight": int(r["weight"]), "value": int(r["value"])} for _, r in df.iterrows()]
            valid = len(items) > 0 and all(it["weight"] > 0 and it["value"] >= 0 for it in items)
        except (ValueError, KeyError):
            valid = False
        if not valid:
            st.error("Enter at least one item with positive weight and non-negative value.")
    else:
        preset = PRESETS[source]
        items, capacity, valid = preset["items"], preset["capacity"], True
        st.write(f"**Capacity:** {capacity}  |  **Items:** {len(items)}")
        st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)
    if valid:
        st.success(f"Ready: {len(items)} items, capacity {int(capacity)}. Variant: {ptype_label}.")
        capacity = int(capacity)


def single_tab(tab, method):
    with tab:
        if not valid:
            st.warning("Fix the input first (Input tab).")
            return
        if st.button(f"Run {method}", key=f"run_{method}"):
            res = run_algo(method, ptype, items, capacity, seed, P)
            show_result(res, items, capacity)
            plot_history({method: res["history"]})


single_tab(tab_ga, "GA")
single_tab(tab_ma, "MA")

with tab_cmp:
    if not valid:
        st.warning("Fix the input first (Input tab).")
    elif st.button("Run GA and MA on the same data", key="run_cmp"):
        ga_res = run_algo("GA", ptype, items, capacity, seed, P)
        ma_res = run_algo("MA", ptype, items, capacity, seed, P)
        rows = [{"Method": name, "Value": r["value"], "Weight": r["weight"],
                 "Feasible": r["feasible"], "Time (s)": round(r["time"], 4)}
                for name, r in (("GA", ga_res), ("MA", ma_res))]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        plot_history({"GA": ga_res["history"], "MA": ma_res["history"]})

with tab_exp:
    if not valid:
        st.warning("Fix the input first (Input tab).")
    else:
        st.caption("All experiments use the data in the Input tab, the variant and the sidebar parameters.")

        st.subheader("Experiment 1: GA vs MA over many seeds")
        st.write("Runs both algorithms with many random seeds, so the result is not a lucky single run. "
                 "Shows average convergence, spread of final values, and how fast each reaches 99% of its final value.")
        n1 = st.number_input("Number of seeds", 2, 50, 10, key="n1")
        if st.button("Run experiment 1", key="exp1"):
            with st.spinner("Running..."):
                seeds = range(int(n1))
                ga_runs = run_many("GA", ptype, items, capacity, seeds, P)
                ma_runs = run_many("MA", ptype, items, capacity, seeds, P)
            table = pd.DataFrame([{"Method": "GA", **summarize(ga_runs)},
                                  {"Method": "MA", **summarize(ma_runs)}])
            st.dataframe(table, use_container_width=True, hide_index=True)
            csv_button(table, "experiment1.csv", "csv1")
            c1, c2 = st.columns(2)
            with c1:
                plot_mean_history({"GA": ga_runs, "MA": ma_runs})
            with c2:
                plot_box({"GA": ga_runs, "MA": ma_runs})

        st.subheader("Experiment 2: fair comparison with equal running time")
        st.write("The MA is slower because of the local search. Here the GA is given more generations "
                 "so that it runs for about the same time as the MA, to check whether the MA is better "
                 "only because it used more time.")
        n2 = st.number_input("Number of seeds", 2, 30, 5, key="n2")
        if st.button("Run experiment 2", key="exp2"):
            with st.spinner("Running..."):
                seeds = range(int(n2))
                ga_runs = run_many("GA", ptype, items, capacity, seeds, P)
                ma_runs = run_many("MA", ptype, items, capacity, seeds, P)
                ga_t = statistics.mean(r["time"] for r in ga_runs)
                ma_t = statistics.mean(r["time"] for r in ma_runs)
                gens_eq = equal_time_generations(ga_t, ma_t, generations)
                ga_eq = run_many("GA", ptype, items, capacity, seeds, {**P, "generations": gens_eq})
            labels = {f"GA ({generations} gens)": ga_runs,
                      f"MA ({generations} gens)": ma_runs,
                      f"GA ({gens_eq} gens, equal time)": ga_eq}
            table = pd.DataFrame([{"Method": k, **summarize(v)} for k, v in labels.items()])
            st.dataframe(table, use_container_width=True, hide_index=True)
            csv_button(table, "experiment2.csv", "csv2")
            plot_box(labels)

        st.subheader("Experiment 3: effect of the parameters")
        st.write("Changes one parameter at a time (others stay as in the sidebar) and measures the final value and time. "
                 "Useful to justify the chosen hyper-parameters in the report.")
        options = [k for k in SWEEPS if ptype == "unbounded" or "Unbounded" not in k]
        param_name = st.selectbox("Parameter", options, key="param")
        n3 = st.number_input("Number of seeds", 1, 20, 3, key="n3")
        if st.button("Run experiment 3", key="exp3"):
            with st.spinner("Running (can take a while)..."):
                rows = sweep(param_name, ptype, items, capacity, range(int(n3)), P)
            table = pd.DataFrame(rows)
            st.dataframe(table, use_container_width=True, hide_index=True)
            csv_button(table, "experiment3.csv", "csv3")
            c1, c2 = st.columns(2)
            for col, ycol, title in ((c1, "Mean value", "Final value"), (c2, "Mean time (s)", "Time (s)")):
                with col:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    for method in table["Method"].unique():
                        sub = table[table["Method"] == method]
                        ax.plot(sub["Value"], sub[ycol], marker="o", label=method)
                    ax.set_xlabel(param_name)
                    ax.set_ylabel(title)
                    ax.grid(alpha=0.3)
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)

with tab_rep:
    st.write("Runs GA and MA on the 3 built-in instances with several seeds "
             "(uses the current sidebar parameters and variant).")
    n_runs = st.number_input("Number of seeds", 1, 30, 5, key="n_rep")
    if st.button("Generate report table", key="run_rep"):
        rows = []
        bar = st.progress(0.0)
        total = len(PRESETS) * 2 * int(n_runs)
        done = 0
        for iname, inst in PRESETS.items():
            for method in ("GA", "MA"):
                vals, times = [], []
                for s in range(int(n_runs)):
                    r = run_algo(method, ptype, inst["items"], inst["capacity"], s, P)
                    vals.append(r["value"])
                    times.append(r["time"])
                    done += 1
                    bar.progress(done / total)
                rows.append({
                    "Instance": iname, "Method": method, "Best": max(vals),
                    "Mean": round(statistics.mean(vals), 2),
                    "Std": round(statistics.pstdev(vals), 2),
                    "Mean time (s)": round(statistics.mean(times), 4),
                })
        table = pd.DataFrame(rows)
        st.dataframe(table, use_container_width=True, hide_index=True)
        csv_button(table, f"knapsack_report_{ptype}.csv", "csv_rep")