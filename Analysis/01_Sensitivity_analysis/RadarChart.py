import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

param_names = [
    'amn','amx','bmx','fmx','fs','td','alphaa',
    'alphab','alphac','alphaf','alphass','betaa',
    'betab','betaf','gammaa','gammab','gammaf','deltab',
    'deltaf','mu','alphag','betag'
]

catch_list = ['608007', '609002', '610001', '613002', '614030', '616001', '617058']

palette = px.colors.qualitative.Plotly
color_map = {c: palette[i % len(palette)] for i, c in enumerate(catch_list)}


def close_loop(values, labels):
    return list(values) + [values[0]], list(labels) + [labels[0]]


def ranked_params_by_mean(excel_path, sheet_prefix, metric_col):
    # matrix: rows=catchments, cols=params
    rows = []
    for catch in catch_list:
        df = pd.read_excel(excel_path, sheet_name=f"{sheet_prefix}{catch}")
        rows.append(pd.Series(df[metric_col].values, index=param_names, name=catch))
    M = pd.DataFrame(rows)
    mean_vals = M.mean(axis=0)
    ranked_params = mean_vals.sort_values(ascending=False).index.tolist()
    return ranked_params, mean_vals


def add_catch_traces(fig, excel_path, sheet_prefix, metric_col, theta_order):
    for catch in catch_list:
        df = pd.read_excel(excel_path, sheet_name=f"{sheet_prefix}{catch}")
        s = pd.Series(df[metric_col].values, index=param_names)

        ordered_vals = s.loc[theta_order].values
        r, theta = close_loop(ordered_vals, theta_order)

        fig.add_trace(
            go.Scatterpolar(
                r=r,
                theta=theta,
                fill='toself',
                name=catch,
                line=dict(color=color_map[catch]),
                marker=dict(color=color_map[catch]),
                opacity=0.8
            )
        )

    fig.update_layout(
        template="simple_white",
        polar=dict(
            bgcolor="white",
            radialaxis=dict(
                visible=True,
                showgrid=True,
                showticklabels=False,
                ticks='',
                showline=False,
                gridcolor="lightgray",
                gridwidth=1
            ),
            angularaxis=dict(
                direction="clockwise",  # clockwise labels
                rotation=90,            # optional: start at top
                showgrid=True,
                gridcolor="lightgray"
            )
        ),
        height=400,
        width=800,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=0.82
        ),
        margin=dict(l=50, r=150, t=80, b=50)
    )
    return fig


excel_path = "GSA_Southwest.xlsx"
sheet_prefix = "out_"

# --- ST: rank params by mean across catchments ---
theta_st, st_means = ranked_params_by_mean(excel_path, sheet_prefix, "ST")
fig_st = go.Figure()
fig_st = add_catch_traces(fig_st, excel_path, sheet_prefix, "ST", theta_st)
fig_st.update_layout(title=dict(text="Total-order sensitivity (ST)", x=0.5))
fig_st.show()

# --- S1: rank params by mean across catchments ---
theta_s1, s1_means = ranked_params_by_mean(excel_path, sheet_prefix, "S1")
fig_s1 = go.Figure()
fig_s1 = add_catch_traces(fig_s1, excel_path, sheet_prefix, "S1", theta_s1)
fig_s1.update_layout(title=dict(text="First-order sensitivity (S1)", x=0.5))
fig_s1.show()