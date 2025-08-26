import os, joblib, pandas as pd, numpy as np, streamlit as st
from utils.feature_engineering import prepare_training, prepare_inference_from_two_rows
from utils.evaluation import compute_classification_metrics, pretty_metrics_table
from utils.elo import load_ratings, apply_fight
from utils.evolution import timeseries_for_fighter, moving_average
from utils.betting_sim import backtest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import plotly.express as px

st.set_page_config(page_title="UFC Predictor Pro", layout="wide", initial_sidebar_state="expanded")

MODEL_PATH = "models/best_model.joblib"
MASTER_DATA = "data/master_fights.csv"
SAMPLE_DATA = "data/sample_fights.csv"

def load_master():
    if os.path.exists(MASTER_DATA):
        return pd.read_csv(MASTER_DATA)
    if os.path.exists(SAMPLE_DATA):
        return pd.read_csv(SAMPLE_DATA)
    return pd.DataFrame()

def ensure_sample():
    # If sample missing, copy bundled sample
    if not os.path.exists(SAMPLE_DATA):
        return

# Sidebar
st.sidebar.title("UFC Predictor Pro")
st.sidebar.markdown("Options & quick actions")
if st.sidebar.button("Run auto-update (discover incoming CSVs)"):
    import utils.auto_update as au
    au.append_to_master()

st.title("🥊 UFC Predictor — Pro")

tabs = st.tabs(["Train / Manage", "Predict (single)", "Bulk Card Predictions", "Explain / SHAP", "ELO & Ratings", "Evolution / Trends", "Betting Simulator", "Settings"])

# --- Train / Manage
with tabs[0]:
    st.header("Train / Manage Models and Data")
    st.write("Upload fight-level CSV (one row per fighter per fight). The dataset should include fight_date if available.")
    up = st.file_uploader("Upload fight-level CSV", type=["csv"])
    if up is not None:
        df_up = pd.read_csv(up)
        st.write("Preview uploaded data:")
        st.dataframe(df_up.head(10))
        if st.button("Append to master dataset"):
            md = load_master()
            md = pd.concat([md, df_up], ignore_index=True)
            md.to_csv(MASTER_DATA, index=False)
            st.success("Appended to master dataset. You can now train the model.")

    st.write("Or train on the current master dataset:")
    if st.button("Train/Update Model on Master"):
        df = load_master()
        if df.empty:
            st.error("No master data found. Upload fights first.")
        else:
            pairs = prepare_training(df)
            X = pairs[[c for c in pairs.columns if c.startswith("diff_") or c.startswith("same_")]]
            y = pairs["label"].values
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            models = {
                "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced"),
                "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=42),
                "GradientBoosting": GradientBoostingClassifier(random_state=42),
            }
            best_name, best_model, best_auc = None, None, -1
            results = {}
            for name, m in models.items():
                m.fit(X_tr, y_tr)
                proba = m.predict_proba(X_te)[:,1]
                metrics, cm = compute_classification_metrics(y_te, proba)
                results[name] = metrics
                auc = metrics.get("roc_auc", -1)
                if auc > best_auc:
                    best_auc, best_model, best_name = auc, m, name
            os.makedirs("models", exist_ok=True)
            joblib.dump(best_model, MODEL_PATH)
            st.success(f"Training complete. Best model: {best_name}")
            st.dataframe(pd.DataFrame(results).T)

    st.markdown("**Weight-class specific models**")
    if st.button("Train per-weight-class models"):
        df = load_master()
        if df.empty:
            st.error("No master data found")
        else:
            weight_classes = df["weight_class"].dropna().unique().tolist()
            trained = []
            for wc in weight_classes:
                sub = df[df["weight_class"]==wc]
                try:
                    pairs = prepare_training(sub)
                    X = pairs[[c for c in pairs.columns if c.startswith("diff_") or c.startswith("same_")]]
                    y = pairs["label"].values
                    if len(y) < 20:
                        continue
                    m = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
                    m.fit(X, y)
                    joblib.dump(m, f"models/model_{wc}.joblib")
                    trained.append(wc)
                except Exception as e:
                    continue
            st.write("Trained weight classes:", trained)

# --- Predict single
with tabs[1]:
    st.header("Single Fight Prediction")
    st.write("Enter two fighters manually or select from master dataset")
    md = load_master()
    fighter_list = sorted(md["fighter"].unique().tolist()) if not md.empty else []
    choice = st.selectbox("Pick prediction mode", ["Manual entry","Pick fighters from dataset"])
    if choice=="Pick fighters from dataset" and fighter_list:
        fa = st.selectbox("Fighter A", [""]+fighter_list)
        fb = st.selectbox("Fighter B", [""]+fighter_list)
        if fa and fb and st.button("Predict selected fighters"):
            row_a = md[md["fighter"]==fa].sort_values("fight_date").iloc[-1].to_dict() if "fight_date" in md.columns else md[md["fighter"]==fa].iloc[-1].to_dict()
            row_b = md[md["fighter"]==fb].sort_values("fight_date").iloc[-1].to_dict() if "fight_date" in md.columns else md[md["fighter"]==fb].iloc[-1].to_dict()
            X = prepare_inference_from_two_rows(row_a, row_b)
            features = [c for c in X.columns if c.startswith("diff_") or c.startswith("same_")]
            model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
            if model is None:
                st.error("No model found. Train first.")
            else:
                proba = float(model.predict_proba(X[features])[:,1][0])
                winner = fa if proba>=0.5 else fb
                st.write(f"Predicted winner: **{winner}** — Confidence: {max(proba,1-proba):.1%}")
    else:
        st.write("Manual entry form below:")
        with st.form("manual_form"):
            name_a = st.text_input("Fighter A name")
            name_b = st.text_input("Fighter B name")
            slpm_a = st.number_input("A SLpM", value=3.0, step=0.1)
            slpm_b = st.number_input("B SLpM", value=3.0, step=0.1)
            ss_acc_a = st.number_input("A Sig Str Acc %", value=45.0, step=0.1)
            ss_acc_b = st.number_input("B Sig Str Acc %", value=45.0, step=0.1)
            td_acc_a = st.number_input("A TD Acc %", value=30.0, step=0.1)
            td_acc_b = st.number_input("B TD Acc %", value=30.0, step=0.1)
            submit = st.form_submit_button("Predict (manual)")
        if submit:
            row_a = {"fighter": name_a, "slpm": slpm_a, "ss_acc": ss_acc_a, "td_acc": td_acc_a, "ss_def":50, "td_avg":0.5, "td_def":50, "sub_att":0, "sub_success_rate":0}
            row_b = {"fighter": name_b, "slpm": slpm_b, "ss_acc": ss_acc_b, "td_acc": td_acc_b, "ss_def":50, "td_avg":0.5, "td_def":50, "sub_att":0, "sub_success_rate":0}
            model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
            if model is None:
                st.error("Train a model first.")
            else:
                X = prepare_inference_from_two_rows(row_a, row_b)
                features = [c for c in X.columns if c.startswith("diff_") or c.startswith("same_")]
                proba = float(model.predict_proba(X[features])[:,1][0])
                winner = name_a if proba>=0.5 else name_b
                st.success(f"Predicted winner: **{winner}** — Confidence: {max(proba,1-proba):.1%}")

# --- Bulk Card Predictions
with tabs[2]:
    st.header("Bulk Card Predictions")
    st.write("Upload a CSV with columns: fight_id,fighter_A,fighter_B (and optional: fight_date,weight_class)")
    card = st.file_uploader("Upload card CSV", type=["csv"], key="card_upload")
    if card is not None:
        card_df = pd.read_csv(card)
        st.write("Preview:")
        st.dataframe(card_df.head())
        if st.button("Run predictions for card"):
            md = load_master()
            results = []
            model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
            if model is None:
                st.error("Train a model first.")
            else:
                for _, r in card_df.iterrows():
                    fA = r["fighter_A"]
                    fB = r["fighter_B"]
                    row_a = md[md["fighter"]==fA].sort_values("fight_date").iloc[-1].to_dict() if fA in md["fighter"].values else {}
                    row_b = md[md["fighter"]==fB].sort_values("fight_date").iloc[-1].to_dict() if fB in md["fighter"].values else {}
                    X = prepare_inference_from_two_rows(row_a, row_b)
                    features = [c for c in X.columns if c.startswith("diff_") or c.startswith("same_")]
                    proba = float(model.predict_proba(X[features])[:,1][0])
                    results.append({"fight_id": r.get("fight_id", ""), "fighter_A": fA, "fighter_B": fB, "model_prob_A": proba})
                out = pd.DataFrame(results)
                st.write("Predictions:")
                st.dataframe(out)
                csv = out.to_csv(index=False).encode("utf-8")
                st.download_button("Download predictions CSV", data=csv, file_name="card_predictions.csv", mime="text/csv")

# --- Explain / SHAP
with tabs[3]:
    st.header("Explainability (SHAP)")
    st.write("If shap is installed and model supports it (tree-based), you can compute SHAP values for a matchup.")
    md = load_master()
    fa = st.text_input("Fighter A for SHAP")
    fb = st.text_input("Fighter B for SHAP")
    if st.button("Compute SHAP for matchup"):
        try:
            model = joblib.load(MODEL_PATH)
            row_a = md[md["fighter"]==fa].sort_values("fight_date").iloc[-1].to_dict() if fa in md["fighter"].values else {}
            row_b = md[md["fighter"]==fb].sort_values("fight_date").iloc[-1].to_dict() if fb in md["fighter"].values else {}
            X = prepare_inference_from_two_rows(row_a, row_b)
            features = [c for c in X.columns if c.startswith("diff_") or c.startswith("same_")]
            import shap
            explainer = shap.Explainer(model, X[features])
            shap_values = explainer(X[features])
            st.write("SHAP values (summary):")
            st.dataframe(pd.DataFrame(shap_values.values, columns=features).T.head(20))
            st.pyplot(shap.plots.bar(shap_values, max_display=12, show=False))
        except Exception as e:
            st.error("SHAP explain failed: " + str(e))

# --- ELO & Ratings
with tabs[4]:
    st.header("ELO Ratings and Manual Updates")
    ratings = load_ratings() if os.path.exists("data/elo_ratings.csv") else {}
    st.write("Top ratings:")
    if ratings:
        import pandas as pd
        df_r = pd.DataFrame.from_dict(ratings, orient="index", columns=["rating"]).sort_values("rating", ascending=False)
        st.dataframe(df_r.head(20))
    else:
        st.info("No ratings yet. Use manual update below after confirming fight outcome.")

    st.write("Manual ELO update after a fight:")
    fa = st.text_input("Fighter A name (for update)", key="elo_a")
    fb = st.text_input("Fighter B name (for update)", key="elo_b")
    winner = st.selectbox("Winner", ["A","B","draw"], key="elo_winner")
    if st.button("Apply ELO update"):
        if fa and fb:
            w = fa if winner=="A" else fb if winner=="B" else None
            new = apply_fight(fa, fb, w)
            st.success("Updated ratings.")
            st.dataframe(pd.DataFrame.from_dict(new, orient="index", columns=["rating"]).sort_values("rating", ascending=False).head(20))

# --- Evolution / Trends
with tabs[5]:
    st.header("Fighter Evolution & Trends")
    md = load_master()
    fighter = st.text_input("Fighter name for trend analysis")
    if st.button("Show trends"):
        if fighter and not md.empty:
            ts = timeseries_for_fighter(md, fighter)
            if ts.empty:
                st.info("No time-series data for fighter.")
            else:
                st.write("Recent fights:")
                st.dataframe(ts.tail(10))
                # plot a few metrics
                for m in [c for c in ts.columns if c!="fight_date"]:
                    fig = px.line(ts, x="fight_date", y=m, title=f"{fighter} - {m}")
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("Provide fighter name and ensure master dataset exists.")

# --- Betting Simulator / Backtest
with tabs[6]:
    st.header("Betting Simulator / Backtest")
    st.write("Upload historical predictions CSV with columns: fight_id,fighter_A,fighter_B,model_prob_A,odds_a_decimal,odds_b_decimal,winner('A'/'B')")
    hist = st.file_uploader("Upload historical predictions CSV", type=["csv"], key="histpreds")
    if hist is not None:
        hdf = pd.read_csv(hist)
        st.dataframe(hdf.head())
        stake = st.number_input("Stake per bet", value=100.0)
        edge = st.number_input("Threshold edge to place bet", value=0.05, step=0.01)
        if st.button("Run backtest"):
            summary, outdf = backtest(hdf, stake=stake, threshold_edge=edge)
            st.write("Backtest summary:")
            st.write(summary)
            st.download_button("Download backtest output CSV", data=outdf.to_csv(index=False).encode("utf-8"), file_name="backtest_output.csv", mime="text/csv")

# --- Settings
with tabs[7]:
    st.header("Settings & Deployment Tips")
    st.write("Mobile-friendly tips: Streamlit app is responsive. Use 'wide' layout. For a fully mobile UI, consider building a lightweight React frontend and calling this model via REST API.")
    st.write("Docker: use the included Dockerfile to containerize the app.")
    st.write("To enable live odds, set ODDS_API_KEY env var and implement provider in utils/odds_api.py")
    st.write("Next steps recommended: automated retrain on new data, run weekly backtests, tune per-weight-class hyperparams.")