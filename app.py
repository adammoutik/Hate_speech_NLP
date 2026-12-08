import json
import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from model_pipeline import (
    DEFAULT_MODEL_DIR,
    HateSpeechStreamSimulator,
    SocialMediaTextCleaner,
    load_saved_models,
)

st.set_page_config(
    page_title="Hate Speech Stream Moderation Simulator",
    page_icon="🛡️",
    layout="wide",
)

TIER_COLORS = {
    "NORMAL": "#2ca02c",
    "OFFENSANT (Borderline)": "#ff7f0e",
    "HAINEUX (Severe)": "#d62728",
}

DEFAULT_SYNTHETIC_STREAM = [
    "@Moderator_Bot u r a complete id1ot stfu and gtfo from this page!! #Loser https://t.co/spam",
    "Thanks @Sarah_Wiki for fixing the references in the introduction section! Great job.",
    "I strongly disagree with this paragraph's neutrality, please see the citation from 2019.",
    "@user99 go kys nobody wants u here u pathetic f*ck!!!!!!",
    "Honestly idk why people keep reverting this edit without discussing it first smh.",
    "Shut up u stupid b!tch nobody asked for ur opinion #Hate",
    "@JeanDupont franchement tkt slt mais lui c'est un vrai fdp #HaineEnLigne https://t.co/xyz123",
    "Could someone please verify the date on the second citation? I think it should be 2021.",
    "You are an absolute moron and everyone here knows it!!",
    "Great collaboration on this article, the new diagram makes the architecture much clearer.",
]


@st.cache_resource
def get_models(model_dir_str: str):
    return load_saved_models(Path(model_dir_str))


def load_stream_messages(source: str, model_dir: Path) -> list[str]:
    sample_file = model_dir / "sample_test_messages.json"
    if source == "Notebook Edge Cases + Test Samples" and sample_file.exists():
        data = json.loads(sample_file.read_text(encoding="utf-8"))
        msgs = data.get("normal", [])[:6] + data.get("toxic", [])[:6] + DEFAULT_SYNTHETIC_STREAM
        rng = random.Random(42)
        rng.shuffle(msgs)
        return msgs
    return list(DEFAULT_SYNTHETIC_STREAM)


def render_charts(df: pd.DataFrame, severe_th: float, borderline_th: float):
    col_chart1, col_chart2 = st.columns([2.2, 1])

    with col_chart1:
        st.subheader("Toxicity Probability Timeline")
        chart_df = df[["Stream_ID", "Probability", "Predicted Tier"]].copy()
        chart_df["Color"] = chart_df["Predicted Tier"].map(TIER_COLORS)
        st.bar_chart(
            chart_df,
            x="Stream_ID",
            y="Probability",
            color="Predicted Tier",
            height=340,
        )
        st.caption(
            f"Cutoffs: Auto-Block >= {severe_th:.2f} (Haineux) | "
            f"Human Review >= {borderline_th:.2f} (Offensant)"
        )

    with col_chart2:
        st.subheader("Moderation Routing Breakdown")
        counts = (
            df["Predicted Tier"]
            .value_counts()
            .reindex(["NORMAL", "OFFENSANT (Borderline)", "HAINEUX (Severe)"], fill_value=0)
            .reset_index()
        )
        counts.columns = ["Predicted Tier", "Count"]
        st.bar_chart(counts, x="Predicted Tier", y="Count", color="Predicted Tier", height=340)


def main():
    st.title("🛡️ Hate Speech Real-Time Stream Moderation Simulator")
    st.caption(
        "Interactive simulation powered by the Hybrid Ensemble pipeline from "
        "`Hate_speech_Adam_Moutik_SDIA(1).ipynb` (DistilBERT + TF-IDF Logistic Regression)."
    )

    tokenizer, transformer_model, tfidf_vec, lr_model, metadata = get_models(str(DEFAULT_MODEL_DIR))

    # Sidebar configuration
    st.sidebar.header("Model & Simulation Settings")

    has_bert = tokenizer is not None and transformer_model is not None
    has_lr = tfidf_vec is not None and lr_model is not None

    if has_bert and has_lr:
        st.sidebar.success("Loaded: Hybrid Ensemble (DistilBERT + TF-IDF LogReg)")
    elif has_bert:
        st.sidebar.warning("Loaded: DistilBERT only (TF-IDF LogReg not found)")
    elif has_lr:
        st.sidebar.warning("Loaded: TF-IDF LogReg only (DistilBERT not found)")
    else:
        st.sidebar.error("No saved models found in `models/`.")
        st.sidebar.info(
            "Run `python train_and_save.py` in your terminal to train & export the notebook models "
            "(or `python train_and_save.py --tfidf-only` for a fast ~10s setup)."
        )

    if metadata:
        st.sidebar.json(metadata)

    bert_weight = st.sidebar.slider(
        "DistilBERT Weight (Ensemble)",
        min_value=0.0,
        max_value=1.0,
        value=0.75 if (has_bert and has_lr) else (1.0 if has_bert else 0.0),
        step=0.05,
        disabled=not (has_bert and has_lr),
    )
    severe_th = st.sidebar.slider(
        "Auto-Block Cutoff (HAINEUX)",
        min_value=0.50,
        max_value=0.95,
        value=0.75,
        step=0.05,
    )
    borderline_th = st.sidebar.slider(
        "Human-Review Cutoff (OFFENSANT)",
        min_value=0.10,
        max_value=severe_th - 0.05,
        value=min(0.40, severe_th - 0.05),
        step=0.05,
    )
    stream_delay = st.sidebar.slider(
        "Stream Delay (sec / message)",
        min_value=0.0,
        max_value=1.5,
        value=0.25,
        step=0.05,
    )

    cleaner = SocialMediaTextCleaner(mode="transformer")
    simulator = HateSpeechStreamSimulator(
        cleaner=cleaner,
        tokenizer=tokenizer,
        transformer_model=transformer_model,
        tfidf_vec=tfidf_vec,
        lr_model=lr_model,
        bert_weight=bert_weight,
        severe_threshold=severe_th,
        borderline_threshold=borderline_th,
    )

    tab_stream, tab_single = st.tabs(["📡 Live Stream Simulation", "🔍 Single Message Inspector"])

    # --- TAB 1: LIVE STREAM SIMULATION ---
    with tab_stream:
        source_options = ["Notebook Synthetic Social Stream", "Custom Message Batch"]
        if (DEFAULT_MODEL_DIR / "sample_test_messages.json").exists():
            source_options.insert(0, "Notebook Edge Cases + Test Samples")

        source = st.selectbox("Select Stream Source", source_options)

        if source == "Custom Message Batch":
            custom_text = st.text_area(
                "Enter messages (one per line):",
                value="\n".join(DEFAULT_SYNTHETIC_STREAM[:5]),
                height=160,
            )
            messages_to_stream = [line.strip() for line in custom_text.splitlines() if line.strip()]
        else:
            messages_to_stream = load_stream_messages(source, DEFAULT_MODEL_DIR)
            with st.expander(f"Preview queued stream ({len(messages_to_stream)} messages)"):
                for i, m in enumerate(messages_to_stream, start=1):
                    st.text(f"{i}. {m}")

        col_btn1, col_btn2 = st.columns([1, 5])
        run_clicked = col_btn1.button(
            "▶ Start Live Simulation",
            type="primary",
            disabled=not (has_bert or has_lr) or len(messages_to_stream) == 0,
        )
        if col_btn2.button("Reset"):
            st.session_state.pop("stream_results", None)
            st.rerun()

        if run_clicked:
            kpi_placeholder = st.empty()
            latest_placeholder = st.empty()
            chart_placeholder = st.empty()
            table_placeholder = st.empty()

            records = []
            progress = st.progress(0, text="Streaming messages...")

            for idx, msg in enumerate(messages_to_stream, start=1):
                res = simulator.score_message(msg)
                res["Stream_ID"] = idx
                records.append(res)
                df_live = pd.DataFrame(records)

                with kpi_placeholder.container():
                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Processed", f"{len(df_live)} / {len(messages_to_stream)}")
                    k2.metric("Auto-Block", int((df_live["Moderation Action"] == "AUTO-BLOCK").sum()))
                    k3.metric("Human Review", int((df_live["Moderation Action"] == "HUMAN-REVIEW").sum()))
                    k4.metric("Allowed", int((df_live["Moderation Action"] == "ALLOW").sum()))
                    k5.metric("Mean Latency", f"{df_live['Latency (ms)'].mean():.1f} ms")

                action_badge = res["Moderation Action"]
                if action_badge == "AUTO-BLOCK":
                    latest_placeholder.error(
                        f"Stream #{idx} | **{res['Predicted Tier']}** (p={res['Probability']:.3f}) -> `{action_badge}`: {msg}"
                    )
                elif action_badge == "HUMAN-REVIEW":
                    latest_placeholder.warning(
                        f"Stream #{idx} | **{res['Predicted Tier']}** (p={res['Probability']:.3f}) -> `{action_badge}`: {msg}"
                    )
                else:
                    latest_placeholder.success(
                        f"Stream #{idx} | **{res['Predicted Tier']}** (p={res['Probability']:.3f}) -> `{action_badge}`: {msg}"
                    )

                with chart_placeholder.container():
                    render_charts(df_live, severe_th, borderline_th)

                with table_placeholder.container():
                    st.subheader("Live Stream Feed")
                    st.dataframe(df_live.iloc[::-1], use_container_width=True, hide_index=True)

                progress.progress(idx / len(messages_to_stream), text=f"Processed {idx}/{len(messages_to_stream)} messages")
                if stream_delay > 0 and idx < len(messages_to_stream):
                    time.sleep(stream_delay)

            progress.empty()
            st.session_state["stream_results"] = pd.DataFrame(records)

        elif "stream_results" in st.session_state:
            df_saved = st.session_state["stream_results"]
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Processed", len(df_saved))
            k2.metric("Auto-Block", int((df_saved["Moderation Action"] == "AUTO-BLOCK").sum()))
            k3.metric("Human Review", int((df_saved["Moderation Action"] == "HUMAN-REVIEW").sum()))
            k4.metric("Allowed", int((df_saved["Moderation Action"] == "ALLOW").sum()))
            k5.metric("Mean Latency", f"{df_saved['Latency (ms)'].mean():.1f} ms")
            render_charts(df_saved, severe_th, borderline_th)
            st.subheader("Live Stream Feed")
            st.dataframe(df_saved, use_container_width=True, hide_index=True)

        if "stream_results" in st.session_state:
            df_alerts = st.session_state["stream_results"]
            flagged = df_alerts[df_alerts["Moderation Action"] != "ALLOW"].sort_values(
                "Probability", ascending=False
            )
            st.subheader("🚨 Alert Log — Flagged Hateful & Offensive Messages")
            if flagged.empty:
                st.info("No messages were flagged in this stream.")
            else:
                st.dataframe(flagged, use_container_width=True, hide_index=True)

    # --- TAB 2: SINGLE MESSAGE INSPECTOR ---
    with tab_single:
        st.subheader("Test Any Message Through the Pipeline")
        presets = {
            "Obfuscated Toxicity": "@Moderator_Bot u r a complete id1ot stfu and gtfo!! #Loser https://t.co/spam",
            "French Slang": "@JeanDupont franchement tkt slt mais lui c'est un vrai fdp #HaineEnLigne",
            "Constructive Edit": "Thanks @Sarah_Wiki for fixing the references in the introduction section! Great job.",
        }
        pcols = st.columns(len(presets))
        for (label, text_val), col in zip(presets.items(), pcols):
            if col.button(label):
                st.session_state["single_input"] = text_val

        user_msg = st.text_area(
            "Message to analyze:",
            key="single_input",
            placeholder="Type or paste a comment...",
            height=110,
        )

        if st.button("Analyze Message", type="primary", disabled=not (has_bert or has_lr) or not user_msg.strip()):
            result = simulator.score_message(user_msg)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Ensemble Probability", f"{result['Probability']:.4f}")
            c2.metric("Predicted Tier", result["Predicted Tier"])
            c3.metric("Moderation Action", result["Moderation Action"])
            c4.metric("Latency", f"{result['Latency (ms)']:.2f} ms")

            st.progress(min(max(result["Probability"], 0.0), 1.0))

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("**Cleaned Text (`SocialMediaTextCleaner`)**")
                st.code(result["Cleaned Text"] or "(empty)", language="text")
            with col_right:
                st.markdown("**Model Breakdown**")
                st.write(f"- DistilBERT Probability: `{result['DistilBERT Prob']}`")
                st.write(f"- TF-IDF + LogReg Probability: `{result['TF-IDF LR Prob']}`")
                st.write(f"- DistilBERT Weight: `{bert_weight:.2f}`")


if __name__ == "__main__":
    main()
