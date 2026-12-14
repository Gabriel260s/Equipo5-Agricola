"""Vista E: Resultados y evaluación experimental."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.services.pipeline import RNAPBackendService


def render_evaluation(backend: RNAPBackendService) -> None:
    st.title("Resultados y evaluación de modelos")
    st.markdown(
        "Visualización de las métricas reales registradas en `experiments/`. "
        "Las secciones cuyos experimentos aún no se han integrado se muestran como pendientes."
    )

    results = backend.get_experimental_results()
    figures = results.get("figures", {})

    tab_ood, tab_seq, tab_cls, tab_ablation = st.tabs(
        [
            "Detección OOD (UD8)",
            "Pronóstico ET0 (UD9)",
            "Clasificadores (UD6 / UD7)",
            "Ablación y proyecciones",
        ]
    )

    # 1. UD8
    with tab_ood:
        st.subheader("UD8 — VAE Convolucional con Denoising")
        ud8 = results.get("ud8_metrics")
        if ud8:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("AUROC OOD (test)", f"{ud8['auroc_ood_test']:.4f}")
            c2.metric("Detección inédita", f"{ud8['deteccion_inedita_en_umbral'] * 100:.1f}%")
            c3.metric("Falsas alarmas", f"{ud8['falsas_alarmas_conocidas_en_umbral'] * 100:.1f}%")
            c4.metric("Umbral p95 (val)", f"{ud8['umbral_p95_val']:.5f}")

            st.caption(
                f"Clase inédita evaluada: `{ud8['clase_inedita']}` | "
                f"Clases conocidas: {', '.join(ud8['clases_conocidas'])} | "
                f"Mejor época: {ud8['mejor_epoca']}/{ud8['epocas']}"
            )
        else:
            st.info("No se encontró `experiments/ud8_metricas.json`.")

        ud8_hist = results.get("ud8_history")
        if ud8_hist is not None and not ud8_hist.empty:
            fig_loss = go.Figure()
            fig_loss.add_trace(
                go.Scatter(
                    x=ud8_hist["epoca"],
                    y=ud8_hist["perdida_train"],
                    mode="lines",
                    name="Entrenamiento",
                    line=dict(color="#8c8c8c", width=2),
                )
            )
            fig_loss.add_trace(
                go.Scatter(
                    x=ud8_hist["epoca"],
                    y=ud8_hist["perdida_val"],
                    mode="lines",
                    name="Validación",
                    line=dict(color="#1f5aa6", width=3),
                )
            )
            fig_loss.update_layout(
                title="Curva de pérdida del VAE (UD8)",
                xaxis_title="Época",
                yaxis_title="Pérdida (Reconstrucción + KL)",
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        ud8_unseen = results.get("ud8_unseen_classes")
        if ud8_unseen is not None and not ud8_unseen.empty:
            st.markdown("**Evaluación por clase inédita (`ud8_clase_inedita.csv`)**")
            st.dataframe(ud8_unseen, use_container_width=True, hide_index=True)

        ud8_figs = [k for k in ("ud8_errores_ood", "ud8_reconstrucciones", "ud8_curva_perdida") if k in figures]
        if ud8_figs:
            st.markdown("**Figuras generadas en experimentos (UD8)**")
            for key in ud8_figs:
                st.image(str(figures[key]), caption=key, use_container_width=True)

    # 2. UD9
    with tab_seq:
        st.subheader("UD9 — Pronóstico de ET0 a 7 días (RNN vs LSTM vs GRU)")
        ud9_df = results.get("ud9_results")
        if ud9_df is not None and not ud9_df.empty:
            st.dataframe(ud9_df, use_container_width=True, hide_index=True)

            if len(ud9_df["modelo"].unique()) > 1:
                fig_seq = px.bar(
                    ud9_df,
                    x="modelo",
                    y="RMSE_mm_dia",
                    color="split",
                    barmode="group",
                    title="Comparación RMSE por modelo secuencial",
                )
                st.plotly_chart(fig_seq, use_container_width=True)
            else:
                st.info(
                    "Actualmente solo hay resultados registrados para **GRU**. "
                    "La comparación contra **RNN** y **LSTM** se mostrará cuando se agreguen a `ud9_resultados.csv`."
                )
        else:
            st.info("No se encontró `experiments/ud9_resultados.csv`.")

        if "ud9_curvas" in figures:
            st.image(str(figures["ud9_curvas"]), caption="Curva de entrenamiento GRU (UD9)", use_container_width=True)

    # 3. UD6 / UD7
    with tab_cls:
        st.subheader("UD6 — CNN propia + Grad-CAM (`UD6LightResNet`)")
        ud6 = results.get("ud6_metrics")
        if ud6:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Exactitud en test", f"{ud6['test_acc'] * 100:.2f}%")
            c2.metric("Mejor exactitud val", f"{ud6['best_val_acc'] * 100:.2f}%")
            c3.metric("Pérdida en test", f"{ud6['test_loss']:.4f}")
            c4.metric("Mejor época", str(ud6["best_epoch"]))
        else:
            st.info("No se encontró `experiments/outputs_ud6/metrics_ud6.json`.")

        ud6_hist = results.get("ud6_history")
        if ud6_hist is not None and not ud6_hist.empty:
            col_l, col_a = st.columns(2)
            with col_l:
                fig_u6_loss = go.Figure()
                fig_u6_loss.add_trace(
                    go.Scatter(x=ud6_hist["epoch"], y=ud6_hist["train_loss"], mode="lines+markers", name="Train Loss")
                )
                fig_u6_loss.add_trace(
                    go.Scatter(x=ud6_hist["epoch"], y=ud6_hist["val_loss"], mode="lines+markers", name="Val Loss")
                )
                fig_u6_loss.update_layout(title="UD6 — Pérdida por época", xaxis_title="Época", yaxis_title="Loss", height=300)
                st.plotly_chart(fig_u6_loss, use_container_width=True)
            with col_a:
                fig_u6_acc = go.Figure()
                fig_u6_acc.add_trace(
                    go.Scatter(x=ud6_hist["epoch"], y=ud6_hist["train_acc"], mode="lines+markers", name="Train Acc")
                )
                fig_u6_acc.add_trace(
                    go.Scatter(x=ud6_hist["epoch"], y=ud6_hist["val_acc"], mode="lines+markers", name="Val Acc")
                )
                fig_u6_acc.update_layout(title="UD6 — Exactitud por época", xaxis_title="Época", yaxis_title="Accuracy", height=300)
                st.plotly_chart(fig_u6_acc, use_container_width=True)

        ud6_figs = [k for k in ("matriz_confusion_test", "curvas_entrenamiento", "gradcam_roya_fondo_negro") if k in figures]
        if ud6_figs:
            cols_u6 = st.columns(len(ud6_figs))
            for col, key in zip(cols_u6, ud6_figs):
                col.image(str(figures[key]), caption=key, use_container_width=True)

        st.divider()
        st.subheader("UD7 — Transfer Learning y PEFT/LoRA (ViT)")
        ud7_df = results.get("ud7_results")
        if ud7_df is not None and not ud7_df.empty:
            st.dataframe(ud7_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Las tablas de métricas cuantitativas de UD7 (`ud7_resultados.csv` / `ud7_metricas.json`, "
                "incluyendo Macro-F1 y comparación LoRA) aún no se han subido a `experiments/`."
            )

        ud7_figs = [k for k in sorted(figures.keys()) if k.startswith("ud7_")]
        if ud7_figs:
            cols_u7 = st.columns(min(len(ud7_figs), 3))
            for idx, key in enumerate(ud7_figs):
                cols_u7[idx % len(cols_u7)].image(str(figures[key]), caption=key, use_container_width=True)

    # 4. Ablación y t-SNE / UMAP
    with tab_ablation:
        st.subheader("Tablas de ablación y visualizaciones de espacio latente")
        ablation_df = results.get("ablation_summary")
        if ablation_df is not None and not ablation_df.empty:
            st.dataframe(ablation_df, use_container_width=True, hide_index=True)
        else:
            st.info("Archivo `experiments/ablation_summary.csv` aún no disponible en el repositorio.")

        extra_figs = [
            (k, p) for k, p in figures.items()
            if any(tok in k.lower() for tok in ("tsne", "umap", "ablation"))
        ]
        if extra_figs:
            for name, path in extra_figs:
                st.image(str(path), caption=name, use_container_width=True)
        else:
            st.caption("No se encontraron visualizaciones t-SNE/UMAP en `experiments/figures/`.")
