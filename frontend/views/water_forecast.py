"""Vista D: Pronóstico hídrico a 7 días (UD9 RNN / LSTM / GRU)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.services.pipeline import RNAPBackendService

VAR_LABELS = {
    "et0_fao_evapotranspiration": "ET0 FAO (mm/día)",
    "shortwave_radiation_sum": "Radiación solar (MJ/m²)",
    "temperature_2m_mean": "Temperatura media (°C)",
    "temperature_2m_max": "Temperatura máx. (°C)",
    "temperature_2m_min": "Temperatura mín. (°C)",
    "rain_sum": "Precipitación diaria (mm)",
    "precipitation_hours": "Horas de precipitación (h)",
    "relative_humidity_2m_mean": "Humedad relativa media (%)",
    "wind_speed_10m_max": "Viento máx. 10 m (km/h)",
    "vapour_pressure_deficit_max": "Déficit de presión de vapor máx. (kPa)",
}


def render_water_forecast(backend: RNAPBackendService) -> None:
    st.title("Pronóstico hídrico (ET0 a 7 días)")
    st.markdown(
        "Estima la evapotranspiración de referencia (**ET0**, en mm/día) para los próximos 7 días "
        "a partir de una ventana de **30 días consecutivos** de variables meteorológicas."
    )

    statuses = backend.get_system_status()
    seq_options = ["gru", "lstm", "rnn"]
    available_seq = backend.get_available_sequence_models()

    col_cfg1, col_cfg2 = st.columns([1, 1.5])
    with col_cfg1:
        selected_model = st.selectbox(
            "Modelo secuencial (UD9)",
            options=seq_options,
            format_func=lambda m: (
                f"{m.upper()} (Disponible)" if m in available_seq else f"{m.upper()} (Pendiente)"
            ),
            index=0,
            key="seq_model_select",
        )
        model_status = statuses[f"sequence_{selected_model}"]
        if not model_status.available:
            st.warning(f"El modelo {selected_model.upper()} aún no está disponible: {model_status.detail}")

    with col_cfg2:
        source_mode = st.radio(
            "Fuente de datos meteorológicos",
            options=["Datos reales del repositorio (Open-Meteo)", "Subir archivo CSV propio"],
            horizontal=True,
            key="weather_source_mode",
        )

    weather_window_df = None

    if source_mode == "Datos reales del repositorio (Open-Meteo)":
        c_split, c_end = st.columns([1, 2])
        with c_split:
            split = st.selectbox(
                "Partición de datos",
                options=["test", "val", "train", "clima_2026"],
                format_func=lambda s: {"test": "Test (2024)", "val": "Validación (2023-2024)", "train": "Entrenamiento (2020-2023)",
                                       "clima_2026": "Reciente (nov-dic 2026)"}[s],
                key="weather_split",
            )
        try:
            full_df = backend.get_weather_dataset(split)
            if len(full_df) >= 30:
                end_idx = 30  # con justo 30 días no hay ventana que elegir
                if len(full_df) > 30:
                    with c_end:
                        if "fecha" in full_df.columns:
                            # el primer día a pronosticar es el que sigue a la ventana de 30 días
                            fechas = pd.to_datetime(full_df["fecha"])
                            dias = list(fechas.iloc[30:]) + [fechas.iloc[-1] + pd.Timedelta(days=1)]
                            inicio = st.select_slider(
                                "Primer día de los 7 a pronosticar",
                                options=dias,
                                value=dias[-1],
                                format_func=lambda d: d.strftime("%d/%m/%Y"),
                                key="weather_forecast_start",
                            )
                            end_idx = 30 + dias.index(inicio)
                        else:
                            end_idx = st.slider(
                                "Último día de la ventana de 30 días",
                                min_value=30,
                                max_value=len(full_df),
                                value=len(full_df),
                                key="weather_window_end",
                            )
                weather_window_df = full_df.iloc[end_idx - 30 : end_idx].copy()
                if "fecha" in weather_window_df.columns:
                    ultimo = pd.to_datetime(weather_window_df["fecha"].iloc[-1])
                    st.caption(
                        f"Se pronostican del **{(ultimo + pd.Timedelta(days=1)).strftime('%d/%m/%Y')}** "
                        f"al **{(ultimo + pd.Timedelta(days=7)).strftime('%d/%m/%Y')}** con los 30 días reales del "
                        f"**{pd.to_datetime(weather_window_df['fecha'].iloc[0]).strftime('%d/%m/%Y')}** "
                        f"al **{ultimo.strftime('%d/%m/%Y')}**."
                    )
            else:
                st.error("El conjunto seleccionado tiene menos de 30 días.")
        except Exception as exc:
            st.error(f"No se pudieron cargar los datos meteorológicos: {exc}")
    else:
        req_cols = backend.get_weather_columns()
        st.caption(
            f"El CSV debe contener al menos 30 filas consecutivas y las 10 columnas: "
            f"`{', '.join(req_cols)}` (opcionalmente `fecha`)."
        )
        uploaded_csv = st.file_uploader("Sube un archivo CSV meteorológico", type=["csv"], key="weather_csv")
        if uploaded_csv is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_csv)
                weather_window_df = uploaded_df
                st.success(f"Archivo cargado con {len(uploaded_df)} filas y {len(uploaded_df.columns)} columnas.")
            except Exception as exc:
                st.error(f"No se pudo leer el CSV: {exc}")

    if weather_window_df is not None and not weather_window_df.empty:
        with st.expander("Visualizar variables meteorológicas de entrada", expanded=False):
            avail_vars = [c for c in backend.get_weather_columns() if c in weather_window_df.columns]
            if avail_vars:
                var_to_plot = st.selectbox(
                    "Variable a graficar",
                    options=avail_vars,
                    format_func=lambda v: VAR_LABELS.get(v, v),
                    key="weather_var_plot",
                )
                x_axis = (
                    weather_window_df["fecha"]
                    if "fecha" in weather_window_df.columns
                    else list(range(1, len(weather_window_df) + 1))
                )
                fig_var = go.Figure()
                fig_var.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=weather_window_df[var_to_plot],
                        mode="lines+markers",
                        name=VAR_LABELS.get(var_to_plot, var_to_plot),
                        line=dict(color="#2d6a4f", width=2),
                    )
                )
                fig_var.update_layout(
                    title=VAR_LABELS.get(var_to_plot, var_to_plot),
                    height=300,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig_var, use_container_width=True)
            st.dataframe(weather_window_df.tail(10), use_container_width=True)

    run_forecast = st.button(
        "Generar pronóstico a 7 días",
        type="primary",
        disabled=weather_window_df is None or not model_status.available,
        use_container_width=True,
    )

    if run_forecast and weather_window_df is not None:
        with st.spinner(f"Calculando pronóstico ET0 con {selected_model.upper()}..."):
            res = backend.forecast_water_stress(weather_window_df, model_name=selected_model)
            st.session_state["forecast_result"] = res

    if "forecast_result" in st.session_state:
        res = st.session_state["forecast_result"]
        st.divider()
        st.subheader("Pronóstico de ET0 para los próximos 7 días")

        if not res.available or res.error:
            st.error(res.message)
            if res.error:
                st.caption(f"Detalle técnico: {res.error}")
            return

        avg_pred = sum(res.predictions) / len(res.predictions)
        max_pred = max(res.predictions)
        min_pred = min(res.predictions)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Modelo utilizado", res.model_used)
        k2.metric("ET0 promedio (7 días)", f"{avg_pred:.2f} {res.unit}")
        k3.metric("ET0 máxima", f"{max_pred:.2f} {res.unit}")
        k4.metric("ET0 mínima", f"{min_pred:.2f} {res.unit}")

        fig = go.Figure()
        if res.history_dates and res.history_et0:
            fig.add_trace(
                go.Scatter(
                    x=res.history_dates,
                    y=res.history_et0,
                    mode="lines+markers",
                    name="Histórico (30 días)",
                    line=dict(color="#6c757d", width=2),
                )
            )
            # Conectar el último punto histórico con el primer día pronosticado
            conn_x = [res.history_dates[-1]] + res.forecast_dates
            conn_y = [res.history_et0[-1]] + res.predictions
            fig.add_trace(
                go.Scatter(
                    x=conn_x,
                    y=conn_y,
                    mode="lines+markers",
                    name=f"Pronóstico {res.model_used} (7 días)",
                    line=dict(color="#1f5aa6", width=3),
                    marker=dict(size=8),
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=res.forecast_dates,
                    y=res.predictions,
                    mode="lines+markers",
                    name=f"Pronóstico {res.model_used}",
                    line=dict(color="#1f5aa6", width=3),
                )
            )

        fig.update_layout(
            title="Evapotranspiración de referencia (ET0): histórico reciente vs pronóstico",
            xaxis_title="Fecha",
            yaxis_title=f"ET0 ({res.unit})",
            height=400,
            hovermode="x unified",
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        forecast_table = pd.DataFrame(
            {"Fecha": res.forecast_dates, f"ET0 pronosticada ({res.unit})": res.predictions}
        )
        st.dataframe(forecast_table, use_container_width=True, hide_index=True)

        st.subheader("Fusión tardía: hoja + clima")
        hoja = st.session_state.get("leaf_result")
        clasif = (hoja[1] if hoja[0] == "single" else hoja[1]["transfer_ud7"]) if hoja else None
        fusion = backend.fuse_results(clasif, st.session_state.get("leaf_ood"), res)
        mostrar = {"alto": st.error, "medio": st.warning, "bajo": st.success}.get(fusion.risk_level, st.info)
        mostrar(fusion.message)
        if clasif is None:
            st.caption("Para combinarlo con una hoja, analiza una foto en Diagnóstico foliar.")
