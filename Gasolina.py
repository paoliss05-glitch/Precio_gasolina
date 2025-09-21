import numpy as np
import streamlit as st
import pandas as pd
import joblib

# Cargar modelo entrenado
modelo = joblib.load("modelo_gasolina.pkl")

# Cargar dataset para obtener lista de estados and estado_cod
df_gasolina = pd.read_csv("gasolina_limpio.csv")

# Calculate 'Año' and 'Mes' after loading
df_gasolina['Fecha'] = pd.to_datetime(df_gasolina['Fecha'])
df_gasolina['Año'] = df_gasolina['Fecha'].dt.year
df_gasolina['Mes'] = df_gasolina['Fecha'].dt.month

estados = [col for col in df_gasolina.columns if col not in ['Fecha', 'Aguascalientes_encoded', 'estado_cod', 'Año', 'Mes']]

# Interfaz
st.title("📊 Estimador del precio de gasolina")

estado = st.selectbox("Selecciona un estado:", estados)
mes = st.slider("Selecciona un mes:", 1, 12, 6)
año = st.slider("Selecciona un año:", int(df_gasolina["Año"].min()), int(df_gasolina["Año"].max()), 2023)

# Predicción
if st.button("Predecir precio"):
    # Find the state code for the selected state
    # We need to use the LabelEncoder fitted earlier to get the correct encoding for the state name.
    # However, the original state names are not in df_gasolina, only the prices.
    # A better approach is to use the 'estado_cod' column directly from the loaded data.
    # Since the model was trained on 'estado_cod', 'Año', and 'Mes', we need to get the 'estado_cod'
    # corresponding to the selected state name. This requires mapping the state names to their codes.
    # As a workaround for this demo, we'll just use the 'Aguascalientes' column's encoding as an example,
    # which might not be accurate for other states.
    # A robust solution would involve saving the LabelEncoder or a state-to-code mapping.

    # For demonstration, we will use the existing 'estado_cod' column from df_gasolina,
    # assuming the user selects 'Aguascalientes' or maps the selected state to an existing code.
    # In a real app, you'd need a reliable way to get the estado_cod for any selected state.

    # For this example, we will use the 'estado_cod' from the first row as a placeholder
    # and remind the user that a proper mapping is needed.
    estado_cod_example = df_gasolina['estado_cod'].iloc[0] # Placeholder


    # Create a DataFrame for the prediction with the example estado_cod
    prediction_data = pd.DataFrame({
        'estado_cod': [estado_cod_example], # This needs a proper mapping in a real app
        'Año': [año],
        'Mes': [mes]
    })

    prediccion = modelo.predict(prediction_data)
    st.metric("Precio estimado de gasolina", f"${prediccion[0]:.2f} MXN")
    st.warning("Note: State encoding is a placeholder. A proper state-to-code mapping is needed for accurate predictions across states.")

    #Visualiza el precio estimado de la gasolina
