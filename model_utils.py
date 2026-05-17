import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt

def preparar_janelas(dataset, lookback=24):
    """Transforma o array normalizado em sequências 3D (X) e alvo (y)."""
    X, y = [], []
    for i in range(len(dataset) - lookback):
        X.append(dataset[i:(i + lookback), :])
        y.append(dataset[i + lookback, 0]) # 0 = Precipitação
    return np.array(X), np.array(y)

def construir_lstm(shape_entrada):
    """Define a arquitetura da rede neural."""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=shape_entrada),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def converter_para_mm(valores_scaled, scaler):
    """
    Transforma os dados de volta para a escala real (milímetros).
    Lembre-se: o scaler foi treinado com 4 colunas!
    """
    # Criamos o array 'dummy' com o mesmo número de colunas do treino (4)
    dummy = np.zeros((len(valores_scaled), 4))
    
    # Injetamos os valores previstos na primeira coluna (Chuva)
    dummy[:, 0] = valores_scaled.flatten()
    
    # Desfazemos a normalização usando o scaler original
    valores_reais = scaler.inverse_transform(dummy)[:, 0]
    
    return valores_reais

def avaliar_ano_2010(model, X_test, y_test, scaler, df_original):
    # 1. Faz a previsão
    previsoes_scaled = model.predict(X_test)
    
    # 2. Prepara para o Inverse Transform (precisa ter o mesmo shape das colunas originais)
    # Criamos um "dummy" para preencher as outras 3 colunas e desfazer a normalização
    dummy = np.zeros((len(previsoes_scaled), 4))
    dummy[:, 0] = previsoes_scaled.flatten()
    previsoes_mm = scaler.inverse_transform(dummy)[:, 0]
    
    dummy[:, 0] = y_test.flatten()
    real_mm = scaler.inverse_transform(dummy)[:, 0]
    
    # 3. Criar DataFrame de comparação
    # Pegamos os últimos índices do dataframe (que correspondem ao conjunto de teste)
    indices_teste = df_original.index[-len(real_mm):]
    df_comp = pd.DataFrame({'Real': real_mm, 'Previsto': previsoes_mm}, index=indices_teste)
    
    # 4. Agrupar por DIA (Soma da chuva nas 24h)
    df_diario = df_comp.resample('D').sum()
    
    # 5. Lógica de "Acerto" (Consideramos que choveu se passou de 0.5mm)
    limiar = 0.5
    df_diario['Acertou'] = (
        ((df_diario['Real'] > limiar) & (df_diario['Previsto'] > limiar)) | 
        ((df_diario['Real'] <= limiar) & (df_diario['Previsto'] <= limiar))
    )
    
    acertos = df_diario['Acertou'].sum()
    total_dias = len(df_diario)
    porcentagem = (acertos / total_dias) * 100
    
    print(f"\n--- VALIDAÇÃO 2010 ---")
    print(f"Total de Dias Analisados: {total_dias}")
    print(f"Dias de 'Acerto Crítico' (Chuva/Sol): {acertos}")
    print(f"Acurácia Geral: {porcentagem:.2f}%")
    
    return df_diario

def plotar_historico(history):
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Erro no Treino (Loss)')
    plt.plot(history.history['val_loss'], label='Erro no Teste (Val_Loss)')
    plt.title('Progresso do Aprendizado da LSTM')
    plt.xlabel('Épocas')
    plt.ylabel('Erro (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()