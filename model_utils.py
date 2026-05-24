import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import tensorflow.keras.backend as K

def preparar_janelas(dataset, lookback=48):
    """Transforma o array normalizado em sequências 3D (X) e alvo (y)."""
    X, y = [], []
    for i in range(len(dataset) - lookback):
        X.append(dataset[i:(i + lookback), :])
        y.append(dataset[i + lookback, 0]) # 0 = Precipitação
    return np.array(X), np.array(y)

# 1. Pode apagar ou comentar a função custom_mse inteira que estava dando erro.

def construir_lstm(shape_entrada):
    """Define a arquitetura da rede neural."""
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=shape_entrada),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    # VOLTA PARA O MSE PADRÃO: Que era o que funcionava antes
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def converter_para_mm(valores_scaled, scaler):
    """Converte os valores normalizados de volta para milímetros."""
    n_features = scaler.n_features_in_
    dummy = np.zeros((len(valores_scaled), n_features))
    dummy[:, 0] = valores_scaled.flatten()
    valores_reais = scaler.inverse_transform(dummy)[:, 0]
    return np.clip(valores_reais, a_min=0.0, a_max=None)

def avaliar_ano_2022(model, X_test, y_test, scaler, df_original):
    """Executa a previsão e gera o relatório diário de acertos."""
    # 1. Faz a previsão na escala de 0 a 1
    previsoes_scaled = model.predict(X_test)
    
    # 2. Converte previsões e reais para milímetros
    previsoes_mm = converter_para_mm(previsoes_scaled, scaler)
    real_mm = converter_para_mm(y_test, scaler)
    
    # 3. Criar DataFrame de comparação com as datas reais
    indices_teste = df_original.index[-len(real_mm):]
    df_comp = pd.DataFrame({'Real (mm)': real_mm, 'Previsto (mm)': previsoes_mm}, index=indices_teste)
    
    # 4. Agrupar por DIA (Soma da chuva nas 24h)
    df_diario = df_comp.resample('D').sum()
    
    # 5. Lógica de Acerto (Limiar de 0.5mm)
    limiar = 0.5
    df_diario['Acertou'] = (
        ((df_diario['Real (mm)'] > limiar) & (df_diario['Previsto (mm)'] > limiar)) | 
        ((df_diario['Real (mm)'] <= limiar) & (df_diario['Previsto (mm)'] <= limiar))
    )
    
    # Imprime os resultados no terminal
    print("\n=======================================================")
    print("    📊 AMOSTRA DE PREVISÕES EM MILÍMETROS (ANO 2022)    ")
    print("=======================================================")
    amostra_chuva = df_diario[df_diario['Real (mm)'] > 1.0].head(15)
    
    if amostra_chuva.empty:
        print("Nenhum dia com chuva > 1.0mm encontrado na amostra de teste atual.")
    else:
        print(amostra_chuva.round(2))
    print("=======================================================")
    
    acertos = df_diario['Acertou'].sum()
    total_dias = len(df_diario)
    porcentagem = (acertos / total_dias) * 100
    
    print(f"\n--- VALIDAÇÃO 2022 ---")
    print(f"Total de Dias Analisados: {total_dias}")
    print(f"Dias de 'Acerto Crítico' (Chuva/Sol): {acertos}")
    print(f"Acurácia Geral: {porcentagem:.2f}%")
    
    df_diario.to_csv('validacao_precisa_2022.csv', float_format='%.2f')
    print("✓ Arquivo 'validacao_precisa_2022.csv' gerado com sucesso!")
    
    return df_diario

def plotar_historico(history):
    """Salva o gráfico de progresso do erro."""
    plt.plot(history.history['loss'], label='Erro no Treino (Loss)')
    plt.plot(history.history['val_loss'], label='Erro no Teste (Val_Loss)')
    plt.title('Progresso do Aprendizado da LSTM - 26 Anos')
    plt.xlabel('Épocas')
    plt.ylabel('Erro')
    plt.legend()
    plt.grid(True)
    
    plt.savefig('historico_treinamento_26anos.png', dpi=300, bbox_inches='tight')
    print("✓ Gráfico de Loss salvo automaticamente como 'historico_treinamento_26anos.png'!")