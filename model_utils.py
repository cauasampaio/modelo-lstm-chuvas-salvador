import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt

def preparar_janelas(dataset, lookback=24):
    """
    O 'Fatiador' de Tempo:
    Transforma a tabela gigante em blocos de 24h. 
    A rede olha as últimas 24h (X) para tentar prever a chuva da hora seguinte (y).
    """
    X, y = [], []
    for i in range(len(dataset) - lookback):
        # Pega a fatia das últimas 24 horas com todas as variáveis
        X.append(dataset[i:(i + lookback), :])
        # O alvo (target) é sempre a chuva (coluna 0) da hora seguinte
        y.append(dataset[i + lookback, 0]) 
    return np.array(X), np.array(y)

def construir_lstm(shape_entrada):
    """
    O Arquiteto do Cérebro:
    Monta a estrutura da rede neural. Usamos duas camadas LSTM de 50 neurônios 
    e Dropout de 20% para garantir que a rede não 'decore' os dados (overfitting).
    """
    model = Sequential([
        # Primeira camada: captura os padrões sequenciais
        LSTM(50, return_sequences=True, input_shape=shape_entrada),
        Dropout(0.2), # Proteção contra decoreba
        # Segunda camada: refina o entendimento da série temporal
        LSTM(50),
        Dropout(0.2),
        # Saída: um único neurônio que cospe a predição da chuva
        Dense(1)
    ])
    # Compilação: usamos 'adam' para ajustar os pesos e 'MSE' para medir o erro
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def converter_para_mm(valores_scaled, scaler):
    """
    Tradutor de Realidade (Dinâmico):
    Converte os dados normalizados de volta para mm, 
    detectando automaticamente o número de colunas do scaler.
    """
    # Detecta quantas colunas o scaler original possui (ex: 5 agora)
    n_features = scaler.n_features_in_
    dummy = np.zeros((len(valores_scaled), n_features))
    
    # Injetamos os valores previstos na primeira coluna (Chuva)
    dummy[:, 0] = valores_scaled.flatten()
    
    # Desfazemos a normalização
    valores_reais = scaler.inverse_transform(dummy)[:, 0]
    return valores_reais

def avaliar_ano_2010(model, X_test, y_test, scaler, df_original):
    """
    Validação 2010 atualizada para N colunas.
    """
    previsoes_scaled = model.predict(X_test)
    
    # Uso da nova lógica dinâmica para o inverse transform
    previsoes_mm = converter_para_mm(previsoes_scaled, scaler)
    real_mm = converter_para_mm(y_test, scaler)
    
    # Organiza DataFrame de comparação
    indices_teste = df_original.index[-len(real_mm):]
    df_comp = pd.DataFrame({'Real': real_mm, 'Previsto': previsoes_mm}, index=indices_teste)
    
    # Agrupamento Diário e Lógica de Acerto
    df_diario = df_comp.resample('D').sum()
    limiar = 0.5
    df_diario['Acertou'] = (
        ((df_diario['Real'] > limiar) & (df_diario['Previsto'] > limiar)) | 
        ((df_diario['Real'] <= limiar) & (df_diario['Previsto'] <= limiar))
    )
    
    acertos = df_diario['Acertou'].sum()
    total_dias = len(df_diario)
    print(f"\n--- VALIDAÇÃO 2010 (Com Radiação) ---")
    print(f"Acurácia Geral: {(acertos / total_dias) * 100:.2f}%")
    
    return df_diario

def plotar_historico(history):
    """
    O Raio-X do Aprendizado:
    Gera o gráfico de 'Loss' para provar que a rede aprendeu. 
    Essencial para a seção de Resultados do seu artigo científico.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Erro no Treino (Loss)')
    plt.plot(history.history['val_loss'], label='Erro no Teste (Val_Loss)')
    plt.title('Progresso do Aprendizado da LSTM - Chuva Salvador')
    plt.xlabel('Épocas')
    plt.ylabel('Erro (MSE)')
    plt.legend()
    plt.grid(True)
    plt.show()