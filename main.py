import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import data_processing as dp
import model_utils as mu

# Configurações
PASTA_DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basededados')
LOOKBACK = 24
COLUNAS = [
    'PRECIPITAÇÃO TOTAL, HORÁRIO (mm)',
    'PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB)',
    'TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)',
    'UMIDADE RELATIVA DO AR, HORARIA (%)'
]

if __name__ == "__main__":
    # 1. Carregamento
    df_bruto = dp.carregar_dados_inmet(PASTA_DADOS)
    
    # 2. Limpeza
    dados_limpos = dp.limpar_dados(df_bruto, COLUNAS)
    print("\n--- Estatísticas de Salvador ---")
    print(dados_limpos.describe().T.round(2))

    # 3. Normalização
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dados_limpos)
    
    train_size = int(len(scaled_data) * 0.8)
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size:]

    # 4. Sequenciamento e Modelo
    x_train, y_train = mu.preparar_janelas(train_data, LOOKBACK)
    model = mu.construir_lstm((x_train.shape[1], x_train.shape[2]))
    model.summary()

# --- 6. TREINAMENTO (O CORAÇÃO DA IA) ---
    print("\nIniciando o treinamento... Isso pode demorar alguns minutos.")
    
    history = model.fit(
        x_train, y_train,
        epochs=30,               # Quantas vezes a rede lerá o dataset completo
        batch_size=64,           # Quantas sequências ela processa antes de ajustar o peso
        validation_data=(x_train, y_train),
        verbose=1                # Mostra o progresso no terminal
    )

    # --- 7. SALVANDO O MODELO ---
    model.save('modelo_chuva_salvador.keras')
    print("\nModelo treinado e salvo como 'modelo_chuva_salvador.keras'")

    # No final do script
    mu.plotar_historico(history)