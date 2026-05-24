import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import data_processing as dp
import model_utils as mu

# Configurações Gerais
PASTA_DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basededados')
LOOKBACK = 48
NOME_MODELO = 'modelo_estavel_2018.keras'

COLUNAS_INMET = [
    'PRECIPITAÇÃO TOTAL, HORÁRIO (mm)',
    'PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB)',
    'PRESSÃO ATMOSFERICA MAX.NA HORA ANT. (AUT) (mB)',
    'PRESSÃO ATMOSFERICA MIN. NA HORA ANT. (AUT) (mB)',
    'TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)',
    'TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C)',
    'TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C)',
    'UMIDADE RELATIVA DO AR, HORARIA (%)',
    'RADIACAO GLOBAL (KJ/m²)'
]

if __name__ == "__main__":
    print("\n[1/6] Carregando arquivos brutos da pasta 'basededados'...")
    df_bruto = dp.carregar_dados_inmet(PASTA_DADOS)
    
    print("[2/6] Executando a limpeza padrão das variáveis...")
    df_processado = dp.limpar_dados(df_bruto, COLUNAS_INMET)
    
    print("[!] Limitando a base de dados histórica até 31/12/2018...")
    dados_limpos = df_processado.loc[:'2018-12-31 23:00:00'].copy()
    
    print("\n--- Estatísticas Descritivas (Histórico Estável 2000-2018) ---")
    print(dados_limpos.describe().T.round(2))

    print("\n[3/6] Aplicando Normalização Min-Max [0, 1]...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dados_limpos)
    
    train_data = scaled_data[:-8760]
    test_data = scaled_data[-8760:]

    print("[4/6] Estruturando as matrizes tridimensionais (LSTM) com Lookback de 48h...")
    x_train, y_train = mu.preparar_janelas(train_data, LOOKBACK)
    x_test, y_test = mu.preparar_janelas(test_data, LOOKBACK)

    # [5/6] FLUXO DO MODELO: Força a criação com a perda padrão direto por aqui
    if os.path.exists(NOME_MODELO):
        print(f"\n[✓] Carregando pesos estáveis de '{NOME_MODELO}'...")
        model = load_model(NOME_MODELO)
    else:
        print("\n[!] Construindo a arquitetura LSTM original...")
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], x_train.shape[2])),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(1)
        ])
        # Força o uso do MSE original aqui, ignorando o erro do outro arquivo
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.summary()

        print("\nIniciando treinamento (60 Épocas, Batch: 128)...")
        history = model.fit(
            x_train, y_train,
            epochs=60,
            batch_size=128,
            validation_data=(x_test, y_test),
            verbose=1
        )

        model.save(NOME_MODELO)
        print(f"\n✓ Treinamento concluído. Novo modelo salvo como '{NOME_MODELO}'")
        mu.plotar_historico(history)

    # [6/6] VALIDAÇÃO ESPECÍFICA CONTRA O ANO DE 2018
    print("\n[!] Isolando dados históricos do ano de 2018 para Validação...")
    df_2018 = dados_limpos.loc['2018-01-01 00:00:00':'2018-12-31 23:00:00'].copy()
    
    if not df_2018.empty:
        print(f"✓ {len(df_2018)} registros horários recuperados com sucesso para 2018!")
        scaled_2018 = scaler.transform(df_2018)
        x_2018, y_2018 = mu.preparar_janelas(scaled_2018, LOOKBACK)
        
        mu.avaliar_ano_2022(model, x_2018, y_2018, scaler, df_2018)
        print("✓ Execução bem-sucedida. Relatório gerado.")
    else:
        print("X Erro Fatal: O ano de 2018 não pôde ser fatiado.")