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
    'PRESSÃO ATMOSFERICA MAX.NA HORA ANT. (AUT) (mB)',
    'PRESSÃO ATMOSFERICA MIN. NA HORA ANT. (AUT) (mB)',
    'TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)',
    'TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C)',
    'TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C)',
    'UMIDADE RELATIVA DO AR, HORARIA (%)',
    'RADIACAO GLOBAL (KJ/m²)'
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

    # 4. Sequenciamento e Separação Correta
    x_train, y_train = mu.preparar_janelas(train_data, LOOKBACK)
    x_test, y_test = mu.preparar_janelas(test_data, LOOKBACK) # Criado para o teste real

    # 5. Construção da Rede
    model = mu.construir_lstm((x_train.shape[1], x_train.shape[2]))
    model.summary()

    # 6. TREINAMENTO (CORRIGIDO)
    print("\nIniciando o treinamento... Isso pode demorar alguns minutos.")
    
    history = model.fit(
        x_train, y_train,
        epochs=30,               # Quantas vezes a rede lerá o dataset completo
        batch_size=64,           # Quantas sequências ela processa antes de ajustar o peso
        validation_data=(x_test, y_test), # CORRIGIDO: Validando com dados inéditos (x_test)
        verbose=1                # Mostra o progresso no terminal
    )

    # 7. SALVANDO O MODELO
    model.save('modelo_chuva_salvador.keras')
    print("\nModelo treinado e salvo como 'modelo_chuva_salvador.keras'")

    # 8. Gráfico de Custo (Loss)
    mu.plotar_historico(history)

    # 9. VALIDAÇÃO ESPECÍFICA: ANO DE 2010
    print("\n[!] Executando Validação Técnica para o Ano de 2010...")
    df_2010 = dados_limpos['2010-01-01':'2010-12-31']
    
    if not df_2010.empty:
        scaled_2010 = scaler.transform(df_2010)
        x_2010, y_2010 = mu.preparar_janelas(scaled_2010, LOOKBACK)
        mu.avaliar_ano_2010(model, x_2010, y_2010, scaler, df_2010)
        print("✓ Processo finalizado. O relatório em mm foi gerado na raiz.")
    else:
        print("X Erro: Dados de 2010 não encontrados para o relatório final.")