import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import data_processing as dp
import model_utils as mu

# --- CONFIGURAÇÕES DE AMBIENTE ---
# Define o caminho da 'matéria-prima'. O os.path garante que funcione em qualquer PC.
PASTA_DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basededados')

# Janela de memória: a rede olha as últimas 24 horas para prever a próxima.
LOOKBACK = 24

# Variáveis críticas para o clima de Salvador (Chuva, Pressão, Temperatura e Umidade).
# No seu main.py
COLUNAS = [
    'PRECIPITAÇÃO TOTAL, HORÁRIO (mm)',
    'PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB)',
    'TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)',
    'UMIDADE RELATIVA DO AR, HORARIA (%)',
    'RADIACAO GLOBAL (KJ/m²)' 
]

if __name__ == "__main__":
    # --- 1. CARREGAMENTO ---
    # Chama o módulo 'data_processing' para ler os 11 anos de INMET sem duplicatas.
    df_bruto = dp.carregar_dados_inmet(PASTA_DADOS)
   
    # ADICIONE ESTA LINHA AQUI PARA INVESTIGAR:
    print("\n[!] Colunas encontradas no arquivo:")
    print(df_bruto.columns.tolist()) 
    
    # ... resto do código
    
    # --- 2. LIMPEZA E ENGENHARIA ---
    # Converte vírgulas em pontos, trata os erros de sensor (-9999) e interpola os vazios.
    dados_limpos = dp.limpar_dados(df_bruto, COLUNAS)
    print("\n--- Estatísticas de Salvador ---")
    print(dados_limpos.describe().T.round(2))

    # --- 3. NORMALIZAÇÃO ---
    # Coloca todos os dados na escala 0 a 1. A LSTM odeia números grandes e escalas diferentes.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dados_limpos)
    
    # Divisão 80/20: 80% para a rede aprender e 20% para a gente testar se ela é boa mesmo.
    train_size = int(len(scaled_data) * 0.8)
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size:]

    # --- 4. SEQUENCIAMENTO ---
    # Transforma os dados em 'janelas' 3D. Criamos o conjunto de treino e o de teste.
    x_train, y_train = mu.preparar_janelas(train_data, LOOKBACK)
    x_test, y_test = mu.preparar_janelas(test_data, LOOKBACK)

    # --- 5. CONSTRUÇÃO DO MODELO ---
    # Instancia a arquitetura LSTM definida no outro módulo.
    model = mu.construir_lstm((x_train.shape[1], x_train.shape[2]))
    model.summary() # Exibe o 'shape' e os parâmetros totais da rede.

    # --- 6. TREINAMENTO (O CORAÇÃO DA IA) ---
    print("\nIniciando o treinamento... Isso pode demorar alguns minutos.")
    
    # Aqui a rede 'frita' o processador para encontrar os padrões climáticos.
    history = model.fit(
        x_train, y_train,
        epochs=30,               # Ciclos completos de estudo sobre o dataset.
        batch_size=64,           # Quantidade de horas processadas antes de ajustar os pesos.
        validation_data=(x_test, y_test), # O teste real (agora com x_test e y_test!)
        verbose=1                # Ativa a barra de progresso no terminal.
    )

    # --- 7. SALVAMENTO ---
    # Exporta o 'cérebro' treinado. Esse arquivo é o que você levaria para a CODESAL.
    model.save('modelo_chuva_salvador.keras')
    print("\nModelo treinado e salvo como 'modelo_chuva_salvador.keras'")

    # --- 8. VALIDAÇÃO TÉCNICA (ESTUDO DE CASO 2010) ---
    print("\n[!] A iniciar a análise final para o ano de 2010...")
    
    # Extraímos apenas o período de 2010 do DataFrame já processado
    df_2010 = dados_limpos['2010-01-01':'2010-12-31']
    
    if not df_2010.empty:
        # 1. Aplicamos a normalização (usando o mesmo scaler do treino)
        scaled_2010 = scaler.transform(df_2010)
        
        # 2. Criamos as sequências de 24h (janelas) para 2010
        x_2010, y_2010 = mu.preparar_janelas(scaled_2010, LOOKBACK)
        
        # 3. Executamos a função de avaliação que está no model_utils
        # Esta função vai calcular o erro em milímetros e salvar o CSV
        mu.avaliar_ano_2010(model, x_2010, y_2010, scaler, df_2010)
        
        print("✓ Validação concluída. Verifique o ficheiro 'validacao_precisa_2010.csv'.")
    else:
        print("X Aviso: Não foram encontrados dados para o ano de 2010 no conjunto de dados.")