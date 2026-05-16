import pandas as pd
import numpy as np
import glob
import os
import re
import zipfile

def carregar_dados_inmet(pasta_base):
    """
    O Minerador de Dados:
    Varre a pasta 'basededados' em busca de arquivos ZIP e CSV. 
    Implementa uma lógica de desduplicação para garantir que cada ano 
    seja processado apenas uma vez, mesmo se houver arquivos repetidos.
    """
    # Captura todos os arquivos com extensões comuns de forma case-insensitive
    todos_arquivos = glob.glob(os.path.join(pasta_base, '*.[Cc][Ss][Vv]')) + \
                     glob.glob(os.path.join(pasta_base, '*.[Zz][Ii][Pp]'))
    
    # Normaliza os caminhos para evitar confusão do Windows com duplicatas
    arquivos_unicos = list(set([os.path.abspath(f) for f in todos_arquivos]))
    arquivos_unicos.sort()
    
    df_list = []
    anos_processados = set() # "Lista negra" para evitar ler o mesmo ano 2x

    print(f"Buscando em: {pasta_base}")

    for caminho in arquivos_unicos:
        nome_arq = os.path.basename(caminho)
        # Regex para extrair o ano (ex: '2010') do nome do arquivo
        year_match = re.search(r'(\d{4})', nome_arq)
        year = year_match.group(1) if year_match else nome_arq
        
        # Se o ano já foi lido (ex: via ZIP), ignora o CSV solto do mesmo ano
        if year in anos_processados:
            continue
        
        try:
            # Lógica para extrair dados direto da memória se for ZIP
            if caminho.lower().endswith('.zip'):
                with zipfile.ZipFile(caminho, 'r') as z:
                    csv_interno = [f for f in z.namelist() if f.upper().endswith('.CSV')][0]
                    with z.open(csv_interno) as f:
                        df_temp = pd.read_csv(f, encoding='latin1', sep=';', skiprows=8)
            else:
                df_temp = pd.read_csv(caminho, encoding='latin1', sep=';', skiprows=8)
            
            df_temp['ano_dado'] = year
            df_list.append(df_temp)
            anos_processados.add(year)
            print(f"Lido com sucesso: {nome_arq} (Ano: {year})")
                
        except Exception as e:
            print(f"Erro ao processar {nome_arq}: {e}")
            
    if not df_list:
        raise ValueError("Nenhum dado encontrado! Verifique a pasta 'basededados'.")

    # Une todos os anos em um único DataFrame gigante
    return pd.concat(df_list, ignore_index=True)



def limpar_dados(df, colunas_alvo):
    """
    A Usina de Purificação:
    Trata erros de sensor, converte padrões brasileiros (vírgula) para 
    padrão internacional (ponto) e sincroniza data e hora em um índice real.
    """
    # Remove colunas fantasmas geradas por delimitadores extras no CSV
    if 'Unnamed: 19' in df.columns:
        df = df.drop(columns=['Unnamed: 19'])
    
    # Identifica colunas numéricas e converte vírgula para ponto (float)
    cols_num = [c for c in df.columns if c not in ['DATA (YYYY-MM-DD)', 'Data', 'HORA (UTC)', 'Hora UTC', 'ano_dado']]
    for col in cols_num:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

    # Substitui o código de erro do INMET (-9999) por NaN (Not a Number)
    df.replace(-9999.0, np.nan, inplace=True)
    
    # Lida com a variação de nomes de colunas do INMET ao longo dos anos
    col_d = 'DATA (YYYY-MM-DD)' if 'DATA (YYYY-MM-DD)' in df.columns else 'Data'
    col_h = 'HORA (UTC)' if 'HORA (UTC)' in df.columns else 'Hora UTC'
    
    # Converte para objeto de data oficial do Pandas
    df['DT_TMP'] = pd.to_datetime(df[col_d], errors='coerce')
    
    # Função interna para fundir Data e Hora em um único carimbo de tempo (Datetime)
    def _get_hour(row):
        try:
            h_s = str(row[col_h])
            # Trata horários no formato '1400' ou '14:00'
            h = int(h_s.split(':')[0]) if ':' in h_s else int(float(h_s)//100 if len(h_s)>2 else float(h_s))
            return row['DT_TMP'].replace(hour=h)
        except: return pd.NaT

    # Aplica a fusão e define o tempo como o novo 'RG' (índice) da tabela
    df['DATETIME'] = df.apply(_get_hour, axis=1)
    df = df.dropna(subset=['DATETIME']).set_index('DATETIME').sort_index()
    
    # Interpolação Linear: Preenche buracos de sensores com base nos valores vizinhos
    # Essencial para não quebrar a sequência da LSTM
    return df[colunas_alvo].interpolate(method='linear', limit_direction='both').fillna(0)