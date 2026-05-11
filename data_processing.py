import pandas as pd
import numpy as np
import glob
import os
import re
import zipfile

def carregar_dados_inmet(pasta_base):
    """Lê arquivos da pasta garantindo que não haja duplicatas."""
    # Pega tudo que é CSV ou ZIP de uma vez só
    todos_arquivos = glob.glob(os.path.join(pasta_base, '*.[Cc][Ss][Vv]')) + \
                     glob.glob(os.path.join(pasta_base, '*.[Zz][Ii][Pp]'))
    
    # Remove duplicatas de caminho (caso o glob tenha se confundido no Windows)
    arquivos_unicos = list(set([os.path.abspath(f) for f in todos_arquivos]))
    arquivos_unicos.sort()
    
    df_list = []
    anos_processados = set() # Para evitar ler 2000.csv e 2000.zip ao mesmo tempo

    print(f"Buscando em: {pasta_base}")

    for caminho in arquivos_unicos:
        nome_arq = os.path.basename(caminho)
        # Extrai o ano (ex: 2000)
        year_match = re.search(r'(\d{4})', nome_arq)
        year = year_match.group(1) if year_match else nome_arq
        
        # Se já processamos esse ano, pula para o próximo arquivo
        if year in anos_processados:
            continue
        
        try:
            if caminho.lower().endswith('.zip'):
                with zipfile.ZipFile(caminho, 'r') as z:
                    csv_interno = [f for f in z.namelist() if f.upper().endswith('.CSV')][0]
                    with z.open(csv_interno) as f:
                        df_temp = pd.read_csv(f, encoding='latin1', sep=';', skiprows=8)
            else:
                df_temp = pd.read_csv(caminho, encoding='latin1', sep=';', skiprows=8)
            
            df_temp['ano_dado'] = year
            df_list.append(df_temp)
            anos_processados.add(year) # Marca este ano como concluído
            print(f"Lido com sucesso: {nome_arq} (Ano: {year})")
                
        except Exception as e:
            print(f"Erro ao processar {nome_arq}: {e}")
            
    if not df_list:
        raise ValueError("Nenhum dado encontrado! Verifique a pasta 'basededados'.")

    return pd.concat(df_list, ignore_index=True)
    # Procura tanto por .zip quanto por .csv (maiúsculos ou minúsculos)
    extensoes = ['*.zip', '*.ZIP', '*.csv', '*.CSV']
    arquivos = []
    for ext in extensoes:
        arquivos.extend(glob.glob(os.path.join(pasta_base, ext)))
    
    arquivos.sort()
    df_list = []
    
    print(f"Buscando em: {pasta_base}")
    print(f"Total de arquivos encontrados: {len(arquivos)}")

    for caminho in arquivos:
        nome_arq = os.path.basename(caminho)
        # Tenta pegar o ano no nome do arquivo
        year_match = re.search(r'(\d{4})', nome_arq)
        year = year_match.group(1) if year_match else 'N/A'
        
        try:
            if caminho.lower().endswith('.zip'):
                with zipfile.ZipFile(caminho, 'r') as z:
                    csv_interno = [f for f in z.namelist() if f.upper().endswith('.CSV')][0]
                    with z.open(csv_interno) as f:
                        df_temp = pd.read_csv(f, encoding='latin1', sep=';', skiprows=8)
            else:
                df_temp = pd.read_csv(caminho, encoding='latin1', sep=';', skiprows=8)
            
            df_temp['ano_dado'] = year
            df_list.append(df_temp)
            print(f"Lido: {nome_arq}")
        except Exception as e:
            print(f"Erro em {nome_arq}: {e}")
            
    if not df_list:
        raise ValueError("Nenhum dado encontrado! Verifique a pasta 'basededados'.")

    return pd.concat(df_list, ignore_index=True)

def limpar_dados(df, colunas_alvo):
    if 'Unnamed: 19' in df.columns:
        df = df.drop(columns=['Unnamed: 19'])
    
    cols_num = [c for c in df.columns if c not in ['DATA (YYYY-MM-DD)', 'Data', 'HORA (UTC)', 'Hora UTC', 'ano_dado']]
    for col in cols_num:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', '.'), errors='coerce')

    df.replace(-9999.0, np.nan, inplace=True)
    col_d = 'DATA (YYYY-MM-DD)' if 'DATA (YYYY-MM-DD)' in df.columns else 'Data'
    col_h = 'HORA (UTC)' if 'HORA (UTC)' in df.columns else 'Hora UTC'
    
    df['DT_TMP'] = pd.to_datetime(df[col_d], errors='coerce')
    def _get_hour(row):
        try:
            h_s = str(row[col_h])
            h = int(h_s.split(':')[0]) if ':' in h_s else int(float(h_s)//100 if len(h_s)>2 else float(h_s))
            return row['DT_TMP'].replace(hour=h)
        except: return pd.NaT

    df['DATETIME'] = df.apply(_get_hour, axis=1)
    df = df.dropna(subset=['DATETIME']).set_index('DATETIME').sort_index()
    return df[colunas_alvo].interpolate(method='linear', limit_direction='both').fillna(0)