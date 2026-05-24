import pandas as pd
import numpy as np
import glob
import os
import re
import zipfile

def carregar_dados_inmet(pasta_base):
    """Lê todos os arquivos da pasta sem aplicar transformações destrutivas."""
    todos_arquivos = glob.glob(os.path.join(pasta_base, '*.[Cc][Ss][Vv]')) + \
                     glob.glob(os.path.join(pasta_base, '*.[Zz][Ii][Pp]'))
    
    arquivos_unicos = list(set([os.path.abspath(f) for f in todos_arquivos]))
    arquivos_unicos.sort()
    
    df_list = []
    anos_processados = set() 

    print(f"Buscando dados em: {pasta_base}")

    for caminho in arquivos_unicos:
        nome_arq = os.path.basename(caminho)
        year_match = re.search(r'(\d{4})', nome_arq)
        year = year_match.group(1) if year_match else nome_arq
        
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
            anos_processados.add(year)
            print(f"Lido com sucesso: {nome_arq} (Ano: {year})")
                
        except Exception as e:
            print(f"Erro ao processar {nome_arq}: {e}")
            
    if not df_list:
        raise ValueError("Nenhum dado encontrado! Verifique a pasta 'basededados'.")

    return pd.concat(df_list, ignore_index=True)


def limpar_dados(df, colunas_alvo=None):
    """
    Une as colunas duplicadas causadas pela codificação antes de mapear os alvos.
    Mantém compatibilidade com o pipeline original da main.
    """
    df = df.copy()
    
    if 'Unnamed: 19' in df.columns:
        df = df.drop(columns=['Unnamed: 19'])
        
    # Localiza colunas de data e hora independente de caracteres especiais
    col_d = [c for c in df.columns if 'DATA' in str(c).upper()][0]
    col_h = [c for c in df.columns if 'HORA' in str(c).upper()][0]
    
    # Processa índice temporal
    df['DT_TMP'] = pd.to_datetime(df[col_d], errors='coerce')
    
    def _get_hour(row):
        try:
            h_s = str(row[col_h]).strip()
            if ':' in h_s:
                h = int(h_s.split(':')[0])
            else:
                val = int(float(h_s))
                h = val // 100 if val >= 100 else val
            return row['DT_TMP'].replace(hour=h)
        except: 
            return pd.NaT

    df['DATETIME'] = df.apply(_get_hour, axis=1)
    df = df.dropna(subset=['DATETIME']).set_index('DATETIME').sort_index()

    # Se a main forneceu a lista exata de colunas do modelo antigo
    if colunas_alvo is not None:
        df_saida = pd.DataFrame(index=df.index)
        
        # Radicais das 9 colunas originais para busca por proximidade
        radicais = [
            ('PRECIPIT', 'PRECIPITAÇÃO TOTAL, HORÁRIO (mm)'),
            ('AO NIVEL DA ESTACAO', 'PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (mB)'),
            ('MAX.NA HORA ANT', 'PRESSÃO ATMOSFERICA MAX.NA HORA ANT. (AUT) (mB)'),
            ('MIN. NA HORA ANT', 'PRESSÃO ATMOSFERICA MIN. NA HORA ANT. (AUT) (mB)'),
            ('BULBO SECO', 'TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)'),
            ('MÁXIMA NA HORA ANT', 'TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C)'),
            ('MÍNIMA NA HORA ANT', 'TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C)'),
            ('UMIDADE RELATIVA DO AR', 'UMIDADE RELATIVA DO AR, HORARIA (%)'),
            ('RADIACAO', 'RADIACAO GLOBAL (KJ/m²)')
        ]
        
        for radical, nome_original_main in radicais:
            # Encontra todas as colunas reais que casam com o radical (ex: normal e corrompida)
            cols_correspondentes = [c for c in df.columns if radical in str(c).upper() or radical.replace('Ç', 'ï¿½').replace('Ã', 'ï¿½').replace('Ó', 'ï¿½').replace('Á', 'ï¿½') in str(c).upper()]
            
            if cols_correspondentes:
                # Junta as colunas duplicadas pegando o primeiro valor válido
                serie_unificada = df[cols_correspondentes].bfill(axis=1).iloc[:, 0].astype(str)
                serie_limpa = serie_unificada.str.replace(',', '.')
                df_saida[nome_original_main] = pd.to_numeric(serie_limpa, errors='coerce')
            else:
                df_saida[nome_original_main] = 0.0
                
        df_saida.replace(-9999.0, np.nan, inplace=True)
        return df_saida[colunas_alvo].interpolate(method='linear', limit_direction='both').fillna(0)

    # Fallback caso a lista não seja enviada
    df_num = df.select_dtypes(include=[np.number]).copy()
    return df_num.interpolate(method='linear', limit_direction='both').fillna(0)