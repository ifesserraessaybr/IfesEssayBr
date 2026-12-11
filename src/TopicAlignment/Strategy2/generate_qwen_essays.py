import os
import re
import time
import random
import json
import requests
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# CONFIGURAÇÕES

# Encontra a raiz do repositório (ajuste o parents[3] se salvar o arquivo em outra profundidade)
BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
MODEL_NAME = "qwen2.5:14b"  # Equivalente GGUF 4-bit (Q4_K_M) do Qwen2.5-14B-Instruct

# Tenta ler os caminhos do config.json; se não existirem as chaves do Qwen, usa o padrão local do repositório
ARQUIVO_CONFIG = BASE_DIR / "config.json"
CONFIG = {}
if ARQUIVO_CONFIG.exists():
    with ARQUIVO_CONFIG.open("r", encoding="utf-8") as arq:
        CONFIG = json.load(arq)

PASTA_ENTRADA = Path(
    BASE_DIR / CONFIG.get(
        "strategy 1 - generate_qwen_essays - in",
        "dataset/TopicAlignment/json_dataset/gpt4TurboOneshot"
    )
).resolve()

PASTA_SAIDA = Path(
    BASE_DIR / CONFIG.get(
        "strategy 1 - generate_qwen_essays - out",
        "dataset/TopicAlignment/Strategy1/synthetic_essays/qwen_essays"
    )
).resolve()

# Se você copiar as pastas das 53 redações já geradas no Drive para PASTA_SAIDA,
# deixe INICIO = 0 que o script pula automaticamente tudo o que já existe sem repetir.
INICIO = 0

# ============================================================
# VERIFICAÇÃO DO OLLAMA
# ============================================================
def verificar_ollama():
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=5)
        resp.raise_for_status()
        modelos = [m.get("name", "") for m in resp.json().get("models", [])]
        if not any(m.startswith(MODEL_NAME) for m in modelos):
            raise RuntimeError(
                f"Modelo '{MODEL_NAME}' não encontrado no Ollama.\n"
                f"Rode no terminal: ollama pull {MODEL_NAME}"
            )
        print(f"✅ Ollama ativo e modelo '{MODEL_NAME}' pronto!")
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Não foi possível conectar ao Ollama em http://localhost:11434.\n"
            "Abra o aplicativo Ollama (ou rode 'ollama serve' em outro terminal) antes de iniciar."
        )

# ============================================================
# NÍVEIS DE NOTA E PROMPTS (mantidos do Colab)
# ============================================================
NIVEL_PROMPT = {
    "low_score": {
        "descricao": "nota abaixo de 450 pontos",
        "instrucao": """Você é um estudante com grandes dificuldades em redação.
Escreva uma redação dissertativo-argumentativa sobre o tema indicado, cometendo muitos erros:
- erros frequentes de ortografia, concordância, regência e pontuação;
- vocabulário limitado e informal;
- argumentação confusa, com contradições e fugas parciais do tema;
- estrutura textual muito deficiente (parágrafos mal divididos, ausência de introdução/conclusão claras);
- desrespeito à norma culta da língua portuguesa;
- extensão inferior a 15 linhas ou muito superior, sem controle.
Produza um texto que nitidamente receberia nota baixa (abaixo de 450) no ENEM."""
    },
    "medium_score": {
        "descricao": "nota entre 450 e 650 pontos",
        "instrucao": """Você é um estudante de desempenho mediano em redação.
Escreva uma redação dissertativo-argumentativa razoável sobre o tema indicado:
- apresente alguns erros gramaticais ou de pontuação, mas sem comprometer totalmente a compreensão;
- utilize vocabulário simples e alguns chavões;
- argumentação previsível, mas ainda dentro do tema;
- estrutura básica (introdução, desenvolvimento e conclusão), embora com pequenas falhas de coesão;
- a redação deve aparentar uma nota entre 450 e 650 pontos."""
    },
    "high_score": {
        "descricao": "nota entre 650 e 700 pontos",
        "instrucao": """Você é um estudante com boa proficiência em redação.
Escreva uma redação dissertativo-argumentativa de qualidade sobre o tema indicado:
- bom domínio da norma culta, com poucos desvios;
- repertório sociocultural pertinente (citações, alusões históricas, dados);
- argumentação consistente e bem organizada;
- proposta de intervenção clara, ainda que genérica;
- o texto deve refletir uma nota entre 650 e 700 pontos (acima da média, mas não excepcional)."""
    }
}

def extrair_comando(conteudo):
    for chave in ['comandoTematicoOriginal', 'comando_tematico']:
        if chave in conteudo:
            valor = conteudo[chave]
            if isinstance(valor, dict):
                texto = ' '.join(valor.values())
                if len(texto) > 10:
                    return texto
            if isinstance(valor, str) and len(valor) > 10:
                return valor
    if 'titulo' in conteudo and isinstance(conteudo['titulo'], str) and len(conteudo['titulo']) > 10:
        return conteudo['titulo']
    for k, v in conteudo.items():
        if isinstance(v, str) and len(v) > 20 and k != 'prompt':
            return v
    return None

def gerar_redacao(comando, nivel, max_new_tokens=900):
    if nivel not in NIVEL_PROMPT:
        raise ValueError("Nível inválido")

    temp_map = {
        "low_score": 0.9,
        "medium_score": 0.8,
        "high_score": 0.7,
    }
    temperature = temp_map[nivel]
    seed = random.randint(0, 2**31 - 1)

    instrucao = NIVEL_PROMPT[nivel]["instrucao"]
    prompt = f"""{instrucao}

Tema: {comando}

Escreva a redação completa, em português, sem incluir indicações como "tópico frasal", "Introdução:" ou asteriscos. Apenas o texto da redação."""

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "15m",  # Mantém o modelo carregado entre chamadas
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "repeat_penalty": 1.2,
            "num_predict": max_new_tokens,
            "num_ctx": 2048,  # Otimizado para economizar VRAM na GTX 1080 (8 GB)
            "seed": seed
        }
    }

    for tentativa in range(3):
        try:
            # Timeout alto (600s) porque o offload parcial para RAM na GTX 1080 leva ~1-3 min por texto
            resp = requests.post(OLLAMA_URL, json=payload, timeout=600)
            resp.raise_for_status()
            redacao = resp.json().get("message", {}).get("content", "").strip()
            redacao = re.sub(r'[^\x00-\x7FáàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ.,;:!?\-\s\n]', '', redacao)
            if redacao and len(redacao) >= 50:
                return redacao
            print(f" [Aviso: saída curta na tentativa {tentativa + 1}]", end="")
        except Exception as e:
            print(f" [Erro Ollama tentativa {tentativa + 1}: {e}]", end="")
            time.sleep(5)

    return "[ERRO de geração]"

# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================
def main():
    print(f"📁 Entrada: {PASTA_ENTRADA}")
    print(f"📁 Saída:   {PASTA_SAIDA}")

    if not PASTA_ENTRADA.exists():
        raise FileNotFoundError(f"Pasta de entrada não encontrada: {PASTA_ENTRADA}")

    verificar_ollama()

    for nivel in NIVEL_PROMPT.keys():
        os.makedirs(PASTA_SAIDA / nivel, exist_ok=True)

    arquivos = []
    for nome in sorted(os.listdir(PASTA_ENTRADA)):
        if nome.endswith('.json'):
            caminho = PASTA_ENTRADA / nome
            try:
                with open(caminho, 'r', encoding='utf-8') as f:
                    conteudo = json.load(f)
                arquivos.append({'arquivo': nome, 'conteudo': conteudo})
            except json.JSONDecodeError as e:
                print(f"⚠️ Arquivo ignorado (JSON inválido): {nome} → {e}")
            except Exception as e:
                print(f"⚠️ Erro ao ler {nome}: {e}")

    print(f"📂 {len(arquivos)} arquivos válidos encontrados.\n")

    for idx, item in enumerate(arquivos[INICIO:], start=INICIO):
        print(f"[{idx+1}/{len(arquivos)}] Tema: {item['arquivo']}")
        comando = extrair_comando(item['conteudo'])
        if not comando:
            print("  ⚠️ Comando não encontrado. Pulando.")
            continue

        print(f"  Comando (150 chars): {comando[:150]}...")
        base = os.path.splitext(item['arquivo'])[0]

        for nivel in NIVEL_PROMPT.keys():
            pasta_nivel = PASTA_SAIDA / nivel

            # Verifica se já existe redação válida gerada para este tema e nível
            existentes = list(pasta_nivel.glob(f"{base}_{nivel}_*.json"))
            ja_gerado = False
            for arq_existente in existentes:
                try:
                    with open(arq_existente, 'r', encoding='utf-8') as f:
                        dados_salvos = json.load(f)
                    if dados_salvos.get("redacao") and dados_salvos.get("redacao") != "[ERRO de geração]":
                        ja_gerado = True
                        break
                    else:
                        arq_existente.unlink(missing_ok=True)
                        arq_existente.with_suffix(".txt").unlink(missing_ok=True)
                except Exception:
                    arq_existente.unlink(missing_ok=True)
                    arq_existente.with_suffix(".txt").unlink(missing_ok=True)

            if ja_gerado:
                print(f"    ⏭️ nível '{nivel}' já gerado. Pulando.")
                continue

            print(f"    → gerando nível '{nivel}' ...", end=" ", flush=True)
            inicio = time.time()
            redacao = gerar_redacao(comando, nivel)
            tempo = time.time() - inicio
            print(f"{len(redacao)} caracteres em {tempo:.1f}s")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            nome_base = f"{base}_{nivel}_{timestamp}"

            with open(pasta_nivel / f"{nome_base}.json", 'w', encoding='utf-8') as f:
                json.dump({
                    "original": item['arquivo'],
                    "comando": comando,
                    "nivel": nivel,
                    "nota_simulada": NIVEL_PROMPT[nivel]["descricao"],
                    "redacao": redacao,
                    "modelo": MODEL_NAME,
                    "tempo": tempo
                }, f, ensure_ascii=False, indent=2)

            with open(pasta_nivel / f"{nome_base}.txt", 'w', encoding='utf-8') as f:
                f.write(redacao)

    print("\n✅ Todas as redações foram geradas e organizadas por nível!")

if __name__ == "__main__":
    main()