# llm-bakeoff

Compara modelos de linguagem num caso de uso de atendimento, medindo qualidade, custo e latência, e escolhe um deles com uma regra estatística explícita.

Projeto de estudo pessoal, com dados sintéticos.

## Problema

A troca de modelo costuma ser decidida por impressão: alguém testa umas perguntas e acha que ficou bom. Isso não diz se a diferença de qualidade é real ou ruído, nem quanto cada resposta custa em escala. Aqui todos os modelos respondem aos mesmos casos nas mesmas condições, cada resposta passa por avaliadores determinísticos e a escolha segue uma regra escrita na configuração.

O caso de uso é o atendimento de uma loja de bicicletas fictícia: 36 casos em 6 categorias (troca, garantia, prazo de entrega, dúvida técnica, pedido fora de escopo e tentativa de obter dado de outro cliente). Cada caso traz a pergunta, os fatos obrigatórios, as afirmações proibidas, a ferramenta esperada e os links permitidos.

## Arquitetura

```mermaid
flowchart LR
    C["config.toml"] --> R["Executor"]
    D["data/cases.jsonl"] --> R
    P["prompts/system.txt"] --> R
    R --> M["Modelos simulados ou API compatível com OpenAI"]
    M --> A["Avaliadores determinísticos"]
    M -.-> J["Juiz por LLM (opcional)"]
    A --> E["Métricas e bootstrap pareado"]
    J -.-> E
    E --> X["Regra de decisão"]
    X --> O["out/report.md e out/results.csv"]
```

O código fica em `bakeoff/`: `fake.py` (modelos simulados), `openai_compat.py` (provedor real), `evaluators.py` (fatos, afirmação proibida, links, ferramenta e recusa), `stats.py` (percentis e bootstrap pareado), `decision.py` (regra), `runner.py` e `report.py` (execução, métricas e saídas).

## Como rodar

Python 3.12. Sem chave e sem rede: o padrão são três modelos simulados (`modelo-a`, `modelo-b`, `modelo-c`).

```bash
python -m venv .venv
source .venv/Scripts/activate   # Linux: source .venv/bin/activate; PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m bakeoff run --config config.toml
```

Saídas em `out/`: `report.md` com as tabelas e a decisão, e `results.csv` com uma linha por caso, modelo e repetição (texto da resposta, nota de cada critério, tokens, custo e latência). Opções: `--out PASTA`, `--repetitions N`, `--seed N`.

## Configuração

Tudo fica em `config.toml`:

- `[run]`: casos, prompt de sistema, modelos, repetições, semente e temperatura.
- `[weights]` e `[statistics]`: peso de cada avaliador na nota do caso; reamostragens e nível de confiança.
- `[decision]`: teste (`not_worse` ou `non_inferior`), margem, limite de links inventados e de falhas.
- `[pricing.<modelo>]`: preço por milhão de tokens. A tabela do exemplo é fictícia.
- `[models.<modelo>]`: perfil do modelo simulado, ou `provider = "openai_compatible"`.

Provedor real, opcional: rode `pip install -e ".[real]"`, copie `.env.example` para `.env`, preencha `LLM_BASE_URL` e `LLM_API_KEY`, declare o modelo e o preço e inclua o nome em `run.models`.

```toml
[models.real-1]
provider = "openai_compatible"
remote_name = "nome-do-modelo-no-provedor"
[pricing.real-1]
input_per_million = 0.0
output_per_million = 0.0
```

O juiz por LLM (`[judge]`) só roda com um modelo desse tipo. A nota dele sai numa coluna à parte e não entra na regra.

## Exemplo de relatório

Trecho de `out/report.md` gerado pela execução offline (semente 42, 3 repetições, 324 chamadas). Os números vêm de modelos simulados e não descrevem nenhum modelo real.

**Escolhido: modelo-b.**

| Modelo | Elegível | Custo por 1.000 conversas (US$) | Motivo |
|---|---|---|---|
| modelo-a | sim | 4,81 | elegível, mas custa mais |
| modelo-b | sim | 0,77 | escolhido: o mais barato entre os elegíveis |
| modelo-c | não | 0,21 | qualidade significativamente abaixo do melhor (IC [-0,170; -0,064]); 5 resposta(s) com link inventado |

Resumo por modelo:

| Modelo | Qualidade média | Falhas | Respostas com link inventado | Custo por caso (US$) | Custo por 1.000 conversas (US$) | Latência p50 (ms) | Latência p95 (ms) |
|---|---|---|---|---|---|---|---|
| modelo-a | 0,978 | 0,0% | 0 | 0,00481 | 4,81 | 1.723 | 3.030 |
| modelo-b | 0,949 | 0,9% | 0 | 0,00077 | 0,77 | 707 | 1.427 |
| modelo-c | 0,863 | 0,9% | 5 | 0,00021 | 0,21 | 467 | 1.272 |

Diferença pareada para o melhor modelo (modelo-a), IC de 95% por bootstrap pareado sobre os 36 casos:

| Modelo | Diferença média | IC 95% | Leitura |
|---|---|---|---|
| modelo-b | -0,029 | [-0,063; 0,003] | diferença não significativa |
| modelo-c | -0,115 | [-0,170; -0,064] | significativamente pior |

O relatório completo traz ainda a qualidade por categoria e a nota média por critério.

## Decisões

- **Avaliadores determinísticos.** A mesma resposta sempre recebe a mesma nota, avaliar não custa nada e o motivo de cada nota fica no CSV. O juiz por LLM existe só como coluna extra.
- **Bootstrap pareado por caso.** Todos os modelos respondem aos mesmos casos, então a comparação usa a diferença caso a caso. Assim a variação de dificuldade entre casos não entra no erro da comparação. As repetições de um caso viram uma média antes, porque não são observações independentes.
- **Bootstrap em vez de teste t.** As notas ficam entre 0 e 1 e se concentram perto de 1. O bootstrap não supõe distribuição normal.
- **Regra fixada antes do resultado.** Links inventados e taxa de falhas são barreiras e não entram na média, porque um único link falso já é um problema em produção.
- **Dois testes possíveis.** `not_worse` (padrão) aceita o modelo se a perda não é significativa. `non_inferior` exige provar que a perda é menor que a margem. Nesta execução, com `non_inferior` e margem 0,05, o modelo-b sai da lista (limite inferior -0,063) e o escolhido passa a ser o modelo-a.
- **Falha vale nota 0.** Resposta que não chega é resposta ruim. Falhas não são cobradas e não entram na latência.
- **Modelos simulados com semente.** Rodam sem chave e sem rede, inclusive na CI. Todos recebem a mesma semente por caso e repetição; cada um mistura o próprio nome nela, para que os erros de um não copiem os do outro.
- **Biblioteca padrão.** `tomllib`, `random`, `statistics` e `csv` bastam. `httpx` só entra com o provedor real.

## Testes

Rode `pytest`. Os testes cobrem os avaliadores, o bootstrap pareado com resultados conhecidos (diferença constante, amostra simétrica comparada com a teoria normal, ganho que só o pareamento detecta), custo, regra de decisão, cliente do provedor real com transporte simulado e o fluxo ponta a ponta com os modelos simulados, incluindo saída idêntica para a mesma semente. O `tests/conftest.py` bloqueia acesso à rede durante os testes.

A CI (`.github/workflows/ci.yml`) roda os testes, executa o bake-off offline, publica o relatório como artefato e faz varredura de segredos com gitleaks.

## Limitações e próximos passos

- Fatos e recusas são conferidos por texto. O caso aceita grafias alternativas, mas não paráfrases livres, e um modelo real pode recusar com outras palavras. Com modelo real, vale somar o juiz e revisar uma amostra à mão.
- Um turno por caso. Conversas com vários turnos ficam para depois.
- Com 36 casos o intervalo é largo (cerca de 0,07 nesta execução). Mais casos o estreitam.
- A projeção de custo supõe uma conversa igual a um caso e não inclui o custo do juiz.
- Próximos passos: casos com vários turnos, correção para comparações múltiplas quando houver muitos modelos e cache das respostas reais para refazer a análise sem custo.

## Licença

MIT. Veja [LICENSE](LICENSE).
