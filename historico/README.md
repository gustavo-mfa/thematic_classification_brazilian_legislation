# historico/ — as abordagens superadas

Cada pasta é uma iteração anterior do projeto, mantida porque o artigo
(Seção 2 e Figura 1) documenta as falhas como achados. Nenhuma delas é
necessária para rodar a pipeline atual (`../pipeline/`).

| Pasta | O que era | Por que foi superada |
|---|---|---|
| `tentativa1_rastrear_projeto_ate_lei/` | Partir das proposições da Câmara (tema curado) e rastreá-las até a lei gerada, para obter o texto integral. | O casamento projeto→lei via (sigla, número, ano) no Senado é não confiável, e a resolução do URN LexML devolve página de referências, não o texto. **Aviso: os scripts executam chamadas de rede no import** (sem guard `__main__`) e usam caminhos relativos ao cwd — rode a partir da raiz do repo, se precisar. |
| `tentativa2_lexml_texto_integral/` | Enumerar as leis direto no registro LexML/Senado e puxar o texto integral pelo Legin (~85% de cobertura). | Resolveu o texto, não o rótulo: a indexação da biblioteca do Senado é um vocabulário quase livre (2.000+ termos multirrótulo, metade com 1 ocorrência) — inutilizável como alvo de classificação. O código segue útil como fetcher de texto integral de leis. Caminhos relativos ao cwd (rodar da raiz). |
| `baseline_sem_curadoria/` | A primeira versão da abordagem atual (tema curado + ementa + ML), sem curadoria de dados. | Métricas infladas por 16,3 mil atos de outorga com texto de template e ~9,6 mil textos duplicados vazando entre treino e teste — exatamente os defeitos que a `pipeline/` corrige e quantifica. |
| `multitema_descartado/` | Tentativa de usar proposições multitema (não versionada — só existe no disco local). | Resultados fracos; classificação multirrótulo permanece como trabalho futuro no artigo. |
