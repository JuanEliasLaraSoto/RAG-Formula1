# F1 RAG

Un RAG (Retrieval-Augmented Generation) de Formula 1 desde cero, en Python.
Hazle preguntas en lenguaje natural ("quien gano el mundial de 2026?",
"como funciona el DRS?") y responde basandose en su base de conocimiento.

## Como funciona

```
pregunta ──> recuperacion (BM25 o embeddings) ──> fragmentos relevantes ──> respuesta
                                                                              │
                                                    con OPENAI_API_KEY: GPT redacta la respuesta
                                                    sin clave: respuesta extractiva (sin LLM)
```

1. **Base de conocimiento** (`data/*.jsonl`): un documento por linea,
   con `id`, `text` y `metadata`. `data/f1_data.jsonl` trae los datos reales
   de las temporadas 2021-2026 (pilotos, equipos, ganadores de cada carrera
   y clasificaciones) mas records historicos y reglas; `data/sample_data.jsonl`
   es una muestra ligera.
2. **Recuperacion** (`src/rag.py`): tres motores intercambiables.
   - **BM25** (por defecto): en Python puro, sin dependencias. Normaliza
     tildes, maneja espanol e ingles, ignora las palabras de pregunta
     ("quien", "cuanto", "ha"...), entiende sinonimos del dominio
     ("mundial" ~ "campeonato" ~ "titulo", "escuderia" ~ "equipo",
     "GP" ~ "Grand Prix", "gano" ~ "victoria" ~ "triunfo") y conoce los
     apodos de los pilotos ("Checo" es Sergio Perez, "Magic" o "Nano" es
     Fernando Alonso, "Seb", "Schumi"...), asi una pregunta con
     el mote recupera los documentos de su piloto. Los nombres ambiguos
     no se fuerzan: "Kimi" puede ser Raikkonen o Andrea Kimi Antonelli,
     y como el nombre ya esta en las fichas, la temporada de la consulta
     los desempata. Si la
     pregunta menciona un ano, da prioridad a los documentos de esa
     temporada, y entiende la actualidad: "ultimo", "reciente", "actual"
     o "vigente" sin ano se leen como la temporada mas reciente de los
     datos, y "la ultima carrera" es la de fecha mas reciente entre las
     que encajan con la pregunta ("la ultima victoria de Hamilton" es su
     ultima carrera ganada, no la ultima del calendario). Como los datos
     son una foto y pueden ir por detras del calendario real, las
     respuestas de actualidad declaran su cobertura: "(Datos indexados
     hasta el <ultima carrera>, <fecha>.)". Las preguntas de recuento
     ("cuantas carreras gano Verstappen en 2026", "cuantas victorias
     tiene McLaren en 2025") se responden con el numero calculado de las
     carreras del corpus, con la lista de grandes premios si son pocas;
     sin ano, el recuento abarca todas las temporadas de los datos y lo
     dice. Si la pregunta restringe un constructor ("cuantas carreras
     gano Hamilton con Ferrari"), solo cuenta las victorias ganadas con
     ese equipo y lo dice en la frase; con dos constructores en la
     misma pregunta no se fuerza el recuento. Si el ano pedido no tiene
     carreras indexadas, la respuesta lo
     dice como ausencia de datos (y hasta que temporada llega la base),
     no como un cero: el cero se reserva para temporadas cubiertas. Y si
     el recuento toca la ultima temporada del corpus, que puede ir
     incompleta, declara su cobertura aunque la pregunta no hable de
     actualidad. Las preguntas de puntos y posicion ("cuantos puntos
     tiene Norris", "en que posicion va Verstappen en 2026") se
     responden igual de calculadas, leyendo la clasificacion indexada:
     sin ano se usa la temporada mas reciente de los datos, una
     temporada sin clasificacion es ausencia de datos y la ultima
     temporada declara su cobertura. Lo mismo vale para los equipos,
     que leen la clasificacion de constructores indexada ("cuantos
     puntos tiene Mercedes", "en que posicion va Ferrari en 2026").
     Las comparaciones cara a cara ("quien va por delante, Norris o
     Verstappen, en 2026", "quien quedo mejor, Ferrari o McLaren")
     tambien se calculan: leen la clasificacion de la temporada pedida
     (o la mas reciente de los datos, declarandolo) y dicen quien va o
     quedo por delante y con que ventaja de puntos. Hacen falta
     exactamente dos menciones con referente: un nombre completo o un
     apellido manda sobre un token suelto ("Kimi Antonelli" es
     Antonelli, no Raikkonen) y la temporada solo desempata menciones
     incompletas como "Kimi" a secas. Si el referente nombrado no
     tiene clasificacion en la temporada pedida, la respuesta lo
     declara como ausencia de datos, sin cambiarlo por otro nombre
     parecido ni forzar la comparacion.
     La version sin temporada de esa comparacion tambien se calcula:
     "quien ha ganado mas carreras, Verstappen o Norris" cuenta las
     victorias de cada uno en todas las temporadas indexadas y dice
     quien va por delante, con el rango de temporadas de la base y
     hasta que carrera llegan los datos. Vale para pilotos y equipos.
     Si la pregunta restringe un constructor ("quien ha ganado mas
     carreras con Ferrari, Hamilton o Alonso"), solo cuenta las
     victorias ganadas con ese equipo y lo dice en la frase; con dos
     constructores en una comparativa de pilotos no se reparte en
     silencio. Con un ano, con una carrera concreta o con palabras de
     actualidad ("esta temporada") la pregunta vuelve a su camino
     normal: la comparativa historica no elige un periodo en silencio.
     Sin dos referentes inequivocos no se responde: "Kimi" a secas vale
     para dos pilotos y no se fuerza, y una comparativa de equipos no
     deja fuera a los pilotos mencionados ("quien ha ganado mas,
     McLaren o Norris" no se calcula).
     Y la mejor (o peor) temporada de un piloto o equipo ("cual fue la
     mejor temporada de Verstappen", "la peor temporada de Ferrari")
     se calcula leyendo todas sus clasificaciones de la base: por
     defecto gana la de mas puntos (desempatan las victorias), y si la
     pregunta pide otra metrica admitida se ordena por ella y se dice
     ("temporada con mas victorias de Ocon" -> la de 2021, aunque en
     puntos fue mejor la de 2022). Una metrica pedida que no se puede
     calcular (podios, poles...) no se sustituye por puntos: la
     respuesta declara por que metricas si se puede ordenar. La
     respuesta siempre declara el rango de temporadas indexadas,
     porque la base no cubre toda la historia de la F1. Con una sola
     temporada indexada lo dice, y si el ultimo ano va en curso,
     declara hasta que carrera llegan los datos.
     Las rachas tambien se calculan: "cual es la mayor racha de
     victorias de Verstappen" recorre las carreras en orden y cuenta
     las ganadas seguidas por ese piloto o equipo (con un ano, solo esa
     temporada), y "que racha lleva X" responde la racha viva al final
     de los datos, aunque sea cero, diciendo quien gano la ultima
     carrera indexada. Solo se unen victorias en rondas consecutivas;
     entre temporadas, solo si consta la ultima ronda de un ano y la
     primera del siguiente. Un hueco no cuenta como derrota: se avisa
     y solo se afirma el tramo confirmado. Sin resultados utilizables
     no se puede calcular una racha.
     La respuesta calculada es por temporada: una carrera concreta
     ("en que posicion quedo Norris en el GP de Las Vegas") o varios
     anos a la vez no se calculan y siguen el camino normal de
     busqueda. El calendario tambien se responde calculado: "cuando
     fue el GP de Las Vegas [en 2025]" da la fecha de la edicion (con
     el ganador; valen nombres en espanol: "GP de Espana", "Abu Dabi",
     "Bahrein"...), "cuantas carreras hay en 2026" cuenta las carreras
     indexadas de la temporada declarando hasta cual llegan los datos,
     y "cuando es la proxima carrera" responde con honestidad: los
     datos son de carreras ya disputadas, asi que dice hasta donde
     llega la base. Un ano pedido sin esa carrera indexada es ausencia
     en los datos, nunca una fecha inventada. Y el calendario solo
     responde cuando la pregunta es de carrera: "cuando se proclamo
     campeon Antonelli" sigue el camino normal de busqueda, que es
     donde esta el fechado del titulo.
     Los podios tambien se responden calculados, con el dato verificado
     en la fuente: "quien subio al podio en el GP de Hungria de 2021"
     da las tres primeras posiciones con su equipo, y "cuantos podios
     tiene Verstappen [en 2026]" cuenta los podios del piloto o del
     equipo diciendo cuantas carreras del alcance no tienen podio
     verificado. El podio se guarda en el metadata de cada carrera y
     `src/add_podiums.py` lo descarga de la misma API con la que se
     construyo la base: solo lo escribe cuando la carrera y el ganador
     coinciden con la ficha, asi que una carrera que no cuadra se queda
     sin podio y la respuesta lo declara en vez de inventarlo.
     Ademas, el top-k es variado por construccion: como mucho
     2 documentos del mismo tipo y temporada, para que una consulta amplia
     no devuelva la misma plantilla repetida (`RAG_DIVERSIFY=off` o
     `--no-diversify` lo desactivan).
   - **Embeddings** (`RAG_RETRIEVER=embeddings`): vectores de OpenAI con
     similitud de coseno; captura sinonimos y parafrasis que BM25 no ve.
     Los vectores se guardan en un cache local (`data/*.embeddings.json`),
     asi que solo se calculan una vez por documento; al editar o anadir
     documentos solo se recalculan los nuevos (`RAG_EMBEDDING_CACHE=off`
     lo desactiva).
   - **Hibrido** (`RAG_RETRIEVER=hybrid`): fusiona BM25 y embeddings con
     RRF (reciprocal rank fusion), asi combina la precision de los terminos
     exactos con los sinonimos de los vectores, sin calibrar puntuaciones.
3. **Generacion** (`src/rag.py`): si defines `OPENAI_API_KEY`, un LLM redacta
   la respuesta usando SOLO el contexto recuperado (con instruccion de no
   inventar) y cita de que fragmento sale cada dato (`[Fragmento N]`,
   identificado por el id de su documento). Sin clave, la respuesta
   extractiva tambien indica la fuente de cada fragmento.
4. **Datos reales** (`src/data_ingest.py`): descarga pilotos, equipos,
   carreras y clasificaciones de cualquier temporada desde la
   [API Jolpica](https://api.jolpi.ca/ergast/) (sucesora de Ergast, gratuita).
   Una temporada en curso se describe como liderazgo con fecha y carrera
   de referencia, nunca con resultados finales; un titulo decidido antes
   de tiempo si se afirma, y se fecha en la primera ronda en la que la
   ventaja fue matematicamente inalcanzable (no en la ultima jugada).
5. **API REST** (`src/api.py`): sirve el RAG con FastAPI (`POST /ask`,
   `GET /health`, Swagger en `/docs`).

## Inicio rapido

```bash
git clone https://github.com/JuanEliasLaraSoto/RAG-Formula1.git
cd RAG-Formula1

# Funciona sin instalar nada (Python 3.10+):
python src/ask.py "quien es el piloto con mas victorias?"
python src/ask.py "quien gano el mundial de 2026?"
python src/ask.py          # modo interactivo
```

Usa `--sources` para ver los fragmentos que recupero el RAG junto a la
respuesta, sin cambiar a JSON:

```bash
python src/ask.py --sources --top-k 3 "quien gano el GP de Hungria de 2021?"
```

Cada fragmento lleva su numero e ID del corpus. La lista muestra los
resultados de busqueda, no solo las fuentes citadas en la respuesta ni
todas las fichas usadas para un calculo. Tambien funciona en modo
interactivo; para salida estructurada, usa `--json` en su lugar.

## Con datos reales de otra temporada

```bash
pip install requests
python src/data_ingest.py --season 2010 --output data/f1_2010.jsonl
python src/ask.py --data data/f1_2010.jsonl "quien gano el campeonato?"
```

## Con generacion LLM y embeddings (opcional)

```bash
pip install openai
cp .env.example .env   # edita y pega tu OPENAI_API_KEY
python src/ask.py "resume el palmares de Fernando Alonso"
python src/ask.py --retriever embeddings "que piloto ha ganado mas titulos?"
python src/ask.py --retriever hybrid "quien es el maximo ganador de la F1?"
```

## API REST (opcional)

```bash
pip install fastapi uvicorn
uvicorn src.api:app --reload
# POST http://127.0.0.1:8000/ask  {"question": "quien gano en Monaco 2024?"}
# Documentacion interactiva en http://127.0.0.1:8000/docs
```

## Pruebas

```bash
python tests/test_rag.py
python tests/test_data_ingest.py
python tests/test_evaluate.py
```

Los tests corren solos en cada push con GitHub Actions
(`.github/workflows/tests.yml`, Python 3.10 y 3.12).

## Evaluacion del recuperador

`src/evaluate.py` mide la calidad de la recuperacion contra un conjunto de
preguntas de referencia (`data/eval_questions.json`, cada una con los ids de
documentos que la responden): informa de hit@1, hit@k y MRR, y marca las
preguntas que fallan. Sirve para comprobar que un cambio en el recuperador
no rompe nada (referencia actual: hit@1 100%, hit@5 100%, MRR 1.000).

```bash
python src/evaluate.py                     # corpus real, BM25
python src/evaluate.py --retriever hybrid  # requiere OPENAI_API_KEY
python src/evaluate.py --fail-under 0.7    # falla si hit@1 < 70%
```


Para probar mas formulaciones sin cambiar la referencia de 10 preguntas:

```bash
python src/evaluate.py --questions data/eval_questions_extended.json
```

Este conjunto adicional incluye 12 preguntas en espanol sobre carreras,
clasificaciones, reglamento, circuitos e historia. Mide la busqueda de
fuentes, no la exactitud de la respuesta final. En BM25 y con este corpus,
12 de 12 dan con el documento correcto en primer lugar, frente a 10 de
12 antes de aplicar los alias de Grandes Premios a la busqueda. Por
ejemplo, "GP de Hungria" y "GP de Singapur" recuperan las fichas que
usan sus nombres en ingles. Un lugar mencionado sin un GP explicito,
o un alias que identifica varias carreras, no activa esa expansion.

## Estructura

```
RAG-Formula1/
├── data/
│   ├── f1_data.jsonl        # temporadas 2021-2026 + historia y reglas
│   ├── sample_data.jsonl    # muestra ligera
│   └── eval_questions.json  # preguntas de referencia para evaluar
├── .github/workflows/
│   └── tests.yml            # CI: tests en cada push (GitHub Actions)
├── src/
│   ├── rag.py               # indices BM25 y embeddings (con cache) + pipeline RAG
│   ├── ask.py               # CLI
│   ├── evaluate.py          # evaluacion del recuperador (hit@k, MRR)
│   ├── api.py               # API REST con FastAPI
│   ├── data_ingest.py       # descarga de la API Jolpica
│   └── add_podiums.py       # podios verificados en la API, al metadata
└── tests/
    ├── test_rag.py
    ├── test_data_ingest.py
    └── test_evaluate.py
```

## Siguientes pasos (ideas para extenderlo)

- Indexar noticias y cronicas de carreras, no solo resultados.
- Mover el cache de embeddings a una base vectorial (FAISS/Chroma) si la base crece mucho.
