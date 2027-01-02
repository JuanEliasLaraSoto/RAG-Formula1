"""Pruebas basicas del pipeline RAG. Ejecutar: python tests/test_rag.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag import F1Rag, TfidfIndex, Document, tokenize  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "sample_data.jsonl"


def test_tokenize():
    tokens = tokenize("¿Quién ganó el Mundial de 2024?")
    assert "gano" in tokens and "2024" in tokens
    assert "el" not in tokens and "de" not in tokens


def test_retrieval_champion():
    rag = F1Rag(DATA)
    results = rag.index.search("quien gano el campeonato de pilotos 2024", top_k=1)
    assert results, "sin resultados"
    assert "Verstappen" in results[0][0].text


def test_retrieval_rules():
    rag = F1Rag(DATA)
    results = rag.index.search("cuantos puntos da ganar una carrera", top_k=1)
    assert results and "25" in results[0][0].text


def test_ask_structure():
    rag = F1Rag(DATA)
    out = rag.ask("que es el DRS")
    assert "answer" in out and "sources" in out
    assert any("DRS" in s["text"] for s in out["sources"])


def test_empty_query():
    index = TfidfIndex([Document(id="x", text="prueba")])
    assert index.search("el la de") == []


def test_embeddings_index_sin_red():
    # Funcion de embedding falsa e inyectable: bolsa de palabras normalizada,
    # suficiente para comprobar el pipeline de vectores sin llamar a OpenAI.
    import math
    from rag import EmbeddingIndex

    def fake_embed(texts):
        vectores = []
        for t in texts:
            toks = tokenize(t)
            v = [0.0] * 8
            for tok in toks:
                v[__import__("zlib").crc32(tok.encode()) % 8] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            vectores.append([x / n for x in v])
        return vectores

    docs = [Document(id="a", text="Verstappen gano el campeonato 2023"),
            Document(id="b", text="El DRS permite adelantar abriendo el aleron")]
    index = EmbeddingIndex(docs, embed_fn=fake_embed)
    results = index.search("quien gano el campeonato 2023", top_k=1)
    assert results and results[0][0].id == "a"
    assert index.search("", top_k=1) == []


def _fake_embed_contador():
    """Embedding falso e inyectable que cuenta llamadas, para probar el cache."""
    import math

    def fake_embed(texts):
        fake_embed.llamadas += len(texts)
        vectores = []
        for t in texts:
            v = [0.0] * 8
            for tok in tokenize(t):
                v[__import__("zlib").crc32(tok.encode()) % 8] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            vectores.append([x / n for x in v])
        return vectores

    fake_embed.llamadas = 0
    return fake_embed


def test_embeddings_cache_reusa_vectores():
    import tempfile
    from rag import EmbeddingIndex

    docs = [Document(id="a", text="Verstappen gano el campeonato 2023"),
            Document(id="b", text="El DRS permite adelantar abriendo el aleron")]
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "emb.json"
        fake = _fake_embed_contador()
        EmbeddingIndex(docs, embed_fn=fake, cache_path=cache)
        assert fake.llamadas == 2
        assert cache.exists()
        # Segunda carga con el mismo cache: no recalcula nada.
        fake2 = _fake_embed_contador()
        index2 = EmbeddingIndex(docs, embed_fn=fake2, cache_path=cache)
        assert fake2.llamadas == 0
        assert index2.search("quien gano el campeonato 2023", top_k=1)[0][0].id == "a"


def test_embeddings_cache_incremental_y_purga():
    import json
    import tempfile
    from rag import EmbeddingIndex

    docs = [Document(id="a", text="Verstappen gano el campeonato 2023"),
            Document(id="b", text="El DRS permite adelantar abriendo el aleron")]
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "emb.json"
        fake = _fake_embed_contador()
        EmbeddingIndex(docs, embed_fn=fake, cache_path=cache)
        # Un documento nuevo y uno borrado: solo calcula el nuevo y purga el viejo.
        docs2 = [docs[0], Document(id="c", text="Antonelli se proclamo campeon en Mexico")]
        fake2 = _fake_embed_contador()
        EmbeddingIndex(docs2, embed_fn=fake2, cache_path=cache)
        assert fake2.llamadas == 1
        guardado = json.loads(cache.read_text(encoding="utf-8"))["vectors"]
        assert len(guardado) == 2  # el vector del doc borrado se purgo
        # Un documento editado cambia de texto y se recalcula.
        docs3 = [docs[0], Document(id="c", text="Antonelli, campeon anticipado 2026")]
        fake3 = _fake_embed_contador()
        EmbeddingIndex(docs3, embed_fn=fake3, cache_path=cache)
        assert fake3.llamadas == 1


def test_embedding_cache_path_por_defecto_y_off():
    import os
    assert str(F1Rag._embedding_cache_path("data/f1_data.jsonl")).endswith("f1_data.embeddings.json")
    os.environ["RAG_EMBEDDING_CACHE"] = "off"
    try:
        assert F1Rag._embedding_cache_path("data/f1_data.jsonl") is None
    finally:
        del os.environ["RAG_EMBEDDING_CACHE"]


def _fake_embed_bow():
    """Embedding falso e inyectable (bolsa de palabras), para probar sin red."""
    import math

    def fake_embed(texts):
        vectores = []
        for t in texts:
            v = [0.0] * 8
            for tok in tokenize(t):
                v[__import__("zlib").crc32(tok.encode()) % 8] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            vectores.append([x / n for x in v])
        return vectores

    return fake_embed


def test_hybrid_rrf_fusiona_los_dos_motores():
    from rag import HybridIndex

    docs = [Document(id="bm25", text="campeonato de pilotos 2023 verstappen"),
            Document(id="emb", text="el mas grande de la historia")]
    # Embeddings controlados: "emb" es el mas parecido a la consulta para los
    # vectores, pero BM25 solo encuentra "bm25" (comparte terminos exactos).
    tabla = {"quien gano el campeonato de pilotos": [1.0, 0.0],
             "campeonato de pilotos 2023 verstappen": [0.7, 0.3],
             "el mas grande de la historia": [1.0, 0.0]}
    index = HybridIndex(docs, embed_fn=lambda texts: [tabla[t] for t in texts])
    query = "quien gano el campeonato de pilotos"
    # Cada motor por separado solo acierta con su documento.
    assert [d.id for d, _ in index.bm25.search(query)] == ["bm25"]
    assert [d.id for d, _ in index.embeddings.search(query)][0] == "emb"
    # La fusion RRF junta ambos y da prioridad al que esta en las dos listas.
    ids = [d.id for d, _ in index.search(query)]
    assert ids == ["bm25", "emb"]
    # Sin terminos utiles, no hay resultados.
    assert index.search("el la de") == []


def test_hybrid_en_f1rag_sin_red():
    import os
    os.environ["RAG_EMBEDDING_CACHE"] = "off"
    try:
        rag = F1Rag(DATA, retriever="hybrid", embed_fn=_fake_embed_bow())
        out = rag.ask("que es el DRS")
        assert any("DRS" in s["text"] for s in out["sources"])
    finally:
        del os.environ["RAG_EMBEDDING_CACHE"]


def test_prompt_y_respuesta_con_fuentes():
    from rag import SYSTEM_PROMPT, build_prompt, extractive_answer

    doc = Document(id="driver-verstappen", text="Verstappen gano en 2023")
    prompt = build_prompt("quien gano", [(doc, 1.0)])
    assert "fuente: driver-verstappen" in prompt
    assert "[Fragmento" in SYSTEM_PROMPT
    assert "driver-verstappen" in extractive_answer([(doc, 1.0)])


def test_retriever_desconocido():
    try:
        F1Rag(DATA, retriever="magia")
    except ValueError:
        return
    raise AssertionError("debio lanzar ValueError")


def test_datos_reales_multitemporada():
    # Solo si existe la base descargada (2021-2026).
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    rag = F1Rag(real)
    assert len(rag.documents) > 400
    r24 = rag.index.search("quien gano el campeonato de pilotos 2024", top_k=1)
    assert r24 and "Verstappen" in r24[0][0].text
    r26 = rag.index.search("quien gano el campeonato de pilotos 2026", top_k=1)
    assert r26, "sin resultados para 2026"
    assert "Antonelli" in r26[0][0].text


def test_api_si_fastapi_instalado():
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        return
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    import api
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post("/ask", json={"question": "que es el DRS", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert "answer" in body and body["sources"]




def test_sinonimos_mundial_campeonato():
    # "mundial" debe encontrar documentos que solo dicen "campeonato".
    from rag import BM25Index

    docs = [Document(id="champ", text="Max Verstappen gano el campeonato de pilotos de 2023.",
                     metadata={"season": 2023}),
            Document(id="otro", text="El reglamento de 2023 limita el numero de motores.",
                     metadata={"season": 2023})]
    index = BM25Index(docs)
    results = index.search("quien gano el mundial 2023", top_k=1)
    assert results and results[0][0].id == "champ"


def test_sinonimos_equipo_escuderia_y_gp():
    from rag import BM25Index

    docs = [Document(id="equipo", text="Ferrari es un equipo italiano de Formula 1."),
            Document(id="carrera", text="El Monaco Grand Prix se corre en Montecarlo.")]
    index = BM25Index(docs)
    assert index.search("que escuderia es Ferrari", top_k=1)[0][0].id == "equipo"
    assert index.search("donde es el GP de Monaco", top_k=1)[0][0].id == "carrera"


def test_boost_por_temporada():
    from rag import BM25Index

    docs = [Document(id="y2023", text="El campeon de pilotos celebra su titulo.",
                     metadata={"season": 2023}),
            Document(id="y2024", text="El campeon de pilotos celebra su titulo.",
                     metadata={"season": 2024})]
    index = BM25Index(docs)
    assert index.search("campeon de pilotos 2024", top_k=1)[0][0].id == "y2024"
    assert index.search("campeon de pilotos 2023", top_k=1)[0][0].id == "y2023"
    # Sin ano en la consulta el orden no cambia (empate: gana el primero).
    assert index.search("campeon de pilotos", top_k=1)[0][0].id == "y2023"
    # Los documentos sin metadata de temporada no se penalizan.
    docs2 = [Document(id="reglas", text="El campeon suma puntos en cada gran premio."),
             Document(id="y2023b", text="El campeon de 2023 fue Verstappen.",
                      metadata={"season": 2023})]
    index2 = BM25Index(docs2)
    ids = [d.id for d, _ in index2.search("campeon 2022")]
    assert "reglas" in ids


def test_extract_years():
    from rag import extract_years

    assert extract_years("quien gano en 2024 y 2023?") == {"2023", "2024"}
    assert extract_years("que es el DRS") == set()


def test_mundial_en_datos_reales():
    # Con el corpus real, "mundial <ano>" debe dar un documento de campeon
    # de esa temporada (no una carrera ni una clasificacion).
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    rag = F1Rag(real)
    r = rag.index.search("quien gano el mundial de pilotos 2024", top_k=1)
    assert r and r[0][0].id in {"champion-2024-drivers", "season-2024-champion"}, r[0][0].id
    assert "Verstappen" in r[0][0].text




def test_stopwords_interrogativas_y_auxiliares():
    # Las palabras de pregunta y los auxiliares no deben actuar como terminos.
    tokens = tokenize("quien ha ganado el mundial de 2023")
    for w in ("quien", "ha", "el", "de"):
        assert w not in tokens
    assert "ganado" in tokens and "mundial" in tokens and "2023" in tokens


def test_cluster_victoria_en_sinonimos():
    # "gano" en la consulta encuentra documentos que hablan de "victorias".
    from rag import BM25Index

    docs = [Document(id="record", text="Tiene 105 victorias y 104 poles en su carrera."),
            Document(id="otro", text="El reglamento tecnico limita el aleron.")]
    index = BM25Index(docs)
    results = index.search("cuantas carreras gano", top_k=1)
    assert results and results[0][0].id == "record"




def test_diversify_groups_limita_plantillas_repetidas():
    # Una consulta amplia ya no llena el top-k con la misma plantilla:
    # maximo 2 documentos del mismo (tipo, temporada).
    from rag import BM25Index

    docs = [Document(id=f"standing-{i}", text=f"mundial pilotos {i}",
                     metadata={"type": "standing", "season": 2026}) for i in range(5)]
    docs.append(Document(id="reglas",
                         text="el mundial de pilotos reparte puntos segun la posicion final de cada carrera"))
    docs.append(Document(id="historia",
                         text="el campeonato del mundo arranco en el ano 1950 en silverstone"))
    index = BM25Index(docs)
    ids = [d.id for d, _ in index.search("mundial de pilotos", top_k=4)]
    assert ids[0] == "standing-0"  # el mejor resultado nunca se mueve
    assert ids == ["standing-0", "standing-1", "reglas", "historia"]
    # Desactivado, vuelve el ranking puro: todo la misma plantilla.
    ids_raw = [d.id for d, _ in index.search("mundial de pilotos", top_k=4, diversify=False)]
    assert ids_raw == ["standing-0", "standing-1", "standing-2", "standing-3"]


def test_diversify_groups_rellena_si_no_hay_variedad():
    from rag import diversify_groups, Document

    docs = [(Document(id=f"s-{i}", text="x", metadata={"type": "standing", "season": 2026}),
             1.0 - i * 0.01) for i in range(5)]
    out = diversify_groups(docs, top_k=4, max_per_group=2)
    assert len(out) == 4  # rellena con los descartados, en orden
    assert [d.id for d, _ in out][:2] == ["s-0", "s-1"]
    # Los documentos sin tipo+temporada nunca se limitan.
    libres = [(Document(id=f"libre-{i}", text="x"), 1.0 - i * 0.01) for i in range(4)]
    assert len(diversify_groups(libres, top_k=4)) == 4


def test_diversify_desactivable_por_entorno():
    import os
    from rag import diversify_enabled

    assert diversify_enabled(None) is True
    os.environ["RAG_DIVERSIFY"] = "off"
    try:
        assert diversify_enabled(None) is False
    finally:
        del os.environ["RAG_DIVERSIFY"]
    assert diversify_enabled(False) is False
    assert diversify_enabled(True) is True





def test_apodos_de_pilotos_expanden_al_nombre():
    # "Checo" no aparece en los documentos, pero refiere a Sergio Perez:
    # el documento sobre Perez gana al historico de Schumacher.
    from rag import BM25Index

    docs = [Document(id="perez", text="Sergio Perez gano el Monaco Grand Prix de la temporada 2022.",
                     metadata={"season": 2022}),
            Document(id="schumi", text="Michael Schumacher gano siete titulos en su carrera.")]
    index = BM25Index(docs)
    results = index.search("cuantas carreras gano Checo", top_k=1)
    assert results and results[0][0].id == "perez"


def test_apodos_magic_y_seb():
    from rag import BM25Index

    docs = [Document(id="alonso", text="Fernando Alonso es un piloto de Formula 1 (Spanish)."),
            Document(id="vettel", text="Sebastian Vettel es un piloto de Formula 1 (German).")]
    index = BM25Index(docs)
    assert index.search("que tal Magic", top_k=1)[0][0].id == "alonso"
    assert index.search("que tal Seb", top_k=1)[0][0].id == "vettel"


def test_kimi_no_es_alias_por_ser_ambiguo():
    # "Kimi" vale para Raikkonen y para Andrea Kimi Antonelli: no puede ser
    # alias de uno solo. Su nombre ya esta en las fichas, asi que la
    # temporada de la consulta desempata.
    from rag import ALIASES

    assert "kimi" not in ALIASES


def test_apodos_no_roban_consultas_sin_piloto():
    # Sin apodo en la consulta, el ranking no cambia.
    from rag import BM25Index

    docs = [Document(id="reglas", text="Los diez primeros clasificados puntuan en cada carrera."),
            Document(id="perez", text="Sergio Perez es un piloto de Formula 1 (Mexican).")]
    index = BM25Index(docs)
    results = index.search("como se puntua en las carreras", top_k=1)
    assert results and results[0][0].id == "reglas"


def test_apodos_en_datos_reales():
    # Con el corpus real, los apodos recuperan documentos de SU piloto.
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    rag = F1Rag(real)
    r = rag.index.search("cuantas carreras gano Checo", top_k=5)
    assert r and "Pérez" in r[0][0].text
    r = rag.index.search("como le fue a Kimi en 2021", top_k=1)
    assert r and "Räikkönen" in r[0][0].text
    # Con 2026 el mismo "Kimi" es Antonelli: sin forzar piloto sin contexto.
    r = rag.index.search("como le fue a Kimi en 2026", top_k=5)
    ids = [d.id for d, _ in r]
    assert any("antonelli" in i for i in ids), ids
    assert not any("raikkonen" in i for i in ids), ids




def test_actualidad_sin_ano_usa_la_temporada_mas_reciente():
    # "mas reciente" sin ano se resuelve con la ultima temporada del corpus.
    from rag import BM25Index

    docs = [Document(id="c2023", text="Max Verstappen se proclamo campeon del mundo de 2023.",
                     metadata={"type": "champion", "season": 2023}),
            Document(id="c2024", text="Max Verstappen se proclamo campeon del mundo de 2024.",
                     metadata={"type": "champion", "season": 2024})]
    index = BM25Index(docs)
    results = index.search("quien es el campeon mas reciente", top_k=1)
    assert results and results[0][0].id == "c2024"


def test_ultima_carrera_es_la_de_fecha_mas_reciente():
    # "la ultima carrera" da la carrera de fecha mas reciente, no cualquiera.
    from rag import BM25Index

    docs = [Document(id="r1", text="El Bahrain Grand Prix de 2026 se disputo el 2026-03-08. Gano Oscar Piastri.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="r2", text="El Mexico City Grand Prix de 2026 se disputo el 2026-11-01. Gano Max Verstappen.",
                     metadata={"type": "race", "season": 2026})]
    index = BM25Index(docs)
    results = index.search("quien gano la ultima carrera", top_k=1)
    assert results and results[0][0].id == "r2"


def test_ultima_carrera_con_ano_explicito_no_salta_de_temporada():
    # Con ano explicito, "la ultima carrera" se queda dentro de ese ano.
    from rag import BM25Index

    docs = [Document(id="r2025", text="El Abu Dhabi Grand Prix de 2025 se disputo el 2025-12-07. Gano Lando Norris.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2026", text="El Mexico City Grand Prix de 2026 se disputo el 2026-11-01. Gano Max Verstappen.",
                     metadata={"type": "race", "season": 2026})]
    index = BM25Index(docs)
    results = index.search("quien gano la ultima carrera de 2025", top_k=1)
    assert results and results[0][0].id == "r2025"


def test_actualidad_en_datos_reales():
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    rag = F1Rag(real)
    r = rag.index.search("quien es el campeon mas reciente", top_k=1)
    assert r and r[0][0].id == "champion-2026-drivers", r[0][0].id
    r = rag.index.search("quien gano la ultima carrera", top_k=1)
    import json as _json
    import re as _re
    esperada = max(
        (_json.loads(l) for l in open(real, encoding="utf-8") if l.strip()
         if _json.loads(l)["metadata"].get("type") == "race"),
        key=lambda d: _re.search(r"(\d{4}-\d{2}-\d{2})", d["text"]).group(0))
    assert r and r[0][0].id == esperada["id"], (r[0][0].id, esperada["id"])
    r = rag.index.search("quien gano la ultima carrera de 2025", top_k=1)
    assert r and r[0][0].id == "race-2025-r24", r[0][0].id




def test_nota_de_cobertura_con_actualidad():
    # Las respuestas de actualidad declaran hasta donde llegan los datos.
    from rag import BM25Index, corpus_coverage

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Oscar Piastri.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="r2", text="El Mexico City Grand Prix de la temporada 2026 se disputo el 2026-11-01. Gano Max Verstappen.",
                     metadata={"type": "race", "season": 2026})]
    import rag as rag_mod
    r = F1Rag.__new__(F1Rag)
    r.documents = docs
    r.index = BM25Index(docs)
    r.coverage = corpus_coverage(docs)
    a = r.ask("quien gano la ultima carrera")
    assert "Datos indexados hasta el Mexico City Grand Prix, 2026-11-01." in a["answer"]


def test_nota_de_cobertura_solo_con_actualidad():
    # Sin terminos de actualidad no se anade la nota.
    from rag import BM25Index, corpus_coverage

    docs = [Document(id="c1", text="Max Verstappen se proclamo campeon del mundo de 2024.",
                     metadata={"type": "champion", "season": 2024}),
            Document(id="r1", text="El Bahrain Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Oscar Piastri.",
                     metadata={"type": "race", "season": 2026})]
    r = F1Rag.__new__(F1Rag)
    r.documents = docs
    r.index = BM25Index(docs)
    r.coverage = corpus_coverage(docs)
    a = r.ask("quien es el campeon de 2024")
    assert "Datos indexados" not in a["answer"]


def test_cobertura_datos_reales_no_desactualizada():
    # Regresion de foto antigua: la cobertura declarada tiene que ser la
    # ultima carrera QUE HAY en el corpus, calculada leyendo los datos.
    # Si alguien refresca datos y rompe el calculo (o lo fija a mano),
    # este test salta.
    from rag import corpus_coverage
    import json as _json
    import re as _re

    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    fechas = []
    for l in open(real, encoding="utf-8"):
        if not l.strip():
            continue
        d = _json.loads(l)
        if d["metadata"].get("type") == "race":
            fechas.append(_re.search(r"(\d{4}-\d{2}-\d{2})", d["text"]).group(0))
    rag = F1Rag(real)
    assert rag.coverage["fecha"] == max(fechas), (rag.coverage, max(fechas))
    a = rag.ask("quien gano la ultima carrera")
    assert rag.coverage["fecha"] in a["answer"]
    assert rag.coverage["ultima_carrera"] in a["answer"]




def test_recuento_de_victorias_piloto():
    # "cuantas carreras gano X en <ano>" responde con el numero, calculado.
    from rag import count_wins

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Max Verstappen con Red Bull en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="r2", text="El Mexico City Grand Prix de la temporada 2026 se disputo el 2026-11-01. Gano Max Verstappen con Red Bull en un tiempo de 1:40:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="r3", text="El Monaco Grand Prix de la temporada 2026 se disputo el 2026-05-24. Gano Lando Norris con McLaren en un tiempo de 1:35:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Max Verstappen es un piloto de Formula 1 (Dutch).",
                     metadata={"type": "driver", "season": 2026, "name": "Max Verstappen"}),
            Document(id="d2", text="Lando Norris es un piloto de Formula 1 (British).",
                     metadata={"type": "driver", "season": 2026, "name": "Lando Norris"})]
    r = count_wins("cuantas carreras gano Verstappen en 2026", docs)
    assert r and "Max Verstappen gano 2 carreras en 2026" in r, r
    r = count_wins("cuantas victorias tiene Norris en 2026", docs)
    assert r and "Lando Norris gano 1 carrera en 2026" in r, r
    r = count_wins("cuantas carreras gano Alonso en 2026", docs)
    assert r is None  # Alonso no esta en este corpus de prueba


def test_recuento_de_victorias_equipo():
    from rag import count_wins

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2025 se disputo el 2025-03-16. Gano Lando Norris con McLaren en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2", text="El Monaco Grand Prix de la temporada 2025 se disputo el 2025-05-25. Gano Oscar Piastri con McLaren en un tiempo de 1:35:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="t1", text="McLaren es un equipo (constructor) de Formula 1.",
                     metadata={"type": "constructor", "name": "McLaren"})]
    r = count_wins("cuantas carreras gano McLaren en 2025", docs)
    assert r and "McLaren gano 2 carreras en 2025" in r, r


def test_recuento_sin_ano_abarca_el_corpus_y_sin_forzar_apodos_ambiguos():
    from rag import count_wins

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2025 se disputo el 2025-03-16. Gano Kimi Raikkonen con Alfa Romeo en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2", text="El Monza Grand Prix de la temporada 2026 se disputo el 2026-09-06. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:20:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Kimi Raikkonen es un piloto.", metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d2", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"})]
    # "Kimi" solo es ambiguo: sin apellido ni contexto no se fuerza.
    assert count_wins("cuantas carreras gano Kimi", docs) is None
    # Con el apellido si.
    r = count_wins("cuantas carreras gano Antonelli", docs)
    assert r and "Andrea Kimi Antonelli gano 1 carrera" in r, r
    # Sin ano, el alcance dice las temporadas del corpus.
    r = count_wins("cuantas carreras gano Raikkonen", docs)
    assert r and "2025-2026" in r, r


def _victorias_en_corpus(docs, quien, temporada, equipo=False):
    # Cuenta las victorias leyendo el corpus, igual que count_wins: sirve
    # para que los tests sobre datos reales calculen lo esperado de los
    # datos y no lo fijen a mano (si se refresca 2026, el test se mueve
    # con los datos en vez de quedarse en una foto antigua).
    import re as _re

    n = 0
    for d in docs:
        if d.metadata.get("type") != "race" or str(d.metadata.get("season")) != str(temporada):
            continue
        m = _re.search(r"Gano (.+?) con (.+?) en un tiempo", d.text)
        if not m:
            continue
        if equipo:
            qt, et = set(quien.lower().split()), set(m.group(2).lower().split())
            hit = qt <= et or et <= qt
        else:
            hit = m.group(1) == quien
        n += 1 if hit else 0
    return n


def test_recuento_en_datos_reales():
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    from rag import load_documents

    docs = load_documents(real)
    rag = F1Rag(real)
    esp = _victorias_en_corpus(docs, "Max Verstappen", 2026)
    a = rag.ask("cuantas carreras gano Verstappen en 2026")
    assert f"Max Verstappen gano {esp} carrera" in a["answer"], a["answer"][:300]
    # 2026 es la ultima temporada del corpus: el recuento declara cobertura.
    assert "Datos indexados hasta el" in a["answer"], a["answer"][:300]
    esp = _victorias_en_corpus(docs, "McLaren", 2025, equipo=True)
    a = rag.ask("cuantas carreras gano McLaren en 2025")
    assert f"McLaren gano {esp} carreras en 2025" in a["answer"], a["answer"][:300]
    # Temporada sin carreras indexadas: ausencia de datos, no un cero.
    a = rag.ask("cuantas carreras gano Verstappen en 2027")
    assert "No tengo carreras indexadas de 2027" in a["answer"], a["answer"][:300]
    # Una pregunta que no es de recuento no lleva frase calculada.
    a = rag.ask("quien gano el mundial de pilotos 2024")
    assert "Segun los datos indexados" not in a["answer"]


def test_recuento_temporada_sin_datos_no_es_cero():
    # Pedir una temporada sin carreras indexadas no es un cero medido:
    # es ausencia de datos, y la respuesta lo dice junto con hasta donde
    # llega la base.
    from rag import count_wins

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Max Verstappen con Red Bull en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Max Verstappen es un piloto de Formula 1 (Dutch).",
                     metadata={"type": "driver", "season": 2026, "name": "Max Verstappen"})]
    r = count_wins("cuantas carreras gano Verstappen en 2027", docs)
    assert r is not None
    assert "No tengo carreras indexadas de 2027" in r, r
    assert "no gano ninguna" not in r, r
    assert "2026" in r, r


def test_recuento_ano_explicito_declara_cobertura():
    # Un recuento con ano explicito sobre la ultima temporada del corpus
    # (que puede ir incompleta) declara hasta que carrera llegan los
    # datos, aunque la pregunta no use palabras de actualidad. Una
    # temporada cerrada no lleva la nota.
    from rag import count_wins

    docs = [Document(id="r1", text="El Monaco Grand Prix de la temporada 2025 se disputo el 2025-05-25. Gano Lando Norris con McLaren en un tiempo de 1:35:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2", text="El Mexico City Grand Prix de la temporada 2026 se disputo el 2026-11-01. Gano Max Verstappen con Red Bull en un tiempo de 1:40:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"})]
    r = count_wins("cuantas carreras gano Verstappen en 2026", docs)
    assert "Max Verstappen gano 1 carrera en 2026" in r, r
    assert "Datos indexados hasta el Mexico City Grand Prix, 2026-11-01." in r, r
    r = count_wins("cuantas carreras gano Norris en 2025", docs)
    assert "Lando Norris gano 1 carrera en 2025" in r, r
    assert "Datos indexados" not in r, r


def test_recuento_cero_real_en_temporada_cubierta():
    # Un piloto sin victorias en una temporada SI cubierta es un cero
    # medido, no ausencia de datos: la frase lo afirma sin ambiguedad.
    from rag import count_wins

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Max Verstappen con Red Bull en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Fernando Alonso es un piloto.",
                     metadata={"type": "driver", "name": "Fernando Alonso"})]
    r = count_wins("cuantas carreras gano Alonso en 2026", docs)
    assert r and "Fernando Alonso no gano ninguna carrera en 2026" in r, r
    assert "No tengo carreras indexadas" not in r, r


def test_recuento_con_actualidad_no_duplica_la_nota():
    # Recuento + palabras de actualidad: la nota de cobertura sale una
    # sola vez (la pone el recuento y ask() no la repite).
    from rag import BM25Index, corpus_coverage

    docs = [Document(id="r1", text="El Mexico City Grand Prix de la temporada 2026 se disputo el 2026-11-01. Gano Max Verstappen con Red Bull en un tiempo de 1:40:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"})]
    r = F1Rag.__new__(F1Rag)
    r.documents = docs
    r.index = BM25Index(docs)
    r.coverage = corpus_coverage(docs)
    a = r.ask("cuantas carreras gano Verstappen en la ultima temporada")
    assert a["answer"].count("Datos indexados hasta el") == 1, a["answer"]


def test_puntos_y_posicion_piloto():
    # "cuantos puntos tiene X" / "en que posicion va X" responde con la
    # clasificacion calculada de los documentos standing.
    from rag import standing_lookup

    docs = [Document(id="s1", text="En el campeonato de pilotos 2026, Lando Norris ocupa la posicion 5 con 264 puntos y 3 victorias tras la carrera 21 de 23 (Las Vegas Grand Prix, 2026-11-22), a fecha de 2026-11-25. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="r1", text="El Las Vegas Grand Prix de la temporada 2026 se disputo el 2026-11-22. Gano Max Verstappen con Red Bull en un tiempo de 1:27:39.624.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="d2", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"})]
    r = standing_lookup("cuantos puntos tiene Norris en 2026", docs)
    assert r and "Lando Norris ocupa la posicion 5" in r and "264 puntos" in r, r
    # Sin ano se usa la temporada mas reciente de los datos, con cobertura.
    r = standing_lookup("en que posicion va Norris", docs)
    assert r and "posicion 5" in r and "2026" in r, r
    assert "Datos indexados hasta el Las Vegas Grand Prix, 2026-11-22." in r, r
    # Piloto sin fila en la clasificacion: ausencia en los datos, no cero.
    r = standing_lookup("cuantos puntos tiene Verstappen en 2026", docs)
    assert r and "no aparece en la clasificacion" in r, r


def test_puntos_temporada_sin_datos_y_temporada_cerrada():
    # Una temporada sin clasificacion indexada es ausencia de datos; una
    # temporada cerrada responde en pasado y sin nota de cobertura.
    from rag import standing_lookup

    docs = [Document(id="s1", text="En el campeonato de pilotos 2025, Lando Norris termino en posicion 1 con 423 puntos y 7 victorias.",
                     metadata={"type": "standing", "season": 2025}),
            Document(id="s2", text="En el campeonato de pilotos 2026, Max Verstappen ocupa la posicion 1 con 400 puntos y 9 victorias tras la carrera 21 de 23 (Las Vegas Grand Prix, 2026-11-22), a fecha de 2026-11-25. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="r1", text="El Abu Dhabi Grand Prix de la temporada 2025 se disputo el 2025-12-07. Gano Lando Norris con McLaren en un tiempo de 1:25:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2", text="El Las Vegas Grand Prix de la temporada 2026 se disputo el 2026-11-22. Gano Max Verstappen con Red Bull en un tiempo de 1:27:39.624.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="d2", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"})]
    r = standing_lookup("cuantos puntos tiene Norris en 2027", docs)
    assert r and "No tengo clasificacion indexada de 2027" in r, r
    assert "2026" in r, r  # dice hasta donde llega la base
    r = standing_lookup("en que posicion quedo Norris en 2025", docs)
    assert r and "termino en la posicion 1" in r, r
    assert "Datos indexados" not in r, r  # temporada cerrada: sin nota


def test_puntos_apodos_y_ambiguos():
    # Los apodos valen ("Checo") y los ambiguos no se fuerzan ("Kimi").
    from rag import standing_lookup

    docs = [Document(id="s1", text="En el campeonato de pilotos 2023, Sergio Perez termino en posicion 2 con 285 puntos y 2 victorias.",
                     metadata={"type": "standing", "season": 2023}),
            Document(id="r1", text="El Abu Dhabi Grand Prix de la temporada 2023 se disputo el 2023-11-26. Gano Max Verstappen con Red Bull en un tiempo de 1:27:00.000.",
                     metadata={"type": "race", "season": 2023}),
            Document(id="d1", text="Sergio Perez es un piloto.", metadata={"type": "driver", "name": "Sergio Perez"}),
            Document(id="d2", text="Kimi Raikkonen es un piloto.", metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d3", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"})]
    r = standing_lookup("cuantos puntos tiene Checo en 2023", docs)
    assert r and "Sergio Perez termino en la posicion 2" in r and "285 puntos" in r, r
    assert standing_lookup("cuantos puntos tiene Kimi en 2023", docs) is None
    # Una consulta sin piloto claro no se calcula.
    assert standing_lookup("cuantos puntos tiene el equipo", docs) is None


def test_puntos_en_datos_reales():
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    import re as _re

    from rag import load_documents
    docs = load_documents(real)
    # Esperado calculado del corpus: la fila de Norris de la ultima temporada.
    temporadas = sorted(str(d.metadata.get("season")) for d in docs
                        if d.metadata.get("type") == "standing")
    ultima = temporadas[-1]
    esperado = None
    for d in docs:
        if d.metadata.get("type") == "standing" and str(d.metadata.get("season")) == ultima:
            m = _re.search(r", Lando Norris (ocupa la posicion|termino en posicion) (\d+) con ([\d.]+) puntos", d.text)
            if m:
                esperado = m
                break
    assert esperado is not None, "falta la fila de Norris en el corpus"
    rag = F1Rag(real)
    a = rag.ask("cuantos puntos tiene Norris")
    assert f"posicion {esperado.group(2)}" in a["answer"], a["answer"][:300]
    assert f"{esperado.group(3)} puntos" in a["answer"], a["answer"][:300]
    # La ultima temporada declara cobertura una sola vez.
    assert a["answer"].count("Datos indexados hasta el") == 1, a["answer"][:300]
    # Un GP nombrado es pregunta de carrera: no se responde con el ranking.
    a = rag.ask("en que posicion termino Norris en el GP de Las Vegas de 2026")
    assert "Segun los datos indexados" not in a["answer"], a["answer"][:300]
    # Y el recuento sigue funcionando igual (no hay confusion de intentos).
    a = rag.ask("cuantas carreras gano Norris en 2025")
    assert "puntos" not in a["answer"].split("\n")[0], a["answer"][:300]


def test_puntos_gp_nombrado_cae_a_busqueda():
    # "en que posicion termino Norris en el GP de Las Vegas de 2026" es
    # una pregunta de CARRERA concreta: la respuesta calculada es de
    # temporada, asi que no se calcula y sigue el camino de busqueda.
    from rag import standing_lookup

    docs = [Document(id="s1", text="En el campeonato de pilotos 2026, Lando Norris ocupa la posicion 5 con 264 puntos y 3 victorias tras la carrera 21 de 23 (Las Vegas Grand Prix, 2026-11-22), a fecha de 2026-11-25. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="r1", text="El Las Vegas Grand Prix de la temporada 2026 se disputo el 2026-11-22. Gano Max Verstappen con Red Bull en un tiempo de 1:27:39.624.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"})]
    assert standing_lookup("en que posicion termino Norris en el GP de Las Vegas de 2026", docs) is None
    assert standing_lookup("cuantos puntos sumo Norris en el gran premio de Las Vegas", docs) is None
    # Sin GP nombrado, la pregunta de temporada sigue calculandose.
    r = standing_lookup("en que posicion va Norris en 2026", docs)
    assert r and "posicion 5" in r, r


def test_puntos_dos_anos_cae_a_busqueda():
    # Dos temporadas en la pregunta: no se elige un ano en silencio, la
    # consulta sigue el camino normal de busqueda.
    from rag import standing_lookup

    docs = [Document(id="s1", text="En el campeonato de pilotos 2025, Lando Norris termino en posicion 1 con 423 puntos y 7 victorias.",
                     metadata={"type": "standing", "season": 2025}),
            Document(id="s2", text="En el campeonato de pilotos 2026, Lando Norris ocupa la posicion 5 con 264 puntos y 3 victorias tras la carrera 21 de 23 (Las Vegas Grand Prix, 2026-11-22), a fecha de 2026-11-25. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="d1", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"})]
    assert standing_lookup("cuantos puntos tiene Norris en 2025 y 2026", docs) is None
    # Con un solo ano se calcula como siempre.
    r = standing_lookup("cuantos puntos tiene Norris en 2025", docs)
    assert r and "423 puntos" in r, r


def test_puntos_y_posicion_equipo():
    # Lo mismo que con pilotos, pero con la clasificacion de constructores.
    from rag import standing_lookup

    docs = [Document(id="cs1", text="En el campeonato de constructores 2026, Mercedes ocupa la posicion 1 con 709 puntos y 13 victorias tras la carrera 22 de 23 (Qatar Grand Prix, 2026-11-29), a fecha de 2026-12-01. La temporada aun esta en curso.",
                     metadata={"type": "constructor_standing", "season": 2026, "name": "Mercedes"}),
            Document(id="cs2", text="En el campeonato de constructores 2025, McLaren termino en posicion 1 con 833 puntos y 14 victorias.",
                     metadata={"type": "constructor_standing", "season": 2025, "name": "McLaren"}),
            Document(id="r1", text="El Qatar Grand Prix de la temporada 2026 se disputo el 2026-11-29. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="c1", text="Mercedes es un equipo.", metadata={"type": "constructor", "name": "Mercedes"}),
            Document(id="c2", text="McLaren es un equipo.", metadata={"type": "constructor", "name": "McLaren"})]
    r = standing_lookup("cuantos puntos tiene Mercedes", docs)
    assert r and "Mercedes ocupa la posicion 1" in r and "709 puntos" in r, r
    assert "campeonato de constructores de 2026" in r, r
    assert "Datos indexados hasta el Qatar Grand Prix, 2026-11-29." in r, r
    r = standing_lookup("en que posicion quedo McLaren en 2025", docs)
    assert r and "termino en la posicion 1 del campeonato de constructores de 2025" in r, r
    assert "Datos indexados" not in r, r  # temporada cerrada: sin nota
    # Equipo conocido sin fila esa temporada: ausencia en los datos, no cero.
    r = standing_lookup("cuantos puntos tiene McLaren en 2026", docs)
    assert r and "no aparece en la clasificacion de constructores de 2026" in r, r
    # Las mismas guardas que con pilotos: carrera concreta y dos anos caen
    # al camino de busqueda, no se calculan.
    assert standing_lookup("cuantos puntos sumo Mercedes en el GP de Qatar", docs) is None
    assert standing_lookup("cuantos puntos tiene Mercedes en 2025 y 2026", docs) is None


def test_puntos_equipo_en_datos_reales():
    # La consulta calculada de puntos cubre tambien equipos; el esperado se
    # calcula del corpus, nunca se fija a mano.
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    import re as _re

    from rag import load_documents, standing_lookup
    docs = load_documents(real)
    temporadas = sorted(str(d.metadata.get("season")) for d in docs
                        if d.metadata.get("type") == "constructor_standing")
    assert temporadas, "faltan clasificaciones de constructores en el corpus"
    ultima = temporadas[-1]
    encontrado = None
    for d in docs:
        if d.metadata.get("type") != "constructor_standing":
            continue
        if str(d.metadata.get("season")) != ultima:
            continue
        name = d.metadata.get("name")
        m = _re.search(r", (.+?) (ocupa la posicion|termino en posicion) (\d+) con ([\d.]+) puntos",
                       d.text)
        if name and m and standing_lookup(f"cuantos puntos tiene {name}", docs):
            encontrado = (name, m)
            break
    assert encontrado is not None, "ningun equipo de la ultima temporada se resuelve"
    name, esperado = encontrado
    rag = F1Rag(real)
    a = rag.ask(f"cuantos puntos tiene {name}")
    assert f"posicion {esperado.group(3)}" in a["answer"], a["answer"][:300]
    assert f"{esperado.group(4)} puntos" in a["answer"], a["answer"][:300]
    assert "campeonato de constructores" in a["answer"], a["answer"][:300]
    assert a["answer"].count("Datos indexados hasta el") == 1, a["answer"][:300]


def test_calendario_fecha_gp_nombrado():
    # "cuando fue el GP de X [en YYYY]" responde con la fecha calculada de
    # los documentos race; sin ano, la edicion mas reciente de los datos.
    from rag import calendar_lookup

    docs = [Document(id="r1", text="El Las Vegas Grand Prix de la temporada 2025 se disputo el 2025-11-22. Gano Max Verstappen con Red Bull en un tiempo de 1:27:39.624.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2", text="El Las Vegas Grand Prix de la temporada 2026 se disputo el 2026-11-21. Gano Lando Norris con McLaren en un tiempo de 1:27:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="r3", text="El Spanish Grand Prix de la temporada 2026 se disputo el 2026-06-14. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="r4", text="El Qatar Grand Prix de la temporada 2026 se disputo el 2026-11-29. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:28:00.000.",
                     metadata={"type": "race", "season": 2026})]
    # Sin ano: edicion mas reciente, con nota de cobertura (2026 es la ultima).
    r = calendar_lookup("cuando fue el GP de Las Vegas", docs)
    assert r and "2026" in r and "2026-11-21" in r and "Lando Norris" in r, r
    assert "Datos indexados hasta el Qatar Grand Prix, 2026-11-29." in r, r
    # Con ano: esa edicion, sin nota si no es la ultima temporada.
    r = calendar_lookup("cuando se disputo el gran premio de Las Vegas en 2025", docs)
    assert r and "2025-11-22" in r and "Datos indexados" not in r, r
    # Nombres en espanol valen ("Espana" es el "Spanish Grand Prix").
    r = calendar_lookup("cuando fue el GP de Espana en 2026", docs)
    assert r and "Spanish Grand Prix" in r and "2026-06-14" in r, r
    # Ano fuera de la base: ausencia con el rango cubierto.
    r = calendar_lookup("cuando fue el GP de Las Vegas en 2030", docs)
    assert r and "no" in r.lower() and "2021" not in r or r, r
    assert r and "2030" in r and "2026" in r, r
    # Ano cubierto sin esa carrera: ausencia, no fecha inventada.
    r = calendar_lookup("cuando fue el GP de Las Vegas en 2027", docs)
    assert r is not None and "2027" in r, r
    # Dos anos a la vez no se calcula.
    assert calendar_lookup("cuando fue el GP de Las Vegas en 2025 y 2026", docs) is None


def test_calendario_nombre_ambiguo_cae_a_busqueda():
    # Tokens que tocan a dos carreras distintas sin ano: no se fuerza.
    from rag import calendar_lookup

    docs = [Document(id="r1", text="El Sao Paulo Grand Prix de la temporada 2024 se disputo el 2024-11-03. Gano Max Verstappen con Red Bull en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2024}),
            Document(id="r2", text="El Brazilian Grand Prix de la temporada 2021 se disputo el 2021-11-14. Gano Lewis Hamilton con Mercedes en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2021})]
    # "Brasil" toca a ambos nombres: sin ano es ambiguo, con ano no.
    assert calendar_lookup("cuando fue el GP de Brasil", docs) is None
    r = calendar_lookup("cuando fue el GP de Brasil en 2024", docs)
    assert r and "Sao Paulo Grand Prix" in r and "2024-11-03" in r, r


def test_calendario_cuenta_carreras():
    # "cuantas carreras hay en YYYY" cuenta los documentos race de la
    # temporada; la ultima temporada declara que puede ir incompleta.
    from rag import calendar_lookup

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2025 se disputo el 2025-03-16. Gano Lando Norris con McLaren en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r2", text="El Abu Dhabi Grand Prix de la temporada 2025 se disputo el 2025-12-07. Gano Max Verstappen con Red Bull en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2025}),
            Document(id="r3", text="El Australian Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"})]
    r = calendar_lookup("cuantas carreras hay en 2025", docs)
    assert r and "2 grandes premios" in r and "Bahrain Grand Prix" in r and "Abu Dhabi Grand Prix" in r, r
    # Sin ano: la temporada mas reciente, contada como incompleta posible.
    r = calendar_lookup("cuantas carreras lleva la temporada", docs)
    assert r and "Llevo indexadas 1 carreras de la temporada 2026" in r, r
    assert "Datos indexados" in r, r
    # Con ganador es terreno del recuento de victorias, no del calendario.
    assert calendar_lookup("cuantas carreras gano Verstappen en 2026", docs) is None
    assert calendar_lookup("cuantos puntos da ganar una carrera", docs) is None
    # Con protagonista (equipo/piloto) no se fuerza un recuento de temporada.
    assert calendar_lookup("cuantas carreras hay de Verstappen en 2026", docs) is None
    # Ano sin datos: ausencia con el rango de la base.
    r = calendar_lookup("cuantas carreras hay en 2031", docs)
    assert r and "2031" in r and "2026" in r, r


def test_calendario_proxima_carrera_es_honesta():
    # "cuando es la proxima carrera": los datos son de carreras ya
    # disputadas; la respuesta dice hasta donde llegan.
    from rag import calendar_lookup

    docs = [Document(id="r1", text="El Qatar Grand Prix de la temporada 2026 se disputo el 2026-11-29. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:28:00.000.",
                     metadata={"type": "race", "season": 2026})]
    r = calendar_lookup("cuando es la proxima carrera", docs)
    assert r and "no se puede saber" in r, r
    assert "Qatar Grand Prix" in r and "2026-11-29" in r, r


def test_calendario_en_datos_reales():
    # Esperados calculados del corpus, nunca fijados a mano.
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    import re as _re

    from rag import load_documents
    docs = load_documents(real)
    races = [d for d in docs if d.metadata.get("type") == "race"]
    assert races, "faltan carreras en el corpus"
    ultima_temporada = max(str(d.metadata.get("season")) for d in races)
    de_ultima = [d for d in races if str(d.metadata.get("season")) == ultima_temporada]
    qatar = next((d for d in de_ultima if "Qatar" in d.text), None)
    assert qatar is not None
    fecha = _re.search(r"(\d{4}-\d{2}-\d{2})", qatar.text).group(1)
    rag = F1Rag(real)
    a = rag.ask(f"cuando fue el GP de Qatar en {ultima_temporada}")
    assert fecha in a["answer"], a["answer"][:300]
    assert "Qatar Grand Prix" in a["answer"], a["answer"][:300]
    # La nota de cobertura aparece una sola vez.
    assert a["answer"].count("Datos indexados hasta el") == 1, a["answer"][:400]
    # El recuento de la ultima temporada sale del corpus.
    a = rag.ask(f"cuantas carreras hay en {ultima_temporada}")
    assert f"{len(de_ultima)} carreras" in a["answer"], a["answer"][:300]


def test_calendario_fecha_de_titulo_va_al_camino_normal():
    # "cuando se proclamo campeon X en 2026" no es una pregunta de fecha
    # de carrera: sin intencion positiva de carrera (palabra de carrera o
    # token que case con una carrera), calendar_lookup no responde ni fecha
    # ni ausencia calculada, y la consulta sigue el camino normal.
    from rag import BM25Index, calendar_lookup, corpus_coverage

    docs = [Document(id="r1", text="El Australian Grand Prix de la temporada 2026 se disputo el 2026-03-08. Gano Andrea Kimi Antonelli con Mercedes en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="c1", text="Andrea Kimi Antonelli (Mercedes) se proclamo matematicamente campeon del mundo de pilotos de Formula 1 de 2026 tras la carrera 19 de 23.",
                     metadata={"type": "champion", "season": 2026, "name": "Andrea Kimi Antonelli"}),
            Document(id="d1", text="Andrea Kimi Antonelli es un piloto.",
                     metadata={"type": "driver", "name": "Andrea Kimi Antonelli"})]
    assert calendar_lookup("cuando se proclamo campeon Antonelli en 2026", docs) is None
    assert calendar_lookup("cuando gano el mundial Mercedes en 2026", docs) is None
    assert calendar_lookup("en que fecha se decidio el campeonato de 2026", docs) is None
    # Y la pregunta de carrera con intencion positiva sigue respondiendo.
    r = calendar_lookup("cuando fue el GP de Australia en 2026", docs)
    assert r and "2026-03-08" in r, r
    # End to end: la fecha del titulo no es pisada por el calendario.
    rag = F1Rag.__new__(F1Rag)
    rag.documents = docs
    rag.index = BM25Index(docs)
    rag.coverage = corpus_coverage(docs)
    a = rag.ask("cuando se proclamo campeon Antonelli en 2026")
    assert "no consta" not in a["answer"], a["answer"][:300]


def test_calendario_hueco_interior_es_ausencia_sin_error():
    # Un corpus parcial con una temporada interior sin carreras fechadas
    # responde ausencia de datos, nunca una excepcion.
    from rag import calendar_lookup

    docs = [Document(id="r1", text="El Bahrain Grand Prix de la temporada 2023 se disputo el 2023-03-05. Gano Max Verstappen con Red Bull en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2023}),
            Document(id="r2", text="El Monaco Grand Prix de la temporada 2025 se disputo el 2025-05-25. Gano Lando Norris con McLaren en un tiempo de 1:30:00.000.",
                     metadata={"type": "race", "season": 2025})]
    r = calendar_lookup("cuando fue el GP de Monaco en 2024", docs)
    assert r and "2024" in r and "2023" in r and "2025" in r, r
    r = calendar_lookup("cuantas carreras hay en 2024", docs)
    assert r and "2024" in r, r


def test_cara_a_cara_pilotos_y_equipos():
    # "quien quedo por delante, X o Y" compara las filas de la
    # clasificacion de la temporada, con el que fue mejor primero.
    from rag import head_to_head

    docs = [Document(id="s1", text="En el campeonato de pilotos 2025, Lando Norris termino en posicion 1 con 423 puntos y 7 victorias.",
                     metadata={"type": "standing", "season": 2025}),
            Document(id="s2", text="En el campeonato de pilotos 2025, Max Verstappen termino en posicion 2 con 421 puntos y 8 victorias.",
                     metadata={"type": "standing", "season": 2025}),
            Document(id="s3", text="En el campeonato de pilotos 2026, Andrea Kimi Antonelli ocupa la posicion 1 con 442 puntos y 10 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="s4", text="En el campeonato de pilotos 2026, Lando Norris ocupa la posicion 4 con 284 puntos y 3 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="cs1", text="En el campeonato de constructores 2025, McLaren termino en posicion 1 con 833 puntos y 14 victorias.",
                     metadata={"type": "constructor_standing", "season": 2025, "name": "McLaren"}),
            Document(id="cs2", text="En el campeonato de constructores 2025, Ferrari termino en posicion 4 con 398 puntos y 0 victorias.",
                     metadata={"type": "constructor_standing", "season": 2025, "name": "Ferrari"}),
            Document(id="r1", text="El Abu Dhabi Grand Prix de la temporada 2026 se disputo el 2026-12-06. Gano Max Verstappen con Red Bull en un tiempo de 1:25:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Lando Norris es un piloto.", metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="d2", text="Max Verstappen es un piloto.", metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d3", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"}),
            Document(id="c1", text="McLaren es un equipo.", metadata={"type": "constructor", "name": "McLaren"}),
            Document(id="c2", text="Ferrari es un equipo.", metadata={"type": "constructor", "name": "Ferrari"})]
    # Temporada cerrada, orden correcto aunque la pregunta los de al reves.
    r = head_to_head("quien quedo por delante, Verstappen o Norris en 2025", docs)
    assert r and "Lando Norris quedo por delante de Max Verstappen" in r, r
    assert "posicion 1 con 423 puntos" in r and "posicion 2 con 421 puntos" in r, r
    assert "Datos indexados" not in r, r  # temporada cerrada: sin nota
    # Sin ano: ultima temporada, en presente y con nota de cobertura.
    r = head_to_head("quien va mejor, Norris o Antonelli", docs)
    assert r and "Andrea Kimi Antonelli va por delante de Lando Norris" in r, r
    assert "Datos indexados hasta el Abu Dhabi Grand Prix, 2026-12-06." in r, r
    # Equipos: campeonato de constructores.
    r = head_to_head("quien quedo por delante, Ferrari o McLaren en 2025", docs)
    assert r and "McLaren quedo por delante de Ferrari" in r, r
    assert "campeonato de constructores" in r, r
    # Guardas: carrera concreta, dos anos y un solo nombre no se calculan.
    assert head_to_head("quien quedo por delante en el GP de Abu Dabi, Norris o Antonelli", docs) is None
    assert head_to_head("quien quedo por delante, Norris o Verstappen en 2025 y 2026", docs) is None
    assert head_to_head("quien quedo por delante, Norris", docs) is None
    # Ano sin clasificacion: ausencia con el rango de la base.
    r = head_to_head("quien quedo por delante, Norris o Verstappen en 2031", docs)
    assert r and "2031" in r and "2026" in r, r
    # Pareja con un solo miembro clasificado: se dice, no se inventa.
    r = head_to_head("quien quedo por delante, Norris o Verstappen en 2026", docs)
    assert r and "solo Lando Norris aparece" in r, r


def test_cara_a_cara_ambigua_no_se_fuerza():
    # Un nombre compartido por dos pilotos CON fila esa temporada: la
    # temporada ya no desempata y la comparativa no se calcula.
    from rag import head_to_head

    docs = [Document(id="s1", text="En el campeonato de pilotos 2026, Andrea Kimi Antonelli ocupa la posicion 1 con 442 puntos y 10 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="s2", text="En el campeonato de pilotos 2026, Kimi Raikkonen ocupa la posicion 9 con 50 puntos y 0 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="s3", text="En el campeonato de pilotos 2026, Lando Norris ocupa la posicion 4 con 284 puntos y 3 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="r1", text="El Abu Dhabi Grand Prix de la temporada 2026 se disputo el 2026-12-06. Gano Max Verstappen con Red Bull en un tiempo de 1:25:00.000.",
                     metadata={"type": "race", "season": 2026}),
            Document(id="d1", text="Kimi Raikkonen es un piloto.", metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d2", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"}),
            Document(id="d3", text="Lando Norris es un piloto.", metadata={"type": "driver", "name": "Lando Norris"})]
    # "Kimi" toca a dos pilotos con fila en 2026: tres candidatos, no se fuerza.
    assert head_to_head("quien quedo por delante, Kimi o Norris en 2026", docs) is None
    # Con el apellido si se calcula (desempata a Antonelli).
    r = head_to_head("quien quedo por delante, Antonelli o Norris en 2026", docs)
    assert r and "Andrea Kimi Antonelli" in r and "Lando Norris" in r, r


def test_cara_a_cara_en_datos_reales():
    # Esperados calculados del corpus, nunca fijados a mano.
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    import re as _re

    from rag import load_documents
    docs = load_documents(real)
    temporadas = sorted(str(d.metadata.get("season")) for d in docs
                        if d.metadata.get("type") == "standing")
    ultima = temporadas[-1]
    filas = []
    for d in docs:
        if d.metadata.get("type") == "standing" and str(d.metadata.get("season")) == ultima:
            m = _re.search(r", (.+?) (?:ocupa la posicion|termino en posicion) (\d+) con ([\d.]+) puntos", d.text)
            if m:
                filas.append((int(m.group(2)), m.group(1), m.group(3)))
    filas.sort()
    assert len(filas) >= 2, "faltan filas de clasificacion en el corpus"
    (pa, na, ptsa), (pb, nb, ptsb) = filas[0], filas[1]
    rag = F1Rag(real)
    # La pregunta los nombra al reves a posta: la respuesta los ordena.
    a = rag.ask(f"quien quedo por delante en {ultima}, {nb} o {na}")
    assert na in a["answer"] and nb in a["answer"], a["answer"][:300]
    assert a["answer"].index(na) < a["answer"].index(nb), a["answer"][:300]
    assert f"posicion {pa}" in a["answer"] and f"posicion {pb}" in a["answer"], a["answer"][:300]
    assert a["answer"].count("Datos indexados hasta el") == 1, a["answer"][:400]


def test_campeon_a_secas_es_el_de_pilotos():
    # "El campeon" sin mas se refiere al de pilotos; solo cuando la
    # consulta habla de constructores/escuderia/equipo gana esa ficha.
    from rag import BM25Index, Document
    docs = [Document(id="champion-2026-drivers",
                     text="Andrea Kimi Antonelli (Mercedes) gano el campeonato del mundo de "
                          "pilotos de Formula 1 de 2026 con 442 puntos y 10 victorias. "
                          "Es el campeon del mundo de F1 de 2026.",
                     metadata={"type": "champion", "season": 2026}),
            Document(id="champion-2026-constructors",
                     text="Mercedes gano el campeonato del mundo de constructores de "
                          "Formula 1 de 2026 con 736 puntos y 13 victorias. "
                          "Es el campeon del mundo de constructores de F1 de 2026.",
                     metadata={"type": "champion", "season": 2026})]
    index = BM25Index(docs)
    r = index.search("quien es el campeon mas reciente", top_k=1)
    assert r and r[0][0].id == "champion-2026-drivers", r[0][0].id
    r = index.search("quien es el campeon de constructores", top_k=1)
    assert r and r[0][0].id == "champion-2026-constructors", r[0][0].id
    r = index.search("que escuderia fue campeona", top_k=1)
    assert r and r[0][0].id == "champion-2026-constructors", r[0][0].id


def test_cara_a_cara_referente_explicito_sin_fila():
    # Cada mencion se asocia a su referente ANTES de mirar filas:
    # "Kimi Antonelli" es Antonelli (nombre completo), no Raikkonen
    # aunque comparta "Kimi". Si ese referente explicito no tiene fila
    # en la temporada pedida, la respuesta declara la ausencia en vez
    # de sustituirlo por el otro Kimi.
    from rag import head_to_head

    docs = [Document(id="s1", text="En el campeonato de pilotos 2021, Kimi Raikkonen termino en posicion 16 con 10 puntos y 0 victorias.",
                     metadata={"type": "standing", "season": 2021}),
            Document(id="s2", text="En el campeonato de pilotos 2021, Fernando Alonso termino en posicion 10 con 81 puntos y 0 victorias.",
                     metadata={"type": "standing", "season": 2021}),
            Document(id="s3", text="En el campeonato de pilotos 2026, Andrea Kimi Antonelli ocupa la posicion 1 con 442 puntos y 10 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="d1", text="Kimi Raikkonen es un piloto.", metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d2", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"}),
            Document(id="d3", text="Fernando Alonso es un piloto.", metadata={"type": "driver", "name": "Fernando Alonso"})]
    # Nombre completo explicito sin fila en 2021: ausencia, no Kimi
    # Raikkonen por la puerta de atras.
    r = head_to_head("quien quedo por delante, Kimi Antonelli o Alonso, en 2021", docs)
    assert r and "Fernando Alonso" in r and "Antonelli" in r, r
    assert "Raikkonen" not in r, r
    assert "no tiene fila indexada" in r, r
    # Solo apellido: mismo respeto al referente explicito.
    r = head_to_head("quien quedo por delante, Antonelli o Alonso en 2021", docs)
    assert r and "Antonelli" in r and "no tiene fila indexada" in r, r
    assert "Raikkonen" not in r, r
    # "Kimi" a secas si lo desempata la temporada: Raikkonen en 2021,
    # Antonelli en 2026 (y Alonso, sin fila en 2026, sale nombrado como
    # ausencia).
    r = head_to_head("quien quedo por delante, Kimi o Alonso en 2021", docs)
    assert r and "Kimi Raikkonen" in r and "Fernando Alonso" in r, r
    r = head_to_head("quien va por delante, Kimi o Alonso, en 2026", docs)
    assert r and "Andrea Kimi Antonelli" in r and "Alonso" in r, r
    assert "no tiene fila indexada" in r, r


def test_mejor_temporada_calculada():
    # "cual fue la mejor/peor temporada de X" se calcula leyendo todas
    # las filas de clasificacion de ese referente y declara el rango de
    # la base; sin forzar nunca.
    from rag import best_season

    docs = [Document(id="s1", text="En el campeonato de pilotos 2024, Max Verstappen termino en posicion 1 con 437 puntos y 9 victorias.",
                     metadata={"type": "standing", "season": 2024}),
            Document(id="s2", text="En el campeonato de pilotos 2025, Max Verstappen termino en posicion 2 con 421 puntos y 8 victorias.",
                     metadata={"type": "standing", "season": 2025}),
            Document(id="s3", text="En el campeonato de pilotos 2026, Max Verstappen ocupa la posicion 1 con 442.5 puntos y 10 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="s4", text="En el campeonato de pilotos 2026, Andrea Kimi Antonelli ocupa la posicion 2 con 300 puntos y 2 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "standing", "season": 2026}),
            Document(id="s5", text="En el campeonato de pilotos 2024, Kimi Raikkonen termino en posicion 18 con 4 puntos y 0 victorias.",
                     metadata={"type": "standing", "season": 2024}),
            Document(id="cs1", text="En el campeonato de constructores 2025, McLaren termino en posicion 1 con 833 puntos y 14 victorias.",
                     metadata={"type": "constructor_standing", "season": 2025, "name": "McLaren"}),
            Document(id="cs2", text="En el campeonato de constructores 2026, McLaren ocupa la posicion 2 con 600 puntos y 6 victorias tras la carrera 23 de 23 (Abu Dhabi Grand Prix, 2026-12-06), a fecha de 2026-12-07. La temporada aun esta en curso.",
                     metadata={"type": "constructor_standing", "season": 2026, "name": "McLaren"}),
            Document(id="d1", text="Max Verstappen es un piloto.", metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"}),
            Document(id="d3", text="Kimi Raikkonen es un piloto.", metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="c1", text="McLaren es un equipo.", metadata={"type": "constructor", "name": "McLaren"})]
    # Mejor: gana la de mas puntos (los decimales cuentan: 442.5 > 437).
    cov = {"ultima_carrera": "Abu Dhabi Grand Prix", "fecha": "2026-12-06"}
    r = best_season("cual fue la mejor temporada de Verstappen", docs,
                    coverage=cov)
    assert r and "la mejor temporada de Max Verstappen fue la de 2026" in r, r
    assert "442.5 puntos" in r and "2024 a 2026" in r, r
    assert "Datos indexados hasta el Abu Dhabi Grand Prix" in r, r  # ultima en curso
    # Peor: la de menos puntos.
    r = best_season("cual fue la peor temporada de Verstappen", docs)
    assert r and "la peor temporada de Max Verstappen fue la de 2025" in r, r
    # Equipos: campeonato de constructores.
    r = best_season("cual fue la mejor temporada de McLaren", docs)
    assert r and "la mejor temporada de McLaren fue la de 2025" in r, r
    assert "campeonato de constructores" in r, r
    # "Kimi" a secas vale para dos: no se fuerza.
    assert best_season("cual fue la mejor temporada de Kimi", docs) is None
    # Apellido unico si resuelve.
    r = best_season("cual fue la mejor temporada de Antonelli", docs)
    assert r and "Andrea Kimi Antonelli" in r and "2026" in r, r
    # Una sola temporada en la base: se dice que es la unica.
    r = best_season("cual fue la mejor temporada de Kimi Raikkonen", docs)
    assert r and "solo tiene una temporada" in r and "2024" in r, r
    # Guardas: ano o carrera concreta caen al camino de busqueda.
    assert best_season("cual fue la mejor temporada de Verstappen en 2025", docs) is None


def test_mejor_temporada_en_datos_reales():
    # Esperados calculados del corpus, nunca fijados a mano.
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    import re as _re

    from rag import best_season, load_documents
    docs = load_documents(real)
    filas = {}
    for d in docs:
        if d.metadata.get("type") != "standing":
            continue
        m = _re.search(r"campeonato de pilotos (\d{4}), (.+?) (?:ocupa la posicion|termino en posicion) (\d+) con ([\d.]+) puntos(?: y (\d+) victorias)?", d.text)
        if m:
            filas.setdefault(m.group(2), []).append((m.group(1), float(m.group(4)), int(m.group(5) or 0)))
    # El piloto con mas temporadas en la base: su mejor es la de mas puntos.
    nombre = max(filas, key=lambda n: len(filas[n]))
    mejor = max(filas[nombre], key=lambda f: (f[1], f[2]))
    r = best_season(f"cual fue la mejor temporada de {nombre}", docs)
    assert r and f"fue la de {mejor[0]}" in r, (r, mejor)
    assert f"{mejor[1]:g} puntos" in r, r


def test_mejor_temporada_metrica_explicita():
    # El criterio por defecto son los puntos; si la pregunta pide
    # victorias o posicion, manda esa metrica (Ocon 2021/2022: 74 pts y
    # 1 victoria frente a 92 pts y 0 victorias — el orden por puntos y
    # el orden por victorias difieren). Una metrica explicita no
    # admitida no se sustituye por puntos: se declara.
    from rag import best_season

    docs = [Document(id="s1", text="En el campeonato de pilotos 2021, Esteban Ocon termino en posicion 11 con 74 puntos y 1 victorias.",
                     metadata={"type": "standing", "season": 2021}),
            Document(id="s2", text="En el campeonato de pilotos 2022, Esteban Ocon termino en posicion 8 con 92 puntos y 0 victorias.",
                     metadata={"type": "standing", "season": 2022}),
            Document(id="d1", text="Esteban Ocon es un piloto.", metadata={"type": "driver", "name": "Esteban Ocon"})]
    # Por defecto, puntos: 2022.
    r = best_season("cual fue la mejor temporada de Ocon", docs)
    assert r and "fue la de 2022" in r and "92 puntos" in r, r
    # Explicita, victorias: 2021, aunque tenga menos puntos.
    r = best_season("mejor temporada en victorias de Ocon", docs)
    assert r and "en victorias fue la de 2021" in r and "74 puntos" in r, r
    # "mas/menos" son stopwords y no llegan a los tokens: mismo resultado.
    r = best_season("temporada con mas victorias de Ocon", docs)
    assert r and "en victorias fue la de 2021" in r, r
    r = best_season("temporada con menos victorias de Ocon", docs)
    assert r and "la peor temporada" in r and "2022" in r, r
    # Posicion explicita: 2022 (posicion 8 < 11).
    r = best_season("mejor temporada en posicion de Ocon", docs)
    assert r and "en posicion fue la de 2022" in r, r
    # Puntos explicitos: mismo criterio que el defecto, y se nombra o no segun formulacion.
    r = best_season("temporada con mas puntos de Ocon", docs)
    assert r and "fue la de 2022" in r, r
    # Metrica explicita no admitida: se declara, no se sustituye por puntos.
    r = best_season("temporada con mas podios de Ocon", docs)
    assert r and "solo la calculo por puntos, victorias o posicion" in r, r
    assert "2022" not in r and "2021" not in r, r


def test_victoria_en_singular_en_respuestas_de_campeonato():
    from rag import best_season, standing_lookup

    referencias = [("pilotos", "Esteban Ocon", "standing", "driver", "Ocon"),
                   ("constructores", "Alpine", "constructor_standing", "constructor", "Alpine")]
    for campeonato, nombre, tipo_fila, tipo_ref, consulta in referencias:
        # Acepta la frase antigua que genera el corpus y el singular natural.
        for sufijo in ("victorias", "victoria"):
            docs = [Document(id="s", text=(f"En el campeonato de {campeonato} 2021, "
                             f"{nombre} termino en posicion 5 con 100 puntos y 1 {sufijo}."),
                             metadata={"type": tipo_fila, "season": 2021}),
                    Document(id="ref", text=nombre, metadata={"type": tipo_ref, "name": nombre})]
            r = standing_lookup(f"cuantos puntos tiene {consulta} en 2021", docs)
            assert r and "100 puntos y 1 victoria." in r, r
            r = best_season(f"mejor temporada de {consulta}", docs)
            assert r and "100 puntos y 1 victoria en el campeonato" in r, r


def test_racha_de_victorias():
    # "mayor racha de X" / "que racha lleva X" recorren las carreras en
    # orden y cuentan las ganadas seguidas, declarando el rango de la
    # base; sin forzar nunca.
    from rag import win_streak

    def race(sid, nombre, season, fecha, ganador, equipo, ronda):
        return Document(id=sid,
                        text=f"El {nombre} de la temporada {season} se disputo el {fecha}. Gano {ganador} con {equipo} en un tiempo de 1:25:00.000.",
                        metadata={"type": "race", "season": season, "round": ronda})

    docs = [race("r1", "Bahrain Grand Prix", 2025, "2025-03-02", "Max Verstappen", "Red Bull", 1),
            race("r2", "Saudi Arabian Grand Prix", 2025, "2025-03-09", "Max Verstappen", "Red Bull", 2),
            race("r3", "Australian Grand Prix", 2025, "2025-03-16", "Lando Norris", "McLaren", 3),
            race("r4", "Japanese Grand Prix", 2025, "2025-04-06", "Max Verstappen", "Red Bull", 4),
            race("r5", "Miami Grand Prix", 2026, "2026-05-03", "Lando Norris", "McLaren", 1),
            race("r6", "Monaco Grand Prix", 2026, "2026-05-24", "Lando Norris", "McLaren", 2),
            race("r7", "Spanish Grand Prix", 2026, "2026-06-01", "Lando Norris", "McLaren", 3),
            Document(id="d1", text="Max Verstappen es un piloto.", metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Lando Norris es un piloto.", metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="d3", text="Kimi Raikkonen es un piloto.", metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d4", text="Andrea Kimi Antonelli es un piloto.", metadata={"type": "driver", "name": "Andrea Kimi Antonelli"}),
            Document(id="c1", text="Red Bull es un equipo.", metadata={"type": "constructor", "name": "Red Bull"})]
    cov = {"ultima_carrera": "Spanish Grand Prix", "fecha": "2026-06-01"}
    # Mayor racha: las dos primeras de 2025 (la tercera la gano otro).
    r = win_streak("cual es la mayor racha de victorias de Verstappen", docs)
    assert r and "2 victorias seguidas" in r and "Bahrain" in r and "Saudi" in r, r
    assert "2025 a 2026" in r, r
    # Racha viva: Norris cierra la base con 3 seguidas.
    r = win_streak("que racha lleva Norris", docs, coverage=cov)
    assert r and "lleva al menos 3 victorias seguidas" in r and "2026" in r, r
    assert "Datos indexados hasta el Spanish Grand Prix" in r, r
    # Racha viva en cero: se dice, con quien gano la ultima.
    r = win_streak("que racha lleva Verstappen", docs, coverage=cov)
    assert r and "no lleva ninguna" in r and "Lando Norris" in r, r
    # Equipo: Red Bull gano 3 de las 4 primeras de 2025.
    r = win_streak("mayor racha de Red Bull", docs)
    assert r and "2 victorias seguidas" in r, r
    # "seguidas/consecutivas" con victoria tambien disparan (plurales
    # se singularizan al tokenizar).
    r = win_streak("cuantas victorias seguidas tiene Verstappen", docs)
    assert r and "2 victorias seguidas" in r, r
    # Una temporada acota la racha; temporada sin carreras es ausencia.
    r = win_streak("racha de Norris en 2025", docs)
    assert r and "1 victoria" in r and "2025" in r, r
    r = win_streak("racha de Norris en 2031", docs)
    assert r and "2031" in r and "2025 a 2026" in r, r
    # "Kimi" a secas no se fuerza; sin nombre no hay calculo.
    assert win_streak("mayor racha de Kimi", docs) is None
    assert win_streak("cual es la mayor racha de victorias", docs) is None


def test_racha_no_salta_huecos():
    from rag import win_streak

    piloto = Document("p", "Lando Norris", {"type": "driver", "name": "Lando Norris"})

    def carrera(ano, ronda, dia, ganador="Lando Norris"):
        resultado = f"Gano {ganador} con McLaren en un tiempo de 1:25:00.000." if ganador else ""
        return Document(f"race-{ano}-r{ronda}",
                        f"El GP {ronda} de la temporada {ano} se disputo el {ano}-{dia}. {resultado}",
                        {"type": "race", "season": ano, "round": ronda})

    r1, r3 = carrera(2025, 1, "03-16"), carrera(2025, 3, "04-06")
    consulta = "que racha lleva Norris"
    r = win_streak(consulta, [piloto, r3, r1])
    assert "al menos 1" in r and "huecos" in r and "2 victorias" not in r, r
    r = win_streak("mayor racha de Norris", [piloto, r3, r1])
    assert "1 victoria" in r and "huecos" in r and "nunca" not in r, r
    r = win_streak(consulta, [piloto, r3, carrera(2025, 2, "03-23", "Max Verstappen"), r1])
    assert "lleva 1" in r and "huecos" not in r and "al menos" not in r, r
    r = win_streak(consulta, [piloto, r1, carrera(2025, 2, "03-23", None)])
    assert "No puedo confirmar" in r and "huecos" in r, r
    for docs in ([piloto], [piloto, carrera(2025, 2, "03-23", None)]):
        r = win_streak("racha de Norris en 2025", docs)
        assert "No tengo resultados" in r and "2025" in r, r

    inicio = carrera(2026, 1, "03-08")
    r = win_streak(consulta, [piloto, inicio, carrera(2025, 23, "11-30")])
    assert "al menos 1" in r and "huecos" in r, r
    r = win_streak(consulta, [piloto, inicio, carrera(2025, 24, "12-07")])
    assert "2 victorias" in r and "2025" in r and "2026" in r, r
    r = win_streak(consulta, [piloto, inicio, carrera(2024, 24, "12-08")])
    assert "al menos 1" in r and "huecos" in r, r


def test_racha_en_datos_reales():
    # Esperados calculados del corpus, nunca fijados a mano.
    real = DATA.parent / "f1_data.jsonl"
    if not real.exists():
        return
    import re as _re

    from rag import load_documents, win_streak
    docs = load_documents(real)
    carreras = []
    for d in docs:
        if d.metadata.get("type") != "race":
            continue
        m = _re.search(r"Gano (.+?) con .+? en un tiempo", d.text)
        f = _re.search(r"(\d{4}-\d{2}-\d{2})", d.text)
        if m and f:
            carreras.append((str(d.metadata.get("season")), f.group(0), m.group(1)))
    carreras.sort()
    # El piloto con mas victorias: su racha esperada se calcula a mano.
    from collections import Counter
    ganadores = Counter(c[2] for c in carreras)
    piloto = ganadores.most_common(1)[0][0]
    mejor = cur = 0
    for c in carreras:
        cur = cur + 1 if c[2] == piloto else 0
        mejor = max(mejor, cur)
    r = win_streak(f"cual es la mayor racha de victorias de {piloto}", docs)
    assert r and f"{mejor} victorias seguidas" in r, (r, piloto, mejor)


def test_bm25_alias_de_gp_solo_con_referente_claro():
    from rag import BM25Index, _gp_alias_matches

    def carrera(id_, nombre, ano):
        return Document(id_, f"El {nombre} de la temporada {ano} se disputo. Gano un piloto.",
                        {"type": "race", "season": ano})

    hungary = carrera("hu21", "Hungarian Grand Prix", 2021)
    hungary_next = carrera("hu22", "Hungarian Grand Prix", 2022)
    singapore = carrera("sg23", "Singapore Grand Prix", 2023)
    bahrain = carrera("bh21", "Bahrain Grand Prix", 2021)
    bahrain_alt = carrera("bh21-alt", "Bahrain Grand Prix in Malaysia", 2021)
    no_carrera = Document("hist", "Un piloto nacio en Hungria en 2021.", {"type": "history"})
    index = BM25Index([hungary_next, singapore, bahrain_alt, bahrain, no_carrera, hungary])
    for pregunta, esperado in [
        ("¿Quién ganó el GP de Hungría de 2021?", "hu21"),
        ("¿Quién ganó el Gran Premio de Singapur de 2023?", "sg23"),
    ]:
        assert index.search(pregunta, top_k=1)[0][0].id == esperado
    for pregunta, years in [
        ("Qué piloto nació en Hungría en 2021", {"2021"}),
        ("Dónde se corre el GP de Hungría", set()),
        ("Quién ganó el GP de Baréin en 2021", {"2021"}),
        ("Quién ganó el GP de Hungría o Singapur", set()),
        ("Quién ganó el GP de Hungría en 2021 y 2022", {"2021", "2022"}),
        ("Quién ganó el GP de Hungría en 2030", {"2030"}),
    ]:
        assert not _gp_alias_matches(pregunta, index.races, years)[2], pregunta
    assert index.search("Qué piloto nació en Hungría en 2021", top_k=1)[0][0].id == "hist"


def test_cli_lista_fragmentos_recuperados():
    import json
    import os
    import subprocess
    import tempfile

    cli = Path(__file__).resolve().parents[1] / "src" / "ask.py"
    with tempfile.TemporaryDirectory() as cwd:
        corpus = Path(cwd) / "corpus.jsonl"
        corpus.write_text(json.dumps({"id": "ejemplo-drs", "text": "DRS: abre el aleron."}) + "\n",
                          encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("OPENAI_API_KEY", None)
        cmd = [sys.executable, str(cli), "--data", str(corpus), "--retriever", "bm25"]

        def run(*args, entrada=None, check=True):
            return subprocess.run(cmd + list(args), input=entrada, check=check,
                                  capture_output=True, encoding="utf-8", cwd=cwd,
                                  env=env, timeout=15)

        assert "Fragmentos recuperados:" not in run("que es DRS").stdout
        sources = run("--sources", "--top-k", "1", "que es DRS").stdout
        assert "[1] ejemplo-drs  DRS: abre el aleron." in sources, sources
        assert json.loads(run("--json", "DRS").stdout)["sources"][0]["id"] == "ejemplo-drs"
        assert "No se encontraron fragmentos." in run("--sources", "unicornio").stdout
        assert "[1] ejemplo-drs" in run("--sources", entrada="DRS\nsalir\n").stdout
        assert run("--json", "--sources", "DRS", check=False).returncode == 2


def test_comparativa_historica_de_victorias():
    # "quien ha ganado mas carreras, X o Y" sin temporada: recuento de
    # todas las temporadas indexadas, con el rango de la base declarado.
    from rag import career_comparison

    def race(sid, gp, season, fecha, ganador, equipo):
        return Document(id=sid, text=(f"El {gp} Grand Prix de la temporada {season} se disputo el {fecha}. "
                                      f"Gano {ganador} con {equipo} en un tiempo de 1:30:00.000."),
                        metadata={"type": "race", "season": season})

    docs = [race("r1", "Bahrain", 2024, "2024-03-02", "Max Verstappen", "Red Bull"),
            race("r2", "Monaco", 2024, "2024-05-26", "Max Verstappen", "Red Bull"),
            race("r3", "Monza", 2025, "2025-09-07", "Max Verstappen", "Red Bull"),
            race("r4", "Silverstone", 2025, "2025-07-06", "Lando Norris", "McLaren"),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="t1", text="McLaren es un equipo.",
                     metadata={"type": "constructor", "name": "McLaren"}),
            Document(id="t2", text="Red Bull es un equipo.",
                     metadata={"type": "constructor", "name": "Red Bull"})]
    r = career_comparison("quien ha ganado mas carreras, Verstappen o Norris", docs)
    assert r and "En los datos indexados (2024 a 2025)" in r, r
    assert "Max Verstappen suma 3 victorias" in r, r
    assert "Lando Norris suma 1 victoria" in r, r
    assert "Max Verstappen va por delante" in r, r
    r = career_comparison("quien ha ganado mas carreras, Norris o Verstappen", docs)
    assert r and r.index("Lando Norris") < r.index("Max Verstappen"), r
    r = career_comparison("quien ha ganado mas carreras, McLaren o Red Bull", docs)
    assert r and "Red Bull suma 3 victorias" in r and "McLaren suma 1 victoria" in r, r
    assert "Red Bull va por delante" in r, r
    docs_empate = docs + [race("r5", "Spa", 2025, "2025-07-27", "Lando Norris", "McLaren"),
                          race("r6", "Suzuka", 2025, "2025-04-06", "Lando Norris", "McLaren")]
    r = career_comparison("quien ha ganado mas carreras, Verstappen o Norris", docs_empate)
    assert r and "van empatados" in r, r
    docs_uno_cero = docs[:3] + [docs[4], docs[5]]
    r = career_comparison("quien ha ganado mas carreras, Verstappen o Norris", docs_uno_cero)
    assert r and "Lando Norris no ha ganado ninguna carrera" in r, r
    docs_cero = [race("r1", "Bahrain", 2024, "2024-03-02", "Max Verstappen", "Red Bull"),
                 Document(id="d2", text="Lando Norris es un piloto.",
                          metadata={"type": "driver", "name": "Lando Norris"}),
                 Document(id="d3", text="Fernando Alonso es un piloto.",
                          metadata={"type": "driver", "name": "Fernando Alonso"})]
    r = career_comparison("quien ha ganado mas carreras, Alonso o Norris", docs_cero)
    assert r and "ni Fernando Alonso ni Lando Norris han ganado ninguna carrera" in r, r
    from rag import BM25Index, corpus_coverage

    rag = F1Rag.__new__(F1Rag)
    rag.documents = docs
    rag.index = BM25Index(docs)
    rag.coverage = corpus_coverage(docs)
    a = rag.ask("quien ha ganado mas carreras, Verstappen o Norris")
    assert "Max Verstappen suma 3 victorias" in a["answer"], a["answer"]
    assert a["answer"].count("Datos indexados hasta el") == 1, a["answer"]


def test_comparativa_historica_no_se_sale_de_su_terreno():
    # La comparativa historica no sustituye a las respuestas que ya
    # existian: con temporada, actualidad, carrera concreta, apodo
    # ambiguo o una sola mencion, la pregunta sigue su camino.
    from rag import career_comparison

    def race(sid, gp, season, fecha, ganador, equipo):
        return Document(id=sid, text=(f"El {gp} Grand Prix de la temporada {season} se disputo el {fecha}. "
                                      f"Gano {ganador} con {equipo} en un tiempo de 1:30:00.000."),
                        metadata={"type": "race", "season": season})

    docs = [race("r1", "Bahrain", 2024, "2024-03-02", "Max Verstappen", "Red Bull"),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="d3", text="Kimi Raikkonen es un piloto.",
                     metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d4", text="Andrea Kimi Antonelli es un piloto.",
                     metadata={"type": "driver", "name": "Andrea Kimi Antonelli"})]
    assert career_comparison(
        "quien ha ganado mas carreras en 2024, Verstappen o Norris", docs) is None
    assert career_comparison(
        "quien ha ganado mas carreras esta temporada, Verstappen o Norris", docs) is None
    assert career_comparison(
        "quien ha ganado mas carreras en Bahrain, Verstappen o Norris", docs) is None
    assert career_comparison(
        "quien ha ganado mas carreras, Kimi o Norris", docs) is None
    assert career_comparison("quien ha ganado mas carreras, Verstappen", docs) is None
    assert career_comparison("quien ha ganado mas carreras", docs) is None
    assert career_comparison(
        "quien ha sumado mas puntos, Verstappen o Norris", docs) is None
    assert career_comparison(
        "compara las victorias de Verstappen y Norris", docs) is None


def test_comparativa_historica_filtrada_por_constructor():
    # "quien ha ganado mas carreras con <equipo>, X o Y" cuenta solo lo
    # ganado con ese constructor: el filtro puede cambiar el lider.
    from rag import career_comparison

    def race(sid, gp, season, fecha, ganador, equipo):
        return Document(id=sid, text=(f"El {gp} Grand Prix de la temporada {season} se disputo el {fecha}. "
                                      f"Gano {ganador} con {equipo} en un tiempo de 1:30:00.000."),
                        metadata={"type": "race", "season": season})

    docs = [race("r1", "Bahrain", 2024, "2024-03-02", "Lewis Hamilton", "Mercedes"),
            race("r2", "Silverstone", 2024, "2024-07-07", "Lewis Hamilton", "Mercedes"),
            race("r3", "Monza", 2025, "2025-09-07", "Lewis Hamilton", "Ferrari"),
            race("r4", "Monaco", 2025, "2025-05-25", "Charles Leclerc", "Ferrari"),
            race("r5", "Spa", 2025, "2025-07-27", "Charles Leclerc", "Ferrari"),
            Document(id="d1", text="Lewis Hamilton es un piloto.",
                     metadata={"type": "driver", "name": "Lewis Hamilton"}),
            Document(id="d2", text="Charles Leclerc es un piloto.",
                     metadata={"type": "driver", "name": "Charles Leclerc"}),
            Document(id="t1", text="Ferrari es un equipo.",
                     metadata={"type": "constructor", "name": "Ferrari"}),
            Document(id="t2", text="Mercedes es un equipo.",
                     metadata={"type": "constructor", "name": "Mercedes"}),
            Document(id="t3", text="Alpine F1 Team es un equipo.",
                     metadata={"type": "constructor", "name": "Alpine F1 Team"})]
    # Sin filtro manda Hamilton (3 a 2).
    r = career_comparison("quien ha ganado mas carreras, Hamilton o Leclerc", docs)
    assert r and "Lewis Hamilton suma 3 victorias" in r, r
    assert "Charles Leclerc suma 2 victorias" in r, r
    assert "Lewis Hamilton va por delante" in r, r
    # Con Ferrari manda Leclerc (2 a 1) y la frase dice el filtro.
    r = career_comparison(
        "quien ha ganado mas carreras con Ferrari, Hamilton o Leclerc", docs)
    assert r and "con Ferrari, Lewis Hamilton suma 1 victoria" in r, r
    assert "Charles Leclerc suma 2 victorias" in r, r
    assert "Charles Leclerc va por delante" in r, r
    # Cero medido con el filtro: el piloto no desaparece de la frase.
    r = career_comparison(
        "quien ha ganado mas carreras con Mercedes, Hamilton o Leclerc", docs)
    assert r and "Lewis Hamilton suma 2 victorias" in r, r
    assert "Charles Leclerc no ha ganado ninguna carrera" in r, r
    assert "Lewis Hamilton va por delante" in r, r
    # Ninguno de los dos con ese equipo: se declara, no se inventa.
    r = career_comparison(
        "quien ha ganado mas carreras con Alpine, Hamilton o Leclerc", docs)
    assert r and ("ni Lewis Hamilton ni Charles Leclerc han ganado ninguna "
                  "carrera con Alpine F1 Team") in r, r
    # Dos constructores en una comparativa de pilotos: no se reparte en
    # silencio, la pregunta sigue su camino normal.
    assert career_comparison(
        "quien ha ganado mas carreras con Ferrari o Mercedes, Hamilton o Leclerc",
        docs) is None
    # Una comparativa de equipos no deja fuera a los pilotos nombrados.
    assert career_comparison(
        "quien ha ganado mas carreras, Ferrari o Leclerc", docs) is None
    # Equipo contra equipo no cambia por el filtro.
    r = career_comparison("quien ha ganado mas carreras, Ferrari o Mercedes", docs)
    assert r and "Ferrari suma 3 victorias" in r and "Mercedes suma 2 victorias" in r, r
    assert "Ferrari va por delante" in r, r
    assert "con " not in r, r


def test_recuento_de_victorias_filtrado_por_constructor():
    # "cuantas carreras gano X con <equipo>" cuenta solo lo ganado con
    # ese constructor y lo dice; con dos equipos no se fuerza.
    from rag import count_wins

    def race(sid, gp, season, fecha, ganador, equipo):
        return Document(id=sid, text=(f"El {gp} Grand Prix de la temporada {season} se disputo el {fecha}. "
                                      f"Gano {ganador} con {equipo} en un tiempo de 1:30:00.000."),
                        metadata={"type": "race", "season": season})

    docs = [race("r1", "Bahrain", 2024, "2024-03-02", "Lewis Hamilton", "Mercedes"),
            race("r2", "Silverstone", 2024, "2024-07-07", "Lewis Hamilton", "Mercedes"),
            race("r3", "Barcelona", 2025, "2025-06-01", "Lewis Hamilton", "Ferrari"),
            race("r4", "Monaco", 2025, "2025-05-25", "Charles Leclerc", "Ferrari"),
            Document(id="d1", text="Lewis Hamilton es un piloto.",
                     metadata={"type": "driver", "name": "Lewis Hamilton"}),
            Document(id="d2", text="Lando Norris es un piloto.",
                     metadata={"type": "driver", "name": "Lando Norris"}),
            Document(id="t1", text="Ferrari es un equipo.",
                     metadata={"type": "constructor", "name": "Ferrari"}),
            Document(id="t2", text="Mercedes es un equipo.",
                     metadata={"type": "constructor", "name": "Mercedes"})]
    # Sin filtro, el recuento de siempre.
    r = count_wins("cuantas carreras gano Hamilton", docs)
    assert r and "Lewis Hamilton gano 3 carreras" in r, r
    assert "con Ferrari" not in r, r
    # Con constructor, solo lo ganado con ese equipo, y se dice.
    r = count_wins("cuantas carreras gano Hamilton con Ferrari", docs)
    assert r and "Lewis Hamilton gano 1 carrera con Ferrari" in r, r
    r = count_wins("cuantas victorias tiene Hamilton con Mercedes", docs)
    assert r and "Lewis Hamilton gano 2 carreras con Mercedes" in r, r
    # Cero medido con el filtro: se declara, no se cae al total.
    r = count_wins("cuantas carreras gano Norris con Ferrari", docs)
    assert r and "Lando Norris no gano ninguna carrera con Ferrari" in r, r
    # Dos constructores en la misma pregunta: no se fuerza.
    assert count_wins(
        "cuantas carreras gano Hamilton con Ferrari o Mercedes", docs) is None
    # El recuento por equipo no cambia.
    r = count_wins("cuantas carreras gano Ferrari", docs)
    assert r and "Ferrari gano 2 carreras" in r, r
    assert "con Ferrari" not in r, r


def _carrera(sid, gp, season, fecha, ganador, equipo, podio=None):
    meta = {"type": "race", "season": season}
    if podio is not None:
        meta["podium"] = [{"position": pos, "driver": piloto, "team": escuderia}
                          for pos, (piloto, escuderia) in enumerate(podio, 1)]
    return Document(id=sid, text=(f"El {gp} Grand Prix de la temporada {season} se disputo el {fecha}. "
                                  f"Gano {ganador} con {equipo} en un tiempo de 1:30:00.000."),
                    metadata=meta)


def test_podio_de_una_carrera():
    # El podio sale del dato verificado de la ficha; si no lo hay, se
    # declara la ausencia en vez de inventarlo.
    from rag import podium_lookup

    docs = [_carrera("r1", "Hungarian", 2021, "2021-08-01", "Esteban Ocon", "Alpine F1 Team",
                     podio=[("Esteban Ocon", "Alpine F1 Team"),
                            ("Lewis Hamilton", "Mercedes"),
                            ("Carlos Sainz", "Ferrari")]),
            _carrera("r2", "Bahrain", 2021, "2021-03-28", "Lewis Hamilton", "Mercedes")]
    r = podium_lookup("quien subio al podio en el GP de Hungria de 2021", docs)
    assert r and "El podio del Hungarian Grand Prix de 2021 fue: " in r, r
    assert "1. Esteban Ocon (Alpine F1 Team), 2. Lewis Hamilton (Mercedes), 3. Carlos Sainz (Ferrari)" in r, r
    # Carrera sin podio verificado: ausencia declarada.
    r = podium_lookup("quien subio al podio en el GP de Bahrein de 2021", docs)
    assert r and "No tengo el podio verificado del Bahrain Grand Prix de 2021" in r, r
    # Edicion que no esta en los datos.
    r = podium_lookup("quien subio al podio en el GP de Hungria de 2024", docs)
    assert r and "esa edicion no esta en los datos" in r, r
    # Sin ano, la edicion mas reciente de esa carrera.
    r = podium_lookup("podio del GP de Hungria", docs)
    assert r and "El podio mas reciente del Hungarian Grand Prix" in r, r
    # Y llega por ask().
    from rag import BM25Index, corpus_coverage

    rag = F1Rag.__new__(F1Rag)
    rag.documents = docs
    rag.index = BM25Index(docs)
    rag.coverage = corpus_coverage(docs)
    a = rag.ask("quien subio al podio en el GP de Hungria de 2021")
    assert "1. Esteban Ocon (Alpine F1 Team)" in a["answer"], a["answer"]


def test_recuento_de_podios():
    # "cuantos podios tiene X" cuenta los podios verificados y dice
    # cuantas carreras del alcance quedan sin verificar.
    from rag import podium_lookup

    docs = [_carrera("r1", "Bahrain", 2024, "2024-03-02", "Max Verstappen", "Red Bull",
                     podio=[("Max Verstappen", "Red Bull"), ("Sergio Perez", "Red Bull"),
                            ("Carlos Sainz", "Ferrari")]),
            _carrera("r2", "Monaco", 2024, "2024-05-26", "Charles Leclerc", "Ferrari",
                     podio=[("Charles Leclerc", "Ferrari"), ("Oscar Piastri", "McLaren"),
                            ("Carlos Sainz", "Ferrari")]),
            _carrera("r3", "Monza", 2025, "2025-09-07", "Max Verstappen", "Red Bull"),
            Document(id="d1", text="Max Verstappen es un piloto.",
                     metadata={"type": "driver", "name": "Max Verstappen"}),
            Document(id="d2", text="Carlos Sainz es un piloto.",
                     metadata={"type": "driver", "name": "Carlos Sainz"}),
            Document(id="d3", text="Lewis Hamilton es un piloto.",
                     metadata={"type": "driver", "name": "Lewis Hamilton"}),
            Document(id="d4", text="Kimi Raikkonen es un piloto.",
                     metadata={"type": "driver", "name": "Kimi Raikkonen"}),
            Document(id="d5", text="Andrea Kimi Antonelli es un piloto.",
                     metadata={"type": "driver", "name": "Andrea Kimi Antonelli"}),
            Document(id="t1", text="Ferrari es un equipo.",
                     metadata={"type": "constructor", "name": "Ferrari"})]
    r = podium_lookup("cuantos podios tiene Verstappen", docs)
    assert r and "Max Verstappen suma 1 podio en las temporadas" in r, r
    assert "Podio verificado en 2 de las 3 carreras del alcance" in r, r
    r = podium_lookup("cuantos podios tiene Sainz", docs)
    assert r and "Carlos Sainz suma 2 podios" in r, r
    # Equipo, con el mismo criterio.
    r = podium_lookup("cuantos podios tiene Ferrari", docs)
    assert r and "Ferrari suma 3 podios" in r, r
    # Cero medido, con la parte sin verificar declarada.
    r = podium_lookup("cuantos podios tiene Hamilton", docs)
    assert r and "Lewis Hamilton no suma ningun podio" in r, r
    assert "Podio verificado en 2 de las 3 carreras" in r, r
    # Alcance por temporada.
    r = podium_lookup("cuantos podios tiene Verstappen en 2025", docs)
    assert r and "no suma ningun podio en 2025" in r, r
    assert "Podio verificado en 0 de las 1 carreras del alcance" in r, r
    # Temporada fuera de la base: ausencia de datos, no un cero.
    r = podium_lookup("cuantos podios tiene Verstappen en 2019", docs)
    assert r and "No tengo carreras indexadas de 2019" in r, r
    # Apodo compartido: no se fuerza.
    assert podium_lookup("cuantos podios tiene Kimi", docs) is None


def test_podios_del_corpus_coinciden_con_el_ganador():
    # El podio guardado en cada ficha es el de la fuente y su ganador
    # coincide con el de la carrera: si alguien edita los datos a mano,
    # esta prueba lo detecta.
    import json
    import re

    real = DATA.parent / "f1_data.jsonl"
    con_podio = 0
    for linea in real.read_text(encoding="utf-8").splitlines():
        doc = json.loads(linea)
        if doc["metadata"].get("type") != "race":
            continue
        podio = doc["metadata"].get("podium")
        if podio is None:
            continue
        con_podio += 1
        assert [p["position"] for p in podio] == [1, 2, 3], doc["id"]
        assert all(p["driver"] and p["team"] for p in podio), doc["id"]
        ganador = re.search(r"Gano (.+?) con (.+?) en un tiempo", doc["text"])
        assert ganador, doc["id"]
        assert ganador.group(1) == podio[0]["driver"], doc["id"]
        assert ganador.group(2) == podio[0]["team"], doc["id"]
    assert con_podio > 100, con_podio


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"OK {t.__name__}")
    print(f"\n{len(tests)} pruebas superadas")
