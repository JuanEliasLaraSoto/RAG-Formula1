"""Núcleo del RAG: recuperación (BM25, embeddings o híbrida) + generación opcional con LLM.

Sin dependencias externas. Si hay OPENAI_API_KEY, las respuestas se
generan con un LLM usando solo el contexto recuperado; si no, se
responde de forma extractiva con los fragmentos más relevantes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# Stopwords en español e inglés (los datos de F1 mezclan ambos).
STOPWORDS = set("""
el la los las un una unos unas de del al a en con por para sin sobre entre
y o u ni que se su sus es son fue fueron ser estar haber este esta estos estas
como mas muy ya lo le les me te nos os mi tu yo el ella ellos ellas
the a an and or of to in on for with by is are was were be been at from as it its
quien quienes cual cuales cuanto cuanta cuantos cuantas donde cuando cuyo cuya
he has ha han hemos habeis
""".split())


def normalize(text: str) -> str:
    """Minúsculas, sin tildes, solo caracteres alfanuméricos."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", text)


def stem(token: str) -> str:
    """Despluralizacion ligera para espanol/ingles: une singulares y plurales."""
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in normalize(text).split() if t and t not in STOPWORDS]


# Sinonimos del dominio de F1, sobre tokens ya normalizados y con stem.
# Se aplican SOLO a la consulta (los documentos se indexan tal cual): un
# sinonimo encontrado suma con peso reducido, asi matiza sin sustituir al
# termino exacto.
_RAW_SYNONYMS = {
    "mundial": ["campeonato", "titulo", "mundo"],
    "campeonato": ["mundial", "titulo"],
    "titulo": ["campeonato", "mundial"],
    "escuderia": ["equipo", "constructor"],
    "equipo": ["escuderia", "constructor"],
    "constructor": ["equipo", "escuderia"],
    "gp": ["grand", "prix"],
    "ganar": ["victoria", "ganador", "triunfo", "gano"],
    "gano": ["victoria", "ganador", "triunfo", "ganar"],
    "victoria": ["ganar", "gano", "ganador", "triunfo"],
    "ganador": ["ganar", "gano", "victoria", "vencedor"],
    "ganado": ["victoria", "triunfo", "gano", "ganar", "ganador"],
}
SYNONYMS = {stem(k): [stem(v) for v in vals] for k, vals in _RAW_SYNONYMS.items()}
SYNONYM_WEIGHT = 0.6

# Apodos de pilotos: tokens de consulta que no aparecen en los documentos
# pero identifican a un piloto concreto ("Checo" es Sergio Perez). A
# diferencia de un sinonimo, el apodo REFIERE al piloto, asi que se expande
# a los tokens de su nombre completo con peso casi pleno. Solo entran
# apodos sin ambiguedad: "Kimi" no vale, porque en el corpus hay dos
# (Kimi Raikkonen y Andrea Kimi Antonelli) y el nombre ya aparece en sus
# fichas, asi que la temporada de la consulta los desempata sola.
_RAW_ALIASES = {
    "checo": "sergio perez",
    "nano": "fernando alonso",
    "magic": "fernando alonso",
    "mad": "max verstappen",
    "supermax": "max verstappen",
    "seb": "sebastian vettel",
    "schumi": "michael schumacher",
}
ALIASES = {stem(k): [stem(t) for t in v.split()] for k, v in _RAW_ALIASES.items()}
ALIAS_WEIGHT = 0.9

# Nombres de carrera en espanol (o por circuito/ciudad) mapeados a los
# tokens del nombre oficial en ingles que usan los documentos ("GP de
# Espana" es el "Spanish Grand Prix"; "Abu Dabi" es "Abu Dhabi").
# Para calendario y, ante un GP explicito, para BM25.
_RAW_GP_ALIASES = {
    "espana": "spanish", "cataluna": "spanish",
    "bahrein": "bahrain", "barein": "bahrain",
    "dabi": "dhabi",
    "hungria": "hungarian", "hungaroring": "hungarian",
    "belgica": "belgian", "spa": "belgian",
    "holanda": "dutch", "zandvoort": "dutch",
    "italia": "italian", "monza": "italian",
    "imola": "emilia romagna",
    "japon": "japanese", "suzuka": "japanese",
    "china": "chinese", "shanghai": "chinese",
    "singapur": "singapore",
    "azerbaiyan": "azerbaijan", "baku": "azerbaijan",
    "austin": "united states", "estados": "united states", "unidos": "united states",
    "interlagos": "sao paulo", "brasil": "sao paulo brazilian",
    "canada": "canadian", "montreal": "canadian",
    "australia": "australian", "melbourne": "australian",
    "austria": "austrian", "spielberg": "austrian",
    "silverstone": "british", "bretana": "british",
    "arabia": "saudi arabian", "jeddah": "saudi arabian", "yeda": "saudi arabian",
    "mexico": "mexico city",
    "francia": "french",
    "rusia": "russian", "sochi": "russian",
    "turquia": "turkish", "estambul": "turkish",
    "portugal": "portuguese", "portimao": "portuguese",
    "estiria": "styrian",
}
GP_ALIASES = {stem(k): [stem(t) for t in v.split()] for k, v in _RAW_GP_ALIASES.items()}

# Ajuste por temporada: si la consulta menciona un ano, los documentos con
# metadata de esa temporada puntuan mas y los de otras temporadas, menos.
SEASON_BOOST = 1.5
SEASON_DAMP = 0.7
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

# Actualidad: "ultimo", "reciente", "actual"... sin ano en la consulta se
# interpretan como la temporada mas reciente del corpus, y entre carreras
# gana la de fecha mas reciente dentro del alcance temporal activo.
RECENCY_TERMS = {"ultimo", "ultima", "reciente", "actual", "vigente"}
RACE_RECENCY_BOOST = 4.0
_RACE_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")

# "El campeon" a secas se refiere al campeonato de pilotos; el de
# constructores se pide con "constructores", "escuderia" o "equipo".
# Con la palabra "campeon" en la consulta y sin esos terminos, la ficha
# del campeon de pilotos pesa un poco mas que la de constructores (que
# ademas repite "campeon" en su cierre y es un poco mas corta, dos
# casualidades que si no la pondrian por delante en un empate de BM25).
DRIVERS_CHAMPION_BOOST = 1.1
CONSTRUCTOR_TERMS = {"constructores", "escuderia", "escuderias",
                     "equipo", "equipos", "constructor"}


def extract_years(text: str) -> set[str]:
    """Anos (19xx/20xx) mencionados en un texto, como strings."""
    return set(_YEAR_RE.findall(normalize(text)))



def diversify_groups(scored: list, top_k: int, max_per_group: int = 2) -> list:
    """Variedad en el top-k: como mucho `max_per_group` documentos del mismo
    grupo (tipo de documento + temporada de su metadata).

    La base tiene series de documentos casi identicos (p. ej. una ficha por
    piloto y temporada): sin limite, una consulta amplia llenaba el top-k
    con la misma plantilla repetida y el LLM recibia contexto redundante.
    Con el limite, el ranking se recorre en orden y, una vez lleno el cupo
    de un grupo, se pasa al mejor documento de OTRO grupo; si no hay
    suficientes grupos distintos, se rellena con los descartados en su
    orden original. Los documentos sin tipo+temporada nunca se limitan.
    El primer puesto nunca cambia y el orden por relevancia se respeta
    dentro de cada grupo.
    """
    if not scored:
        return []

    def group(doc) -> object:
        t = doc.metadata.get("type")
        s = doc.metadata.get("season")
        return (t, s) if t is not None and s is not None else ("__unico__", doc.id)

    selected = []
    deferred = []
    counts: dict = {}
    for doc, s in scored:
        g = group(doc)
        if counts.get(g, 0) < max_per_group:
            selected.append((doc, s))
            counts[g] = counts.get(g, 0) + 1
        else:
            deferred.append((doc, s))
        if len(selected) == top_k:
            break
    if len(selected) < top_k:
        selected.extend(deferred[: top_k - len(selected)])
    return selected


def has_recency_intent(question: str) -> bool:
    """La consulta habla de actualidad ("ultimo", "reciente", "actual"...)."""
    return bool(set(tokenize(question)) & RECENCY_TERMS)


def corpus_coverage(documents: list) -> dict | None:
    """Cobertura temporal del corpus: la carrera mas reciente indexada y su
    fecha. Sirve para que las respuestas de actualidad digan hasta donde
    llegan los datos en vez de darlos por hoy."""
    races = []
    for d in documents:
        if d.metadata.get("type") == "race":
            m = _RACE_DATE_RE.search(d.text)
            if m:
                name = re.search(r"^[Ee]l (.+?) de la temporada", d.text)
                races.append((m.group(0), name.group(1) if name else d.id))
    if not races:
        return None
    fecha, nombre = max(races)
    return {"ultima_carrera": nombre, "fecha": fecha}


def _resolve_entity(question: str, documents: list) -> tuple:
    """Piloto o equipo unico al que se refiere la consulta.

    Los apodos valen ("Checo" es Sergio Perez); un apellido compartido por
    varios pilotos no se fuerza (misma regla que con Kimi: sin contexto no
    se elige). Devuelve (nombre, es_equipo) o (None, False) si no hay un
    referente claro. Lo usan las respuestas calculadas (count_wins,
    standing_lookup).
    """
    q_tokens = set(tokenize(question))
    # Los apodos valen tambien para calcular ("cuantas carreras gano Checo").
    expanded = set(q_tokens)
    for t in q_tokens:
        expanded.update(ALIASES.get(t, ()))

    drivers = {d.metadata["name"] for d in documents
               if d.metadata.get("type") == "driver" and d.metadata.get("name")}
    teams = {d.metadata["name"] for d in documents
             if d.metadata.get("type") in ("constructor", "team") and d.metadata.get("name")}

    def ntok(name: str) -> set[str]:
        return set(tokenize(name))

    def matches(names: set[str]) -> list[str]:
        # Coincide si algun token largo del nombre esta en la consulta
        # (p. ej. el apellido o el nombre del equipo).
        return sorted(n for n in names
                      if any(tok in expanded for tok in ntok(n) if len(tok) > 3))

    m_drivers = matches(drivers)
    m_teams = matches(teams)
    if len(m_drivers) == 1:
        return m_drivers[0], False
    if len(m_drivers) == 0 and len(m_teams) == 1:
        return m_teams[0], True
    if len(m_drivers) > 1:
        # El apellido desempata: "Kimi" toca a dos pilotos, "Antonelli" a uno.
        by_surname = [n for n in m_drivers if tokenize(n)[-1:] and tokenize(n)[-1] in expanded]
        if len(by_surname) == 1:
            return by_surname[0], False
    return None, False


_RACE_WIN_RE = re.compile(r"Gano (.+?) con (.+?) en un tiempo")


def count_wins(question: str, documents: list, coverage: dict | None = None) -> str | None:
    """Respuesta calculada a "cuantas carreras/victorias gano X [en <ano>]".

    Cuenta las carreras del corpus ganadas por ese piloto ("Gano <nombre>")
    o por ese equipo ("con <equipo>") dentro del alcance temporal de la
    consulta, y lo dice en una frase; el detalle lo dan los fragmentos.
    Devuelve None si la consulta no es de recuento o el piloto/equipo es
    ambiguo (misma regla que con Kimi: sin contexto no se fuerza).

    Si la pregunta restringe un constructor ("cuantas carreras gano
    Hamilton con Ferrari"), se cuentan solo las carreras ganadas con ese
    equipo y la frase lo dice. Con dos constructores, o con uno ambiguo,
    el recuento no se fuerza.

    Una temporada pedida sin carreras indexadas es ausencia de datos, no
    un cero: la respuesta dice que faltan esos datos y hasta donde llega
    la base. Y cuando el recuento toca la ultima temporada del corpus,
    que puede ir incompleta, declara la cobertura (ultima carrera y fecha)
    aunque la pregunta no use palabras de actualidad.
    """
    if not re.search(r"\bcuant[ao]s?\b", normalize(question)):
        return None
    q_tokens = set(tokenize(question))
    if "carrera" not in q_tokens and "victoria" not in q_tokens:
        return None
    entity, is_team = _resolve_entity(question, documents)
    if entity is None:
        return None

    # Restriccion explicita de constructor en un recuento de piloto: solo
    # cuentan las carreras ganadas con ese equipo. Si la pregunta nombra
    # dos constructores, o uno ambiguo, el recuento no se fuerza.
    equipo = None
    if not is_team:
        gs_teams = _mention_groups(
            question, _names_of(documents, ("constructor", "team")))
        if gs_teams:
            if len(gs_teams) > 1 or len(gs_teams[0]) != 1:
                return None
            equipo = gs_teams[0][0]
    filtro = set(tokenize(equipo)) if equipo else set()

    coverage = coverage if coverage is not None else corpus_coverage(documents)
    years = extract_years(question)
    recency = has_recency_intent(question)
    seasons = sorted({str(d.metadata.get("season")) for d in documents
                      if d.metadata.get("type") == "race"})
    if not years and recency and seasons:
        years = {seasons[-1]}
    # Temporadas pedidas sin carreras indexadas: ausencia de datos.
    cubiertas = years & set(seasons)
    ausentes = years - set(seasons)
    if years and not cubiertas:
        msg = (f"No tengo carreras indexadas de "
               f"{' y '.join(sorted(years))} en los datos")
        if seasons:
            msg += f": la base llega hasta la temporada {seasons[-1]}"
        if coverage:
            msg += (f" (ultima carrera indexada: "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']})")
        return msg + "."
    years = cubiertas
    wins = []
    for d in documents:
        if d.metadata.get("type") != "race":
            continue
        if years and str(d.metadata.get("season", "")) not in years:
            continue
        m = _RACE_WIN_RE.search(d.text)
        if not m:
            continue
        winner, team = m.group(1), m.group(2)
        if is_team:
            tq, te = set(tokenize(team)), set(tokenize(entity))
            hit = tq <= te or te <= tq
        else:
            hit = winner == entity
            if hit and filtro:
                tq = set(tokenize(team))
                hit = tq <= filtro or filtro <= tq
        if hit:
            gp = re.search(r"^[Ee]l (.+?) de la temporada", d.text)
            fecha = _RACE_DATE_RE.search(d.text)
            wins.append((fecha.group(0) if fecha else "", gp.group(1) if gp else d.id))
    wins.sort()

    if years:
        scope = "en " + " y ".join(sorted(years))
    elif seasons:
        scope = f"en las temporadas {seasons[0]}-{seasons[-1]} de los datos"
    else:
        scope = "en los datos"
    n = len(wins)
    con = f"con {equipo} " if equipo else ""
    if n == 0:
        msg = (f"Segun los datos indexados, {entity} no gano ninguna "
               f"carrera {con}{scope}.")
    else:
        lista = ", ".join(gp for _, gp in wins[:8])
        sufijo = f": {lista}" if n <= 8 else ""
        msg = (f"Segun los datos indexados, {entity} gano {n} "
               f"carrera{'s' if n != 1 else ''} {con}{scope}{sufijo}.")
    if ausentes:
        msg += f" (sin carreras indexadas de {' y '.join(sorted(ausentes))})"
    # Si el recuento toca la ultima temporada del corpus, esa temporada
    # puede ir incompleta: la respuesta declara hasta que carrera llega.
    if coverage and seasons and (not years or seasons[-1] in years):
        msg += (f"\n\n(Datos indexados hasta el "
                f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
    return msg


_STANDING_RE = re.compile(
    r"En el campeonato de pilotos (\d{4}), (.+?) "
    r"(ocupa la posicion|termino en posicion) (\d+) con ([\d.]+) puntos"
    r"(?: y (\d+) victorias?\b)?")
_CONSTRUCTOR_STANDING_RE = re.compile(
    r"En el campeonato de constructores (\d{4}), (.+?) "
    r"(ocupa la posicion|termino en posicion) (\d+) con ([\d.]+) puntos"
    r"(?: y (\d+) victorias?\b)?")


def _races_index(documents: list) -> list:
    """(tokens distintivos, nombre, doc) de cada carrera del corpus.

    Los tokens distintivos son los del nombre de la carrera menos los
    genericos ("grand", "prix"): "vegas", "monaco", "monza"... Lo usan
    las guardas de carrera concreta (_mentions_race) y las respuestas
    calculadas de calendario (calendar_lookup).
    """
    races = []
    for d in documents:
        if d.metadata.get("type") != "race":
            continue
        m = re.search(r"^[Ee]l (.+?) de la temporada", d.text)
        name = m.group(1) if m else d.id
        distintivos = {tok for tok in tokenize(name)
                       if tok not in ("grand", "prix") and len(tok) > 3}
        races.append((distintivos, name, d))
    return races


def _gp_alias_matches(query: str, races: list, years: set[str]) -> tuple:
    """(alias consultado, tokens expandidos, ids) para un solo GP inequívoco.

    Un topónimo suelto no activa la expansión. Se mira solo el nombre
    oficial de la ficha, no un país o ciudad mencionado en su texto.
    Si en el alcance del año hay dos nombres posibles, no se elige uno.
    """
    q = normalize(query)
    gps = list(re.finditer(r"\b(?:gp|gran premio|grand prix)\s+(?:(?:de|del|of)\s+)?([a-z]+)(?:\s+([a-z]+))?", q))
    if len(gps) != 1 or len(years) > 1 or re.search(r"\bdonde\b", q):
        return None, (), set()
    gp = gps[0]
    first, second = gp.group(1, 2)
    if re.search(r"\b(?:y|o|vs|versus)\b", q[gp.start(1):]):
        return None, (), set()
    alias = stem(second) if first == "abu" and second else stem(first)
    translated = GP_ALIASES.get(alias)
    if not translated:
        return None, (), set()
    required = set(translated)
    if first == "abu":
        required.add("abu")
    # _races_index descarta tokens cortos; para Abu Dabi se conserva
    # tambien «Abu», de modo que no basta con «Dhabi» en el texto.
    candidates = [(normalize(name).strip(), doc.id) for _, name, doc in races
                  if (not years or str(doc.metadata.get("season", "")) in years)
                  and required <= set(tokenize(name))]
    if len({name for name, _ in candidates}) != 1:
        return None, (), set()
    return alias, translated, {doc_id for _, doc_id in candidates}


def _mentions_race(question: str, documents: list) -> bool:
    """La consulta nombra una carrera concreta ("GP de Las Vegas", "gran
    premio de Monaco", "en Monza"), no una temporada.

    Las respuestas calculadas de clasificacion son por temporada; una
    pregunta sobre una carrera concreta tiene que seguir el camino normal
    de busqueda, no recibir el ranking del campeonato como respuesta.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    if "gp" in q_tokens or "gran premio" in q:
        return True
    distintivos = set()
    for dist, _, _ in _races_index(documents):
        distintivos |= dist
    return bool(distintivos & q_tokens)


def standing_lookup(question: str, documents: list,
                    coverage: dict | None = None) -> str | None:
    """Respuesta calculada a "cuantos puntos tiene X" / "en que posicion va X".

    Lee la clasificacion indexada (documentos tipo standing, uno por piloto
    y temporada, y tipo constructor_standing, uno por equipo y temporada) y
    responde con la posicion, los puntos y las victorias de ese piloto o
    equipo; el detalle lo dan los fragmentos. Devuelve None si la consulta
    no es de puntos/posicion o el referente es ambiguo (misma regla que
    con Kimi: sin contexto no se fuerza).

    La respuesta es una foto por temporada, asi que la consulta tiene que
    ser DE temporada: una carrera concreta ("en que posicion quedo Norris
    en el GP de Las Vegas") o varios anos a la vez ("puntos de Alonso en
    2024 y 2025") caen al camino normal de busqueda, sin afirmar un
    ranking de campeonato como respuesta ni elegir un ano en silencio.
    Sin ano se responde con la temporada mas reciente de los datos. Una
    temporada pedida sin clasificacion indexada es ausencia de datos, y
    cuando la consulta toca la ultima temporada del corpus, que puede ir
    incompleta, la respuesta declara la cobertura (ultima carrera y fecha)
    aunque no use palabras de actualidad.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    puntos = bool(re.search(r"\bcuant[ao]s?\b", q)) and "punto" in q_tokens
    posicion = "posicion" in q_tokens or "puesto" in q_tokens
    if not puntos and not posicion:
        return None
    if _mentions_race(question, documents):
        return None  # pregunta de carrera concreta: camino de busqueda
    if len(extract_years(question)) > 1:
        return None  # varios anos: no se elige uno en silencio
    entity, is_team = _resolve_entity(question, documents)
    if entity is None:
        return None
    doc_type = "constructor_standing" if is_team else "standing"
    patron = _CONSTRUCTOR_STANDING_RE if is_team else _STANDING_RE
    campeonato = "constructores" if is_team else "pilotos"

    coverage = coverage if coverage is not None else corpus_coverage(documents)
    seasons = sorted({str(d.metadata.get("season")) for d in documents
                      if d.metadata.get("type") == doc_type})
    if not seasons:
        return None
    years = extract_years(question)
    cubiertas = years & set(seasons)
    if years and not cubiertas:
        msg = (f"No tengo clasificacion indexada de "
               f"{' y '.join(sorted(years))} en los datos")
        msg += f": la base llega hasta la temporada {seasons[-1]}"
        if coverage:
            msg += (f" (ultima carrera indexada: "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']})")
        return msg + "."
    # Sin ano, la clasificacion que interesa es la mas reciente de los
    # datos (los dos anos o mas ya se descartaron arriba).
    year = max(cubiertas) if cubiertas else seasons[-1]

    row = None
    for d in documents:
        if d.metadata.get("type") != doc_type:
            continue
        if str(d.metadata.get("season", "")) != year:
            continue
        m = patron.search(d.text)
        if m and m.group(2) == entity:
            row = m
            break
    if row is None:
        # Conocido sin fila en la clasificacion de esa temporada:
        # ausencia en los datos, no un cero de puntos.
        return (f"Segun los datos indexados, {entity} no aparece en la "
                f"clasificacion de {campeonato} de {year}.")

    en_curso = row.group(3).startswith("ocupa")
    pos, pts, wins = row.group(4), row.group(5), row.group(6)
    verbo = "ocupa" if en_curso else "termino en"
    msg = (f"Segun los datos indexados, {entity} {verbo} la posicion {pos} "
           f"del campeonato de {campeonato} de {year} con {pts} puntos")
    if wins and wins != "0":
        msg += _frase_victorias(row)
    msg += "."
    if coverage and year == seasons[-1]:
        msg += (f"\n\n(Datos indexados hasta el "
                f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
    return msg


def calendar_lookup(question: str, documents: list,
                    coverage: dict | None = None) -> str | None:
    """Respuestas calculadas de calendario, leyendo los documentos race.

    Cubre tres consultas:
    - "cuando fue el GP de Las Vegas [en 2025]": la fecha de la edicion
      pedida (o de la mas reciente de los datos), con el ganador. Un ano
      pedido sin esa carrera indexada es ausencia en los datos, no un
      dato inventado: se dice que no consta y hasta donde llega la base
      (una temporada en curso puede no haberla disputado aun).
    - "cuantas carreras hay en 2026": el recuento de carreras indexadas
      de la temporada; la ultima temporada, que puede ir incompleta,
      lo declara con la cobertura. Con "gano"/ganador es terreno de
      count_wins y aqui no se calcula.
    - "cuando es la proxima carrera": los datos son de carreras ya
      disputadas, asi que la respuesta honesta es hasta donde llegan.

    Mismas reglas que el resto de respuestas calculadas: varios anos a
    la vez no se calculan, un nombre de carrera ambiguo (tokens que
    tocan a dos carreras distintas) cae al camino de busqueda y la
    ultima temporada siempre declara su cobertura.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    races = _races_index(documents)
    if not races:
        return None
    if len(extract_years(question)) > 1:
        return None  # varios anos: no se elige uno en silencio
    years = extract_years(question)
    coverage = coverage if coverage is not None else corpus_coverage(documents)
    seasons = sorted({str(d.metadata.get("season")) for _, _, d in races})

    def nota_cobertura(msg: str, year: str) -> str:
        if coverage and year == seasons[-1]:
            msg += (f"\n\n(Datos indexados hasta el "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']}.")
        return msg

    def fecha_y_ganador(d) -> tuple:
        f = _RACE_DATE_RE.search(d.text)
        g = _RACE_WIN_RE.search(d.text)
        return (f.group(0) if f else None,
                f"{g.group(1)} con {g.group(2)}" if g else None)

    def del_ano(year: str) -> list:
        eds = [(fecha_y_ganador(d)[0], name, d) for dist, name, d in races
               if str(d.metadata.get("season", "")) == year]
        return sorted((e for e in eds if e[0]), key=lambda e: e[0])

    def ausencia_ano(year: str, que: str) -> str:
        if year < seasons[0] or year > seasons[-1]:
            return (f"No tengo {que} de {year} en los datos: la base "
                    f"cubre de la temporada {seasons[0]} a la {seasons[-1]}.")
        eds = del_ano(year)
        if not eds:
            # Temporada interior sin carreras fechadas: hueco en los
            # datos, no un error.
            return (f"No tengo carreras indexadas de {year} en los datos: "
                    f"la base cubre de la temporada {seasons[0]} "
                    f"a la {seasons[-1]}.")
        msg = (f"Segun los datos indexados, no consta {que} en {year}: "
               f"de esa temporada van del {eds[0][1]} ({eds[0][0]}) "
               f"al {eds[-1][1]} ({eds[-1][0]})")
        return nota_cobertura(msg + ".", year)

    # Proxima carrera: el futuro no esta en los datos.
    if any(t.startswith("proxim") for t in q_tokens) and (
            "carrera" in q_tokens or "premio" in q_tokens):
        msg = ("Los datos indexados son de carreras ya disputadas, asi que "
               "la proxima carrera no se puede saber de aqui: la base llega "
               f"hasta la temporada {seasons[-1]}")
        if coverage:
            msg += (f" (ultima carrera indexada: "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']})")
        return msg + "."

    # Fecha de un GP nombrado. Los tokens de la consulta se expanden con
    # los nombres en espanol de cada carrera ("Espana" -> "spanish").
    if re.search(r"\bcuando\b", q) or "fecha" in q_tokens or "dia" in q_tokens:
        expanded = set(q_tokens)
        for t in q_tokens:
            expanded.update(GP_ALIASES.get(t, ()))
        matches = [(name, d) for dist, name, d in races if dist & expanded]
        # Intencion positiva de carrera: sin una palabra de carrera
        # ("gp", "gran premio", "carrera") ni un token que case con una
        # carrera del corpus, la consulta es de otra cosa (p. ej. "cuando
        # se proclamo campeon X") y sigue el camino normal. Las preguntas
        # de titulo no son de fecha de carrera aunque nombren un lugar.
        palabra_carrera = ("gp" in q_tokens or "premio" in q_tokens
                           or "carrera" in q_tokens)
        pregunta_de_titulo = any(t in q_tokens for t in
                                 ("campeon", "campeonato", "titulo", "mundial"))
        if not palabra_carrera and (not matches or pregunta_de_titulo):
            return None
        if years:
            year = next(iter(years))
            ed = [(n, d) for n, d in matches
                  if str(d.metadata.get("season", "")) == year]
            if len({n for n, _ in ed}) > 1:
                return None  # nombre ambiguo ese ano: camino de busqueda
            if not ed:
                nombres = {n for n, _ in matches}
                if len(nombres) > 1:
                    return None
                name = next(iter(nombres)) if nombres else None
                return ausencia_ano(year, f"el {name}" if name else "esa carrera")
            name, d = ed[0]
            fecha, ganador = fecha_y_ganador(d)
            msg = f"El {name} de {year} se disputo el {fecha}"
            if ganador:
                msg += f" (gano {ganador})"
            return nota_cobertura(msg + ".", year)
        nombres = {name for name, _ in matches}
        if len(nombres) > 1:
            return None  # nombre ambiguo: camino de busqueda
        if matches:
            name_r, d = max(matches, key=lambda t: str(t[1].metadata.get("season", "")))
            year = str(d.metadata.get("season", ""))
            fecha, ganador = fecha_y_ganador(d)
            msg = (f"El {name_r} mas reciente en los datos es el de {year}: "
                   f"se disputo el {fecha}")
            if ganador:
                msg += f" (gano {ganador})"
            return nota_cobertura(msg + ".", year)

    # Numero de carreras de una temporada (sin ganador: eso es count_wins).
    cuenta = bool(re.search(r"\bcuant[ao]s?\b", q)) and (
        "carrera" in q_tokens or "premio" in q_tokens)
    if cuenta and not re.search(r"\bgan", q):
        entity, _ = _resolve_entity(question, documents)
        if entity is not None:
            return None  # con protagonista no se fuerza: camino de busqueda
        year = next(iter(years)) if years else seasons[-1]
        eds = del_ano(year)
        if not eds:
            return ausencia_ano(year, "carreras")
        if year == seasons[-1]:
            msg = (f"Llevo indexadas {len(eds)} carreras de la temporada "
                   f"{year}, hasta el {eds[-1][1]} ({eds[-1][0]})")
            return nota_cobertura(msg + ".", year)
        msg = (f"La temporada {year} tuvo {len(eds)} grandes premios en los "
               f"datos, del {eds[0][1]} ({eds[0][0]}) "
               f"al {eds[-1][1]} ({eds[-1][0]}).")
        return msg
    return None


def _frase_podio(podio: list) -> str:
    return ", ".join(f"{p['position']}. {p['driver']} ({p['team']})"
                     for p in podio)


def podium_lookup(question: str, documents: list,
                  coverage: dict | None = None) -> str | None:
    """Respuestas calculadas de podios, con los datos verificados de la
    fuente en el metadata de cada carrera.

    Cubre dos consultas:
    - "quien subio al podio en el GP de Hungria de 2021": el podio de esa
      edicion, con equipo. Si esa carrera no tiene podio verificado (la
      fuente no coincidia con la ficha) o esa edicion no esta en los
      datos, se dice: ausencia declarada, nunca un podio inventado.
    - "cuantos podios tiene Verstappen [en 2026]": cuantos podios suma el
      piloto o el equipo en las carreras con podio verificado, diciendo
      cuantas del alcance quedan sin verificar.

    Mismas reglas que el resto: varios anos a la vez no se calculan, un
    nombre de carrera o de piloto ambiguo cae al camino de busqueda y la
    ultima temporada declara su cobertura.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    if "podio" not in q_tokens:
        return None
    races = _races_index(documents)
    if not races:
        return None
    if len(extract_years(question)) > 1:
        return None
    years = extract_years(question)
    coverage = coverage if coverage is not None else corpus_coverage(documents)
    seasons = sorted({str(d.metadata.get("season")) for _, _, d in races})

    def nota(msg: str, year: str) -> str:
        if coverage and year == seasons[-1]:
            msg += (f"\n\n(Datos indexados hasta el "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
        return msg

    expanded = set(q_tokens)
    for t in q_tokens:
        expanded.update(GP_ALIASES.get(t, ()))
    matches = [(name, d) for dist, name, d in races if dist & expanded]

    # Recuento de podios de un piloto o equipo, cuando la pregunta no
    # nombra una carrera concreta.
    if re.search(r"\bcuant[ao]s?\b", q) and not matches:
        entity, is_team = _resolve_entity(question, documents)
        if entity is None:
            return None
        if not years and has_recency_intent(question) and seasons:
            years = {seasons[-1]}
        cubiertas = years & set(seasons)
        if years and not cubiertas:
            msg = (f"No tengo carreras indexadas de "
                   f"{' y '.join(sorted(years))} en los datos: la base llega "
                   f"hasta la temporada {seasons[-1]}")
            if coverage:
                msg += (f" (ultima carrera indexada: "
                        f"{coverage['ultima_carrera']}, {coverage['fecha']})")
            return msg + "."
        total = con_podio = en_alcance = 0
        for _, _, d in races:
            if years and str(d.metadata.get("season", "")) not in cubiertas:
                continue
            en_alcance += 1
            podio = d.metadata.get("podium") or []
            if not podio:
                continue
            con_podio += 1
            for p in podio:
                if is_team:
                    tq, te = set(tokenize(p["team"])), set(tokenize(entity))
                    hit = tq <= te or te <= tq
                else:
                    hit = p["driver"] == entity
                if hit:
                    total += 1
        if years:
            scope = "en " + " y ".join(sorted(cubiertas))
        elif seasons:
            scope = f"en las temporadas {seasons[0]}-{seasons[-1]} de los datos"
        else:
            scope = "en los datos"
        if total:
            msg = (f"Segun los datos indexados, {entity} suma {total} "
                   f"podio{'s' if total != 1 else ''} {scope}.")
        else:
            msg = (f"Segun los datos indexados, {entity} no suma ningun "
                   f"podio {scope}.")
        if con_podio < en_alcance:
            msg += (f" (Podio verificado en {con_podio} de las {en_alcance} "
                    f"carreras del alcance.)")
        if coverage and seasons and (not years or seasons[-1] in cubiertas):
            msg += (f"\n\n(Datos indexados hasta el "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
        return msg

    # Podio de una edicion concreta.
    if not matches:
        return None
    if years:
        year = next(iter(years))
        ed = [(name, d) for name, d in matches
              if str(d.metadata.get("season", "")) == year]
        if len({name for name, _ in ed}) > 1:
            return None  # nombre ambiguo ese ano: camino de busqueda
        if not ed:
            if len({name for name, _ in matches}) > 1:
                return None
            return nota(f"No tengo el podio del {matches[0][0]} de {year}: "
                        f"esa edicion no esta en los datos.", year)
        name, d = ed[0]
        podio = d.metadata.get("podium") or []
        if not podio:
            return nota(f"No tengo el podio verificado del {name} de {year}: "
                        f"la fuente no coincide con esa ficha.", year)
        return nota(f"El podio del {name} de {year} fue: "
                    f"{_frase_podio(podio)}.", year)
    if len({name for name, _ in matches}) > 1:
        return None  # nombre ambiguo: camino de busqueda
    name, d = max(matches, key=lambda t: str(t[1].metadata.get("season", "")))
    podio = d.metadata.get("podium") or []
    if not podio:
        return None
    year = str(d.metadata.get("season", ""))
    return nota(f"El podio mas reciente del {name} en los datos es el de "
                f"{year}: {_frase_podio(podio)}.", year)


def _names_of(documents: list, types: tuple) -> set:
    """Nombres de los documentos de esos tipos ("driver", "constructor"...)."""
    return {d.metadata["name"] for d in documents
            if d.metadata.get("type") in types and d.metadata.get("name")}


def _mention_groups(question: str, names: set) -> list:
    """Asocia cada mencion de la consulta a su referente, sin mirar filas.

    Un grupo de un solo nombre es un referente explicito; un grupo con
    varios nombres es un empate ("Kimi" a secas vale para Raikkonen y
    Antonelli) que solo una fila de la temporada puede desempatar. El
    nombre completo o el apellido mandan sobre un token suelto ("Kimi
    Antonelli" es Antonelli) y un token ya tomado no vuelve a contar. Los
    tokens de 3 letras o menos no cuentan como mencion. Lo usan
    head_to_head y career_comparison.
    """
    expanded = set(tokenize(question))
    for t in set(expanded):
        expanded.update(ALIASES.get(t, ()))

    def cubre(nombre: str) -> set:
        return {tok for tok in tokenize(nombre)
                if len(tok) > 3 and tok in expanded}

    restantes = set(names)
    cubiertos: set = set()
    out: list = []
    while restantes:
        mejor_set: set = set()
        for n in sorted(restantes):
            c = cubre(n) - cubiertos
            if len(c) > len(mejor_set):
                mejor_set = c
        if not mejor_set:
            break
        grupo = [n for n in sorted(restantes)
                 if cubre(n) - cubiertos == mejor_set]
        out.append(grupo)
        cubiertos |= mejor_set
        restantes -= set(grupo)
    return out


def head_to_head(question: str, documents: list,
                 coverage: dict | None = None) -> str | None:
    """Comparativa calculada entre dos pilotos (o dos equipos) de una
    temporada: "quien quedo por delante, Norris o Piastri en 2026".

    Mismas reglas que standing_lookup, de la que hereda las filas: una
    carrera concreta o varios anos a la vez caen al camino de busqueda,
    sin ano se usa la temporada mas reciente de los datos y la ultima
    temporada declara su cobertura. Sin forzar nunca: cada mencion se
    asocia a su referente por sus palabras (nombre completo o apellido
    antes que un token suelto; la temporada solo desempata menciones
    incompletas como "Kimi" a secas) y hacen falta EXACTAMENTE dos
    menciones. Un referente explicito sin fila en la clasificacion de
    esa temporada es ausencia de datos declarada, nunca una sustitucion
    por otro nombre parecido.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    comparativa = ("delante" in q_tokens or "encima" in q_tokens
                   or "mejor" in q_tokens or "peor" in q_tokens
                   or "vs" in q_tokens or "versus" in q_tokens
                   or "cara" in q_tokens
                   or any(t.startswith("compar") for t in q_tokens))
    if not comparativa:
        return None
    if _mentions_race(question, documents):
        return None  # una carrera concreta va por el camino de busqueda
    years = extract_years(question)
    if len(years) > 1:
        return None  # varios anos: no se elige uno en silencio

    # Referentes de la consulta, con los apodos expandidos como en
    # _resolve_entity.
    drivers = _names_of(documents, ("driver",))
    teams = _names_of(documents, ("constructor", "team"))

    coverage = coverage if coverage is not None else corpus_coverage(documents)

    def fila(doc_type: str, patron, year: str, nombre: str):
        for d in documents:
            if d.metadata.get("type") != doc_type:
                continue
            if str(d.metadata.get("season", "")) != year:
                continue
            m = patron.search(d.text)
            if m and m.group(2) == nombre:
                return m
        return None

    # Sin ano, la temporada mas reciente de los datos.
    es_equipo = None
    gs_drivers = _mention_groups(question, drivers)
    gs_teams = _mention_groups(question, teams)
    if len(gs_drivers) == 2:
        doc_type, patron, campeonato = "standing", _STANDING_RE, "pilotos"
        es_equipo = False
        gs = gs_drivers
    elif len(gs_teams) == 2:
        doc_type, patron, campeonato = ("constructor_standing",
                                        _CONSTRUCTOR_STANDING_RE,
                                        "constructores")
        es_equipo = True
        gs = gs_teams
    else:
        return None  # sin exactamente dos menciones no hay comparativa
    seasons = sorted({str(d.metadata.get("season")) for d in documents
                      if d.metadata.get("type") == doc_type})
    if not seasons:
        return None
    year = next(iter(years)) if years else seasons[-1]
    if years and year not in seasons:
        msg = (f"No tengo clasificacion indexada de {year} en los datos: "
               f"la base llega hasta la temporada {seasons[-1]}")
        if coverage:
            msg += (f" (ultima carrera indexada: "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']})")
        return msg + "."

    # Cada mencion queda asociada a UN referente. Un grupo de un solo
    # nombre es un referente explicito, tenga o no fila; un grupo
    # empatado ("Kimi" a secas) lo desempata la temporada por la fila.
    referentes = []
    for grupo in gs:
        if len(grupo) == 1:
            referentes.append((grupo[0], fila(doc_type, patron, year,
                                              grupo[0])))
            continue
        con = [n for n in grupo if fila(doc_type, patron, year, n)]
        if len(con) != 1:
            return None  # ni la temporada desempata: no se fuerza
        referentes.append((con[0], fila(doc_type, patron, year, con[0])))

    (na, ma), (nb, mb) = referentes
    if ma is None or mb is None:
        if ma is None and mb is None:
            return None  # ninguno tiene fila ese ano: no se fuerza
        # Un referente explicito sin fila es ausencia de datos, nunca
        # una sustitucion por otro nombre parecido.
        presente, ausente = (na, nb) if ma is not None else (nb, na)
        return (f"Segun los datos indexados, de esa pareja solo "
                f"{presente} aparece en la clasificacion de "
                f"{campeonato} de {year}: {ausente} no tiene fila "
                f"indexada, asi que no hay comparativa que calcular.")
    if int(ma.group(4)) > int(mb.group(4)):  # mejor posicion primero
        (na, ma), (nb, mb) = (nb, mb), (na, ma)
    en_curso = ma.group(3).startswith("ocupa")
    if en_curso:
        msg = (f"Segun los datos indexados, en {year} {na} va por delante "
               f"de {nb} en el campeonato de {campeonato}: ocupa la "
               f"posicion {ma.group(4)} con {ma.group(5)} puntos, frente a "
               f"la posicion {mb.group(4)} con {mb.group(5)} puntos")
    else:
        msg = (f"Segun los datos indexados, en {year} {na} quedo por "
               f"delante de {nb} en el campeonato de {campeonato}: termino "
               f"en la posicion {ma.group(4)} con {ma.group(5)} puntos, "
               f"frente a la posicion {mb.group(4)} con {mb.group(5)} puntos")
    if ma.group(6) and ma.group(6) != "0":
        msg += f" (victorias: {ma.group(6)} de {na}, {mb.group(6) or '0'} de {nb})"
    msg += "."
    if coverage and year == seasons[-1]:
        msg += (f"\n\n(Datos indexados hasta el "
                f"{coverage['ultima_carrera']}, {coverage['fecha']}.")
    return msg


def _clausula_victorias(nombre: str, n: int) -> str:
    """Como suena el recuento de un piloto o equipo dentro de la frase."""
    if n == 0:
        return f"{nombre} no ha ganado ninguna carrera"
    return f"{nombre} suma {n} victoria" + ("" if n == 1 else "s")


def career_comparison(question: str, documents: list,
                      coverage: dict | None = None) -> str | None:
    """Comparativa calculada de victorias entre dos pilotos o dos equipos a
    lo largo de TODAS las temporadas indexadas: "quien ha ganado mas
    carreras, Verstappen o Norris".

    Es la version sin temporada de head_to_head para el recuento de
    victorias: con un ano, con palabras de actualidad o con una carrera
    concreta la consulta vuelve a su camino normal (count_wins o la
    busqueda). Sin dos referentes inequivocos no se fuerza nada: un apodo
    compartido ("Kimi") deja la pregunta sin responder. La frase declara
    el rango de temporadas de la base y hasta que carrera llegan los datos,
    porque la base no cubre toda la historia de la F1.

    Si la pregunta restringe un constructor ("quien ha ganado mas carreras
    con Ferrari, Hamilton o Alonso"), se cuentan solo las victorias
    ganadas con ese equipo y la frase lo dice. Con dos constructores en
    una comparativa de pilotos no se reparte en silencio: la pregunta
    sigue su camino normal.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    # "quien" y "mas" son stopwords y no llegan a los tokens.
    if not re.search(r"\bquien", q):
        return None
    if not re.search(r"\bmas\b", q) and "delante" not in q_tokens:
        return None  # sin comparacion explicita no hay comparativa
    metrica = ("victoria" in q_tokens or "triunfo" in q_tokens
               or ("carrera" in q_tokens
                   and re.search(r"\bgan", q) is not None))
    if not metrica:
        return None  # puntos, podios o poles no se calculan aqui
    if (extract_years(question) or "temporada" in q_tokens
            or has_recency_intent(question)
            or _mentions_race(question, documents)):
        return None  # una temporada o una carrera concreta no es historico

    gs_drivers = _mention_groups(question, _names_of(documents, ("driver",)))
    gs_teams = _mention_groups(question,
                               _names_of(documents, ("constructor", "team")))
    if len(gs_drivers) == 2 and all(len(g) == 1 for g in gs_drivers):
        es_equipo, gs = False, gs_drivers
    elif (len(gs_teams) == 2 and all(len(g) == 1 for g in gs_teams)
          and not gs_drivers):
        # Equipo contra equipo solo si la pregunta no nombra pilotos: una
        # comparativa de equipos no puede dejar fuera a los pilotos
        # mencionados ("quien ha ganado mas, McLaren o Norris").
        es_equipo, gs = True, gs_teams
    else:
        return None  # sin dos referentes inequivocos no hay comparativa

    # Restriccion explicita de constructor en una comparativa de pilotos
    # ("... con Ferrari, Hamilton o Alonso"): se cuenta solo lo ganado con
    # ese equipo. Con dos constructores, o con uno ambiguo, no se reparte
    # en silencio y la consulta sigue su camino normal.
    equipo = None
    if not es_equipo and gs_teams:
        if len(gs_teams) > 1 or len(gs_teams[0]) != 1:
            return None
        equipo = gs_teams[0][0]

    seasons = sorted({str(d.metadata.get("season")) for d in documents
                      if d.metadata.get("type") == "race"})
    if not seasons:
        return None
    coverage = coverage if coverage is not None else corpus_coverage(documents)

    filtro = set(tokenize(equipo)) if equipo else set()

    def con_el_equipo(texto_equipo: str) -> bool:
        # Sin filtro vale cualquier carrera; con filtro, solo las ganadas
        # con ese constructor (mismo criterio de tokens que los equipos).
        if not filtro:
            return True
        tq = set(tokenize(texto_equipo))
        return tq <= filtro or filtro <= tq

    def victorias(nombre: str) -> int:
        total = 0
        for d in documents:
            if d.metadata.get("type") != "race":
                continue
            m = _RACE_WIN_RE.search(d.text)
            if not m:
                continue
            if es_equipo:
                tq, te = set(tokenize(m.group(2))), set(tokenize(nombre))
                if tq <= te or te <= tq:
                    total += 1
            elif m.group(1) == nombre and con_el_equipo(m.group(2)):
                total += 1
        return total

    # El orden de la frase sigue el orden de la pregunta.
    orden = {tok: i for i, tok in enumerate(tokenize(question))}

    def posicion(nombre: str) -> int:
        puestos = [orden[tok] for tok in tokenize(nombre)
                   if len(tok) > 3 and tok in orden]
        return min(puestos) if puestos else len(orden)

    gs = sorted(gs, key=lambda g: posicion(g[0]))
    na, nb = gs[0][0], gs[1][0]
    ca, cb = victorias(na), victorias(nb)
    rango = f"{seasons[0]} a {seasons[-1]}" if len(seasons) > 1 else seasons[0]
    con = f"con {equipo}, " if equipo else ""
    sufijo_equipo = f" con {equipo}" if equipo else ""
    if ca == 0 and cb == 0:
        msg = (f"En los datos indexados ({rango}), ni {na} ni {nb} "
               f"han ganado ninguna carrera{sufijo_equipo}.")
    else:
        msg = (f"En los datos indexados ({rango}), {con}"
               f"{_clausula_victorias(na, ca)} y "
               f"{_clausula_victorias(nb, cb)}")
        if ca == cb:
            msg += ": van empatados."
        else:
            msg += f": {na if ca > cb else nb} va por delante."
    if coverage:
        msg += (f"\n\n(Datos indexados hasta el "
                f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
    return msg


def best_season(question: str, documents: list,
                coverage: dict | None = None) -> str | None:
    """La mejor (o peor) temporada calculada de un piloto o equipo,
    dentro de la base: "cual fue la mejor temporada de Verstappen".

    El criterio por defecto son los puntos; si la pregunta pide
    victorias o posicion, se ordena por eso y se dice. Una metrica
    explicita no admitida (podios, poles...) no se sustituye por
    puntos: se declara lo que si se puede ordenar. Mismas guardas que el resto de respuestas calculadas: una carrera
    concreta o un ano en la consulta caen al camino de busqueda y sin
    forzar nunca. El nombre se resuelve por cobertura de tokens (el
    nombre completo o el apellido mandan; un empate como "Kimi" a
    secas no se fuerza) y sin filas de clasificacion es ausencia de
    datos declarada. Como la base no cubre toda la historia de la F1,
    la respuesta declara el rango de temporadas indexadas.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    mejor = "mejor" in q_tokens
    peor = "peor" in q_tokens
    if not mejor and not peor and re.search(r"\b(mas|menos)\b", q):
        # "temporada con mas victorias" es la mejor en victorias
        # ("mas" y "menos" son stopwords y no llegan a los tokens).
        mejor = bool(re.search(r"\bmas\b", q))
        peor = not mejor
    if mejor == peor:
        return None  # hace falta exactamente una direccion
    if "temporada" not in q_tokens and "ano" not in q_tokens:
        return None
    if _mentions_race(question, documents):
        return None  # una carrera concreta va por el camino de busqueda
    if extract_years(question):
        return None  # con un ano la pregunta es de esa temporada, no de la mejor

    # Metrica pedida: puntos por defecto; victorias o posicion si la
    # pregunta las pide explicitamente. Una metrica explicita no
    # admitida (podios, poles, vueltas...) no se sustituye por puntos:
    # se declara lo que si se puede ordenar.
    metrica_explicita = True
    if q_tokens & {"victoria", "victorias", "ganadas", "triunfos"}:
        metrica = "victorias"
    elif "posicion" in q_tokens:
        metrica = "posicion"
    elif "puntos" in q_tokens:
        metrica = "puntos"
    elif q_tokens & {"podio", "podios", "pole", "poles", "vuelta",
                     "vueltas", "abandono", "abandonos"}:
        return ("La mejor o peor temporada solo la calculo por puntos, "
                "victorias o posicion final; no tengo esa otra metrica "
                "en los datos para ordenar.")
    else:
        metrica = "puntos"
        metrica_explicita = False

    expanded = set(q_tokens)
    for t in q_tokens:
        expanded.update(ALIASES.get(t, ()))

    def cubre(nombre: str) -> int:
        return len({tok for tok in tokenize(nombre)
                    if len(tok) > 3 and tok in expanded})

    def unico(names: set) -> str | None:
        # El referente es quien mas palabras de la consulta cubre; a
        # cobertura igual ("Kimi" vale para dos) no se fuerza.
        mejor_cov = 0
        elegidos: list = []
        for n in sorted(names):
            c = cubre(n)
            if c > mejor_cov:
                mejor_cov, elegidos = c, [n]
            elif c == mejor_cov and c:
                elegidos.append(n)
        return elegidos[0] if len(elegidos) == 1 else None

    drivers = {d.metadata["name"] for d in documents
               if d.metadata.get("type") == "driver" and d.metadata.get("name")}
    teams = {d.metadata["name"] for d in documents
             if d.metadata.get("type") in ("constructor", "team")
             and d.metadata.get("name")}

    nombre = unico(drivers)
    doc_type, patron, campeonato = "standing", _STANDING_RE, "pilotos"
    if nombre is None:
        nombre = unico(teams)
        doc_type, patron, campeonato = ("constructor_standing",
                                        _CONSTRUCTOR_STANDING_RE,
                                        "constructores")
    if nombre is None:
        return None  # sin un referente claro no hay calculo

    filas = []
    seasons = set()
    for d in documents:
        if d.metadata.get("type") != doc_type:
            continue
        m = patron.search(d.text)
        if not m:
            continue
        seasons.add(m.group(1))
        if m.group(2) == nombre:
            filas.append(m)
    if not filas:
        if not seasons:
            return None
        rango = f"{min(seasons)} a {max(seasons)}"
        return (f"Segun los datos indexados, {nombre} no tiene "
                f"clasificacion en ninguna temporada de la base (que "
                f"cubre de {rango}), asi que no hay mejor temporada "
                f"que calcular.")

    def puntos(m) -> float:
        return float(m.group(5))

    def victorias(m) -> int:
        return int(m.group(6) or 0)

    rango = f"{min(seasons)} a {max(seasons)}"
    if len(filas) == 1:
        m = filas[0]
        return (f"Segun los datos indexados, {nombre} solo tiene una "
                f"temporada en la base ({rango}): la de {m.group(1)}, "
                f"en la que {_frase_posicion(m)} con {m.group(5)} puntos"
                f"{_frase_victorias(m)} en el campeonato de "
                f"{campeonato}.")
    def clave(m) -> tuple:
        if metrica == "victorias":
            return (victorias(m), puntos(m))
        if metrica == "posicion":
            return (-int(m.group(4)), puntos(m))
        return (puntos(m), victorias(m))

    if mejor:
        best = max(filas, key=clave)
    else:
        best = min(filas, key=clave)
    cual = "mejor" if mejor else "peor"
    en_metrica = f" en {metrica}" if metrica_explicita else ""
    msg = (f"En las temporadas indexadas ({rango}), la {cual} temporada "
           f"de {nombre}{en_metrica} fue la de {best.group(1)}: "
           f"{_frase_posicion(best)} con {best.group(5)} puntos"
           f"{_frase_victorias(best)} en el campeonato de {campeonato}.")
    # Si la ultima temporada de la base va en curso, la comparacion
    # puede cambiar: se declara hasta donde llegan los datos.
    ultima = max(seasons)
    en_curso = any(m.group(1) == ultima and m.group(3).startswith("ocupa")
                   for m in filas)
    if en_curso and coverage:
        msg += (f"\n\n(Datos indexados hasta el "
                f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
    return msg


def _frase_posicion(m) -> str:
    if m.group(3).startswith("ocupa"):
        return f"ocupa la posicion {m.group(4)}"
    return f"termino en la posicion {m.group(4)}"


def _frase_victorias(m) -> str:
    n = m.group(6)
    if n is None:
        return ""
    return f" y {n} {'victoria' if int(n) == 1 else 'victorias'}"


# Ultima ronda de cada calendario cerrado del corpus, verificada en
# https://api.jolpi.ca/ergast/f1/{season}/races.json?limit=100.
# El maximo de un corpus parcial NO prueba que sea la ultima ronda.
_FINAL_RACE_ROUNDS = {2021: 22, 2022: 22, 2023: 22, 2024: 24, 2025: 24, 2026: 23}


def win_streak(question: str, documents: list,
               coverage: dict | None = None) -> str | None:
    """Racha de victorias consecutivas calculada: "cual es la mayor racha
    de Verstappen", "que racha lleva Antonelli".

    Recorre las carreras del corpus en orden y cuenta las ganadas
    seguidas por ese piloto (o equipo). Con "lleva"/"actual" responde
    la racha viva al final de los datos (y si es cero, lo dice); si
    no, la mayor racha dentro del alcance. Con un ano, solo esa
    temporada. Sin forzar: el nombre se resuelve como en count_wins y
    una temporada sin carreras es ausencia declarada, nunca un cero.
    La base no cubre toda la historia de la F1, asi que la respuesta
    declara el rango de temporadas indexadas.
    """
    q = normalize(question)
    q_tokens = set(tokenize(question))
    racha = "racha" in q_tokens or (
        ("victoria" in q_tokens or "carrera" in q_tokens)
        and (q_tokens & {"seguida", "seguidas", "consecutiva",
                         "consecutivas", "seguido", "seguidos",
                         "consecutivo", "consecutivos"}))
    if not racha:
        return None
    actual = bool(re.search(r"\b(lleva|llevan|actual|vigente)\b", q))
    entity, is_team = _resolve_entity(question, documents)
    if entity is None:
        return None  # sin un referente claro no se calcula

    years = extract_years(question)
    if len(years) > 1:
        return None  # varios anos: no se elige uno en silencio
    races = []
    for d in documents:
        if d.metadata.get("type") != "race":
            continue
        season = str(d.metadata.get("season", ""))
        if not re.fullmatch(r"[0-9]{4}", season):
            continue
        round_no = d.metadata.get("round")
        if type(round_no) is not int or round_no < 1:
            match = re.fullmatch(rf"race-{season}-r([1-9][0-9]*)", d.id)
            round_no = int(match.group(1)) if match else None
        winner = _RACE_WIN_RE.search(d.text)
        date = _RACE_DATE_RE.search(d.text)
        name = re.search(r"^[Ee]l (.+?) de la temporada", d.text)
        races.append((season, date.group(0) if date else None,
                      name.group(1) if name else d.id,
                      winner.group(2 if is_team else 1) if winner else None,
                      round_no))
    seasons_all = sorted({r[0] for r in races if r[1] and r[3]})
    if years:
        races = [r for r in races if r[0] in years]
    if not any(r[1] and r[3] for r in races):
        ano = f" de {next(iter(years))}" if years else ""
        rango = (f" La base tiene resultados de {seasons_all[0]} a "
                 f"{seasons_all[-1]}." if seasons_all else "")
        return f"No tengo resultados de carreras utilizables{ano} para calcular la racha.{rango}"
    races.sort(key=lambda r: (r[0], r[4] is None, r[4] or 0, r[1] or ""))
    # Sin numero de ronda no se puede situar una ficha dentro de la
    # secuencia. Las demas rondas siguen siendo comprobables entre si.
    sin_ronda = {r[0] for r in races if r[4] is None}
    por_ronda = {}
    for r in races:
        if r[4] is None:
            continue
        key = (r[0], r[4])
        previa = por_ronda.setdefault(key, r)
        if (previa[1], previa[3]) != (r[1], r[3]):
            por_ronda[key] = (r[0], None, r[2], None, r[4])
    races = list(por_ronda.values())
    if not any(r[1] and r[3] for r in races):
        return "No hay rondas con resultado y orden verificables para calcular la racha."
    rango = (f"{seasons_all[0]} a {seasons_all[-1]}" if not years
             else next(iter(years)))

    def contiguas(a, b) -> bool:
        if a[0] == b[0]:
            return b[4] == a[4] + 1
        return (int(b[0]) == int(a[0]) + 1 and b[4] == 1
                and a[4] == _FINAL_RACE_ROUNDS.get(int(a[0])))

    mejor: list = []
    viva: list = []
    previa = None
    huecos = bool(sin_ronda) or races[0][4] != 1
    viva_parcial = huecos
    for r in races:
        if previa and not contiguas(previa, r):
            viva = []
            huecos = viva_parcial = True
        if not (r[1] and r[3]):
            viva = []
            huecos = viva_parcial = True
        elif r[3] == entity:
            viva.append(r)
            if len(viva) > len(mejor):
                mejor = list(viva)
        else:
            viva = []
            viva_parcial = False  # esta derrota si esta documentada
        previa = r

    nota_huecos = (" Hay huecos en los datos: no se han unido victorias "
                  "a traves de rondas sin confirmar." if huecos else "")

    def spanio(tramo: list) -> str:
        primera, ultima = tramo[0], tramo[-1]
        if primera[0] == ultima[0]:
            return f"del {primera[2]} al {ultima[2]} de {primera[0]}"
        return (f"del {primera[2]} de {primera[0]} al {ultima[2]} de "
                f"{ultima[0]}")

    if actual:
        ultima = races[-1]
        if ultima[0] in sin_ronda or not (ultima[1] and ultima[3]):
            msg = (f"No puedo confirmar la racha de {entity} al cierre de "
                   "los datos: faltan el orden o el resultado de carreras.")
        elif not viva:
            msg = (f"Al final de los datos indexados, {entity} no lleva "
                   f"ninguna victoria seguida: la ultima carrera "
                   f"indexada ({ultima[2]}, {ultima[1]}) la gano "
                   f"{ultima[3]}.")
        else:
            minimo = "al menos " if viva_parcial else ""
            if len(viva) == 1:
                msg = (f"Al final de los datos indexados, {entity} lleva {minimo}1 "
                       f"victoria seguida: la del {viva[0][2]} de {viva[0][0]}.")
            else:
                msg = (f"Al final de los datos indexados, {entity} lleva "
                       f"{minimo}{len(viva)} victorias seguidas: {spanio(viva)}.")
        msg += nota_huecos
        if coverage and (not years or years == {seasons_all[-1]}):
            msg += (f"\n\n(Datos indexados hasta el "
                    f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
        return msg

    if not mejor:
        return (f"Segun los datos indexados ({rango}), no hay victorias "
                f"confirmadas de {entity}." + nota_huecos)
    if len(mejor) == 1:
        detalle = f"1 victoria ({mejor[0][2]} de {mejor[0][0]})"
    else:
        detalle = f"{len(mejor)} victorias seguidas: {spanio(mejor)}"
    msg = (f"Segun los datos indexados ({rango}), la mayor racha "
           f"confirmada de {entity} es de {detalle}." + nota_huecos)
    if years and years == {seasons_all[-1]} and coverage:
        # La racha de la ultima temporada puede cambiar si va en curso.
        msg += (f"\n\n(Datos indexados hasta el "
                f"{coverage['ultima_carrera']}, {coverage['fecha']}.)")
    return msg


def diversify_enabled(explicit: bool | None) -> bool:
    """Diversificacion MMR activa por defecto; RAG_DIVERSIFY=off la quita."""
    if explicit is not None:
        return explicit
    setting = os.environ.get("RAG_DIVERSIFY", "on").strip().lower()
    return setting not in {"off", "no", "0", "false"}


@dataclass
class Document:
    """Un fragmento de conocimiento indexable."""
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


class BM25Index:
    """Indice BM25 en memoria, en Python puro.

    BM25 mejora al TF-IDF clasico: satura la frecuencia de terminos y
    normaliza la longitud de los documentos de forma suave, por lo que
    un documento corto no gana solo por ser corto.
    """

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.races = _races_index(documents)
        self.doc_tokens = [tokenize(d.text) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) or 1.0
        self.n_docs = len(documents)
        self.latest_season = max(
            (d.metadata.get("season") for d in documents
             if isinstance(d.metadata.get("season"), int)),
            default=None,
        )
        # Fecha de cada carrera (solo documentos tipo race), para "la ultima
        # carrera": entre las del alcance temporal activo gana la mas reciente.
        self.race_dates: list[str | None] = []
        for d in documents:
            if d.metadata.get("type") == "race":
                m = _RACE_DATE_RE.search(d.text)
                self.race_dates.append(m.group(0) if m else None)
            else:
                self.race_dates.append(None)
        self.tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        for tokens in self.doc_tokens:
            counts: dict[str, int] = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                self.df[tok] = self.df.get(tok, 0) + 1

    def _idf(self, token: str) -> float:
        # IDF de Robertson-Spärck Jones, acotado a valores positivos.
        df = self.df.get(token, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5,
               diversify: bool | None = None) -> list[tuple[Document, float]]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return []
        years = extract_years(query)
        recency = bool(q_terms & RECENCY_TERMS)
        if recency and not years and self.latest_season is not None:
            # "ultimo/reciente/actual" sin ano: la temporada mas reciente.
            years = {str(self.latest_season)}
        # Expansion de sinonimos de la consulta: el termino original pesa 1.0
        # y cada sinonimo un peso reducido.
        weighted = {t: 1.0 for t in q_terms}
        for term in q_terms:
            for syn in SYNONYMS.get(term, ()):
                weighted.setdefault(syn, SYNONYM_WEIGHT)
            for alias in ALIASES.get(term, ()):
                weighted.setdefault(alias, ALIAS_WEIGHT)
        gp_alias, gp_tokens, gp_ids = _gp_alias_matches(query, self.races, years)
        scored = []
        for doc, tf, dl, rdate in zip(self.documents, self.tf, self.doc_len,
                                      self.race_dates):  # rdate solo en races
            score = 0.0
            covered: set[str] = set()
            weights = weighted
            if doc.metadata.get("type") == "race" and doc.id in gp_ids:
                weights = weighted.copy()
                for token in gp_tokens:
                    weights.setdefault(token, ALIAS_WEIGHT)
                covered.add(gp_alias)
                covered.update(q_terms & {"gp", "gran", "premio", "grand", "prix"})
            for tok, weight in weights.items():
                freq = tf.get(tok, 0)
                if not freq:
                    continue
                if tok in q_terms:
                    covered.add(tok)
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += weight * self._idf(tok) * (freq * (self.k1 + 1)) / denom
            # Un apodo queda cubierto si el documento nombra al piloto:
            # "Checo" se satisface con un texto que dice "Sergio Perez".
            for term in q_terms:
                if term not in covered and any(tf.get(a, 0) for a in ALIASES.get(term, ())):
                    covered.add(term)
            # "carrera" tambien la cubre un documento que ES una carrera,
            # aunque su texto no use la palabra (las fichas dicen "Grand
            # Prix" y "se disputo", no "carrera").
            if "carrera" in q_terms and doc.metadata.get("type") == "race":
                covered.add("carrera")
            if score > 0:
                # Cobertura: un documento que no cubre todos los terminos
                # originales de la consulta se penaliza en proporcion, asi
                # un sinonimo suelto no adelanta a una coincidencia plena.
                coverage = len(covered) / len(q_terms)
                score *= coverage
                # Ajuste por temporada: con un ano en la consulta, los
                # documentos de esa temporada suben y los de otras bajan.
                if years:
                    season = str(doc.metadata.get("season", ""))
                    if season:
                        score *= SEASON_BOOST if season in years else SEASON_DAMP
                # "El campeon" sin mas: el de pilotos, no el de constructores.
                if ("campeon" in q_terms
                        and not (q_terms & CONSTRUCTOR_TERMS)
                        and doc.metadata.get("type") == "champion"
                        and "-drivers" in doc.id):
                    score *= DRIVERS_CHAMPION_BOOST
                scored.append([doc, score, rdate])
        if recency:
            # La carrera mas reciente ENTRE las que encajan con la consulta:
            # "la ultima victoria de Hamilton" es su ultima carrera ganada,
            # no necesariamente la ultima del calendario.
            dates = [rdate for doc, s, rdate in scored if rdate and years
                     and str(doc.metadata.get("season", "")) in years]
            if dates:
                latest = max(dates)
                for entry in scored:
                    if entry[2] == latest:
                        entry[1] *= RACE_RECENCY_BOOST
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = [(doc, s) for doc, s, _ in scored]
        if diversify_enabled(diversify):
            return diversify_groups(scored, top_k)
        return scored[:top_k]


def cosine(a: list[float], b: list[float]) -> float:
    """Similitud de coseno entre dos vectores, en Python puro."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def openai_embed(texts: list[str]) -> list[list[float]]:
    """Embeddings con OpenAI (text-embedding-3-small por defecto).

    Requiere OPENAI_API_KEY y el paquete openai. Se usa un unico
    lote por llamada; para bases grandes convendria paginar.
    """
    from openai import OpenAI  # import perezoso: dependencia opcional

    client = OpenAI()
    model = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    resp = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in resp.data]


class EmbeddingIndex:
    """Indice por embeddings: cada documento es un vector y la busqueda
    es similitud de coseno. Captura sinonimos y parafrasis que BM25 no ve
    ("maximo ganador" ~ "piloto con mas titulos").

    La funcion de embedding es inyectable para poder probar sin red.

    Con `cache_path` los vectores se guardan en un JSON local: en la
    siguiente ejecucion solo se calculan los embeddings de los documentos
    nuevos o modificados, en vez de recalcular toda la base (ahorro de
    tiempo y de llamadas a la API). La clave de cada vector es el hash del
    modelo y del texto, asi que un documento editado se recalcula solo y
    los vectores de documentos borrados se purgan al guardar.
    """

    def __init__(self, documents: list[Document], embed_fn=None, cache_path: str | Path | None = None):
        self.documents = documents
        self.embed_fn = embed_fn or openai_embed
        self.model = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        texts = [d.text for d in documents]
        keys = [self._cache_key(t) for t in texts]
        cache = self._load_cache(cache_path)
        self.vectors: list[list[float]] = [[] for _ in texts]
        missing = []
        for i, key in enumerate(keys):
            if key in cache:
                self.vectors[i] = cache[key]
            else:
                missing.append(i)
        if missing:
            nuevos = self.embed_fn([texts[i] for i in missing])
            for i, vec in zip(missing, nuevos):
                self.vectors[i] = vec
                cache[keys[i]] = vec
            self._save_cache(cache_path, cache, set(keys))

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode("utf-8")).hexdigest()

    @staticmethod
    def _load_cache(cache_path: str | Path | None) -> dict:
        if not cache_path:
            return {}
        try:
            data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            return data.get("vectors", {}) if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _save_cache(cache_path: str | Path | None, cache: dict, valid_keys: set) -> None:
        if not cache_path:
            return
        cache = {k: v for k, v in cache.items() if k in valid_keys}
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps({"vectors": cache}), encoding="utf-8")
        tmp.replace(path)  # escritura atomica: nunca deja un cache a medias

    def search(self, query: str, top_k: int = 5,
               diversify: bool | None = None) -> list[tuple[Document, float]]:
        if not query.strip():
            return []
        q_vec = self.embed_fn([query])[0]
        scored = [(doc, cosine(q_vec, vec)) for doc, vec in zip(self.documents, self.vectors)]
        scored = [(doc, s) for doc, s in scored if s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        if diversify_enabled(diversify):
            return diversify_groups(scored, top_k)
        return scored[:top_k]


class HybridIndex:
    """Combina BM25 y embeddings con fusion de rango reciproco (RRF).

    BM25 acierta con terminos exactos ("GP de Monaco 2024") y los
    embeddings con sinonimos y parafrasis ("maximo ganador"); el hibrido
    junta ambos mundos. RRF suma 1/(k + rango) de cada lista, asi que no
    hace falta calibrar las escalas de puntuacion de cada motor: un
    documento bien posicionado en las dos listas queda el primero, y uno
    que solo ve un motor puede entrar si el otro no lo encontro.

    Toma los `candidatos` primeros de cada motor y devuelve el top_k
    fusionado. La puntuacion devuelta es la suma RRF (sin unidad).
    """

    def __init__(self, documents: list[Document], embed_fn=None,
                 cache_path: str | Path | None = None, rrf_k: int = 60,
                 candidatos: int = 10):
        self.bm25 = BM25Index(documents)
        self.embeddings = EmbeddingIndex(documents, embed_fn=embed_fn, cache_path=cache_path)
        self.rrf_k = rrf_k
        self.candidatos = candidatos

    def search(self, query: str, top_k: int = 5,
               diversify: bool | None = None) -> list[tuple[Document, float]]:
        if not tokenize(query):
            return []
        fusion: dict[str, float] = {}
        docs: dict[str, Document] = {}
        for resultados in (self.bm25.search(query, top_k=self.candidatos, diversify=False),
                           self.embeddings.search(query, top_k=self.candidatos, diversify=False)):
            for rango, (doc, _score) in enumerate(resultados):
                fusion[doc.id] = fusion.get(doc.id, 0.0) + 1.0 / (self.rrf_k + rango + 1)
                docs[doc.id] = doc
        orden = sorted(fusion.items(), key=lambda x: x[1], reverse=True)
        fused = [(docs[doc_id], score) for doc_id, score in orden]
        if diversify_enabled(diversify):
            return diversify_groups(fused, top_k)
        return fused[:top_k]


# Alias por compatibilidad: antes existia TfidfIndex.
TfidfIndex = BM25Index


def load_documents(path: str | Path) -> list[Document]:
    """Carga documentos desde un JSONL: {"id": ..., "text": ..., "metadata": {...}}"""
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                docs.append(Document(id=row["id"], text=row["text"],
                                     metadata=row.get("metadata", {})))
    return docs


SYSTEM_PROMPT = (
    "Eres un asistente experto en Formula 1. Responde SOLO con la informacion "
    "del contexto proporcionado. Si el contexto no contiene la respuesta, di "
    "claramente que no tienes ese dato. Responde en espanol, de forma concisa. "
    "Cuando uses un dato de un fragmento, citalo entre corchetes al final de la "
    "frase, p. ej. [Fragmento 2]."
)


def build_prompt(question: str, results: list[tuple[Document, float]]) -> str:
    # Cada fragmento lleva el id de su documento (fuente) para que la
    # respuesta redactada pueda citar de donde sale cada dato.
    context = "\n\n".join(
        f"[Fragmento {i}] (fuente: {doc.id}) {doc.text}"
        for i, (doc, _) in enumerate(results, 1)
    )
    return (
        f"Contexto recuperado:\n{context}\n\n"
        f"Pregunta: {question}\n\n"
        "Respuesta (basada unicamente en el contexto):"
    )


def generate_with_llm(prompt: str) -> str:
    """Genera la respuesta con OpenAI. Requiere OPENAI_API_KEY."""
    from openai import OpenAI  # import perezoso: dependencia opcional

    client = OpenAI()
    resp = client.chat.completions.create(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def extractive_answer(results: list[tuple[Document, float]]) -> str:
    """Respuesta sin LLM: devuelve los fragmentos recuperados, con su fuente."""
    lines = ["No tengo un LLM configurado, pero esto es lo mas relevante que encontre:\n"]
    for i, (doc, score) in enumerate(results, 1):
        lines.append(f"{i}. {doc.text} (fuente: {doc.id})")
    lines.append("\n(Configura OPENAI_API_KEY para respuestas redactadas.)")
    return "\n".join(lines)


class F1Rag:
    """Pipeline completo: carga documentos, indexa y responde.

    El recuperador se elige con `retriever` o la variable RAG_RETRIEVER:
    "bm25" (por defecto, sin dependencias), "embeddings" o "hybrid"
    (estos dos requieren OPENAI_API_KEY y el paquete openai).
    """

    def __init__(self, data_path: str | Path, retriever: str | None = None, embed_fn=None):
        self.documents = load_documents(data_path)
        if not self.documents:
            raise ValueError(f"Sin documentos en {data_path}")
        self.coverage = corpus_coverage(self.documents)
        retriever = (retriever or os.environ.get("RAG_RETRIEVER", "bm25")).lower()
        if retriever == "embeddings":
            self.index = EmbeddingIndex(self.documents, embed_fn=embed_fn,
                                        cache_path=self._embedding_cache_path(data_path))
        elif retriever == "hybrid":
            self.index = HybridIndex(self.documents, embed_fn=embed_fn,
                                     cache_path=self._embedding_cache_path(data_path))
        elif retriever == "bm25":
            self.index = TfidfIndex(self.documents)
        else:
            raise ValueError(
                f"Recuperador desconocido: {retriever} "
                "(usa 'bm25', 'embeddings' u 'hybrid')"
            )

    @staticmethod
    def _embedding_cache_path(data_path: str | Path) -> Path | None:
        """Ruta del cache de embeddings para una base de datos.

        Por defecto, junto a los datos (data/f1_data.embeddings.json).
        RAG_EMBEDDING_CACHE permite otra ruta, o desactivarlo con "off".
        """
        setting = os.environ.get("RAG_EMBEDDING_CACHE", "auto").strip()
        if setting.lower() in {"off", "no", "0", "false"}:
            return None
        if setting and setting.lower() != "auto":
            return Path(setting)
        return Path(data_path).with_suffix(".embeddings.json")

    def ask(self, question: str, top_k: int = 5,
            diversify: bool | None = None) -> dict:
        results = self.index.search(question, top_k=top_k, diversify=diversify)
        if not results:
            return {
                "answer": "No encontre nada relevante en la base de conocimiento.",
                "sources": [],
            }
        counting = count_wins(question, self.documents, coverage=self.coverage)
        standing = standing_lookup(question, self.documents, coverage=self.coverage)
        calendario = calendar_lookup(question, self.documents, coverage=self.coverage)
        podio = podium_lookup(question, self.documents, coverage=self.coverage)
        cara_a_cara = head_to_head(question, self.documents, coverage=self.coverage)
        historico = career_comparison(question, self.documents,
                                      coverage=self.coverage)
        mejor_temporada = best_season(question, self.documents, coverage=self.coverage)
        racha = win_streak(question, self.documents, coverage=self.coverage)
        calculado = (racha or counting or standing or calendario or podio
                     or cara_a_cara or historico
                     or mejor_temporada)  # una consulta no dispara dos
        prompt = build_prompt(question, results)
        if os.environ.get("OPENAI_API_KEY"):
            if calculado:
                prompt += f"\n\nDato calculado de los documentos (usalo tal cual): {calculado}"
            answer = generate_with_llm(prompt)
        else:
            answer = extractive_answer(results)
            if calculado:
                answer = calculado + "\n\n" + answer
        if self.coverage and has_recency_intent(question):
            # Las preguntas de actualidad se responden con los datos
            # indexados, que pueden ir por detras del calendario real:
            # la respuesta dice hasta que carrera llegan.
            nota = (f"(Datos indexados hasta el "
                    f"{self.coverage['ultima_carrera']}, "
                    f"{self.coverage['fecha']}.)")
            if nota not in answer:  # el recuento ya la pudo incluir
                answer += "\n\n" + nota
        return {
            "answer": answer,
            "sources": [
                {"id": doc.id, "score": round(score, 4),
                 "text": doc.text, "metadata": doc.metadata}
                for doc, score in results
            ],
        }
