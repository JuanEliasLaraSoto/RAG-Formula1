"""Anade a las fichas de carrera el podio verificado en la fuente.

Los datos de la base se construyeron con la API compatible con Ergast
(https://api.jolpi.ca/ergast/f1/...). Este script pide los resultados de
cada temporada indexada, se queda con las tres primeras posiciones y las
guarda en el metadata de la ficha de carrera ("podium": posicion, piloto
y equipo). No toca el texto de las fichas ni ningun otro documento: la
busqueda y las respuestas que ya existian se quedan igual.

Solo escribe un podio cuando la carrera de la API coincide con la ficha
en nombre y ganador; si no coincide, la deja sin podio y lo cuenta al
final, para no mezclar datos de fuentes distintas.

Uso:
    python src/add_podiums.py --data data/f1_data.jsonl [--cache-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request

API = "https://api.jolpi.ca/ergast/f1/{season}/results.json?limit=100&offset={offset}"
WIN_RE = re.compile(r"^El (.+?) de la temporada (\d{4}).*?Gano (.+?) con (.+?) en un tiempo")


def _get(url: str, tries: int = 5) -> dict:
    for intento in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=25) as respuesta:
                return json.loads(respuesta.read())
        except Exception as error:  # 429 y cortes de red: se reintenta
            if intento == tries - 1:
                raise
            time.sleep(3 * (intento + 1))
            print(f"  reintento {intento + 1}: {error}")
    raise RuntimeError(url)


def season_results(season: int, cache_dir: str | None = None,
                   pause: float = 1.5) -> dict:
    """Carreras de una temporada por numero de ronda, con sus resultados."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        ruta = os.path.join(cache_dir, f"{season}.json")
        if os.path.exists(ruta):
            with open(ruta, encoding="utf-8") as f:
                return json.load(f)
    races: dict = {}
    offset = 0
    while True:
        datos = _get(API.format(season=season, offset=offset))
        mrdata = datos["MRData"]
        for race in mrdata["RaceTable"]["Races"]:
            races[race["round"]] = race
        offset += 100
        if offset >= int(mrdata["total"]):
            break
        time.sleep(pause)
    if cache_dir:
        with open(os.path.join(cache_dir, f"{season}.json"), "w", encoding="utf-8") as f:
            json.dump(races, f)
    return races


def podium_of(race: dict) -> list:
    """Las tres primeras posiciones de una carrera, en orden."""
    filas = sorted(race.get("Results", []), key=lambda r: int(r["position"]))
    return [{"position": int(f["position"]),
             "driver": f"{f['Driver']['givenName']} {f['Driver']['familyName']}",
             "team": f["Constructor"]["name"]}
            for f in filas[:3]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/f1_data.jsonl")
    parser.add_argument("--cache-dir", default=None,
                        help="Guarda y reutiliza los resultados por temporada.")
    args = parser.parse_args()

    with open(args.data, encoding="utf-8") as f:
        filas = [json.loads(linea) for linea in f if linea.strip()]

    temporadas = sorted({d["metadata"]["season"] for d in filas
                         if d["metadata"].get("type") == "race"})
    cache: dict = {}
    anadidos = 0
    sin_podio = []
    for doc in filas:
        meta = doc["metadata"]
        if meta.get("type") != "race":
            continue
        season, ronda = meta["season"], str(meta.get("round"))
        if season not in cache:
            cache[season] = season_results(season, args.cache_dir)
        race = cache[season].get(ronda)
        match = WIN_RE.search(doc["text"])
        if race is None or match is None:
            sin_podio.append((doc["id"], "sin carrera en la fuente"))
            continue
        podio = podium_of(race)
        if (len(podio) < 3 or race["raceName"] != match.group(1)
                or podio[0]["driver"] != match.group(3)):
            sin_podio.append((doc["id"], "la fuente no coincide con la ficha"))
            continue
        meta["podium"] = podio
        anadidos += 1

    with open(args.data, "w", encoding="utf-8") as f:
        for doc in filas:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"Podios anadidos: {anadidos}")
    if sin_podio:
        print(f"Sin podio verificado: {len(sin_podio)}")
        for doc_id, motivo in sin_podio:
            print(f"  {doc_id}: {motivo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
