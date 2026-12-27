"""Room inventory scraped from the UFRN Campus Virtual.

The open data portal publishes no room catalogue, but the Campus Virtual
(https://campusvirtual.ufrn.br), an extension project of the university itself,
describes every building - and the five *Setores de Aulas* list their rooms by
name.  Those names are the same codes the ``local`` field of ``turmas`` uses
("4A1", "2E3"), which is what makes the inventory joinable.

The site renders client-side, so the HTML is an empty shell; the data comes from
an undocumented endpoint::

    POST /mapa/detalhes/   body: idLocalidade=<n>

(the parameter name is in ``/assets/js/map-scripts.js``).  Ids run 1..~267.

Room names appear in prose, including ranges - "o bloco H abriga as salas 1H1 a
1H14" - so a literal code match finds 2 rooms where there are 14.  Ranges are
expanded here.

    python -m uctp.campus_virtual --out data_ufrn/salas_campus_virtual.csv
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd

ENDPOINT = "https://campusvirtual.ufrn.br/mapa/detalhes/"
MAX_ID = 300

#: "4A1", "2E12" - setor digit, block letter, room number.
CODE = re.compile(r"\b([1-5])([A-H])(\d{1,2})\b")
#: "salas 1H1 a 1H14" / "1H1 até 1H14"
RANGE = re.compile(r"\b([1-5][A-H])(\d{1,2})\s*(?:a|at[ée])\s*([1-5][A-H])(\d{1,2})\b")
TAGS = re.compile(r"<[^>]+>")


def fetch(id_localidade: int, timeout: int = 20) -> dict | None:
    """One locality, via curl (the site's TLS chain trips the default trust store)."""
    try:
        done = subprocess.run(
            ["curl", "-sS", "-X", "POST", ENDPOINT,
             "-H", "X-Requested-With: XMLHttpRequest",
             "-d", f"idLocalidade={id_localidade}"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        payload = json.loads(done.stdout)
    except Exception:
        return None
    place = (payload or {}).get("localidade") or {}
    return place if place.get("nome") else None


def room_codes(text: str) -> list:
    """Every room code in a description, with ``X a Y`` ranges expanded."""
    clean = TAGS.sub(" ", text or "")
    found: set = set()

    for prefix_a, start, prefix_b, end in RANGE.findall(clean):
        if prefix_a != prefix_b:
            continue
        first, last = int(start), int(end)
        if first <= last and last - first <= 40:
            for number in range(first, last + 1):
                found.add(f"{prefix_a}{number}")

    for setor, block, number in CODE.findall(clean):
        found.add(f"{setor}{block}{int(number)}")

    return sorted(found, key=lambda c: (c[0], c[1], int(c[2:])))


def scrape(max_id: int = MAX_ID, pause: float = 0.05, verbose: bool = True):
    """Walk the locality ids and return ``(places, rooms)`` frames."""
    places, rooms = [], []
    for identifier in range(1, max_id + 1):
        place = fetch(identifier)
        if not place:
            continue
        description = " ".join(
            str(place.get(field) or "")
            for field in ("descricao", "descricao_localidade", "detalhes")
        )
        codes = room_codes(description)
        places.append(
            {
                "id_localidade": place.get("id_localidade"),
                "nome": place.get("nome"),
                "centro": place.get("centro") or "",
                "tipo": place.get("id_tipo_localidade"),
                "latitude": place.get("latitude"),
                "longitude": place.get("longitude"),
                "area": place.get("area") or "",
                "n_salas": len(codes),
            }
        )
        for code in codes:
            rooms.append(
                {
                    "sala": code,
                    "setor": code[0],
                    "bloco": code[1],
                    "numero": int(code[2:]),
                    "predio": place.get("nome"),
                    "id_localidade": place.get("id_localidade"),
                    "centro": place.get("centro") or "",
                    "latitude": place.get("latitude"),
                    "longitude": place.get("longitude"),
                }
            )
        if verbose and len(places) % 50 == 0:
            print(f"  {len(places)} localidades lidas (id {identifier})", flush=True)
        time.sleep(pause)

    df_places = pd.DataFrame(places)
    df_rooms = pd.DataFrame(rooms).drop_duplicates("sala") if rooms else pd.DataFrame()
    return df_places, df_rooms


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data_ufrn/salas_campus_virtual.csv")
    parser.add_argument("--max-id", type=int, default=MAX_ID)
    args = parser.parse_args(argv)

    places, rooms = scrape(args.max_id)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rooms.sort_values(["setor", "bloco", "numero"]).to_csv(
        out, index=False, encoding="utf-8-sig"
    )
    places.to_csv(out.with_name("localidades_campus_virtual.csv"),
                  index=False, encoding="utf-8-sig")

    print(f"\n{len(places)} localidades, {len(rooms)} salas")
    if not rooms.empty:
        print(rooms.groupby("predio").size().sort_values(ascending=False).head(10).to_string())
    print(f"-> {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
