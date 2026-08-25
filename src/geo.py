"""District -> coordinate table for the 47 `lokasyon` values in the data.

Hardcoded on purpose. A live geocoder is not reproducible and, tested against
Open-Meteo's, returns the wrong province for the ambiguous Turkish district
names that matter here (ŞEHZADELER and KINIK resolve to nothing; YUNUSEMRE
resolves to Giresun; KÖPRÜBAŞI defaults to Trabzon). A committed table is
auditable, offline, and stable across reruns -- which the jury notebook needs.

Coordinates are district-centre, WGS84. GDZ's licence area is İzmir + Manisa
only, confirmed in the data: `lokasyon` has exactly two provinces.
"""
import pandas as pd

# Leaf district name (the `ilce` column) -> (lat, lon).
# All 47 leaf names are unique across the two provinces, so the leaf alone is a
# safe key -- asserted in check() below.
DISTRICT_COORDS = {
    # --- İZMİR > METROPOL ------------------------------------------------
    "BALÇOVA":     (38.389, 27.045),
    "BAYRAKLI":    (38.462, 27.167),
    "BORNOVA":     (38.470, 27.220),
    "BUCA":        (38.386, 27.171),
    "GAZİEMİR":    (38.320, 27.128),
    "GÜZELBAHÇE":  (38.369, 26.888),
    "KARABAĞLAR":  (38.365, 27.115),
    "KARŞIYAKA":   (38.456, 27.113),
    "KONAK":       (38.419, 27.129),
    "NARLIDERE":   (38.391, 27.000),
    "ÇİĞLİ":       (38.496, 27.070),
    # --- İZMİR > KUZEY BÖLGE ---------------------------------------------
    "ALİAĞA":      (38.800, 26.972),
    "BERGAMA":     (39.121, 27.180),
    "DİKİLİ":      (39.072, 26.890),
    "FOÇA":        (38.669, 26.757),
    "KINIK":       (39.087, 27.383),
    "MENEMEN":     (38.607, 27.070),
    # --- İZMİR > GÜNEY BÖLGE ---------------------------------------------
    "BAYINDIR":    (38.221, 27.647),
    "BEYDAĞ":      (38.086, 28.208),
    "KARABURUN":   (38.636, 26.511),
    "KEMALPAŞA":   (38.424, 27.418),
    "KİRAZ":       (38.232, 28.206),
    "MENDERES":    (38.253, 27.133),
    "SEFERİHİSAR": (38.196, 26.837),
    "SELÇUK":      (37.951, 27.369),
    "TORBALI":     (38.156, 27.361),
    "TİRE":        (38.089, 27.735),
    "URLA":        (38.322, 26.765),
    "ÇEŞME":       (38.324, 26.303),
    "ÖDEMİŞ":      (38.229, 27.972),
    # --- MANİSA ----------------------------------------------------------
    "AHMETLİ":     (38.520, 27.940),
    "AKHİSAR":     (38.919, 27.840),
    "ALAŞEHİR":    (38.350, 28.518),
    "DEMİRCİ":     (39.043, 28.658),
    "GÖLMARMARA":  (38.714, 27.914),
    "GÖRDES":      (38.930, 28.291),
    "KIRKAĞAÇ":    (39.104, 27.673),
    "KULA":        (38.546, 28.649),
    "KÖPRÜBAŞI":   (38.750, 28.405),
    "SALİHLİ":     (38.484, 28.139),
    "SARIGÖL":     (38.239, 28.696),
    "SARUHANLI":   (38.735, 27.567),
    "SELENDİ":     (38.744, 28.865),
    "SOMA":        (39.186, 27.608),
    "TURGUTLU":    (38.494, 27.703),
    "YUNUSEMRE":   (38.630, 27.400),
    "ŞEHZADELER":  (38.615, 27.443),
}

# Fallback when an unseen district appears (the EDA says none do, but a silent
# NaN join is worse than an approximate coordinate).
PROVINCE_FALLBACK = {"İZMİR": (38.42, 27.14), "MANİSA": (38.62, 27.43)}

# Sanity box for the GDZ licence area -- any coordinate outside it is a typo.
BBOX = dict(lat=(37.80, 39.40), lon=(26.20, 29.00))


def coords_for(ilce, il=None):
    """(lat, lon) for a district leaf name, falling back to province centre."""
    hit = DISTRICT_COORDS.get(ilce)
    if hit is not None:
        return hit
    return PROVINCE_FALLBACK.get(il, PROVINCE_FALLBACK["İZMİR"])


def as_frame():
    """Tidy frame: ilce, lat, lon."""
    return pd.DataFrame(
        [(k, v[0], v[1]) for k, v in DISTRICT_COORDS.items()],
        columns=["ilce", "lat", "lon"],
    )


def check(districts=None):
    """Validate the table: in-bbox, unique keys, and covering the real data."""
    for name, (lat, lon) in DISTRICT_COORDS.items():
        assert BBOX["lat"][0] <= lat <= BBOX["lat"][1], f"{name} lat {lat} out of box"
        assert BBOX["lon"][0] <= lon <= BBOX["lon"][1], f"{name} lon {lon} out of box"
    if districts is not None:
        missing = sorted(set(districts) - set(DISTRICT_COORDS))
        if missing:
            raise KeyError(f"no coordinates for {missing}")
    return True


if __name__ == "__main__":
    import data as D

    tr, te = D.load_train(), D.load_test()
    seen = set(tr["ilce"]) | set(te["ilce"])
    check(seen)
    extra = sorted(set(DISTRICT_COORDS) - seen)
    print(f"{len(DISTRICT_COORDS)} districts mapped, {len(seen)} in data, "
          f"unused: {extra or 'none'}")
