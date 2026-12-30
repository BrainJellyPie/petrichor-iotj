"""The 41 sayings on rain of the Signal Service collection of 1883 (H. H. C. Dunwoody, Weather Proverbs,
Signal Service Notes No. IX) as rules.  A vote is +1 if the saying announces rain, -1 if it announces dry weather, and 0 if it is silent.
Each rule uses only readings up to the present hour.  compile_votes also returns the 26 instrument values at the present hour.
"""

import numpy as np, pandas as pd

# key, short label, wording in the collection, needs a cloud sensor
BOOK = [
    (
        "glass_low",
        "Glass low, glass high",
        "When the glass is low, look out for a blow; when it rises high, let all your kites fly.",
        0,
    ),
    (
        "glass_falls",
        "Glass falls a tenth",
        "If barometer falls one-tenth of an inch between 7 a.m. and 12 m., bad weather follows within thirty hours.",
        0,
    ),
    ("rapid_rise", "Rapid rise, unsettled", "A rapid rise of barometer indicates unsettled weather.", 0),
    ("south", "South wind, rain's mouth", "When the wind is in the south it is in the rain's mouth.", 0),
    ("east", "East wind, no good", "When the wind is in the east 'tis neither good for man nor beast.", 0),
    ("west", "West wind, weather best", "Wind in the west, weather at the best.", 0),
    ("northwest", "Northwest, do business", "Do business with men when the wind is in the northwest.", 0),
    ("north", "North wind, cold and snow", "Wind from the north, cold and snow.", 0),
    (
        "veer",
        "Veering fair, backing foul",
        "A veering wind indicates fair weather, a backing wind foul weather.",
        0,
    ),
    (
        "back_fall",
        "Wind backs, glass falls",
        "Backing of wind to southward, with falling barometer, nearly always followed by bad weather.",
        0,
    ),
    ("sun_course", "Wind follows the sun", "If wind follows sun's course, expect fair weather.", 0),
    ("still", "No ill if wind is still", "No weather is ill if the wind is still.", 0),
    ("calm_storm", "Calm before a storm", "Always a calm before a storm.", 0),
    (
        "hushed_heat",
        "Wind hushed, sudden heat",
        "If the wind be hushed with sudden heat, expect heavy rain.",
        0,
    ),
    ("whistling", "Whistling wind indoors", "The whistling of the wind heard within doors denotes rain.", 0),
    ("sun_burns", "Sun burns hot", "When the sun burns more than usual, rain may be expected.", 0),
    (
        "winter_warm",
        "Warm spell in winter",
        "In winter, high temperatures are generally followed by bad weather.",
        0,
    ),
    ("heavy_dew", "Heavy dew, fair", "Heavy dew indicates fair weather.", 0),
    ("no_dew", "No dew for three days", "The absence of dew for three days indicates rain.", 0),
    ("early_dew", "Dew before midnight", "With dew before midnight, the next day will sure be bright.", 0),
    (
        "noon_damp",
        "Damper noon to three",
        "Increase of humidity between 12 m. and 3 p.m. is usually followed by rain before night on same day.",
        0,
    ),
    ("salt", "Salt turns damp", "Salts become damp before rain.", 0),
    ("doors", "Doors hard to shut", "Doors and windows are hard to shut in damp weather.", 0),
    ("ropes", "Ropes hard to untwist", "Ropes difficult to untwist indicate bad weather.", 0),
    ("walls", "Walls sweat", "When the walls are more than usually damp rain is expected.", 0),
    ("fog_rain", "Fog, rain in a day", "Fogs are usually followed by rain within twenty-four hours.", 0),
    ("fog_summer", "Summer fog, fair", "A summer fog is a good indication of fair weather.", 0),
    (
        "smoke",
        "Smoke falls, smoke rises",
        "Smoke falling to the ground indicates rain; smoke ascending indicates clear weather.",
        0,
    ),
    ("sound", "Sound carries far", "When on calm days the sound is carried far, rain follows.", 0),
    ("evening_red", "Evening red", "Red skies in the evening precede fine morrows.", 1),
    (
        "morning_gray",
        "Evening red, morning gray",
        "Evening red and morning gray are sure signs of a fine day.",
        1,
    ),
    (
        "crimson_dawn",
        "Crimson morning",
        "Crimson sky in morning is generally followed by rain within twelve hours.",
        1,
    ),
    ("pale_sun", "Sun pale to bed", "If the sun goes pale to bed, 'twill rain to-morrow, it is said.", 1),
    (
        "low_clouds",
        "Clouds float low",
        "Clouds floating low enough to cast shadows on the ground are usually followed by rain.",
        1,
    ),
    (
        "bright_dark",
        "Clouds bright or dark",
        "If clouds be bright, 'twill clear to-night; if clouds be dark, 'twill rain, do you hark?",
        1,
    ),
    (
        "cirrus_fall",
        "Cirrus, falling glass",
        "If cirrus clouds form in fine weather with a falling barometer, it is almost sure to rain.",
        1,
    ),
    ("mackerel", "Mackerel sky", "Mackerel sky and mare's tails make lofty ships carry low sails.", 1),
    (
        "halo",
        "Halo round the moon",
        "Halos seen on successive nights indicate rain within twenty-four hours.",
        1,
    ),
    ("clear_moon", "Moon rises clear", "If the full moon rises clear, expect fine weather.", 1),
    ("many_stars", "Sky full of stars", "When the sky is very full of stars, expect rain.", 1),
    (
        "blue_patch",
        "Blue patch northwest",
        "Enough blue sky in the northwest to make a Scotchman a jacket is a sign of approaching clear weather.",
        1,
    ),
]
KEYS = [b[0] for b in BOOK]
LABEL = {b[0]: b[1] for b in BOOK}
SKY = np.array([b[3] for b in BOOK], bool)
HIGH = 2400.0  # metres; cloud bases above this count as high cloud for a ceilometer that stops at 3.7 km


def lag(a, k):
    return np.r_[np.full(k, np.nan), a[:-k]]


def trail(a, w, f, lo=None):
    return getattr(pd.Series(a).rolling(w, min_periods=lo or max(2, w // 3)), f)().values


def base_stats(a, w=720, prior=None, k0=168):
    """Trailing mean and spread over the last w hours of the record, started from climate normals (m0, s0) that weigh k0 hours."""
    s = pd.Series(a)
    n = s.rolling(w, min_periods=1).count().values
    m = s.rolling(w, min_periods=1).mean().values
    v = s.rolling(w, min_periods=2).var(ddof=0).values
    m, v = np.nan_to_num(m), np.nan_to_num(v)
    if prior is None:
        out = n < 120
        m, v = m.copy(), v.copy()
        m[out] = np.nan
        v[out] = np.nan
        return m, np.sqrt(np.maximum(v, 1e-6))
    m0, s0 = prior
    M = (k0 * m0 + n * m) / (k0 + n)
    V = (k0 * (s0**2 + (m0 - M) ** 2) + n * (v + (m - M) ** 2)) / (k0 + n)
    return M, np.sqrt(np.maximum(V, 1e-6))


def compile_votes(g, lat, lon, normals=None):
    """g: hourly frame with T, Td, P, ws, wd, cc, ce on a UTC index.  Returns votes [n, 41], instrument values [n, 26] and helper series."""
    t = g.index
    hu = t.hour.values
    lh = (hu + lon / 15.0) % 24
    doy = t.dayofyear.values
    mon = t.month.values - 1
    T, Td, P, ws, wd, cc, ce = (g[c].values.astype(float) for c in ("T", "Td", "P", "ws", "wd", "cc", "ce"))
    dep = np.maximum(T - Td, 0)
    RH = 100 * np.exp(17.625 * Td / (243.04 + Td) - 17.625 * T / (243.04 + T))
    RH = np.minimum(RH, 100)
    pr = lambda c: None if normals is None else (normals[c][0][mon], normals[c][1][mon])
    Pm, Ps = base_stats(P, prior=pr("P"))
    Rm, Rs = base_stats(RH, prior=pr("RH"))
    Wm, Ws = base_stats(ws, prior=pr("ws"))
    Tm, Ts = base_stats(T, prior=pr("T"))
    Pz, RHz = (P - Pm) / Ps, (RH - Rm) / Rs
    d3, d6, d24 = P - lag(P, 3), P - lag(P, 6), P - lag(P, 24)
    dps = pd.Series(d3).rolling(720, min_periods=48).std().values
    if normals is not None:
        dps = np.where(np.isfinite(dps), dps, normals["d3"][1][mon])
    dps = np.maximum(dps, 0.3)
    T24, RH24 = T - lag(T, 24), RH - lag(RH, 24)
    u, v = -np.sin(np.radians(wd)) * ws, -np.cos(np.radians(wd)) * ws
    um, vm = trail(np.where(ws > 0, np.nan_to_num(u), 0), 3, "mean", 1), trail(
        np.where(ws > 0, np.nan_to_num(v), 0), 3, "mean", 1
    )
    D = np.degrees(np.arctan2(-um, -vm)) % 360
    spd = np.hypot(um, vm)
    mv = spd > 1.0
    turn = (D - lag(D, 6) + 180) % 360 - 180
    hi = np.nan_to_num(ce, nan=7600.0)
    night, dawn, dusk, pm = (
        (lh >= 21) | (lh < 5),
        (lh >= 5) & (lh < 9),
        (lh >= 17) & (lh < 21),
        (lh >= 12) & (lh < 18),
    )
    warm = np.cos(2 * np.pi * (doy - 200) / 365.25) * np.sign(lat if abs(lat) > 1e-6 else 1) > 0
    dep3 = trail(dep, 60, "min", 24)
    dkc = trail(np.where(dusk, cc, np.nan), 14, "mean", 1)
    T48 = trail(T, 48, "mean", 12)
    rh3 = RH - lag(RH, 3)
    br = trail(ws, 6, "min", 3)
    anh = T - trail(T, 24 * 10, "mean", 24)
    daymax = trail(np.where(pm, anh, np.nan), 24 * 20, "mean", 4)
    dsd = trail(np.where(pm, anh, np.nan), 24 * 20, "std", 4)
    dec = 23.44 * np.sin(2 * np.pi * (doy - 81) / 365.25)
    ha = 15 * (lh - 12)
    el = np.degrees(
        np.arcsin(
            np.clip(
                np.sin(np.radians(lat)) * np.sin(np.radians(dec))
                + np.cos(np.radians(lat)) * np.cos(np.radians(dec)) * np.cos(np.radians(ha)),
                -1,
                1,
            )
        )
    )
    az = (
        np.degrees(
            np.arctan2(
                -np.sin(np.radians(ha)) * np.cos(np.radians(dec)),
                np.cos(np.radians(lat)) * np.sin(np.radians(dec))
                - np.sin(np.radians(lat)) * np.cos(np.radians(dec)) * np.cos(np.radians(ha)),
            )
        )
        % 360
    )
    off = np.abs((D - az + 180) % 360 - 180)
    n = len(g)
    Z = np.zeros(n, bool)
    V = {}

    def put(k, wet, dry=None):
        a = np.zeros(n, np.int8)
        a[np.asarray(wet) > 0] = 1
        if dry is not None:
            a[np.asarray(dry) > 0] = -1
        V[k] = a

    with np.errstate(invalid="ignore"):
        put("glass_low", Pz < -0.8, Pz > 0.8)
        put("glass_falls", P - lag(P, 5) <= -3.39)
        put("rapid_rise", d3 > 1.5 * dps)
        put("south", (D > 135) & (D < 225) & mv)
        put("east", (D > 45) & (D < 135) & mv)
        put("west", Z, (D > 225) & (D < 292.5) & mv)
        put("northwest", Z, (D >= 292.5) & (D < 337.5) & mv)
        put("north", ((D >= 337.5) | (D < 45)) & mv)
        put("veer", (turn < -30) & mv, (turn > 30) & mv)
        put("back_fall", (turn < -20) & (d6 < 0) & (D > 90) & (D < 270) & mv)
        put("sun_course", Z, (el > 5) & (off < 45) & mv)
        put("still", Z, ws < 1.0)
        put("calm_storm", (ws < 1.0) & (br < 1.0))
        put("hushed_heat", (ws < 2) & (T24 > 3))
        put("whistling", ws > Wm + 1.5 * Ws)
        put("sun_burns", pm & (anh > daymax + 1.0 * dsd))
        put("winter_warm", ~warm & (T > Tm + 1.0 * Ts))
        put("heavy_dew", Z, dawn & (trail(dep, 6, "min", 2) < 1.0) & (ws < 3))
        put("no_dew", dep3 > 3.0)
        put("early_dew", Z, (lh >= 19) & (lh < 24) & (dep < 1.5) & (ws < 3))
        put("noon_damp", (lh >= 14) & (lh < 18) & (rh3 > 3))
        put("salt", RH >= 75, RH < 50)
        put("doors", RHz > 1.0, RHz < -1.0)
        put("ropes", RH24 > 12, RH24 < -12)
        put("walls", Td > T48)
        put("fog_rain", (dep < 0.8) & (ws < 4))
        put("fog_summer", Z, warm & dawn & (dep < 0.8) & (ws < 4))
        put("smoke", (Pz < 0) & (dep < 3) & (ws < 3), (Pz > 0.3) & (dep > 5) & (ws < 3))
        put("sound", (el > 5) & (ws < 2) & (RHz > 0.3))
        put("evening_red", Z, dusk & (cc <= 3))
        put("morning_gray", Z, dawn & (cc >= 7) & (dkc <= 3))
        put("crimson_dawn", dawn & (cc >= 3) & (cc <= 7) & (hi >= 1800))
        put("pale_sun", dusk & (cc >= 6) & (hi >= 1800))
        put("low_clouds", (cc >= 5) & (hi < 750))
        put("bright_dark", pm & (cc >= 7) & (hi < 1500), pm & (cc <= 4))
        put("cirrus_fall", (cc >= 2) & (hi >= HIGH) & (d6 < -0.5) & (cc > lag(cc, 6)))
        put("mackerel", (cc >= 2) & (cc <= 6) & (hi >= HIGH) & (hi < 7600))
        put("halo", night & (cc >= 5) & (hi >= HIGH))
        put("clear_moon", Z, night & (cc <= 1))
        put("many_stars", night & (cc <= 0) & (dep > 4))
        put("blue_patch", Z, (lag(cc, 6) >= 7) & (cc <= 6) & (D >= 270) & mv)
    G = {}
    up = lambda x, th, w: 1 / (1 + np.exp(-np.clip((np.nan_to_num(x, nan=th - 9 * w) - th) / w, -30, 30)))
    dn = lambda x, th, w: 1 / (1 + np.exp(np.clip((np.nan_to_num(x, nan=th + 9 * w) - th) / w, -30, 30)))
    arc = lambda c, h: np.where(
        np.isfinite(D), 1 / (1 + np.exp(np.clip((np.abs((D - c + 180) % 360 - 180) - h) / 12.0, -30, 30))), 0
    ) * up(
        spd, 1.0, 0.4
    )  # wind from bearing c +- h
    b = lambda m: m.astype(float)
    cv = np.nan_to_num(cc, nan=4.0)
    G["glass_low"] = dn(Pz, -0.8, 0.4) - up(Pz, 0.8, 0.4)
    G["glass_falls"] = dn(P - lag(P, 5), -3.39, 0.7)
    G["rapid_rise"] = up(d3 / dps, 1.5, 0.4)
    G["south"], G["east"], G["west"], G["northwest"], G["north"] = (
        arc(180, 45),
        arc(90, 45),
        -arc(258.75, 33.75),
        -arc(315, 22.5),
        arc(11.25, 33.75),
    )
    G["veer"] = up(spd, 1.0, 0.4) * (dn(turn, -30, 10) - up(turn, 30, 10))
    G["back_fall"] = dn(turn, -20, 10) * dn(d6, 0, 0.8) * arc(180, 90)
    G["sun_course"] = -up(el, 5, 3) * dn(off, 45, 12) * up(spd, 1.0, 0.4)
    G["still"] = -dn(ws, 1.0, 0.4)
    G["calm_storm"] = dn(ws, 1.0, 0.4) * dn(br, 1.0, 0.4)
    G["hushed_heat"] = dn(ws, 2, 0.5) * up(T24, 3, 0.8)
    G["whistling"] = up((ws - Wm) / Ws, 1.5, 0.4)
    G["sun_burns"] = b(pm) * up((anh - daymax) / np.maximum(dsd, 0.3), 1.0, 0.4)
    G["winter_warm"] = b(~warm) * up((T - Tm) / Ts, 1.0, 0.3)
    G["heavy_dew"] = -b(dawn) * dn(trail(dep, 6, "min", 2), 1.0, 0.4) * dn(ws, 3, 0.6)
    G["no_dew"] = up(dep3, 3.0, 0.8)
    G["early_dew"] = -b((lh >= 19) & (lh < 24)) * dn(dep, 1.5, 0.4) * dn(ws, 3, 0.6)
    G["noon_damp"] = b((lh >= 14) & (lh < 18)) * up(rh3, 3, 2.0)
    G["salt"] = up(RH, 75, 5) - dn(RH, 50, 5)
    G["doors"] = up(RHz, 1.0, 0.3) - dn(RHz, -1.0, 0.3)
    G["ropes"] = up(RH24, 12, 4) - dn(RH24, -12, 4)
    G["walls"] = up(Td - T48, 0, 0.8)
    G["fog_rain"] = dn(dep, 0.8, 0.3) * dn(ws, 4, 0.6)
    G["fog_summer"] = -b(warm & dawn) * dn(dep, 0.8, 0.3) * dn(ws, 4, 0.6)
    G["smoke"] = dn(Pz, 0, 0.3) * dn(dep, 3, 0.7) * dn(ws, 3, 0.6) - up(Pz, 0.3, 0.3) * up(dep, 5, 0.7) * dn(
        ws, 3, 0.6
    )
    G["sound"] = up(el, 5, 3) * dn(ws, 2, 0.5) * up(RHz, 0.3, 0.3)
    G["evening_red"] = -b(dusk) * dn(cv, 3.5, 0.7)
    G["morning_gray"] = -b(dawn) * up(cv, 6.5, 0.7) * dn(dkc, 3.5, 0.7)
    G["crimson_dawn"] = b(dawn) * up(cv, 2.5, 0.7) * dn(cv, 7.5, 0.7) * up(hi, 1800, 250)
    G["pale_sun"] = b(dusk) * up(cv, 5.5, 0.7) * up(hi, 1800, 250)
    G["low_clouds"] = up(cv, 4.5, 0.7) * dn(hi, 750, 150)
    G["bright_dark"] = b(pm) * (up(cv, 6.5, 0.7) * dn(hi, 1500, 250) - dn(cv, 4.5, 0.7))
    G["cirrus_fall"] = (
        up(cv, 1.5, 0.7) * up(hi, HIGH, 300) * dn(d6, -0.5, 0.4) * up(cc - lag(cc, 6), 0.5, 0.5)
    )
    G["mackerel"] = up(cv, 1.5, 0.7) * dn(cv, 6.5, 0.7) * up(hi, HIGH, 300) * dn(hi, 7500, 50)
    G["halo"] = b(night) * up(cv, 4.5, 0.7) * up(hi, HIGH, 300)
    G["clear_moon"] = -b(night) * dn(cv, 1.5, 0.5)
    G["many_stars"] = b(night) * dn(cv, 0.5, 0.3) * up(dep, 4, 0.8)
    G["blue_patch"] = -up(lag(cc, 6), 6.5, 0.5) * dn(cv, 6.5, 0.5) * arc(315, 45)
    Gs = np.nan_to_num(np.stack([G[k] for k in KEYS], 1)).astype(np.float32)
    L = np.stack([V[k] for k in KEYS], 1)
    c3, c24 = cc - lag(cc, 6), trail(cc, 24, "mean", 6)
    X = np.stack(
        [
            Pz,
            d3,
            d6,
            d24,
            RH,
            RHz,
            RH24,
            rh3,
            dep,
            T,
            T24,
            T - Tm,
            Td - lag(Td, 6),
            um,
            vm,
            ws,
            ws - Wm,
            turn,
            dep3,
            np.sin(2 * np.pi * lh / 24),
            np.cos(2 * np.pi * lh / 24),
            np.cos(2 * np.pi * (doy - 200) / 365.25) * (1 if lat >= 0 else -1),
            cc,
            np.minimum(hi, 7600.0),
            c3,
            c24,
        ],
        1,
    )
    return (
        L,
        X.astype(np.float32),
        dict(lh=lh, dep=dep, RH=RH, P=P, T=T, Td=Td, ws=ws, cc=cc, ce=np.minimum(hi, 7600.0), G=Gs),
    )


XNAMES = [
    "Pz",
    "dP3",
    "dP6",
    "dP24",
    "RH",
    "RHz",
    "dRH24",
    "dRH3",
    "dep",
    "T",
    "dT24",
    "Tanom",
    "dTd6",
    "u",
    "v",
    "ws",
    "wsanom",
    "turn",
    "dep60min",
    "sinh",
    "cosh",
    "season",
    "cc",
    "ceil",
    "dcc6",
    "cc24",
]
XSKY = np.array([0] * 22 + [1] * 4, bool)
