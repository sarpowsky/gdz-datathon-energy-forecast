# -*- coding: utf-8 -*-
"""Shared machinery for the notebook generators.

The Kaggle notebook must run with **nothing attached but the competition** --
no Utility Script, no extra Dataset, no Internet toggle. So it carries its own
runtime inside itself: a deterministic zip of the `src/` modules it imports,
base64'd into the first cell and unpacked to /kaggle/working at run time.

The repository (jury) notebook is the human-readable copy: with `embed=False`
it imports the repository's real `src/` directly instead of carrying a ~70 KB
base64 cell that nobody can read on GitHub.

`src/` stays the single source of truth. Regenerate after editing it or the
notebook ships stale code -- there is no import that would notice.
"""
import base64
import hashlib
import io
import pathlib
import re
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
EXTERNAL = ROOT / "data" / "external"   # the weather panel the repo ships

COMPETITION_SUBDIR = "input/competitions/grid-up-datathon"
WEATHER_FILES = ("weather_daily.parquet", "weather_clim.parquet",
                 "weather_agri.parquet", "weather_agri_clim.parquet")

MODULES = {p.stem for p in SRC.glob("*.py")}
_IMPORT = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_][A-Za-z_0-9]*)", re.M)


# ------------------------------------------------------------------- cells
def md(s):
    return {"cell_type": "markdown", "metadata": {},
            "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}


# ------------------------------------------------------------------ bundle
def closure(names):
    """Every src module `names` needs, transitively, in import-safe order.

    Computed rather than listed by hand: a new `import` inside src/ would
    otherwise produce a notebook that only fails once it is on Kaggle.
    """
    seen, order = set(), []

    def visit(n):
        if n in seen:
            return
        seen.add(n)
        for dep in _IMPORT.findall((SRC / f"{n}.py").read_text(encoding="utf-8")):
            if dep in MODULES and dep != n:
                visit(dep)
        order.append(n)

    for n in sorted(names):
        visit(n)
    return order


def _members(names, weather=True):
    mods = closure(names)
    files = [(SRC / f"{m}.py", f"gdz_src/{m}.py") for m in mods]
    if weather:
        files += [(EXTERNAL / n, f"data/interim/{n}") for n in WEATHER_FILES]
    return mods, files


def _archive(files):
    """Byte-identical across runs, so regenerating a notebook with no source
    change produces no diff."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path, name in files:
            if not path.is_file():
                raise FileNotFoundError(f"runtime bundle input missing: {path}")
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, path.read_bytes())
    return buf.getvalue()


def _literal(value, width=4096):
    """Implicit-concatenation literal: keeps the cell scrollable instead of one
    megabyte-long line that freezes an editor."""
    chunks = [value[i:i + width] for i in range(0, len(value), width)]
    return "(\n" + "\n".join(f"    {c!r}" for c in chunks) + "\n)"


_INSTALL = '''
import base64, hashlib, importlib, io, os, sys, pathlib, zipfile

# GDZ_KAGGLE_ROOT: yalnızca test içindir; Kaggle'da varsayılan "/kaggle" geçerli.
KAGGLE_ROOT = pathlib.Path(os.environ.get("GDZ_KAGGLE_ROOT", "/kaggle"))
ON_KAGGLE = (KAGGLE_ROOT / "input").is_dir()
COMPETITION_DIR = KAGGLE_ROOT / __COMPETITION_SUBDIR__

if ON_KAGGLE:
    required = ("train.csv", "test.csv", "sample_submission.csv")
    missing = [n for n in required if not (COMPETITION_DIR / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Yarışma dosyaları {COMPETITION_DIR} içinde bulunamadı: {missing}\\n"
            "Add Input -> Competitions -> grid-up-datathon"
        )

    # Kaggle girdisi yalnızca yarışma verisini taşır. Bu defterin Python
    # modülleri ve çevrimdışı hava durumu önbelleği deftere gömülüdür; salt
    # okunur /kaggle/input yerine yazılabilir /kaggle/working'e açılır.
    _bundle = base64.b64decode(__BUNDLE_B64__)
    if hashlib.sha256(_bundle).hexdigest() != "__BUNDLE_SHA__":
        raise RuntimeError("Gömülü çalışma paketi bozuk")

    _root = KAGGLE_ROOT / "working"
    with zipfile.ZipFile(io.BytesIO(_bundle)) as _zip:
        if tuple(_zip.namelist()) != __MEMBERS__:
            raise RuntimeError("Gömülü çalışma paketi beklenmeyen dosyalar içeriyor")
        for _m in _zip.infolist():
            _rel = pathlib.PurePosixPath(_m.filename)
            if _rel.is_absolute() or ".." in _rel.parts:
                raise RuntimeError(f"Geçersiz paket yolu: {_m.filename}")
            _dst = _root.joinpath(*_rel.parts)
            _dst.parent.mkdir(parents=True, exist_ok=True)
            _dst.write_bytes(_zip.read(_m))
    SRC = _root / "gdz_src"
    print(f"paket açıldı -> {SRC}  ({len(_bundle):,} bayt)")
else:
    # Depo içinden çalışıyoruz: gömülü kopyayı değil gerçek src/ dizinini kullan,
    # yoksa defteri yerelde denemek bayat kod test eder.
    SRC = next(
        (b / "src" for b in (pathlib.Path.cwd(), *pathlib.Path.cwd().parents)
         if (b / "src" / "config.py").is_file()),
        None,
    )
    if SRC is None:
        raise FileNotFoundError("Yerel src/config.py bulunamadı")

# Aynı çekirdekte ikinci kez koşulduğunda önceki yüklemeyi bırak.
for _mod in __MODULES__:
    sys.modules.pop(_mod, None)
sys.path.insert(0, str(SRC.resolve()))
importlib.invalidate_caches()
print("src ->", SRC.resolve())
'''

_VERIFY = '''
# Doğru kodun ve doğru veri dizininin yüklendiğini iddia et: sessizce yanlış
# src/ ya da yanlış yarışma dizini kullanmak, teşhisi en zor hata sınıfı.
if pathlib.Path(C.__file__).resolve().parent != SRC.resolve():
    raise ImportError(f"Yanlış config.py yüklendi: {C.__file__}")
if ON_KAGGLE and C.RAW.resolve() != COMPETITION_DIR.resolve():
    raise RuntimeError(f"Yanlış yarışma dizini: {C.RAW}")
'''

_INSTALL_REPO = '''
import importlib, os, pathlib, sys

# Depo (jüri) kopyası: gömülü kopya yerine depodaki gerçek src/ dizinini kullanır.
# Kaggle'da kendi kendine yeterli defter ayrıdır: notebooks/kaggle/01-submission.ipynb
KAGGLE_ROOT = pathlib.Path(os.environ.get("GDZ_KAGGLE_ROOT", "/kaggle"))
ON_KAGGLE = (KAGGLE_ROOT / "input").is_dir()
COMPETITION_DIR = KAGGLE_ROOT / __COMPETITION_SUBDIR__

_cwd = pathlib.Path.cwd().resolve()
_repo = next((b for b in (_cwd, *_cwd.parents)
              if (b / "src" / "config.py").is_file()), None)
if _repo is None:
    raise FileNotFoundError(
        "src/config.py bulunamadı -- bu defteri depo içinden çalıştırın. "
        "Kaggle için notebooks/kaggle/01-submission.ipynb kullanın."
    )
SRC = _repo / "src"

# Aynı çekirdekte ikinci kez koşulduğunda önceki yüklemeyi bırak.
for _mod in __MODULES__:
    sys.modules.pop(_mod, None)
sys.path.insert(0, str(SRC.resolve()))
importlib.invalidate_caches()
print("src ->", SRC.relative_to(_repo))
'''


def install_source(names, weather=True, embed=True):
    """Source of the self-install cell, plus the module list it embeds.

    embed=False emits the short repository cell that imports the live src/
    (used by the jury notebook); embed=True emits the self-contained Kaggle
    bundle cell and returns its compressed byte size.
    """
    mods = closure(names)
    if not embed:
        src = (_INSTALL_REPO
               .replace("__COMPETITION_SUBDIR__", repr(COMPETITION_SUBDIR))
               .replace("__MODULES__", repr(tuple(mods))))
        return src, mods, 0
    _, files = _members(names, weather=weather)
    blob = _archive(files)
    src = (_INSTALL
           .replace("__COMPETITION_SUBDIR__", repr(COMPETITION_SUBDIR))
           .replace("__BUNDLE_B64__", _literal(base64.b64encode(blob).decode("ascii")))
           .replace("__BUNDLE_SHA__", hashlib.sha256(blob).hexdigest())
           .replace("__MEMBERS__", repr(tuple(n for _, n in files)))
           .replace("__MODULES__", repr(tuple(mods))))
    return src, mods, len(blob)


VERIFY = _VERIFY
