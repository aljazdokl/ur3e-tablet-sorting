# Sortiranje tablet z robotom UR3e na podlagi strojnega vida

Programska oprema za magistrsko delo: kalibracija kamere, zaznavanje položaja $(X, Y)$, dimenzij $(L, W)$ in orientacije ($\theta$) tablet ter kapsul na podlagi strojnega vida ter komunikacija z robotom Universal Robots UR3e.

## Kazalo vsebine
- [Ciljna strojna oprema](#ciljna-strojna-oprema) — vrstica 25
- [Struktura projekta](#struktura-projekta) — vrstica 33
- [Namestitev (prvi zagon)](#namestitev-prvi-zagon) — vrstica 52
- [Delovni potek z DroidCam Client (USB)](#delovni-potek-z-droidcam-client-usb) — vrstica 72
  - [0. Nastavitev parametrov kamere na telefonu (obvezno pred kalibracijo)](#0-nastavitev-parametrov-kamere-na-telefonu-obvezno-pred-kalibracijo) — vrstica 76
  - [1. Predogled slike in nastavitev ročnega fokusa](#1-predogled-slike-in-nastavitev-ročnega-fokusa) — vrstica 83
  - [2. Kalibracija objektiva (odprava popačenja leče)](#2-kalibracija-objektiva-odprava-popačenja-leče) — vrstica 93
  - [3. Kalibracija delovne ravnine (pretvorba pikslov v milimetre)](#3-kalibracija-delovne-ravnine-pretvorba-pikslov-v-milimetre) — vrstica 99
  - [4. Detekcija tablet in kapsul v živo](#4-detekcija-tablet-in-kapsul-v-živo) — vrstica 105
  - [5. Testiranje brez kamere (slika ali sintetični test)](#5-testiranje-brez-kamere-slika-ali-sintetični-test) — vrstica 111
- [Vsi CLI parametri (stikala)](#vsi-cli-parametri-stikala) — vrstica 124
  - [`src/calibration/calibrate_camera.py`](#srccalibrationcalibrate_camerapy) — vrstica 126
  - [`src/vision/detect_pills.py`](#srcvisiondetect_pillspy) — vrstica 138
- [Tipkovnične bližnjice v odprtem oknu](#tipkovnične-bližnjice-v-odprtem-oknu) — vrstica 154
  - [Skupne bližnjice (`calibrate_camera.py` in `detect_pills.py`)](#skupne-bližnjice-calibrate_camerapy-in-detect_pillspy) — vrstica 156
  - [Samo v `calibrate_camera.py`](#samo-v-calibrate_camerapy) — vrstica 165
  - [Samo v `detect_pills.py`](#samo-v-detect_pillspy) — vrstica 173
- [Pogoste težave (DroidCam)](#pogoste-težave-droidcam) — vrstica 186

## Ciljna strojna oprema
- **Kamera:** Daheng MER2-503-23GM-P (mono, 2448 × 2048, GigE PoE)
- **Objektiv:** Daheng HN-P-0828-6M-C2/3 (8 mm, F2.8)
- **Osvetlitev:** TMS HLSW-00-100-1-W-24V (bela obročasta osvetlitev)
- **Robot:** Universal Robots UR3e
- **Prijemalo:** Schmalz ROB-SET ECBPMi UR (vakuumske sesalke FSGA 4 / 6 / 8)
- **Prototipni zajem (razvoj brez industrijske kamere):** telefon prek **DroidCam Client** (`DroidCam Video`, USB) + šahovnica 9×6 (20 mm) + črni A4 papir

## Struktura projekta
```text
code/
├── src/
│   ├── vision/
│   │   ├── camera.py            # Nizkolatenčni zajem (DroidCam Video / HTTP / indeks) + flash + undistort
│   │   └── detect_pills.py      # 5-stopenjska detekcija tablet in kapsul
│   ├── calibration/
│   │   └── calibrate_camera.py  # Predogled fokusa, kalibracija objektiva in kalibracija ravnine (px -> mm)
│   └── robot/                   # Komunikacija z UR3e (v pripravi)
├── data/
│   ├── calibration/             # Shranjene kalibracije (.npz in .json)
│   └── samples/                 # Shranjeni testni posnetki in sintetični test
├── tests/                       # Avtomatski testi
└── requirements.txt
```

---

## Namestitev (prvi zagon)

V PowerShellu se premakni v mapo `code`:
```powershell
cd "c:\Users\Lucy\Moj disk\___PhoneCloud___\h-Magistrska\code"
```

Če virtualno okolje `.venv` še ne obstaja:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Opcijsko: aktivacija okolja v trenutni lupini, da ni treba pisati `.\.venv\Scripts\python.exe`:)*
```powershell
.\.venv\Scripts\Activate.ps1
```

---

## Delovni potek z DroidCam Client (USB)

Pred zagonom odpri **DroidCam Client** na PC in poveži telefon prek USB. Privzeti vir v vseh skriptah je `--source "DroidCam Video"`.

### 0. Nastavitev parametrov kamere na telefonu (obvezno pred kalibracijo)
Ker DroidCam blokira spreminjanje fokusa/ekspozicije iz Pythona (`HTTP 550 Restricted`), nastavi te parametre **neposredno na telefonu v aplikaciji DroidCam** (pri pritrjenem telefonu nad črnim A4 papirjem):
- **Izbira leče:** izberi **glavno zadnjo kamero** (`0 - Back`, ne ultraširokokotne) — pred povezavo v DroidCam Clientu, da se izogneš velikemu popačenju robov.
- **Fokus → Manual (zaklenjen):** nastavi ročni fokus na ravnino papirja (pomagaj si z *Focus score* v koraku 1) in ga **ne spreminjaj več** med kalibracijo objektiva, ravnine in meritvami tablet (avtofokus spremeni goriščno razdaljo in pokvari kalibracijo v mm).
- **Exposure → Manual / Exposure Lock:** nastavi fiksno ekspozicijo tako, da je črni papir temen, bele tablete pa jasne in ne preosvetljene (*blooming* navidezno poveča premer tablet).
- **White Balance → Manual / Lock:** zakleni ravnovesje beline (npr. ~5500 K za flash), da svetlost sivinske slike ne niha med meritvami.

### 1. Predogled slike in nastavitev ročnega fokusa
Odpre sliko v živo z merilnikom ostrine (*Focus score* — višja vrednost = ostrejša slika):
```powershell
.\.venv\Scripts\python.exe src\calibration\calibrate_camera.py --mode preview
```
Z vključenim flashom na telefonu:
```powershell
.\.venv\Scripts\python.exe src\calibration\calibrate_camera.py --mode preview --flash
```

### 2. Kalibracija objektiva (odprava popačenja leče)
Uporabi šahovnico **9×6 notranjih kotov, kvadratki 20 mm**. Pritisni `SPACE` pri 12–15 različnih kotih/položajih šahovnice, nato pritisni `c` za izračun in shranjevanje v `data/calibration/camera_calibration.npz` (+ `.json`):
```powershell
.\.venv\Scripts\python.exe src\calibration\calibrate_camera.py --mode lens --flash
```

### 3. Kalibracija delovne ravnine (pretvorba pikslov v milimetre)
Pritrdi telefon nad črni A4 papir (enaka višina in fokus kot pri meritvah), položi šahovnico **plosko na papir** in pritisni `SPACE` za shranjevanje homografije v `data/calibration/plane_calibration.npz` (+ `.json`):
```powershell
.\.venv\Scripts\python.exe src\calibration\calibrate_camera.py --mode plane --flash
```

### 4. Detekcija tablet in kapsul v živo
Zazna položaj $(X, Y)$ v **mm**, dimenzije $(L \times W)$ v **mm**, tip (tableta / kapsula) in orientacijo kapsul ($\theta$):
```powershell
.\.venv\Scripts\python.exe src\vision\detect_pills.py --flash
```

### 5. Testiranje brez kamere (slika ali sintetični test)
Zagon na shranjeni sliki:
```powershell
.\.venv\Scripts\python.exe src\vision\detect_pills.py --image data\samples\capture.png
```
Sintetični test (generira testno sceno s tabletami in kapsulami ter preveri natančnost algoritma):
```powershell
.\.venv\Scripts\python.exe src\vision\detect_pills.py --synthetic
.\.venv\Scripts\python.exe src\vision\detect_pills.py --synthetic --no-gui
```

---

## Vsi CLI parametri (stikala)

### `src/calibration/calibrate_camera.py`
| Parameter | Privzeto | Opis |
|---|---|---|
| `--mode {preview,lens,plane}` | `preview` | Način delovanja (`preview`, `lens`, `plane`) |
| `--source SOURCE` | `"DroidCam Video"` | Vir kamere: ime DirectShow naprave, `usb-http`, URL (`http://<ip>:4747/video`) ali indeks (`0`, `1`, …) |
| `--cols INT` | `9` | Število notranjih kotov šahovnice vodoravno |
| `--rows INT` | `6` | Število notranjih kotov šahovnice navpično |
| `--square-mm FLOAT` | `20.0` | Velikost enega kvadratka šahovnice v mm |
| `--rotate {0,90,180,270}` | `0` | Začetna rotacija slike v smeri urinega kazalca |
| `--flash` | izklopljeno | Ob zagonu vklopi LED lučko na telefonu (ob izhodu jo samodejno izklopi) |
| `--droidcam-url URL` | `http://127.0.0.1:4747` | Naslov DroidCam kontrolnega API-ja za upravljanje lučke |

### `src/vision/detect_pills.py`
| Parameter | Privzeto | Opis |
|---|---|---|
| `--source SOURCE` | `"DroidCam Video"` | Vir kamere: `"DroidCam Video"`, `usb-http`, URL ali indeks (`0`, `1`, …) |
| `--image PATH` | `None` | Zažene detekcijo na statični sliki namesto na kameri |
| `--synthetic` | izklopljeno | Zažene sintetični samotest brez kamere |
| `--no-gui` | izklopljeno | Brez prikaza okna (uporabno za skriptne/avtomatske teste) |
| `--min-area FLOAT` | `200.0` | Minimalna površina objekta v pikslih (filtriranje drobnega šuma) |
| `--thresh INT` | `28` | Kontrastni prag za `bgsub` (odštevanje ozadja) |
| `--roi FLOAT` | `0.68` | Velikost sredinskega ROI okvira kot delež slike (`0.25–0.95`) |
| `--rotate {0,90,180,270}` | `0` | Začetna rotacija slike v smeri urinega kazalca |
| `--flash` | izklopljeno | Ob zagonu vklopi LED lučko na telefonu (ob izhodu jo samodejno izklopi) |
| `--droidcam-url URL` | `http://127.0.0.1:4747` | Naslov DroidCam kontrolnega API-ja za upravljanje lučke |

---

## Tipkovnične bližnjice v odprtem oknu

### Skupne bližnjice (`calibrate_camera.py` in `detect_pills.py`)
| Tipka | Funkcija |
|---|---|
| `f` | Vklop / izklop LED lučke (flash) na telefonu |
| `u` | Preklop med surovo (popačeno) in kalibrirano (*undistorted*) sliko (ko obstaja `camera_calibration.npz`) |
| `+` / `-` | Poveča / pomanjša sredinski ROI okvir (na črnem A4 papirju) |
| `r` | Rotacija slike za 90° v smeri urinega kazalca |
| `q` ali `ESC` | Izhod iz programa |

### Samo v `calibrate_camera.py`
| Tipka | Funkcija |
|---|---|
| `SPACE` | Zajem trenutnega pogleda šahovnice (`lens` / `plane`) |
| `c` | Izračun in shranjevanje kalibracije objektiva (`lens`, min. 6 zajemov) |
| `z` | Ponastavi najvišjo vrednost fokusa (*Focus Peak*) v `preview` načinu |
| `h` | Vklop / izklop rdeče oznake preosvetljenih pikslov (*clipping*) v `preview` načinu |

### Samo v `detect_pills.py`
| Tipka | Funkcija |
|---|---|
| `t` | Preklop metode segmentacije: **bgsub** → **adaptive** → **otsu** |
| `,` / `.` | Zmanjša / poveča kontrastni prag za `bgsub` |
| `o` | Vklop / izklop ROI okvira (samo črni papir ↔ cela slika) |
| `w` | Vklop / izklop **Watershed** ločevanja dotikajočih se tablet |
| `m` | Prikaz / skrivanje spodnje slike koraka obdelave (pod glavno sliko) |
| `1`–`5` | Izbira koraka obdelave v spodnjem pogledu (`1` predobdelava/blur, `2` ocena ozadja, `3` kontrastni signal, `4` binarna maska, `5` razdaljna transformacija za Watershed) |
| `s` | Shrani trenutni posnetek (surovo + prikazano sliko) v `data/samples/` |

---

## Pogoste težave (DroidCam)
- **Zelen zaslon v `DroidCam Video`:** V DroidCam Client klikni **File → Exit** in ga ponovno zaženi (ali ponovno zaženi računalnik po sveži namestitvi gonilnika). V Windows nastavitvah (*Settings → Bluetooth & devices → Cameras → DroidCam Video → Advanced camera settings*) omogoči *»Allow multiple apps to use the camera at the same time«*.
- **Pomoč za katerokoli skripto:** Dodaj `--help` (npr. `.\.venv\Scripts\python.exe src\vision\detect_pills.py --help`).
