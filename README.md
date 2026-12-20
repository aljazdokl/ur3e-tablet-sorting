# Sortiranje tablet z robotom UR3e na podlagi strojnega vida

Programska oprema za magistrsko delo: zaznavanje položaja, dimenzij in orientacije tablet ter kapsul s pomočjo strojnega vida ter komunikacija z robotom Universal Robots UR3e.

## Ciljna strojna oprema
- **Kamera:** Daheng MER2-503-23GM-P (mono, 2448 × 2048, GigE PoE)
- **Objektiv:** Daheng HN-P-0828-6M-C2/3 (8 mm, F2.8)
- **Osvetlitev:** TMS HLSW-00-100-1-W-24V (bela obročasta osvetlitev)
- **Robot:** Universal Robots UR3e
- **Prijemalo:** Schmalz ROB-SET ECBPMi UR (vakuumske sesalke FSGA 4 / 6 / 8)

## Struktura projekta
- `src/vision/` — zajem slike (kamera / spletna kamera / testne slike), segmentacija, detekcija tablet in kapsul (položaj, dimenzije, orientacija)
- `src/calibration/` — kalibracija kamere (odprava distorzije) in homografija / koordinatna transformacija (piksli → mm robota)
- `src/robot/` — komunikacija z UR3e (simulator / realni robot) in načrtovanje cikla pobiranja
- `data/samples/` — vzorčne testne slike za razvoj brez fizične kamere
- `tests/` — avtomatski testi in skripte za merjenje natančnosti
