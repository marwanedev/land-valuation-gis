# Data collection guide (manual — no bots, no scraping)

The assignment rules:
* Collect **at least 300 "Satılık Arsa" listings** in the study area within a short period (e.g. 2 months) and
  write the real start/end dates in `config.yaml → collection`.
* Collect **manually** from publicly visible listings. **Automated scraping tools or bots are not allowed.** Follow
  the terms of use of every website.
* **Do not record seller names or phone numbers.**
* **Keep the URL of every listing** as its reference.

## 1. Before you start
1. Check that the İlçe has enough listings. On the listing site, filter *Emlak → Arsa → Satılık → İl → İlçe* and
   look at the result count. You need clearly more than 300, because some will be duplicates, lack a map
   location or be outliers. If there are fewer, choose a larger İlçe and update `config.yaml → study_area`.
2. Split the work between the group members (e.g. by mahalle or by result page). Each member saves their own
   file, and you merge them at the end. Record who collected which rows; this matches your commit history.

## 2. Fields per listing (`templates/listings_template.csv`)

| Column | Where you find it | Example |
|---|---|---|
| `ilan_no` | İlan No | 1234567890 |
| `ilan_tarihi` | İlan Tarihi | 2026-10-15 or 15 Ekim 2026 |
| `url` | browser address bar | https://… |
| `latitude`, `longitude` | parcel location (see 3) | 40.765432, 30.358765 |
| `mahalle` | location breadcrumb | Kemalpaşa Mah. |
| `imar_durumu` | İmar Durumu | Konut / Ticari / Tarla / … |
| `area_m2` | m² | 500 |
| `fiyat_tl` | Fiyat | 2.500.000 |
| `emsal` | Kaks (Emsal) | 1,20 or Belirtilmemiş |
| `gabari` | Gabari | 9.50 or Belirtilmemiş |
| `tapu_durumu` | Tapu Durumu | Müstakil Parsel / Hisseli Tapu |
| `kimden` | Kimden | Sahibinden / Emlak Ofisinden |
| `collected_on` | the day you recorded it | 2026-10-16 |

Turkish number and date formats are fine (`1.250.000`, `1,5`, `15 Ekim 2026`). The pipeline parses them.
**Never** add columns with a seller name or phone number. The validator removes such columns.

## 3. Parcel coordinates (centroid)
* Open the **map tab of the listing**, zoom to the pin or parcel and take the coordinate of the parcel centre.
  If the site does not show coordinates, find the same spot by hand in a map viewer (for example right-click →
  "What's here?" / copy coordinates). This is manual lookup, not an API call.
* If the ad gives Ada/Parsel, you can check the parcel on the TKGM Parsel Sorgu website and click its centre.
* Use decimal degrees with 6 decimals in WGS84 (`40.765432`, `30.358765`). Latitude ≈ 36–42, longitude ≈ 26–45 in Türkiye.
* Skip listings whose location is only the mahalle centre (pin in the middle of the neighbourhood) unless you can
  identify the parcel. Write `notes = approximate` when you are unsure.

## 4. Save
Save everything as **UTF-8 CSV** in `data/private/listings_raw.csv`. This folder is git-ignored and never published.
Excel files saved with `;` separators also work. Then run:

```bash
python -m src.pipeline dataset    # validation report → data/private/validation_errors.csv
```

Fix the rows listed in `validation_errors.csv` (swapped coordinates, points outside the study area, missing
URLs …) and run it again.

## 5. What gets published
`regression_dataset.csv` / `value_points.*` contain only `point_id`, coordinates, price, m², unit price, imar,
emsal, gabari, tapu, date and the derived features. `data/private/id_map_private_appendix.csv` (point_id ↔ İlan No ↔
URL) goes **only** into the private appendix of the report.
