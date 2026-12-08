# Analiza danych o wypadkach drogowych w USA z wykorzystaniem Google BigQuery – potok ELT, profilowanie oraz optymalizacja wydajności

Kompletny, bezserwerowy potok analityczny (ELT) dla zbioru **US Accidents (2016–2023)** zrealizowany w środowisku **Google BigQuery Sandbox** oraz **Google Colab**. Projekt obejmuje strumieniowy import danych, profilowanie jakościowe, transformację bez użycia instrukcji DML, budowę zoptymalizowanej warstwy analitycznej (partycjonowanie, klastrowanie, materializacja agregatów, widoki) oraz przygotowanie środowiska pod testy wydajności i skalowalności zapytań.

---

## 1. Cel i zakres projektu

* **Budowa potoku analitycznego:** Przetworzenie ok. 7,73 mln rekordów (46 kolumn, 2,85 GB CSV) opisujących wypadki drogowe w 49 stanach USA wraz z warunkami pogodowymi oraz infrastrukturą drogową (POI).
* **Eksploracja danych i modelowanie:** Analiza czasowa (godziny szczytu, dni tygodnia, sezonowość), przestrzenna (hotspoty), pogodowa (wpływ warunków atmosferycznych i widoczności na ciężkość wypadków `Severity`) oraz predykcja ciężkich wypadków z użyciem **BigQuery ML**.
* **Eksperymentalna ocena wydajności i skalowalności BigQuery:** Pomiar wpływu partycjonowania, klastrowania, materializacji agregatów oraz rozmiaru zbioru danych na czas wykonania zapytań, wolumen skanowanych bajtów (`total_bytes_processed`) i zużycie zasobów obliczeniowych (`total_slot_ms`).

---

## 2. Architektura i wyzwania inżynieryjne (BigQuery Sandbox)

Projekt został zaprojektowany tak, aby w pełni wykorzystać możliwości darmowego **Google BigQuery Sandbox** przy jednoczesnym obejściu jego ograniczeń:

| Ograniczenie Sandboxa / Problem | Zastosowane rozwiązanie inżynieryjne |
| :--- | :--- |
| **Brak Google Cloud Storage** oraz limit **100 MB** przy ładowaniu CSV przez konsolę | Pobranie zbioru przez `kagglehub` w Google Colab, strumieniowa konwersja do **16 plików Parquet (Snappy)** (redukcja rozmiaru z **2,85 GB CSV** do **741,5 MB Parquet**) oraz bezpośredni załadunek przez API klienta Python `google-cloud-bigquery`. |
| **Brak obsługi instrukcji DML** (`DELETE`, `UPDATE`, `MERGE`) | Atomowe czyszczenie, walidacja, inżynieria cech i dwustopniowa deduplikacja realizowane pojedynczym poleceniem `CREATE OR REPLACE TABLE ... AS SELECT` (CTAS). |
| **Limit 10 GB** darmowej przestrzeni dyskowej | Dynamiczne zarządzanie cyklem życia tabel: usunięcie warstwy `raw` po walidacji oraz sekwencyjne tworzenie i usuwanie (`DROP TABLE`) pośrednich wariantów testowych w pętli benchmarku. |
| **Wygasanie tabel po 60 dniach** | Pełna odtwarzalność potoku w jednym idempotentnym notatniku Google Colab (odtworzenie hurtowni jednym uruchomieniem). |
| **Niejednolity format czasu i 4 strefy czasowe USA** | Usunięcie nanosekund (`.000000000`) wyrażeniem regularnym, zachowanie czasu lokalnego (`start_time_local`) do analizy godzin szczytu oraz konwersja do ujednoliconego `TIMESTAMP` w UTC (`start_time_utc`) w oparciu o strefy IANA. |

### Przepływ danych (Architektura warstwowa)

```text
[Kaggle API: US_Accidents_March23.csv (2.85 GB)]
       │
       ▼  Google Colab (Python + Pandas + PyArrow)
[16x Parquet Snappy (741.5 MB)]
       │
       ▼  BigQuery Load API
[Warstwa RAW: us_accidents.raw_accidents (7,728,394 wierszy | 2,682.6 MB)]
       │
       ├──► [Profilowanie SQL: prof_missing_values, prof_sources, prof_numeric_outliers]
       │
       ▼  Transformacja CTAS (walidacja, SI, kategoryzacja pogody, deduplikacja)
[Warstwa CLEAN: us_accidents.clean_accidents (7,168,195 wierszy | 2,479.4 MB)]
       │
       ▼  Optymalizacja fizyczna & materializacja
[Warstwa ANALITYCZNA]
  ├── accidents_part_clust      (PARTITION BY MONTH, CLUSTER BY state, weather_category, is_severe, hour)
  ├── agg_daily_state_weather   (tabela zagregowana pod analizy czasowo-pogodowe i Looker Studio)
  ├── agg_spatial_hotspots      (siatka geograficzna 0.01° pod analizę przestrzenną)
  └── Widoki (VIEW): v_temporal_patterns, v_weather_severity, v_infrastructure_impact
```

---

## 3. Wyniki dotychczasowych etapów (Etapy 1–4)

### 3.1. Import i kompresja (Etap 1)
* **Czas pobrania z Kaggle (cache Colab):** `2,6 s` (`2,85 GB` pliku CSV).
* **Konwersja strumieniowa CSV -> Parquet (16 paczek po 500 tys. wierszy):** `168,7 s`, redukcja rozmiaru na dysku o **74%** (do `741,5 MB`).
* **Ładowanie do BigQuery (`raw_accidents`):** `260,6 s` (`7 728 394` wierszy, `2 682,6 MB` w magazynie BigQuery).

### 3.2. Profilowanie jakości danych (Etap 2)
* **Braki danych:** Najwyższy odsetek braków dotyczy współrzędnych końca zdarzenia `End_Lat` / `End_Lng` (**44,03%** — wynikają z braku tych pól w źródłach `Source2` i `Source3`), opadów `Precipitation_in` (**28,51%**) oraz temperatury odczuwalnej `Wind_Chill_F` (**25,87%**).
* **Obciążenie źródeł (`Source`):**
  * `Source1`: **55,97%** (`4 325 632` rekordów, pełny zakres `2016-01-14` – `2023-03-31`, średnie `Severity` = `2.119`),
  * `Source2`: **42,77%** (`3 305 373` rekordów, zakres `2016-02-08` – `2022-09-08`, średnie `Severity` = `2.333`),
  * `Source3`: **1,26%** (`97 389` rekordów, zakres `2016-02-11` – `2022-09-08`, średnie `Severity` = `2.277`).
* **Wartości odstające czujników:** Wykryto fizycznie niemożliwe odczyty stacji pogodowych (np. `Temperature_F` od `-89°F` do `207°F`, `Wind_Speed_mph` do `1087 mph`, `Pressure_in` = `0.0`), które podczas transformacji zostały zastąpione wartością `NULL` bez odrzucania całego rekordu wypadku.
* **Pogoda:** Zidentyfikowano **144** unikalne opisy w kolumnie `Weather_Condition`, które zgrupowano do **8** czytelnych kategorii analitycznych (`Clear`, `Cloudy`, `Rain`, `Fog_Mist`, `Snow_Ice`, `Thunderstorm`, `Wind_Dust_Smoke`, `Other` + `Unknown`).

### 3.3. Czyszczenie i KPI `Data Quality Score` (Etap 3)
* **Liczba rekordów surowych (`raw_accidents`):** `7 728 394`
* **Liczba rekordów po czyszczeniu i deduplikacji (`clean_accidents`):** `7 168 195`
* **Odrzucone / zdeduplikowane rekordy:** `560 199` (**7,25%**)
* **Data Quality Score:** **92,75%**
* **Główne operacje transformacji:** Przeliczenie jednostek imperialnych na układ SI (`km`, `°C`, `hPa`, `km/h`, `mm`), dwustopniowa deduplikacja (`ROW_NUMBER()` po `ID` oraz po oknie czasowo-przestrzennym 1 minuty i ~11 m z wyborem najbardziej kompletnego rekordu), wyznaczenie godzin szczytu (`is_rush_hour`), agregatów infrastruktury (`poi_count`) oraz zmiennej celu `is_severe` (`Severity >= 3`).

### 3.4. Warstwa analityczna i wnioski z partycjonowania (Etap 4)
* Podczas budowy wariantów testowych zaobserwowano istotną różnicę narzutu zapisu w BigQuery: zapis **2 922 partycji dziennych** (`accidents_part_day`) zajął `34,89 s` i zużył **10 832,18 slot-sekund**, podczas gdy zapis **96 partycji miesięcznych** (`accidents_part_month`) wykonał się w `6,60 s` przy zużyciu **225,93 slot-sekund** (ponad 47-krotna redukcja kosztu obliczeniowego zapisu).
* Jako docelową strukturę produkcyjną przyjęto tabelę `accidents_part_clust` (partycjonowanie miesięczne po `accident_date` + klastrowanie po `state, weather_category, is_severe, hour`) wspieraną przez dwie tabele zagregowane (`agg_daily_state_weather`, `agg_spatial_hotspots`) oraz trzy widoki analityczne.



---

## 4. Jak uruchomić projekt

### Wymagania wstępne
1. Konto Google z aktywnym projektem w **Google Cloud / BigQuery Sandbox** ([console.cloud.google.com/bigquery](https://console.cloud.google.com/bigquery) — bez wymaganej karty płatniczej).
2. Konto w serwisie **Kaggle** oraz wygenerowany token API (*Settings -> API -> Create New Token*).

### Instrukcja uruchomienia w Google Colab
1. Otwórz notatnik `us_accidents_bigquery_pipeline.ipynb` w **Google Colab**.
2. W pierwszej komórce uzupełnij dwie zmienne konfiguracyjne:
   ```python
   PROJECT_ID = "twoj-identyfikator-projektu-gcp"
   KAGGLE_TOKEN = "twoj-token-api-kaggle"
   ```
3. Uruchom kolejno komórki notatnika.
4. Podczas wykonywania pierwszej komórki zatwierdź okno autoryzacji OAuth Google Cloud. Cały proces importu, profilowania, czyszczenia i budowy warstwy analitycznej wykona się automatycznie w ok. 5–6 minut.

---

## 6. Dalsze etapy prac (Roadmap)

* [x] **Etap 1:** Strumieniowy import danych z Kaggle do BigQuery (`raw_accidents`) przez Parquet.
* [x] **Etap 2:** Profilowanie braków danych, rozkładów, źródeł i wartości odstających.
* [x] **Etap 3:** Czyszczenie danych, standaryzacja stref czasowych i jednostek SI, deduplikacja (`clean_accidents`).
* [x] **Etap 4:** Budowa warstwy analitycznej (partycjonowanie, klastrowanie, agregaty i widoki).
* [ ] **Etap 5:** Eksploracja danych (analiza czasowa, przestrzenna, pogodowa) oraz predykcja ciężkich wypadków z **BigQuery ML** (metryki: ROC AUC, Precision, Recall).
* [ ] **Etap 6:** Automatyczny benchmark wydajności i skalowalności (zapytania `Q1`–`Q5`, mediana z 5 uruchomień bez cache, próbki 10%–200%).
* [ ] **Etap 7:** Wizualizacja wyników w interaktywnym dashboardzie **Looker Studio**.
```
