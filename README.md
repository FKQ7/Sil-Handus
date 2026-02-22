# SIL — Smart Industrial Logic for Carbon Capture

A Django web application that optimizes Carbon Capture and Storage (CCS) scheduling for a 2,000 MW NGCC power station in Jubail Industrial City, Saudi Arabia. The system uses an AI-driven efficiency score (CO2 concentration / energy price) to dynamically activate, defer, or idle the capture unit — reducing operational costs while maintaining environmental compliance.

## Features

- **Real-Time Dashboard** — Interactive 24-hour and yearly views of CO2 levels, energy prices, SIL efficiency scores, and CCS status with Chart.js visualizations.
- **Flexible CCS State Machine** — Three operational modes (Active, Solvent Storage, Standby) governed by realistic constraints: minimum run times, cooldown periods, and solvent buffer tank levels.
- **Before vs. After Cost Analysis** — Side-by-side comparison of fixed-schedule CCS vs. SIL-optimized flexible CCS, broken down by energy, solvent, and maintenance costs.
- **Synthetic Dataset Generator** — Produces 8,760 hourly rows (1 full year) calibrated against SEC industrial tariffs, Jubail climate data, and post-combustion amine CCS benchmarks.
- **CSV Upload & Analysis** — Upload your own CO2/price data to compute optimal capture windows.
- **PDF Report Export** — Downloadable monthly environmental performance report.
- **Tailwind CSS** — Dark-themed UI styled with Tailwind CSS 4.

## Tech Stack

| Layer       | Technology                          |
|-------------|-------------------------------------|
| Backend     | Django 5.2, Python 3.10+            |
| Frontend    | Tailwind CSS 4, Chart.js 4          |
| Data        | NumPy, Pandas                       |
| PDF Export  | fpdf2                               |
| Database    | SQLite (default)                    |

## Project Structure

```
Sil/
├── Sil/                    # Django project settings
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
├── core/                   # Main application
│   ├── views.py            # Dashboard, reports, CSV upload
│   ├── generate_dataset.py # 8,760-row synthetic data generator
│   ├── urls.py
│   └── templates/core/
│       ├── dashboard.html  # Main dashboard
│       ├── algorithm.html  # Algorithm explanation page
│       └── upload.html     # CSV/Excel upload page
├── theme/                  # Tailwind CSS theme app
│   ├── static/css/dist/    # Compiled CSS
│   └── static_src/         # Tailwind source & PostCSS config
├── manage.py
└── db.sqlite3
```

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js (for Tailwind CSS compilation)

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Sil
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   pip install django numpy pandas fpdf2 openpyxl
   ```

4. **Install Tailwind CSS dependencies:**
   ```bash
   cd Sil/theme/static_src
   npm install
   cd ../../..
   ```

5. **Run database migrations:**
   ```bash
   cd Sil
   python manage.py migrate
   ```

6. **Start the development server:**
   ```bash
   python manage.py runserver
   ```

7. **Open** `http://127.0.0.1:8000/` in your browser.

### Building Tailwind CSS

For development (watch mode):
```bash
cd Sil/theme/static_src
npm run dev
```

For production:
```bash
cd Sil/theme/static_src
npm run build
```

## Dataset

The included `sil_jubail_ngcc_dataset.csv` contains 8,760 hourly rows with the following columns:

| Column                    | Description                                           |
|---------------------------|-------------------------------------------------------|
| `Timestamp`               | Hourly timestamp (2025-01-01 00:00 to 2025-12-31 23:00) |
| `Ambient_Temperature_C`   | Jubail ambient temperature (15–50 °C)                 |
| `Gross_Power_Output_MW`   | Plant gross output (400–600 MW)                       |
| `CO2_Concentration_pct`   | Flue gas CO2 concentration (3–15%)                    |
| `Energy_Price_SAR_kWh`    | SEC spot energy price (0.10–0.42 SAR/kWh)             |
| `SIL_Efficiency_Score`    | CO2 / Price ratio — higher = better time to capture   |
| `CCS_Status`              | Active, Solvent_Storage, or Standby                   |
| `CCS_Transition`          | Startup, Running, Shutdown, Absorbing, Cooldown, Idle |
| `Solvent_Buffer_pct`      | Rich-solvent tank level (0–100%)                      |
| `Energy_Penalty_pct`      | CCS parasitic load (0–18%)                            |
| `Net_Power_Output_MW`     | Gross output minus energy penalty                     |

You can regenerate the dataset:
```bash
cd Sil
python -m core.generate_dataset
```

## Routes

| URL               | View             | Description                          |
|--------------------|-----------------|--------------------------------------|
| `/`               | `dashboard`      | Main monitoring dashboard            |
| `/algorithm/`     | `algorithm`      | CCS algorithm explanation            |
| `/report/pdf/`    | `download_report`| Download monthly PDF report          |
| `/data/csv/`      | `download_csv`   | Download full 8,760-row CSV dataset  |
| `/data/upload/`   | `upload_data`    | Upload custom CSV/Excel for analysis |

## License

This project is for internal/research use.
